"""Audit supplied *processed* CSVs against public original datasets.

Sources of truth for provenance:
  UCI 320: Student Performance (student-mat.csv, student-por.csv)
  UCI 349 / Open University: OULAD studentInfo.csv
  UCI 697: Predict Students' Dropout and Academic Success (data.csv)

The audit NEVER alters local train/test. Full-row claims require direct matches.
It attempts official archives first and falls back to clearly labeled public mirrors.
It does not silently certify label transformations that cannot be reconstructed.
"""
from __future__ import annotations
import argparse, collections, io, json, os, re, sys, time, urllib.request, zipfile
from pathlib import Path
from typing import Any
import pandas as pd

SOURCE_CONFIG = {
 "student_performance": [
    ("UCI_OFFICIAL", "https://archive.ics.uci.edu/static/public/320/student+performance.zip", "zip"),
    ("UCI_LEGACY", "https://archive.ics.uci.edu/ml/machine-learning-databases/00320/student.zip", "zip"),
 ],
 "student_dropout": [
    ("UCI_OFFICIAL", "https://archive.ics.uci.edu/static/public/697/predict+students+dropout+and+academic+success.zip", "zip"),
    ("PUBLIC_MIRROR_GITHUB", "https://raw.githubusercontent.com/alecngo/Predict-students-dropout-and-academic-success/master/data.csv", "csv"),
 ],
 "student_oulad": [
    ("UCI_OFFICIAL", "https://archive.ics.uci.edu/static/public/349/open+university+learning+analytics+dataset.zip", "zip"),
    ("PUBLIC_MIRROR_GITHUB", "https://raw.githubusercontent.com/marloft/MachineLearning/master/Documents/ML/PhD/Datasets/Open%20University%20Learning%20Analytics%20Dataset%20-%20OULAD/studentInfo.csv", "csv"),
 ],
}
PERFORMANCE_MIRRORS = [
 ("PUBLIC_MIRROR_GITHUB", "https://raw.githubusercontent.com/MakroMB/student-performance-analysis/main/data/student-mat.csv", "student-mat.csv"),
 ("PUBLIC_MIRROR_GITHUB", "https://raw.githubusercontent.com/MakroMB/student-performance-analysis/main/data/student-por.csv", "student-por.csv"),
]
PUBLIC_EXPECTED = {
 "student_performance": {"original_rows_math":395,"original_rows_portuguese":649,"combined_rows":1044},
 "student_oulad": {"studentInfo_rows":32593,"rows_after_dropna_imd_band":31482},
 "student_dropout": {"rows":4424,"original_features":36,"original_target_classes":3},
}


def read_url(url: str, timeout: int = 25) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "FairEduAudit/4.0 (academic reproducibility; Python urllib)","Accept":"*/*"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data=r.read(65_000_000)
        if len(data)>=65_000_000:
            raise ValueError("Archive exceeds 65MB safety limit")
        return data


def extract_zip_csv(buf: bytes, accepted: set[str]) -> dict[str, bytes]:
    # UCI downloadable archives may contain a second zip (the Student Performance student.zip).
    result={}
    with zipfile.ZipFile(io.BytesIO(buf)) as z:
        for name in z.namelist():
            if name.endswith("/"):continue
            basename=Path(name).name.lower()
            if basename in accepted:
                result[basename]=z.read(name)
            elif name.lower().endswith('.zip'):
                nested=extract_zip_csv(z.read(name),accepted)
                result.update(nested)
    return result


def locate_public(dataset: str, cache_dir: Path, download: bool = True) -> tuple[dict[str, bytes],str,list[str]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    names={"student_performance":{"student-mat.csv","student-por.csv"},
           "student_dropout":{"data.csv"},
           "student_oulad":{"studentinfo.csv"}}[dataset]
    out={}
    for name in names:
        f=cache_dir/dataset/name
        if f.exists():out[name]=f.read_bytes()
    if len(out)==len(names):return out,"CACHED",[]
    errors=[]
    if not download:return {},"NOT_AVAILABLE",["Online download disabled; missing original CSV cache"]
    for origin,url,ext in SOURCE_CONFIG[dataset]:
        try:
            raw=read_url(url)
            extracted=extract_zip_csv(raw,names) if ext=="zip" else {next(iter(names)):raw}
            if names.issubset(extracted.keys()):
                for name,content in extracted.items():
                    d=cache_dir/dataset;d.mkdir(parents=True,exist_ok=True)
                    (d/name).write_bytes(content)
                return extracted,origin,errors
            errors.append(f"{origin}: missing {sorted(names-set(extracted))}")
        except Exception as e:errors.append(f"{origin} {type(e).__name__}: {str(e)[:120]}")
    if dataset=="student_performance":
        fall={}
        for origin,url,basename in PERFORMANCE_MIRRORS:
            try:fall[basename]=read_url(url)
            except Exception as e:errors.append(f"{origin} {basename}: {e}")
        if names.issubset(fall):
            for name,content in fall.items():
                d=cache_dir/dataset;d.mkdir(parents=True,exist_ok=True)
                (d/name).write_bytes(content)
            return fall,"PUBLIC_MIRROR_GITHUB",errors
    return {},"NOT_AVAILABLE",errors


def csv_read(content: bytes, sep: str|None=None) -> pd.DataFrame:
    txt=content.decode('utf-8-sig',errors='replace')
    if sep is None:sep=';' if txt.splitlines()[0].count(';')>txt.splitlines()[0].count(',') else ','
    return pd.read_csv(io.StringIO(txt),sep=sep)


def canonical(x: Any) -> str:
    if pd.isna(x):return "<NA>"
    text=str(x).strip()
    try:
        num=float(text)
        if num==num and abs(num)<1e15:
            return f"{num:.12g}"
    except (ValueError,TypeError):pass
    return text


def multi(df: pd.DataFrame, cols: list[str]) -> collections.Counter:
    # Full multiset matching, not merely row counts or distributions.
    return collections.Counter(tuple(canonical(row[c]) for c in cols) for row in df[cols].to_dict('records'))


def overlap(a: collections.Counter,b: collections.Counter) -> dict[str,float]:
    matched=sum(min(v,b.get(k,0)) for k,v in a.items())
    return {"matched_rows":int(matched),"local_rows":int(sum(a.values())),
            "reference_rows":int(sum(b.values())),
            "local_match_rate":round(matched/max(1,sum(a.values())),8)}


def audit_performance(local:pd.DataFrame, src:dict[str,bytes]) -> dict:
    raw=pd.concat([csv_read(src['student-mat.csv'],sep=';'),csv_read(src['student-por.csv'],sep=';')],ignore_index=True)
    retained=[c for c in local.columns if c in raw.columns and c not in ('sex','health','Probability')]
    stable=overlap(multi(local,retained),multi(raw,retained))
    result={"original_math_rows":len(csv_read(src['student-mat.csv'],sep=';')),
            "original_portuguese_rows":len(csv_read(src['student-por.csv'],sep=';')),
            "reference_total_rows":len(raw),"common_unmodified_columns":retained,
            "stable_column_row_multiset":stable,"label_verification":"NOT_YET_VERIFIED",
            "sex_encoding_verification":"NOT_YET_VERIFIED","health_encoding_verification":"NOT_YET_VERIFIED"}
    # Alignment on non-sensitive retained fields where one-to-one row mapping exists.
    raw_u=raw[retained+['G3','sex','health']].drop_duplicates(subset=retained,keep=False)
    loc_u=local[retained+['Probability','sex','health']].drop_duplicates(subset=retained,keep=False)
    merged=loc_u.merge(raw_u,on=retained,how='inner',suffixes=('_local','_original'))
    result['uniquely_joined_records']=len(merged)
    if len(merged)>0:
        trials=[]
        for t in range(0,21):
            pred=(pd.to_numeric(merged.G3)>=t).astype(int)
            rate=float((pred==merged.Probability).mean())
            trials.append((rate,t))
        top=max(trials)
        result['best_reconstructed_G3_threshold']={"threshold":top[1],"match_rate":round(top[0],8)}
        if top[0]==1.0 and stable['local_match_rate']==1 and len(merged)>0:
            result['label_verification']=f"CONSISTENT_WITH_G3_GE_{top[1]}_ON_UNIQUE_ROWS"
        for originals,localcol,name in [('sex_original','sex_local','sex'),('health_original','health_local','health')]:
            if originals in merged and localcol in merged:
                tab=pd.crosstab(merged[originals],merged[localcol])
                result[f'{name}_original_to_local_table']=tab.to_dict()
    result['status']='FEATURE_ROWS_MATCH' if stable['local_match_rate']==1 and len(raw)==len(local) else 'DIFFERENT_FROM_PUBLIC_FEATURES'
    return result


def audit_oulad(local:pd.DataFrame,src:dict[str,bytes]) -> dict:
    raw=csv_read(src['studentinfo.csv'])
    clean=raw.dropna(subset=['imd_band']).copy()
    if '10-20' in local.imd_band.astype(str).values and '10-20%' in clean.imd_band.astype(str).values:
        clean['imd_band']=clean['imd_band'].replace({'10-20%':'10-20'})
    base=['region','imd_band','age_band','studied_credits']
    stable=overlap(multi(local,base),multi(clean,base))
    trials=[]
    for male in [0,1]:
      for not_disabled in [0,1]:
       mapped=clean[base].copy()
       mapped['gender']=clean['gender'].map({'M':male,'F':1-male})
       mapped['disability']=clean['disability'].map({'N':not_disabled,'Y':1-not_disabled})
       mapped['Probability']=clean['final_result'].isin(['Pass','Distinction']).astype(int)
       cols=local.columns.tolist()
       score=overlap(multi(local,cols),multi(mapped,cols))
       trials.append({'male_encoded_as':male,'not_disabled_encoded_as':not_disabled,'full_row_match':score})
    best=max(trials,key=lambda x:x['full_row_match']['local_match_rate'])
    is_match=best['full_row_match']['local_match_rate']==1 and len(clean)==len(local)
    return {'reference_studentInfo_rows':len(raw),'reference_rows_after_dropna_imd_band':len(clean),
            'stable_column_row_multiset':stable,'best_reconstruction':best,
            'status':'MATCHED_PREPROCESSING_ALL_ROWS' if is_match else 'PARTIAL_OR_DIFFERENT',
            'target_hypothesis':'Pass_or_Distinction=1; Fail_or_Withdrawn=0'}


def audit_dropout(local:pd.DataFrame,src:dict[str,bytes]) -> dict:
    raw=csv_read(src['data.csv'])
    raw.columns=[str(c).strip() for c in raw.columns]
    missing=[c for c in raw.columns if c not in local.columns and c!='Target']
    stable=[c for c in local.columns if c in raw.columns and c not in ('Probability','Course','Application mode','Nacionality',"Mother's qualification","Father's qualification", "Mother's occupation","Father's occupation","Previous qualification")]
    stable_score=overlap(multi(local,stable),multi(raw,stable))
    target_counts=raw['Target'].value_counts(dropna=False).to_dict()
    graduate_count=int((raw['Target']=='Graduate').sum())
    # Candidate code transforms are predeclared; DO NOT infer arbitrary mappings solely
    # from matching frequencies, as that could make unrelated data appear to match.
    mapped=raw.copy()
    candidate_info={}
    excluded=[]
    columns=[x for x in local.columns if x!='Probability' and x in raw.columns]
    for col in columns:
        if col in stable:continue
        source=pd.to_numeric(raw[col],errors='coerce')
        if source.isna().any():
            excluded.append(col);continue
        uniques=sorted(source.unique())
        options={"identity":source,
                 "rank_zero_based":source.map({k:i for i,k in enumerate(uniques)}),
                 "rank_one_based":source.map({k:i+1 for i,k in enumerate(uniques)})}
        local_counts=collections.Counter(canonical(v) for v in local[col].tolist())
        choice=[]
        for label,series in options.items():
            counts=collections.Counter(canonical(v) for v in series.tolist())
            match=sum(min(n,counts.get(k,0)) for k,n in local_counts.items())
            choice.append((match,label))
        best_score,label=max(choice, key=lambda p:(p[0],p[1]=='identity'))
        candidate_info[col]={"best_candidate":label,"column_histogram_match_rate":round(best_score/len(local),8)}
        if best_score==len(local):mapped[col]=options[label]
        else:excluded.append(col)
    full_features=overlap(multi(local,columns),multi(mapped,columns))
    mapped['Probability']=(mapped['Target']=='Graduate').astype(int)
    all_rows=overlap(multi(local,[*columns,'Probability']),multi(mapped,[*columns,'Probability']))
    return {'original_rows':len(raw),'reference_columns':list(raw.columns),
            'dropped_original_features':missing,'reference_target_counts':target_counts,
            'local_positive_count':int(local.Probability.sum()),'original_graduate_count':graduate_count,
            'positive_count_matches_Graduate':int(local.Probability.sum())==graduate_count,
            'stable_column_row_multiset':stable_score,'candidate_encoded_columns':candidate_info,
            'not_explained_code_transforms':excluded,'reconstructed_feature_row_match':full_features,
            'reconstructed_features_plus_Graduate_label_match':all_rows,
            'status':'MATCHED_PREPROCESSING_ALL_ROWS' if all_rows['local_match_rate']==1 and len(raw)==len(local) else 'PARTIAL_OR_DIFFERENT'}


def audit(data_dir:Path,output:Path,cache_dir:Path,download:bool=True)->dict:
    output.mkdir(parents=True,exist_ok=True)
    report={'public_sources':{'performance':'https://archive.ics.uci.edu/dataset/320/student+performance',
             'oulad':'https://research.stem.open.ac.uk/ouanalyse/dataset/',
             'dropout':'https://archive.ics.uci.edu/dataset/697/predict'},
            'datasets':{},'note':'LOCAL CSV ARE PREPROCESSED: exact equality to raw public CSV is neither expected nor claimed.'}
    for name in ('student_performance','student_oulad','student_dropout'):
        a=pd.read_csv(data_dir/f'train_{name}.csv');b=pd.read_csv(data_dir/f'test_{name}.csv')
        local=pd.concat([a,b],ignore_index=True)
        rec={'local_train_rows':len(a),'local_test_rows':len(b),
             'local_total_rows':len(local),'local_column_count':len(local.columns),
             'local_positive_label_count':int(local.Probability.sum()),
             'local_null_cells':int(local.isna().sum().sum()),
             'declared_public_sizes':PUBLIC_EXPECTED[name]}
        refs,origin,errors=locate_public(name,cache_dir,download=download)
        rec['public_file_origin']=origin
        rec['download_errors']=errors
        if refs:
            try:
                detail={'student_performance':audit_performance,
                        'student_oulad':audit_oulad,'student_dropout':audit_dropout}[name](local,refs)
                rec.update(detail)
            except Exception as exc:
                rec['status']='AUDIT_ERROR';rec['audit_error']=str(exc)
        else:
            rec['status']='ORIGINAL_NOT_RETRIEVED'
        report['datasets'][name]=rec
        print(f"[PUBLIC] {name}: {rec['status']} | reference={origin}",flush=True)
        (output/'PUBLIC_DATASET_AUDIT.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data_dir',default='data')
    p.add_argument('--output_dir',default='outputs_free_v4')
    p.add_argument('--cache_dir',default='public_reference_cache')
    p.add_argument('--offline',action='store_true')
    a=p.parse_args()
    audit(Path(a.data_dir),Path(a.output_dir),Path(a.cache_dir),download=not a.offline)
