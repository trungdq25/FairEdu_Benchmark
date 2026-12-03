"""Strict, offline preflight: packaged processed CSV hashes and schema.
No API, web or generator invocation. Fails before any costly benchmark if data changed.
"""
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path
import pandas as pd
BASE = Path(__file__).resolve().parent

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for buf in iter(lambda: f.read(1 << 20), b''): h.update(buf)
    return h.hexdigest()

def verify(base=BASE, strict=True):
    spec=json.loads((base/'DATA_FINGERPRINTS.json').read_text(encoding='utf-8'))
    out={'protocol_version':spec['release'],'status':'PASS','files':{},'warnings':[], 'blockers':[]}
    for rel,expected in spec['file_hashes'].items():
        p=base/rel
        if not p.is_file():
            out['blockers'].append(f'MISSING: {rel}'); continue
        actual=sha(p)
        info={'sha256':actual,'matches_frozen_input':actual==expected}
        if actual != expected: out['blockers'].append(f'CHANGED: {rel}; use new protocol if intentionally modified')
        try:
            df=pd.read_csv(p)
            info['rows']=len(df); info['columns']=len(df.columns)
            if df.columns.duplicated().any():out['blockers'].append(f'DUPLICATE COLUMNS: {rel}')
            if df.isna().any().any():out['blockers'].append(f'MISSING VALUES: {rel}')
            if 'Probability' not in df:out['blockers'].append(f'MISSING TARGET: {rel}')
            elif not set(df.Probability.unique()).issubset({0,1}):out['blockers'].append(f'INVALID LABEL: {rel}')
            shape=spec.get('dataset_shapes',{}).get(Path(rel).name,{})
            if shape and (len(df)!=shape['rows'] or len(df.columns)!=shape['columns']):
                out['blockers'].append(f'SHAPE CHANGED: {rel}')
        except Exception as ex:out['blockers'].append(f'UNREADABLE: {rel}: {ex}')
        out['files'][rel]=info
    out['status']='BLOCKED' if out['blockers'] else 'PASS'
    (base/'INPUT_DATA_CHECK.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
    if strict and out['blockers']:raise RuntimeError('Frozen data validation failed: '+ '; '.join(out['blockers']))
    return out

if __name__=='__main__':
    try:
        info=verify()
        print('INPUT DATA:',info['status'],'| 6 files checked (frozen hashes)')
    except Exception as e:
        print('DATA PRECHECK FAILED:',e,file=sys.stderr)
        raise SystemExit(2)
