"""Conservative output checks before copying any metrics to a research manuscript.

Usage: python validate_results.py --input_dir outputs_combined_free_v3
Exit code 2 indicates a block that must be resolved before publication.
This is a quality gate, NOT proof of causality, fairness, or privacy.
"""
import argparse
import json
import sys
from pathlib import Path
import pandas as pd
import numpy as np


def check(folder: Path):
    warnings, blockers, info = [], [], {}
    manifests = [folder/'run_manifest.json', folder/'combine_manifest.json']
    if not any(f.exists() for f in manifests):
        blockers.append('Missing run/combine manifest; cannot verify provenance.')
    required=['RQ1_utility_detail.csv','RQ2_fairness_detail.csv','fidelity_detail.csv',
              'constraint_audit.csv','seed_diversity.csv','completeness.csv', 'fairness_group_detail.csv']
    for name in required:
        if not (folder/name).exists(): blockers.append(f'Missing output {name}')
    if any(not (folder/name).exists() for name in required):
        return blockers,warnings,info
    util=pd.read_csv(folder/'RQ1_utility_detail.csv')
    fairness=pd.read_csv(folder/'RQ2_fairness_detail.csv')
    detail=pd.read_csv(folder/'fairness_group_detail.csv')
    fid=pd.read_csv(folder/'fidelity_detail.csv')
    audit=pd.read_csv(folder/'constraint_audit.csv')
    complete=pd.read_csv(folder/'completeness.csv')
    seeds=pd.read_csv(folder/'seed_diversity.csv')
    info['datasets']=sorted(util.dataset.unique().tolist())
    info['methods']=sorted(util.method.unique().tolist())
    info['n_result_rows']=len(util)
    info['seeds_by_method'] = {f'{a}/{b}':sorted(map(int,g.seed.tolist())) for (a,b),g in util.groupby(['dataset','method'])}
    if any(complete.status != 'SUCCESS'):
        blockers.append(f'{int((complete.status != "SUCCESS").sum())} incomplete methods in completeness.csv')
    if (folder/'errors.csv').exists() and (folder/'errors.csv').stat().st_size>0:
        blockers.append('errors.csv exists; inspect failed generator attempts')
    for name,df in [('utility',util),('fairness',fairness),('fidelity',fid),('audit',audit),('diversity',seeds)]:
        if df.duplicated(['dataset','method','seed']).any():
            blockers.append(f'Duplicate dataset/method/seed key in {name}')
    for (d,m),g in util.groupby(['dataset','method']):
        if len(g)!=3 or set(map(int,g.seed))!={42,2024,7}:
            blockers.append(f'{d}/{m} does not have the required 3 designated seeds (42,2024,7)')
    for (d,m),g in seeds.groupby(['dataset','method']):
        if g['raw_multiset_sha256'].nunique()!=len(g):
            blockers.append(f'{d}/{m}: identical synthetic multisets across distinct seeds')
    if audit['age_group_mismatch'].fillna(0).gt(0).any() or audit['parent_edu_group_mismatch'].fillna(0).gt(0).any():
        blockers.append('Inconsistent derived features on Performance')
    if 'macro_triplet_invalid_rows' in audit.columns and audit['macro_triplet_invalid_rows'].fillna(0).gt(0).any():
        blockers.append('Invalid postprocessed macro triples')
    constraint_cols=[c for c in audit if c.startswith('fixed_') and c.endswith(('enrolled','approved'))]
    if constraint_cols and audit[constraint_cols].fillna(0).to_numpy().sum()>0:
        blockers.append('Curricular constraints still violated after repair')
    if 'domain_adjustment_rate' in audit:
        high=audit[audit.domain_adjustment_rate>0.15]
        if len(high):
            warnings.append(f'{len(high)} generator runs changed >15% of raw cells during postprocessing; inspect before interpretation')
        info['max_domain_edit_rate']=float(audit.domain_adjustment_rate.max())
    if 'low_support_groups' in fairness:
        bad=fairness[fairness.low_support_groups>0]
        if len(bad):
            warnings.append(f'{len(bad)} fairness estimates involve low class-support groups; use group-detail and CIs')
    if 'positive_prediction_rate' in fairness:
        collapsed=fairness[(fairness.positive_prediction_rate < .02) | (fairness.positive_prediction_rate >.98)]
        if len(collapsed): warnings.append(f'{len(collapsed)} models predict almost a single class (positive rate below 2% or above 98%)')
    if 'postprocessed_per_column_domain_invalid_rate' in fid and fid['postprocessed_per_column_domain_invalid_rate'].fillna(0).gt(0).any():
        blockers.append('Postprocessor left invalid domain rows')
    if (folder/'SEED_DUPLICATION_WARNING.txt').exists():
        blockers.append('SEED_DUPLICATION_WARNING.txt exists')
    return blockers,warnings,info

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--input_dir',required=True)
    a=p.parse_args()
    root=Path(a.input_dir)
    blockers,warnings,info=check(root)
    obj={'status':'BLOCKED' if blockers else 'REVIEW_REQUIRED' if warnings else 'BASIC_CHECKS_PASS',
         'blockers':blockers,'warnings':warnings,'facts':info,
         'interpretation':'Passing these checks is not a scientific validity guarantee; review provenance, label construction, group validity and any remaining high duplicate rate.'}
    root.mkdir(parents=True,exist_ok=True)
    (root/'PUBLICATION_CHECK.json').write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(obj,ensure_ascii=False,indent=2))
    sys.exit(2 if blockers else 0)
