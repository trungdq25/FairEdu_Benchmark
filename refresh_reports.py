"""Materialize ONE unified report folder from available stages.
Runs automatically after the free stage and again after the paid stage.
CSV outputs are portable for Overleaf/R/Python/Excel. No OpenAI calls.
"""
from __future__ import annotations
import argparse, json, shutil
from pathlib import Path
from datetime import datetime, timezone
import pandas as pd
from combine_results import combine
from validate_results import check as validate
BASE = Path(__file__).resolve().parent
FREE = BASE/'outputs_1_free'
PAID = BASE/'outputs_2_llm_paid'
REPORT = BASE/'outputs_REPORT_FINAL'

def unify(free=FREE, paid=PAID, output=REPORT):
    sources=[]
    if (free/'run_manifest.json').exists() and (free/'RQ1_utility_detail.csv').exists():sources.append(free)
    if (paid/'run_manifest.json').exists() and (paid/'RQ1_utility_detail.csv').exists():sources.append(paid)
    if not sources:
        raise RuntimeError('No finished stage result found. Run RUN_1_FREE.ps1 first.')
    output.mkdir(parents=True,exist_ok=True)
    combine(sources,output)  # rejects data/protocol mismatch and differing duplicate baseline rows
    for previous in ('PUBLIC_DATASET_AUDIT.json','INPUT_DATA_CHECK.json'):
        candidate=free/previous
        if candidate.exists():shutil.copy2(candidate,output/previous)
        elif (BASE/previous).exists():shutil.copy2(BASE/previous,output/previous)
    blockers,warnings,info=validate(output)
    audit_file=output/'PUBLIC_DATASET_AUDIT.json'
    if audit_file.exists():
        audit_data=json.loads(audit_file.read_text(encoding='utf-8'))
        public_status={k:v.get('status','NOT_REPORTED') for k,v in audit_data.get('datasets',{}).items()}
        info['public_data_row_audit_status']=public_status
        if any(v in ('ORIGINAL_NOT_RETRIEVED','AUDIT_ERROR') for v in public_status.values()):
            warnings.append('Public original row-level provenance not fully verified; packed CSV hashes only establish frozen inputs')
    state='FULL_FREE_PLUS_LLM' if len(sources)==2 else ('FREE_ONLY' if sources[0]==free else 'LLM_ONLY')
    phase={'phase':state,'generated_utc':datetime.now(timezone.utc).isoformat(),
           'source_dirs':[str(s.resolve()) for s in sources],
           'quality': 'BLOCKED' if blockers else 'REVIEW_REQUIRED' if warnings else 'BASIC_CHECKS_PASS',
           'blockers':blockers,'warnings':warnings,'observed':info}
    (output/'STAGE_STATUS.json').write_text(json.dumps(phase,indent=2,ensure_ascii=False),encoding='utf-8')
    (output/'PUBLICATION_CHECK.json').write_text(json.dumps({'status':phase['quality'],
                     'blockers':blockers,'warnings':warnings,'facts':info,
                     'interpretation':'This is a basic technical audit, not journal publication approval.'},
                     indent=2,ensure_ascii=False),encoding='utf-8')
    util=pd.read_csv(output/'RQ1_utility_detail.csv')
    keys=['dataset','method','seed']
    fields=[('RQ2_fairness_detail.csv', ['dp_diff','equal_opp_diff','equalized_odds_diff','worst_group_disparity','low_support_groups']),
            ('fidelity_detail.csv',['numeric_ks_mean','categorical_tvd_mean','correlation_distance',
                                    'synthetic_unique_rate','exact_train_duplicate_rate']),
            ('runtime_detail.csv',['seconds','generator_seconds','from_checkpoint']),
            ('constraint_audit.csv',['domain_adjustment_rate','age_group_mismatch','parent_edu_group_mismatch']),
            ('api_usage_detail.csv',['input_tokens','output_tokens','api_calls','estimated_cost_usd'])]
    master=util.copy()
    for file,columns in fields:
        p=output/file
        if not p.exists():continue
        right=pd.read_csv(p)
        cols=keys+[c for c in columns if c in right.columns and c not in master.columns]
        if len(cols)==len(keys):continue
        right=right[cols].drop_duplicates(subset=keys)
        master=master.merge(right,how='left',on=keys,validate='one_to_one')
    master=master.sort_values(keys).reset_index(drop=True)
    master.to_csv(output/'BENCHMARK_RESULTS_MASTER.csv',index=False,encoding='utf-8-sig')
    status={str(method):int(n) for method,n in master.groupby('method').size().items()}
    phase['observed']['rows_by_method']=status
    (output/'STAGE_STATUS.json').write_text(json.dumps(phase,indent=2,ensure_ascii=False),encoding='utf-8')
    warning_lines = '\n'.join('- '+str(x) for x in warnings) or '- No automatically triggered warnings (not scientific approval).'
    block_lines = '\n'.join('- '+str(x) for x in blockers) or '- No automatically detected blockers.'
    text=f"""# FairEdu unified report — {state}

Generated: {phase['generated_utc']} UTC

## Status

Technical gate: **{phase['quality']}**. {'Free+paid benchmark merged.' if len(sources)==2 else 'PARTIAL: paid LLM stage not yet merged.'}

## Report files

- `BENCHMARK_RESULTS_MASTER.csv`: one row per dataset/method/seed; utility, fairness, fidelity, runtime, API usage (where available).
- `RQ1_utility_summary.csv`, `RQ2_fairness_summary.csv`, `RQ3_tradeoff_summary.csv`, `RQ4_stability_summary.csv`.
- `fairness_group_detail.csv`: TP/FN/FP/TN by group. WGD = equal opportunity TPR difference.
- `fidelity_summary.csv`, `constraint_audit.csv`, `seed_diversity.csv`, `completeness.csv`.
- `run_manifest.json` (from each source stage), `combine_manifest.json`, `STAGE_STATUS.json`, `PUBLICATION_CHECK.json`.

## Observed rows by method

{chr(10).join('- '+k+': '+str(v) for k,v in sorted(status.items()))}

## Blockers

{block_lines}

## Warnings

{warning_lines}

## Scientific interpretation cautions

- Source CSVs are preprocessed derivatives, not untouched public originals. `Probability=1` in Dropout likely refers to Graduate; verify the upstream transformation before definitive labels.
- F1 and WGD depend on class-positive definition. WGD is the range of group TPR; it is not an independent metric from equal-opportunity TPR difference.
- Real train/test repeated row patterns (especially 7-column OULAD) do not prove person-level leakage or memorization.
- Model runtime when `from_checkpoint=True` is NOT training runtime.
- Three seeds provide descriptive variability, not definitive statistical significance.
- No metric is invented for method/dataset/seed combinations that failed or were never run.
"""
    (output/'README_REPORT.md').write_text(text,encoding='utf-8')
    print('UNIFIED REPORT:',output.resolve())
    print('PHASE:',state,'|',phase['quality'],'|',len(master),'rows','| MASTER:',output/'BENCHMARK_RESULTS_MASTER.csv')
    return phase

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--free_dir',default=str(FREE))
    p.add_argument('--paid_dir',default=str(PAID))
    p.add_argument('--out_dir',default=str(REPORT))
    a=p.parse_args()
    unify(Path(a.free_dir),Path(a.paid_dir),Path(a.out_dir))
