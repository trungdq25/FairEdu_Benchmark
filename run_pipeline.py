"""User has exactly TWO experimental commands: free and paid.

Patch v5.2: Seed smoke output isolated from v5.1 manifests after code hash changes.
Every completed stage updates outputs_REPORT_FINAL with unified metrics.
Installation is a one-time prerequisite, never an experiment.
"""
from __future__ import annotations
import argparse, json, os, subprocess, sys
from pathlib import Path
from verify_inputs import verify
from refresh_reports import unify
from validate_results import check as audit_stage
BASE=Path(__file__).resolve().parent
PY=sys.executable
DATA=BASE/'data'
FREE=BASE/'outputs_1_free'
PAID=BASE/'outputs_2_llm_paid'
REPORT=BASE/'outputs_REPORT_FINAL'
SEEDS='42,2024,7'
ROWS='student_performance=887,student_dropout=3760,student_oulad=6000'
FREE_METHODS='GAUSSIAN_COPULA,CTGAN,COPULA_GAN,TVAE,TABFAIRGAN'
LLM_METHODS='LLM_EXT,LLM_EXT_FAIR'

def exec_cmd(args,required=True):
    cmd=[PY,*args]
    print('\nEXEC:', ' '.join(cmd),flush=True)
    p=subprocess.run(cmd,cwd=BASE,check=False)
    if required and p.returncode != 0:
        raise SystemExit(f'Command failed ({p.returncode}): {args[0]}')
    return p.returncode

def print_gate(folder):
    p=folder/'PUBLICATION_CHECK.json'
    if p.exists():
        j=json.loads(p.read_text(encoding='utf-8'))
        print('RESEARCH QUALITY GATE:',j['status'],flush=True)
        for reason in j.get('blockers',[]):print('BLOCKER:',reason,flush=True)
        for warning in j.get('warnings',[]):print('WARNING:',warning,flush=True)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=['free','paid'])
    parser.add_argument('--bootstrap_reps',type=int,default=200)
    args=parser.parse_args()
    if args.bootstrap_reps < 0: parser.error('bootstrap_reps must be >= 0')
    freeze=verify(BASE)
    print('FROZEN CSV CHECK: PASS',len(freeze['files']),'files',flush=True)
    exec_cmd(['-m','unittest','discover','-s','tests','-v'])
    exec_cmd(['benchmark.py','--stage','validate','--data_dir','data'])
    if args.phase=='free':
        FREE.mkdir(exist_ok=True)
        # Local data provenance audit; network is never required to finish experiments.
        exec_cmd(['public_dataset_audit.py','--data_dir','data','--output_dir',str(FREE),
                  '--cache_dir','public_reference_cache','--offline'])
        # Small REAL SDV check before long fitting: essential for independent seeds.
        exec_cmd(['benchmark.py','--stage','free','--methods','GAUSSIAN_COPULA',
                  '--datasets','student_performance','--seeds',SEEDS,'--synthetic_rows','30',
                  '--bootstrap_reps','0','--output_dir','outputs_internal_seed_smoke_v52',
                  '--stop_on_error'])
        # Reuse verified v5 SDV GAN/VAE raw checkpoints to avoid expensive retraining.
        # Old TabFairGAN raw is excluded: its categorical IDs were not modeled correctly.
        legacy=BASE.parent/'FairEdu_Benchmark_2Runs_Integrated_v5'/'outputs_1_free'
        legacy_args=['--reuse_raw_from',str(legacy)] if legacy.exists() else []
        if legacy_args:
            print('AUDITED RAW REUSE FROM V5:',legacy,flush=True)
            print('Only CTGAN/COPULA_GAN/TVAE raw with valid SHA/config will be reused.',flush=True)
            print('Gaussian Copula and TabFairGAN will be generated anew.',flush=True)
        exec_cmd(['benchmark.py','--stage','free','--methods',FREE_METHODS,
                  '--seeds',SEEDS,'--rows_per_dataset',ROWS,'--bootstrap_reps',str(args.bootstrap_reps),
                  '--gan_epochs','100','--max_gan_train_rows','0',
                  '--tabfairgan_epochs','100','--tabfairgan_batch_size','256',
                  '--macro_policy','joint','--data_dir','data','--output_dir',str(FREE),
                  *legacy_args,'--stop_on_error'])
        # Always generate consolidated report after stage1; stage2 updates same folder later.
        phase=unify(FREE,PAID,REPORT)
        print_gate(REPORT)
        print('RUN 1 DONE. Master:',REPORT/'BENCHMARK_RESULTS_MASTER.csv',flush=True)
        print('Next: RUN_2_LLM_PAID.ps1',flush=True)
    else:
        if not os.getenv('OPENAI_API_KEY','').strip():
            raise SystemExit('OPENAI_API_KEY is missing. Use RUN_2_LLM_PAID.ps1 (secure prompt).')
        if not (FREE/'RQ1_utility_detail.csv').exists():
            raise SystemExit('Run RUN_1_FREE.ps1 successfully before paying for LLM.')
        # Check ONLY the completed free stage. Paid outputs may be PARTIAL on resume;
        # merging them before resuming would incorrectly mark the whole run BLOCKED.
        blockers, warnings, _ = audit_stage(FREE)
        if blockers:
            raise SystemExit('Free stage BLOCKED; repair before spending API: '+ '; '.join(blockers))
        print('FREE PRECHECK OK. Paid checkpoints (if partial) will resume safely.',flush=True)
        PAID.mkdir(exist_ok=True)
        exec_cmd(['llm_resume_hotfix.py','--stage','llm','--methods',LLM_METHODS,
                  '--seeds',SEEDS,'--rows_per_dataset',ROWS,'--bootstrap_reps',str(args.bootstrap_reps),
                  '--gan_epochs','100','--max_gan_train_rows','0',
                  '--tabfairgan_epochs','100','--tabfairgan_batch_size','256',
                  '--macro_policy','joint','--data_dir','data','--output_dir',str(PAID),
                  '--llm_base_url','https://api.openai.com/v1',
                  '--llm_model','gpt-4o-mini','--llm_api_key_env','OPENAI_API_KEY',
                  '--llm_batch_size_map','student_performance=12,student_dropout=8,student_oulad=40',
                  '--llm_parallel','2','--llm_retries','3','--llm_context_examples','1',
                  '--llm_max_output_tokens','8000','--llm_temperature','0.2',
                  '--llm_timeout','300','--confirm_paid_api','--stop_on_error'])
        phase=unify(FREE,PAID,REPORT)
        print_gate(REPORT)
        print('RUN 2 DONE. Unified MASTER:',REPORT/'BENCHMARK_RESULTS_MASTER.csv',flush=True)
        print('See outputs_REPORT_FINAL/README_REPORT.md and STAGE_STATUS.json',flush=True)

if __name__=='__main__':main()
