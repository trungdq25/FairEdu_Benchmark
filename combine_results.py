"""Combine stage outputs ONLY when all datasets share train/test hashes, group, postprocessor and evaluation settings.

Examples:
  python combine_results.py --dirs outputs_free_sdv_v3 outputs_free_tabfairgan_v3 --output_dir outputs_combined_v3
  python combine_results.py --dirs outputs_free_sdv_v3 outputs_free_tabfairgan_v3 outputs_llm_v3 --output_dir outputs_combined_v3
"""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
import benchmark as b

TABLES = ("dataset_meta", "RQ1_utility_detail", "RQ2_fairness_detail",
          "fairness_group_detail", "fidelity_detail", "runtime_detail", "api_usage_detail", "constraint_audit", "completeness", "errors", "seed_diversity")
KEY = {"RQ1_utility_detail": ["dataset", "method", "seed"],
       "RQ2_fairness_detail": ["dataset", "method", "seed"],
       "fidelity_detail": ["dataset", "method", "seed"],
       "runtime_detail": ["dataset", "method", "seed"],
       "api_usage_detail": ["dataset", "method", "seed"],
       "constraint_audit": ["dataset", "method", "seed"],
       "completeness": ["dataset", "method", "seed"],
       "seed_diversity": ["dataset", "method", "seed"],
       "fairness_group_detail": ["dataset", "method", "seed", "group"]}


def combine(dirs: list[Path], output: Path):
    combined = {k: [] for k in TABLES}
    signatures = {}
    protocol = None
    for d in dirs:
        manifest = d / 'run_manifest.json'
        if not manifest.exists():
            raise ValueError(f"Missing run_manifest.json: {d}")
        import json
        run = json.loads(manifest.read_text(encoding='utf-8'))
        if run.get('version') != b.VERSION:
            raise ValueError(f"Protocol version mismatch in {d}")
        controlled = ('macro_policy','min_group_size','min_group_positive','min_group_negative',
                      'bootstrap_reps','gan_epochs','max_gan_train_rows',
                      'rows_per_dataset','synthetic_rows','seeds','datasets')
        current_protocol = (run.get('code_sha256'),
                            tuple((k,run.get('args',{}).get(k)) for k in controlled))
        if protocol is not None and current_protocol != protocol:
            raise ValueError(f"Postprocess / code / fairness evaluation protocol mismatch: {d}")
        protocol = current_protocol
        meta = pd.read_csv(d/'dataset_meta.csv')
        for rec in meta.to_dict(orient='records'):
            name=rec['dataset']
            fingerprint = tuple(str(rec[k]) for k in (
                'train_sha256', 'test_sha256', 'intersection', 'synthetic_rows',
                'generation_columns', 'classifier_columns', 'type_rule_version'))
            if name in signatures and signatures[name] != fingerprint:
                raise ValueError(f"Dataset hash / group / synthetic count conflict in {d}: {name}")
            signatures[name] = fingerprint
        for table in TABLES:
            f = d / f'{table}.csv'
            if f.exists():
                combined[table].append(pd.read_csv(f))
    output.mkdir(parents=True, exist_ok=True)
    rows = {}
    for table, pieces in combined.items():
        if not pieces: rows[table] = []; continue
        frame = pd.concat(pieces, ignore_index=True)
        key = KEY.get(table)
        if table == 'dataset_meta':
            frame = frame.drop_duplicates(subset=['dataset'])
        elif key:
            # REAL_BASELINE appears in all stage folders; verify identical values.
            duplicates = frame.duplicated(subset=key, keep=False)
            if duplicates.any():
                for _, g in frame[duplicates].groupby(key, dropna=False):
                    nonkey = [c for c in frame if c not in key]
                    comparable = g[nonkey].fillna('NA').astype(str).drop_duplicates()
                    # Runtime differs by run; metadata can differ for baseline despite same prediction.
                    if table in {'runtime_detail'}:
                        pass
                    elif len(comparable) > 1:
                        raise ValueError(f"Conflicting duplicate result {table} at {g.iloc[0][key].to_dict()}")
            frame = frame.drop_duplicates(subset=key, keep='first')
        b.save_csv(output/f'{table}.csv', frame)
        rows[table] = frame.to_dict(orient='records')
    b.export_results(output, rows)
    diversity = pd.DataFrame(rows.get('seed_diversity', []))
    if not diversity.empty:
        for (dataset, method), g in diversity.groupby(['dataset', 'method']):
            if len(g) > 1 and g['raw_multiset_sha256'].nunique() < len(g):
                raise RuntimeError(f'NOT INDEPENDENT: duplicate synthetic seed draws for {dataset}/{method}')
    b.write_json(output/'combine_manifest.json',
                 {'version':b.VERSION, 'source_dirs':[str(d.resolve()) for d in dirs],
                  'checked_group_hashes':signatures, 'rule':'no protocol/data/group conflicts'})
    print(f"COMBINED: {output.resolve()}")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--dirs', nargs='+', required=True)
    p.add_argument('--output_dir', default='outputs_combined_free_v3')
    a = p.parse_args()
    combine([Path(x) for x in a.dirs], Path(a.output_dir))
