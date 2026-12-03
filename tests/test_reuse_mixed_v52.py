"""Regression: mixed Gaussian + audited legacy GAN raw reuse must not fail globally.

Uses the actual checkpoint manifest and raw SHA verification path, but mocks
heavy GAN fitting. No network/SDV/TabFairGAN/GPU required.
"""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import benchmark as b


class TestMixedRawReuse(unittest.TestCase):
    def test_gc_generated_and_ctgan_raw_reused_in_one_command(self):
        cfg = b.DATASETS['student_performance']
        data = Path(__file__).resolve().parents[1] / 'data'
        train, _, _, hashes = b.read_data(data, cfg)
        seed, n_rows = 42, 28
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            legacy = t / 'legacy'
            legacy_work = legacy / 'checkpoints' / cfg.name / 'CTGAN' / f'seed{seed}'
            legacy_work.mkdir(parents=True)
            legacy_raw = train.sample(n_rows, replace=True, random_state=13).reset_index(drop=True)
            raw_path = legacy_work / 'synthetic_generated_raw.csv'
            legacy_raw.to_csv(raw_path, index=False)
            (legacy_work / 'checkpoint.json').write_text(json.dumps({
                'signature': 'old-verified-signature',
                'specification': {
                    'dataset': cfg.name, 'method': 'CTGAN', 'seed': seed,
                    'n_rows': n_rows, 'files': hashes,
                    'gan_epochs': 100, 'max_gan_train_rows': 0,
                }
            }), encoding='utf-8')
            (legacy_work / 'synthetic_generated_raw.json').write_text(json.dumps({
                'signature': 'old-verified-signature',
                'sha256': b.sha256_file(raw_path),
                'generation_meta': {'generator': 'CTGAN-original', 'train_rows_used': len(train)},
            }), encoding='utf-8')
            generated = []
            def fake_sdv(method, gen_train, count, used_seed, *rest):
                generated.append(method)
                return (gen_train.sample(count, replace=True, random_state=used_seed+57).reset_index(drop=True),
                        {'generator': 'fake-Gaussian', 'train_rows_used': len(gen_train)})
            args = b.get_args([
                '--stage', 'free', '--datasets', cfg.name,
                '--methods', 'GAUSSIAN_COPULA,CTGAN', '--seeds', str(seed),
                '--synthetic_rows', str(n_rows), '--data_dir', str(data),
                '--output_dir', str(t/'output'), '--reuse_raw_from', str(legacy),
                '--bootstrap_reps', '0', '--stop_on_error'])
            with patch.object(b, 'generate_sdv', side_effect=fake_sdv):
                b.run(args)
            self.assertEqual(generated, ['GAUSSIAN_COPULA'])
            table = pd.read_csv(t/'output'/'runtime_detail.csv')
            self.assertFalse(bool(table.loc[table.method=='GAUSSIAN_COPULA','from_checkpoint'].iloc[0]))
            self.assertTrue(bool(table.loc[table.method=='CTGAN','from_checkpoint'].iloc[0]))
            self.assertTrue((t/'output'/'checkpoints'/cfg.name/'GAUSSIAN_COPULA'/f'seed{seed}'/'synthetic_generated_raw.csv').exists())
            self.assertTrue((t/'output'/'checkpoints'/cfg.name/'CTGAN'/f'seed{seed}'/'synthetic_generated_raw.csv').exists())

if __name__ == '__main__':
    unittest.main()
