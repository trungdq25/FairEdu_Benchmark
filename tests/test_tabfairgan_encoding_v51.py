"""Regression tests for integer-coded nominal attributes in TabFairGAN 0.1.0.

No heavy GAN training or external package is required; a fake TFG checks the
exact DataFrame passed into the adapter and simulates a valid generated table.
"""
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark as b


class TestTabFairGANCategoricalFix(unittest.TestCase):
    def test_encodes_nominal_integer_as_object_and_preserves_numeric(self):
        for name in b.DATASETS:
            train, real, test, hashes = b.read_data(Path(__file__).resolve().parents[1] / 'data', b.DATASETS[name])
            encoded, cols = b.prepare_tabfairgan_input(train, name)
            self.assertEqual(set(encoded.columns), set(train.columns))
            self.assertIn('Probability', cols)
            self.assertTrue(pd.api.types.is_object_dtype(encoded['Probability']))
            self.assertEqual(set(encoded['Probability'].unique()), {'0', '1'})
            nominals = [c for c, kind in b.column_semantics(train, name, 'Probability').items() if kind == 'categorical_code']
            for c in nominals:
                self.assertTrue(pd.api.types.is_object_dtype(encoded[c]), (name, c))
                self.assertEqual(set(encoded[c]), set(train[c].astype(str)), (name, c))
            numeric = [c for c, kind in b.column_semantics(train, name, 'Probability').items() if kind == 'numeric']
            for c in numeric:
                self.assertTrue(pd.api.types.is_numeric_dtype(encoded[c]), (name, c))
            if name == 'student_dropout':
                for c in b.MACRO_TRIPLE:
                    self.assertTrue(pd.api.types.is_float_dtype(encoded[c]))
            if name == 'student_performance':
                self.assertNotIn('parent_edu_group', encoded.columns)
                self.assertNotIn('age_group', encoded.columns)

    def test_generator_adapter_returns_codes_that_strict_validator_accepts(self):
        train, *_ = b.read_data(Path(__file__).resolve().parents[1] / 'data', b.DATASETS['student_performance'])
        # A stub of the real TFG API: assert that nominal codes are provided as
        # OneHot-ready object strings, not integer-valued continuous columns.
        class FakeTFG:
            def __init__(self, df, epochs, batch_size, device):
                self.df = df
                self.epochs = epochs
                self.batch_size = batch_size
                self.device = device
                assert df['sex'].dtype == object
                assert df['health'].dtype == object
                assert df['Probability'].dtype == object
                assert set(df['sex'].unique()) == {'0','1'}
                assert np.issubdtype(df['G1'].dtype, np.number)
            def train(self):
                pass
            def generate_fake_df(self, num_rows):
                return self.df.sample(n=num_rows, replace=True, random_state=123).reset_index(drop=True)
        fake = types.ModuleType('tabfairgan')
        fake.TFG = FakeTFG
        with patch.dict(sys.modules, {'tabfairgan': fake}):
            raw, meta = b.generate_tabfairgan(train, 30, 42,
                          SimpleNamespace(device='cpu', tabfairgan_epochs=1, tabfairgan_batch_size=4), 'student_performance')
        out = b.strict_postprocess(raw, train, 'Probability', 'joint', 'student_performance')
        self.assertTrue(set(out['sex']).issubset({0,1}))
        self.assertTrue(set(out['health']).issubset({0,1}))
        self.assertTrue(set(out['Probability']).issubset({0,1}))
        self.assertEqual(meta['categorical_encoding'], 'object_string_onehot_v5_1')

    def test_strict_validator_still_rejects_unknown_nominal_codes(self):
        train, *_ = b.read_data(Path(__file__).resolve().parents[1] / 'data', b.DATASETS['student_performance'])
        fake = train.iloc[:8].copy()
        fake['sex'] = fake['sex'].astype(float)
        fake.loc[0, 'sex'] = 0.513
        with self.assertRaisesRegex(ValueError, 'Generated unknown categorical code sex'):
            b.strict_postprocess(fake, train, 'Probability', 'joint', 'student_performance')


if __name__ == '__main__':
    unittest.main()
