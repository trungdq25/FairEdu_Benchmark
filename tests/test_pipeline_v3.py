"""Offline regression tests. Never call OpenAI or train a real SDV model."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import ModuleType

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import benchmark as b


class TestScientificInvariants(unittest.TestCase):
    def test_train_test_and_type_metadata(self):
        expected = {'student_performance': (887,157,25),
                    'student_oulad':(26760,4722,7),'student_dropout':(3760,664,35)}
        for name, cfg in b.DATASETS.items():
            gen,tr,te,_ = b.read_data(ROOT/'data', cfg)
            self.assertEqual((len(gen),len(te),len(gen.columns)), expected[name])
            self.assertEqual(list(gen.columns),list(pd.read_csv(ROOT/'data'/f'train_{name}.csv').columns))
            self.assertEqual(set(tr['Probability'].unique()),{0,1})
            kinds=b.column_semantics(gen,name,'Probability')
            self.assertEqual(len(kinds),len(gen.columns))

    def test_performance_columns_not_generated_and_always_rebuilt(self):
        cfg=b.DATASETS['student_performance']; gen,tr,te,_=b.read_data(ROOT/'data',cfg)
        self.assertEqual(len(gen.columns),25)
        self.assertNotIn('age_group',gen.columns)
        damaged=tr.head(10).copy()
        damaged['age_group']='deliberately_wrong'
        damaged['parent_edu_group']='deliberately_wrong'
        repaired=b.add_derived_columns(damaged,cfg.name)
        self.assertEqual(b.constraint_violations(repaired,cfg.name),
                         {'age_group_mismatch':0,'parent_edu_group_mismatch':0})
        self.assertEqual(b.add_derived_columns(tr,cfg.name).shape[1],27)

    def test_source_derived_rules_boundary(self):
        inp=pd.DataFrame({'age':[16,17,18],'Medu':[1,3,4],'Fedu':[2,2,4]})
        out=b.add_derived_columns(inp,'student_performance')
        self.assertEqual(list(out['age_group']),['age_le_16','age_17','age_ge_18'])
        self.assertEqual(list(out['parent_edu_group']),['low_parent_edu','mid_parent_edu','high_parent_edu'])

    def test_continuous_float_no_round_even_if_few_levels(self):
        gen,*_=b.read_data(ROOT/'data',b.DATASETS['student_dropout'])
        x=gen.head(5).copy()
        x.loc[x.index[0],'GDP']=1.74
        out=b.strict_postprocess(x,gen,'Probability','clip_only','student_dropout')
        self.assertEqual(float(out.loc[0,'GDP']),1.74)
        self.assertEqual(float(out.loc[1,'GDP']),float(x.loc[1,'GDP']))

    def test_joint_macro_valid_and_idempotent(self):
        gen,*_=b.read_data(ROOT/'data',b.DATASETS['student_dropout'])
        raw=gen.head(6).copy()
        raw.loc[0,list(b.MACRO_TRIPLE)]=[12.3,2.06,1.71]
        a=b.strict_postprocess(raw,gen,'Probability','joint','student_dropout')
        second=b.strict_postprocess(a,gen,'Probability','joint','student_dropout')
        self.assertEqual(b.macro_constraint_violations(a,gen),0)
        pd.testing.assert_frame_equal(a,second)
        pd.testing.assert_series_equal(raw['Probability'],a['Probability'])

    def test_categorical_codes_not_continuous(self):
        gen,*_=b.read_data(ROOT/'data',b.DATASETS['student_dropout'])
        types=b.column_semantics(gen,'student_dropout','Probability')
        self.assertEqual(types["Father's occupation"],'categorical_code')
        self.assertEqual(types['Application mode'],'categorical_code')
        self.assertEqual(types['GDP'],'numeric')
        self.assertEqual(types['Inflation rate'],'numeric')
        num,cat=b.fixed_feature_types(gen,'Probability','student_dropout')
        self.assertIn("Mother's qualification",cat)
        self.assertIn('GDP',num)
        wrong=gen.head(2).copy()
        wrong.loc[0,'Course']=999
        with self.assertRaisesRegex(ValueError,'unknown categorical code'):
            b.strict_postprocess(wrong,gen,'Probability','joint','student_dropout')

    def test_curricular_constraints_and_zero_grade(self):
        gen,*_=b.read_data(ROOT/'data',b.DATASETS['student_dropout'])
        raw=gen.head(4).copy()
        raw.loc[0,'Curricular units 1st sem (approved)']=50
        raw.loc[0,'Curricular units 2nd sem (credited)']=20
        raw.loc[1,'Curricular units 1st sem (approved)']=0
        raw.loc[1,'Curricular units 1st sem (grade)']=12.0
        out=b.strict_postprocess(raw,gen,'Probability','clip_only','student_dropout')
        self.assertEqual(sum(b.curricular_constraint_violations(out).values()),0)
        self.assertEqual(out.loc[1,'Curricular units 1st sem (grade)'],0)
        self.assertEqual(out.loc[0,'Probability'],raw.loc[0,'Probability'])

    def test_fairness_support_counts_and_wgd_definition(self):
        cfg=b.DATASETS['student_performance']; _,tr,te,_=b.read_data(ROOT/'data',cfg)
        fair,detail=b.fairness_and_groups(te,te['Probability'].values,cfg.group,10,5,5)
        self.assertEqual(sum(v['n'] for v in detail),len(te))
        self.assertAlmostEqual(fair['worst_group_disparity'],fair['equal_opp_diff'])
        self.assertGreaterEqual(fair['n_groups_used'],fair['n_groups_reliable'])
        self.assertGreater(fair['low_support_groups'],0)

    def test_free_stage_block_paid_api(self):
        a=b.get_args(['--methods','LLM_EXT','--stage','free'])
        with self.assertRaisesRegex(ValueError,'blocks ALL LLM'):
            b.run(a)
        b1=b.get_args(['--stage','llm','--methods','LLM_EXT'])
        with self.assertRaisesRegex(RuntimeError,'confirm_paid_api'):
            b.run(b1)

    def test_signature_rejects_changes(self):
        cfg=b.DATASETS['student_performance']; *_, hashes=b.read_data(ROOT/'data',cfg)
        args=b.get_args(['--stage','free'])
        a,_=b.method_signature(cfg,'CTGAN',42,887,hashes,args)
        args.gan_epochs=200
        c,_=b.method_signature(cfg,'CTGAN',42,887,hashes,args)
        self.assertNotEqual(a,c)

    def test_sdv_seed_uses_explicit_sampling_state_and_metadata(self):
        import types
        sdv=ModuleType('sdv');sdv.__path__=[]
        sub=ModuleType('sdv.single_table');meta=ModuleType('sdv.metadata')
        class Metadata:
            def detect_from_dataframe(self,data):
                self.kinds={}
            def update_column(self,column_name,sdtype):
                self.kinds[column_name]=sdtype
        meta.SingleTableMetadata=Metadata
        class Gen:
            def __init__(self,md,**kwargs): self.md=md;self.state=None
            def fit(self,data): self.data=data
            def _set_random_state(self,seed):
                assert hasattr(self,'data'); self.state=seed
            def sample(self,num_rows):
                assert self.state is not None
                x=self.data.sample(n=num_rows,replace=True,random_state=self.state).reset_index(drop=True)
                return x
        for method in ('GaussianCopulaSynthesizer','CTGANSynthesizer','CopulaGANSynthesizer','TVAESynthesizer'):
            setattr(sub,method,Gen)
        gen,*_=b.read_data(ROOT/'data',b.DATASETS['student_performance'])
        a=b.get_args([])
        with patch.dict(sys.modules,{'sdv':sdv,'sdv.single_table':sub,'sdv.metadata':meta}):
            x,info=b.generate_sdv('GAUSSIAN_COPULA',gen,50,42,'student_performance',a)
            y,_=b.generate_sdv('GAUSSIAN_COPULA',gen,50,2024,'student_performance',a)
            z,_=b.generate_sdv('GAUSSIAN_COPULA',gen,50,42,'student_performance',a)
        pd.testing.assert_frame_equal(x,z)
        self.assertFalse(x.equals(y))
        self.assertEqual(info['metadata_sdtypes']['sex'],'categorical')
        self.assertEqual(info['metadata_sdtypes']['age'],'numerical')

    def test_full_pipeline_with_stub_and_resuming_checkpoint(self):
        def generate_stub(method,train,n,seed,dataset,args):
            return train.sample(n=n,replace=True,random_state=seed).reset_index(drop=True),{'generator':'TEST_ONLY_NEVER_PUBLISH','train_rows_used':len(train),'api_calls':0}
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'out'
            argv=['--stage','free','--methods','GAUSSIAN_COPULA','--datasets','student_performance',
                  '--seeds','42','--synthetic_rows','35','--data_dir',str(ROOT/'data'),
                  '--output_dir',str(out),'--stop_on_error']
            with patch.object(b,'generate_sdv',generate_stub):
                b.run(b.get_args(argv))
                b.run(b.get_args(argv))
            self.assertTrue((out/'fidelity_summary.csv').exists())
            self.assertTrue((out/'fairness_group_detail.csv').exists())
            r=pd.read_csv(out/'constraint_audit.csv')
            self.assertEqual(int(r['age_group_mismatch'].sum()),0)
            self.assertEqual(int(r['parent_edu_group_mismatch'].sum()),0)
            self.assertTrue(pd.read_csv(out/'runtime_detail.csv').query("method == 'GAUSSIAN_COPULA'")['from_checkpoint'].all())

if __name__ == '__main__': unittest.main()

# Supplementary regression tests for optional LLM structure and output checks.
class TestOptionalLLMAndOutputs(unittest.TestCase):
    def test_llm_enum_for_high_cardinality_codes(self):
        cfg=b.DATASETS['student_dropout']
        gen,*_=b.read_data(ROOT/'data',cfg)
        obj=b.llm_schema(gen,cfg.name,'Probability')
        props=obj['properties']['rows']['items']['properties']
        self.assertEqual(set(props), set(gen.columns))
        self.assertEqual(len(props["Father's occupation"]['enum']), gen["Father's occupation"].nunique())
        self.assertIn('0',props['Probability']['enum'])
        self.assertIn('1',props['Probability']['enum'])
        self.assertNotIn('enum',props['GDP'])

    def test_no_llm_sdk_in_free_methods(self):
        self.assertTrue(set(b.SDV_METHODS).isdisjoint(b.LLM_METHODS))
        a=b.get_args(['--stage','free'])
        self.assertFalse(a.confirm_paid_api)
