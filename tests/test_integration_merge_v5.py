"""End-to-end integration using stub generator calls; never contacts OpenAI/SDV.
These outputs are NOT benchmark research results.
"""
import json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import pandas as pd
import benchmark as b
from refresh_reports import unify

class TestTwoStageIntegration(unittest.TestCase):
    def test_automatic_unified_free_then_paid(self):
        def fake_sdv(method,train,n,seed,dataset_name,args):
            return train.sample(n=n,replace=True,random_state=seed+110).reset_index(drop=True),{'generator':'STUB_NOT_RESEARCH','train_rows_used':len(train)}
        def fake_llm(gen_train,eval_train,cfg,method,n,seed,args,work,sig):
            return gen_train.sample(n=n,replace=True,random_state=seed+332).reset_index(drop=True),{'generator':'STUB_NOT_RESEARCH','input_tokens':0,'output_tokens':0,'api_calls':0,'estimated_cost_usd':None}
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);free=root/'free';paid=root/'paid';report=root/'unified'
            common=['--data_dir','data','--datasets','student_performance','--synthetic_rows','32',
                    '--seeds','42,2024,7','--bootstrap_reps','0','--stop_on_error']
            with patch.object(b,'generate_sdv',fake_sdv):
                b.run(b.get_args(['--stage','free','--methods','GAUSSIAN_COPULA','--output_dir',str(free),*common]))
            status=unify(free,paid,report)
            self.assertEqual(status['phase'],'FREE_ONLY')
            before=pd.read_csv(report/'BENCHMARK_RESULTS_MASTER.csv')
            self.assertEqual(len(before),6) # 3 seeds * (real + one method)
            with patch.object(b,'generate_llm',fake_llm):
                b.run(b.get_args(['--stage','llm','--confirm_paid_api','--methods','LLM_EXT',
                                  '--output_dir',str(paid),*common]))
            status=unify(free,paid,report)
            self.assertEqual(status['phase'],'FULL_FREE_PLUS_LLM')
            result=pd.read_csv(report/'BENCHMARK_RESULTS_MASTER.csv')
            self.assertEqual(len(result),9)
            self.assertEqual(set(result.method),{'REAL_BASELINE','GAUSSIAN_COPULA','LLM_EXT'})
            self.assertFalse(result.duplicated(['dataset','method','seed']).any())
            self.assertIn('worst_group_disparity',result.columns)
            self.assertTrue((report/'RQ4_stability_summary.csv').is_file())
            self.assertTrue((report/'STAGE_STATUS.json').is_file())
if __name__=='__main__':unittest.main()
