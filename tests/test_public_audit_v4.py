import unittest
import pandas as pd
from public_dataset_audit import audit_performance,audit_oulad,audit_dropout


class TestPublicAudit(unittest.TestCase):
    def test_performance_exact_stable_and_threshold(self):
        d=pd.DataFrame({'age':[16,18],'Medu':[1,3],'Fedu':[2,4],
                        'G1':[7,15],'G2':[9,14],'sex':['F','M'],
                        'health':[4,1],'G3':[8,14]})
        loc=d.drop(columns=['G3']).copy()
        loc['sex']=[0,1];loc['health']=[1,0];loc['Probability']=[0,1]
        f=lambda x:x.to_csv(sep=';',index=False).encode()
        a=audit_performance(loc,{'student-mat.csv':f(d.iloc[:1]),'student-por.csv':f(d.iloc[1:])})
        self.assertEqual(a['status'],'FEATURE_ROWS_MATCH')
        self.assertEqual(a['stable_column_row_multiset']['matched_rows'],2)
        self.assertGreater(a['best_reconstructed_G3_threshold']['match_rate'],0.99)
    def test_oulad_exact_transforms(self):
        raw=pd.DataFrame({'region':['North','South'],'imd_band':['10-20%','20-30%'],
          'age_band':['0-35','35-55'],'studied_credits':[60,120],
          'gender':['M','F'],'disability':['N','Y'],'final_result':['Pass','Withdrawn']})
        loc=raw[['region','imd_band','age_band','studied_credits']].copy()
        loc.loc[0,'imd_band']='10-20'
        loc['gender']=[1,0];loc['disability']=[1,0];loc['Probability']=[1,0]
        a=audit_oulad(loc,{'studentinfo.csv':raw.to_csv(index=False).encode()})
        self.assertEqual(a['status'],'MATCHED_PREPROCESSING_ALL_ROWS')
    def test_dropout_binary_grad_mapping(self):
        raw=pd.DataFrame({'Course':[171,9773,9991], 'Application mode':[1,17,39],
          'GDP':[1.74,-3.12,0.79],'Gender':[1,0,1],
          'Target':['Graduate','Dropout','Enrolled']})
        loc=raw.drop(columns=['Target']).copy()
        loc['Course']=[1,2,3]
        loc['Application mode']=[1,2,3]
        loc['Probability']=[1,0,0]
        a=audit_dropout(loc,{'data.csv':raw.to_csv(sep=';',index=False).encode()})
        self.assertTrue(a['positive_count_matches_Graduate'])
        self.assertEqual(a['status'],'MATCHED_PREPROCESSING_ALL_ROWS')

if __name__=='__main__':unittest.main()
