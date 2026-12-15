"""Evaluate frozen H6 on previously benchmarked official endpoints."""
from pathlib import Path
import pandas as pd
from .inference import HealthInferenceEngine
from src.preprocessing.data_loader import load_dataset, load_test_rul

def run():
    result=HealthInferenceEngine().predict_latest(load_dataset('FD001','test'))
    labels=load_test_rul('FD001')
    result=result.merge(labels[['engine_id','RUL']].rename(columns={'RUL':'Actual_RUL'}),on='engine_id',validate='one_to_one')
    if len(result)!=100: raise ValueError('Expected 100 engines')
    critical=result.Actual_RUL<=25; early=result.Actual_RUL>=100
    metrics=pd.DataFrame([dict(Configuration='H6',N=len(result),Spearman=result.Health_Index.corr(result.Actual_RUL,method='spearman'),Critical_N=int(critical.sum()),Critical_Detection=(result.loc[critical,'Health_Index']<20).mean(),Early_N=int(early.sum()),Early_Critical=(result.loc[early,'Health_Index']<20).mean())])
    out=Path(__file__).resolve().parents[2]/'reports/FD001/health_scoring'; out.mkdir(parents=True,exist_ok=True)
    result.to_csv(out/'official_scores.csv',index=False); metrics.to_csv(out/'official_comparison.csv',index=False)
    print(metrics.to_string(index=False))
if __name__=='__main__': run()
