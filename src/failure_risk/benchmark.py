"""Frozen R2 benchmark on saved official health predictions."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score
from .scoring import score,HORIZONS
ROOT=Path(__file__).resolve().parents[2]/'reports/FD001'
def run(root=ROOT):
    root=Path(root)
    d=pd.read_csv(root/'health_scoring/official_scores.csv')
    if len(d)!=100 or d.engine_id.nunique()!=100 or not d.Health_Configuration.eq('H6').all() or not np.allclose(d.Target_Coverage,.9) or not np.isfinite(d.Actual_RUL).all() or (d.Actual_RUL<0).any():
        raise ValueError('Invalid official benchmark inputs')
    s=score(d,'R2'); rows=[]
    for h in HORIZONS:
        y=d.Actual_RUL<=h; v=s[f'Risk_{h}']; pred=v>=50
        tn,fp,fn,tp=confusion_matrix(y,pred,labels=[False,True]).ravel()
        rows.append(dict(Horizon=h,N=len(y),Events=int(y.sum()),TP=tp,FP=fp,FN=fn,TN=tn,Recall=recall_score(y,pred,zero_division=0) if y.any() else np.nan,Precision=precision_score(y,pred,zero_division=0),F1=f1_score(y,pred,zero_division=0),ROC_AUC=roc_auc_score(y,v) if y.nunique()==2 else np.nan,Average_Precision=average_precision_score(y,v) if y.any() else np.nan))
    out=root/'failure_risk'; out.mkdir(parents=True,exist_ok=True)
    result=pd.DataFrame(rows); result.to_csv(out/'official_comparison.csv',index=False); s.to_csv(out/'official_scores.csv',index=False)
    print(result.to_string(index=False)); return result
if __name__=='__main__': run()
