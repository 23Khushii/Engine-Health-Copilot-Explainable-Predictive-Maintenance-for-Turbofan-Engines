"""Grouped development comparison; no official test access."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score,roc_auc_score,brier_score_loss,precision_score,recall_score,f1_score
from .scoring import score,features,HORIZONS,METHODS
ROOT=Path(__file__).resolve().parents[2]/'reports/FD001'
def load(root):
    d=pd.read_csv(root/'health_scoring/development_scores.csv'); d=d[d.Health_Configuration=='H6'].copy()
    u=pd.read_csv(root/'uncertainty/development_intervals.csv'); u=u[(u.Method=='U2')&np.isclose(u.Target_Coverage,.9)]
    keys=['engine_id','cycle','Fold']; d=d.merge(u[keys+['Upper','Lower','Prediction','Actual_RUL']],on=keys,validate='one_to_one',suffixes=('','_check'))
    if len(d)!=400 or len(u)!=400 or d.engine_id.nunique()!=80 or d.groupby('engine_id').Fold.nunique().max()!=1 or d.Fold.nunique()!=5 or not np.allclose(d.Actual_RUL,d.Actual_RUL_check) or not np.allclose(d.Ensemble_RUL,d.Prediction) or not np.allclose(d.RUL_Lower,d.Lower): raise ValueError('Alignment failed')
    return d.rename(columns={'Upper':'RUL_Upper'}).reset_index(drop=True)
def run(root=ROOT):
    root=Path(root); d=load(root); x=features(d); rows=[]; predictions=[]
    for method in (*METHODS,'R4'):
        s=score(d,method) if method!='R4' else d.copy()
        for h in HORIZONS:
            y=(d.Actual_RUL<=h).astype(int).to_numpy(); n=int(y.sum())
            if method=='R4':
                if not n: continue
                v=np.zeros(len(d))
                for fold in sorted(d.Fold.unique()):
                    test=d.Fold.to_numpy()==fold
                    model=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=2000))
                    model.fit(x[~test],y[~test]); v[test]=model.predict_proba(x[test])[:,1]
            else: v=s[f'Risk_{h}'].to_numpy()/100
            predictions.append(d[['engine_id','cycle','Fold','Actual_RUL']].assign(Method=method,Horizon=h,Score=v*100,Event=y))
            pred=v>=.5
            rows.append(dict(Method=method,Horizon=h,N=len(y),Events=n,Recall=recall_score(y,pred,zero_division=0) if n else np.nan,Precision=precision_score(y,pred,zero_division=0),F1=f1_score(y,pred,zero_division=0) if n else np.nan,ROC_AUC=roc_auc_score(y,v) if 0<n<len(y) else np.nan,Average_Precision=average_precision_score(y,v) if n else np.nan,Brier=brier_score_loss(y,v) if method=='R4' else np.nan,Alert_Rate=pred.mean()))
    out=root/'failure_risk'; out.mkdir(parents=True,exist_ok=True); result=pd.DataFrame(rows); result.to_csv(out/'comparison.csv',index=False); pd.concat(predictions).to_csv(out/'development_scores.csv',index=False); print(result.to_string(index=False)); return result
if __name__=='__main__': run()
