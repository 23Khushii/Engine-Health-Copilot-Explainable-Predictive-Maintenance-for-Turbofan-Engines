import json
from pathlib import Path
import numpy as np
import pandas as pd
from .calibration import METHODS, LEVELS, calibrate, intervals
ROOT=Path(__file__).resolve().parents[2]

def metrics(d,c):
    y,p,lo,hi=(d[k].to_numpy() for k in ['Actual_RUL','Prediction','Lower','Upper'])
    width=hi-lo; covered=(y>=lo)&(y<=hi)
    return dict(N=len(d),Engines=d.engine_id.nunique(),Coverage=covered.mean(),Width=width.mean(),Winkler=(width+2/(1-c)*(np.maximum(lo-y,0)+np.maximum(y-hi,0))).mean(),Lower_Miss=(y<lo).mean(),Upper_Miss=(y>hi).mean(),Engine_Mean_Coverage=pd.Series(covered,index=d.index).groupby(d.engine_id).mean().mean(),All_Points_Engine_Coverage=pd.Series(covered,index=d.index).groupby(d.engine_id).all().mean())

def run():
    base=ROOT/'reports/FD001'; d=pd.read_csv(base/'ensemble/aligned_predictions.csv')
    if len(d)!=400 or d.engine_id.nunique()!=80 or d.duplicated(['engine_id','cycle']).any() or d.isna().any().any() or set(d.Fold)!=set(range(1,6)) or not (d.groupby('engine_id').Fold.nunique()==1).all() or not (d.groupby('engine_id').size()==5).all() or not (d.groupby('Fold').engine_id.nunique()==16).all(): raise ValueError('Unexpected development data')
    out=base/'uncertainty'; out.mkdir(parents=True,exist_ok=True)
    records=[]; summaries=[]; artifacts={}
    for m in METHODS:
        for c in LEVELS:
            parts=[]
            for f in sorted(d.Fold.unique()):
                a=d[d.Fold!=f]; b=d[d.Fold==f].copy()
                cal=calibrate(a.XGBoost,a.S75,a.Actual_RUL,m,c)
                b['Prediction'],b['Lower'],b['Upper']=intervals(b.XGBoost,b.S75,cal)
                b['Method']=m; b['Target_Coverage']=c; parts.append(b)
            r=pd.concat(parts,ignore_index=True); records.append(r)
            for scope,mask in [('Overall',r.Actual_RUL>=0),('Critical',r.Actual_RUL<=25),('Near',r.Actual_RUL<=50),('Early',r.Actual_RUL>125)]:
                if mask.any(): summaries.append(dict(Method=m,Target_Coverage=c,Scope=scope,**metrics(r[mask],c)))
            artifacts[f'{m}_{int(c*100)}']=calibrate(d.XGBoost,d.S75,d.Actual_RUL,m,c)
    pd.concat(records,ignore_index=True).to_csv(out/'development_intervals.csv',index=False)
    summary=pd.DataFrame(summaries); summary.to_csv(out/'comparison.csv',index=False)
    (out/'candidate_calibrations.json').write_text(json.dumps(artifacts,indent=2,allow_nan=False))
    print(summary[summary.Scope=='Overall'].to_string(index=False))
    print('Exploratory grouped evaluation only; official test not accessed.')
if __name__=='__main__': run()
