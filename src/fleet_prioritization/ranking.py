"""Research-only fleet ranking; no operational maintenance authorization."""
import numpy as np
import pandas as pd
METHODS=('P0','P1','P2','P3','P4')
FIELDS=['Ensemble_RUL','RUL_Lower','Health_Index','Risk_10','Risk_25','Risk_50','Persistent_Alert']
def rank(frame, method='P1'):
    if method not in METHODS or frame.empty or frame.engine_id.isna().any() or frame.engine_id.duplicated().any():
        raise ValueError('Expected one row per engine and valid method')
    out=frame.copy()
    p,l,h,r10,r25,r50,a=out[FIELDS].to_numpy(float).T
    if not np.isfinite(out[FIELDS].to_numpy(float)).all() or ((l<0)|(p<l)|(h<0)|(h>100)|(r10<0)|(r10>r25)|(r25>r50)|(r50>100)|(~np.isin(a,[0,1]))).any():
        raise ValueError('Invalid intelligence values')
    conditions=[(r10>=50)|(p<=10),(r25>=50)|(p<=25),(r50>=50)|(p<=50),(a==1)|(l<=50)|(h<40)]
    out['Priority_Tier']=np.select(conditions,[1,2,3,4],default=5)
    out['Maintenance_Priority']=out.Priority_Tier.map({1:'Immediate',2:'Urgent',3:'Scheduled',4:'Monitor',5:'Routine'})
    out['Reason_Codes']=[';'.join([name for flag,name in zip(flags,['RISK10','RISK25','RISK50','LOWER_BOUND50','LOW_HEALTH','PERSISTENT_ANOMALY','RUL10','RUL25','RUL50']) if flag]) or 'ROUTINE' for flags in zip(r10>=50,r25>=50,r50>=50,l<=50,h<40,a==1,p<=10,p<=25,p<=50)]
    out['Composite_Urgency']=.5*r25+.2*r10+.15*r50+.15*(100-h)
    keys={'P0':['Ensemble_RUL'],'P1':['RUL_Lower','Ensemble_RUL'],'P2':['Health_Index'],'P3':['Risk_10','Risk_25','Risk_50','Ensemble_RUL'],'P4':['Priority_Tier','Composite_Urgency','RUL_Lower','Ensemble_RUL']}[method]
    out=out.sort_values(keys+['engine_id'],ascending=[k not in ['Risk_10','Risk_25','Risk_50','Composite_Urgency'] for k in keys]+[True]).reset_index(drop=True)
    out['Fleet_Rank']=np.arange(1,len(out)+1); out['Ranking_Method']=method
    return out

def allocate(ranked, capacity):
    if isinstance(capacity,bool) or not isinstance(capacity,(int,np.integer)) or not 0<=capacity<=len(ranked): raise ValueError('Invalid capacity')
    out=ranked.copy(); out['Selected_For_Review']=out.Fleet_Rank<=capacity
    return out
