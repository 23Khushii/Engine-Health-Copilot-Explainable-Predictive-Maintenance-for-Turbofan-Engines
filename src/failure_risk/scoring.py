"""Heuristic urgency scores, not probabilities."""
import numpy as np
HORIZONS=(10,25,50)
METHODS=('R0','R1','R2','R3')
FEATURES=['Ensemble_RUL','RUL_Lower','RUL_Upper','Anomaly_Health','Health_Index','Persistent_Alert']
def features(frame):
    x=frame[FEATURES].to_numpy(float)
    if not len(x) or not np.isfinite(x).all() or ((x[:,1]<0)|(x[:,1]>x[:,0])|(x[:,0]>x[:,2])|(x[:,3:5]<0).any(axis=1)|(x[:,3:5]>100).any(axis=1)|(~np.isin(x[:,5],[0,1]))).any():
        raise ValueError('Invalid risk inputs')
    return x

def score(frame, method='R2'):
    if method not in METHODS or frame.duplicated(['engine_id','cycle']).any(): raise ValueError('Invalid method or keys')
    p,l,u,a,h,alert=features(frame).T
    out=frame.copy()
    for horizon in HORIZONS:
        # Linear urgency ramp across the interval, not a CDF.
        base=np.clip((horizon-l)/np.maximum(u-l,1e-9),0,1)
        base=np.where(u==l,(p<=horizon).astype(float),base)
        if method=='R0': r=(p<=horizon).astype(float)
        elif method=='R1': r=base
        elif method=='R2': r=base+(1-base)*(.15*alert+.10*(1-a/100))*base
        else: r=base+(1-base)*(.15*alert+.25*(1-h/100))*base
        out[f'Risk_{horizon}']=100*r
    for horizon in HORIZONS:
        out[f'Risk_Category_{horizon}']=np.select([out[f'Risk_{horizon}']>=80,out[f'Risk_{horizon}']>=60,out[f'Risk_{horizon}']>=40,out[f'Risk_{horizon}']>=20],['Critical','High','Moderate','Low'],default='Minimal')
    values=out[[f'Risk_{h}' for h in HORIZONS]].to_numpy()
    if not np.isfinite(values).all() or (values<0).any() or (values>100).any() or (np.diff(values,axis=1)<-1e-10).any():
        raise ValueError('Invalid risk outputs')
    out['Risk_Method']=method
    return out

    # end of original implementation
