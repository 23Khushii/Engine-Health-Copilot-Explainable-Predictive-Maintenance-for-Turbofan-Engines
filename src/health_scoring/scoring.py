"""Experimental health index, not a physical health measurement."""
import numpy as np
WEIGHTS={'H0':(1,0,0),'H1':(.7,.2,.1),'H2':(.5,.3,.2),'H3':(.4,.4,.2),'H4':(.3,.3,.4)}
WEIGHTS.update({h: None for h in ('H5','H6','H7','H8')})
KEYS=['engine_id','cycle']
def score(frame, configuration='H6'):
    if configuration not in WEIGHTS or frame.empty or frame.duplicated(KEYS).any():
        raise ValueError('Invalid configuration or keys')
    out=frame.copy()
    p,l,a,t=out[['Ensemble_RUL','RUL_Lower','Anomaly_Score','Anomaly_Threshold']].to_numpy(float).T
    if not np.isfinite([p,l,a,t]).all() or ((p<0)|(p>175)|(l<0)|(l>p+1e-6)|(a<0)|(a>1)|(t<=0)|(t>=1)).any():
        raise ValueError('Invalid health inputs')
    out['RUL_Health']=100*p/175
    out['Anomaly_Health']=100*np.clip((1-a)/(1-t),0,1)
    # Threshold is the start of the penalty, not a physical failure boundary.
    out['Conservative_Health']=100*l/175
    r = out['RUL_Health'].to_numpy()
    a = out['Anomaly_Health'].to_numpy()
    u = out['Conservative_Health'].to_numpy()

    if configuration == 'H5':
        health = np.minimum(r, a)
    elif configuration == 'H6':
        health = np.minimum(r, .5*r + .3*a + .2*u)
    elif configuration == 'H7':
        health = r * (.5 + .5*a/100)
    elif configuration == 'H8':
        health = u * (.5 + .5*a/100)
    else:
        health = out[['RUL_Health','Anomaly_Health','Conservative_Health']].to_numpy() @ WEIGHTS[configuration]

    out['Health_Index'] = np.clip(health, 0, 100)
    out['Health_Status']=np.array(['Critical','Poor','Fair','Good','Healthy'])[np.minimum(4,(out.Health_Index.to_numpy()/20).astype(int))]
    out['Health_Configuration']=configuration
    return out
