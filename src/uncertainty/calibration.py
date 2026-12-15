import numpy as np

METHODS = ('U0','U1','U2','U3')
LEVELS = (.8,.9,.95)

def quantile(x, coverage):
    x = np.sort(np.asarray(x, dtype=float))
    if not len(x) or not np.isfinite(x).all() or not 0 < coverage < 1:
        raise ValueError('Invalid calibration scores or coverage')
    # Finite empirical order statistic; not a formal conformal guarantee.
    return float(x[min(len(x), int(np.ceil((len(x)+1)*coverage)))-1])

def inputs(x, l):
    x,l = np.asarray(x,float),np.asarray(l,float)
    if x.ndim != 1 or x.shape != l.shape or not np.isfinite(x).all() or not np.isfinite(l).all() or np.any((x<0)|(x>175)|(l<0)|(l>175)):
        raise ValueError('Invalid component predictions')
    return .55*x+.45*l, 1+np.abs(x-l)/10

def calibrate(x,l,y,method,coverage):
    p,s = inputs(x,l); y=np.asarray(y,float)
    if y.shape != p.shape or not np.isfinite(y).all() or np.any(y<0) or method not in METHODS or coverage not in LEVELS:
        raise ValueError('Invalid calibration input')
    r=y-p
    def symmetric(a):
        q=quantile(np.abs(a),coverage); return [q,q]
    if method=='U1':
        tail=(1+coverage)/2
        widths=[max(0,quantile(-r,tail)),max(0,quantile(r,tail))]
    elif method=='U3': widths=symmetric(r/s)
    else: widths=symmetric(r)
    groups={}
    if method=='U2':
        for i in range(3):
            mask=np.digitize(p,[50,100])==i
            groups[str(i)]=symmetric(r[mask]) if mask.sum()>=40 else widths
    return dict(method=method,coverage=coverage,widths=widths,groups=groups)

def intervals(x,l,artifact):
    p,s=inputs(x,l); w=np.tile(artifact['widths'],(len(p),1)).astype(float)
    if artifact['method']=='U2':
        for i in range(3): w[np.digitize(p,[50,100])==i]=artifact['groups'][str(i)]
    if artifact['method']=='U3': w*=s[:,None]
    return p,np.maximum(0,p-w[:,0]),p+w[:,1]
