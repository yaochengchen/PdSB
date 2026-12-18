"""Percent gaps. Original continuous TTS is kept for comparison with the paper."""
import csv, math, json, hashlib
from pathlib import Path
from statistics import NormalDist
import numpy as np

TARGETS = (.1,.05,0.)
def key(d):
    return json.dumps(d, sort_keys=True, separators=(',',':'),allow_nan=False)
def dump(path,d):
    tmp=path.with_suffix('.part')
    tmp.write_text(key(d)+'\n',encoding='utf8')
    tmp.replace(path)
def table(path,rows):
    rows=list(rows)
    if not rows: raise ValueError('Empty table '+str(path))
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def wilson(h,n,alpha=.05):
    z=NormalDist().inv_cdf(1-alpha/2)
    p=h/n
    u=z*z/n
    m=(p+u/2)/(1+u)
    d=z*math.sqrt((p*(1-p)+u/4)/n)/(1+u)
    return (0. if not h else m-d,1. if h==n else m+d)
def restart(p):
    if p<=0: return math.inf
    if p>=1: return 1.
    return math.log(.01)/math.log1p(-p)
def wall(p,r,t):
    if p<=0:return math.inf
    return t*max(1,math.ceil(restart(p)/r))
def metrics(g,t,r,target,alpha=.05):
    n=len(g)
    h=int(np.count_nonzero(g<=target+1e-12))
    lo,hi=wilson(h,n,alpha)
    return dict(target_pct=target,hits=h,n=n,p=h/n,p_low=lo,p_high=hi,
                amort_ms=1000*t/r*restart(h/n),low_ms=1000*t/r*restart(hi),
                high_ms=1000*t/r*restart(lo),wall_s=wall(h/n,r,t),
                wall_low_s=wall(hi,r,t),wall_high_s=wall(lo,r,t))
def gm(x):
    x=list(x)
    if not x: raise ValueError('No observations')
    return math.exp(sum(map(math.log,x))/len(x))
def ratio(x,y):
    if math.isinf(x) and math.isinf(y):return math.nan
    return x/y
def gap(c,ref):
    a=np.asarray(c,dtype=float)
    if ref<=0 or not np.isfinite(a).all() or not a.size:raise ValueError('bad cut or reference')
    return (ref-a)*100./ref
def describe(g):
    se=g.std(ddof=1)/math.sqrt(len(g))
    return dict(mean_pct=g.mean(),sd_pct=g.std(ddof=1),mean_low=g.mean()-1.96*se,
                mean_high=g.mean()+1.96*se,q05=np.quantile(g,.05),median=np.median(g),
                q95=np.quantile(g,.95))
def test(a,b):
    # P(a < b) + 0.5 P(tie) and one-sided asymptotic Mann-Whitney, tie corrected.
    n,m=len(a),len(b)
    b=np.sort(b)
    u=float(np.sum(np.searchsorted(b,a,'left')+np.searchsorted(b,a,'right')))/2
    counts=np.unique(np.r_[a,b],return_counts=True)[1].astype(float)
    N=n+m
    var=n*m/12*((N+1)-(counts**3-counts).sum()/(N*(N-1)))
    p=.5*math.erfc((n*m/2-u-.5)/math.sqrt(2*var)) if var>0 else 1.
    return dict(delta_pp=float(np.mean(b)-np.mean(a)),prob_superior=1-u/(n*m),p_raw=p)
def holm(rows):
    last=0.
    for i,r in enumerate(sorted(rows,key=lambda r:r['p_raw'])):
        last=max(last,min(1.,r['p_raw']*(len(rows)-i)))
        r.update(p_holm=last,family_size=len(rows))
    return rows

