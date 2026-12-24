"""Paired inference for repeated model fits and clustered case measurements."""
import os
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[key]='1'
import numpy as np
import pandas as pd
from scipy.stats import t
from pathlib import Path
from a4_census import local,out
B=10000
P,N,F,C,E,R='PGD PGDnumeric PGDnumeric-frozen-blocks CAPGD CAPGD-extended RS+repair'.split()

def fieller(x,y,q):
    """Solve (xbar - r*ybar)^2 <= t^2 Var(xbar - r*ybar)."""
    u,v=x.mean(),y.mean()
    cov=np.cov(x,y)*q*q/len(x)
    a=v*v-cov[1,1]
    b=2*(cov[0,1]-u*v)
    c=u*u-cov[0,0]
    nan=np.nan
    if not np.isfinite([a,b,c]).all():return 'undefined',nan,nan
    if a==0:
        if b==0:return ('all' if c<=0 else 'empty'),nan,nan
        return ('left',-np.inf,-c/b) if b>0 else ('right',-c/b,np.inf)
    disc=b*b-4*a*c
    if disc<0:return ('all' if a<0 else 'empty'),nan,nan
    lo,hi=sorted([(-b+s*np.sqrt(disc))/(2*a) for s in [-1,1]])
    return ('bounded' if a>0 else 'outside'),lo,hi

def draws(per):
    """Return split means and paired bootstrap matrices. Each split occurrence gets fresh weights."""
    ids=per.index.unique('pair').sort_values()
    mat=[q.droplevel(0) for _,q in per.groupby(level=0)]
    n=len(mat)
    select=np.random.default_rng(41).integers(n,size=(B,n))
    mu=np.stack([q.mean().to_numpy() for q in mat])
    split=mu[select].mean(1)
    joint=np.zeros_like(split)
    nested=np.zeros_like(split)
    rng=np.random.default_rng(41)
    # Same pair multiplicities as A3 across all appearances and all arms.
    weights=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=B).astype(np.int32)
    inner=np.random.default_rng([41,1])
    def estimate(w,x):
        count=w@np.isfinite(x).astype(float)
        return (w@np.nan_to_num(x))/np.where(count>0,count,np.nan)
    for j,q in enumerate(mat):
        x=q.to_numpy()
        joint+=estimate(weights[:,ids.get_indexer(q.index)].astype(float),x)/n
        index=np.nonzero(select==j)[0]
        m=len(q)
        w=inner.multinomial(m,np.full(m,1/m),size=len(index)).astype(float)
        np.add.at(nested,index,estimate(w,x)/n)
    return mu,dict(split=split,nested=nested,pair=joint)

def decision(v):
    if v['n']!=v['total'] or not np.isfinite([v['estimate'],v['nested_lo'],v['nested90_lo'],v['nested90_hi']]).all():return 'withheld'
    if v['nested_lo']>1.1:return 'material'
    if v['nested90_lo']>=.9 and v['nested90_hi']<=1.1:return 'equivalent'
    return 'inconclusive'

def infer(w,meta,group_ratio=None,plateau=False):
    """w indexed by seed, pair, source. Preserve the complete case universe for each contrast."""
    specs=[]
    columns={}
    def add(name,a,b=None):
        if b is None:b=pd.Series(1.,index=a.index)
        ok=a.notna()&b.notna()
        columns[name+'_x']=a.where(ok)
        columns[name+'_y']=b.where(ok)
        specs.append((name,int(ok.sum()),w.index[ok].unique('pair').size))
    if plateau:
        q=w[[80,320,1280]].dropna().reindex(w.index)
        add('gain_80_320',q[320]-q[80])
        add('gain_320_1280',q[1280]-q[320])
        add('late_ratio',q[1280],q[320])
    else:
        add('R_int',w[N],w[C])
        add('R_cont',w[P],w[C])
        q=w[[P,N,F,C]].dropna().reindex(w.index)
        tot=q[P]-q[C]
        add('total',tot)
        for k,a,b in [('integrality',P,N),('freeze',N,F),('remaining',F,C)]:
            add(k,q[a]-q[b])
            add(k+'_share',q[a]-q[b],tot)
        add('repair_minus_CAPGD',w[R]-w[C])
        if E in w:add('CAPGD_minus_extended',w[C]-w[E])
    per=pd.DataFrame(columns).groupby(level=['seed','pair']).mean()
    mu,boot=draws(per)
    n=len(mu)
    result=[]
    for j,(name,count,pairs) in enumerate(specs):
        x,y=mu[:,2*j:2*j+2].T
        ratio=name.startswith('R_') or name.endswith('_share') or name=='late_ratio'
        with np.errstate(divide='ignore',invalid='ignore'):
            point=x.mean()/y.mean()
            samples=dict(empirical=x/y,**{k:a[:,2*j]/a[:,2*j+1] for k,a in boot.items()})
            linear=(x-point*y)/y.mean()
        if not np.isfinite(point):point=np.nan
        row=dict(**meta,measure=name,splits=n,total=len(w),n=count,pairs=pairs,numerator=x.mean(),denominator=y.mean(),
                 estimate=point,draws=B)
        for method,z in samples.items():
            v=z[np.isfinite(z)]
            row[method+'_invalid']=len(z)-len(v)
            for suffix,level in [('',.95),('90',.90)]:
                low,high=np.quantile(v,[(1-level)/2,(1+level)/2]) if len(v) else (np.nan,np.nan)
                row[method+suffix+'_lo']=low
                row[method+suffix+'_hi']=high
        for suffix,level in [('',.95),('90',.90)]:
            critical=t.ppf((1+level)/2,n-1)
            half=critical*np.std(linear,ddof=1)/np.sqrt(n)
            row['t'+suffix+'_lo'],row['t'+suffix+'_hi']=point-half,point+half
            if ratio:
                tag='fieller'+suffix
                row[tag+'_set'],row[tag+'_lo'],row[tag+'_hi']=fieller(x,y,critical)
            if group_ratio is not None and name=='total':
                half=critical*np.std(x,ddof=1)*np.sqrt(1/n+group_ratio)
                row['nb'+suffix+'_lo'],row['nb'+suffix+'_hi']=point-half,point+half
        if name in ['R_int','R_cont']:row['decision']=decision(row)
        if name=='late_ratio':
            row['plateau']='withheld' if count<len(w) or not np.isfinite(point) else ('yes' if row['nested90_lo']>=.9 and row['nested90_hi']<=1.1 else 'not established')
        result.append(row)
    if not plateau:
        z={a['measure']:a['estimate'] for a in result}
        assert np.isclose(sum(z[k] for k in ['integrality','freeze','remaining']),z['total'],equal_nan=True)
        if np.isfinite(z['total']) and z['total']!=0:assert np.isclose(sum(v for k,v in z.items() if k.endswith('_share')),1)
    return result
