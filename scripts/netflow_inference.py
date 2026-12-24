"""A1 estimands and uncertainty. All inputs are saved case and group outputs."""
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.stats import t,norm
from scipy.special import logsumexp
from scipy.optimize import brentq
from itertools import combinations
from a2_review import table

out=Path("results/a2")
local=Path("data/a2")
def bootstrap(df):
    # df already contains one equally weighted mean per (pair, split).
    wide=df.pivot(index="pair",columns="seed",values="value").sort_index()
    n=len(wide)
    if not n or wide.shape[1]!=10: return np.nan,np.nan,10000
    rng=np.random.default_rng(41)
    values=wide.fillna(0).values
    exists=wide.notna().values.astype(float)
    draws=[]
    for _ in range(100):
        w=rng.multinomial(n,np.ones(n)/n,size=100)
        denom=w@exists
        valid=(denom>0).all(1)
        draws.extend(((w[valid]@values)/denom[valid]).mean(1))
    return (*np.quantile(draws,[.025,.975]),10000-len(draws)) if draws else (np.nan,np.nan,10000)

def pool(y,se,scale):
    # Marginalize normal effects and mean analytically, integrate tau by quadrature.
    tau=np.linspace(0,2,20001)
    v=se**2+tau[:,None]**2
    prec=1+(1/v).sum(1)
    m=(y/v).sum(1)/prec
    sd=prec**-.5
    logw=-.5*((tau/scale)**2+np.log(v).sum(1)+np.log(prec)+(y**2/v).sum(1)-prec*m*m)
    logw[[0,-1]]-=np.log(2)
    w=np.exp(logw-logsumexp(logw))
    cdf=w.cumsum()
    def quantile(p):
        return brentq(lambda q: w@norm.cdf((q-m)/sd)-p,-10,10)
    return dict(mean=w@m,low=quantile(.025),high=quantile(.975),tau=w@tau,
                tau_low=np.interp(.025,cdf,tau),tau_high=np.interp(.975,cdf,tau))

def inference(cases):
    frame=cases[cases.arm.isin(["numeric","feasible"])].copy()
    idx=["dataset","seed","pair","source"]
    assert not frame.duplicated(idx+["arm"]).any()
    costs=frame.pivot(index=idx,columns="arm",values="D")
    practical=frame[frame.arm=="feasible"].set_index(idx)
    assert costs.index.equals(practical.sort_index().index)
    values={"cost":costs.numeric-costs.feasible,"practical":practical.event-practical.control}
    splits=pd.read_csv("results/build1/splits.csv")
    splitrows=[]
    rows=[]
    for contrast,series in values.items():
        for k,raw in series.rename("value").reset_index().groupby("dataset"):
            df=raw.dropna(subset=["value"])
            a=df.groupby(["seed","pair"],as_index=False).value.mean()
            d=a.groupby("seed").value.mean()
            meta=splits[splits.source==k].set_index("seed")
            for s in meta.index:
                splitrows.append(dict(dataset=k,contrast=contrast,seed=s,difference=d.get(s,np.nan),
                            pairs=int((a.seed==s).sum()),matched=int((df.seed==s).sum()),selected=int((raw.seed==s).sum()),
                            ratio=meta.loc[s,"sealed_pairs"]/meta.loc[s,"train_pairs"]))
            ratio=(meta.sealed_pairs/meta.train_pairs).mean()
            valid=len(d)==len(meta)==10 and d.std()>0 and len(raw)==len(df)
            low,high,invalid=bootstrap(raw.groupby(['seed','pair'],as_index=False).value.mean())
            r=dict(dataset=k,contrast=contrast,n=len(df),total=len(raw),R=len(d),mean=d.mean(),flow=df.value.mean(),
                ratio=ratio,rho=ratio/(1+ratio),bootstrap_low=low,bootstrap_high=high,invalid=invalid,
                status="complete" if valid else "descriptive")
            if len(d)==10 and d.std()>0:
                se=d.std()*np.sqrt(1/len(d)+ratio)
                post=t(len(d)-1,loc=d.mean(),scale=se)
                l,h=post.interval(.95)
                r.update(se=se,low=l,high=h,below=post.cdf(-.02),rope=post.cdf(.02)-post.cdf(-.02),
                         above=post.sf(.02),above05=post.sf(.05))
                if contrast=="practical" and valid:
                    r["p"]=2*min(post.cdf(.05),post.sf(.05))
            rows.append(r)
    test=pd.DataFrame(rows)
    test["holm"]=np.nan
    if "p" in test:
        p=test.p.dropna().sort_values()
        test.loc[p.index,"holm"]=np.minimum(1,np.maximum.accumulate(p.values*(3-np.arange(len(p)))))
    pd.DataFrame(splitrows).to_csv(out/"contrasts.csv",index=False)
    test.to_csv(out/"inference.csv",index=False)
    pooled=[]
    for contrast,q in test.groupby("contrast"):
        if "se" not in q or q.se.isna().any() or len(q)!=3: continue
        for scale in (.1,.2):
            for omit in ["none"]+list(q.dataset):
                a=q[q.dataset!=omit]
                pooled.append(dict(contrast=contrast,status="exploratory" if a.status.eq("complete").all() else "descriptive subset",
                                omitted=omit,scale=scale,**pool(a["mean"].values,a.se.values,scale)))
    pd.DataFrame(pooled).to_csv(out/"pooling.csv",index=False)
    return test

if __name__=="__main__":
    print(table(inference(pd.read_parquet(local/"primary.parquet"))))


