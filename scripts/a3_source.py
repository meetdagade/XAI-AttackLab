"""Source preparation only. No model or explainer reads this pool."""
from pathlib import Path
from collections import defaultdict
from array import array
import io, sys, json, hashlib, zipfile
import numpy as np
import pandas as pd

base=Path("data/netflow_v3")
root=Path("data/a3")
art=[["IPV4_SRC_ADDR","IPV4_DST_ADDR"],["L4_SRC_PORT","L4_DST_PORT"],["MIN_TTL","MAX_TTL"]]
times=["FLOW_START_MILLISECONDS","FLOW_END_MILLISECONDS"]

def sha(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()

def save(p,d):
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(d,indent=2,default=int))
    tmp.replace(p)

def parse(buf):
    return pd.read_csv(buf,float_precision="round_trip")

def prepare(k):
    dest=root/k
    dest.mkdir(exist_ok=True)
    meta=json.loads((base/f"{k}.sample.json").read_text())
    pin=Path("DATA_SCOUT.md").read_text()
    archive=base/f"{k}.zip"
    scout=base/f"{k}.csv"
    for p,h in [(archive,meta["zip_sha256"]),(scout,meta["sample_sha256"])]:
        assert sha(p)==h and h in pin
    if (dest/"counts.json").exists(): return
    old=Path("data/build1")/k/"draw.parquet"
    prior=set(pd.read_parquet(old).index)
    oldbuf=io.BytesIO()
    dev=parse(scout)
    full=list(dev.columns[:-2])
    primary=[c for c in full if c not in times+sum(art,[])]
    # Narrow exact comparisons by the two integer timestamps.
    index=defaultdict(list)
    for i,t in enumerate(zip(dev.iloc[:,0],dev.iloc[:,1])): index[t].append(i)
    tokens=set(line.rsplit(b",",2)[0] for line in scout.read_bytes().splitlines()[1:])
    strata=defaultdict(lambda:array("I"))
    excluded=array("I")
    uncertain=[]
    def flush():
        if not uncertain: return
        check=parse(io.BytesIO(header+b"".join(row for _,row,_ in uncertain)))
        for j,(n,row,t) in enumerate(uncertain):
            a=check.iloc[j]
            if any(all(a[c]==dev.at[i,c] or (pd.isna(a[c]) and pd.isna(dev.at[i,c])) for c in full) for i in index[t]):
                excluded.append(n)
            else: strata[tuple(row.rstrip().rsplit(b",",2)[1:])].append(n)
        uncertain.clear()
    with zipfile.ZipFile(archive) as z:
        with z.open(meta["member"]) as f:
            header=f.readline()
            oldbuf.write(header)
            for n,row in enumerate(f,1):
                if n in prior:
                    oldbuf.write(row)
                    continue
                a,b,_=row.split(b",",2)
                t=int(a),int(b)
                prefix,y,family=row.rstrip(b"\r\n").rsplit(b",",2)
                if t not in index: strata[y,family].append(n)
                elif prefix in tokens: excluded.append(n)
                else:
                    uncertain.append((n,row,t))
                    if len(uncertain)>=10000: flush()
            flush()
        assert n==meta["rows"] and np.isin(np.load(base/f"{k}.rows.npy"),excluded).all()
        np.save(dest/"scout_full.npy",np.sort(excluded))
        keys=sorted(strata)
        counts=np.array([len(strata[s]) for s in keys])
        cap=min(300000,counts.sum())
        quota=(counts-1)*(cap-len(keys))/(counts.sum()-len(keys))
        seats=1+quota.astype(int)
        seats[np.argsort(-(quota%1),kind="stable")[:cap-seats.sum()]]+=1
        rng=np.random.default_rng(61)
        ids=np.sort(np.concatenate([rng.choice(np.sort(strata[s]),m,replace=False) for s,m in zip(keys,seats)]))
        del strata,index,tokens
        buf=io.BytesIO(header)
        buf.seek(0,2)
        it=iter(ids.tolist())
        nxt=next(it)
        with z.open(meta["member"]) as f:
            next(f)
            for i,row in enumerate(f,1):
                if i==nxt:
                    buf.write(row)
                    nxt=next(it,None)
        assert nxt is None
    oldbuf.seek(0)
    oldrows=parse(oldbuf)
    assert len(oldrows)==len(prior) and prior.isdisjoint(ids.tolist())
    dev=pd.concat([dev,oldrows],ignore_index=True)
    del oldbuf,oldrows
    buf.seek(0)
    x=parse(buf)
    x.index=pd.Index(ids,name="source")
    log=x[["Label","Attack"]].copy()
    log["reason"]="retain"
    def drop(mask,reason):
        nonlocal x
        log.loc[x.index[mask],"reason"]=reason
        x=x.loc[~mask].copy()
    drop(x.isna().any(axis=1)|~np.isfinite(x.select_dtypes("number")).all(axis=1),"incomplete")
    combined=pd.concat([dev[primary],x[primary]],ignore_index=True)
    match=combined.duplicated(keep=False)
    # Only count cross-source matches, never within-pool duplicates here.
    lookup=dev.loc[match.iloc[:len(dev)].values,primary].drop_duplicates()
    matched=x[primary].reset_index().merge(lookup,on=primary)["source"]
    drop(x.index.isin(matched),"development_primary")
    del combined,dev
    for cols,name in [(full,"full"),(primary,"primary")]:
        g=x.groupby(cols,sort=False)
        log.loc[x.index,name+"_family_conflict"]=(g.Attack.transform("nunique")>1)
        mask=g.Label.transform("nunique")>1
        if name=="full": full_conflict=mask
        else: primary_conflict=mask
    drop(full_conflict,"full_conflict")
    drop(primary_conflict.loc[x.index],"primary_conflict")
    dup=x.duplicated(primary,keep=False)
    x["families"]=x.Attack
    if dup.any():
        x.loc[dup,"families"]=x[dup].groupby(primary,sort=False).Attack.transform(lambda s:"|".join(sorted(set(s))))
    drop(x.duplicated(primary),"duplicate")
    log.to_parquet(dest/"draw.parquet")
    x.to_parquet(dest/"pool.parquet")
    save(dest/"counts.json",dict(previous=sha(old),id_overlap=0,source=n,scout_full=len(excluded),draw=len(ids),reasons=log.reason.value_counts().to_dict(),
         family_conflicts={c:log[c].sum() for c in log if c.endswith("conflict")},pool=sha(dest/"pool.parquet"),archive=meta["zip_sha256"],sample=meta["sample_sha256"]))
    print(k,"prepared",len(x),flush=True)

if __name__=="__main__":
    for key in sys.argv[1:]: prepare(key)
