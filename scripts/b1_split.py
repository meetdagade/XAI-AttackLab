"""Split construction is the only stage that handles allocation to sealed IDs."""
import sys, json, socket
import numpy as np
import pandas as pd
from b1_source import art,times,root,sha,save

parts=["train","validation","sealed"]
codes=["PROTOCOL","L7_PROTO"]

def fit(x,v):
    omitted=times+["Attack","Label","families"]+sum([a for j,a in enumerate(art) if not (v>>j)&1],[])
    cols=[c for c in x if c not in omitted]
    num=[c for c in cols if c not in codes]
    sd=x[num].std(ddof=0)
    num=sd[sd>0].index.tolist()
    levels={c:sorted(x[c].unique().tolist()) for c in codes}
    return dict(mu=x[num].mean().to_dict(),sd=sd[num].to_dict(),levels=levels,
                features=[c for c in cols if c in num+codes],raw=cols)

def encode(x,t):
    num=list(t["mu"])
    a=((x[num]-pd.Series(t["mu"]))/pd.Series(t["sd"])).to_numpy(np.float32)
    names=num.copy()
    blocks=[a]
    for c,levels in t["levels"].items():
        z=pd.Index(levels).get_indexer(x[c])
        blocks.append(np.eye(len(levels)+1,dtype=np.float32)[z])
        names += [c]*(len(levels)+1)
    out=np.ascontiguousarray(np.column_stack(blocks))
    assert np.isfinite(out).all()
    out[out==0]=0
    return out,names

def allocate(x,seed):
    a,b=x[art[0]].to_numpy(np.uint64).T
    pair=np.minimum(a,b)<<32 | np.maximum(a,b)
    group,values=pd.factorize(pair,sort=True)
    families=pd.get_dummies(x.Attack,dtype=int)
    counts=np.column_stack([np.bincount(group)]+[np.bincount(group,weights=families[c]) for c in families])
    order=np.random.default_rng(seed).permutation(len(values))
    order=order[np.argsort(-counts[order,0],kind="stable")]
    scaled=counts/counts.sum(0)
    deficits=np.tile(np.array([-.6,-.2,-.2])[:,None],(1,counts.shape[1]))
    assignment=np.empty(len(values),int)
    for g in order:
        # Common quadratic term cancels across the three choices.
        i=np.argmin(deficits@scaled[g])
        assignment[g]=i
        deficits[i]+=scaled[g]
    return pair,assignment[group]

def overlap(ids,p):
    sets=[set(ids[p==i]) for i in range(3)]
    return [[len(a&b) for b in sets] for a in sets]

def row_ids(a):
    # Hash table resolves collisions by exact byte equality.
    return pd.factorize(pd.Series(list(map(bytes,a)),dtype=object),sort=False)[0]

def split(df,k,seed):
    d=root/k/str(seed)
    d.mkdir(exist_ok=True)
    if (d/"audit.json").exists(): return
    pair,p=allocate(df,seed)
    manifest=pd.DataFrame(dict(pair=pair,partition=p,removed_round=-1,variants=0),index=df.index)
    idx=np.argsort(p,kind="stable")
    history=[]
    while True:
        x=df.iloc[idx]
        part=p[idx]
        tr=x.iloc[:(part==0).sum()]
        if not len(tr): raise ValueError("empty training partition")
        masks=np.zeros(len(x),int)
        audit={"pairs":overlap(pair[idx],part)}
        for v in range(8):
            t=fit(tr,v)
            ids=row_ids(encode(x,t)[0])
            masks[pd.Series(ids).duplicated().values]|=1<<v
            audit[f"encoded{v}"]=overlap(ids,part)
            raw=x[t["raw"]].to_numpy(np.float64,copy=True)
            raw[raw==0]=0
            audit[f"raw{v}"]=overlap(row_ids(np.ascontiguousarray(raw)),part)
            save(d/f"transform{v}.json",t)
        history.append(audit)
        if not masks.any(): break
        drop=x.index[masks>0]
        manifest.loc[drop,"removed_round"]=len(history)
        manifest.loc[drop,"variants"]=masks[masks>0]
        idx=idx[masks==0]
    manifest.to_parquet(d/"manifest.parquet")
    stats={}
    invalid=[]
    for i,name in enumerate(parts):
        q=x.loc[part==i]
        stats[name]=dict(rows=len(q),fraction=len(q)/len(x),pairs=audit["pairs"][i][i],
                         labels=q.Label.value_counts().to_dict(),families=q.Attack.value_counts().to_dict())
        if q.Label.nunique()!=2: invalid.append(name+" class missing")
        if i<2: q.to_parquet(d/f"{name}.parquet")
    for c,m in audit.items():
        if np.triu(m,1).sum(): invalid.append(c+" overlap")
    save(d/"audit.json",dict(seed=seed,stats=stats,removed=len(df)-len(x),history=history,invalid=invalid,
         hashes={p.name:sha(p) for p in [*d.glob("*.parquet"),*d.glob("transform*.json")]}))
    print(k,seed,len(x),invalid,flush=True)

if __name__=="__main__":
    for k in sys.argv[1:]:
        path=root/k/"pool.parquet"
        assert sha(path)==json.loads((root/k/"counts.json").read_text())["pool"]
        df=pd.read_parquet(path).sort_index()
        for c in art[0]:
            df[c]=df[c].map({s:int.from_bytes(socket.inet_aton(s),"big") for s in df[c].unique()}).astype("uint32")
        for seed in range(41,51): split(df,k,seed)

