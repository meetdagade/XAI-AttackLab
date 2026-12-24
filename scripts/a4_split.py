"""Construct repeated grouped splits without reading model predictions."""
from a4_source import previous,local,names,pd,np,art,sha,save,json,sys
from a3_split import fit,overlap,row_ids,parts
from a4_census import out

def drawdir(k):
    return local/k/('repeat' if k=='0' else 'strict')

def pair_ids(x):
    a,b=x[art[0]].to_numpy(np.uint64).T
    return (np.minimum(a,b)<<32)|np.maximum(a,b)

def allocate(x,seed):
    pair=pair_ids(x)
    g,values=pd.factorize(pair,sort=True)
    n=len(values)
    pos=np.bincount(g,weights=x.Label)
    cap=np.minimum(20,pos)
    neg=np.bincount(g)-pos
    rng=np.random.default_rng(seed)
    best=None
    target=np.array([.6,.2,.2])
    for _ in range(128):
        a=rng.choice(3,n,p=target)
        y,z,u=[np.bincount(a,weights=v,minlength=3) for v in (pos,neg,cap)]
        if min(y.min(),z.min())<=0:continue
        loss=sum(np.sum((v/v.sum()-target)**2) for v in [y,z,u])+max(0,260-u[2])/260
        if best is None or loss<best[0]:best=loss,a
    if best is None:raise ValueError('Cannot populate all partitions')
    return pair,best[1][g]

def packed(x,t):
    # One-hot equality iff category indices (including unknown) coincide.
    cols=list(t['mu'])
    z=((x[cols]-pd.Series(t['mu']))/pd.Series(t['sd'])).to_numpy(np.float32)
    a=np.ascontiguousarray(np.column_stack([z]+[pd.Index(v).get_indexer(x[c]).astype(np.float32) for c,v in t['levels'].items()]))
    assert np.isfinite(a).all()
    a[a==0]=0
    return list(map(bytes,a))

def split(x,prior,k,s):
    d=local/k/str(s)
    d.mkdir(exist_ok=True)
    if (d/'audit.json').exists():return
    pair,p=allocate(x,s)
    m=pd.DataFrame(dict(pair=pair,partition=p,removed_round=-1),index=x.index)
    ix=np.argsort(p,kind='stable')
    history=[]
    while True:
        f=x.iloc[ix]
        a=p[ix]
        t=fit(f[a==0],0)
        old=set()
        for v in prior:
            for j in range(0,len(v),40000):old.update(packed(v.iloc[j:j+40000],t))
        ids=packed(f,t)
        match=np.fromiter((v in old for v in ids),bool)
        del old
        dup=pd.Series(ids).duplicated().values
        history.append(dict(previous_encoded=int(match.sum()),duplicates=int(dup.sum())))
        drop=match|dup
        if not drop.any():break
        m.loc[f.index[drop],'removed_round']=len(history)
        ix=ix[~drop]
    audit=dict(pairs=overlap(pair[ix],a),encoded=overlap(pd.factorize(pd.Series(ids))[0],a),
               raw=overlap(row_ids(np.ascontiguousarray(f[t['raw']].to_numpy(float))),a))
    assert all(np.triu(v,1).sum()==0 for v in audit.values())
    assert not f.duplicated(t['raw']).any()
    stats={}
    for j,name in enumerate(parts):
        q=f[a==j]
        assert q.Label.nunique()==2
        stats[name]=dict(rows=len(q),pairs=audit['pairs'][j][j],positive=int(q.Label.sum()),
                         capacity=int(q.groupby(pair[ix][a==j]).Label.sum().clip(upper=20).sum()))
        if j<2:q.to_parquet(d/(name+'.parquet'))
    m.to_parquet(d/'manifest.parquet')
    save(d/'transform0.json',t)
    save(d/'audit.json',dict(dataset=names[k],seed=s,invalid=[],stats=stats,overlap=audit,
        history=history,removed=len(x)-len(f),hashes={p.name:sha(p) for p in [*d.glob('*.parquet'),d/'transform0.json']}))
    print(k,s,stats['sealed'],history,flush=True)

def prepare(k):
    folder=drawdir(k)
    record=json.loads((folder/'counts.json').read_text())
    assert sha(folder/'pool.parquet')==record['pool']
    x=pd.read_parquet(folder/'pool.parquet').sort_index()
    fields=fit(x,0)['raw']
    prior=[pd.read_parquet(p/'pool.parquet',columns=fields) for p in previous(k)]
    for v in prior:assert x[fields].merge(v,on=fields).empty
    for s in range(66,81):split(x,prior,k,s)

if __name__=='__main__':
    for k in sys.argv[1:]:prepare(k)
