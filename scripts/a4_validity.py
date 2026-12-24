"""Score-free distances to real training inputs and held-out relation checks."""
from a4_reduce import read,export,local,out,pd,np,Path,sha,save,C,N,names
from a4_source import root,numeric_ips
from a4_split import drawdir
from a3_engine import rules,extra,schema,validate,encode
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

def one(folder,period,k,s):
    d=(local if period=='A4' else root)/k/str(s)
    dest=local/'validity'/period/k/str(s)
    dest.mkdir(parents=True,exist_ok=True)
    cache=dest/'done.json'
    digest=sha(folder/'done.json')
    if cache.exists():
        rec=read(cache)
        if rec['code']==sha(Path(__file__)) and rec['digest']==digest and rec['distances']==sha(dest/'distances.parquet'):
            return rec['checks'],pd.read_parquet(dest/'distances.parquet')
    for f,h in read(folder/'done.json').items():assert sha(folder/f)==h
    audit=read(d/'audit.json')
    for f in ['manifest.parquet','transform0.json','train.parquet']:assert sha(d/f)==audit['hashes'][f]
    m=pd.read_parquet(d/'manifest.parquet').query('partition==2 and removed_round==-1')
    src=drawdir(k) if period=='A4' else d.parent
    assert sha(src/'pool.parquet')==read(src/'counts.json')['pool']
    real=pd.read_parquet(src/'pool.parquet').loc[m.index]
    if period=='A3':real=numeric_ips(real)
    meta=dict(period=period,dataset=names[k],seed=s)
    masks=rules(real[schema].to_numpy(float))
    assert set(extra)<=set(masks)
    basic=np.logical_and.reduce([v for c,v in masks.items() if c not in extra])
    extended=np.logical_and.reduce(list(masks.values()))
    assert np.array_equal(basic,validate(real)) and np.array_equal(extended,validate(real,extra))
    masks.update(all_primary=basic,all_extended=extended)
    checks=[dict(**meta,relation=c,scope='extended' if c in extra+['all_extended'] else 'primary',
                 rows=len(v),passed=int(v.sum()),failed=int((~v).sum())) for c,v in masks.items()]
    t=read(d/'transform0.json')
    x=encode(pd.read_parquet(d/'train.parquet'),t)[0]
    raw=[]
    records=[]
    for i,pair in read(folder/'coverage.json')['pairs'].items():
        with np.load(folder/(i+'.npz')) as z:
            assert np.array_equal(z['raw'],real.loc[int(i),schema].to_numpy(float))
            for arm,key in [('real','raw'),(N,N+'_return'),(C,C+'_return')]:
                if key not in z:continue
                raw.append(z[key])
                records.append(dict(**meta,source=int(i),pair=pair,arm=arm))
    y=encode(pd.DataFrame(raw,columns=schema),t)[0]
    tree=cKDTree(x)
    distance,index=tree.query(y,k=1,eps=0,p=2)
    assert np.allclose(distance,np.linalg.norm(x[index].astype(float)-y,axis=1))
    assert np.allclose(distance[:3],cdist(y[:3],x).min(1))
    df=pd.DataFrame(records).assign(distance=distance)
    assert (df.loc[df.arm=='real','distance']>0).all()
    df.to_parquet(dest/'distances.parquet')
    save(cache,dict(checks=checks,code=sha(Path(__file__)),digest=digest,distances=sha(dest/'distances.parquet')))
    print(meta,len(df),flush=True)
    return checks,df

def main():
    distances=[]
    relations=[]
    for period,receipt in [('A3',root/'test/complete.json'),('A4',local/'test/primary_complete.json'),
                           ('A4',local/'test/unsw/primary_complete.json')]:
        for file,h in read(receipt).items():
            path=Path(file)
            assert sha(path)==h
            r,df=one(path.parent,period,path.parent.parent.name,int(path.parent.name))
            distances.append(df)
            relations.extend(r)
    q=pd.DataFrame(relations)
    q['rate']=q.passed/q.rows
    export(q,'relation_splits')
    g=q.groupby(['period','dataset','scope','relation'])
    a=g[['rows','passed','failed']].sum().join(g.rate.min().rename('minimum_split_rate')).reset_index()
    a['rate']=a.passed/a.rows
    export(a,'relations')
    w=pd.concat(distances,ignore_index=True).pivot(index=['period','dataset','seed','pair','source'],columns='arm',values='distance')
    w.to_parquet(local/'distances.parquet')
    for by,tag in [(['period','dataset','seed'],'naturalness_splits'),(['period','dataset'],'naturalness')]:
        rows=[]
        for values,u in w.groupby(level=by):
            for arm in [N,C]:
                z=u[['real',arm]].dropna()
                delta=z[arm]-z.real
                stats=z.groupby(level=['seed','pair']).mean().groupby(level='seed').mean().mean()
                rows.append(dict(**dict(zip(by,values)),arm=arm,total=len(u),paired=len(z),real_mean=stats.real,
                    output_mean=stats[arm],delta_mean=stats[arm]-stats.real,ratio_means=stats[arm]/stats.real,
                    real_median=z.real.median(),output_median=z[arm].median(),median_delta=delta.median(),
                    farther=(delta>0).mean(),real_q95=z.real.quantile(.95),output_q95=z[arm].quantile(.95)))
        export(pd.DataFrame(rows),tag)
if __name__=='__main__':main()
