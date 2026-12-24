"""Paired pair resampling. Keep the entire selected universe for subset estimates."""
import os
for key in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[key]='1'
from netflow_inference import pool,np,pd,t,combinations,Path,table
out=Path('results/a3')
banner='exploratory post hoc, A2 test data already seen'
headline=[('PGDnumeric','CAPGD'),('PGD','CAPGD'),('PGD','PGDnumeric')]
def export(x,name):
    if name.startswith('p1'):x=x.assign(status=banner)
    x.to_csv(out/(name+'.csv'),index=False)
    return x
def paired(df,arms,meta,tag,contrasts=None):
    rows=[]
    for ds,x in df.groupby('dataset'):
        key=['seed','pair','source']
        w=x.pivot(index=key,columns='arm',values=['D','event'])
        assert w.index.is_unique
        if tag=='p1_common':w.loc[~w.D[arms].notna().all(axis=1),:]=np.nan
        ids=np.sort(w.index.unique('pair'))
        seeds=sorted(w.index.unique('seed'))
        m=meta[meta.source==ds].set_index('seed').loc[seeds]
        ratio=(m.sealed_pairs/m.train_pairs).mean()
        n=len(ids)
        # Same weights for every contrast, even those with missing observations.
        weights=np.random.default_rng(41).multinomial(n,np.ones(n)/n,size=10000).astype(float)
        for a,b in contrasts or combinations(arms,2):
            z=pd.DataFrame(dict(A=w.D[a],B=w.D[b],event=w.event[a]-w.event[b]))
            z.loc[z.A.isna()|z.B.isna(),['A','B']]=np.nan
            per=z.groupby(['seed','pair']).mean()
            mu=per.groupby('seed').mean().loc[seeds]
            delta=mu.A-mu.B
            draws=[]
            for s in seeds:
                mat=per.loc[s]
                weights_s=weights[:,pd.Index(ids).get_indexer(mat.index)]
                counts=weights_s@mat.notna().values.astype(float)
                draws.append((weights_s@mat.fillna(0).values)/np.where(counts,counts,np.nan))
            for s,obs,boot in list(zip(seeds,mu.values,draws))+[('all',mu.values.mean(0),np.mean(draws,axis=0))]:
                q=z if s=='all' else z.loc[s]
                res=dict(dataset=ds,a=a,b=b,seed=s,total=len(q),n=q.A.count(),events_n=q.event.count(),
                    pairs=q.dropna(subset=['A']).index.unique('pair').size,A=obs[0],B=obs[1])
                for name,fn in [('diff',lambda a,b,e:a-b),('ratio',lambda a,b,e:a/b),('event',lambda a,b,e:e)]:
                    with np.errstate(divide='ignore',invalid='ignore'):
                        y=fn(*boot.T)
                        res[name]=fn(*obs)
                    v=y[np.isfinite(y)]
                    res[name+'_invalid']=len(y)-len(v)
                    if len(v):res[name+'_lo'],res[name+'_hi']=np.quantile(v,[.025,.975])
                if s=='all' and delta.notna().all() and delta.std()>0:
                    se=delta.std()*np.sqrt(1/len(delta)+ratio)
                    res.update(se=se,test_train=ratio)
                    res['nb_lo'],res['nb_hi']=t.interval(.95,len(delta)-1,loc=delta.mean(),scale=se)
                rows.append(res)
    raw=pd.DataFrame(rows)
    export(raw[raw.seed!='all'].dropna(axis=1,how='all'),tag+'_splits')
    agg=raw[raw.seed=='all'].copy()
    pooled=[]
    for (a,b),q in agg.groupby(['a','b']):
        if len(q)!=3 or 'se' not in q or q.se.isna().any():continue
        for scale in [.1,.2]:
            for omit in ['none',*q.dataset]:
                f=q[q.dataset!=omit]
                pooled.append(dict(a=a,b=b,omit=omit,scale=scale,n=f.n.sum(),**pool(f['diff'].values,f.se.values,scale)))
    export(pd.DataFrame(pooled),tag+'_pool')
    return export(agg,tag+'_contrasts')

if __name__=='__main__':
    x=pd.read_parquet('data/a2/primary.parquet')
    print(paired(x,'PGD PGDnumeric CAPGD hybrid continuous numeric Mia Fataki'.split(),
        pd.read_csv('results/build1/splits.csv'),'p1').head())
    paired(x,'PGD PGDnumeric CAPGD hybrid continuous numeric Mia Fataki'.split(),pd.read_csv('results/build1/splits.csv'),'p1_common')
