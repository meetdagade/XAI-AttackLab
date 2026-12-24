"""Independently re-encode the full deployed matrices. Never call fitted models."""
from a4_reduce import Path,pd,np,sha,read,export,local,out,names
from a4_split import pair_ids,drawdir
from a4_source import previous,numeric_ips,art
from a3_split import encode
from itertools import combinations

def compare(x,m,t):
    groups=[]
    for a in range(3):
        u=x.loc[m.index[m.partition==a]]
        raw=np.ascontiguousarray(u[t['raw']].to_numpy(float))
        raw[raw==0]=0
        ids=set(map(bytes,raw))
        assert len(ids)==len(u)
        models=set()
        for j in range(0,len(u),8192):
            models.update(map(bytes,encode(u.iloc[j:j+8192],t)[0]))
        assert len(models)==len(u)
        groups.append((set(pair_ids(u)),ids,models))
    row={}
    labels=['train','validation','test']
    for i,g in enumerate(groups):row[labels[i]+'_pairs']=len(g[0])
    for i,j in combinations(range(3),2):
        for label,a,b in zip(['pair','raw','encoded'],groups[i],groups[j]):
            n=len(a&b)
            assert n==0
            row[labels[i]+'_'+labels[j]+'_'+label]=n
    return row

def main():
    rows=[]
    for k,ds in names.items():
        x=pd.read_parquet(drawdir(k)/'pool.parquet')
        old=set()
        for folder in previous(k):
            old.update(pair_ids(numeric_ips(pd.read_parquet(folder/'pool.parquet',columns=art[0]))))
            assert x.index.intersection(pd.read_parquet(folder/'draw.parquet',columns=[]).index).empty
        ever=set()
        tested=set()
        ids=set()
        for s in range(66,81):
            d=local/k/str(s)
            m=pd.read_parquet(d/'manifest.parquet').query('removed_round==-1')
            assert np.array_equal(m.pair,pair_ids(x.loc[m.index]))
            t=read(d/'transform0.json')
            row=compare(x,m,t)
            q=m[m.partition==2]
            pairs=set(q.pair)
            coverage=read(local/'test/primary'/k/str(s)/'coverage.json')
            chosen=set(map(int,coverage['pairs']))
            selected=set(map(int,coverage['pairs'].values()))
            assert selected==set(q.loc[list(chosen)].pair)
            if k!='0':assert not old&set(m.pair)
            assert q.loc[list(chosen)].pair.value_counts().max()<=20
            rows.append(dict(dataset=ds,seed=s,label='exploratory' if k=='0' else 'confirmatory',
                **row,selected_cases=len(chosen),selected_pairs=len(selected),prior_pool_pairs_in_test=len(old&pairs),
                prior_pool_pairs_selected=len(old&selected),test_pairs_seen_in_earlier_A4_tests=len(tested&pairs),
                selected_pairs_seen_in_earlier_A4_samples=len(ever&selected),selected_ids_seen_in_earlier_A4_samples=len(ids&chosen)))
            tested.update(pairs)
            ever.update(selected)
            ids.update(chosen)
            print(ds,s,len(selected),flush=True)
    z=pd.DataFrame(rows)
    reported=pd.read_csv(out/'pair_support.csv')
    matched=z.merge(reported[(reported.period=='A4')&(reported.seed!='all')].astype({'seed':int}),on=['dataset','seed'],validate='one_to_one')
    assert len(matched)==len(z) and (matched.selected_pairs==matched.pairs).all()
    export(z,'split_audit')
if __name__=='__main__':main()
