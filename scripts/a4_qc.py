"""Score-free reconciliation of source counts, pairing, and inferential outputs."""
from a4_reduce import read,export,local,out,pd,np,Path,sha,C,N,P,F,E,R,names
from a4_split import drawdir

def csv(key):return pd.read_csv(out/f'{key}.csv')
def main():
    rows=[]
    for k,ds in names.items():
        d=drawdir(k)
        v=read(d/'counts.json')
        counts=pd.read_parquet(d/'draw.parquet').reason.value_counts().to_dict()
        assert sum(counts.values())==v['draw'] and all(v[key]==n for key,n in counts.items())
        assert v['pool']==sha(d/'pool.parquet')
        for key in ['conflict','incomplete','duplicate','previous_input']:v.setdefault(key,0)
        rows.append(v)
    export(pd.DataFrame(rows),'draws')
    primary=pd.read_parquet(local/'primary.parquet')
    strength=pd.read_parquet(local/'strength.parquet')
    general=pd.read_parquet(local/'general.parquet')
    audit=csv('split_audit')
    assert len(audit)==45 and (audit.filter(regex='_(pair|raw|encoded)$')==0).all().all()
    results=[]
    for ds,g in primary.groupby('dataset'):
        ids=['seed','pair','source']
        ref=g[(g.seed<=70)&(g.order<100)&(g.arm==C)].set_index(ids).sort_index()
        for stage,data in [('primary',g),('strength',strength[strength.dataset==ds]),('general',general[general.dataset==ds])]:
            counts=csv(stage+'_verification')
            counts=counts[counts.dataset==ds]
            assert counts.runs.sum()==len(data) and counts.slots.sum()==data.slots.sum()
            assert not counts.violations.sum()
            for tag,h in data.groupby('tag'):
                selected=h[h.arm==C].set_index(ids).sort_index()
                overlap=len(ref.index.intersection(selected.index))
                if stage!='primary' and tag!='wide':assert selected.index.equals(ref.index)
                assert np.array_equal(h.D.notna(),h.returned.astype(bool))
                results.append(dict(dataset=ds,stage=stage,tag=tag,appearances=len(selected),distinct_rows=selected.index.unique('source').size,
                    pairs=selected.index.unique('pair').size,shared_with_secondary_reference=overlap,runs=len(h),slots=h.slots.sum(),
                    missing=int(h.D.isna().sum()),constrained_violations=h[h.arm.isin([C,E,R])].violations.sum()))
        w=g.pivot(index=ids,columns='arm',values='D')
        means=w.groupby(level=['seed','pair']).mean().groupby(level='seed').mean().mean()
        estimates=csv('inference').query("dataset==@ds and period=='A4'").set_index('measure')
        for key,a in [('R_int',N),('R_cont',P)]:
            v=estimates.loc[key]
            assert v.n==len(w) and np.isclose(v.estimate,means[a]/means[C],rtol=1e-12)
            assert v.label==('exploratory' if ds=='UNSW' else 'confirmatory')
        assert np.isclose(estimates.loc['total','estimate'],means[P]-means[C])
    export(pd.DataFrame(results),'reconciliation')
    for name,by in [('inference',['dataset','period']),('strength_inference',['dataset','tag']),('general_inference',['dataset','tag'])]:
        for _,x in csv(name).groupby(by):
            m=x.set_index('measure').estimate
            assert np.isclose(m.integrality+m.freeze+m.remaining,m.total)
            assert np.isclose(m.integrality_share+m.freeze_share+m.remaining_share,1.)
    print('Draw counts, primary ratios, stage pairings, slots and all decompositions reconciled.')
if __name__=='__main__':main()
