"""No model calls. Reconstruct A2 rounded proposals from saved inputs and verify all counts."""
from a2_engine import np,pd,idx,rules,extra,tcp,bounds,art
from b1_train import Path,read,root
import pyarrow.parquet as pq
from types import SimpleNamespace
from a2_engine import Study
import inspect,textwrap

# Import just the frozen nested vector operations, without evaluating Study.case.
def geometry():
    src=textwrap.dedent(inspect.getsource(Study.case))
    ops=src[src.index('    def decode'):src.index('    traces=')]
    from a2_engine import hard
    scope=dict(globals(),hard=hard)
    exec("def build(self,raw,orig,z,n,r,primary,extended,adaptive):\n"+ops+"    return decode,accept",scope)
    return scope['build']

groups=['flags OR','ICMP quotient','retransmit','bytes-packets','durations','other']
def group(name):
    if name in groups:return name
    if name.startswith('RETRANSMITTED'):return 'retransmit'
    if 'duration' in name:return 'durations'
    if name in extra or name=='positive packets':return 'bytes-packets'
    return 'other'

def replay():
    build=geometry()
    df=pd.read_parquet('data/a2/primary_rules.parquet')
    f=pd.read_parquet('data/a2/primary.parquet')
    rejects=f[f.arm=='feasible'].set_index(['dataset','seed','source']).reject
    out=Path('data/a3/replay')
    out.mkdir(exist_ok=True)
    for (ds,s),a in df.groupby(['dataset','seed']):
        dest=out/f'{ds}_{s}.csv'
        if dest.exists():continue
        key={'CIC':'3','UNSW':'0','ToN':'1'}[ds]
        d=root/key/str(s)
        t=read(d/'transform0.json')
        names=list(t['mu'])
        types=pq.read_schema(d/'train.parquet').empty_table().to_pandas().dtypes
        geo=SimpleNamespace(mu=np.array(list(t['mu'].values())),sd=np.array(list(t['sd'].values())),
            free=np.ones(len(names),bool),integer=np.array([types[c].kind in 'iu' for c in names]),j=np.array([idx[c] for c in names]))
        rows=[]
        for row in a.to_dict('records'):
            i=row['source']
            with np.load(f'data/a2/test/primary/{key}/{s}/0_0.1/{i}.npz') as z:
                raw,enc=z['raw'],z['z']
                path=z['numeric_path']
            decode,accept=build(geo,raw,raw[geo.j],enc,len(names),.1,row['primary'],row['extended'],False)
            stream=np.random.default_rng([s,i]).uniform(-.1,.1,(320,len(names)))
            b,q,dist=decode(stream,False,False)
            ok,tests=accept(b,q,dist,'feasible')
            assert np.array_equal(path[:,0],dist) and (~ok).sum()==rejects.loc[ds,s,i]
            assert all((~v).sum()==row['bind_'+k] for k,v in tests.items())
            repaired=accept(*decode(stream,False,True),'CAPGD')[0]
            for scope in ('primary','extended'):
                fail=np.zeros((6,320),bool)
                for k,v in tests.items():
                    if scope=='primary' and k in extra:continue
                    fail[groups.index(group(k))]|=~v
                total=fail.sum(0)
                assert (total>0).sum()==row['bind_'+scope]
                for j,name in enumerate(groups):
                    rows.append(dict(dataset=ds,seed=s,source=i,scope=scope,rule=name,slots=len(ok),accepted=ok.sum(),
                        repaired=repaired.sum(),rejected=(total>0).sum(),first=(fail[j]&~fail[:j].any(0)).sum(),
                        only=(fail[j]&(total==1)).sum()))
        pd.DataFrame(rows).to_csv(dest.with_suffix('.tmp'),index=False)
        dest.with_suffix('.tmp').replace(dest)
        print(ds,s,flush=True)
if __name__=='__main__':replay()
