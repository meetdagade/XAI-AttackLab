"""Final score-free checks and case-insensitive CSV export for PowerShell readers."""
from a3_stats import *
from b1_source import sha
from a3_report import verified,read
import json
root=Path('data/a3')
def main(*, include_p1=True):
    for path in out.glob('*.csv'):
        first,rest=path.read_bytes().split(b'\n',1)
        names=first.decode().strip().split(',')
        if len(set(k.lower() for k in names))<len(names):
            names=[{'A':'mean_D_A','B':'mean_D_B'}.get(k,k) for k in names]
            assert len(set(k.lower() for k in names))==len(names)
            path.write_bytes(','.join(names).encode()+b'\n'+rest)
    log=[json.loads(a) for a in (out/'access.jsonl').read_text().splitlines()]
    x=pd.read_parquet(root/'cases.parquet')
    y=pd.read_parquet(root/'defense_cases.parquet')
    base=x.query("arm=='CAPGD'")
    shared=base.merge(y.query("arm=='base'"),on=['dataset','seed','pair','source'],validate='one_to_one')
    assert len(shared)>0 and np.array_equal(shared.D_x,shared.D_y) and np.array_equal(shared.event_x,shared.event_y)
    rows=[]
    for stage,data,freeze,tag in [('test',x,'freeze','a3'),('defense',y,'defense_freeze','defense')]:
        f=out/(freeze+'.json')
        for file,h in read(f).items():assert sha(Path(file))==h,file
        entries=[a for a in log if a['stage']==stage]
        assert entries[-2]['state']=='start' and entries[-1]['state']=='complete'
        assert entries[-2]['freeze']==entries[-1]['freeze']==sha(f)
        assert entries[-1]['digest']==sha(root/stage/'complete.json')
        assert sum(len(h['pairs']) for _,h in verified(stage))==len(data.drop_duplicates(['dataset','seed','source']))
        assert data.slots.eq(320).all()
        estimates=pd.read_csv(out/(tag+'_contrasts.csv'))
        for ds,cases in data.groupby('dataset'):
            safe=cases if stage=='defense' else cases[cases.arm.isin(['CAPGD','CAPGD-extended','RS+repair'])]
            assert safe.violations.sum()==0
            means=cases.groupby(['arm','seed','pair']).D.mean().groupby(level=[0,1]).mean().groupby(level=0).mean()
            q=estimates[(estimates.dataset==ds)&(estimates.n==estimates.total)]
            for r in q.itertuples():
                assert np.isclose(means[r.a]/means[r.b],r.ratio,rtol=1e-12)
            rows.append(dict(dataset=ds,stage=stage,splits=cases.seed.nunique(),cases=len(cases.drop_duplicates(['seed','source'])),
                slots=cases.slots.sum(),arm_runs=len(cases),constrained_runs=len(safe),violations=safe.violations.sum(),
                complete_ratios_checked=len(q),shared_baselines_checked=(shared.dataset==ds).sum()))
    export(pd.DataFrame(rows),'verification')
    if not include_p1:
        print("Verified A3 and defense only. Historical A2/P1 case checks omitted.")
        return
    p=pd.read_parquet('data/a2/primary.parquet')
    w=p[~p.arm.eq('feasible')].pivot(index=['dataset','seed','source','pair'],columns='arm',values=['D','event'])
    result=[]
    for a,b in combinations('PGD PGDnumeric CAPGD hybrid continuous numeric Mia Fataki'.split(),2):
        result.append(pd.DataFrame(dict(a=a,b=b,D_A=w.D[a],D_B=w.D[b],diff=w.D[a]-w.D[b],
            event=w.event[a]-w.event[b],status=banner)).reset_index())
    pd.concat(result,ignore_index=True).to_parquet(root/'p1_cases.parquet')
    old=pd.read_csv('results/a2/primary_arms.csv').set_index(['dataset','arm'])
    for r in pd.read_csv(out/'p1_contrasts.csv').itertuples():
        if r.total==r.n:
            assert np.isclose(old.loc[(r.dataset,r.a),'D']/old.loc[(r.dataset,r.b),'D'],r.ratio,rtol=1e-12)
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--a3-only',action='store_true',help='Verify a fresh A3 run without private A2 case data.')
    main(include_p1=not parser.parse_args().a3_only)
