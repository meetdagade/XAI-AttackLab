"""Read completed receipts, verify hashes, export aggregate tables. No model calls."""
from a4_stats import P,N,F,C,E,R,Path,pd,np,infer,local,out
from a4_source import sha,save,names
import sys,json
from collections import Counter

def read(f):return json.loads(f.read_text())
def export(df,name):
    assert not df.columns.str.lower().duplicated().any()
    df.to_csv(out/(name+'.csv'),index=False)
    return df

def completed(stage,extra):
    done=local/'test'/extra/(stage+'_complete.json')
    events=[json.loads(line) for line in (out/extra/'access.jsonl').read_text().splitlines()]
    events=[q for q in events if q['stage']==stage and q['mode']=='test']
    assert events[-1]['state']=='complete' and sha(done)==events[-1]['digest']
    freeze=out/extra/(stage+'_freeze.json')
    assert events[-1]['freeze']==events[-2]['freeze']==sha(freeze)
    for f,h in read(freeze).items():
        p=Path(f)
        if f=='AMENDMENT_A4.md' and not extra and sha(p)!=h:
            registered=out/'registered_amendment.md'
            if registered.exists():
                assert p.read_bytes().startswith(registered.read_bytes())
                p=registered
        assert sha(p)==h,f
    files=read(done)
    assert len(files)==len(events[-1]['keys'])*dict(primary=15,strength=40,general=15)[stage]
    return files

def collect(stage):
    files=completed(stage,'')
    if (local/'test/unsw'/(stage+'_complete.json')).exists():
        files.update(completed(stage,'unsw'))
    rows=[]
    clean=[]
    family=[]
    verify=[]
    for path,h in files.items():
        path=Path(path)
        assert sha(path)==h
        folder=path.parent
        for name,digest in read(path).items():assert sha(folder/name)==digest
        v=read(folder/'coverage.json')
        meta={k:v[k] for k in ['dataset','seed','tag','budget','radius']}
        meta['historical_pair_reuse']=v['dataset']=='UNSW'
        pairs=Counter(v['pairs'].values())
        assert max(pairs.values(),default=0)<=20
        tn,fp,fn,tp=v['matrix']
        clean.append(dict(**meta,**{k:v[k] for k in ['rows','selected','eligible','ap','f1','brier','cut']},
                        tn=tn,fp=fp,fn=fn,tp=tp,FPR=fp/(tn+fp),pairs=len(pairs),max_pair=max(pairs.values(),default=0)))
        for key,val in v['families'].items():family.append(dict(**meta,family=key,n=val))
        runs=slots=hard=bad=exclusions=0
        for order,(i,pair) in enumerate(v['pairs'].items()):
            a=read(folder/(i+'.json'))
            assert int(i)==a['source'] and a['score']>=v['cut']
            exclusions+=a.get('extended_exclusion',0)
            for arm,q in a['arms'].items():
                runs+=1
                slots+=q['slots']
                assert q['slots']==v['budget'] and q.get('distance',0)<=v['radius']+1e-9
                if arm in [C,E,R]:
                    hard+=1
                    bad+=q['violations']
                if q['preserve']:
                    assert q['prob']>=v['cut']
                    assert q['D']==np.mean([r['D'] for r in q['reps']])
                else:assert 'D' not in q and not q['event']
                rows.append(dict(**meta,source=int(i),pair=str(pair),order=order,family=a['family'],arm=arm,
                    D=q.get('D'),event=q['event'],returned=q['preserve'],violations=q['violations'],slots=q['slots'],
                    rejects=q['reject'],seconds=q['seconds'],noise_D=np.mean([z['D'] for z in a['noise']]),
                    control_D=np.mean([z['D'] for z in a['control']['reps']])))
        assert not bad and runs+exclusions==len(v['pairs'])*(5 if stage=='strength' else 6)
        verify.append(dict(**meta,cases=len(v['pairs']),runs=runs,extended_exclusions=exclusions,slots=slots,
                           constrained=hard,violations=bad,files=len(read(path)),digest=h))
    clean=pd.DataFrame(clean)
    assert len(clean)==len(files)
    export(clean,stage+'_clean_splits')
    export(pd.DataFrame(verify),stage+'_verification')
    if stage=='primary':export(pd.DataFrame(family),'families')
    x=pd.DataFrame(rows)
    assert not x.duplicated(['dataset','seed','tag','source','arm']).any()
    x.to_parquet(local/(stage+'.parquet'))
    return x

def pivot(x):
    return x.pivot(index=['seed','pair','source'],columns='arm',values='D')

def arm_tables(x,stage):
    by=['dataset','tag','budget','radius','arm']
    sums=['returned','violations','slots','rejects','seconds']
    means=['D','event','noise_D','control_D']
    per=x.groupby(by+['seed','pair'])[means].mean().groupby(level=list(range(len(by)+1))).mean()
    for keys,suffix in [(by+['seed'],'_arm_splits'),(by,'_arms')]:
        g=x.groupby(keys)
        f=g[sums].sum().join(g.size().rename('n')).join(per.groupby(keys).mean()).reset_index()
        f['acceptance']=1-f.rejects/f.slots
        f['return_rate']=f.returned/f.n
        export(f,stage+suffix)

def primary(x):
    old=pd.read_parquet('data/a3/cases.parquet')
    prior=pd.read_csv('results/a3/decisions.csv')
    old=old[old.arm.isin([P,N,F,C,E,R])].copy()
    old['pair']=old.pair.astype(str)
    new=pd.read_csv(out/'cohort.csv')
    if 'UNSW' in x.dataset.unique():
        new=pd.concat([new,pd.read_csv(out/'unsw/cohort.csv')],ignore_index=True)
    export(new,'all_cohorts')
    meta=pd.concat([pd.read_csv('results/a3/cohort.csv').rename(columns={'source':'dataset'}),new])
    meta['group_ratio']=meta.sealed_pairs/meta.train_pairs
    summaries=[]
    support=[]
    checks=[]
    for period,data in [('A3',old),('A4',x),('pooled',pd.concat([old,x],ignore_index=True))]:
        for ds,g in data.groupby('dataset'):
            if period=='pooled' and ds not in x.dataset.unique():continue
            w=pivot(g)
            assert w.index.unique('seed').size==dict(A3=5,A4=15,pooled=20)[period]
            if period=='A4':
                h=old[old.dataset==ds]
                assert not set(h.source)&set(g.source)
                if meta[(meta.dataset==ds)&(meta.seed>=66)].strict.all():assert not set(h.pair)&set(g.pair)
            for s,h in [('all',w),*w.groupby(level='seed')]:
                support.append(dict(dataset=ds,period=period,seed=s,cases=len(h),unique_ids=h.index.unique('source').size,
                       pairs=h.index.unique('pair').size,largest_pair_within_split=h.groupby(level=['seed','pair']).size().max()))
            m=meta[(meta.dataset==ds)&meta.seed.isin(w.index.unique('seed'))]
            result=infer(w,dict(dataset=ds,period=period),m.group_ratio.mean())
            for row in result:
                confirm=period=='A4' and m.strict.all() and row['measure'] in ['R_int','R_cont']
                row['label']='post hoc' if period=='A3' else ('confirmatory' if confirm else 'exploratory')
                if period=='A3' and 'decision' in row:
                    baseline=prior[(prior.dataset==ds)&(prior.a==(N if row['measure']=='R_int' else P))].iloc[0]
                    for a,b in [('estimate','ratio'),('pair_lo','ratio_lo'),('pair_hi','ratio_hi'),('pair_invalid','ratio_invalid')]:
                        assert np.isclose(row[a],baseline[b],rtol=1e-11,atol=1e-13)
                    checks.append(dict(dataset=ds,measure=row['measure'],original_decision=baseline.decision,estimate=baseline.ratio,
                                       pair_invalid=baseline.ratio_invalid,limits_match=True))
            summaries.extend(result)
    export(pd.DataFrame(checks),'a3_check')
    export(pd.DataFrame(support),'pair_support')
    f=export(pd.DataFrame(summaries),'inference')
    export(f[f.measure.isin(['R_int','R_cont'])],'ratios')
    export(f[f.measure.isin(['total','integrality','freeze','remaining'])|f.measure.str.endswith('_share')],'decomposition')
    clean=pd.read_csv(out/'primary_clean_splits.csv')
    totals=clean.groupby('dataset').agg(rows=('rows','sum'),eligible=('eligible','sum'),selected=('selected','sum'),
          min_selected=('selected','min'),ap=('ap','mean'),f1=('f1','mean'),FPR=('FPR','mean'),brier=('brier','mean'))
    export(totals.reset_index(),'clean')

def secondary(x,stage):
    if stage=='strength':
        base=pd.read_parquet(local/'primary.parquet')
        ref=base[(base.order<100)&(base.seed<=70)&(base.arm!=E)&base.dataset.isin(x.dataset.unique())].assign(tag='b320r10')
        x=pd.concat([x,ref],ignore_index=True)
    results=[]
    for (ds,tag,b,r),q in x.groupby(['dataset','tag','budget','radius']):
        w=pivot(q)
        assert w.index.unique('seed').size==5
        results+=infer(w,dict(dataset=ds,tag=tag,budget=b,radius=r,label='exploratory'))
    export(pd.DataFrame(results),stage+'_inference')
    if stage=='strength':
        rows=[]
        for (ds,r),q in x[x.arm==C].groupby(['dataset','radius']):
            w=q.pivot(index=['seed','pair','source'],columns='budget',values='D')
            assert len(q)==3*len(w)
            rows+=infer(w,dict(dataset=ds,radius=r,label='exploratory'),plateau=True)
        export(pd.DataFrame(rows),'plateau')
    return x

if __name__=='__main__':
    stage=sys.argv[1]
    x=collect(stage)
    if stage=='primary':primary(x)
    else:x=secondary(x,stage)
    arm_tables(x,stage)
    print(stage,'verified and exported',len(x))
