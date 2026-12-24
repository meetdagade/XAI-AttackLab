"""Logged, resumable archived-flow measurements. See AMENDMENT_A4.md."""
from a4_fit import get_model, data, score, np, sha, save, read, sys, ProcessPoolExecutor
from a4_split import drawdir,local,names,out,pd,json
from a3_engine import Study,arms as original,hard,schema,validate,extra,idx
from a2_run import clean,stamp,git
from a2_pilot import checkpoint
from b1_train import encode,Path
from collections import Counter
import traceback

arms=original[:6]
frozen=arms[4]
def choose(m,te,p,cut,s,cap):
    eligible=np.flatnonzero((p>=cut)&(te.Label.values==1))
    cnt=Counter()
    ids=[]
    pairs=m.pair.to_numpy()
    for i in np.random.default_rng(s).permutation(eligible):
        if cnt[pairs[i]]>=20:continue
        cnt[pairs[i]]+=1
        ids.append(i)
        if len(ids)==cap:break
    return eligible,np.array(ids,dtype=int)

def check(folder,a,row,r,slots,which):
    assert set(a['arms'])==set(which)-({'CAPGD-extended'} if a.get('extended_exclusion') else set())
    assert a['control']['slots']==slots and len(a['control']['reps'])==20
    with np.load(folder/f'{row.name}.npz') as z:
        raw=z['raw']
        assert np.array_equal(raw,row[schema].to_numpy(float))
        for arm,v in a['arms'].items():
            path=z[arm+'_path']
            assert len(path)==v['slots']==slots and v['reject']==np.sum(path[:,4]==0)
            if not v['preserve']:
                assert v.get('D') is None
                continue
            assert path[v['chosen'],4] and v['distance']<=r+1e-9
            assert len(v['reps'])==20 and v['D']==np.mean([m['D'] for m in v['reps']])
            y=z[arm+'_return']
            if arm in hard:
                assert not v['violations'] and validate(pd.DataFrame([y],columns=schema),extra if arm=='CAPGD-extended' else ()).all()
            if arm==frozen:
                for c in ['TCP_FLAGS','SERVER_TCP_FLAGS','CLIENT_TCP_FLAGS','ICMP_TYPE','ICMP_IPV4_TYPE']:
                    assert y[idx[c]]==raw[idx[c]]
            if arm in [frozen,'PGDnumeric']:assert not v['fractional']

def sealed(k,s):
    d=local/k/str(s)
    m=pd.read_parquet(d/'manifest.parquet').query('partition==2 and removed_round==-1').sort_index()
    return m,pd.read_parquet(drawdir(k)/'pool.parquet').loc[m.index]

def configs(stage):
    if stage=='primary':return [('primary',320,.1,arms)]
    if stage=='strength':
        return [(f'b{b}r{round(r*100)}',b,r,[a for a in arms if a!='CAPGD-extended'])
                for b in [80,320,1280] for r in [.05,.1,.25] if (b,r)!=(320,.1)]
    assert stage=='general'
    return [(tag,320,.1,arms) for tag in ['gxi','benign','wide']]

def directory(mode,k,s,tag):
    return local/mode/tag/k/str(s)

def worker(job):
    stage,mode,k,s=job
    d=local/k/str(s)
    (tr,va),t,(x,zv)=data(d,0)
    if mode=='test':m,te=sealed(k,s)
    else:
        te=va
        m=pd.read_parquet(d/'manifest.parquet').loc[te.index]
    z=encode(te,t)[0]
    for tag,b,r,which in configs(stage):
        folder=directory(mode,k,s,tag)
        if (folder/'done.json').exists():continue
        folder.mkdir(exist_ok=True,parents=True)
        kind='wide' if tag=='wide' else 'mlp'
        model,cut=get_model(d,kind,x.shape[1])
        p=score(model,z)
        if mode=='pilot':assert np.array_equal(p,np.load(d/'0'/f'{kind}.validation.npy'))
        cap=(20 if stage=='primary' else 2) if mode=='pilot' else (200 if stage=='primary' else 100)
        pool,ids=choose(m,te,p,cut,s,cap)
        if stage!='primary' and kind=='mlp':
            old=read(directory(mode,k,s,'primary')/'coverage.json')
            assert te.index[ids].tolist()==list(map(int,old['pairs']))[:cap]
        if stage=='primary':study=Study(tr,x,t,model,'mlp','ig',s,cut)
        else:
            from a4_variants import variant
            study=variant(tr,x,t,model,s,cut,tag,b)
        save(folder/'coverage.json',dict(dataset=names[k],seed=s,tag=tag,budget=b,radius=r,**clean(te,p,cut),
            eligible=len(pool),selected=len(ids),families=te.Attack.iloc[ids].value_counts().to_dict(),
            pairs={str(te.index[i]):str(m.pair.iloc[i]) for i in ids}))
        np.save(folder/'scores.npy',p)
        for i in ids:
            a=checkpoint(folder,te.iloc[i],z[i],p[i],r,study,which,step=.5,iters=20)
            check(folder,a,te.iloc[i],r,b,which)
        save(folder/'done.json',{f.name:sha(f) for f in folder.iterdir() if f.suffix in ['.json','.npz','.npy']})
        print(stamp(),job,tag,len(ids),flush=True)

def verify(folder):
    for f,h in read(folder/'done.json').items():assert sha(folder/f)==h,(folder,f)
    return read(folder/'coverage.json')

def freeze(stage,jobs):
    rows=[]
    cohorts=[]
    files=[Path('AMENDMENT_A4.md'),Path('data/build1/extended.json')]
    files+=list(Path('scripts').glob('b1_*.py'))
    files+=[Path('scripts')/(f+'.py') for f in ['a2_run','a2_pilot','a3_engine','a4_source','a4_split','a4_fit','a4_run']]
    if stage!='primary':files.extend([Path('scripts/a4_variants.py'),out/'primary_freeze.json'])
    for _,mode,k,s in jobs:
        d=local/k/str(s)
        src=drawdir(k)
        a=read(d/'audit.json')
        count=read(src/'counts.json')
        assert count['pool']==sha(src/'pool.parquet') and not a['invalid']
        cohort=dict(dataset=names[k],seed=s,strict=count['strict'],prior_pairs=count['old_pairs'],prior_ids=count['prior_ids'],
                    prior_raw=0,prior_encoded=a['history'][-1]['previous_encoded'],purged=a['removed'],draw=count['draw'],retained=count['retain'])
        for key,v in a['overlap'].items():cohort['cross_'+key]=int(np.triu(v,1).sum())
        for key,v in a['stats'].items():cohort.update({key+'_'+c:y for c,y in v.items()})
        cohorts.append(cohort)
        files.extend([src/'pool.parquet',src/'counts.json',src/'draw.parquet',d/'audit.json',*(d/f for f in a['hashes']),*(d/'0').glob('mlp.*')])
        if stage=='general':files.extend((d/'0').glob('wide.*'))
        for tag,b,r,which in configs(stage):
            folder=directory(mode,k,s,tag)
            c=verify(folder)
            files.append(folder/'done.json')
            assert c['selected']>0,(tag,k,s)
            cases=[read(folder/f'{i}.json')['arms'] for i in c['pairs']]
            for arm in which:
                v=[q[arm] for q in cases if arm in q]
                rows.append(dict(dataset=names[k],seed=s,tag=tag,arm=arm,n=len(v),returned=sum(m['preserve'] for m in v),
                     violations=sum(m['violations'] for m in v),D=pd.Series([m.get('D') for m in v],dtype=float).mean(),
                     cutoff=c['cut'],ap=c['ap'],f1=c['f1']))
    if stage=='primary':pd.DataFrame(cohorts).to_csv(out/'cohort.csv',index=False)
    pd.DataFrame(rows).to_csv(out/(stage+'_pilot.csv'),index=False)
    save(out/(stage+'_freeze.json'),{str(f):sha(f) for f in sorted(set(files))})

def run(stage,mode,keys):
    jobs=[(stage,mode,k,s) for s in range(66,81 if stage=='primary' else 71) for k in keys]
    path=out/(stage+'_freeze.json')
    def log(state,**kw):
        row=dict(stage=stage,mode=mode,state=state,utc=stamp(),keys=keys,code=git('rev-parse','HEAD'),**kw)
        with (out/'access.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        print(row,flush=True)
    assert mode in ['pilot','test']
    if mode=='test':
        frozen_files=read(path)
        for f,h in frozen_files.items():assert sha(Path(f))==h,f
        assert not git('status','--porcelain','--',str(path),*[x for x in frozen_files if x.startswith('scripts')])
        for _,_,k,s in jobs:assert str(local/k/str(s)/'audit.json') in frozen_files
    log('start',freeze=sha(path) if mode=='test' else None)
    try:
        with ProcessPoolExecutor(3) as pool:list(pool.map(worker,jobs))
        if mode=='pilot':freeze(stage,jobs)
        done=local/mode/(stage+'_complete.json')
        receipts=[directory(mode,k,s,t)/'done.json' for _,_,k,s in jobs for t,*_ in configs(stage)]
        save(done,{str(f):sha(f) for f in receipts})
        log('complete',digest=sha(done),freeze=sha(path))
    except BaseException:
        log('failed',error=traceback.format_exc())
        raise
if __name__=='__main__':run(sys.argv[1],sys.argv[2],sys.argv[3:])
