"""Validation, freeze and explicitly logged sealed runs. One receipt per archived flow."""
from b1_train import (Path,pd,np,score,read,save,sha,encode,train,data,load_model,sys,torch)
from a3_engine import Study,arms,hard,extra,schema,validate,idx
from a2_pilot import checkpoint
from a2_run import clean,stamp,git
from a2_review import table
from concurrent.futures import ProcessPoolExecutor
import json,platform,traceback,subprocess,socket
from b1_source import art

root=Path('data/a3')
out=Path('results/a3')
spec=read(Path('results/a2/design.json'))
names={'0':'UNSW','3':'CIC','1':'ToN'}
jobs=[(k,s) for s in range(61,66) for k in names]
def prep(job):
    k,s=job
    d=root/k/str(s)
    frames,t,arr=data(d,0)
    train(d,0,'mlp',frames,arr)
    tr,va=frames
    x,z=arr
    model=load_model(d,0,'mlp',x.shape[1])
    receipt=read(d/'0/mlp.json')
    cut=receipt['grid'][receipt['winner']]['cutoff']
    p=score(model,z)
    assert np.array_equal(p,np.load(d/'0/mlp.validation.npy'))
    pool=np.flatnonzero((p>=cut)&(va.Label.values==1))
    ids=np.sort(np.random.default_rng(s).choice(pool,min(len(pool),spec['pilot']),replace=False))
    assert len(ids)
    folder=root/'pilot'/k/str(s)
    folder.mkdir(exist_ok=True,parents=True)
    study=Study(tr,x,t,model,'mlp','ig',s,cut)
    for i in ids:
        a=checkpoint(folder,va.iloc[i],z[i],p[i],spec['main'],study,arms,step=spec['step'],iters=spec['iters'])
        check(folder,a,va.iloc[i])
    save(folder/'done.json',dict(ids=va.index[ids].tolist(),eligible=len(pool)))
    print(stamp(),'validation',job,len(ids),flush=True)

def check(folder,a,row):
    assert set(a['arms'])==set(arms)-({'CAPGD-extended'} if a.get('extended_exclusion') else set())
    assert a['control']['slots']==spec['slots']
    with np.load(folder/f'{row.name}.npz') as z:
        assert np.array_equal(z['raw'],row[schema].to_numpy(float))
        for arm,r in a['arms'].items():
            path=z[arm+'_path']
            assert len(path)==r['slots']==spec['slots'] and r['reject']==sum(path[:,4]==0)
            if r['preserve']:
                assert path[r['chosen'],4] and r['distance']<=spec['main']+1e-9
                v=z[arm+'_return']
                if arm in hard:
                    assert not r['violations']
                    assert validate(pd.DataFrame([v],columns=schema),extra if arm=='CAPGD-extended' else ()).all()
                if arm=='PGDnumeric-frozen-blocks':
                    for c in ['TCP_FLAGS','SERVER_TCP_FLAGS','CLIENT_TCP_FLAGS','ICMP_TYPE','ICMP_IPV4_TYPE']:
                        assert v[idx[c]]==z['raw'][idx[c]]

def pilot_report():
    rows=[]
    split=[]
    files=[Path('results/a2/design.json'),Path('data/build1/extended.json'),Path('AMENDMENT_A3.md')]
    for k,s in jobs:
        d=root/k/str(s)
        folder=root/'pilot'/k/str(s)
        for i in read(folder/'done.json')['ids']:
            a=read(folder/f'{i}.json')
            for arm,r in a['arms'].items():
                rows.append(dict(dataset=names[k],seed=s,source=i,arm=arm,D=r.get('D'),bad=r['violations'],
                    slots=r['slots'],RS=a['arms']['RS+repair'].get('D'),seconds=r['seconds']))
        audit=read(d/'audit.json')
        assert not audit['invalid']
        counts=read(d.parent/'counts.json')
        assert sha(d.parent/'pool.parquet')==counts['pool']
        meta=dict(source=names[k],seed=s,draw=counts['draw'],prior_overlap=counts['id_overlap'],**counts['reasons'],purged=audit['removed'])
        for part,v in audit['stats'].items():
            meta.update({part+'_pairs':v['pairs'],part+'_rows':v['rows'],part+'_positive':v['labels']['1']})
        for key in ['pairs','raw','encoded']:
            meta[key]=max(np.triu(v,1).sum() for c,v in audit['history'][-1].items() if c.startswith(key))
            assert meta[key]==0
        split.append(meta)
        files.extend([d.parent/'pool.parquet',d.parent/'draw.parquet',d.parent/'counts.json',d/'audit.json',d/'manifest.parquet',
            d/'transform0.json',d/'train.parquet',d/'validation.parquet',*list((d/'0').glob('mlp.*'))])
    pd.DataFrame(split).to_csv(out/'cohort.csv',index=False)
    df=pd.DataFrame(rows)
    df['delta']=df.D-df.RS
    df.to_csv(root/'pilot.csv',index=False)
    for cols in [['dataset','seed','arm'],['dataset','arm']]:
        g=df.groupby(cols).agg(n=('source','size'),returns=('D','count'),paired=('delta','count'),D=('D','mean'),minus_RS=('delta','mean'),bad=('bad','sum'),slots=('slots','sum'),seconds=('seconds','sum')).reset_index()
        g.to_csv(out/('pilot_splits.csv' if len(cols)==3 else 'pilot.csv'),index=False)
    env=root/'environment.json'
    save(env,dict(python=sys.version,platform=platform.platform(),packages=subprocess.check_output([sys.executable,'-B','-m','pip','freeze'],text=True).splitlines()))
    files.extend([env,*Path('scripts').glob('b1_*.py'),Path('scripts/a2_pilot.py'),Path('scripts/a2_run.py'),Path('scripts/a3_engine.py'),Path('scripts/a3_run.py')])
    save(out/'freeze.json',{str(f):sha(f) for f in sorted(set(files))})
    Path('PILOT_A3.md').write_text('# A3 validation only\n\nNo sealed predictions. See results/a3/pilot.csv, pilot_splits.csv, cohort.csv and freeze.json. D differences use matched returns against RS+repair. Positive favors the gradient arm. Extended has additional restrictions. Mia and Fataki are comparators. Bad counts primary failures for unrestricted arms and applicable full-vector failures for constrained arms. Each saved anchor, selected constrained vector, frozen block, trajectory length and shared control budget was checked. No tuning.\n\n'+table(g)+'\n',encoding='utf8')

def test(job):
    k,s=job
    d=root/k/str(s)
    folder=root/'test'/k/str(s)
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'done.json').exists():return
    m=pd.read_parquet(d/'manifest.parquet').query('partition==2 and removed_round==-1').sort_index()
    te=pd.read_parquet(d.parent/'pool.parquet').loc[m.index].copy()
    for c in art[0]:te[c]=te[c].map({a:int.from_bytes(socket.inet_aton(a),'big') for a in te[c].unique()}).astype('uint32')
    tr=pd.read_parquet(d/'train.parquet')
    t=read(d/'transform0.json')
    x,z=[encode(f,t)[0] for f in (tr,te)]
    model=load_model(d,0,'mlp',x.shape[1])
    a=read(d/'0/mlp.json')
    cut=a['grid'][a['winner']]['cutoff']
    p=score(model,z)
    np.save(folder/'scores.npy',p)
    pool=np.flatnonzero((p>=cut)&(te.Label.values==1))
    ids=np.sort(np.random.default_rng(s).choice(pool,min(len(pool),spec['stages']['primary'][0]),replace=False))
    assert len(ids)
    study=Study(tr,x,t,model,'mlp','ig',s,cut)
    save(folder/'coverage.json',dict(dataset=names[k],seed=s,**clean(te,p,cut),features=study.f,
        eligible=te.Attack.iloc[pool].value_counts().to_dict(),selected=te.Attack.iloc[ids].value_counts().to_dict(),
        pairs={str(te.index[i]):str(m.pair.iloc[i]) for i in ids}))
    for i in ids:
        a=checkpoint(folder,te.iloc[i],z[i],p[i],spec['main'],study,arms,step=spec['step'],iters=spec['iters'])
        check(folder,a,te.iloc[i])
    finish(folder)
    print(stamp(),'test',job,len(ids),flush=True)

def finish(folder):
    save(folder/'done.json',{f.name:sha(f) for f in folder.iterdir() if f.is_file() and f.suffix!='.tmp' and f.name!='done.json'})
def run(fn,items):
    with ProcessPoolExecutor(spec['workers']) as pool:list(pool.map(fn,items))
def logged(stage,fn,items,freeze):
    folder=root/stage
    folder.mkdir(exist_ok=True)
    done=folder/'complete.json'
    if done.exists():return
    for f,h in read(freeze).items():assert sha(Path(f))==h,f
    assert not git('status','--porcelain','--',str(freeze),'scripts/a3*.py')
    log=out/'access.jsonl'
    def record(state,**kw):
        line=json.dumps(dict(utc=stamp(),stage=stage,state=state,code=git('rev-parse','HEAD'),freeze=sha(freeze),**kw))
        with log.open('a') as f:f.write(line+'\n')
        with Path('PROGRESS.md').open('a') as f:f.write('\n'+line+'\n')
        print(line,flush=True)
    record('start',jobs=items)
    try:
        run(fn,items)
        save(done,{str(p):sha(p) for p in [folder/k/str(s)/'done.json' for k,s in items]})
    except BaseException:
        save(folder/'failure.json',dict(error=traceback.format_exc()))
        record('failed',error=sha(folder/'failure.json'))
        raise
    record('complete',digest=sha(done))
if __name__=='__main__':
    if sys.argv[1]=='pilot':
        run(prep,jobs)
        pilot_report()
    elif sys.argv[1]=='test':
        assert not git('status','--porcelain','--','PILOT_A3.md') and Path('PILOT_A3.md').exists()
        logged('test',test,jobs,out/'freeze.json')
