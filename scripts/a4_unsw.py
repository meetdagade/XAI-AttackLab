"""Run the approved exploratory exception in its own receipt namespace."""
import a4_run as a
from a4_run import Path,sys,local,read,save,sha,git,stamp,json,traceback,ProcessPoolExecutor
from a4_census import out

def run(stage,mode):
    folder=out/'unsw'
    folder.mkdir(exist_ok=True)
    a.out=folder
    jobs=[(stage,mode,'0',s) for s in range(66,81 if stage=='primary' else 71)]
    path=folder/(stage+'_freeze.json')
    dst=local/mode/'unsw'
    dst.mkdir(exist_ok=True,parents=True)
    done=dst/(stage+'_complete.json')
    if done.exists():
        for file,h in read(done).items():assert sha(Path(file))==h
        return
    def log(state,**kw):
        v=dict(utc=stamp(),keys=['0'],label='exploratory',stage=stage,mode=mode,state=state,code=git('rev-parse','HEAD'),**kw)
        with (folder/'access.jsonl').open('a') as f:f.write(json.dumps(v)+'\n')
        print(v,flush=True)
    assert mode in ['pilot','test']
    if mode=='test':
        files=read(path)
        for f,h in files.items():assert sha(Path(f))==h,f
        assert not git('status','--porcelain','--',str(path),*[x for x in files if x.startswith('scripts')])
    log('start',freeze=sha(path) if mode=='test' else None)
    try:
        with ProcessPoolExecutor(3) as pool:list(pool.map(a.worker,jobs))
        if mode=='pilot':
            a.freeze(stage,jobs)
            save(path,{**read(path),str(Path('scripts/a4_unsw.py')):sha(Path(__file__))})
        receipts=[a.directory(mode,k,s,t)/'done.json' for _,_,k,s in jobs for t,*_ in a.configs(stage)]
        save(done,{str(p):sha(p) for p in receipts})
        log('complete',digest=sha(done),freeze=sha(path))
    except BaseException:
        log('failed',error=traceback.format_exc())
        raise
if __name__=='__main__':run(sys.argv[1],sys.argv[2])
