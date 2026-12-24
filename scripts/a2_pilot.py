from b1_train import data,load_model,root,score,np,read,save,Path,time,sys
from a2_engine import Study,arms
from a2_shortcuts import sources
from concurrent.futures import ProcessPoolExecutor

local=Path("data/a2")
def checkpoint(folder,row,z,p,r,study,which,**kw):
    receipt=folder/f"{row.name}.json"
    if receipt.exists(): return read(receipt)
    start=time.perf_counter()
    info,traces=study.case(row,z,p,r,which,**kw)
    np.savez_compressed(receipt.with_suffix(".npz"),**traces)
    info.update(seconds=time.perf_counter()-start)
    save(receipt,info)
    return info

def pilot(job):
    k,s,tag,step,iters,cap=job
    d=root/k/str(s)
    folder=local/tag/k/str(s)
    folder.mkdir(parents=True,exist_ok=True)
    (tr,va),t,(x,z)=data(d,0)
    model=load_model(d,0,"mlp",x.shape[1])
    a=read(d/"0/mlp.json")
    cut=a["grid"][a["winner"]]["cutoff"]
    p=score(model,z)
    assert np.array_equal(p,np.load(d/"0/mlp.validation.npy"))
    pool=np.flatnonzero((p>=cut)&(va.Label.values==1))
    ids=np.sort(np.random.default_rng(s).choice(pool,20,replace=False))
    study=Study(tr,x,t,model,"mlp","ig",s,cut)
    for i in ids[:cap]:
        f=checkpoint(folder,va.iloc[i],z[i],p[i],.1,study,arms+["extended"],step=step,iters=iters)
    print(k,s,f["seconds"],{n:y.get("D") for n,y in f["arms"].items()},flush=True)

if __name__=="__main__":
    if len(sys.argv)==1: pilot(("0",41,"pilot",.5,20,1))
    else:
        tag,step,iters=sys.argv[1:]
        with ProcessPoolExecutor(3) as pool:
            list(pool.map(pilot,[(k,s,tag,float(step),int(iters),20) for s in range(41,44) for k in sources]))

