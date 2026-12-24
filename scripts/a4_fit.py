"""Train from grouped training and validation partitions only."""
import b1_train as b
from b1_train import data,train,score,metrics,torch,joblib,save,sha,read,np,load_model,sys
from a4_split import local,names
from concurrent.futures import ProcessPoolExecutor

def wide(n):
    nn=torch.nn
    return nn.Sequential(nn.Linear(n,128),nn.ReLU(),nn.Linear(128,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1))

def fit(job):
    k,s,kind=job
    d=local/k/str(s)
    frames,t,arr=data(d,0)
    tr,va=frames
    x,z=arr
    if kind=='mlp':
        train(d,0,kind,frames,arr)
    elif kind=='wide':
        folder=d/'0'
        path=folder/'wide.joblib'
        if not path.with_suffix('.json').exists():
            original=b.network
            b.network=wide
            rows=[]
            best=-1
            try:
                for epoch,model in b.candidates(kind,x,tr.Label.to_numpy(),10000+s):
                    p=score(model,z)
                    row=metrics(va.Label.to_numpy(),p)
                    rows.append(dict(setting=epoch,**row))
                    if row['ap']>best:
                        best=row['ap']
                        winner=len(rows)-1
                        joblib.dump(model.state_dict(),path)
                        np.save(folder/'wide.validation.npy',p)
                save(path.with_suffix('.json'),dict(seed=10000+s,grid=rows,winner=winner,model=sha(path),
                     validation=sha(folder/'wide.validation.npy'),audit=sha(d/'audit.json')))
            finally:b.network=original
    model,cut=get_model(d,kind,x.shape[1])
    assert np.array_equal(score(model,z),np.load(d/'0'/f'{kind}.validation.npy'))
    print('checked',job,cut,flush=True)

def get_model(d,kind,n):
    original=b.network
    if kind=='wide':b.network=wide
    try:model=load_model(d,0,kind,n)
    finally:b.network=original
    r=read(d/'0'/f'{kind}.json')
    return model,r['grid'][r['winner']]['cutoff']

if __name__=='__main__':
    kind=sys.argv[1]
    jobs=[(k,s,kind) for s in range(66,81 if kind=='mlp' else 71) for k in sys.argv[2:]]
    with ProcessPoolExecutor(3) as pool:list(pool.map(fit,jobs))
