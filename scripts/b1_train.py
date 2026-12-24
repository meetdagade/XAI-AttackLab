"""Train and select from train/validation only. Each model has a completion receipt."""
import os
for key in ["OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"]:
    os.environ[key]="1"
import json,sys,time,shutil,platform
from pathlib import Path
import joblib,torch
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score,confusion_matrix,brier_score_loss
from sklearn.calibration import calibration_curve
from b1_source import root,save,sha
from b1_split import encode

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

def read(p): return json.loads(p.read_text())

def data(d,v):
    audit=read(d/"audit.json")
    assert not audit["invalid"]
    names=["train.parquet","validation.parquet",f"transform{v}.json","manifest.parquet"]
    for n in names: assert sha(d/n)==audit["hashes"][n]
    t=read(d/names[2])
    frames=[pd.read_parquet(d/n) for n in names[:2]]
    return frames,t,[encode(x,t)[0] for x in frames]

def network(n):
    nn=torch.nn
    return nn.Sequential(nn.Linear(n,64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,1))

def score(model,x):
    if isinstance(model,RandomForestClassifier): return model.predict_proba(x)[:,1]
    with torch.no_grad(): return model(torch.as_tensor(x,dtype=torch.float32)).sigmoid().flatten().numpy()

def metrics(y,p):
    # End of each block of tied scores, descending. Compare F1 ratios exactly.
    order=np.argsort(-p,kind="stable")
    end=np.r_[np.flatnonzero(np.diff(p[order])),len(y)-1]
    tp=y[order].cumsum()[end]
    den=y.sum()+end+1
    best=np.argmax(2*tp/den)
    cutoff=float(p[order[end[best]]])
    pred=p>=cutoff
    obs,avg=calibration_curve(y,p,n_bins=10)
    return dict(cutoff=cutoff,ap=float(average_precision_score(y,p)),f1=float(2*tp[best]/den[best]),
        confusion=confusion_matrix(y,pred,labels=[0,1]).tolist(),brier=float(brier_score_loss(y,p)),
        calibration=dict(observed=obs.tolist(),mean=avg.tolist()),quartiles=np.quantile(p,[.25,.5,.75]).tolist(),
        eligible=int(tp[best]))

def candidates(kind,x,y,seed):
    if kind=="rf":
        for depth in [12,None]:
            rf=RandomForestClassifier(n_estimators=300,max_depth=depth,max_features="sqrt",random_state=seed,n_jobs=10)
            rf.fit(x,y)
            rf.n_jobs=1
            yield depth,rf
    else:
        torch.manual_seed(seed)
        model=network(x.shape[1])
        optimizer=torch.optim.Adam(model.parameters(),lr=.001)
        X=torch.from_numpy(x)
        Y=torch.tensor(y,dtype=torch.float32).view(-1,1)
        for epoch in range(1,21):
            for ids in torch.randperm(len(y)).split(256):
                optimizer.zero_grad()
                loss=torch.nn.functional.binary_cross_entropy_with_logits(model(X[ids]),Y[ids])
                loss.backward()
                optimizer.step()
            if epoch in (10,20): yield epoch,model

def train(d,v,kind,frames,arrays):
    start=time.perf_counter()
    folder=d/str(v)
    folder.mkdir(exist_ok=True)
    receipt=folder/f"{kind}.json"
    path=folder/f"{kind}.joblib"
    if receipt.exists():
        assert read(receipt)["model"]==sha(path)
        return
    tr,va=frames
    x,z=arrays
    seed=int(d.name)
    rows=[]
    best=-1
    for setting,model in candidates(kind,x,tr.Label.to_numpy(),seed):
        p=score(model,z)
        row=metrics(va.Label.to_numpy(),p)
        rows.append(dict(setting=setting,**row))
        if row["ap"]>best:
            best=row["ap"]
            winner=len(rows)-1
            # Snapshot before continuation of the MLP training trajectory.
            joblib.dump(model if kind=="rf" else model.state_dict(),path)
            np.save(folder/f"{kind}.validation.npy",p)
    save(receipt,dict(seed=seed,variant=v,kind=kind,grid=rows,winner=winner,model=sha(path),
         validation=sha(folder/f"{kind}.validation.npy"),audit=sha(d/"audit.json"),
         code=sha(Path(__file__)),seconds=time.perf_counter()-start))
    print(d,v,kind,rows[winner]["ap"],time.perf_counter()-start,flush=True)

def load_model(d,v,kind,n):
    path=d/str(v)/f"{kind}.joblib"
    r=read(path.with_suffix(".json"))
    assert r["model"]==sha(path) and r["audit"]==sha(d/"audit.json")
    obj=joblib.load(path)
    if kind=="rf": return obj
    model=network(n)
    model.load_state_dict(obj)
    return model.eval()

if __name__=="__main__":
    for v in map(int,sys.argv[1:]):
        for seed in range(41,51):
            for k in ["0","3","1"]:
                d=root/k/str(seed)
                if read(d/"audit.json")["invalid"]: continue
                if all((d/str(v)/f"{kind}.json").exists() for kind in ["mlp","rf"]): continue
                if shutil.disk_usage(root).free<4e9: raise RuntimeError("low disk")
                frames,t,arrays=data(d,v)
                for kind in ["mlp","rf"]: train(d,v,kind,frames,arrays)
                del frames,arrays
