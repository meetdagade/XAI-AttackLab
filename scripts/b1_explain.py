"""Unchanged validation explanations only. No search, proposals or holdout loader."""
from b1_train import data,load_model,score,read,root,save,sha,encode,np,torch
from b1_split import codes
from pathlib import Path
import time,sys,os
from statistics import mean,pstdev

def mass(a):
    v=np.abs(np.asarray(a,dtype=float))
    s=v.sum()
    return np.r_[v/s if s else v,float(s==0)]

def top(a):
    a=np.abs(np.asarray(a,dtype=float))
    return [int(i) for i in np.argsort(-a,kind="stable") if a[i]][:5]

def compare(a,b):
    u,v=top(a),top(b)
    union=set(u)|set(v)
    return dict(D=float(np.abs(mass(a)-mass(b)).sum()/2),change=int(set(u)!=set(v)),
                first=int(u[:1]!=v[:1]),jaccard=len(set(u)&set(v))/len(union) if union else 1.,
                sign_flips=int(((np.asarray(a)*np.asarray(b))<0).sum()))

def aggregate(a,names,features):
    return np.bincount([features.index(c) for c in names],weights=a,minlength=len(features))

def ig(model,x,base):
    delta=torch.from_numpy(x-base)
    points=torch.from_numpy(base)+((torch.arange(64)+.5)/64)[:,None]*delta
    points.requires_grad_()
    g=torch.autograd.grad(model(points).sigmoid().sum(),points)[0]
    return (g.mean(0)*delta).numpy()

def explainer(kind,method,model,x,names,seed,bg):
    if method=="ig":
        base=x.mean(axis=0,dtype=float).astype(np.float32)
        return lambda a,s:ig(model,a,base)
    if method=="tree":
        import shap
        obj=shap.TreeExplainer(model,data=x[bg],model_output="probability",feature_perturbation="interventional")
        def tree(a,s):
            val=obj.shap_values(a[None,:],check_additivity=False)[0,:,1]
            assert abs(obj.expected_value[1]+val.sum()-score(model,a[None,:])[0])<1e-4
            return val
        return tree
    from lime.lime_tabular import LimeTabularExplainer
    cat=[i for i,c in enumerate(names) if c in codes]
    obj=LimeTabularExplainer(x,categorical_features=cat,random_state=seed,discretizer="quartile",feature_selection="none")
    def prob(z):
        p=score(model,z)
        return np.c_[1-p,p]
    def lime(a,s):
        rng=np.random.RandomState(s)
        obj.random_state=obj.base.random_state=obj.discretizer.random_state=rng
        result=obj.explain_instance(a,prob,labels=(1,),num_features=len(a),num_samples=2000)
        out=np.zeros(len(a))
        for j,w in result.local_exp[1]: out[j]=w
        return out
    return lime

def run(k,seed,v=0,cap=5):
    d=root/k/str(seed)
    folder=d/str(v)
    frames,t,(x,z)=data(d,v)
    tr,va=frames
    names=encode(tr.iloc[:1],t)[1]
    bg=np.random.default_rng(seed).choice(len(x),100,replace=False)
    for kind,methods in [("mlp",["ig","lime"]),("rf",["tree","lime"])]:
        r=read(folder/f"{kind}.json")
        model=load_model(d,v,kind,x.shape[1])
        p=score(model,z)
        assert np.array_equal(p,np.load(folder/f"{kind}.validation.npy"))
        pool=np.flatnonzero((p>=r["grid"][r["winner"]]["cutoff"])&(va.Label.to_numpy()==1))
        selected=np.sort(np.random.default_rng(seed).choice(pool,min(len(pool),cap),replace=False))
        for method in methods:
            path=folder/f"noise_{kind}_{method}.json"
            if path.exists():
                assert read(path)["model"]==r["model"]
                continue
            explain=explainer(kind,method,model,x,names,seed,bg)
            cases=[]
            for i in selected:
                rows=[]
                for rep in range(21):
                    s=int(np.random.SeedSequence([seed,int(i),rep]).generate_state(1)[0])
                    start=time.perf_counter()
                    prob=float(score(model,z[i:i+1])[0])
                    a=aggregate(explain(z[i],s),names,t["features"])
                    seconds=time.perf_counter()-start
                    assert np.isfinite(a).all()
                    if not rep: clean=a
                    rows.append(dict(seed=s,seconds=seconds,prob=prob,signed=a.tolist(),**compare(clean,a)))
                cases.append(dict(source=int(va.index[i]),family=va.Attack.iloc[i],clean=rows[0],repeats=rows[1:]))
            reps=[r for c in cases for r in c["repeats"]]
            summary={j:[mean(y[j] for y in reps),pstdev(y[j] for y in reps)] for j in ["D","change","seconds"]} if reps else {}
            save(path,dict(dataset=k,seed=seed,variant=v,model=r["model"],kind=kind,method=method,
                           background=tr.index[bg].tolist() if method=="tree" else [],features=t["features"],
                           cases=cases,summary=summary,code=sha(Path(__file__))))
            print(path,summary,flush=True)

if __name__=="__main__":
    for seed in map(int,sys.argv[1:]):
        for k in ["0","3","1"]: run(k,seed)
