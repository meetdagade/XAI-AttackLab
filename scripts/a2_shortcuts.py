"""Development-only baselines. No holdout arrays."""
from b1_train import data,root,read,save,metrics,np,pd,encode,Path
from b1_source import base
from sklearn.tree import DecisionTreeClassifier
from collections import Counter
import zipfile

out=Path("results/a2")
out.mkdir(parents=True,exist_ok=True)
sources={"0":"UNSW","3":"CIC","1":"ToN"}

def run(k,s):
    d=root/k/str(s)
    path=Path("data/a2")/f"shortcut_{k}_{s}.json"
    path.parent.mkdir(exist_ok=True)
    if path.exists(): return read(path)
    (tr,va),t,(x,z)=data(d,0)
    names=np.array(encode(tr.iloc[:1],t)[1])
    noise=read(d/"0/noise_mlp_ig.json")
    a=np.abs([c["clean"]["signed"] for c in noise["cases"]])
    a=a/np.maximum(a.sum(1,keepdims=True),1e-30)
    weights=dict(zip(noise["features"],a.mean(0).tolist()))
    def fit(mask):
        m=DecisionTreeClassifier(max_depth=3,random_state=s).fit(x[:,mask],tr.Label)
        r=metrics(va.Label.to_numpy(),m.predict_proba(z[:,mask])[:,1])
        return r["ap"],r["f1"]
    full=fit(names==names)
    rows=[]
    for c,w in weights.items():
        one=fit(names==c)
        without=fit(names!=c) if c in sorted(weights,key=weights.get,reverse=True)[:5] else (None,None)
        rows.append(dict(dataset=sources[k],seed=s,feature=c,ig=w,single_ap=one[0],single_f1=one[1],
                    full_ap=full[0],full_f1=full[1],without_ap=without[0],without_f1=without[1],
                    loss=full[0]-without[0] if without[0]!=None else None))
    save(path,rows)
    return rows

if __name__=="__main__":
    u=pd.read_parquet(root/"0/draw.parquet")
    tab=pd.crosstab(u.Attack,u.reason)
    ids=iter(np.load(root/"0/scout_full.npy"))
    i=next(ids)
    cnt=Counter()
    with zipfile.ZipFile(base/"0.zip") as f, f.open(read(base/"0.sample.json")["member"]) as g:
        next(g)
        for n,row in enumerate(g,1):
            if n==i:
                cnt[row.rstrip().rsplit(b",",1)[1].decode().strip('"')]+=1
                i=next(ids,None)
                if i is None: break
    assert sum(cnt.values())==read(root/"0/counts.json")["scout_full"]
    tab.join(pd.Series(cnt,name="before_draw"),how="outer").fillna(0).astype(int).to_csv(out/"unsw.csv")
    rows=[]
    for s in range(41,51):
        for k in sources:
            rows.extend(run(k,s))
    df=pd.DataFrame(rows)
    df.to_csv("data/a2/shortcut.csv",index=False)
    df.groupby(["dataset","feature"]).agg({**{c:"mean" for c in df.columns[3:]},"seed":"count","without_f1":"count"}).rename(columns={"without_f1":"ablation_splits"}).to_csv(out/"shortcut.csv")

