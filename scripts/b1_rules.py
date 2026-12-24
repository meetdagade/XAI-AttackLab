"""Full original-unit rule evaluation. Projection below is exclusively a unit-test fixture."""
import numpy as np
import pandas as pd
from b1_source import root,save
from b1_split import encode
import json

retrans=["RETRANSMITTED_"+d+"_"+u for d in ("IN","OUT") for u in ("BYTES","PKTS")]
tcp=["TCP_FLAGS","CLIENT_TCP_FLAGS","SERVER_TCP_FLAGS","TCP_WIN_MAX_IN","TCP_WIN_MAX_OUT"]+retrans
bounds=[("FLOW_START_MILLISECONDS","FLOW_END_MILLISECONDS"),("SHORTEST_FLOW_PKT","LONGEST_FLOW_PKT"),
        ("MIN_IP_PKT_LEN","MAX_IP_PKT_LEN"),("MIN_TTL","MAX_TTL")]+[(c,c[14:]) for c in retrans]
schema=list(pd.read_csv("data/netflow_v3/0.csv",nrows=0))[:-2]

def extra(x):
    relations={}
    for d in ["IN","OUT"]:
        b=x[d+"_BYTES"]
        p=x[d+"_PKTS"]
        relations[d+" bytes >= packets"]=b>=p
        relations[d+" bytes >= packets * shortest"]=b>=p*x.SHORTEST_FLOW_PKT
        relations[d+" bytes <= packets * longest"]=b<=p*x.LONGEST_FLOW_PKT
        relations[d+" bytes >= packets * min IP"]=b>=p*x.MIN_IP_PKT_LEN
        relations[d+" bytes <= packets * max IP"]=b<=p*x.MAX_IP_PKT_LEN
        relations[d+" duration <= flow"]=x["DURATION_"+d]<=x.FLOW_DURATION_MILLISECONDS
        relations[d+" zero packet implies zero bytes"]=(p!=0)|(b==0)
    return relations

def validate(x,extended=()):
    if not set(schema)<=set(x): raise ValueError("incomplete full vector")
    ok=np.isfinite(x[schema]).all(axis=1)
    for a,b in bounds: ok &= x[a]<=x[b]
    ok &= x.IN_PKTS+x.OUT_PKTS>0
    flags=x[["CLIENT_TCP_FLAGS","SERVER_TCP_FLAGS"]]
    ints=flags.where(np.isfinite(flags),0).astype("int64")
    ok &= (flags==ints).all(axis=1)&(x.TCP_FLAGS==(ints.CLIENT_TCP_FLAGS|ints.SERVER_TCP_FLAGS))
    ok &= (x.PROTOCOL==6)|x[tcp].eq(0).all(axis=1)
    ok &= x.ICMP_TYPE//256==x.ICMP_IPV4_TYPE
    if extended:
        checks=extra(x)
        for c in extended: ok &= checks[c]
    return ok

def fixture(train,t,n=100000):
    # Deliberately corrupt constrained fields on independent copies, project, then
    # simulate the model's precision. Never write back to the source.
    rng=np.random.default_rng(41)
    x=train.sample(n,replace=True,random_state=41)[schema].reset_index(drop=True)
    x["IN_PKTS"]=rng.integers(1,1000,n)
    x["OUT_PKTS"]=rng.integers(0,1000,n)
    for c in tcp+["ICMP_TYPE","ICMP_IPV4_TYPE","SHORTEST_FLOW_PKT","MIN_IP_PKT_LEN"]:
        x[c]=rng.integers(0,256,n)
    before=int((~validate(x)).sum())
    for lo,hi in bounds:
        x[lo]=np.minimum(x[lo],x[hi])
    x.loc[x.PROTOCOL!=6,tcp]=0
    x["TCP_FLAGS"]=x.CLIENT_TCP_FLAGS|x.SERVER_TCP_FLAGS
    x["ICMP_IPV4_TYPE"]=x.ICMP_TYPE//256
    pre=int((~validate(x)).sum())
    z,names=encode(x,t)
    for j,c in enumerate(t["mu"]):
        value=z[:,j].astype(float)*t["sd"][c]+t["mu"][c]
        x[c]=np.rint(value) if train[c].dtype.kind in "iu" else value
    for c,levels in t["levels"].items():
        ids=z[:,np.array(names)==c].argmax(1)
        x[c]=np.asarray(levels)[ids]
    bad=int((~validate(x)).sum())
    return dict(n=n,invalid_before=before,violations=pre,after_roundtrip=bad)

def run():
    stats={}
    for k in ["0","3","1"]:
        for seed in range(41,51):
            d=root/k/str(seed)
            r={}
            for part in ["train","validation"]:
                x=pd.read_parquet(d/f"{part}.parquet")
                r[part]=dict(n=len(x),invalid=int((~validate(x)).sum()),
                             passed={c:int(y.sum()) for c,y in extra(x).items()})
                if seed==41 and part=="train":
                    check=fixture(x,json.loads((d/"transform0.json").read_text()))
                    save(d/"fixture.json",check)
                    print(k,check,flush=True)
                    assert check["invalid_before"] and not (check["violations"] or check["after_roundtrip"])
            stats[k+"/"+str(seed)]=r
            save(d/"rules.json",r)
    names=list(r["train"]["passed"])
    def gate(c,p):
        return all(1000*s[p]["passed"][c]>=999*s[p]["n"] for s in stats.values())
    mined=[c for c in names if gate(c,"train")]
    admitted=[c for c in mined if gate(c,"validation")]
    save(root/"extended.json",dict(mined=mined,admitted=admitted,stats=stats))
    lines=["# Additional relation screen","","Minimum pass percentages across splits, train / validation. The screen requires at least 99.9% in each training partition before applying the same threshold to each validation partition. Rates for training failures are diagnostic. These rules never modify primary feasibility. Shortest and longest refer to flow packets. IP bounds use IP packet lengths. Flow duration uses FLOW_DURATION_MILLISECONDS.","","|Relation|UNSW|CIC|ToN|Train screen|Admit|","|---|---|---|---|---|---|"]
    for c in names:
        cells=[]
        for k in ["0","3","1"]:
            cells.append(" / ".join(f"{min(s[p]['passed'][c]/s[p]['n'] for key,s in stats.items() if key.startswith(k+'/')):.7%}" for p in ["train","validation"]))
        lines.append("|"+"|".join([c,*cells,str(c in mined),str(c in admitted)])+"|")
    lines+=["","Exact counts per split are in local data/build1/extended.json. Comparisons use integer counts before rounding."]
    from pathlib import Path
    Path("INVARIANT_CHECK_2.md").write_text("\n".join(lines)+"\n")

if __name__=="__main__": run()
