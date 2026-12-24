from pathlib import Path
import json,sys
import pandas as pd

def table(df):
    def fmt(v):
        if pd.isna(v): return "—"
        if isinstance(v,float): return f"{v:.6g}"
        return str(v)
    return "\n".join(["|"+"|".join(map(str,df.columns))+"|","|"+"---|"*len(df.columns)]+["|"+"|".join(map(fmt,row))+"|" for row in df.itertuples(index=False,name=None)])

def review(tag):
    rows=[]
    binds=[]
    timing=[]
    names={"0":"UNSW","3":"CIC","1":"ToN"}
    for f in sorted(Path("data/a2",tag).glob("*/*/*.json")):
        k=names[f.parent.parent.name]
        a=json.loads(f.read_text())
        assert a["control"]["slots"]==320
        timing.append(dict(dataset=k,seconds=a["seconds"],excluded=int(not a["extended"])))
        binds.append(dict(dataset=k,**a["binding"]))
        for arm,r in a["arms"].items():
            rows.append(dict(dataset=k,seed=int(f.parent.name),case=a["source"],arm=arm,D=r.get("D"),slots=r["slots"],seconds=r["seconds"],bad=r["violations"],rejects=r["reject"]))
    df=pd.DataFrame(rows)
    df.to_csv(f"data/a2/{tag}.csv",index=False)
    assert df.slots.eq(320).all()
    stats=df.groupby(["dataset","arm"]).agg(cases=("slots","size"),returns=("D","count"),mean_D=("D","mean"),bad=("bad","sum"),rejects=("rejects","sum"),seconds=("seconds","mean")).reset_index()
    wide=df.pivot(index=["dataset","seed","case"],columns="arm",values="D")
    diff=pd.DataFrame({a:wide[a]-wide[b] for a,b in zip(["PGD","PGDnumeric","CAPGD","hybrid"],["continuous","numeric","feasible","feasible"])})
    check=diff.groupby(level=0).mean().reset_index()
    count=diff.groupby(level=0).count().reset_index()
    bind=(pd.DataFrame(binds).groupby("dataset").mean()/320).T.rename_axis("rule").reset_index()
    tm=pd.DataFrame(timing).groupby("dataset").agg(cases=("seconds","size"),seconds=("seconds","mean"),excluded=("excluded","sum")).reset_index()
    print(table(stats),table(check),table(count),table(tm),sep="\n")
    dest=Path("results/a2")
    for name,t in zip(["arms","paired","counts","binding","timing"],[stats,check,count,bind,tm]):
        t.to_csv(dest/f"{tag}_{name}.csv",index=False)
    return stats,check,count,bind,tm
if __name__=="__main__": review(sys.argv[1])
