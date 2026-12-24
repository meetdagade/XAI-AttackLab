"""Read-only reduction of completed runs. Reuses verified stage tables on restart."""
from pathlib import Path
import json,hashlib,sys
import numpy as np
import pandas as pd
from netflow_inference import out,local,inference
base=local/"test"
def digest(path):
    with path.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
def read(path): return json.loads(path.read_text())
def mean(reps,key): return np.mean([r[key] for r in reps])
def extract(stage):
    folder=base/stage
    manifest=folder/"complete.json"
    path=local/(stage+".parquet")
    receipt=local/(stage+".sha256")
    if receipt.exists() and receipt.read_text()==digest(manifest)+digest(path): return pd.read_parquet(path)
    cases=[]
    results=[]
    coverage=[]
    binds=[]
    for file,h in read(manifest).items():
        p=Path(file)
        assert digest(p)==h
        for name,expected in read(p)["files"].items(): assert digest(p.parent/name)==expected
        header=read(p.parent/"coverage.json")
        k,s=header["dataset"],header["seed"]
        for variant,m in header["models"].items():
            results.append(dict(dataset=k,seed=s,variant=int(variant),**dict(zip(["tn","fp","fn","tp"],m["matrix"])),
                                **{a:m[a] for a in ["ap","f1","brier","cut","rows"]},eligible=sum(m["eligible"].values()),
                                common=sum(header["common"].values()),selected=sum(header["selected"].values()),
                                calibration=json.dumps(m["calibration"])))
            for family,n in m["eligible"].items():
                coverage.append(dict(dataset=k,seed=s,variant=int(variant),family=family,eligible=n,
                                 common=header["common"].get(family,0),selected=header["selected"].get(family,0)))
        for f in sorted(p.parent.glob("*_*/*.json")):
            v,r=f.parent.name.split("_")
            a=read(f)
            common=dict(dataset=k,seed=s,variant=int(v),radius=float(r),source=int(f.stem),pair=header["pairs"][f.stem],
                        family=a["family"],score=a["score"],primary=a["primary"],extended=a["extended"],
                        quartile=1+np.searchsorted(header["models"][v]["quartiles"],a["score"],side="left"))
            if "binding" in a: binds.append(dict(**common,**{"bind_"+key:n for key,n in a["binding"].items()}))
            if a.get("extended_exclusion"):
                cases.append(dict(**common,arm="excluded"))
                continue
            ctrl=a["control"]
            for arm,b in a["arms"].items():
                reps=b.get("reps",[])
                selected=b.get("selected",{})
                row=dict(**common,arm=arm,control=mean(ctrl["reps"],"change"),control_D=mean(ctrl["reps"],"D"),
                    control_selected=ctrl["selected"]["change"],control_selected_D=ctrl["selected"]["D"],
                    noise=mean(a["noise"],"change"),noise_D=mean(a["noise"],"D"),noise_sd=np.std([z["D"] for z in a["noise"]],ddof=1),
                    all_seconds=a["seconds"],control_seconds=a["control_seconds"],D=b.get("D",np.nan),
                    D_sd=np.std([z["D"] for z in reps],ddof=1) if reps else np.nan,
                    event_sd=np.std([z["change"] for z in reps],ddof=1) if reps else np.nan,
                    selected_event=selected.get("change",0),selected_D=selected.get("D",np.nan),
                    shared_event=b.get("shared",{}).get("change",0),shared_D=b.get("shared",{}).get("D",np.nan),
                    disagreement=np.mean([z["change"] and not z["first"] for z in reps]) if reps else 0,
                    flip_D=b["any_D"] if b["flip"] else np.nan,abs_change=b.get("shift",np.nan),
                    lowshift=b.get("shift",1)<=.05,unavailable=int(b["any_index"] is None),
                    **{key:mean(reps,key) if reps else np.nan for key in ["first","jaccard","sign_flips"]},
                    **{"pre_"+key:n for key,n in a["before"].items()},
                    **{"post_"+key:n for key,n in b.get("after",{}).items()})
                row.update({key:val for key,val in b.items() if key not in ["selected","shared","after","reps"]})
                cases.append(row)
    df=pd.DataFrame(cases)
    df.to_parquet(path)
    pd.DataFrame(results).to_csv(local/(stage+"_clean.csv"),index=False)
    pd.DataFrame(coverage).to_csv(local/(stage+"_coverage.csv"),index=False)
    if binds: pd.DataFrame(binds).to_parquet(local/(stage+"_rules.parquet"))
    receipt.write_text(digest(manifest)+digest(path))
    return df

def reduce_stage(stage):
    df=extract(stage)
    clean=pd.read_csv(local/(stage+"_clean.csv"))
    keys=["dataset","variant","radius","arm"]
    g=clean.groupby(["dataset","variant"])
    summary=g[["tn","fp","fn","tp","rows","eligible","common","selected"]].sum().join(g[["ap","f1","brier"]].mean())
    summary.to_csv(out/(stage+"_clean.csv"))
    cov=pd.read_csv(local/(stage+"_coverage.csv"))
    cov.groupby(["dataset","variant","family"])[["eligible","common","selected"]].sum().to_csv(out/(stage+"_coverage.csv"))
    if stage=="extended":
        df.groupby("dataset").agg(selected=("source","size"),excluded=("extended",lambda x:(~x).sum())).to_csv(out/"excluded.csv")
        df=df[df.arm!="excluded"].copy()
    assert df.slots.eq(320).all() and not df[df.arm.isin(["feasible","extended","CAPGD","hybrid"])].violations.sum()
    assert not df.duplicated(keys+["seed","source"]).any()
    df["conditional"]=df.event.where(df.preserve==1)
    df["sensitivity"]=df.event.where(df.lowshift==True)
    df["sensitivity_D"]=df.D.where(df.lowshift==True)
    df["matched_excess"]=df.event-df.control
    df["common_valid"]=df.event.where(df.primary==True)
    metrics=["D","event","control","control_D","matched_excess","preserve","conditional","flip","flip_D","unavailable",
             "abs_change","sensitivity","sensitivity_D","selected_event","selected_D","shared_event","shared_D","disagreement",
             "first","jaccard","sign_flips","common_valid","D_sd","event_sd","noise","noise_D","noise_sd","control_selected",
             "control_selected_D","distance"]
    def pairavg(data,groups,cols):
        return data.groupby(groups+["seed","pair"])[cols].mean().groupby(groups+["seed"]).mean().groupby(groups).mean()
    g=df.groupby(keys)
    stats=g.agg(cases=("source","size"),returns=("preserve","sum"),bad=("violations","sum"),rejects=("reject","sum"),
        slots=("slots","sum"),low_n=("lowshift","sum"),valid_anchors=("primary","sum"),seconds=("seconds","sum"),peak_sample=("rss","max"),
        gradients=("gradients","sum"),event_flow=("event","mean"),D_flow=("D","mean"),fractional=("fractional","sum"))
    stats=stats.join(pairavg(df,keys,metrics))
    stats.to_csv(out/(stage+"_arms.csv"))
    diagnostics=[c for c in df if c.startswith(("pre_","post_"))]
    g[diagnostics].mean().to_csv(out/(stage+"_diagnostics.csv"))
    df.groupby(keys+["quartile"]).agg(n=("source","size"),returns=("preserve","sum"),shift=("abs_change","mean")).to_csv(out/(stage+"_shifts.csv"))
    df.groupby(keys+["family"]).agg(n=("source","size"),returns=("preserve","sum"),event=("event","mean"),D=("D","mean")).to_csv(out/(stage+"_families.csv"))
    if stage!="extended":
        bind=pd.read_parquet(local/(stage+"_rules.parquet"))
        b=bind.groupby(keys[:-1])[[c for c in bind if c.startswith("bind_")]].mean()/320
        b.rename(columns=lambda c:c[5:]).to_csv(out/(stage+"_binding.csv"))
    # Per-arm physical counts, excluding clean/target and shared controls.
    n=stats.slots-stats.rejects+20*stats.returns
    ig=stage in ("primary","factorial","radius","extended")
    stats["explained"]=n
    stats["forward_rows"]=stats.slots-stats.rejects+n*(64 if ig else 2000 if stage.startswith("lime") else 1)
    stats["ig_grad_rows"]=64*n if ig else 0
    stats["lime_draws"]=2000*n if stage.startswith("lime") else 0
    stats[["explained","forward_rows","ig_grad_rows","lime_draws","gradients","seconds","peak_sample"]].to_csv(out/(stage+"_compute.csv"))
    if stage=="primary": inference(df)
    if stage in ["factorial","radius","extended"]:
        col="variant" if stage=="factorial" else "radius"
        if stage=="extended":
            ref=pd.read_parquet(local/"primary.parquet")
            ref=ref[ref.arm=="feasible"].copy()
            ref["arm"]="extended"
            pairs=[(df,ref)]
        else:
            links=[(1,0),(2,0),(4,0),(6,7),(5,7),(3,7)] if stage=="factorial" else [(.05,.1),(.25,.1),(.5,.1)]
            pairs=[(df[df[col]==a],df[df[col]==b]) for a,b in links]
        pieces=[]
        for a,b in pairs:
            fields=["D","event","shared_event","shared_D","preserve"]
            index=["dataset","arm","seed","source","pair"]
            z=a.merge(b,on=index,validate="one_to_one")
            z["comparison"]=stage if stage=="extended" else z[col+"_x"].astype(str)+" minus "+z[col+"_y"].astype(str)
            for f in fields: z[f]=z[f+"_x"]-z[f+"_y"]
            pieces.append(z)
        data=pd.concat(pieces)
        groups=["dataset","arm","comparison"]
        pairavg(data,groups,fields).join(data.groupby(groups).agg(n=("source","size"),paired_D=("D","count"))).to_csv(out/(stage+"_differences.csv"))
    print(stage,len(df),flush=True)

if __name__=="__main__":
    for stage in sys.argv[1:]: reduce_stage(stage)

