"""Verify all completion receipts, write aggregate tables and freeze local files."""
from b1_source import root,save,sha
import json
from pathlib import Path
from statistics import mean,pstdev
import pandas as pd
import numpy as np

def read(p): return json.loads(p.read_text())

names={"0":"UNSW","3":"CIC","1":"ToN"}
seeds=range(41,51)
prices=read(Path("scripts/b1_prices.json"))
models=[]
splits=[]
noise=[]
counts=[]
files={}
def check(p,h=None):
    actual=sha(p)
    if h is not None: assert actual==h,p
    files[str(p)]=actual
for k,label in names.items():
    info=read(root/k/"counts.json")
    counts.append(dict(source=label,full_excluded=info["scout_full"],draw=info["draw"],**info["reasons"],
        family_conflicts=info["family_conflicts"]["primary_family_conflict"]))
    for n in ["counts.json","draw.parquet","scout_full.npy","timings.json"]: check(root/k/n)
    for s in seeds:
        d=root/k/str(s)
        a=read(d/"audit.json")
        assert a["seed"]==s and not a["invalid"]
        check(d/"audit.json")
        for n,h in a["hashes"].items(): check(d/n,h)
        check(d/"rules.json")
        if s==41: check(d/"fixture.json")
        stats=a["stats"]
        row=dict(source=label,seed=s,purged=a["removed"],rounds=len(a["history"])-1)
        for part in stats:
            for f in ["rows","pairs"]: row[part+"_"+f]=stats[part][f]
            row[part+"_positive"]=stats[part]["labels"]["1"]
        for typ in ("pairs","raw","encoded"):
            matrices=[m for key,m in a["history"][-1].items() if key.startswith(typ)]
            assert len(matrices)==(1 if typ=="pairs" else 8)
            row[typ]=sum(int(np.triu(m,1).sum()) for m in matrices)
            assert row[typ]==0
        splits.append(row)
        for v in range(8):
            folder=d/str(v)
            for kind in ["rf","mlp"]:
                p=folder/f"{kind}.json"
                check(p)
                r=read(p)
                assert (r["seed"],r["variant"],r["kind"])==(s,v,kind)
                assert r["audit"]==files[str(d/"audit.json")] and r["code"]==sha(Path("scripts/b1_train.py"))
                check(folder/f"{kind}.joblib",r["model"])
                check(folder/f"{kind}.validation.npy",r["validation"])
                winner=r["winner"]
                assert winner==np.argmax([g["ap"] for g in r["grid"]])
                g=r["grid"][winner]
                (tn,fp),(fn,tp)=g["confusion"]
                models.append(dict(source=label,seed=s,variant=v,kind=kind,setting=str(g["setting"]),
                       ap=g["ap"],f1=g["f1"],cutoff=g["cutoff"],brier=g["brier"],tn=tn,fp=fp,fn=fn,tp=tp,
                       seconds=r["seconds"]))
                if v: continue
                for method in ["lime","ig" if kind=="mlp" else "tree"]:
                    q=folder/f"noise_{kind}_{method}.json"
                    check(q)
                    n=read(q)
                    assert n["model"]==r["model"] and n["code"]==sha(Path("scripts/b1_explain.py"))
                    assert len(n["cases"])==min(tp,5)
                    for case in n["cases"]:
                        assert len(case["repeats"])==20
                        for rep in case["repeats"]:
                            noise.append(dict(source=label,seed=s,kind=kind,method=method,**{key:rep[key] for key in ("seconds","D","change")}))
for path in [*Path("scripts").glob("b1*"),Path("ANALYSIS_PLAN.md"),Path("AMENDMENT_A1.md"),
             root/"env.json",root/"cpu.json",root/"tests.log",root/"extended.json"]: check(path)
assert "OK" in (root/"tests.log").read_text()
save(root/"freeze.json",files)
output=Path("results/build1")
output.mkdir(exist_ok=True,parents=True)
m=pd.DataFrame(models)
sp=pd.DataFrame(splits)
no=pd.DataFrame(noise)
cnt=pd.DataFrame(counts).fillna(0)
for name,frame in [("validation",m),("splits",sp),("counts",cnt)]:
    frame.to_csv(output/f"{name}.csv",index=False)
summary=no.groupby(["source","kind","method"]).agg(repeats=("D","size"),D=("D","mean"),
    sd=("D","std"),change=("change","mean"),seconds=("seconds","mean")).reset_index()
summary.to_csv(output/"noise.csv",index=False)
arms=["continuous","numeric","feasible","extended","Fataki","Mia","PGD continuous","PGD numeric","CAPGD","hybrid"]
budget=[]
for k,label in names.items():
    times=read(root/k/"timings.json")
    for rr in summary[summary.source==label].itertuples():
        for arm in arms:
            if arm in arms[6:] and rr.method!="ig": continue
            sec=rr.seconds
            if arm in ["numeric","feasible","extended","PGD numeric","CAPGD","hybrid"]:
                sec+=mean(times["rounding"])
            if arm in ["feasible","CAPGD","hybrid"]: sec+=mean(times["primary"])
            if arm=="extended": sec+=mean(times["extended"])
            # One matched unchanged search per arm. Two fresh paired series per arm.
            calls=prices["cases"]*len(seeds)*prices["variants"]*len(prices["radii"])
            elapsed=calls*(prices["slots"]*(sec+rr.seconds)+4*prices["repeats"]*rr.seconds)
            rate=prices["cpu_usd_per_physical_core_sec"]*prices["physical_cores"]+prices["memory_usd_per_gib_sec"]*prices["gib"]
            budget.append(dict(source=label,kind=rr.kind,method=rr.method,arm=arm,slot_ms=sec*1000,
                               hours=elapsed/3600,usd=elapsed*rate))
budget=pd.DataFrame(budget)
budget.to_csv(output/"cost.csv",index=False)
# One baseline and one unchanged noise series per case/model/explainer/variant across radii.
baseline=summary.seconds.sum()*prices["cases"]*len(seeds)*prices["variants"]*(1+prices["repeats"])
total=dict(hours=budget.hours.sum()+baseline/3600,usd=budget.usd.sum()+baseline*rate,
           baseline_seconds=baseline,models=len(m),freeze=sha(root/"freeze.json"),training_seconds=m.seconds.sum(),
           noise_repeats=len(no),price=prices)
save(output/"estimate.json",total)
print(total)

lines=["# NetFlow BUILD 1","","A1 was committed as b548b44 before fitting. The split builder computes allocation and collision statistics in memory. Only training and validation partitions are exported for modeling. No holdout evaluation, attack run, Modal job or manuscript change.",""]
def table(columns,rows):
    lines.append("|"+"|".join(columns)+"|")
    lines.append("|"+"|".join(["---"]*len(columns))+"|")
    for row in rows: lines.append("|"+"|".join(map(str,row))+"|")
    lines.append("")

lines+=["## Source exclusions and splits","","Full exclusions precede the stratified draw. Other removals follow it. Family conflicts count affected rows and can overlap removal reasons. The earliest surviving row supplies the stratification family. The retained pool also carries all represented family names.",""]
table(cnt.columns, cnt.astype({c:int for c in cnt if c!="source"}).values)
lines+=["Ranges over seeds. Final overlap sums count cross-partition intersections for unordered pairs and each raw and float32 encoded variant. See [per-split counts](results/build1/splits.csv). Local audit.json contains all matrices by iteration and family balance. Manifest removal bits identify variants. Source IDs are one-based.",""]
def span(y): return str(y.min()) if y.min()==y.max() else f"{y.min()} to {y.max()}"
table(["Source","Train","Validation","Sealed allocation","Purged","Pair / raw / encoded overlap"],
      [[label,*[span(g[c]) for c in ["train_rows","validation_rows","sealed_rows","purged"]],
        " / ".join(str(g[c].sum()) for c in ["pairs","raw","encoded"])] for label,g in sp.groupby("source")])
lines+=["## Validation selection","",f"Verified {len(m)} selected models. Each receipt records both grid scores, the winning validation cutoff, calibration bins and score quartiles. [All variants](results/build1/validation.csv) use bit weights 1 for addresses, 2 for ports and 4 for TTL. Mean primary scores below use equal split weights. Confusion counts sum repeated validation appearances. They do not count unique flows.",""]
table(["Source","Model","AP","F1","Brier","TN / FP / FN / TP","TP range"],
    [[label,kind,*[f"{g[c].mean():.6f}" for c in ["ap","f1","brier"]],
     " / ".join(str(g[c].sum()) for c in ["tn","fp","fn","tp"]),span(g.tp)] for (label,kind),g in m[m.variant==0].groupby(["source","kind"])])
lines+=["## Validation noise and timing","",f"Reduced the timing sample to at most five seeded validation true positives per primary model and split. Each has a clean explanation and twenty unchanged repeats. The {len(no)} repeats below are descriptive, weighted by repeat. SD is the sample deviation of D. No selected-return or matched search was run. LIME treats encoded protocol indicators as categorical and uses train quartiles for continuous features. Independent indicator sampling can create off-manifold neighborhoods. IG and TreeSHAP use fixed references.",""]
table(["Source","Model","Explainer","Repeats","Mean D","SD","Top-five change","ms per score + explanation"],
    [[r.source,r.kind,r.method,r.repeats,f"{r.D:.6f}",f"{r.sd:.6f}",f"{r.change:.3%}",f"{1000*r.seconds:.3f}"] for r in summary.itertuples()])
lines+=["## Modal sizing","",f"At full case capacity the component estimate is {total['hours']:,.1f} single-worker hours and USD {total['usd']:,.2f}. [Detailed slot estimates](results/build1/cost.csv) give milliseconds per supported cell. Gradient arms apply only to MLP/IG. [Inputs and total](results/build1/estimate.json) use [Modal pricing](https://modal.com/pricing) at USD {prices['cpu_usd_per_physical_core_sec']:.7f} per physical core-second plus USD {prices['memory_usd_per_gib_sec']:.8f} per GiB-second, assuming one core and four GiB. Local timings on {read(root/'cpu.json')['Name']} may include concurrent work. No credits assumed.","",
"Each cell uses the primary validation mean per source as a proxy for all variants and radii, plus applicable batched rounding and validator costs. The scenario crosses all radii and variants, assumes every slot is scored and explained, budgets a separate matched control per arm, two sets of fresh paired repeats and shared baseline noise. Rejections could lower spend. Proposal generation, optimization gradients beyond IG, startup, I/O, storage, training and hardware differences are unpriced. Tree timing includes an extra additivity check. These are component projections, with no direct arm timings or measured binding rates.",""]
table(["Arm","Mean ms per slot across supported cells","Worker hours excluding shared baseline","USD excluding shared baseline"],
      [[arm,f"{g.slot_ms.mean():.3f}",f"{g.hours.sum():,.1f}",f"{g.usd.sum():,.2f}"] for arm,g in budget.groupby("arm",sort=False)])
lines+=["## Checks and incidents","","[Additional relation rates](INVARIANT_CHECK_2.md) report the minimum train and validation rates. The secondary screen permits rare exceptions. Original vectors were never repaired. Fixtures corrupt copies of training rows, project constrained fields and independently check the complete decoded vectors. They do not establish physical realizability.",""]
table(["Source","Projected","Violations","After round trip","Original train / validation failures summed over splits"],
      [[label,q["n"],q["violations"],q["after_roundtrip"]," / ".join(str(sum(read(root/k/str(s)/"rules.json")[p]["invalid"] for s in seeds)) for p in ["train","validation"])] for k,label in names.items() for q in [read(root/k/"41"/"fixture.json")]])
lines+=["The first CIC raw matrix was read-only. Retried with a writable copy before completing that split. The synthetic test initially placed F after lower magnitudes. Corrected its expected order and reran the suite. The tie at the cutoff in the original vector still favors E. No seed was replaced.","",
"## Local freeze and resume","",f"SHA-256 of data/build1/freeze.json is `{total['freeze']}`. It indexes model, manifest, validation, configuration, code, test log and environment hashes. Selected model training and validation receipts sum to {total['training_seconds']/3600:.2f} hours across both grids. Keep raw records, source IDs and models local. Use the same environment and scripts. Start a fresh output directory if changing code or inputs.","",
"From the repository root run each script with .venv/Scripts/python -B in this order. Existing completed source, split, model and noise checkpoints are reused.","","~~~text",
"scripts/b1_source.py 0 3 1","scripts/b1_split.py 0 3 1","scripts/b1_rules.py","scripts/b1_tests.py *> data/build1/tests.log","scripts/b1_train.py 0 1 2 3 4 5 6 7","scripts/b1_explain.py 41 42 43 44 45 46 47 48 49 50","scripts/b1_timing.py","scripts/b1_report.py","~~~"]
Path("BUILD1_SUMMARY.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
