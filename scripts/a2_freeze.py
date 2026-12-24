from a2_pilot import *
from a2_engine import rules,extra,drift
from b1_explain import ig,aggregate,compare
from b1_rules import schema,validate
from b1_train import pd,sha
from a2_review import review,table
from a2_shortcuts import out
import importlib.metadata as meta
import platform

def check():
    assert sha(root/"freeze.json")=="01df3b2ada284a697ff57d9b2248a39fd430132754dd2406e128b057b09ae3f1"
    frozen=read(root/"freeze.json")
    for name,h in frozen.items():
        assert sha(Path(name))==h,name
    env=read(root/"env.json")
    assert platform.python_version()==env["python"]
    for pkg in ["torch","numpy","pandas","scikit-learn","lime","shap","scipy","pyarrow"]:
        assert meta.version(pkg)==env["packages"][pkg],pkg
    for k in sources:
        d=root/k/"41"
        (tr,va),t,(x,z)=data(d,0)
        m=load_model(d,0,"mlp",x.shape[1])
        a=Study(tr,x,t,m,"mlp","ig",41,.5)
        b,g=a.eval(z[:16],range(16),np.zeros(len(a.f)),True)
        c=np.array([aggregate(ig(m,v,a.base.numpy()),a.names,a.f) for v in z[:16]])
        np.testing.assert_allclose(b,c,atol=1e-6)
        np.testing.assert_allclose(drift(c[0],b),[compare(c[0],v)["D"] for v in b])
        raw=va[schema].iloc[:320].to_numpy(float)
        raw[::2,10:17]+=1
        for added in [[],extra]:
            checks=rules(raw)
            expected=validate(pd.DataFrame(raw,columns=schema),added).values
            assert np.array_equal(expected,np.logical_and.reduce([v for k,v in checks.items() if k not in extra or k in added]))
        p=score(m,z)
        i=np.flatnonzero((p>.5)&(va.Label.values==1))[0]
        first,second=[a.case(va.iloc[i],z[i],p[i],.1,arms+["extended"])[1] for _ in range(2)]
        for key in first: np.testing.assert_array_equal(first[key],second[key])
    print("Freeze hashes, versions, IG, drift, validator and seeded replay passed",flush=True)

if __name__=="__main__":
    check()
    stats,means,counts,binding,timing=review("pilot")
    assert timing.cases.eq(60).all() and (means.iloc[:,1:]>0).all().all()
    assert stats.loc[stats.arm.isin(["CAPGD","hybrid","extended","feasible"]),"bad"].sum()==0
    # Local budget. Sensitivity comparisons use paired numeric / feasible arms.
    plan=dict(primary=[200,arms],factorial=[50,["numeric","feasible"]],radius=[50,["numeric","feasible"]],
              extended=[200,["extended"]],tree=[8,arms[1:5]],lime_mlp=[4,arms[1:5]],lime_rf=[4,arms[1:5]])
    save(out/"design.json",dict(stages=plan,workers=3,step=.5,iters=20,seeds=list(range(41,51)),secondary=[41,42,43],
                                 slots=320,pilot=20,main=.1,sweep=[.05,.25,.5]))
    cost=pd.read_csv("results/build1/cost.csv")
    rows=[]
    for stage,(cap,which) in plan.items():
        cells={"factorial":8,"radius":4}.get(stage,1)
        if stage in ("tree","lime_mlp","lime_rf"):
            q=cost[(cost.kind==("mlp" if stage=="lime_mlp" else "rf"))&(cost.method==("tree" if stage=="tree" else "lime"))]
            seconds=q.slot_ms.mean()/1000*(320*(len(which)+1)+61+20*len(which))
            jobs=9
        else:
            seconds=timing.seconds.mean() if stage=="primary" else stats[stats.arm.isin(which)].groupby("dataset").seconds.sum().mean()+.08
            jobs=30
        rows.append(dict(stage=stage,cap=cap,cases=jobs*cells*cap,seconds=seconds,hours=seconds*jobs*cells*cap/10800))
    costs=pd.DataFrame(rows)
    costs.to_csv(out/"budget.csv",index=False)
    Path("PILOT_REPORT.md").write_text("""# Validation pilot and setting freeze

No test scoring. Each source uses 20 seeded validation true positives on each of 41–43, artifact-free MLP/IG. The saved pilot receipts under data/a2/pilot/<source key>/<seed>/<source ID>.json and matching NPZ traces feed scripts/a2_review.py. Source keys 0, 3 and 1 mean UNSW, CIC and ToN. All tables below use results/a2/.

## Return coverage, drift and runtime

pilot_arms.csv gives fresh mean D conditional on a preserved return, primary-rule violations of selected returns (extended checks include additional rules), rejected slots and mean seconds per case excluding shared work. A missing return contributes zero joint success and no drift. All control and evaluated arm receipts passed the 320-slot assertion.

"""+table(stats)+"""

pilot_timing.csv includes shared explanation work and trace compression. Excluded counts refer only to additional anchor failures.

"""+table(timing)+"""

## Adaptive checks

pilot_paired.csv gives mean within-case D differences against continuous, numeric, feasible and feasible random search respectively. pilot_counts.csv gives common returns. Every observed mean difference is positive. Sparse feasible returns limit interpretation. This is a validation sanity check, with no formal noninferiority claim.

"""+table(means)+"\n\n"+table(counts)+"""

## Rule binding

pilot_binding.csv uses all rounded numeric proposals, including repeats and those outside the final radius. Rule failures overlap. Primary and extended rows are conjunction rejection rates. Radius and precision checks can add rejections.

"""+table(binding)+"""

## Implementation and freeze

The first schedule passed the checks. Freeze step 0.5 times radius, 16 starts and 20 batches including initialization. No grid optimization. See scripts/a2_engine.py and results/a2/design.json. No pilot execution bug was observed. Preflight checks include alternate rule evaluation, seeded replay and agreement with Build 1 IG. Radius overshoot from rounding is charged as rejection for random search. Numeric PGD projects overshooting coordinates back to the anchor. Original records remain untouched.

The mappings below implement the adaptations specified in ANALYSIS_PLAN.md and A1. They are not exact paper replications.

* Uniform offsets are shared by continuous, numeric and both filters. Frozen relations alone define feasibility. No additional nonnegativity constraint. Continuous invalidity and fractional integer values are recorded separately.
* Fataki uses the 20 by 16 forward draw budget in one vectorized call on IN_BYTES, IN_PKTS and forward IAT fields, without updating rates. Integer increments round down. Jaccard and first change are archived.
* Mia uses 20 generations of 16. Minimize equally weighted signed L1 divided by summed norms and full-rank footrule divided by its maximum, targeting the first benign training attribution. Select the best half, uniform crossover and 15% per-coordinate replacement. Invalid proposals rank last.
* PGD differentiates through midpoint IG with sign steps. Every fourth batch, halve the step for non-improving trajectories and restore their best offsets. CAPGD restores violated bounds in pairs, keeps TCP and ICMP blocks at the anchor and restores totals on residual failures. Hybrid switches after 160 slots to crossover and mutation ranked by domination count for drift, preservation and proximity with drift tie-breaks.
* Seed streams use the split and source ID. Shared controls execute 320 slots with the same seeds across arms. Fresh paired explanations use common random numbers, including on unchanged pairs. LIME's independent noise is measured separately. Trajectory columns are decoded distance, probability, D, objective and admission. Saved inputs and deterministic streams reproduce proposals. Preprocessing, training and background follow Build 1. Environment lock is data/build1/env.json, indexed by data/build1/freeze.json.

## Prospective local budget

budget.csv uses validation means from pilot_timing.csv for primary, pilot_arms.csv plus an assumed shared 0.08 seconds for IG sensitivities and results/build1/cost.csv for slower methods assuming all proposals scored. Hours assume three workers without overhead. Caps preserve every split. Factorial and radius isolate numeric and feasible random search with a matched reference. The extended filter reuses the primary selection. TreeSHAP and both LIME runs use numeric, feasible, Fataki and Mia. No gradients for those explainers.

"""+table(costs)+"\n",encoding="utf8")


