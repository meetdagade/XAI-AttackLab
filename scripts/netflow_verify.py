"""Cross-check completed receipts and independent arithmetic against saved A2 aggregates."""
from netflow_extract import Path,base,read,digest,out,local,pd,np
from scipy.stats import t
from datetime import datetime

def verify():
    plan=Path("ANALYSIS_PLAN.md").read_text()
    runs=[line.strip("| ").split(" | ") for line in plan.splitlines() if line.startswith("| 20")]
    spec=read(out/"design.json")
    totals=[]
    for fields in runs:
        assert len(fields)==10
        start,end=fields[0].split(" / ")
        elapsed=(datetime.fromisoformat(end)-datetime.fromisoformat(start)).total_seconds()
        assert elapsed>=0
        for i in [5,8]:
            p,h=fields[i].split()
            assert digest(Path(p))==h
        label=fields[7].split()[-1]
        totals.append(dict(stage=label,start=start,end=end,seconds=elapsed,incident=fields[9]))
    assert len(totals)==8
    pd.DataFrame(totals).to_csv(out/"run_times.csv",index=False)
    a=pd.read_parquet(local/"primary.parquet")
    cols=["dataset","seed","source"]
    ref=a[a.arm=="feasible"].set_index(cols)
    audit=[]
    for stage,(cap,arms) in spec["stages"].items():
        d=pd.read_parquet(local/(stage+".parquet"))
        assert d.slots.eq(320).all() and set(d.arm)==set(arms)
        assert d.groupby(cols+["variant","radius"]).size().eq(len(arms)).all()
        assert d.groupby(["dataset","seed","arm","variant","radius"]).size().eq(cap).all()
        assert d[d.arm.isin(["feasible","CAPGD","extended","hybrid"])].violations.sum()==0
        assert (d.event<=d.preserve).all()
        assert (d.distance.dropna()<=d.loc[d.distance.notna(),"radius"]+1e-9).all()
        assert (d[d.preserve==0].D.isna()).all()
        if stage=="extended": assert ref.index.sort_values().equals(d.set_index(cols).index.sort_values())
        if stage=="factorial": assert d.groupby(cols).variant.nunique().eq(8).all()
        if stage=="radius": assert d.groupby(cols).radius.nunique().eq(4).all()
        for (dataset,v,r),x in d.groupby(["dataset","variant","radius"]):
            n=len(x.drop_duplicates(cols))
            # clean, independent repeats, fresh clean, control search, fresh control
            shared=n*(1+20+20+320+20)
            audit.append(dict(stage=stage,dataset=dataset,variant=v,radius=r,cases=n,arms=len(arms),
               slots=x.slots.sum(),rejected=x.reject.sum(),returns=x.preserve.sum(),
               feasible_violations=x[x.arm.isin(["feasible","CAPGD","extended","hybrid"])].violations.sum(),
               shared_explanations=shared,control_slots=n*320,shared_forward_rows=shared*(1 if stage=="tree" else 2000 if stage.startswith("lime") else 64),
               seconds=x.drop_duplicates(cols).all_seconds.sum()))
    pd.DataFrame(audit).to_csv(out/"verification.csv",index=False)
    ix=["dataset","seed","pair","source"]
    numeric=a[a.arm=="numeric"].set_index(ix)
    feasible=a[a.arm=="feasible"].set_index(ix)
    inf=pd.read_csv(out/"inference.csv")
    splits=pd.read_csv("results/build1/splits.csv")
    for rec in inf.itertuples():
        measure=numeric.D-feasible.D if rec.contrast=="cost" else feasible.event-feasible.control
        sub=measure.loc[rec.dataset].dropna()
        w=1/sub.groupby(level=["seed","pair"]).transform("size")
        diffs=(sub*w).groupby(level="seed").sum()/w.groupby(level="seed").sum()
        q=splits[splits.source==rec.dataset]
        center=diffs.mean()
        width=t.ppf(.975,9)*diffs.std()*np.sqrt(.1+np.mean(q.sealed_pairs/q.train_pairs))
        np.testing.assert_allclose([rec.mean,rec.low,rec.high],[center,center-width,center+width])
        assert len(sub)==rec.n
    print("Verified recorded digests, budgets, matching, selected distances, feasibility, primary estimands and corrected intervals.")
if __name__=="__main__": verify()
