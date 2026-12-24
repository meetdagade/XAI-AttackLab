"""Sequential local scoring stages. A run is one stage invocation, including all worker tasks."""
from a2_pilot import *
from a2_shortcuts import out
from b1_train import pd,sha,encode
from b1_source import art
from sklearn.metrics import confusion_matrix,average_precision_score,f1_score,brier_score_loss
from sklearn.calibration import calibration_curve
from datetime import datetime,timezone
import socket,subprocess,traceback,os,hashlib,json,shutil

config=out/"design.json"
spec=read(config)
base=local/"test"
plan=Path("ANALYSIS_PLAN.md")
def stamp(): return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
def git(*args): return subprocess.check_output(["git",*args],text=True).strip()
def kindof(stage): return "rf" if stage in ("tree","lime_rf") else "mlp"
def variants(stage): return range(8) if stage=="factorial" else [0]
def seeds(stage): return spec["secondary" if stage in ("tree","lime_mlp","lime_rf") else "seeds"]
def receipt(d,v,kind):
    a=read(d/str(v)/(kind+".json"))
    return a,a["grid"][a["winner"]]
def clean(te,p,cut):
    y=te.Label.values
    obs,avg=calibration_curve(y,p,n_bins=10,strategy="uniform")
    return dict(cut=cut,ap=float(average_precision_score(y,p)),f1=float(f1_score(y,p>=cut)),
                brier=float(brier_score_loss(y,p)),matrix=confusion_matrix(y,p>=cut).ravel().tolist(),
                calibration=[obs.tolist(),avg.tolist()],rows=len(y))

def worker(job):
    stage,k,s=job
    cap,which=spec["stages"][stage]
    d=root/k/str(s)
    dest=base/stage/("exploratory" if stage=="tree" else ".")/k/str(s)
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/"done.json").exists(): return
    kind=kindof(stage)
    method="lime" if stage.startswith("lime") else "tree" if stage=="tree" else "ig"
    manifest=pd.read_parquet(d/"manifest.parquet")
    m=manifest[(manifest.partition==2)&(manifest.removed_round==-1)].sort_index()
    te=pd.read_parquet(root/k/"pool.parquet").loc[m.index].copy()
    for c in art[0]:
        te[c]=te[c].map({a:int.from_bytes(socket.inet_aton(a),"big") for a in te[c].unique()}).astype("uint32")
    assert te.index.is_unique and te.index.is_monotonic_increasing
    tr=pd.read_parquet(d/"train.parquet")
    assert tr.index.is_monotonic_increasing
    common=te.Label.values==1
    results={}
    for v in variants(stage):
        t=read(d/f"transform{v}.json")
        z=encode(te,t)[0]
        model=load_model(d,v,kind,z.shape[1])
        a,val=receipt(d,v,kind)
        path=dest/f"scores_{v}.npy"
        if path.exists(): p=np.load(path)
        else:
            p=score(model,z)
            with path.with_suffix(".tmp").open("wb") as f: np.save(f,p)
            path.with_suffix(".tmp").replace(path)
        tp=(te.Label.values==1)&(p>=val["cutoff"])
        common &= tp
        results[str(v)]=dict(**clean(te,p,val["cutoff"]),quartiles=val["quartiles"],eligible=te.Attack[tp].value_counts().to_dict())
        del z,model
    pool=np.flatnonzero(common)
    ids=np.sort(np.random.default_rng(s).choice(pool,min(cap,len(pool)),replace=False))
    header=dict(dataset=sources[k],seed=s,stage=stage,kind=kind,method=method,models=results,
                common=te.Attack[common].value_counts().to_dict(),selected=te.Attack.iloc[ids].value_counts().to_dict(),
                pairs={str(te.index[i]):str(m.pair.iloc[i]) for i in ids})
    save(dest/"coverage.json",header)
    for v in variants(stage):
        t=read(d/f"transform{v}.json")
        x=encode(tr,t)[0]
        z=encode(te,t)[0]
        model=load_model(d,v,kind,x.shape[1])
        p=np.load(dest/f"scores_{v}.npy")
        study=Study(tr,x,t,model,kind,method,s,results[str(v)]["cut"])
        save(dest/f"features_{v}.json",dict(features=study.f,background=tr.index[study.bg].tolist(),target=int(tr.index[tr.Label==0][0])))
        for r in [spec["main"]]+(spec["sweep"] if stage=="radius" else []):
            folder=dest/f"{v}_{r}"
            folder.mkdir(exist_ok=True)
            for i in ids:
                if shutil.disk_usage(base).free<5e9: raise RuntimeError("low disk")
                info=checkpoint(folder,te.iloc[i],z[i],p[i],r,study,which,step=spec["step"],iters=spec["iters"])
                assert info["source"]==te.index[i] and (folder/f"{te.index[i]}.npz").exists()
                assert len(info["arms"])==len(which)-info.get("extended_exclusion",0)
                for arm,res in info["arms"].items():
                    assert res["slots"]==info["control"]["slots"]==spec["slots"]
                    if arm in ("feasible","extended","CAPGD","hybrid"): assert not res["violations"]
        del study,x,z,model
    save(dest/"done.json",dict(end=stamp(),files={str(f.relative_to(dest)):sha(f) for f in sorted(dest.rglob("*")) if f.is_file()}))
    print(stamp(),stage,k,s,len(ids),flush=True)

def record(path,s):
    with path.open("a",encoding="utf8") as f: f.write(s+"\n")
def stage_run(stage):
    folder=base/stage
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/"complete.json").exists(): return
    files=[*Path("scripts").glob("a2_*.py"),Path("scripts/netflow_tree_check.py"),config]
    code=git("rev-parse","HEAD")
    assert not git("status","--porcelain","--",*[str(f) for f in files])
    frozen=read(root/"freeze.json")
    assert sha(root/"freeze.json")=="01df3b2ada284a697ff57d9b2248a39fd430132754dd2406e128b057b09ae3f1"
    jobs=[(stage,k,s) for s in seeds(stage) for k in sources]
    entries={}
    kind=kindof(stage)
    for k in sources: assert sha(root/k/"pool.parquet")==read(root/k/"counts.json")["pool"]
    for _,k,s in jobs:
        d=root/k/str(s)
        for v in variants(stage):
            a,val=receipt(d,v,kind)
            checks=[d/"manifest.parquet",d/"audit.json",d/"train.parquet",d/f"transform{v}.json",d/str(v)/f"{kind}.json",d/str(v)/f"{kind}.joblib",root/"env.json"]
            for f in checks: assert sha(f)==frozen[str(f)]
            entries[f"{k}/{s}/{v}"]=dict(cutoff=val["cutoff"],model=a["model"],manifest=frozen[str(checks[0])],transform=frozen[str(checks[3])])
    attempt=len(list(folder.glob("access*.json")))+1
    access=folder/f"access{attempt}.json"
    save(access,dict(entries=entries,code=code,hashes={str(f):sha(f) for f in files},env=sha(root/"env.json")))
    start=stamp()
    first="yes" if stage=="primary" and attempt==1 else "first RF" if stage=="tree" and attempt==1 else "first added variants" if stage=="factorial" and attempt==1 else "no"
    def line(end,outcome,incident):
        return f"| {start} / {end} | Codex | UNSW CIC ToN {min(seeds(stage))}–{max(seeds(stage))} | {first} | 8eef404 + b548b44 + 7148681 / {code} / {sha(root/'env.json')} | {access.as_posix()} {sha(access)} | same index / {sha(config)} | .venv/Scripts/python -B scripts/a2_run.py {stage} | {outcome} | {incident} |"
    pending=line("running","pending","")
    doc=plan.read_text(encoding="utf8")
    marker="| | | | | | | | | | |"
    if marker in doc: doc=doc.replace(marker,pending)
    else:
        pos=doc.index("\n\nBefore test access")
        doc=doc[:pos]+"\n"+pending+doc[pos:]
    plan.write_text(doc,encoding="utf8")
    record(Path("PROGRESS.md"),f"\n{start} started logged {stage} run {attempt}.")
    print(start,stage,"started",flush=True)
    incident=""
    try:
        with ProcessPoolExecutor(spec["workers"]) as pool:
            list(pool.map(worker,jobs,chunksize=1))
        final=folder/"complete.json"
        save(final,{str(f):sha(f) for f in sorted(folder.glob("exploratory/*/*/done.json" if stage=="tree" else "*/*/done.json"))})
        assert len(read(final))==len(jobs)
    except BaseException:
        incident=f"A2-{stage}-{attempt}"
        final=folder/f"failure{attempt}.json"
        save(final,dict(error=traceback.format_exc(),completed=[str(f) for f in folder.glob("exploratory/*/*/done.json" if stage=="tree" else "*/*/done.json")]))
        raise
    finally:
        end=stamp()
        outcome=f"{final.as_posix()} {sha(final)}"
        plan.write_text(plan.read_text(encoding="utf8").replace(pending,line(end,outcome,incident or "none")),encoding="utf8")
        record(Path("PROGRESS.md"),f"\n{end} {stage} {incident or 'completed'}. {outcome}")
        if not incident: record(Path("TODO.md"),f"- [x] Logged {stage} scoring")
        print(end,stage,outcome,flush=True)

if __name__=="__main__":
    stages=list(spec["stages"])
    for stage in stages if sys.argv[1]=="all" else sys.argv[1:]:
        assert all((base/a/"complete.json").exists() for a in stages[:stages.index(stage)])
        stage_run(stage)


