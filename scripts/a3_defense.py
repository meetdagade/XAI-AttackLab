"""Exploratory A3 defenses. Validation preparation and separately logged common-TP evaluation."""
from a3_run import *
from b1_train import metrics,network,joblib
from a3_engine import mass
from scipy.stats import t as student
from a3_stats import paired,export
from a3_report import show,verified
import copy
subset=[j for j in jobs if j[1]<=63]
labels=['smooth','ensemble','augment']
settings=dict(noise_sd=.05,antithetic_pairs=4,augmentation_sd=.05,extra_seeds=[1000,2000,3000,4000],cap=100,validation_cap=5)
class Ensemble(torch.nn.Module):
    def __init__(self,models):
        super().__init__()
        self.members=torch.nn.ModuleList(models)
    def forward(self,x):
        # score() expects logits. For the actual mean probability use direct scoring below.
        return torch.logit(self.prob(x),eps=1e-7)
    def prob(self,x):return torch.stack([m(x).sigmoid() for m in self.members]).mean(0)
def predict(model,z):
    if isinstance(model,Ensemble):
        with torch.no_grad():return model.prob(torch.from_numpy(z)).flatten().numpy()
    return score(model,z)
class Defended(Study):
    def __init__(self,name,*args):
        self.name=name
        super().__init__(*args)
    def eval(self,z,seeds,clean=None,grad=False):
        if self.name=='augment':return super().eval(z,seeds,clean,grad)
        x=torch.from_numpy(z).requires_grad_()
        if self.name=='smooth':
            # Reset the same validation-frozen quadrature for every input and gradient.
            rng=np.random.default_rng([self.seed,731])
            eps=rng.normal(0,settings['noise_sd'],(settings['antithetic_pairs'],len(self.num)))
            shifts=torch.zeros(2*len(eps),x.shape[1])
            shifts[:,:len(self.num)]=torch.tensor(np.vstack([eps,-eps]),dtype=torch.float32)
        else:shifts=torch.zeros(1,x.shape[1])
        delta=x[:,None,:]+shifts[None,:,:]-self.base
        pts=self.base+((torch.arange(64)+.5)/64)[None,None,:,None]*delta[:,:,None,:]
        y=self.model.prob(pts) if self.name=='ensemble' else self.model(pts).sigmoid()
        g=torch.autograd.grad(y.sum(),pts,create_graph=grad)[0]
        v=(g.mean(2)*delta).double().mean(1)
        a=torch.zeros(len(z),len(self.f),dtype=torch.float64).index_add(1,self.mapping,v)
        direction=None
        if grad:
            b=a.abs()
            loss=(b/b.sum(1,keepdim=True).clamp_min(1e-30)-torch.tensor(mass(clean)[:-1])).abs().sum()
            direction=torch.autograd.grad(loss,x)[0][:,:len(self.num)].sign().numpy()
        return a.detach().numpy(),direction

def fit_one(dest,seed,x,y,z,vy,n,augment):
    path=dest.with_suffix('.joblib')
    receipt=dest.with_suffix('.json')
    if not receipt.exists():
        torch.manual_seed(seed)
        model=network(x.shape[1])
        opt=torch.optim.Adam(model.parameters(),lr=.001)
        X=torch.from_numpy(x)
        Y=torch.tensor(y,dtype=torch.float32).view(-1,1)
        best=-1
        rows=[]
        for epoch in range(1,21):
            for ids in torch.randperm(len(y)).split(256):
                batch=X[ids]
                if augment:batch[:,:n]+=torch.randn_like(batch[:,:n])*settings['augmentation_sd']
                opt.zero_grad()
                loss=torch.nn.functional.binary_cross_entropy_with_logits(model(batch),Y[ids])
                loss.backward()
                opt.step()
            if epoch in (10,20):
                row=metrics(vy,score(model,z))
                rows.append(dict(epoch=epoch,**row))
                if row['ap']>best:
                    best=row['ap']
                    winner=epoch
                    joblib.dump(model.state_dict(),path)
        save(receipt,dict(grid=rows,epoch=winner,seed=seed,augment=augment,model=sha(path)))
    return load_one(dest,x.shape[1])
def load_one(dest,n):
    path=dest.with_suffix('.joblib')
    assert sha(path)==read(dest.with_suffix('.json'))['model']
    model=network(n)
    model.load_state_dict(joblib.load(path))
    return model.eval()

def worker(job,validation=False):
    # Only in this dedicated process, dispatch clean and candidate probabilities identically.
    import a3_engine
    a3_engine.score=predict
    k,s=job
    d=root/k/str(s)
    models=d/'defense'
    folder=root/('defense_val' if validation else 'defense')/k/str(s)
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'done.json').exists():return
    (tr,va),t,(x,v)=data(d,0)
    model=load_model(d,0,'mlp',x.shape[1])
    if validation:
        models.mkdir(exist_ok=True)
        def fit(name,seed,aug=False):
            return fit_one(models/name,seed,x,tr.Label.values,v,va.Label.values,len(t['mu']),aug)
        others=[fit('member'+str(i),s+i) for i in settings['extra_seeds']]
        aug=fit('augment',s,True)
        te=va
        z=v
    else:
        others=[load_one(models/('member'+str(i)),x.shape[1]) for i in settings['extra_seeds']]
        aug=load_one(models/'augment',x.shape[1])
        manifest=pd.read_parquet(d/'manifest.parquet').query('partition==2 and removed_round==-1').sort_index()
        te=pd.read_parquet(d.parent/'pool.parquet').loc[manifest.index].copy()
        for c in art[0]:te[c]=te[c].map({a:int.from_bytes(socket.inet_aton(a),'big') for a in te[c].unique()}).astype('uint32')
        z=encode(te,t)[0]
    systems=dict(smooth=model,ensemble=Ensemble([model]+others),augment=aug)
    scores={name:predict(m,z) for name,m in systems.items()}
    if validation:
        val={name:metrics(te.Label.values,p) for name,p in scores.items()}
        save(models/'validation.json',val)
    else:
        val=read(models/'validation.json')
        assert np.array_equal(scores['smooth'],np.load(root/'test'/k/str(s)/'scores.npy'))
    cuts={name:a['cutoff'] for name,a in val.items()}
    assert cuts['smooth']==read(d/'0/mlp.json')['grid'][read(d/'0/mlp.json')['winner']]['cutoff']
    common=te.Label.values==1
    for name,p in scores.items():common&=p>=cuts[name]
    pool=np.flatnonzero(common)
    ids=np.sort(np.random.default_rng(s).choice(pool,min(settings['validation_cap' if validation else 'cap'],len(pool)),replace=False))
    assert len(ids)
    save(folder/'coverage.json',dict(dataset=names[k],seed=s,eligible=len(pool),n=len(ids),
        metrics={name:clean(te,p,cuts[name]) for name,p in scores.items()},
        pairs={str(te.index[i]):str(manifest.pair.loc[te.index[i]]) if not validation else '' for i in ids}))
    for name,m in dict(base=model,**systems).items():
        key='smooth' if name=='base' else name
        args=(tr,x,t,m,'mlp','ig',s,cuts[key])
        study=Study(*args) if name=='base' else Defended(name,*args)
        for i in ids:
            target=folder/(name+'_'+str(te.index[i]))
            receipt=target.with_suffix('.json')
            if not receipt.exists():
                info,traces=study.case(te.iloc[i],z[i],scores[key][i],spec['main'],['CAPGD'],step=spec['step'],iters=spec['iters'])
                np.savez_compressed(target.with_suffix('.npz'),**traces)
                save(receipt,info)
            a=read(receipt)
            r=a['arms']['CAPGD']
            with np.load(target.with_suffix('.npz')) as trace:
                assert len(trace['CAPGD_path'])==r['slots']==a['control']['slots']==320
                assert np.array_equal(trace['raw'],te.iloc[i][schema].to_numpy(float))
                if r['preserve']:
                    assert r['distance']<=.1+1e-9 and not r['violations']
                    assert validate(pd.DataFrame([trace['CAPGD_return']],columns=schema)).all()
    finish(folder)
    print(stamp(),job,len(ids),flush=True)
def validation_worker(job):worker(job,True)
def prepare():
    run(validation_worker,subset)
    files=[Path(__file__),out/'freeze.json',Path('scripts/a3_stats.py'),Path('scripts/a3_report.py')]
    rows=[]
    for k,s in subset:
        d=root/'defense_val'/k/str(s)
        files.extend((root/k/str(s)/'defense').glob('*'))
        files.append(d/'done.json')
        c=read(d/'coverage.json')
        for name,v in c['metrics'].items():
            vals=[read(d/f'{name}_{i}.json')['arms']['CAPGD'] for i in c['pairs']]
            rows.append(dict(dataset=names[k],seed=s,defense=name,n=len(vals),returns=sum(a['preserve'] for a in vals),
                D=np.nanmean([a.get('D',np.nan) for a in vals]),AP=v['ap'],F1=v['f1'],cut=v['cut']))
    export(pd.DataFrame(rows),'defense_validation')
    save(out/'defense_settings.json',settings)
    files.extend([out/'defense_settings.json',out/'defense_validation.csv'])
    save(out/'defense_freeze.json',{**read(out/'freeze.json'),**{str(f):sha(f) for f in files}})

def report():
    rows=[]
    costs=[]
    for folder,c in verified('defense'):
        ds,s=c['dataset'],c['seed']
        base=c['metrics']['smooth']
        for name in ['base']+labels:
            m=c['metrics'].get(name,base)
            costs.append(dict(dataset=ds,seed=s,defense=name,n=m['rows'],eligible=c['eligible'],selected=c['n'],
                AP=m['ap'],F1=m['f1'],AP_cost=base['ap']-m['ap'],F1_cost=base['f1']-m['f1']))
            for i,pair in c['pairs'].items():
                r=read(folder/f'{name}_{i}.json')['arms']['CAPGD']
                rows.append(dict(dataset=ds,seed=s,arm=name,pair=pair,source=int(i),D=r.get('D'),event=r['event'],
                    violations=r['violations'],slots=r['slots'],returned=r['preserve']))
    cases=pd.DataFrame(rows)
    cases.to_parquet(root/'defense_cases.parquet')
    assert cases.slots.eq(320).all() and not cases.violations.any()
    splits=export(pd.DataFrame(costs),'defense_clean_splits')
    meta=pd.read_csv(out/'cohort.csv').query('seed<=63')
    result=paired(cases,['base']+labels,meta,'defense',[(n,'base') for n in labels])
    cost=[]
    for (ds,name),f in splits.groupby(['dataset','defense']):
        m=meta[meta.source==ds]
        row=dict(dataset=ds,defense=name,n=f.n.sum(),AP=f.AP.mean(),F1=f.F1.mean())
        for col in ['AP_cost','F1_cost']:
            y=f[col]
            width=student.ppf(.975,len(y)-1)*y.std()*np.sqrt(1/len(y)+(m.sealed_pairs/m.train_pairs).mean())
            row[col]=y.mean()
            row[col+'_lo']=y.mean()-width
            row[col+'_hi']=y.mean()+width
        cost.append(row)
    cost=export(pd.DataFrame(cost),'defense_cost')
    doc="""# A3 defenses | exploratory

Settings and validation are in DEFENSE_FREEZE_A3.md and results/a3/defense_validation.csv. A3 primary outcomes were known before defense evaluation. New access is in results/a3/access.jsonl. Use the same validation cutoffs throughout each pipeline and sample from the intersection of detected positives. Baseline is recomputed on these shared IDs. Each gradient differentiates through the defended explanation. All selected returns passed the full-vector validator and every evaluated arm used the same slot budget. Receipts are in data/a3/defense/<key>/<seed>/.

## Paired drift

results/a3/defense_contrasts.csv, with split results in defense_splits.csv. A is defended and B is baseline. Ratios below one indicate lower drift. Intervals are paired 95% pair-bootstrap percentiles over valid draws, conditional on fits. See pairs and ratio_invalid for effective support and discarded draws."""+show(result[['dataset','a','n','total','pairs','A','B','ratio','ratio_lo','ratio_hi','ratio_invalid']])+"""
## Clean cost

results/a3/defense_cost.csv gives split mean AP and F1 with baseline minus defended differences and corrected 95% t intervals using the group ratios in cohort.csv. Counts sum appearances. See defense_clean_splits.csv for shared eligibility. Smoothing leaves classification identical by construction. With three splits these intervals are fragile. Repeated pairs, small selected group counts and common detection conditioning limit generalization. This is a fixed noise average in archived model space."""+show(cost)
    Path('DEFENSE_A3.md').write_text(doc,encoding='utf8')
if __name__=='__main__':
    if sys.argv[1]=='validate':prepare()
    elif sys.argv[1]=='test':
        assert Path('DEFENSE_FREEZE_A3.md').exists() and not git('status','--porcelain','--','DEFENSE_FREEZE_A3.md')
        logged('defense',worker,subset,out/'defense_freeze.json')
    elif sys.argv[1]=='report':report()
