"""Reduce verified sealed receipts only. Safe to rerun without model calls."""
from a3_stats import *
from b1_source import sha
import json
def read(p):return json.loads(p.read_text())
def verified(stage):
    for file,h in read(Path('data/a3')/stage/'complete.json').items():
        f=Path(file)
        assert sha(f)==h
        for name,digest in read(f).items():assert sha(f.parent/name)==digest
        yield f.parent,read(f.parent/'coverage.json')
def show(x):return '\n\n'+table(x)+'\n\n'
def reduce():
    cases=[]
    clean=[]
    bind=[]
    families=[]
    for d,c in verified('test'):
        ds,s=c['dataset'],c['seed']
        tn,fp,fn,tp=c['matrix']
        clean.append(dict(dataset=ds,seed=s,tn=tn,fp=fp,fn=fn,tp=tp,FPR=fp/(tn+fp),eligible=sum(c['eligible'].values()),
            selected=len(c['pairs']),**{k:c[k] for k in ['rows','ap','f1','brier','cut']}))
        for fam,n in c['eligible'].items():families.append(dict(dataset=ds,seed=s,family=fam,eligible=n,selected=c['selected'].get(fam,0)))
        for i,pair in c['pairs'].items():
            a=read(d/(i+'.json'))
            base=dict(dataset=ds,seed=s,source=int(i),pair=pair,family=a['family'])
            bind.append(dict(**base,**a['binding']))
            for arm,r in a['arms'].items():
                cases.append(dict(**base,arm=arm,D=r.get('D'),event=r['event'],returned=r['preserve'],violations=r['violations'],
                    slots=r['slots'],rejects=r['reject'],seconds=r['seconds'],noise_D=np.mean([z['D'] for z in a['noise']]),
                    noise_event=np.mean([z['change'] for z in a['noise']]),control_D=np.mean([z['D'] for z in a['control']['reps']]),
                    control_event=np.mean([z['change'] for z in a['control']['reps']])))
    x=pd.DataFrame(cases)
    x.to_parquet('data/a3/cases.parquet')
    assert not x.duplicated(['dataset','seed','source','arm']).any() and x.slots.eq(320).all()
    assert not x[x.arm.isin(['CAPGD','CAPGD-extended','RS+repair'])].violations.any()
    export(pd.DataFrame(families),'coverage')
    clean=export(pd.DataFrame(clean),'clean_splits')
    perf=export(clean.groupby('dataset').agg(n=('rows','sum'),eligible=('eligible','sum'),selected=('selected','sum'),AP=('ap','mean'),
        F1=('f1','mean'),FPR=('FPR','mean'),Brier=('brier','mean')).reset_index(),'clean')
    b=pd.DataFrame(bind).drop(columns=['source','pair','family'])
    g=b.melt(id_vars=['dataset','seed'],var_name='rule').groupby(['dataset','rule']).agg(n=('value','size'),fail=('value','sum')).reset_index()
    g['slots']=320*g.n
    g['rate']=g.fail/g.slots
    export(g,'binding')
    cols=['D','event','noise_D','noise_event','control_D','control_event']
    unit=x.groupby(['dataset','arm','seed','pair'])[cols].mean().groupby(level=[0,1,2]).mean()
    totals=['returned','violations','slots','rejects','seconds']
    for levels,name in [(['dataset','arm','seed'],'arm_splits'),(['dataset','arm'],'arms')]:
        f=x.groupby(levels)
        y=f[totals].sum().join(f.size().rename('n')).join(unit.groupby(levels).mean()).reset_index()
        export(y,name)
    meta=pd.read_csv(out/'cohort.csv')
    frozen='PGDnumeric-frozen-blocks'
    comparisons=headline+[('CAPGD','CAPGD-extended'),('PGDnumeric',frozen),(frozen,'CAPGD'),('RS+repair','CAPGD'),('Mia','CAPGD'),('Fataki','CAPGD')]
    c=paired(x,list(x.arm.unique()),meta,'a3',comparisons)
    def decide(r):
        if r.n!=r.total or not np.isfinite(r.ratio) or pd.isna(r.ratio_lo):return 'withheld'
        if r.ratio_lo>1.1:return 'material overstatement'
        if r.ratio_lo>=.9 and r.ratio_hi<=1.1:return 'approximately equivalent'
        return 'inconclusive'
    primary=c[(c.b=='CAPGD')&c.a.isin(['PGD','PGDnumeric'])].copy()
    primary['decision']=primary.apply(decide,axis=1)
    primary=export(primary[['dataset','a','n','total','pairs','ratio_invalid','A','B','ratio','ratio_lo','ratio_hi','decision']],'decisions')
    old=pd.read_csv(out/'p1_contrasts.csv')
    q=primary.merge(old[old.b=='CAPGD'][['dataset','a','n','ratio','ratio_lo','ratio_hi']],on=['dataset','a'],suffixes=('_A3','_A2'))
    q=export(q[['dataset','a','n_A2','ratio_A2','ratio_lo_A2','ratio_hi_A2','n_A3','ratio_A3','ratio_lo_A3','ratio_hi_A3']],'comparison')
    c['event_ROPE']=np.select([c.event_lo>.05,c.event_hi<-.05,(c.event_lo>=-.05)&(c.event_hi<=.05)],['above','below','inside'],default='overlaps')
    export(c,'a3_contrasts')
    pooldf=pd.read_csv(out/'a3_pool.csv')
    cohort=meta.groupby('source').agg(draw=('draw','first'),retained=('retain','first'),splits=('seed','size'),prior_overlap=('prior_overlap','max'),
        pairs=('pairs','max'),raw=('raw','max'),encoded=('encoded','max')).reset_index()
    doc="""# A3 confirmatory replication

All CSV paths below are under results/a3. The signed amendment, PILOT_A3.md, freeze.json and access.jsonl record the protocol and access. Only the two CAPGD denominator ratios are primary. No adjustment for simultaneous decisions. A changed top-five set counts only with prediction preserved. Failures score zero events and no D.

## Primary estimates

decisions.csv derives from a3_contrasts.csv. A is the indicated numerator and B is CAPGD. Fresh repeats are averaged within case, then cases within unordered pair, pairs within split and splits equally before dividing. The percentile 95% bootstrap resamples unique pairs jointly across splits with multiplicities, conditional on fitted models. Material requires a lower limit above 1.10. Equivalence requires containment in [0.90, 1.10].""" +show(primary)+"""
Continuous PGD meets the material criterion in each dataset. Numeric PGD meets it in UNSW and ToN. CIC numeric is inconclusive. CIC has few distinct selected pairs. As in A2, percentile limits omit resamples missing a split. The pairs and ratio_invalid columns show unique pairs and discarded draws. See DECISIONS.md for a reporting correction.

## Population and clean fit

cohort.csv reports the pre-encoding pool and maximum cross-partition overlaps. Source ID overlap is against the entire prior draw. Manifests, exclusions, audit matrices, transforms and validation-selected models are under data/a3/<key>/<seed>. Keys 0, 3 and 1 indicate UNSW, CIC and ToN."""+show(cohort)+"""
clean.csv sums repeated appearances, averaging split metrics from clean_splits.csv. Family counts are in coverage.csv."""+show(perf)+"""
## Returns and feasibility

arms.csv and arm_splits.csv use pair-weighted drift and events. Violations count selected returns against primary rules, plus admitted rules for extended. See data/a3/test/<key>/<seed>/<source>.json and .npz for full vectors and trajectories. Extended-invalid anchors are excluded from that arm. Rejected slots still count."""+show(y[['dataset','arm','n','returned','slots','rejects','violations','D','event']])+"""
## Secondary paired comparisons

a3_contrasts.csv and a3_splits.csv report A minus B, bootstrap limits, invalid draws, event interval position against the +/-0.05 ROPE and aggregate Nadeau-Bengio limits for D. Pair D on common returns. Events include failures on shared eligible cases."""+show(c[['dataset','a','b','n','events_n','diff','diff_lo','diff_hi','event','event_lo','event_hi','event_ROPE']])+"""
Exploratory pooled differences in D and 95% credible intervals from a3_pool.csv. See that file for doubled heterogeneity prior and source omissions."""+show(pooldf[(pooldf.omit=='none')&(pooldf.scale==.1)])+"""
binding.csv counts all rounded uniform proposals before repair and radius filtering, using the shared random stream without scoring an extra arm. Individual rules overlap."""+show(g[g.rule.isin(['primary','extended'])])+"""
Unchanged repeats and fresh matched unchanged controls shared across arms, from arms.csv."""+show(y[y.arm=='CAPGD'][['dataset','n','noise_D','noise_event','control_D','control_event']])+"""
## A2 versus A3

The A2 columns are exploratory post hoc, A2 test data already seen. A3 columns are prospective. See comparison.csv, p1_contrasts.csv and decisions.csv. Different draws and training fits preclude attributing changes to a single cause.

**A2 exploratory post hoc, A2 test data already seen | A3 confirmatory**"""+show(q)+"""
Both A2 and A3 show larger mean drift under continuous than numeric PGD relative to CAPGD. The CIC numeric interval now spans the material threshold. ToN has the highest FPR and Brier error of the replication fits (clean.csv), which complicates cross-source interpretation.

## Limits

Strong single-feature validation baselines in results/a2/shortcut.csv raise shortcut concerns. They cannot identify what the new MLP learned. Interpret ToN against its own FPR and Brier in clean.csv. Conditioning on detected positives and removing prior inputs changes case mix. Shared endpoints can recur across splits. The bootstrap does not capture refitting uncertainty. Three related sources provide limited evidence about heterogeneity. These comparisons measure archived feature-space changes only. Satisfying the listed relations establishes neither packet realizability nor operational or analyst effects.
"""
    Path('RESULTS_SUMMARY_A3.md').write_text(doc,encoding='utf8')
if __name__=='__main__':reduce()
