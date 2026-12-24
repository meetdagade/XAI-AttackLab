from a3_stats import *
def show(x):
    return '\n\n**'+banner+'**\n\n'+table(x)+'\n\n'
def report():
    x=pd.read_parquet('data/a2/primary.parquet')
    clean=pd.read_csv('data/a2/primary_clean.csv')
    x=x.merge(clean[['dataset','seed','cut']],on=['dataset','seed'],validate='many_to_one')
    x['margin']=x.score-x.cut
    x['band']=np.floor(x.margin*20).astype(int)/20
    keys=['dataset','seed','source']
    replay=pd.concat([pd.read_csv(f) for f in Path('data/a3/replay').glob('*.csv')])
    g=replay.groupby(['dataset','scope','rule'],sort=False)[['slots','rejected','first','only']].sum().reset_index()
    g['first_share']=g['first']/g.rejected
    g['only_share']=g['only']/g.rejected
    assert (g.groupby(['dataset','scope'])['first'].transform('sum')==g.rejected).all()
    export(g,'p1_rules')
    z=x[x.arm=='feasible'][keys+['event','D','preserve','slots','reject']].copy()
    z['acceptance']=(z.slots-z.reject)/z.slots
    z=z.merge(replay.query("scope=='primary' and rule=='flags OR'")[keys+['repaired']],on=keys,validate='one_to_one')
    assert len(z)==len(x[x.arm=='feasible'])
    for name in ['numeric','CAPGD']:
        z=z.merge(x[x.arm==name][keys+['D','event']].rename(columns={'D':name+'_D','event':name+'_event'}),on=keys)
    z['repair_share']=z.repaired/z.slots
    export(z,'p1_acceptance')
    a=z.groupby('dataset').agg(n=('source','size'),returned=('preserve','sum'),rate=('preserve','mean'),acceptance=('acceptance','mean'),median=('acceptance','median'),repair=('repair_share','mean')).reset_index()
    export(a,'p1_sampler')
    b=z.groupby(['dataset','preserve']).agg(n=('source','size'),D=('D','mean'),event=('event','mean'),numeric_n=('numeric_D','count'),numeric_D=('numeric_D','mean'),numeric_event=('numeric_event','mean'),CAPGD_D=('CAPGD_D','mean'),CAPGD_event=('CAPGD_event','mean')).reset_index()
    export(b,'p1_selection')
    for field in ['quartile','family','band']:
        h=x.groupby(['dataset','arm',field]).agg(n=('source','size'),returns=('D','count'),event=('event','mean'),D=('D','mean'),margin=('margin','mean')).reset_index()
        export(h,'p1_'+field)
        if field=='quartile':quart=h
    matched=[]
    for arm in x.arm.unique():
        for ref in ['CIC','UNSW']:
            u=h[(h.arm==arm)&(h.dataset=='ToN')].merge(h[(h.arm==arm)&(h.dataset==ref)],on='band',suffixes=('_ton','_ref'))
            for measure in ['event','D']:
                col='n' if measure=='event' else 'returns'
                wt=u[['%s_ton'%col,'%s_ref'%col]].min(axis=1)
                delta=u[measure+'_ton']-u[measure+'_ref']
                if wt.sum():matched.append(dict(arm=arm,ref=ref,measure=measure,matched=wt.sum(),bands=(wt>0).sum(),positive=((wt>0)&(delta>0)).sum(),diff=(delta*wt).sum()/wt.sum()))
    mat=export(pd.DataFrame(matched),'p1_matched')
    base=pd.read_csv('results/a2/primary_clean.csv')
    base['FPR']=base.fp/(base.fp+base.tn)
    sh=pd.read_csv('results/a2/shortcut.csv').sort_values('single_ap',ascending=False).drop_duplicates('dataset')
    quality=base.merge(sh,on='dataset')[['dataset','rows','FPR','brier','feature','single_ap','full_ap','loss']]
    export(quality,'p1_quality')
    c=pd.read_csv(out/'p1_contrasts.csv')
    head=c[[tuple(v) in headline for v in c[['a','b']].values]][['dataset','a','b','n','diff','nb_lo','nb_hi','ratio','ratio_lo','ratio_hi','event','event_lo','event_hi']]
    doc='# P1 | '+banner+'''

## Paired differences

All tables use results/a3/p1_*.csv. Inputs are the A2 primary case and rules parquet files in data/a2, the saved primary traces and Build 1 transforms, dtypes and group counts used by A2. No model calls. A minus B, ratio of mean D (A over B), and top-five event difference. Fresh means within cases, equal unordered pairs within splits, equal splits. Bootstrap percentile limits condition on fits, using A2 pair multiplicities across splits (seed 41, 10,000 draws). Invalid replicates are counted separately. NB limits use the corrected t method on split differences and require multiple splits.

Headline rows from p1_contrasts.csv.''' +show(head)+'''
All arm pairs and bootstrap limits are in p1_contrasts.csv and p1_splits.csv. Contrary to the complete-return premise, UNSW Mia and numeric have missing D. Use common returns per contrast for D, zero events on failures, and see p1_common_* for restriction of both outcomes to simultaneous returns across all eight arms. Counts include repeated appearances. p1_pool.csv and p1_common_pool.csv give A2 hierarchical D differences with prior sensitivity and omissions. Incomplete contrasts are descriptive.

## Rejection sampling

p1_acceptance.csv gives each case. p1_sampler.csv summarizes accepted slots before label filtering, preserved returns and the proportion passing radius and both primary checks after A2 projection. Replay from saved anchors and seeds must exactly reproduce numeric distances, rejection counts and rule totals.''' +show(a)+'''
p1_selection.csv splits the same flows by feasible return. Missing D is undefined. Compare numeric and CAPGD across rows to assess how selection changes the population behind the old cost. The missing feasible outcomes cannot be recovered.''' +show(b)+'''
## Binding

p1_rules.csv divides by conjunction rejections before radius and precision checks, including repeats. First failure uses flags OR, ICMP quotient, retransmit bounds, bytes-packets (including positive packets), durations, other (including non-TCP zeros), in that order. Only means exactly one group fails. Extended adds the admitted relations.''' +show(g)+'''
## ToN

Flow summaries by family, validation quartile and absolute-width probability bands are in p1_family.csv, p1_quartile.csv and p1_band.csv for every arm. Margin is score minus validation cutoff. Subtracting that same cutoff from validation quartiles preserves A2 quartile assignment. Ties stay below the boundary. Here are the rejection and projected gradient arms.''' +show(quart[quart.arm.isin(['feasible','CAPGD'])])+'''
p1_matched.csv compares ToN minus each reference in shared 0.05-wide signed margin bands, weighting each band by the smaller available count (returns for D). Positive counts bands favoring higher ToN values. Sparse common support limits extrapolation.''' +show(mat[mat.arm.isin(['feasible','CAPGD'])])+'''
p1_quality.csv uses pooled FPR, mean split Brier and best validation single-feature AP from results/a2/primary_clean.csv and shortcut.csv. Full AP and ablation loss refer to shallow trees.''' +show(quality)
    Path('POSTHOC_P1.md').write_text(doc,encoding='utf8')
    with Path('POSTHOC_P1.md').open('a',encoding='utf8') as f:
        f.write("""
The ToN rejection-sampler excess persists for events and conditional D in every shared margin band against both references. CAPGD D also remains higher, while its event difference varies by band. This comparison covers only the overlap population. The validation quartiles alone offer little matching because CIC and UNSW cases occupy only the highest quartile. ToN has much higher FPR and Brier error and a strong TCP window baseline. These and differing sampler coverage complicate attribution to dataset properties. The validation shortcut screen cannot establish MLP reliance.

ToN feasible outcomes by family from p1_family.csv. The concentration in xss and small rare-family counts limit comparisons."""+show(pd.read_csv(out/'p1_family.csv').query("dataset=='ToN' and arm=='feasible'")))

if __name__=='__main__':report()
