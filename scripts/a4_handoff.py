"""Generate publication inputs exclusively from frozen rules and saved results."""
import csv,hashlib,json
from a4_qc import csv as load
from a4_reduce import pd,np,export,Path,out,C,N,P,F,E,R,read

a3=Path('results/a3')
def prior(k):return pd.read_csv(a3/(k+'.csv'))

def source_digest(path):
    """Reconstruct the recorded Windows CSV bytes after Git newline conversion."""
    data=path.read_bytes().replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')
    # a3_verify rewrote only the header when it renamed A and B.
    if path.parent==a3 and b'mean_D_A' in data.split(b'\n',1)[0]:
        data=data.replace(b'\r\n',b'\n',1)
    return hashlib.sha256(data).hexdigest()

def make_tables():
    summary=load('ratios')
    for key in ['pair','nested','split','t','fieller']:
        summary[key+'_width']=summary[key+'_hi']-summary[key+'_lo']
    export(summary,'fig_ratios')
    x=load('inference')
    records=[]
    for (ds,period),g in x.groupby(['dataset','period']):
        m=g.set_index('measure')
        for order,(key,left,right) in enumerate([('integrality',P,N),('freeze',N,F),('remaining',F,C)],1):
            r=m.loc[key]
            sh=m.loc[key+'_share']
            records.append(dict(dataset=ds,period=period,label=r.label,order=order,component=key,left=left,right=right,
                n=r.n,total_gap=m.loc['total','estimate'],delta=r.estimate,delta_lo=r.nested_lo,delta_hi=r.nested_hi,
                share=sh.estimate,share_lo=sh.nested_lo,share_hi=sh.nested_hi))
    export(pd.DataFrame(records),'fig_decomposition')
    support=load('pair_support')
    agg=support[support.seed=='all'].drop(columns='seed')
    by=support[support.seed!='all'].groupby(['dataset','period'])
    agg=agg.merge(by.agg(splits=('seed','size'),min_pairs=('pairs','min'),max_pairs=('pairs','max'),
                          min_cases=('cases','min'),max_cases=('cases','max')).reset_index())
    agg['label']=np.where(agg.period=='A3','post hoc','exploratory')
    export(agg,'table_support')
    clean=load('clean').merge(agg[agg.period=='A4'],on='dataset')
    export(clean,'table_clean')
    primary=summary.query("period=='A4'").merge(agg[agg.period=='A4'][['dataset','unique_ids','min_pairs','max_pairs']],on='dataset')
    export(primary,'table_primary')
    split_tables=[]
    for period,arm_table in [('A3',prior('arm_splits')),('A4',load('primary_arm_splits'))]:
        w=arm_table.pivot(index=['dataset','seed'],columns='arm',values='D')[[P,N,F,C,E,R]].copy()
        w['R_int']=w[N]/w[C]
        w['R_cont']=w[P]/w[C]
        w['total']=w[P]-w[C]
        w['integrality']=w[P]-w[N]
        w['freeze']=w[N]-w[F]
        w['remaining']=w[F]-w[C]
        w['period']=period
        w['label']='post hoc' if period=='A3' else 'exploratory'
        split_tables.append(w.reset_index())
    split=pd.concat(split_tables,ignore_index=True)
    for v in summary.itertuples():
        g=split[split.dataset==v.dataset]
        if v.period!='pooled':g=g[g.period==v.period]
        assert np.isclose(g[N if v.measure=='R_int' else P].mean()/g[C].mean(),v.estimate)
    export(split,'table_splits')
    for stage,tag in [('strength','sensitivity'),('general','generality')]:
        rows=[]
        data=load(stage+'_inference')
        arms=load(stage+'_arms')
        for (ds,key),g in data.groupby(['dataset','tag']):
            y=g.set_index('measure')
            h=arms[(arms.dataset==ds)&(arms.tag==key)].set_index('arm')
            assert len(h)>=5
            v=g.iloc[0]
            row=dict(dataset=ds,tag=key,radius=v.radius,budget=v.budget,splits=v.splits,total=v.total,
                label='exploratory',CAPGD_D=h.loc[C,'D'],repair_D=h.loc[R,'D'],CAPGD_n=h.loc[C,'returned'],
                common_n=y.loc['total','n'],gap=y.loc['total','estimate'])
            for name in ['R_int','R_cont','integrality','freeze','remaining','integrality_share','freeze_share','remaining_share']:
                item=y.loc[name]
                row[name]=item.estimate
                for col,suffix in [('nested_lo','lo'),('nested_hi','hi')]:row[name+'_'+suffix]=item[col]
                if name.startswith('R_'):
                    row[name+'_n']=item.n
                    row[name+'_decision']=item.decision
            rows.append(row)
        q=pd.DataFrame(rows).sort_values(['dataset','radius','budget','tag'])
        if stage=='strength':
            export(q,'fig_sensitivity')
            late=load('plateau')
            gains=late.pivot(index=['dataset','radius'],columns='measure',values='estimate').reset_index()
            gains=gains.merge(late[late.measure=='late_ratio'][['dataset','radius','n','nested90_lo','nested90_hi','plateau']])
            levels=q.pivot(index=['dataset','radius'],columns='budget',values='CAPGD_D').add_prefix('D_').reset_index()
            export(gains.merge(levels).assign(label='exploratory'),'table_plateau')
        else:
            fit=load('general_clean_splits').groupby(['dataset','tag'])[['ap','f1','FPR','brier']].mean().reset_index()
            ov=load('reconciliation').query("stage=='general'")[['dataset','tag','shared_with_secondary_reference']]
            export(q.merge(fit).merge(ov),'table_generality')
    records=[]
    for v in prior('p1_sampler').itertuples():
        records.append(dict(dataset=v.dataset,period='A2',arm='rejection',n=v.n,returned=v.returned,
            acceptance=v.acceptance,return_rate=v.rate,label='post hoc',source='results/a3/p1_sampler.csv'))
        records.append(dict(dataset=v.dataset,period='A2',arm='repair replay',n=v.n,returned=None,acceptance=v.repair,
            return_rate=None,label='post hoc',source='results/a3/p1_sampler.csv'))
    for period,x,file in [('A3',prior('arms'),'results/a3/arms.csv'),('A4',load('primary_arms'),'results/a4/primary_arms.csv')]:
        for v in x[x.arm==R].itertuples():
            records.append(dict(dataset=v.dataset,period=period,arm=R,n=v.n,returned=v.returned,
                acceptance=1-v.rejects/v.slots,return_rate=v.returned/v.n,label='exploratory',source=file))
    export(pd.DataFrame(records).sort_values(['dataset','period','arm']),'fig_sampler')
    d=prior('defense_contrasts').rename(columns={'a':'defense','n':'cases'})
    costs=prior('defense_cost').rename(columns={'n':'clean_rows'})
    export(d.merge(costs,on=['dataset','defense'],validate='one_to_one').assign(period='A3',label='exploratory'),'fig_defense')
    valid=load('relations')
    v=valid[valid.relation.str.startswith('all_')].pivot(index=['period','dataset','rows'],columns='relation',values=['failed','rate'])
    v.columns=['_'.join(i) for i in v.columns]
    v=load('naturalness').merge(v.reset_index(),on=['period','dataset'])
    v['label']=np.where(v.period=='A3','post hoc','exploratory')
    export(v,'table_validity')
    counts=load('reconciliation').groupby('stage')[['appearances','runs','slots','missing','constrained_violations']].sum().reset_index()
    export(counts,'table_workload')
    d=read(Path('results/a2/design.json'))
    a=load('all_cohorts')
    export(pd.DataFrame([dict(first_key=a.seed.min(),last_key=a.seed.max(),refits=a.seed.nunique(),datasets=a.dataset.nunique(),
        primary_cases=d['stages']['primary'][0],pair_cap=20,primary_slots=d['slots'],radius=d['main'],step_fraction=d['step'],
        batches=d['iters'],starts=d['slots']//d['iters'],IG_steps=64,repeat_count=20,draw_seed=66,bootstrap_seed=41,
        draws=summary.draws.iloc[0],material_limit=1.10,material_level=.95,equivalence_level=.90,equivalence_low=.9,equivalence_high=1.10,
        secondary_splits=load('general_inference').splits.min(),secondary_cases=load('general_clean_splits').selected.max(),
        base_hidden='64-32',wide_hidden='128-64-32',wide_seed_offset=10000,
        extended_relations=valid.loc[(valid.scope=='extended') & (valid.relation!='all_extended'),'relation'].nunique(),
        source='AMENDMENT_A4.md')]),'table_design')

def factbook():
    # Each record inherits its source, column list and evidence label. CSV rows are one-based after the header.
    files=[]
    def add(path,default):
        with path.open(encoding='utf8',newline='') as f:
            reader=csv.DictReader(f)
            rows=list(reader)
        cols=reader.fieldnames
        groups={}
        def number(s):
            if not s:return None
            try:return int(s)
            except ValueError:
                try:return float(s)
                except ValueError:return s
        for i,r in enumerate(rows,1):
            label=r.get('label') or default
            if path.parent==out and r.get('dataset')=='UNSW' and r.get('period') not in ['A3','A2']:label='exploratory'
            if path.name=='pair_support.csv' and r['period']=='A3':label='post hoc'
            assert label in ('confirmatory','post hoc','exploratory')
            groups.setdefault(label,[]).append([i]+[number(r[k]) for k in cols])
        for label,block in groups.items():
            files.append(dict(source=path.as_posix(),sha256=source_digest(path),label=label,columns=['csv_row']+cols,rows=block))
    for name in ['table_design','table_workload','table_support','table_primary','table_clean','table_generality','table_plateau','table_splits',
                 'table_validity','fig_ratios','fig_decomposition','fig_sensitivity','fig_sampler','fig_defense','inference',
                 'strength_inference','general_inference','plateau','draws','support','clean','all_cohorts','split_audit','pair_support',
                 'primary_arms','primary_clean_splits','strength_arms','general_arms','naturalness','relations','reconciliation','families','central_replay']:
        add(out/(name+'.csv'),'confirmatory' if name=='table_design' else 'exploratory')
    for name in ['decisions','arms','cohort','clean','binding','a3_contrasts','a3_pool','verification','defense_cost',
                 'defense_contrasts','defense_validation','p1_sampler','p1_selection','p1_quality','p1_rules','p1_matched','p1_family',
                 'p1_contrasts','p1_common_contrasts','p1_quartile','p1_band']:
        add(a3/(name+'.csv'),'confirmatory' if name=='decisions' else 'post hoc' if name.startswith('p1') else 'exploratory')
    doc=dict(format='Each block supplies source CSV, evidence label, SHA-256 and columns for every row. csv_row starts at 1 after the header. Null means unavailable or inapplicable. Use the original CSV for full decimal text.',
             scope='A3 original decisions retain their original status. A3 reanalysis is post hoc. Only strict A4 primary ratios are new confirmatory outcomes. UNSW A4, pooled and secondary results are exploratory.',
             blocks=files)
    path=out/'paper_facts.json'
    path.write_text(json.dumps(doc,ensure_ascii=False,allow_nan=False,separators=(',',':')),encoding='utf8')
    print(len(files),'blocks',path.stat().st_size,'bytes')

if __name__=='__main__':
    make_tables()
    factbook()
