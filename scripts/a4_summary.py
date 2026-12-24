"""Render the handoff from saved aggregate tables. No model or data access."""
from a4_qc import csv as load
from a4_reduce import Path,pd,np

def fmt(x):
    if pd.isna(x):return '—'
    if isinstance(x,(float,np.floating)):return f'{x:.4f}'
    return str(x)
def tab(x):
    headers=list(x)
    return '\n'.join(['|'+'|'.join(headers)+'|','|'+'|'.join(['---']*len(headers))+'|']+
        ['|'+'|'.join(map(fmt,row))+'|' for row in x.itertuples(index=False,name=None)])
def interval(x,method):
    return ['['+fmt(a)+', '+fmt(b)+']' for a,b in zip(x[method+'_lo'],x[method+'_hi'])]
def summary():
    q=load('fig_ratios')
    for k in ['t','split','nested','pair','fieller','empirical']:q[k]=interval(q,k)
    main=q.query("period=='A4'")[['dataset','measure','n','pairs','estimate','nested','decision','label']]
    full=q[['dataset','period','measure','estimate','t','split','nested','fieller','pair','pair_invalid']]
    supp=load('table_support').query("period=='A4'")[['dataset','cases','unique_ids','pairs','min_pairs','max_pairs','min_cases','max_cases']]
    clean=load('primary_clean_splits')
    misses=clean[clean.selected<200][['dataset','seed','eligible','selected','pairs','max_pair']]
    perf=load('clean')[['dataset','rows','eligible','ap','f1','FPR','brier']]
    d=load('fig_decomposition')
    d['delta interval']=interval(d,'delta')
    d['share interval']=interval(d,'share')
    d=d.query("period=='A4'")[['dataset','component','total_gap','delta','delta interval','share','share interval']]
    gains=load('table_plateau')
    sensitivity=load('fig_sensitivity')
    ranges=sensitivity.groupby('dataset').agg(R_int_min=('R_int','min'),R_int_max=('R_int','max'),
        R_cont_min=('R_cont','min'),R_cont_max=('R_cont','max'),integrality_min=('integrality_share','min'),
        integrality_max=('integrality_share','max')).reset_index()
    gains['late 90%']=interval(gains,'nested90')
    gains=gains[['dataset','radius','D_80','D_320','D_1280','late_ratio','late 90%','plateau']]
    g=load('table_generality')
    for key in ['R_int','R_cont']:g[key+' interval']=interval(g,key)
    g=g[['dataset','tag','total','shared_with_secondary_reference','R_int','R_int interval','R_cont','R_cont interval']]
    natural=load('naturalness').query("period=='A4'")[['dataset','arm','real_mean','output_mean','real_median','output_median','farther']]
    r=load('relations')
    r=r[(r.period=='A4')&r.relation.str.startswith('all_')][['dataset','relation','rows','failed','rate']]
    checks=load('split_audit')
    u=checks[checks.dataset=='UNSW'][['seed','train_pairs','validation_pairs','test_pairs','selected_cases','selected_pairs','selected_pairs_seen_in_earlier_A4_samples']]
    assert not checks.filter(regex='_(raw|encoded|pair)$').to_numpy().any()
    z=load('inference').query("measure=='total'").copy()
    z['corrected t']=interval(z,'nb')
    z['two level']=interval(z,'nested')
    z=z[['dataset','period','estimate','two level','corrected t']]
    bad=load('strength_inference').query("decision=='withheld'")[['dataset','budget','radius','measure','n','total']]
    assert set(main.decision)=={'material'} and not q.nested_invalid.any()
    body=f"""# A4 results | Archived explanation stability

**Both confirmatory datasets met the materiality criterion for both ratios.** Numeric PGD produced about a quarter more mean attribution drift than CAPGD in CIC and ToN. Continuous PGD produced a larger gap. **UNSW A4 is exploratory throughout** because every positive endpoint pair in the archive had appeared in prior pools. The directional agreement there does not establish independent replication on unseen endpoints.

CSV references below are relative to [results/a4](results/a4/). The [registration and dated deviation](AMENDMENT_A4.md), [pitfalls audit](PITFALLS_AUDIT.md), [evidence index](results/a4/paper_facts.json) and [reproduction guide](results/a4/README.md) accompany these tables. The study concerns detected positives in archived model space.

## Primary results

R_int divides mean PGDnumeric drift by mean CAPGD drift. R_cont uses continuous PGD in the numerator. Drift D is half the L1 distance between normalized absolute attribution masses, with a separate zero-mass state. Average fresh repeats within case, cases within unordered pair, pairs within split, and splits equally before division. Higher ratios indicate more measured drift than the constrained reference. Returns require a preserved prediction. All primary cases were paired. See table_primary.csv and primary_arms.csv.

{tab(main)}

The nested column is the two-level 95% percentile interval. A lower limit above 1.10 is material. Equivalence requires the 90% interval to lie inside [0.90, 1.10]. Otherwise classify as inconclusive. An incomplete primary comparison or undefined ratio withholds the decision. These are individual comparisons without simultaneous coverage. The labels for exploratory rows indicate where the same thresholds fall.

## Support and clean performance

The new draws exclude earlier source IDs and repeated model inputs. CIC and ToN exclude prior pool pairs. The 2026-12-21 UNSW exception permits pair reuse across splits. All within-split train, validation and test intersections are zero for unordered pairs, raw inputs and deployed float32 encodings. See support.csv, draws.csv, all_cohorts.csv and split_audit.csv. A4 keys 66–80 are repeated grouped refits on one fresh pool per dataset. Counts include appearances. Unique IDs and distinct pairs count each once.

{tab(supp)}

The target was 200 cases per fit with at most 20 from one pair. The following splits fell short. Eligible counts precede the pair cap. We retained these fits unchanged. See primary_clean_splits.csv.

{tab(misses)}

Mean split test metrics and summed counts from clean.csv follow. The archive draw changed prevalence and case mix. In particular, CIC's low average precision and F1 limit how broadly its detected-positive sample speaks for the full positive population.

{tab(perf)}

### UNSW reuse by key

From split_audit.csv. The last column counts selected pairs previously selected in an earlier A4 refit. All selected UNSW pairs were already represented in historical pools. See pair_support.csv and split_audit.csv for all sources and for repeated row IDs.

{tab(u)}

## Why the uncertainty changes

The original pair bootstrap holds fits fixed and shares pair multiplicities across splits. On the same A3 UNSW cases the R_int interval width changes from {q.query("dataset=='UNSW' and period=='A3' and measure=='R_int'").pair_width.iloc[0]:.5f} under that procedure to {q.query("dataset=='UNSW' and period=='A3' and measure=='R_int'").nested_width.iloc[0]:.5f} with split and pair resampling. The change depends on the dataset and estimand. The A3 CIC numeric interval actually narrows. A3 and A4 differences also reflect different draws, fits and caps.

All intervals in the next table are 95%. The t column uses linearized paired split means. The split column bootstraps fits alone. Nested resamples fits and then independently resamples pairs within each occurrence of each fit. Fieller inverts the paired t test for a ratio. Pair uses the old bootstrap. The A3 columns are post hoc reanalyses of five fits, A4 has fifteen, and the within-dataset pool of twenty fits is exploratory. There is no across-dataset estimate. See fig_ratios.csv for empirical split percentiles, 90% intervals, set types and counts. Original A3 decisions remain in results/a3/decisions.csv.

{tab(full)}

There were 10,000 bootstrap draws per procedure, seed 41. Pair-invalid draws can omit an entire fit. No invalid nested ratio draws occurred. Quantiles use finite replicates only. Raw fit percentiles describe heterogeneity and are separate from confidence limits. All refits share archive support and some share training rows. The two-level bootstrap captures observed variation across fitted models but can still miss dependence between refits.

For the total difference, inference.csv also gives the Nadeau–Bengio sensitivity interval based on the mean test-to-train group ratio. The A3 CIC interval includes zero. Its A4 counterpart excludes zero.

{tab(z)}

## Ordered decomposition

Let P, N, F and C denote drift from PGD, PGDnumeric, PGDnumeric-frozen-blocks and CAPGD. On common returns, P − C = (P − N) + (N − F) + (F − C). Shares divide signed components by the common total gap. Values below are rounded from fig_decomposition.csv. The exact identity and share sum are checked before rounding. A3 and pooled rows are in the same file.

{tab(d)}

Numeric projection rounds mutable integer-dtype fields to the nearest integer with ties to even and restores a field to its anchor if rounding exceeds the standardized budget. It keeps categories, constants and excluded inputs fixed. It does not generally enforce nonnegativity, plausible ranges or cross-field identities. The first term includes budget restoration. F additionally holds the three TCP flag fields and both ICMP fields fixed. CAPGD also restores windows and retransmissions and checks primary relations. The residual combines these changes. Each arm selects its own output, so changing the order can change the shares. No component isolates a causal effect. The primary-minus-extended and repair-minus-primary differences are in inference.csv.

## Budget and radius sensitivity

The grid uses the first 100 selected cases from each of keys 66–70, the same 20 batches and different numbers of starts. The frozen-blocks arm supplies the intermediate term. The central setting reuses primary receipts. CAPGD drift increased at both budget steps for every dataset and radius. The last gain was smaller than the first in each case. A practical plateau requires the 90% interval of D1280 / D320 within [0.90, 1.10]. The smallest CIC and ToN radii did not meet it. Positive late gains rule out a claim that extra compute had no effect. No asymptotic conclusion follows.

{tab(gains)}

The ranges below are extrema of point estimates across settings, including descriptive estimates on incomplete returns. The last two columns refer to the integrality share. Continuous ratios decrease as budget increases at each fixed radius in these samples. Numeric ratios show a less uniform pattern.

{tab(ranges)}

See table_plateau.csv, plateau.csv, fig_sensitivity.csv and strength_inference.csv for gains, ratios, signed shares and uncertainty at every setting. The following comparisons had missing returns and therefore no decision. Their descriptive estimates use common returns. The decomposition always uses all four contributing arms on the same cases.

{tab(bad)}

## Generality

The alternate explainers use the same secondary reference cases. The wider and deeper MLP uses its own detected positives. The shared count is the number of matching split and source IDs with the reference sample. Differences can reflect changed eligibility and random selection as well as architecture. In table_generality.csv, gxi means probability Gradient × Input, benign means probability IG from the benign training mean, and wide means original IG on the second architecture. The numeric ratio under Gradient × Input on UNSW is inconclusive. The other intervals clear the material threshold. All are exploratory.

{tab(g)}

## Validity

Exact nearest-neighbour Euclidean distances use the full encoded training partition in each fit. The real control is the unchanged held-out anchor. Means use the primary hierarchy. Medians and the fraction farther from training than the paired anchor use case appearances. See naturalness.csv. CAPGD stays closer on average than numeric PGD but both have larger mean distances than real anchors in each dataset. Distance is a descriptive diagnostic and depends on the encoding.

{tab(natural)}

Pass rates below cover all held-out real appearances. See relations.csv and relation_splits.csv for each rule. Primary checks passed throughout. CIC extended failures involve inbound duration. UNSW failures involve overlapping outbound byte lower bounds. Extended constraints can exclude observed flows.

{tab(r)}

## Handoff and limits

The A2 rejection sampler has low acceptance on CIC and UNSW. Its repair replay measured acceptance only. The scored repair return rates in fig_sampler.csv come from different A3 and A4 cohorts. The exploratory defense comparisons and clean costs in fig_defense.csv retain their original A3 conditional intervals. No A4 defense evaluation was run. See [POSTHOC_P1.md](POSTHOC_P1.md) and [DEFENSE_A3.md](DEFENSE_A3.md).

The file table_workload.csv counts new test arm executions only, excluding the reused central grid cell, pilots and unchanged controls. Missing D stays undefined. The constrained violation count is evaluated on returns. Feature-space validity alone does not establish that a flow is realizable, that underlying behavior survives a change, or that an analyst would act differently.
"""
    Path('RESULTS_SUMMARY_A4.md').write_text(body,encoding='utf8')

if __name__=='__main__':summary()
