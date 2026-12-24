# A4 results | Archived explanation stability

**Both confirmatory datasets met the materiality criterion for both ratios.** Numeric PGD produced about a quarter more mean attribution drift than CAPGD in CIC and ToN. Continuous PGD produced a larger gap. **UNSW A4 is exploratory throughout** because every positive endpoint pair in the archive had appeared in prior pools. The directional agreement there does not establish independent replication on unseen endpoints.

CSV references below are relative to [results/a4](results/a4/). The [registration and dated deviation](AMENDMENT_A4.md), [pitfalls audit](PITFALLS_AUDIT.md), [evidence index](results/a4/paper_facts.json) and [reproduction guide](results/a4/README.md) accompany these tables. The study concerns detected positives in archived model space.

## Primary results

R_int divides mean PGDnumeric drift by mean CAPGD drift. R_cont uses continuous PGD in the numerator. Drift D is half the L1 distance between normalized absolute attribution masses, with a separate zero-mass state. Average fresh repeats within case, cases within unordered pair, pairs within split, and splits equally before division. Higher ratios indicate more measured drift than the constrained reference. Returns require a preserved prediction. All primary cases were paired. See table_primary.csv and primary_arms.csv.

|dataset|measure|n|pairs|estimate|nested|decision|label|
|---|---|---|---|---|---|---|---|
|CIC|R_int|2929|545|1.2469|[1.1995, 1.3024]|material|confirmatory|
|CIC|R_cont|2929|545|1.6446|[1.5547, 1.7530]|material|confirmatory|
|ToN|R_int|3000|337|1.2403|[1.2175, 1.2641]|material|confirmatory|
|ToN|R_cont|3000|337|1.7253|[1.6678, 1.7808]|material|confirmatory|
|UNSW|R_int|3000|40|1.2258|[1.2040, 1.2494]|material|exploratory|
|UNSW|R_cont|3000|40|1.8540|[1.7967, 1.9174]|material|exploratory|

The nested column is the two-level 95% percentile interval. A lower limit above 1.10 is material. Equivalence requires the 90% interval to lie inside [0.90, 1.10]. Otherwise classify as inconclusive. An incomplete primary comparison or undefined ratio withholds the decision. These are individual comparisons without simultaneous coverage. The labels for exploratory rows indicate where the same thresholds fall.

## Support and clean performance

The new draws exclude earlier source IDs and repeated model inputs. CIC and ToN exclude prior pool pairs. The 2026-12-21 UNSW exception permits pair reuse across splits. All within-split train, validation and test intersections are zero for unordered pairs, raw inputs and deployed float32 encodings. See support.csv, draws.csv, all_cohorts.csv and split_audit.csv. A4 keys 66–80 are repeated grouped refits on one fresh pool per dataset. Counts include appearances. Unique IDs and distinct pairs count each once.

|dataset|cases|unique_ids|pairs|min_pairs|max_pairs|min_cases|max_cases|
|---|---|---|---|---|---|---|---|
|CIC|2929|1109|545|92|114|155|200|
|ToN|3000|1592|337|58|71|200|200|
|UNSW|3000|2938|40|13|14|200|200|

The target was 200 cases per fit with at most 20 from one pair. The following splits fell short. Eligible counts precede the pair cap. We retained these fits unchanged. See primary_clean_splits.csv.

|dataset|seed|eligible|selected|pairs|max_pair|
|---|---|---|---|---|---|
|CIC|69|202|185|111|20|
|CIC|76|155|155|92|11|
|CIC|78|191|191|99|17|
|CIC|79|222|198|101|20|

Mean split test metrics and summed counts from clean.csv follow. The archive draw changed prevalence and case mix. In particular, CIC's low average precision and F1 limit how broadly its detected-positive sample speaks for the full positive population.

|dataset|rows|eligible|ap|f1|FPR|brier|
|---|---|---|---|---|---|---|
|CIC|409758|3245|0.2961|0.3283|0.0048|0.0285|
|ToN|37676|5679|0.8696|0.8339|0.0564|0.0421|
|UNSW|591364|278611|0.9990|0.9993|0.0008|0.0007|

### UNSW reuse by key

From split_audit.csv. The last column counts selected pairs previously selected in an earlier A4 refit. All selected UNSW pairs were already represented in historical pools. See pair_support.csv and split_audit.csv for all sources and for repeated row IDs.

|seed|train_pairs|validation_pairs|test_pairs|selected_cases|selected_pairs|selected_pairs_seen_in_earlier_A4_samples|
|---|---|---|---|---|---|---|
|66|87|24|33|200|13|0|
|67|85|28|31|200|13|5|
|68|83|26|35|200|13|4|
|69|88|22|34|200|13|9|
|70|79|24|41|200|13|11|
|71|87|23|34|200|14|11|
|72|83|24|37|200|13|13|
|73|73|34|37|200|13|13|
|74|81|28|35|200|13|13|
|75|83|22|39|200|14|13|
|76|80|23|41|200|14|14|
|77|85|23|36|200|13|13|
|78|81|30|33|200|13|13|
|79|83|22|39|200|14|14|
|80|82|27|35|200|13|13|

## Why the uncertainty changes

The original pair bootstrap holds fits fixed and shares pair multiplicities across splits. On the same A3 UNSW cases the R_int interval width changes from 0.01426 under that procedure to 0.05139 with split and pair resampling. The change depends on the dataset and estimand. The A3 CIC numeric interval actually narrows. A3 and A4 differences also reflect different draws, fits and caps.

All intervals in the next table are 95%. The t column uses linearized paired split means. The split column bootstraps fits alone. Nested resamples fits and then independently resamples pairs within each occurrence of each fit. Fieller inverts the paired t test for a ratio. Pair uses the old bootstrap. The A3 columns are post hoc reanalyses of five fits, A4 has fifteen, and the within-dataset pool of twenty fits is exploratory. There is no across-dataset estimate. See fig_ratios.csv for empirical split percentiles, 90% intervals, set types and counts. Original A3 decisions remain in results/a3/decisions.csv.

|dataset|period|measure|estimate|t|split|nested|fieller|pair|pair_invalid|
|---|---|---|---|---|---|---|---|---|---|
|CIC|A3|R_int|1.1232|[1.0784, 1.1680]|[1.0953, 1.1536]|[1.0530, 1.1828]|[1.0814, 1.1748]|[1.0410, 1.1971]|62|
|CIC|A3|R_cont|1.8288|[1.3176, 2.3399]|[1.6072, 2.2688]|[1.5540, 2.2920]|[1.3957, 2.4775]|[1.6257, 2.0700]|62|
|ToN|A3|R_int|1.1694|[1.0855, 1.2534]|[1.1215, 1.2213]|[1.1169, 1.2498]|[1.0890, 1.2621]|[1.1345, 1.2223]|0|
|ToN|A3|R_cont|1.7156|[1.4387, 1.9925]|[1.5383, 1.8525]|[1.5359, 1.9002]|[1.4803, 2.0603]|[1.6166, 1.8276]|0|
|UNSW|A3|R_int|1.2983|[1.2595, 1.3371]|[1.2771, 1.3265]|[1.2759, 1.3273]|[1.2610, 1.3388]|[1.2912, 1.3055]|0|
|UNSW|A3|R_cont|2.3039|[2.1776, 2.4301]|[2.2456, 2.4012]|[2.2420, 2.4006]|[2.1844, 2.4381]|[2.2894, 2.3178]|0|
|CIC|A4|R_int|1.2469|[1.1895, 1.3044]|[1.2009, 1.3015]|[1.1995, 1.3024]|[1.1910, 1.3067]|[1.2345, 1.2598]|0|
|CIC|A4|R_cont|1.6446|[1.5351, 1.7540]|[1.5560, 1.7511]|[1.5547, 1.7530]|[1.5431, 1.7641]|[1.6208, 1.6689]|0|
|ToN|A4|R_int|1.2403|[1.2145, 1.2660]|[1.2180, 1.2633]|[1.2175, 1.2641]|[1.2156, 1.2673]|[1.2343, 1.2464]|0|
|ToN|A4|R_cont|1.7253|[1.6618, 1.7887]|[1.6685, 1.7797]|[1.6678, 1.7808]|[1.6644, 1.7916]|[1.7147, 1.7362]|0|
|UNSW|A4|R_int|1.2258|[1.2003, 1.2514]|[1.2044, 1.2490]|[1.2040, 1.2494]|[1.2007, 1.2519]|[1.2211, 1.2309]|0|
|UNSW|A4|R_cont|1.8540|[1.7857, 1.9222]|[1.7972, 1.9159]|[1.7967, 1.9174]|[1.7889, 1.9258]|[1.8444, 1.8640]|0|
|CIC|pooled|R_int|1.2228|[1.1730, 1.2726]|[1.1807, 1.2714]|[1.1776, 1.2732]|[1.1725, 1.2727]|[1.1994, 1.2433]|189|
|CIC|pooled|R_cont|1.6805|[1.5668, 1.7943]|[1.5904, 1.8002]|[1.5850, 1.8038]|[1.5751, 1.8048]|[1.6362, 1.7228]|189|
|ToN|pooled|R_int|1.2150|[1.1829, 1.2471]|[1.1864, 1.2436]|[1.1842, 1.2488]|[1.1856, 1.2506]|[1.2010, 1.2352]|0|
|ToN|pooled|R_cont|1.7218|[1.6427, 1.8010]|[1.6479, 1.7876]|[1.6432, 1.7952]|[1.6464, 1.8064]|[1.6844, 1.7625]|0|
|UNSW|pooled|R_int|1.2371|[1.2132, 1.2609]|[1.2160, 1.2601]|[1.2161, 1.2608]|[1.2145, 1.2627]|[1.2328, 1.2417]|1|
|UNSW|pooled|R_cont|1.9238|[1.8353, 2.0124]|[1.8499, 2.0125]|[1.8493, 2.0134]|[1.8436, 2.0230]|[1.9149, 1.9332]|1|

There were 10,000 bootstrap draws per procedure, seed 41. Pair-invalid draws can omit an entire fit. No invalid nested ratio draws occurred. Quantiles use finite replicates only. Raw fit percentiles describe heterogeneity and are separate from confidence limits. All refits share archive support and some share training rows. The two-level bootstrap captures observed variation across fitted models but can still miss dependence between refits.

For the total difference, inference.csv also gives the Nadeau–Bengio sensitivity interval based on the mean test-to-train group ratio. The A3 CIC interval includes zero. Its A4 counterpart excludes zero.

|dataset|period|estimate|two level|corrected t|
|---|---|---|---|---|
|CIC|A3|0.0909|[0.0654, 0.1202]|[-0.0104, 0.1922]|
|ToN|A3|0.1110|[0.0917, 0.1312]|[0.0433, 0.1788]|
|UNSW|A3|0.0591|[0.0567, 0.0617]|[0.0528, 0.0654]|
|CIC|A4|0.0972|[0.0873, 0.1074]|[0.0699, 0.1245]|
|ToN|A4|0.0676|[0.0639, 0.0712]|[0.0581, 0.0771]|
|UNSW|A4|0.0702|[0.0672, 0.0735]|[0.0605, 0.0799]|
|CIC|pooled|0.0956|[0.0854, 0.1064]|[0.0596, 0.1317]|
|ToN|pooled|0.0785|[0.0696, 0.0894]|[0.0433, 0.1137]|
|UNSW|pooled|0.0674|[0.0643, 0.0707]|[0.0567, 0.0782]|

## Ordered decomposition

Let P, N, F and C denote drift from PGD, PGDnumeric, PGDnumeric-frozen-blocks and CAPGD. On common returns, P − C = (P − N) + (N − F) + (F − C). Shares divide signed components by the common total gap. Values below are rounded from fig_decomposition.csv. The exact identity and share sum are checked before rounding. A3 and pooled rows are in the same file.

|dataset|component|total_gap|delta|delta interval|share|share interval|
|---|---|---|---|---|---|---|
|CIC|integrality|0.0972|0.0600|[0.0540, 0.0662]|0.6169|[0.5669, 0.6700]|
|CIC|freeze|0.0972|0.0094|[0.0079, 0.0108]|0.0962|[0.0791, 0.1160]|
|CIC|remaining|0.0972|0.0279|[0.0209, 0.0356]|0.2869|[0.2313, 0.3411]|
|ToN|integrality|0.0676|0.0452|[0.0422, 0.0481]|0.6687|[0.6501, 0.6861]|
|ToN|freeze|0.0676|0.0073|[0.0065, 0.0082]|0.1084|[0.0954, 0.1222]|
|ToN|remaining|0.0676|0.0151|[0.0137, 0.0164]|0.2228|[0.2081, 0.2395]|
|UNSW|integrality|0.0702|0.0517|[0.0488, 0.0546]|0.7356|[0.7109, 0.7585]|
|UNSW|freeze|0.0702|0.0010|[0.0007, 0.0013]|0.0146|[0.0106, 0.0189]|
|UNSW|remaining|0.0702|0.0175|[0.0159, 0.0193]|0.2499|[0.2285, 0.2730]|

Numeric projection rounds mutable integer-dtype fields to the nearest integer with ties to even and restores a field to its anchor if rounding exceeds the standardized budget. It keeps categories, constants and excluded inputs fixed. It does not generally enforce nonnegativity, plausible ranges or cross-field identities. The first term includes budget restoration. F additionally holds the three TCP flag fields and both ICMP fields fixed. CAPGD also restores windows and retransmissions and checks primary relations. The residual combines these changes. Each arm selects its own output, so changing the order can change the shares. No component isolates a causal effect. The primary-minus-extended and repair-minus-primary differences are in inference.csv.

## Budget and radius sensitivity

The grid uses the first 100 selected cases from each of keys 66–70, the same 20 batches and different numbers of starts. The frozen-blocks arm supplies the intermediate term. The central setting reuses primary receipts. CAPGD drift increased at both budget steps for every dataset and radius. The last gain was smaller than the first in each case. A practical plateau requires the 90% interval of D1280 / D320 within [0.90, 1.10]. The smallest CIC and ToN radii did not meet it. Positive late gains rule out a claim that extra compute had no effect. No asymptotic conclusion follows.

|dataset|radius|D_80|D_320|D_1280|late_ratio|late 90%|plateau|
|---|---|---|---|---|---|---|---|
|CIC|0.0500|0.0770|0.0889|0.0979|1.1013|[1.0871, 1.1167]|not established|
|CIC|0.1000|0.1371|0.1549|0.1676|1.0819|[1.0671, 1.0987]|yes|
|CIC|0.2500|0.2560|0.2819|0.3024|1.0730|[1.0619, 1.0840]|yes|
|ToN|0.0500|0.0441|0.0489|0.0531|1.0860|[1.0716, 1.1039]|not established|
|ToN|0.1000|0.0910|0.0995|0.1060|1.0657|[1.0521, 1.0806]|yes|
|ToN|0.2500|0.1938|0.2083|0.2189|1.0506|[1.0456, 1.0558]|yes|
|UNSW|0.0500|0.0377|0.0413|0.0437|1.0590|[1.0503, 1.0697]|yes|
|UNSW|0.1000|0.0793|0.0854|0.0901|1.0550|[1.0481, 1.0624]|yes|
|UNSW|0.2500|0.1932|0.2086|0.2202|1.0556|[1.0495, 1.0617]|yes|

The ranges below are extrema of point estimates across settings, including descriptive estimates on incomplete returns. The last two columns refer to the integrality share. Continuous ratios decrease as budget increases at each fixed radius in these samples. Numeric ratios show a less uniform pattern.

|dataset|R_int_min|R_int_max|R_cont_min|R_cont_max|integrality_min|integrality_max|
|---|---|---|---|---|---|---|
|CIC|1.2277|1.2448|1.4487|1.7167|0.4795|0.6584|
|ToN|1.1432|1.2176|1.5675|1.8558|0.6255|0.8105|
|UNSW|1.1902|1.2611|1.7008|2.0132|0.6405|0.7979|

See table_plateau.csv, plateau.csv, fig_sensitivity.csv and strength_inference.csv for gains, ratios, signed shares and uncertainty at every setting. The following comparisons had missing returns and therefore no decision. Their descriptive estimates use common returns. The decomposition always uses all four contributing arms on the same cases.

|dataset|budget|radius|measure|n|total|
|---|---|---|---|---|---|
|CIC|80|0.2500|R_cont|499|500|
|ToN|80|0.1000|R_int|499|500|
|ToN|80|0.1000|R_cont|499|500|
|ToN|80|0.2500|R_cont|497|500|
|ToN|80|0.0500|R_cont|499|500|

## Generality

The alternate explainers use the same secondary reference cases. The wider and deeper MLP uses its own detected positives. The shared count is the number of matching split and source IDs with the reference sample. Differences can reflect changed eligibility and random selection as well as architecture. In table_generality.csv, gxi means probability Gradient × Input, benign means probability IG from the benign training mean, and wide means original IG on the second architecture. The numeric ratio under Gradient × Input on UNSW is inconclusive. The other intervals clear the material threshold. All are exploratory.

|dataset|tag|total|shared_with_secondary_reference|R_int|R_int interval|R_cont|R_cont interval|
|---|---|---|---|---|---|---|---|
|CIC|benign|500|500|1.2328|[1.1577, 1.3451]|1.5638|[1.4404, 1.7366]|
|CIC|gxi|500|500|1.1565|[1.1159, 1.2010]|1.3634|[1.2832, 1.4580]|
|CIC|wide|500|267|1.3525|[1.2378, 1.5069]|1.7492|[1.5998, 1.9630]|
|ToN|benign|500|500|1.2047|[1.1665, 1.2467]|1.6199|[1.5256, 1.7159]|
|ToN|gxi|500|500|1.1526|[1.1152, 1.1926]|1.4380|[1.3486, 1.5277]|
|ToN|wide|500|190|1.2071|[1.1705, 1.2521]|1.6467|[1.5474, 1.7656]|
|UNSW|benign|500|500|1.2289|[1.1967, 1.2719]|1.8130|[1.7461, 1.9230]|
|UNSW|gxi|500|500|1.1102|[1.0382, 1.1987]|1.6310|[1.5261, 1.7436]|
|UNSW|wide|500|86|1.2078|[1.1761, 1.2406]|1.8223|[1.7513, 1.9457]|

## Validity

Exact nearest-neighbour Euclidean distances use the full encoded training partition in each fit. The real control is the unchanged held-out anchor. Means use the primary hierarchy. Medians and the fraction farther from training than the paired anchor use case appearances. See naturalness.csv. CAPGD stays closer on average than numeric PGD but both have larger mean distances than real anchors in each dataset. Distance is a descriptive diagnostic and depends on the encoding.

|dataset|arm|real_mean|output_mean|real_median|output_median|farther|
|---|---|---|---|---|---|---|
|CIC|PGDnumeric|0.1401|0.4865|0.0119|0.4117|0.9973|
|CIC|CAPGD|0.1401|0.4258|0.0119|0.3470|0.9969|
|ToN|PGDnumeric|0.4474|0.7868|0.0403|0.5128|0.9800|
|ToN|CAPGD|0.4474|0.7235|0.0403|0.4350|0.9673|
|UNSW|PGDnumeric|0.3143|0.6584|0.1137|0.5046|0.9920|
|UNSW|CAPGD|0.3143|0.5973|0.1137|0.4383|0.9913|

Pass rates below cover all held-out real appearances. See relations.csv and relation_splits.csv for each rule. Primary checks passed throughout. CIC extended failures involve inbound duration. UNSW failures involve overlapping outbound byte lower bounds. Extended constraints can exclude observed flows.

|dataset|relation|rows|failed|rate|
|---|---|---|---|---|
|CIC|all_extended|409758|246|0.9994|
|CIC|all_primary|409758|0|1.0000|
|ToN|all_extended|37676|0|1.0000|
|ToN|all_primary|37676|0|1.0000|
|UNSW|all_extended|591364|35|0.9999|
|UNSW|all_primary|591364|0|1.0000|

## Handoff and limits

The A2 rejection sampler has low acceptance on CIC and UNSW. Its repair replay measured acceptance only. The scored repair return rates in fig_sampler.csv come from different A3 and A4 cohorts. The exploratory defense comparisons and clean costs in fig_defense.csv retain their original A3 conditional intervals. No A4 defense evaluation was run. See [POSTHOC_P1.md](POSTHOC_P1.md) and [DEFENSE_A3.md](DEFENSE_A3.md).

The file table_workload.csv counts new test arm executions only, excluding the reused central grid cell, pilots and unchanged controls. Missing D stays undefined. The constrained violation count is evaluated on returns. Feature-space validity alone does not establish that a flow is realizable, that underlying behavior survives a change, or that an analyst would act differently.
