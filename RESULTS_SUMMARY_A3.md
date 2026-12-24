# A3 confirmatory replication

All CSV paths below are under results/a3. The signed amendment, PILOT_A3.md, freeze.json and access.jsonl record the protocol and access. Only the two CAPGD denominator ratios are primary. No adjustment for simultaneous decisions. A changed top-five set counts only with prediction preserved. Failures score zero events and no D.

## Primary estimates

decisions.csv derives from a3_contrasts.csv. A is the indicated numerator and B is CAPGD. Fresh repeats are averaged within case, then cases within unordered pair, pairs within split and splits equally before dividing. The percentile 95% bootstrap resamples unique pairs jointly across splits with multiplicities, conditional on fitted models. Material requires a lower limit above 1.10. Equivalence requires containment in [0.90, 1.10].

|dataset|a|n|total|pairs|ratio_invalid|A|B|ratio|ratio_lo|ratio_hi|decision|
|---|---|---|---|---|---|---|---|---|---|---|---|
|CIC|PGDnumeric|1000|1000|12|62|0.123227|0.109713|1.12317|1.04103|1.19708|inconclusive|
|CIC|PGD|1000|1000|12|62|0.20064|0.109713|1.82876|1.62569|2.07|material overstatement|
|ToN|PGDnumeric|1000|1000|36|0|0.181441|0.155152|1.16944|1.13453|1.22231|material overstatement|
|ToN|PGD|1000|1000|36|0|0.26618|0.155152|1.71561|1.61659|1.82756|material overstatement|
|UNSW|PGDnumeric|1000|1000|15|0|0.0588582|0.0453346|1.29831|1.29123|1.30549|material overstatement|
|UNSW|PGD|1000|1000|15|0|0.104445|0.0453346|2.30387|2.28944|2.3178|material overstatement|


Continuous PGD meets the material criterion in each dataset. Numeric PGD meets it in UNSW and ToN. CIC numeric is inconclusive. CIC has few distinct selected pairs. As in A2, percentile limits omit resamples missing a split. The pairs and ratio_invalid columns show unique pairs and discarded draws. See DECISIONS.md for a reporting correction.

## Population and clean fit

cohort.csv reports the pre-encoding pool and maximum cross-partition overlaps. Source ID overlap is against the entire prior draw. Manifests, exclusions, audit matrices, transforms and validation-selected models are under data/a3/<key>/<seed>. Keys 0, 3 and 1 indicate UNSW, CIC and ToN.

|source|draw|retained|splits|prior_overlap|pairs|raw|encoded|
|---|---|---|---|---|---|---|---|
|CIC|300000|234812|5|0|0|0|0|
|ToN|300000|75922|5|0|0|0|0|
|UNSW|300000|154101|5|0|0|0|0|


clean.csv sums repeated appearances, averaging split metrics from clean_splits.csv. Family counts are in coverage.csv.

|dataset|n|eligible|selected|AP|F1|FPR|Brier|
|---|---|---|---|---|---|---|---|
|CIC|231831|11396|1000|0.896405|0.918994|0.000224283|0.00859299|
|ToN|66739|40860|1000|0.939077|0.912464|0.195373|0.0989634|
|UNSW|151313|12235|1000|0.973745|0.992353|0.000942073|0.001199|


## Returns and feasibility

arms.csv and arm_splits.csv use pair-weighted drift and events. Violations count selected returns against primary rules, plus admitted rules for extended. See data/a3/test/<key>/<seed>/<source>.json and .npz for full vectors and trajectories. Extended-invalid anchors are excluded from that arm. Rejected slots still count.

|dataset|arm|n|returned|slots|rejects|violations|D|event|
|---|---|---|---|---|---|---|---|---|
|CIC|CAPGD|1000|1000|320000|0|0|0.109713|0.573143|
|CIC|CAPGD-extended|1000|1000|320000|0|0|0.104725|0.560978|
|CIC|Fataki|1000|1000|320000|0|0|0.00716679|0.0535693|
|CIC|Mia|1000|1000|320000|25680|1000|0.0989926|0.548646|
|CIC|PGD|1000|1000|320000|0|1000|0.20064|0.735351|
|CIC|PGDnumeric|1000|1000|320000|0|1000|0.123227|0.580238|
|CIC|PGDnumeric-frozen-blocks|1000|1000|320000|0|932|0.118782|0.585483|
|CIC|RS+repair|1000|1000|320000|0|0|0.0894982|0.49468|
|ToN|CAPGD|1000|1000|320000|0|0|0.155152|0.739367|
|ToN|CAPGD-extended|1000|1000|320000|0|0|0.149038|0.723338|
|ToN|Fataki|1000|1000|320000|0|0|0.00944763|0.0734393|
|ToN|Mia|1000|1000|320000|31671|977|0.148651|0.734141|
|ToN|PGD|1000|1000|320000|0|1000|0.26618|0.872911|
|ToN|PGDnumeric|1000|1000|320000|0|976|0.181441|0.82135|
|ToN|PGDnumeric-frozen-blocks|1000|1000|320000|0|602|0.170586|0.784894|
|ToN|RS+repair|1000|1000|320000|0|0|0.137428|0.670664|
|UNSW|CAPGD|1000|1000|320000|0|0|0.0453346|0.114239|
|UNSW|CAPGD-extended|1000|1000|320000|0|0|0.0425371|0.102755|
|UNSW|Fataki|1000|1000|320000|0|0|0.00355969|0.00617575|
|UNSW|Mia|1000|913|320000|287305|902|0.0378422|0.0727586|
|UNSW|PGD|1000|1000|320000|0|1000|0.104445|0.264009|
|UNSW|PGDnumeric|1000|1000|320000|0|962|0.0588582|0.129527|
|UNSW|PGDnumeric-frozen-blocks|1000|1000|320000|0|857|0.0574813|0.119389|
|UNSW|RS+repair|1000|1000|320000|0|0|0.0365591|0.102704|


## Secondary paired comparisons

a3_contrasts.csv and a3_splits.csv report A minus B, bootstrap limits, invalid draws, event interval position against the +/-0.05 ROPE and aggregate Nadeau-Bengio limits for D. Pair D on common returns. Events include failures on shared eligible cases.

|dataset|a|b|n|events_n|diff|diff_lo|diff_hi|event|event_lo|event_hi|event_ROPE|
|---|---|---|---|---|---|---|---|---|---|---|---|
|CIC|PGDnumeric|CAPGD|1000|1000|0.0135133|0.00515288|0.0194646|0.00709472|-0.0888948|0.0904974|overlaps|
|CIC|PGD|CAPGD|1000|1000|0.0909264|0.0801921|0.0998055|0.162208|0.0695738|0.256327|above|
|CIC|PGD|PGDnumeric|1000|1000|0.077413|0.0726803|0.0820313|0.155113|0.0634318|0.247914|above|
|CIC|CAPGD|CAPGD-extended|1000|1000|0.00498875|0.00304826|0.00692109|0.0121649|0.00232717|0.0210638|inside|
|CIC|PGDnumeric|PGDnumeric-frozen-blocks|1000|1000|0.00444448|-0.00153601|0.00877141|-0.00524498|-0.0952211|0.0735619|overlaps|
|CIC|PGDnumeric-frozen-blocks|CAPGD|1000|1000|0.00906886|0.00623969|0.0115065|0.0123397|0.0028855|0.0234088|inside|
|CIC|RS+repair|CAPGD|1000|1000|-0.0202151|-0.0263897|-0.014171|-0.0784629|-0.152788|-0.0274106|overlaps|
|CIC|Mia|CAPGD|1000|1000|-0.0107207|-0.0175079|-0.00397764|-0.0244974|-0.0630893|0.0140563|overlaps|
|CIC|Fataki|CAPGD|1000|1000|-0.102546|-0.129199|-0.0749544|-0.519574|-0.671221|-0.380839|below|
|ToN|PGDnumeric|CAPGD|1000|1000|0.0262885|0.0209276|0.0338832|0.0819832|0.02774|0.139417|overlaps|
|ToN|PGD|CAPGD|1000|1000|0.111028|0.0972706|0.125404|0.133544|0.0661511|0.206009|above|
|ToN|PGD|PGDnumeric|1000|1000|0.0847392|0.0740732|0.0955801|0.051561|0.00458051|0.0994955|overlaps|
|ToN|CAPGD|CAPGD-extended|1000|1000|0.0061136|0.00412032|0.00835676|0.0160293|-0.0307185|0.0638559|overlaps|
|ToN|PGDnumeric|PGDnumeric-frozen-blocks|1000|1000|0.0108541|0.00837949|0.0136041|0.036456|-0.00723195|0.076717|overlaps|
|ToN|PGDnumeric-frozen-blocks|CAPGD|1000|1000|0.0154344|0.00997566|0.0229139|0.0455272|-0.00347902|0.101647|overlaps|
|ToN|RS+repair|CAPGD|1000|1000|-0.0177244|-0.0211269|-0.0140426|-0.0687032|-0.129342|-0.00857959|overlaps|
|ToN|Mia|CAPGD|1000|1000|-0.00650118|-0.0108841|-0.00217178|-0.00522589|-0.0625552|0.0560653|overlaps|
|ToN|Fataki|CAPGD|1000|1000|-0.145704|-0.161175|-0.130567|-0.665928|-0.746809|-0.578504|below|
|UNSW|PGDnumeric|CAPGD|1000|1000|0.0135236|0.0130684|0.013968|0.0152877|-0.00594408|0.0367363|inside|
|UNSW|PGD|CAPGD|1000|1000|0.0591105|0.0572359|0.0604478|0.14977|0.119207|0.176425|above|
|UNSW|PGD|PGDnumeric|1000|1000|0.045587|0.0440869|0.0466138|0.134483|0.110089|0.157558|above|
|UNSW|CAPGD|CAPGD-extended|1000|1000|0.00279756|0.00262463|0.0029865|0.0114837|-0.00253208|0.0281175|inside|
|UNSW|PGDnumeric|PGDnumeric-frozen-blocks|1000|1000|0.00137691|0.00117088|0.00159918|0.0101381|-0.00517508|0.0256488|inside|
|UNSW|PGDnumeric-frozen-blocks|CAPGD|1000|1000|0.0121467|0.0117892|0.0124444|0.00514964|-0.0113297|0.0207961|inside|
|UNSW|RS+repair|CAPGD|1000|1000|-0.00877556|-0.00908771|-0.00839431|-0.0115345|-0.0308998|0.00587943|inside|
|UNSW|Mia|CAPGD|913|1000|-0.00752149|-0.00813326|-0.00695554|-0.0414803|-0.0715911|-0.0168412|overlaps|
|UNSW|Fataki|CAPGD|1000|1000|-0.0417749|-0.0427712|-0.040435|-0.108063|-0.135977|-0.0841847|below|


Exploratory pooled differences in D and 95% credible intervals from a3_pool.csv. See that file for doubled heterogeneity prior and source omissions.

|a|b|omit|scale|n|mean|low|high|tau|tau_low|tau_high|
|---|---|---|---|---|---|---|---|---|---|---|
|CAPGD|CAPGD-extended|none|0.1|3000|0.00418152|-0.00795439|0.0171834|0.00689792|0.000129697|0.0418004|
|Fataki|CAPGD|none|0.1|3000|-0.0899522|-0.196118|0.0075993|0.0717034|0.0202945|0.174492|
|Mia|CAPGD|none|0.1|2913|-0.0079742|-0.0408691|0.0244028|0.0169899|0.000322631|0.0832998|
|PGD|CAPGD|none|0.1|3000|0.0802429|0.00948462|0.161669|0.0471251|0.00369683|0.144212|
|PGD|PGDnumeric|none|0.1|3000|0.0641078|-0.00242543|0.138627|0.0436855|0.00454836|0.137627|
|PGDnumeric|CAPGD|none|0.1|3000|0.0154229|-0.00964484|0.0445421|0.0139254|0.000186112|0.0743735|
|PGDnumeric|PGDnumeric-frozen-blocks|none|0.1|3000|0.00415161|-0.0184421|0.0293842|0.0128608|0.000258744|0.0680534|
|PGDnumeric-frozen-blocks|CAPGD|none|0.1|3000|0.0118478|-0.0114407|0.0356384|0.0121675|0.00017543|0.0667487|
|RS+repair|CAPGD|none|0.1|3000|-0.0133737|-0.0502413|0.0194507|0.0190557|0.000501004|0.0878662|


binding.csv counts all rounded uniform proposals before repair and radius filtering, using the shared random stream without scoring an extra arm. Individual rules overlap.

|dataset|rule|n|fail|slots|rate|
|---|---|---|---|---|---|
|CIC|extended|1000|319987|320000|0.999959|
|CIC|primary|1000|319852|320000|0.999537|
|ToN|extended|1000|316949|320000|0.990466|
|ToN|primary|1000|311710|320000|0.974094|
|UNSW|extended|1000|319796|320000|0.999363|
|UNSW|primary|1000|318597|320000|0.995616|


Unchanged repeats and fresh matched unchanged controls shared across arms, from arms.csv.

|dataset|n|noise_D|noise_event|control_D|control_event|
|---|---|---|---|---|---|
|CIC|1000|3.59082e-11|0|0|0|
|ToN|1000|4.47939e-11|0|0|0|
|UNSW|1000|4.73301e-12|0|0|0|


## A2 versus A3

The A2 columns are exploratory post hoc, A2 test data already seen. A3 columns are prospective. See comparison.csv, p1_contrasts.csv and decisions.csv. Different draws and training fits preclude attributing changes to a single cause.

**A2 exploratory post hoc, A2 test data already seen | A3 confirmatory**

|dataset|a|n_A2|ratio_A2|ratio_lo_A2|ratio_hi_A2|n_A3|ratio_A3|ratio_lo_A3|ratio_hi_A3|
|---|---|---|---|---|---|---|---|---|---|
|CIC|PGDnumeric|2000|1.19369|1.17301|1.21421|1000|1.12317|1.04103|1.19708|
|CIC|PGD|2000|1.83668|1.76958|1.92195|1000|1.82876|1.62569|2.07|
|ToN|PGDnumeric|2000|1.13061|1.11651|1.1458|1000|1.16944|1.13453|1.22231|
|ToN|PGD|2000|1.70107|1.64379|1.76589|1000|1.71561|1.61659|1.82756|
|UNSW|PGDnumeric|2000|1.2956|1.28177|1.30818|1000|1.29831|1.29123|1.30549|
|UNSW|PGD|2000|2.37006|2.34572|2.39553|1000|2.30387|2.28944|2.3178|


Both A2 and A3 show larger mean drift under continuous than numeric PGD relative to CAPGD. The CIC numeric interval now spans the material threshold. ToN has the highest FPR and Brier error of the replication fits (clean.csv), which complicates cross-source interpretation.

## Limits

Strong single-feature validation baselines in results/a2/shortcut.csv raise shortcut concerns. They cannot identify what the new MLP learned. Interpret ToN against its own FPR and Brier in clean.csv. Conditioning on detected positives and removing prior inputs changes case mix. Shared endpoints can recur across splits. The bootstrap does not capture refitting uncertainty. Three related sources provide limited evidence about heterogeneity. These comparisons measure archived feature-space changes only. Satisfying the listed relations establishes neither packet realizability nor operational or analyst effects.

## Secondary interpretation

In a3_contrasts.csv the bootstrap D intervals for primary minus extended are positive in each dataset. The frozen-blocks arm also retains higher mean drift than CAPGD throughout. It freezes only the three TCP flag fields and two ICMP fields. CAPGD additionally restores windows and retransmission fields, so the remaining difference cannot be attributed to a single rule. RS+repair has lower drift than CAPGD in every dataset under the paired bootstrap. Corrected split intervals and bootstrap intervals have different uncertainty targets. In particular CIC continuous minus CAPGD has a corrected D interval spanning zero despite its conditional ratio decision.
