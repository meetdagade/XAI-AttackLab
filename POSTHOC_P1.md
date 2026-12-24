# P1 | exploratory post hoc, A2 test data already seen

## Paired differences

All tables use results/a3/p1_*.csv. Inputs are the A2 primary case and rules parquet files in data/a2, the saved primary traces and Build 1 transforms, dtypes and group counts used by A2. No model calls. A minus B, ratio of mean D (A over B), and top-five event difference. Fresh means within cases, equal unordered pairs within splits, equal splits. Bootstrap percentile limits condition on fits, using A2 pair multiplicities across splits (seed 41, 10,000 draws). Invalid replicates are counted separately. NB limits use the corrected t method on split differences and require multiple splits.

Headline rows from p1_contrasts.csv.

**exploratory post hoc, A2 test data already seen**

|dataset|a|b|n|diff|nb_lo|nb_hi|ratio|ratio_lo|ratio_hi|event|event_lo|event_hi|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|CIC|PGD|PGDnumeric|2000|0.0655764|0.0162323|0.114921|1.53865|1.492|1.59093|0.179892|0.138157|0.227189|
|CIC|PGD|CAPGD|2000|0.0853307|0.0254177|0.145244|1.83668|1.76958|1.92195|0.23276|0.190796|0.267945|
|CIC|PGDnumeric|CAPGD|2000|0.0197543|0.00282136|0.0366873|1.19369|1.17301|1.21421|0.0528677|0.00320684|0.08919|
|ToN|PGD|PGDnumeric|2000|0.0772634|0.0459891|0.108538|1.50456|1.46503|1.54848|0.110788|0.0736931|0.146933|
|ToN|PGD|CAPGD|2000|0.0949528|0.0607577|0.129148|1.70107|1.64379|1.76589|0.17688|0.13434|0.221978|
|ToN|PGDnumeric|CAPGD|2000|0.0176893|0.0134552|0.0219235|1.13061|1.11651|1.1458|0.0660925|0.0247399|0.107099|
|UNSW|PGD|PGDnumeric|2000|0.0525747|0.0489464|0.0562031|1.82931|1.82248|1.83525|0.318811|0.29554|0.339374|
|UNSW|PGD|CAPGD|2000|0.067039|0.062513|0.0715649|2.37006|2.34572|2.39553|0.325221|0.297128|0.353482|
|UNSW|PGDnumeric|CAPGD|2000|0.0144642|0.0118429|0.0170856|1.2956|1.28177|1.30818|0.00640963|-0.0119258|0.0241795|


All arm pairs and bootstrap limits are in p1_contrasts.csv and p1_splits.csv. Contrary to the complete-return premise, UNSW Mia and numeric have missing D. Use common returns per contrast for D, zero events on failures, and see p1_common_* for restriction of both outcomes to simultaneous returns across all eight arms. Counts include repeated appearances. p1_pool.csv and p1_common_pool.csv give A2 hierarchical D differences with prior sensitivity and omissions. Incomplete contrasts are descriptive.

## Rejection sampling

p1_acceptance.csv gives each case. p1_sampler.csv summarizes accepted slots before label filtering, preserved returns and the proportion passing radius and both primary checks after A2 projection. Replay from saved anchors and seeds must exactly reproduce numeric distances, rejection counts and rule totals.

**exploratory post hoc, A2 test data already seen**

|dataset|n|returned|rate|acceptance|median|repair|
|---|---|---|---|---|---|---|
|CIC|2000|196|0.098|0.000326563|0|1|
|ToN|2000|1871|0.9355|0.0155469|0.015625|1|
|UNSW|2000|241|0.1205|0.000407813|0|1|


p1_selection.csv splits the same flows by feasible return. Missing D is undefined. Compare numeric and CAPGD across rows to assess how selection changes the population behind the old cost. The missing feasible outcomes cannot be recovered.

**exploratory post hoc, A2 test data already seen**

|dataset|preserve|n|D|event|numeric_n|numeric_D|numeric_event|CAPGD_D|CAPGD_event|
|---|---|---|---|---|---|---|---|---|---|
|CIC|0|1804|—|0|1804|0.0942803|0.493348|0.101936|0.504989|
|CIC|1|196|0.0503403|0.239796|196|0.0972378|0.47449|0.105701|0.556122|
|ToN|0|129|—|0|129|0.137635|0.635659|0.145947|0.573643|
|ToN|1|1871|0.0864046|0.434527|1871|0.126248|0.611972|0.139964|0.629075|
|UNSW|0|1759|—|0|1758|0.0424901|0.18647|0.0491194|0.231381|
|UNSW|1|241|0.0328395|0.0871369|241|0.0416063|0.103734|0.0476997|0.195021|


## Binding

p1_rules.csv divides by conjunction rejections before radius and precision checks, including repeats. First failure uses flags OR, ICMP quotient, retransmit bounds, bytes-packets (including positive packets), durations, other (including non-TCP zeros), in that order. Only means exactly one group fails. Extended adds the admitted relations.

**exploratory post hoc, A2 test data already seen**

|dataset|scope|rule|slots|rejected|first|only|first_share|only_share|
|---|---|---|---|---|---|---|---|---|
|CIC|primary|flags OR|640000|639650|612633|7499|0.957763|0.0117236|
|CIC|primary|ICMP quotient|640000|639650|24193|2618|0.0378222|0.00409286|
|CIC|primary|retransmit|640000|639650|2821|1338|0.00441022|0.00209177|
|CIC|primary|bytes-packets|640000|639650|0|0|0|0|
|CIC|primary|durations|640000|639650|0|0|0|0|
|CIC|primary|other|640000|639650|3|3|4.69006e-06|4.69006e-06|
|CIC|extended|flags OR|640000|639958|612633|1138|0.957302|0.00177824|
|CIC|extended|ICMP quotient|640000|639958|24193|369|0.037804|0.0005766|
|CIC|extended|retransmit|640000|639958|2821|0|0.0044081|0|
|CIC|extended|bytes-packets|640000|639958|244|96|0.000381275|0.00015001|
|CIC|extended|durations|640000|639958|67|67|0.000104694|0.000104694|
|CIC|extended|other|640000|639958|0|0|0|0|
|ToN|primary|flags OR|640000|616643|500774|85816|0.812097|0.139166|
|ToN|primary|ICMP quotient|640000|616643|107979|80317|0.175108|0.130249|
|ToN|primary|retransmit|640000|616643|6654|4387|0.0107907|0.00711433|
|ToN|primary|bytes-packets|640000|616643|2|1|3.24337e-06|1.62168e-06|
|ToN|primary|durations|640000|616643|0|0|0|0|
|ToN|primary|other|640000|616643|1234|1234|0.00200116|0.00200116|
|ToN|extended|flags OR|640000|630707|500774|34012|0.793988|0.0539268|
|ToN|extended|ICMP quotient|640000|630707|107979|31872|0.171203|0.0505338|
|ToN|extended|retransmit|640000|630707|6654|3|0.0105501|4.75657e-06|
|ToN|extended|bytes-packets|640000|630707|5048|2264|0.00800372|0.00358962|
|ToN|extended|durations|640000|630707|10252|10252|0.0162548|0.0162548|
|ToN|extended|other|640000|630707|0|0|0|0|
|UNSW|primary|flags OR|640000|637265|452612|6435|0.710241|0.0100978|
|UNSW|primary|ICMP quotient|640000|637265|175527|40462|0.275438|0.0634932|
|UNSW|primary|retransmit|640000|637265|8971|7618|0.0140773|0.0119542|
|UNSW|primary|bytes-packets|640000|637265|14|14|2.19689e-05|2.19689e-05|
|UNSW|primary|durations|640000|637265|0|0|0|0|
|UNSW|primary|other|640000|637265|141|141|0.000221258|0.000221258|
|UNSW|extended|flags OR|640000|639592|452612|908|0.707657|0.00141966|
|UNSW|extended|ICMP quotient|640000|639592|175527|5983|0.274436|0.0093544|
|UNSW|extended|retransmit|640000|639592|8971|99|0.0140261|0.000154786|
|UNSW|extended|bytes-packets|640000|639592|1903|739|0.00297533|0.00115542|
|UNSW|extended|durations|640000|639592|579|579|0.000905265|0.000905265|
|UNSW|extended|other|640000|639592|0|0|0|0|


## ToN

Flow summaries by family, validation quartile and absolute-width probability bands are in p1_family.csv, p1_quartile.csv and p1_band.csv for every arm. Margin is score minus validation cutoff. Subtracting that same cutoff from validation quartiles preserves A2 quartile assignment. Ties stay below the boundary. Here are the rejection and projected gradient arms.

**exploratory post hoc, A2 test data already seen**

|dataset|arm|quartile|n|returns|event|D|margin|
|---|---|---|---|---|---|---|---|
|CIC|CAPGD|4|2000|2000|0.51|0.102305|0.37666|
|CIC|feasible|4|2000|196|0.0235|0.0503403|0.37666|
|ToN|CAPGD|2|713|713|0.593268|0.138782|0.397619|
|ToN|CAPGD|3|695|695|0.684892|0.149949|0.608403|
|ToN|CAPGD|4|592|592|0.594595|0.130969|0.624676|
|ToN|feasible|2|713|650|0.360449|0.0859215|0.397619|
|ToN|feasible|3|695|668|0.470504|0.0923267|0.608403|
|ToN|feasible|4|592|553|0.386824|0.0798189|0.624676|
|UNSW|CAPGD|4|2000|2000|0.227|0.0489483|0.709701|
|UNSW|feasible|4|2000|241|0.0105|0.0328395|0.709701|


p1_matched.csv compares ToN minus each reference in shared 0.05-wide signed margin bands, weighting each band by the smaller available count (returns for D). Positive counts bands favoring higher ToN values. Sparse common support limits extrapolation.

**exploratory post hoc, A2 test data already seen**

|arm|ref|measure|matched|bands|positive|diff|status|
|---|---|---|---|---|---|---|---|
|feasible|CIC|event|280|8|8|0.369847|exploratory post hoc, A2 test data already seen|
|feasible|CIC|D|120|6|6|0.0280163|exploratory post hoc, A2 test data already seen|
|feasible|UNSW|event|390|6|6|0.462876|exploratory post hoc, A2 test data already seen|
|feasible|UNSW|D|99|3|3|0.0600973|exploratory post hoc, A2 test data already seen|
|CAPGD|CIC|event|280|8|4|0.217319|exploratory post hoc, A2 test data already seen|
|CAPGD|CIC|D|280|8|8|0.028225|exploratory post hoc, A2 test data already seen|
|CAPGD|UNSW|event|390|6|5|0.518253|exploratory post hoc, A2 test data already seen|
|CAPGD|UNSW|D|390|6|6|0.125663|exploratory post hoc, A2 test data already seen|


p1_quality.csv uses pooled FPR, mean split Brier and best validation single-feature AP from results/a2/primary_clean.csv and shortcut.csv. Full AP and ablation loss refer to shallow trees.

**exploratory post hoc, A2 test data already seen**

|dataset|rows|FPR|brier|feature|single_ap|full_ap|loss|
|---|---|---|---|---|---|---|---|
|CIC|471158|0.000431766|0.00865168|LONGEST_FLOW_PKT|0.859399|0.840791|—|
|ToN|136186|0.206573|0.0975904|TCP_WIN_MAX_IN|0.933408|0.801216|0|
|UNSW|327510|0.00131648|0.00143799|MIN_IP_PKT_LEN|0.995654|0.995054|-0.0013905|


The ToN rejection-sampler excess persists for events and conditional D in every shared margin band against both references. CAPGD D also remains higher, while its event difference varies by band. This comparison covers only the overlap population. The validation quartiles alone offer little matching because CIC and UNSW cases occupy only the highest quartile. ToN has much higher FPR and Brier error and a strong TCP window baseline. These and differing sampler coverage complicate attribution to dataset properties. The validation shortcut screen cannot establish MLP reliance.

ToN feasible outcomes by family from p1_family.csv. The concentration in xss and small rare-family counts limit comparisons.

**exploratory post hoc, A2 test data already seen**

|dataset|arm|family|n|returns|event|D|margin|status|
|---|---|---|---|---|---|---|---|---|
|ToN|feasible|Backdoor|27|21|0.296296|0.0537185|0.625509|exploratory post hoc, A2 test data already seen|
|ToN|feasible|ddos|120|88|0.25|0.0659905|0.509185|exploratory post hoc, A2 test data already seen|
|ToN|feasible|dos|51|32|0.156863|0.0440674|0.563182|exploratory post hoc, A2 test data already seen|
|ToN|feasible|injection|188|177|0.430851|0.0908857|0.586954|exploratory post hoc, A2 test data already seen|
|ToN|feasible|mitm|1|0|0|—|0.634891|exploratory post hoc, A2 test data already seen|
|ToN|feasible|password|225|192|0.244444|0.0813357|0.543247|exploratory post hoc, A2 test data already seen|
|ToN|feasible|ransomware|2|2|1|0.10818|0.52169|exploratory post hoc, A2 test data already seen|
|ToN|feasible|scanning|7|6|0.428571|0.097466|0.177221|exploratory post hoc, A2 test data already seen|
|ToN|feasible|xss|1379|1353|0.453952|0.0892929|0.532227|exploratory post hoc, A2 test data already seen|


Case-level matched differences are saved locally in data/a3/p1_cases.parquet by scripts/a3_verify.py. Ratios are computed after aggregation. The CSV mean_D_A and mean_D_B fields correspond to the displayed A and B.
