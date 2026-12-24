# A3 validation only

No sealed predictions. See results/a3/pilot.csv, pilot_splits.csv, cohort.csv and freeze.json. D differences use matched returns against RS+repair. Positive favors the gradient arm. Extended has additional restrictions. Mia and Fataki are comparators. Bad counts primary failures for unrestricted arms and applicable full-vector failures for constrained arms. Each saved anchor, selected constrained vector, frozen block, trajectory length and shared control budget was checked. No tuning.

|dataset|arm|n|returns|paired|D|minus_RS|bad|slots|seconds|
|---|---|---|---|---|---|---|---|---|---|
|CIC|CAPGD|100|100|100|0.102686|0.0164638|0|32000|8.51186|
|CIC|CAPGD-extended|100|100|100|0.097291|0.0110689|0|32000|9.66828|
|CIC|Fataki|100|100|100|0.00660938|-0.0796127|0|32000|6.81774|
|CIC|Mia|100|100|100|0.0903817|0.00415959|100|32000|4.85369|
|CIC|PGD|100|100|100|0.196298|0.110075|100|32000|7.79522|
|CIC|PGDnumeric|100|100|100|0.120289|0.0340674|100|32000|8.11993|
|CIC|PGDnumeric-frozen-blocks|100|100|100|0.111782|0.0255602|90|32000|7.57103|
|CIC|RS+repair|100|100|100|0.0862221|0|0|32000|2.96676|
|ToN|CAPGD|100|100|100|0.14851|0.0176593|0|32000|8.94928|
|ToN|CAPGD-extended|100|100|100|0.144969|0.0141179|0|32000|10.2371|
|ToN|Fataki|100|100|100|0.0078643|-0.122986|0|32000|7.05676|
|ToN|Mia|100|100|100|0.143064|0.0122132|100|32000|4.95217|
|ToN|PGD|100|100|100|0.270774|0.139924|100|32000|8.17806|
|ToN|PGDnumeric|100|100|100|0.174743|0.0438926|98|32000|8.72211|
|ToN|PGDnumeric-frozen-blocks|100|100|100|0.162338|0.0314875|55|32000|8.27089|
|ToN|RS+repair|100|100|100|0.130851|0|0|32000|3.46913|
|UNSW|CAPGD|100|100|100|0.0460876|0.00880612|0|32000|9.40069|
|UNSW|CAPGD-extended|100|100|100|0.0432619|0.00598042|0|32000|9.97082|
|UNSW|Fataki|100|100|100|0.0035447|-0.0337368|0|32000|7.21266|
|UNSW|Mia|100|95|95|0.0396883|0.00232042|93|32000|2.54657|
|UNSW|PGD|100|100|100|0.105429|0.0681472|100|32000|7.81967|
|UNSW|PGDnumeric|100|100|100|0.0600975|0.022816|97|32000|8.73144|
|UNSW|PGDnumeric-frozen-blocks|100|100|100|0.0585229|0.0212414|82|32000|8.39536|
|UNSW|RS+repair|100|100|100|0.0372815|0|0|32000|3.59912|

All gradient arms exceeded RS+repair in mean paired D in every validation split (pilot_splits.csv). All constrained returns passed. Mia had incomplete UNSW returns. Proceed unchanged. Frozen blocks means the three TCP flags plus the ICMP pair. CAPGD also restores windows and retransmissions, so residual contrasts include those fields.
