# A3 defenses | exploratory

Settings and validation are in DEFENSE_FREEZE_A3.md and results/a3/defense_validation.csv. A3 primary outcomes were known before defense evaluation. New access is in results/a3/access.jsonl. Use the same validation cutoffs throughout each pipeline and sample from the intersection of detected positives. Baseline is recomputed on these shared IDs. Each gradient differentiates through the defended explanation. All selected returns passed the full-vector validator and every evaluated arm used the same slot budget. Receipts are in data/a3/defense/<key>/<seed>/.

## Paired drift

results/a3/defense_contrasts.csv, with split results in defense_splits.csv. A is defended and B is baseline. Ratios below one indicate lower drift. Intervals are paired 95% pair-bootstrap percentiles over valid draws, conditional on fits. See pairs and ratio_invalid for effective support and discarded draws.

|dataset|a|n|total|pairs|A|B|ratio|ratio_lo|ratio_hi|ratio_invalid|
|---|---|---|---|---|---|---|---|---|---|---|
|CIC|smooth|300|300|7|0.106946|0.107203|0.997597|0.940011|1.05696|4|
|CIC|ensemble|300|300|7|0.0912218|0.107203|0.850925|0.810398|0.882985|4|
|CIC|augment|300|300|7|0.0960168|0.107203|0.895653|0.783651|1.04213|4|
|ToN|smooth|300|300|25|0.16173|0.168363|0.9606|0.92011|0.998781|0|
|ToN|ensemble|300|300|25|0.136143|0.168363|0.808625|0.748445|0.869509|0|
|ToN|augment|300|300|25|0.105908|0.168363|0.629047|0.547647|0.73668|0|
|UNSW|smooth|300|300|15|0.0431904|0.0440077|0.981428|0.972979|0.98949|0|
|UNSW|ensemble|300|300|15|0.042596|0.0440077|0.967921|0.946962|0.987379|0|
|UNSW|augment|300|300|15|0.045154|0.0440077|1.02605|1.0017|1.04803|0|


## Clean cost

results/a3/defense_cost.csv gives split mean AP and F1 with baseline minus defended differences and corrected 95% t intervals using the group ratios in cohort.csv. Counts sum appearances. See defense_clean_splits.csv for shared eligibility. Smoothing leaves classification identical by construction. With three splits these intervals are fragile. Repeated pairs, small selected group counts and common detection conditioning limit generalization. This is a fixed noise average in archived model space.

|dataset|defense|n|AP|F1|AP_cost|AP_cost_lo|AP_cost_hi|F1_cost|F1_cost_lo|F1_cost_hi|
|---|---|---|---|---|---|---|---|---|---|---|
|CIC|augment|139098|0.899283|0.920014|-0.00205527|-0.003796|-0.000314544|-0.001104|-0.00869317|0.00648517|
|CIC|base|139098|0.897228|0.91891|0|0|0|0|0|0|
|CIC|ensemble|139098|0.898593|0.918817|-0.0013651|-0.0121836|0.00945342|9.33006e-05|-0.00626088|0.00644748|
|CIC|smooth|139098|0.897228|0.91891|0|0|0|0|0|0|
|ToN|augment|40015|0.932836|0.908973|0.00400633|-0.0314582|0.0394709|0.007096|-0.0455181|0.0597101|
|ToN|base|40015|0.936842|0.916069|0|0|0|0|0|0|
|ToN|ensemble|40015|0.93826|0.91538|-0.00141765|-0.00689703|0.00406173|0.000688896|-0.011053|0.0124308|
|ToN|smooth|40015|0.936842|0.916069|0|0|0|0|0|0|
|UNSW|augment|90745|0.978966|0.991746|-0.00519957|-0.0219803|0.0115811|0.000273617|-0.00193934|0.00248658|
|UNSW|base|90745|0.973767|0.99202|0|0|0|0|0|0|
|UNSW|ensemble|90745|0.976712|0.991731|-0.00294474|-0.0168447|0.0109552|0.000288752|-0.00301779|0.00359529|
|UNSW|smooth|90745|0.973767|0.99202|0|0|0|0|0|0|


## Reading the intervals

The ensemble is the only defense whose drift ratio interval lies below one in every dataset. Its AP and F1 cost intervals all include zero, which leaves the clean cost uncertain. Augmentation has a lower drift interval on ToN, a higher one on UNSW and an interval spanning one on CIC. Smoothing spans one on CIC and has a ToN upper limit close to one. These are individual intervals from the tables above. The CIC estimate depends on particularly few pairs.

The independently recomputed baseline matched the primary CAPGD event and D exactly on all overlapping IDs. See results/a3/verification.csv for counts and scripts/a3_verify.py for the score-free checks.
