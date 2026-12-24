# A3 defense freeze | 2026-12-21

Exploratory follow-up. Primary A3 results seen. No defense test results seen. No grid search or selection against sealed outcomes. Only validation and training used to fit these pipelines. Parameters in results/a3/defense_settings.json and validation checks in results/a3/defense_validation.csv. Model, script and validation hashes in results/a3/defense_freeze.json.

* Smooth IG averages signed IG over four antithetic Gaussian pairs, SD 0.05 in standardized numerical coordinates. Keep probability scoring on the original candidate. The noise quadrature is fixed by split and shared for all inputs, including repeats. This tests a finite average.
* Ensemble uses the original model and four additional independent seeds offset by 1000, 2000, 3000 and 4000. Average probabilities for detection and average signed IG by differentiating this mean.
* Augment uses the original MLP seed and adds independent Gaussian noise with SD 0.05 to standardized numerical training inputs each minibatch. No categorical noise.

Keep Build 1 validation AP epoch choice and validation F1 thresholds. Splits 61-63. Sample up to 100 common detected positives per split in source order using the split seed, and recompute the baseline on these IDs. Each pipeline receives a separate adaptive CAPGD run with the same frozen A3 settings, full-vector checks, and 320 slots. Use paired defended to baseline mean D ratios and A3 pair bootstrap intervals. Give clean AP and F1 costs on full test partitions as baseline minus defended, with Nadeau-Bengio corrected split intervals. No simultaneous or confirmatory claims.
