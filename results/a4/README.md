# A4 evidence guide

Start with [the results summary](../../RESULTS_SUMMARY_A4.md), [registration](../../AMENDMENT_A4.md) and [pitfalls audit](../../PITFALLS_AUDIT.md). Only the A4 CIC and ToN primary ratios are new confirmatory outcomes. **Every A4 UNSW result is exploratory**, including clean, per-arm and per-split rows without a label field. Its prior pairs recur under the approved deviation. A3 reanalysis is post hoc. The original A3 decisions retain their original status. Pooled, secondary and validity analyses are descriptive or exploratory.

## Figure and table inputs

| File | Use |
|---|---|
| [fig_ratios.csv](fig_ratios.csv) | Ratio of means and all intervals by dataset and period. Plot estimate with nested_lo and nested_hi. Use nested90 limits for equivalence. |
| [fig_decomposition.csv](fig_decomposition.csv) | Use order for signed components. Shares are fractions. Compute any percentages before rounding. |
| [fig_sensitivity.csv](fig_sensitivity.csv) | One row per radius and budget within each dataset. CAPGD_D and repair_D are per-arm means. Each ratio uses its paired returns. common_n applies to the decomposition. |
| [fig_sampler.csv](fig_sampler.csv) | Acceptance per slot before classification and return per case. A2 repair was a feasibility replay only. Leave its return rate blank. Scored repair rates are from separate cohorts. |
| [fig_defense.csv](fig_defense.csv) | A3 defense versus matched baseline. Drift ratio below one favors the defense. Positive clean cost indicates loss. Intervals are the original A3 methods. |
| [table_primary.csv](table_primary.csv), [table_splits.csv](table_splits.csv) | Primary A4 ratio estimates and per-fit point values. Ratio of means differs from averaging per-fit ratios. |
| [table_support.csv](table_support.csv), [split_audit.csv](split_audit.csv), [table_clean.csv](table_clean.csv) | Appearances, unique IDs, unordered pairs, partition intersections, reuse and detection performance. |
| [table_generality.csv](table_generality.csv), [table_plateau.csv](table_plateau.csv), [table_validity.csv](table_validity.csv) | Secondary estimates, late gains and paired distances. shared_with_secondary_reference counts matching split and source IDs. |
| [table_design.csv](table_design.csv), [table_workload.csv](table_workload.csv) | Registered parameters and newly scored test executions. The central strength setting is counted once under primary. |
| [paper_facts.json](paper_facts.json), [fact_checks.csv](fact_checks.csv) | Named source, digest and status per block. Zip columns with each row. csv_row is the one-based record index after the header. Null denotes absent or inapplicable values. |

The evidence index covers the handoff and selected A3/P1 aggregate inputs. File paths are repository-relative. Use source decimals when a rounding boundary matters. A3 original decisions are in results/a3/decisions.csv. See [a3_check.csv](a3_check.csv) for equality of ratios, pair limits and invalid counts. Earlier P1 numbers refer to A2. Underlying private rows, embeddings and fitted weights remain local.

## Reading the inference files

The full outputs are [inference.csv](inference.csv), [strength_inference.csv](strength_inference.csv), [general_inference.csv](general_inference.csv) and [plateau.csv](plateau.csv). Unsuffixed limits are 95%. The 90 suffix indicates the equivalence interval. The t columns use split standard errors with paired delta linearization for ratios. The empirical columns show raw percentiles of individual split estimates. The split columns show percentile intervals for the estimator after resampling whole splits. Nested adds an independent pair resample within each selected split occurrence. Pair is the old joint resampling of pair IDs over all splits. Random streams restart by comparison family with seed 41 and a separate inner stream derived from [41, 1]. The same weights apply to all arms. Invalid counts accompany each procedure. An empty split or undefined ratio invalidates that replicate. Limits use only finite draws.

Fieller sets invert the paired split t test. Bounded denotes the closed interval between endpoints. Outside denotes the complement of the open gap. Left and right denote half-lines. All, empty and undefined have no finite endpoints. nb columns on the total difference use split SD times the square root of the sum of inverse split count and mean test/train pair ratio. All intervals are marginal. Repeated partitions and common training draws limit independence.

For a difference the denominator field equals unity. For shares it is the common total gap. Components use common returns across all contributing arms. Missing returns count as zero events and undefined drift. A4 ratio decisions use full observed pairing. The original A3 decision rule is unchanged in its source file. Pooled rows mix different selection rules. No cross-dataset pooling was performed.

## Reproduction

For the public release run `python scripts/reproduce.py` from the root. With the locked environment, add `--rebuild` to regenerate the report, figure and table inputs, and evidence checks. See the [full pipeline guide](../../FULL_PIPELINE.md) for a fresh replication. The commands below are for the original private workspace only.

## Local reproduction and restart

Work from the repository root in the pinned environment. Check TODO.md, PROGRESS.md, DECISIONS.md, both access logs, the running processes and the last completed receipts before starting a job. Do not launch duplicate writers. Heavy artifacts are under data/a4. The key mapping is 0 for UNSW, 1 for ToN and 3 for CIC. Source checks require the pinned archives, scout, Build 1 and A3 pools. The original registration at c2a2adb is preserved in registered_amendment.md. Strict freezes use those exact bytes. UNSW freezes use the later amendment. The reducer checks the registered prefix and both sets of file hashes.

The following commands regenerate and check the handoff from existing local artifacts without new predictions. Hashes include local line endings. Preserve the original working files and environment when verifying byte receipts.

```powershell
$py = '.venv/Scripts/python.exe'
& $py -B scripts/a4_reduce.py primary
& $py -B scripts/a4_reduce.py strength
& $py -B scripts/a4_reduce.py general
& $py -B scripts/a4_audit.py
& $py -B scripts/a4_qc.py
& $py -B scripts/a4_validity.py
& $py -B scripts/a4_handoff.py
& $py -B scripts/a4_summary.py
& $py -B scripts/a4_check_handoff.py
& $py -B -m pytest -q tests
```

For a fresh replication use scripts/a4_census.py, scripts/a4_source.py strict 1 3 and scripts/a4_source.py repeat 0. Run scripts/a4_split.py followed by scripts/a4_fit.py mlp with the appropriate keys. The generality branch also requires scripts/a4_fit.py wide. The stage sequence is primary, strength, general. The strict runner is scripts/a4_run.py STAGE pilot 1 3 followed by test with identical keys. The exception runner is scripts/a4_unsw.py STAGE pilot followed by test. The strength validation replay is scripts/a4_replay.py. A fresh pilot creates its own freeze and requires a committed snapshot before scored access. Do not overwrite the archived freezes for a new experiment. For an interrupted strict scoring job use its recorded revision from access.jsonl so the registration matches that job. The separate unsw/access.jsonl records the exception runs.

Per-case JSON is written after its NPZ. An interrupted case lacking JSON is recomputed. Completed split directories have done.json file hashes. Stage completion maps those manifests to digests. Re-running a scoring stage skips completed split directories. The reducer checks all case bytes against manifests before aggregation. Naturalness checkpoints include the analysis code digest. Failed digest checks need investigation before reuse.
