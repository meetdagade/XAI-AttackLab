# A3 | 2026-12-21 | prospective replication

**A2 test data seen; A3 cohort not seen**. This replaces A2 for the new replication only. The original plan, A1 and A2 govern unchanged details. All A2 follow-up comparisons are exploratory. The motivating problem is selection from sparse rejection-sampler returns and possible dominance of coupled protocol fields.

## Population and fit

Replace seed 41 development-era draws and splits 41-50 with full pinned archive draws of 300,000 per dataset using seed 61, the same proportional stratification and cleaning, excluding scout full matches and every Build 1/A2 draw ID before sampling. Exclude model inputs matching scout or any previous draw and deduplicate internally as before. If memory prevents this, document the largest feasible disjoint draw in DECISIONS.md. Keep grouped allocation and manifests, splits 61-65, iterative train-first purging and zero unordered pair, raw and float32 encoded cross-partition overlap. Use only artifact-free Build 1 MLP with validation AP epoch selection, validation F1 cutoff and probability IG. Freeze fits before sealed scoring. Sample up to 200 clean true positives per split as before. Reduce cases then splits only for documented compute pressure.

## Search and checks

Replace the broad A2 grid with PGD, PGDnumeric, CAPGD, CAPGD-extended, PGDnumeric-frozen-blocks, RS+repair, Mia and Fataki. Keep results/a2/design.json and PILOT_REPORT.md settings including standardized radius 0.1, 320 slots, step fraction 0.5, 20 batches and 16 starts for gradient methods. Keep the primary CAPGD projection. Extended adds exactly the 12 admitted relations and restores implicated coordinates to anchor on failure, with anchor fallback for residuals. Exclude extended-invalid anchors from that arm only. Frozen blocks holds the CAPGD TCP flag and ICMP fields at anchor with remaining numeric projection only. Replace rejection sampling with uniform draws passed through CAPGD projection. Retain shared unchanged controls and fresh repeats.

Validation only, first 20 sampled positives per cell at most, no retuning. Compare observed mean paired D of adaptive gradient arms to RS+repair (extended has stricter constraints). Record any shortfall, verify full-vector feasible selections, exact slots and archived replay. Stop for implementation errors. Report genuine underperformance without changing the design. Commit pilot and settings before access. Record every scoring attempt before and after in results/a3/.

## Inference

Replace A2 random-search cost with paired ratios of means R_int = D(PGDnumeric) / D(CAPGD) and R_cont = D(PGD) / D(CAPGD) separately in UNSW, CIC and ToN. Average fresh means within case, cases within pair, pairs within split and splits equally before division. Use original paired bootstrap (10,000 draws, seed 41, pair multiplicities shared across splits and arms, percentile 95% intervals conditional on fits). Missing D stays undefined. Show common returns and total n, withhold decisions for incomplete primary pairing or undefined ratios. Material overstatement if lower bound > 1.10, approximately equivalent if interval inside [0.90,1.10], otherwise inconclusive. No joint claim across tests.

Secondary event differences (failure zero, ROPE +/-0.05), CAPGD minus extended, numeric minus frozen and frozen minus CAPGD, RS+repair minus CAPGD, binding of numeric proposals, unchanged noise, corrected D differences and original hierarchical pooling across datasets. Report counts, clean performance, selection limits and comparisons to exploratory A2. Archived features only. Defenses require a separate validation freeze and remaining budget.
