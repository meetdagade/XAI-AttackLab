# XAI-AttackLab

How much does the choice of feature constraints change measured explanation drift? This repository studies detected positives in archived UQ NetFlow v3 records. It compares continuous PGD and integer-projected PGD with CAPGD, a constrained reference. Measurements are in model feature space. They do not establish packet feasibility or operational impact.

## Reproduce the primary results offline

From the root of the extracted release or a clean checkout, run one command with Python 3.12 (standard library only).

```sh
python scripts/reproduce.py
```

The command checks [SHA256SUMS](SHA256SUMS), recomputes the six A4 point estimates from [per-split arm means](results/a4/primary_arm_splits.csv), and compares them with the archived primary table. It needs no downloads, fitted models or local traces. Each ratio divides the equally weighted mean of 15 split means by the corresponding CAPGD mean. The split means already incorporate averaging within cases and endpoint pairs.

| Dataset | Numeric / CAPGD | Continuous / CAPGD | A4 status |
|---|---:|---:|---|
| CIC | 1.2469 | 1.6446 | Confirmatory |
| ToN | 1.2403 | 1.7253 | Confirmatory |
| UNSW | 1.2258 | 1.8540 | Exploratory |

Every positive UNSW endpoint pair occurred in earlier pools. The [amendment](AMENDMENT_A4.md) explains the exception. Only the four CIC and ToN primary ratios are new confirmatory comparisons. See the [results and intervals](RESULTS_SUMMARY_A4.md), [evidence guide](results/a4/README.md) and [limitations](PITFALLS_AUDIT.md).

## Rebuild the report and check the evidence

With the [locked environment](FULL_PIPELINE.md#environment) active, run the following command.

```sh
python scripts/reproduce.py --rebuild
```

This also regenerates five figure-input CSVs, nine table CSVs, the [evidence index](results/a4/paper_facts.json), its verification table and the Markdown summary in a temporary directory. It checks all 17 against the archive. The checker validates 54 CSV sources, 2,747 indexed rows and 40,322 numeric values. Confidence limits come from archived inference tables. The separate local outcomes candidate is pending author approval. See DATA_AVAILABILITY.md for the bootstrap command and limitations. Keep the candidate private.

Run `python -m pytest -q tests` for the suite or `python scripts/a4_check_handoff.py` for the standalone checker. The latter refreshes `results/a4/fact_checks.csv`. Keep assertions enabled. The [full pipeline](FULL_PIPELINE.md) covers downloads, prerequisites, hardware, runtimes, fresh fits, scoring and inference.

## Release and citation

- [Data availability and licences](DATA_AVAILABILITY.md) identifies the three sources and the exact release boundary. The [MIT licence](LICENSE) applies to the code. Cite the software using [CITATION.cff](CITATION.cff) and the datasets separately.
- [Release checklist](RELEASE_CHECKLIST.md) describes how to build and test a history-free ZIP. **Keep the development repository private.** Its history and tracked legacy files contain per-case outputs. Publish only the reviewed export.
- A2 and A3 supply historical comparisons. Earlier UNSW Parquet experiments and legacy controllers are outside the A4 reproduction path.
