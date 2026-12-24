# Data availability

## What the release contains

[SHA256SUMS](SHA256SUMS) is the exact inventory of the public ZIP, excluding the manifest itself. Each entry is a SHA-256 digest of the file with CRLF converted to LF. The ZIP stores those LF bytes. It contains the following material.

| Location | Public content |
|---|---|
| Root, `scripts/`, `src/`, `tests/` | Selected protocols, amendments, reports, software, tests, environment pins, licence and citation metadata |
| `results/a4/` including `unsw/` | Aggregate, split, family and arm summaries, inference, audit counts, validation summaries, access logs, freeze digests, registered amendment, figure and table inputs, evidence index and verification report |
| `results/a3/` | Aggregate replication, defense and P1 comparisons, split summaries, settings, access and freeze records |
| `results/a2/`, `results/build1/` | Earlier design, validation, timing, support and aggregate results for context |
| `results/summary/` | Historical checks, input hashes and aggregate summaries used by legacy tests |

Freeze records identify local artifacts by path and digest. They supply no underlying observations. Split keys are experiment seeds. The two rows in `central_replay.csv` count validation checks, arm checks and matched arrays by dataset and split. No check ordinals are included. The evidence index uses CSV record positions in aggregate tables.

## Separate local candidate — pending author approval

Only the review ZIP bearing PENDING_AUTHOR_APPROVAL.md adds results/a4/public_case_outcomes.csv (113,574 rows). Do not distribute it. Approval and confirmation of applicable UQ terms are outstanding. The aggregate ZIP excludes both files. The manifest in each ZIP describes that ZIP alone.

The CSV contains dataset, split key, random two-letter case and pair labels scoped to that dataset and split, arm, budget, radius, mean D (11 significant digits), top-five set change, returned and violation flags. P, N, F, C, E and R denote PGD, numeric PGD, numeric with frozen blocks, CAPGD, extended CAPGD and RS+repair. Missing returns have blank D and zero event and violation. Parse labels as text including NA. Central 320/0.10 includes all six arms for keys 66–80. The eight other cells use the first 100 cases for keys 66–70 and omit E. Those same surrogate labels identify the central grid subset without duplicate records.

Independent random permutations replace case and pair IDs within splits. No lookup, source order, hash IDs or permutation seeds are retained. Rare groups and outcome patterns could still permit linkage with auxiliary information. This is pseudonymized research output. No guarantee of anonymity is made. The file cannot support cross-split cluster linkage. Run python scripts/reproduce_from_outcomes.py in the review extraction for the six primary estimates and paired two-level intervals (10,000 draws, seed 41). Permutation changes finite bootstrap weights by pair, so interval endpoints can differ slightly.

## What stays local

Outside the explicit review-only exception above, no raw or sampled flow data, archives, packet captures, addresses, endpoint lists, source IDs, split membership, transforms, model weights, prediction arrays, attribution vectors, candidate paths, individual outcomes, case-level distances, row-level JSON, NPZ or Parquet files are included. This also excludes caches, private logs, credentials, signed URLs, notebooks outside the inventory, working notes and Git history.

**The development checkout is not the distribution.** Older tracked material includes `results/raw/`, `results/repair3/` (including vectors and row logs), `results/a2/boundary.json` and the case-level `results/a3/p1_acceptance.csv`. Ignore rules do not hide tracked files or previous revisions. Keep that repository private and use the [allowlisted export](RELEASE_CHECKLIST.md). Do not publish a generic archive of the tree or a branch sharing its history.

## UQ NetFlow v3 inputs

Download independently from the University of Queensland. The [scout manifest](DATA_SCOUT.md) records archive and sample hashes, member names and counts. [Download and processing instructions](FULL_PIPELINE.md#download-and-verify-the-inputs) use the local keys below. Each licence title and access type was checked against the corresponding UQ Research Data Manager `file-details` record.

| Key | Dataset and publisher record | Published licence | Access |
|---|---|---|---|
| 0 | [NF-UNSW-NB15-v3](https://rdm.uq.edu.au/files/abd2f5d8-e268-4ff0-84fb-f2f7b3ca3e8f) · [metadata](https://api.rdm.uq.edu.au/datasets/abd2f5d8-e268-4ff0-84fb-f2f7b3ca3e8f/file-details) | Permitted Re-Use with Commercial Use Restriction | OPEN |
| 1 | [NF-ToN-IoT-v3](https://rdm.uq.edu.au/files/343e2e8c-6e6e-4a0c-813d-a46acea1b7f4) · [metadata](https://api.rdm.uq.edu.au/datasets/343e2e8c-6e6e-4a0c-813d-a46acea1b7f4/file-details) | Permitted Re-Use with Commercial Use Restriction | OPEN |
| 3 | [NF-CICIDS2018-v3](https://rdm.uq.edu.au/files/4ac221b1-6bd6-42b1-bdf7-03f4fc7efb22) · [metadata](https://api.rdm.uq.edu.au/datasets/4ac221b1-6bd6-42b1-bdf7-03f4fc7efb22/file-details) | Permitted Re-Use with Commercial Use Restriction | OPEN |

The [UQ portal](https://staff.itee.uq.edu.au/marius/NIDS_datasets/) calls key 3 NF-CSE-CIC-IDS2018-v3. UQ requests citation of Luay et al., [Temporal Analysis of NetFlow Datasets for Network Intrusion Detection Systems](https://arxiv.org/abs/2503.04404) (2025).

**Detailed terms unconfirmed for all three.** The [conditions linked by UQ](https://guides.library.uq.edu.au/deposit_your_data/terms_and_conditions) returned HTTP 404 during release preparation. Commercial use is restricted. Confirm applicable permissions with UQ before commercial use or redistribution. Open download access alone grants no assurance about either. The [MIT licence](LICENSE) covers project code and accompanying software documentation. It grants no rights in third-party data.

## Historical inputs outside A4

- The cleaned UNSW-NB15 Parquet files are identified by [local hashes](results/summary/inputs.json). The [Kaggle listing](https://www.kaggle.com/datasets/dhoogla/unswnb15) currently identifies [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (attribution, noncommercial use and share-alike for adaptations). **Unconfirmed for the exact historical files.** Their original download and derivative version cannot be established from the hashes alone.
- For [DistriNet's improved CICIDS2017](https://intrusion-detection.distrinet-research.be/CNS2022/Dataset_Download.html), **licence and redistribution terms unconfirmed**. Consult the provider. This is a different source from UQ key 3.

## Reproducibility boundary

The aggregate public files support point-estimate recomputation and reporting from archived aggregates. They do not support independent checks of raw exclusions, individual outcomes, pairing, trajectory validity, refitting or resampling without new downloads and computation. A fresh run creates new receipts. Historical A2/P1 case replay and legacy row-dependent tests require the corresponding private artifacts. No remote store for private traces is supplied.
