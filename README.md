<div align="center">

# XAI-AttackLab

**How Much Do Feasibility Constraints Limit Explanation Manipulation in Network Intrusion Detection? A Decomposition on NetFlow v3**

[![License: MIT](https://img.shields.io/badge/License-MIT-0F766E.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-2563EB.svg)](pyproject.toml)
[![Reproducibility: Verified](https://img.shields.io/badge/Artifacts-SHA--256%20Verified-16A34A.svg)](SHA256SUMS)
[![Data: Public Benchmarks](https://img.shields.io/badge/Release-Aggregate--Only-64748B.svg)](DATA_AVAILABILITY.md)

*An offline, leakage-controlled measurement suite decomposing prediction-preserving explanation manipulation across UQ NetFlow v3, DistriNet CICIDS2017, and multi-scenario CTU-13 (Argus).*

</div>

---

## Why This Matters

An **unchanged intrusion-detection prediction does not guarantee an unchanged explanation**. When evaluating adversarial robustness of explainable ML-NIDS, ignoring domain feasibility rules dramatically overstates how much an attacker can shift feature attributions:

- **Integer rounding alone** overstates repair-aware CAPGD drift by **~24–25%** on strict confirmatory NetFlow v3 CIC-IDS2018 and ToN-IoT ($Q=320$, standardized $\epsilon=0.10$).
- **Unconstrained continuous PGD** overstates feasible CAPGD drift by **1.64–1.73×**.
- **Feasibility gaps are model- and budget-dependent:** on multi-scenario CTU-13 (A10), an MLP still clears the 1.10 materiality threshold ($1.1364$ / $1.2331$), whereas **XGBoost + TreeSHAP (AP 0.9734) collapses near parity ($1.0059$ / $1.0084$)**.
- **Unseen-host calibration remains hard:** validation-quantile and Platt-scaled thresholds still miss nominal 1% and 5% FPR targets on unseen CTU-13 hosts.

<p align="center">
  <img src="assets/fig_a4_ratios.png" width="96%" alt="Overstatement ratios across five inference procedures on NetFlow v3">
  <br>
  <em>Fig. 1 — Overstatement ratios (<code>R_int = N/C</code>, <code>R_cont = P/C</code>) comparing two-level split-then-pair bootstrap against Fieller, split-t, split-only bootstrap, and conditional pair bootstrap (95% CIs).</em>
</p>

---

## Verified Headline Results

| Cohort | Status | Splits / Scope | `R_int = N/C` | `R_cont = P/C` | Key Finding |
|---|---|---|---:|---:|---|
| **A4 NF-CICIDS2018-v3** | Confirmatory | 15 refits, 545 pairs | **1.2469** `[1.1995, 1.3024]` | **1.6446** `[1.5547, 1.7530]` | Material (>1.10); AP `0.2961` |
| **A4 NF-ToN-IoT-v3** | Confirmatory | 15 refits, 337 pairs | **1.2403** `[1.2175, 1.2641]` | **1.7253** `[1.6678, 1.7808]` | Material (>1.10); AP `0.8696` |
| **A4 NF-UNSW-NB15-v3** | Exploratory | 15 refits, 40 reused pairs | `1.2258` `[1.2040, 1.2494]` | `1.8540` `[1.7967, 1.9174]` | Archive pair exhaustion (see [A4](AMENDMENT_A4.md)) |
| **A8 CTU-13 (Argus)** | Prospective | 15 pair-disjoint refits | **1.3289** `[1.2615, 1.4004]` | **1.4348** `[1.3614, 1.5177]` | Non-nProbe check; AP `0.9644` |
| **A9 CTU-13 (5% target)** | Prospective | 15 host-disjoint refits | **1.301** `[1.184, 1.442]` | **1.468** `[1.359, 1.604]` | IG vs. TreeSHAP flip `0.00%` vs `31.47%`; 1% withheld |
| **A10 CTU-13 MLP (5%)** | Prospective | 15 pooled multi-scenario | **1.1364** `[1.1049, 1.1730]` | **1.2331** `[1.1951, 1.2767]` | Clears 1.10; test FPR `11.76%` |
| **A10 CTU-13 XGB (5%)** | Prospective | 15 pooled multi-scenario | `1.0059` `[0.9868, 1.0210]` | `1.0084` `[0.9888, 1.0241]` | Near parity (AP `0.9734`); test FPR `15.71%` |

<p align="center">
  <img src="assets/fig_a10_multiscenario.png" width="96%" alt="Multi-scenario CTU-13 calibration and MLP vs XGBoost ratios">
  <br>
  <em>Fig. 2 — Multi-scenario CTU-13 (A10): (a) Platt + validation-quantile test FPR vs. nominal 1% and 5% targets; (b) MLP vs. XGBoost overstatement ratios displaying both nested 95% CIs and Fieller 95% sets.</em>
</p>

> **Honest Scope & Limitations:** All primary measurements operate on archived summary flow vectors — not live production networks, malicious packet crafting, or human SOC analyst studies. Follow-up benign Linux 6.12.122 kernel TCP loopback replay (`96/96` NFStream 6.5.4 flows exported cleanly; `144/144` stale-byte failures; `32/48` exact timing misses) validates offline accounting only.

---

## Quickstart — Reproduce Primary Results Offline

No raw dataset downloads, GPUs, or private traces required. Python 3.12 standard library only:

```bash
git clone https://github.com/meetdagade/XAI-AttackLab.git
cd XAI-AttackLab
python scripts/reproduce.py
```

This verifies [`SHA256SUMS`](SHA256SUMS), recomputes all six A4 headline ratios from [`results/a4/primary_arm_splits.csv`](results/a4/primary_arm_splits.csv), and compares them against the archived primary table.

### Deeper Verification (Locked Environment)

```bash
python scripts/reproduce.py --rebuild     # Regenerate & verify 54 CSVs, 2,747 rows, 40,322 values
python -m pytest -q tests                 # Run unit & invariant test suite
python scripts/a4_check_handoff.py        # Standalone evidence index verifier
```

See [`FULL_PIPELINE.md`](FULL_PIPELINE.md) for dataset download links, hardware budgets, fresh-fit commands, and environment pins (`requirements.lock.txt`).

---

## Repository Structure

```text
XAI-AttackLab/
├── assets/                   # README preview renders (from verified vector PDFs)
├── results/                  # Aggregate-only CSVs, JSON evidence indexes & SHA-256 receipts
├── scripts/                  # Reproduction, auditing, fetching & reporting utilities
├── src/xai_attacklab/        # Core attacks, constraints, explainers, models & statistics
├── tests/                    # Unit & invariance tests (splits, metrics, constraints, release)
├── AMENDMENT_A1..A4.md       # Dated pre-experiment protocol freezes & deviations
├── RESULTS_SUMMARY_A3..A4.md # Verified numeric summaries with confidence intervals
├── DATA_AVAILABILITY.md      # Licensing terms & strict aggregate-only release boundary
├── PITFALLS_AUDIT.md         # Self-audit against Arp et al. (USENIX Security 2022) P1–P10
├── SHA256SUMS                # Cryptographic integrity manifest for all release files
└── CITATION.cff              # Machine-readable citation metadata
```

> **Privacy & Data Hygiene:** This public repository contains **only** aggregate summaries, source code, tests, and documentation. Raw archives, IP addresses, model weights, per-case traces, and private development history are intentionally excluded. Source datasets remain subject to their respective providers' licensing terms ([`DATA_AVAILABILITY.md`](DATA_AVAILABILITY.md)).

---

## Authors

Symbiosis Institute of Technology, Pune — Pune, India

| # | Author | Department | Contact |
|---:|---|---|---|
| 1 | **Meet Dagade*** *(Corresponding)* | AI & Machine Learning | `meetdagade@gmail.com` |
| 2 | **Dharmit Shah** | Computer Science & Engineering | `dharmitshah2007@gmail.com` |
| 3 | **Pranil Shah** | AI & Machine Learning | `pranilshah08@gmail.com` |
| 4 | **Ansh Gajjar** | AI & Machine Learning | `anshpgajjar@gmail.com` |
| 5 | **Karan Dave** | Computer Science & Engineering | `karandave1210@gmail.com` |
| 6 | **Vatsal Postiwala** | Computer Science & Engineering | `vatsalposty01@gmail.com` |

---

## Citation

If you use this code or aggregate benchmark results, please cite the repository via [`CITATION.cff`](CITATION.cff) (and cite the underlying datasets separately as listed in [`DATA_AVAILABILITY.md`](DATA_AVAILABILITY.md)):

```bibtex
@software{dagade2026xaiattacklab,
  author  = {Dagade, Meet and Shah, Dharmit and Shah, Pranil and Gajjar, Ansh and Dave, Karan and Postiwala, Vatsal},
  title   = {XAI-AttackLab: Feasibility Constraints and Explanation Manipulation on NetFlow v3},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/meetdagade/XAI-AttackLab},
  license = {MIT}
}
```

## License

Code and documentation are released under the [MIT License](LICENSE). Third-party datasets (UQ NetFlow v3, DistriNet CICIDS2017, CTU-13) remain under their original providers' licenses.
