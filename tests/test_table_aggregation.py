"""Unit tests for summary cleanup, budget checks, and table aggregation."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from xai_attacklab.config import RAW_DIR, SUMMARY_DIR

LEGACY_REMOVED = [
    "baselines_summary.json",
    "defenses_summary.json",
    "defense_filter_summary.json",
    "metric_validation_summary.json",
    "spurious_summary.json",
    "tm2_summary.json",
    "transferability_summary.json",
]


def test_legacy_invalid_summaries_removed() -> None:
    """Invalid legacy summary JSONs (n=2 CI, pooled p-values, etc.) must be absent."""
    for name in LEGACY_REMOVED:
        assert not (SUMMARY_DIR / name).exists(), f"Legacy summary still present: {name}"


def test_no_bootstrap_columns_in_paired_ablation() -> None:
    """paired_ablation.csv must report descriptive per-seed means without bootstrap CIs."""
    df = pd.read_csv(SUMMARY_DIR / "paired_ablation.csv")
    assert set(df.columns) == {"seed", "mean_tm1a", "mean_tm1b", "difference"}
    assert len(df) == 2
    assert set(df["seed"]) == {42, 101}
    for row in df.itertuples():
        assert abs((row.mean_tm1b - row.mean_tm1a) - row.difference) < 1e-12


def test_tm1_cells_aggregation_matches_raw() -> None:
    """tm1_cells.csv means must match direct aggregation over results/raw/tm1/*.csv."""
    if not (RAW_DIR / "tm1").exists():
        pytest.skip("Requires local historical TM1 case logs")
    logs = pd.concat(
        [pd.read_csv(p) for p in sorted((RAW_DIR / "tm1").glob("*.csv"))],
        ignore_index=True,
    )
    t = logs[logs.eps > 0].copy()
    t["arm"] = t["mode"].str[3]
    t["ped"] = t.l1_norm * t.pred_preserved
    t["moved"] = t.linf_std.gt(0)

    cells = pd.read_csv(SUMMARY_DIR / "tm1_cells.csv")
    key = ["arm", "seed", "model", "explainer", "eps"]
    recomputed = (
        t.groupby(key, as_index=False)[["l1_norm", "pred_preserved", "ped", "domain_valid", "moved", "linf_std"]]
        .mean()
        .sort_values(key)
        .reset_index(drop=True)
    )
    cells_sorted = cells.sort_values(key).reset_index(drop=True)
    assert len(cells_sorted) == len(recomputed)
    pd.testing.assert_frame_equal(cells_sorted, recomputed, check_exact=False, atol=1e-12)


def test_budget_checks_zero_violations() -> None:
    """Every logged arm in budget_checks.json must have zero violations."""
    bc = json.loads((SUMMARY_DIR / "budget_checks.json").read_text(encoding="utf-8"))
    assert len(bc) >= 8
    for arm, info in bc.items():
        assert info["violations"] == 0, f"{arm} has violations: {info}"
