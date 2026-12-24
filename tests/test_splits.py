"""Unit tests for split disjointness and conflict-free deduplication."""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from xai_attacklab.config import SUMMARY_DIR
from xai_attacklab.data_loader import _fit_transform_split

ROOT = Path(__file__).resolve().parents[1]


def test_split_checks_json_zero_overlap() -> None:
    """Recorded split_checks.json must report zero raw and float32 overlap."""
    checks = json.loads((SUMMARY_DIR / "split_checks.json").read_text(encoding="utf-8"))
    assert checks["raw_duplicate_vectors"] == 0
    for seed in ("42", "101"):
        assert seed in checks
        assert all(v == 0 for v in checks[seed].values()), f"Seed {seed}: {checks[seed]}"


def test_primary_split_deduplicates_float32_collisions() -> None:
    """Synthetic rows that collide after float32 rounding must not leak across folds."""
    rng = np.random.default_rng(7)
    base = rng.normal(size=(60, 4))
    # Inject near-identical values that collapse to the same float32 representation
    x = base.copy()
    x[1] = x[0] + 1e-12
    x[2] = x[0] + 2e-12
    y = np.array([0, 1] * 30, dtype=int)
    train_df = pd.DataFrame(x, columns=[f"f{i}" for i in range(4)])
    train_df["label"] = y
    train_df["attack_cat"] = np.where(y == 1, "Generic", "Normal")

    test_df = train_df.iloc[:20].copy().reset_index(drop=True)
    # Add genuinely new test rows
    new_x = rng.normal(loc=5.0, size=(20, 4))
    new_y = np.array([0, 1] * 10, dtype=int)
    new_df = pd.DataFrame(new_x, columns=[f"f{i}" for i in range(4)])
    new_df["label"] = new_y
    new_df["attack_cat"] = np.where(new_y == 1, "Generic", "Normal")
    test_combined = pd.concat([test_df, new_df], ignore_index=True)

    bundle = _fit_transform_split(
        train_df, test_combined, split_id="primary_test", seed=42, val_fraction=0.2
    )
    sets = {}
    for part in ("train", "val", "test"):
        arr = getattr(bundle, f"X_{part}_std").astype(np.float32, copy=True)
        arr[arr == 0] = 0
        sets[part] = set(map(bytes, arr))
    for a, b in combinations(("train", "val", "test"), 2):
        assert len(sets[a] & sets[b]) == 0, f"Overlap between {a} and {b}"
