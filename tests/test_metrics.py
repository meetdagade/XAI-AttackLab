"""Unit tests verifying metric formulas, bounds, normalization, and statistical helpers."""

import numpy as np
import pytest

from xai_attacklab.metrics import (
    attribution_distances,
    compute_composite_metrics,
    normalize_l1,
    proxy_adi_record,
)
from xai_attacklab.statistics import (
    bootstrap_ci,
    cliffs_delta,
    friedman_with_posthoc,
    holm_bonferroni,
    wilcoxon_paired_test,
)


def test_normalize_l1_zero_and_unit():
    z = np.zeros(5)
    assert np.allclose(normalize_l1(z), 0.0)
    a = np.array([2.0, -2.0, 4.0])
    na = normalize_l1(a)
    assert np.isclose(np.sum(np.abs(na)), 1.0)
    assert np.allclose(na, [0.25, -0.25, 0.5])


def test_attribution_distances_identity_and_opposite():
    a = np.array([1.0, 2.0, -3.0, 0.5, 0.0])
    d_same = attribution_distances(a, a)
    assert np.isclose(d_same["l1_norm"], 0.0)
    assert np.isclose(d_same["cos_dist"], 0.0)
    assert np.isclose(d_same["spearman_rho"], 1.0)
    assert np.isclose(d_same["rank_dist"], 0.0)
    assert np.isclose(d_same["topk_overlap_5"], 1.0)

    d_opp = attribution_distances(a, -a)
    assert np.isclose(d_opp["l1_norm"], 1.0)
    assert np.isclose(d_opp["cos_dist"], 1.0)
    assert np.isclose(d_opp["spearman_rho"], 1.0)  # magnitudes unchanged


def test_composite_ped_identity():
    records = [
        {"l1_norm": 0.4, "cos_dist": 0.2, "rank_dist": 0.3, "spearman_rho": 0.4, "pred_preserved": 1.0, "domain_valid": 1.0},
        {"l1_norm": 0.6, "cos_dist": 0.4, "rank_dist": 0.5, "spearman_rho": 0.0, "pred_preserved": 0.0, "domain_valid": 1.0},
    ]
    res = compute_composite_metrics(records)
    assert np.isclose(res["AMI"], 0.5)
    assert np.isclose(res["ESS"], 0.5)
    assert np.isclose(res["PPR"], 0.5)
    assert np.isclose(res["PED"], 0.20)
    assert np.isclose(res["FRC"], 0.2)


def test_proxy_adi_flip():
    tmap = ["volumetric_rate", "payload_bytes", "network_ttl_loss"]
    a1 = np.array([10.0, 1.0, 0.5])
    a2 = np.array([0.5, 10.0, 1.0])
    rec = proxy_adi_record(a1, a2, tmap, top_k=1)
    assert rec["triage_flipped"] == 1.0
    assert rec["top1_flipped"] == 1.0


def test_stats_helpers():
    rng = np.random.default_rng(0)
    a = rng.normal(1.0, 0.2, size=40)
    b = rng.normal(0.5, 0.2, size=40)
    c = rng.normal(0.0, 0.2, size=40)

    ci = bootstrap_ci(a, n_resamples=500, seed=0)
    assert ci["ci_low"] <= ci["estimate"] <= ci["ci_high"]
    assert cliffs_delta(a, c) > 0.8

    w = wilcoxon_paired_test(a, b)
    assert w["p_value"] < 0.001

    adj = holm_bonferroni([0.01, 0.04, 0.20])
    assert np.allclose(adj, [0.03, 0.08, 0.20])

    fr = friedman_with_posthoc({"a": a, "b": b, "c": c})
    assert fr["p_value"] < 0.001
    assert len(fr["pairwise"]) == 3
