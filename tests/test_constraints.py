"""Unit tests verifying network-flow feasibility projection and constraint checking."""

import numpy as np

from xai_attacklab.constraints import FlowConstraintProjector


def _make_dummy_projector():
    names = ["dur", "spkts", "dpkts", "sbytes", "dbytes", "sttl", "sloss", "smean", "rate", "proto_tcp", "is_ftp_login"]
    n = len(names)
    return FlowConstraintProjector(
        feature_names=names,
        feature_index={k: i for i, k in enumerate(names)},
        numeric_indices=list(range(9)) + [10],
        categorical_indices=[9],
        scaler_mean=np.zeros(n),
        scaler_scale=np.ones(n),
        numeric_raw_dtypes={0: "float", 1: "int", 2: "int", 3: "int", 4: "int", 5: "int", 6: "int", 7: "int", 8: "float", 10: "binary"},
        numeric_raw_mins=np.zeros(n),
        numeric_raw_maxs=np.array([60.0, 1000.0, 1000.0, 1e6, 1e6, 255.0, 1000.0, 1500.0, 1e5, 1.0, 1.0]),
        mutable_indices=[0, 1, 2, 3, 4, 5, 6],
        immutable_indices={9, 10},
    )


def test_projector_enforces_domain_constraints():
    proj = _make_dummy_projector()
    x0 = np.array([2.0, 10.0, 8.0, 500.0, 400.0, 64.0, 1.0, 50.0, 8.5, 1.0, 0.0], dtype=np.float32)
    # Candidate violates: negative dur, non-integer spkts, sloss > spkts, sttl > 255, flips proto_tcp & is_ftp_login
    cand = np.array([-5.0, 12.7, 9.2, 600.0, 450.0, 300.0, 25.0, 999.0, 99999.0, 0.0, 1.0], dtype=np.float32)
    out = proj.project_std(x0, cand, eps=50.0)
    valid, viols = proj.validate_std(x0, out)
    assert valid, f"Unexpected violations: {viols}"
    assert out[9] == 1.0  # proto_tcp preserved
    assert out[10] == 0.0  # is_ftp_login preserved
    assert out[0] >= 0.0  # non-negative dur
    assert out[5] <= 255.0  # TTL bound
    assert out[6] <= out[1]  # sloss <= spkts
    # smean recomputed consistently
    assert np.isclose(out[7], round(out[3] / max(out[1], 1.0)))


def test_validator_catches_unconstrained_violation():
    proj = _make_dummy_projector()
    x0 = np.array([2.0, 10.0, 8.0, 500.0, 400.0, 64.0, 1.0, 50.0, 8.5, 1.0, 0.0], dtype=np.float32)
    bad = x0.copy()
    bad[5] = 400.0  # invalid TTL
    bad[6] = 50.0   # sloss > spkts
    valid, viols = proj.validate_std(x0, bad)
    assert not valid
    assert any("hard_bound:sttl" in v for v in viols)
    assert any("loss_gt_pkts:sloss" in v for v in viols)


def test_full_budget_after_storage_cast():
    projector = _make_dummy_projector()
    rng = np.random.default_rng(42)
    moved = 0
    for eps in (0, 0.05, 0.10, 0.25, 0.50, 1.0):
        for _ in range(2000):
            duration = rng.uniform(1, 20)
            x = np.array([duration, 10, 8, 500, 400, 64, 1, 50,
                          17 / duration, 1, 0], dtype=np.float32)
            proposal = x + rng.normal(size=x.size) * 2
            final = projector.project_std(x, proposal, eps)
            norm = np.max(np.abs(final.astype(np.float64) - x))
            assert norm <= eps
            moved += norm > 0
    assert moved > 100
