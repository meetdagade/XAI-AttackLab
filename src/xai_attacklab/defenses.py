"""Defense engine: explanation ensemble aggregation, threshold manipulation monitor,
feature-validity sanitization, and robust noise-augmented training helpers.
"""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, roc_curve

from .constraints import FlowConstraintProjector
from .metrics import attribution_distances, normalize_abs_l1, normalize_l1


def ensemble_attribution(
    attributions: Mapping[str, np.ndarray],
    mode: str = "signed_mean",
    weights: Optional[Mapping[str, float]] = None,
) -> np.ndarray:
    """Aggregate multiple normalized explanations (e.g., SHAP + LIME + IG).

    Modes:
    - `signed_mean`: weighted average of signed L1-normalized attributions
    - `abs_mean`: weighted average of unsigned magnitude L1-normalized attributions
    - `rank_borda`: weighted average of normalized magnitude ranks in [0, 1]
    """
    keys = list(attributions.keys())
    if not keys:
        raise ValueError("attributions mapping must be non-empty.")
    if weights is None:
        w = np.ones(len(keys), dtype=float) / len(keys)
    else:
        w = np.array([float(weights.get(k, 1.0)) for k in keys], dtype=float)
        w = w / (np.sum(w) + 1e-12)

    vecs = []
    for k in keys:
        a = np.asarray(attributions[k], dtype=float).ravel()
        if mode == "signed_mean":
            vecs.append(normalize_l1(a))
        elif mode == "abs_mean":
            vecs.append(normalize_abs_l1(a))
        elif mode == "rank_borda":
            order = np.argsort(np.abs(a), kind="mergesort")
            ranks = np.empty_like(a)
            ranks[order] = np.linspace(0.0, 1.0, len(a))
            vecs.append(ranks)
        else:
            raise ValueError(f"Unknown ensemble mode: {mode}")
    return np.sum(np.vstack(vecs) * w[:, None], axis=0)


class ConsistencyMonitor:
    """Threshold-based explanation manipulation monitor: flags if D(E(x), E(x')) > tau.

    Calibrates `tau` strictly on benign neighborhood pairs (no test-set leakage!)
    to achieve a target false-positive rate (e.g., 5% FPR) or Youden's J optimum.
    """

    def __init__(self, metric_key: str = "l1_norm", target_fpr: float = 0.05):
        self.metric_key = metric_key
        self.target_fpr = float(target_fpr)
        self.tau: float = 0.0
        self.calibration_stats: Dict[str, float] = {}

    def calibrate(self, benign_scores: Sequence[float]) -> float:
        """Set threshold tau at the (1 - target_fpr) quantile of benign distances."""
        arr = np.asarray(benign_scores, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            raise ValueError("Cannot calibrate monitor on empty benign score array.")
        q = float(np.clip(1.0 - self.target_fpr, 0.0, 1.0))
        self.tau = float(np.quantile(arr, q))
        self.calibration_stats = {
            "n_benign": int(arr.size),
            "benign_mean": float(np.mean(arr)),
            "benign_std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
            "benign_p95": float(np.quantile(arr, 0.95)),
            "benign_p99": float(np.quantile(arr, 0.99)),
            "tau": self.tau,
            "target_fpr": self.target_fpr,
        }
        return self.tau

    def evaluate(
        self,
        benign_scores_test: Sequence[float],
        attack_scores_test: Sequence[float],
    ) -> Dict[str, object]:
        """Evaluate calibrated monitor on held-out benign vs manipulated explanation pairs."""
        b = np.asarray(benign_scores_test, dtype=float)
        a = np.asarray(attack_scores_test, dtype=float)
        b = b[np.isfinite(b)]
        a = a[np.isfinite(a)]

        y_true = np.concatenate([np.zeros(b.size, dtype=int), np.ones(a.size, dtype=int)])
        scores = np.concatenate([b, a])
        preds = (scores > self.tau).astype(int)

        tpr = float(np.mean(a > self.tau)) if a.size else float("nan")
        fpr = float(np.mean(b > self.tau)) if b.size else float("nan")
        auc = float(roc_auc_score(y_true, scores)) if len(np.unique(y_true)) > 1 else float("nan")
        prec = float(precision_score(y_true, preds, zero_division=0))
        rec = float(recall_score(y_true, preds, zero_division=0))
        f1 = float(f1_score(y_true, preds, zero_division=0))

        # ROC curve summary for plotting
        if len(np.unique(y_true)) > 1:
            fpr_curve, tpr_curve, thr_curve = roc_curve(y_true, scores)
            youden_idx = int(np.argmax(tpr_curve - fpr_curve))
            youden_tau = float(thr_curve[youden_idx])
            youden_tpr = float(tpr_curve[youden_idx])
            youden_fpr = float(fpr_curve[youden_idx])
        else:
            youden_tau = youden_tpr = youden_fpr = float("nan")

        return {
            "tau": self.tau,
            "target_fpr": self.target_fpr,
            "n_benign": int(b.size),
            "n_attack": int(a.size),
            "roc_auc": auc,
            "TPR": tpr,
            "FPR": fpr,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "youden_tau": youden_tau,
            "youden_TPR": youden_tpr,
            "youden_FPR": youden_fpr,
        }


def compute_neighborhood_dispersion(
    explain_fn,
    x: np.ndarray,
    a_base: np.ndarray,
    projector: FlowConstraintProjector,
    eps_probe: float = 0.03,
    n_probes: int = 3,
    seed: int = 42,
    metric_key: str = "l1_norm",
) -> float:
    """Self-consistency score for detecting off-manifold / unstable explanations.

    Measures mean distance between E(x) and E(Pi(x + small_noise)). Useful for
    single-sample runtime monitoring when the clean reference x is unavailable!
    """
    rng = np.random.default_rng(seed)
    dists = []
    mutable = np.array(projector.mutable_indices, dtype=int)
    for k in range(n_probes):
        xp = np.asarray(x, dtype=np.float32).copy()
        if mutable.size > 0:
            xp[mutable] += rng.uniform(-eps_probe, eps_probe, size=mutable.size).astype(np.float32)
            xp = projector.project_std(x, xp, eps_probe)
        ap = explain_fn(xp, seed_offset=k + 100)
        d = attribution_distances(a_base, ap)
        dists.append(d[metric_key])
    return float(np.mean(dists)) if dists else 0.0


def feature_validity_filter(
    projector: FlowConstraintProjector,
    X_orig_std: np.ndarray,
    X_cand_std: np.ndarray,
) -> Dict[str, object]:
    """Screen candidate inputs for network-flow domain violations (sanitization defense)."""
    flagged = 0
    violation_counts: Dict[str, int] = {}
    for i in range(len(X_cand_std)):
        valid, viols = projector.validate_std(X_orig_std[i], X_cand_std[i])
        if not valid:
            flagged += 1
            for v in viols:
                key = v.split(":", 1)[0]
                violation_counts[key] = violation_counts.get(key, 0) + 1
    n = max(len(X_cand_std), 1)
    return {
        "n_total": int(len(X_cand_std)),
        "n_flagged": int(flagged),
        "flag_rate": float(flagged / n),
        "violation_types": violation_counts,
    }
