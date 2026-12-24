"""Explanation manipulation, stability, faithfulness, transferability, ADI, and PED metrics.

All normalization constants are fixed a priori (see PROTOCOL.md Section 5):
- Signed L1-normalized attribution: a_hat = a / (||a||_1 + eps)
- Unsigned L1-normalized attribution: |a|_hat = |a| / (|||a|||_1 + eps)
- Normalized L1 distance (total-variation style): d_l1_norm(a, a') = 0.5 * ||a_hat - a'_hat||_1 in [0, 1]
- Cosine distance: d_cos(a, a') = (1 - cos(a, a')) / 2 in [0, 1]
- Rank distance: d_rank(a, a') = (1 - spearman(|a|, |a'|)) / 2 in [0, 1]
"""

from __future__ import annotations

from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

from .config import TRIAGE_CATEGORY_KEYWORDS

EPS_NORM = 1e-12


def normalize_l1(attr: np.ndarray) -> np.ndarray:
    """Signed L1 normalization for 1D attribution vector."""
    a = np.asarray(attr, dtype=float).ravel()
    denom = float(np.sum(np.abs(a)))
    if denom < EPS_NORM:
        return np.zeros_like(a)
    return a / denom


def normalize_abs_l1(attr: np.ndarray) -> np.ndarray:
    """Unsigned (magnitude) L1 normalization producing a probability simplex vector."""
    a = np.abs(np.asarray(attr, dtype=float).ravel())
    denom = float(np.sum(a))
    if denom < EPS_NORM:
        return np.zeros_like(a)
    return a / denom


def attribution_distances(a: np.ndarray, b: np.ndarray, top_ks: Sequence[int] = (5, 10)) -> Dict[str, float]:
    """Compute full suite of explanation distances between two attribution vectors."""
    va = np.asarray(a, dtype=float).ravel()
    vb = np.asarray(b, dtype=float).ravel()
    diff = va - vb

    l1_raw = float(np.sum(np.abs(diff)))
    l2_raw = float(np.linalg.norm(diff))

    na = normalize_l1(va)
    nb = normalize_l1(vb)
    # 0.5 * ||na - nb||_1 is strictly in [0, 1]
    l1_norm = float(np.clip(0.5 * np.sum(np.abs(na - nb)), 0.0, 1.0))

    # Unsigned magnitude total variation distance
    ua = normalize_abs_l1(va)
    ub = normalize_abs_l1(vb)
    abs_tv = float(np.clip(0.5 * np.sum(np.abs(ua - ub)), 0.0, 1.0))

    # Cosine similarity & normalized distance [0, 1]
    norm_a = float(np.linalg.norm(va))
    norm_b = float(np.linalg.norm(vb))
    if norm_a < EPS_NORM and norm_b < EPS_NORM:
        cos_sim = 1.0
    elif norm_a < EPS_NORM or norm_b < EPS_NORM:
        cos_sim = 0.0
    else:
        cos_sim = float(np.clip(np.dot(va, vb) / (norm_a * norm_b), -1.0, 1.0))
    cos_dist = float(np.clip((1.0 - cos_sim) / 2.0, 0.0, 1.0))

    # Spearman rank correlation on |attribution|
    aa = np.abs(va)
    ab = np.abs(vb)
    if np.std(aa) < EPS_NORM and np.std(ab) < EPS_NORM:
        spearman_rho = 1.0
    elif np.std(aa) < EPS_NORM or np.std(ab) < EPS_NORM:
        spearman_rho = 0.0
    else:
        rho, _ = stats.spearmanr(aa, ab)
        spearman_rho = 0.0 if not np.isfinite(rho) else float(rho)
    rank_dist = float(np.clip((1.0 - spearman_rho) / 2.0, 0.0, 1.0))

    # Top-k overlap (intersection / k) and Jaccard
    order_a = np.argsort(-aa, kind="mergesort")
    order_b = np.argsort(-ab, kind="mergesort")
    out: Dict[str, float] = {
        "l1_raw": l1_raw,
        "l2_raw": l2_raw,
        "l1_norm": l1_norm,
        "abs_tv": abs_tv,
        "cos_sim": cos_sim,
        "cos_dist": cos_dist,
        "spearman_rho": spearman_rho,
        "rank_dist": rank_dist,
    }
    d = va.size
    for k in top_ks:
        kk = min(k, d)
        sa = set(order_a[:kk].tolist())
        sb = set(order_b[:kk].tolist())
        inter = len(sa & sb)
        union = len(sa | sb)
        out[f"topk_overlap_{k}"] = float(inter / kk) if kk > 0 else 1.0
        out[f"topk_jaccard_{k}"] = float(inter / union) if union > 0 else 1.0
    return out


def compute_composite_metrics(records: Sequence[Mapping[str, float]]) -> Dict[str, float]:
    """Aggregate per-sample records into ESS, AMI, PPR, FRC, and PED = mean(preserved * drift).

    Expects each record to contain keys: l1_norm, cos_dist, rank_dist, spearman_rho,
    pred_preserved (0/1), domain_valid (0/1), and optionally topk_overlap_5/10.
    """
    if not records:
        return {
            "n": 0,
            "ESS": float("nan"),
            "AMI": float("nan"),
            "AMI_cos": float("nan"),
            "AMI_rank": float("nan"),
            "PPR": float("nan"),
            "FRC": float("nan"),
            "PED": float("nan"),
            "PED_cos": float("nan"),
            "PED_rank": float("nan"),
            "domain_valid_rate": float("nan"),
        }
    l1_norm = np.array([r["l1_norm"] for r in records], dtype=float)
    cos_dist = np.array([r["cos_dist"] for r in records], dtype=float)
    rank_dist = np.array([r["rank_dist"] for r in records], dtype=float)
    spearman = np.array([r["spearman_rho"] for r in records], dtype=float)
    ppr_arr = np.array([r["pred_preserved"] for r in records], dtype=float)
    valid_arr = np.array([r.get("domain_valid", 1.0) for r in records], dtype=float)

    ami = float(np.mean(l1_norm))
    ami_cos = float(np.mean(cos_dist))
    ami_rank = float(np.mean(rank_dist))
    ppr = float(np.mean(ppr_arr))
    ess = float(1.0 - ami)
    frc = float(np.mean(spearman))
    ped = float(np.mean(ppr_arr * l1_norm))
    ped_cos = float(np.mean(ppr_arr * cos_dist))
    ped_rank = float(np.mean(ppr_arr * rank_dist))

    out = {
        "n": len(records),
        "ESS": ess,
        "AMI": ami,
        "AMI_cos": ami_cos,
        "AMI_rank": ami_rank,
        "PPR": ppr,
        "FRC": frc,
        "PED": ped,
        "PED_cos": ped_cos,
        "PED_rank": ped_rank,
        "domain_valid_rate": float(np.mean(valid_arr)),
    }
    if "topk_overlap_5" in records[0]:
        out["topk_overlap_5"] = float(np.mean([r["topk_overlap_5"] for r in records]))
    if "topk_overlap_10" in records[0]:
        out["topk_overlap_10"] = float(np.mean([r["topk_overlap_10"] for r in records]))
    return out


def build_feature_triage_map(feature_names: Sequence[str]) -> List[str]:
    """Map each feature name into a SOC alert triage category for proxy ADI."""
    categories: List[str] = []
    for name in feature_names:
        low = name.lower()
        assigned = "other_flow"
        for cat, keywords in TRIAGE_CATEGORY_KEYWORDS.items():
            if any(low == kw or low.startswith(kw) or kw in low for kw in keywords):
                assigned = cat
                break
        categories.append(assigned)
    return categories


def assign_triage_category(
    attr: np.ndarray,
    feature_triage_map: Sequence[str],
    top_k: int = 5,
) -> str:
    """Assign dominant SOC alert triage category from top-k |attribution| mass."""
    aa = np.abs(np.asarray(attr, dtype=float).ravel())
    order = np.argsort(-aa, kind="mergesort")[: min(top_k, aa.size)]
    scores: Dict[str, float] = {}
    for idx in order:
        cat = feature_triage_map[idx]
        scores[cat] = scores.get(cat, 0.0) + float(aa[idx])
    if not scores:
        return "other_flow"
    return max(scores.items(), key=lambda kv: kv[1])[0]


def assign_top_feature_idx(attr: np.ndarray) -> int:
    """Return index of top-1 feature by absolute attribution magnitude."""
    return int(np.argmax(np.abs(np.asarray(attr, dtype=float).ravel())))


def proxy_adi_record(
    attr_orig: np.ndarray,
    attr_adv: np.ndarray,
    feature_triage_map: Sequence[str],
    top_k: int = 5,
) -> Dict[str, object]:
    """Compute proxy Analyst Decision Impact (ADI) for one alert pair."""
    cat_orig = assign_triage_category(attr_orig, feature_triage_map, top_k=top_k)
    cat_adv = assign_triage_category(attr_adv, feature_triage_map, top_k=top_k)
    top1_orig = assign_top_feature_idx(attr_orig)
    top1_adv = assign_top_feature_idx(attr_adv)
    return {
        "triage_orig": cat_orig,
        "triage_adv": cat_adv,
        "triage_flipped": float(cat_orig != cat_adv),
        "top1_flipped": float(top1_orig != top1_adv),
    }


def make_masking_baseline(
    X_train: np.ndarray,
    strategy: str,
    seed: int = 42,
) -> np.ndarray:
    """Build feature baseline vector for faithfulness masking evaluation.

    Strategies address OOD-masking caveats noted in the proposal:
    - zero: zeros vector (in scaled space equals train mean if standardized)
    - mean: column means
    - median: column medians
    - marginal: single empirical marginal sample drawn independently per column
    """
    if strategy == "zero":
        return np.zeros(X_train.shape[1], dtype=float)
    if strategy == "mean":
        return np.mean(X_train, axis=0).astype(float)
    if strategy == "median":
        return np.median(X_train, axis=0).astype(float)
    if strategy == "marginal":
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, X_train.shape[0], size=X_train.shape[1])
        return X_train[idx, np.arange(X_train.shape[1])].astype(float)
    raise ValueError(f"Unknown masking strategy: {strategy}")


def compute_efs_deletion_insertion(
    predict_proba_fn: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    attr: np.ndarray,
    baseline: np.ndarray,
    target_class: int,
    steps: Sequence[float] = (0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0),
) -> Dict[str, float]:
    """Compute Explanation Faithfulness Score (EFS) via deletion & insertion AUC.

    - Deletion AUC (lower is more faithful): progressively mask top-attributed features to baseline.
    - Insertion AUC (higher is more faithful): progressively reveal top-attributed features from baseline.
    - EFS = (insertion_auc + (1 - deletion_auc)) / 2 in [0, 1] (higher is more faithful).
    - Also computes comprehensiveness (prob drop when masking top-5 features) and sufficiency.
    """
    xv = np.asarray(x, dtype=float).ravel()
    bv = np.asarray(baseline, dtype=float).ravel()
    d = xv.size
    order = np.argsort(-np.abs(np.asarray(attr, dtype=float).ravel()), kind="mergesort")

    del_batch = []
    ins_batch = []
    fracs = np.asarray(steps, dtype=float)
    for frac in fracs:
        k = int(round(frac * d))
        xd = xv.copy()
        xi = bv.copy()
        if k > 0:
            idx = order[:k]
            xd[idx] = bv[idx]
            xi[idx] = xv[idx]
        del_batch.append(xd)
        ins_batch.append(xi)

    # Add top-5 comprehensiveness and sufficiency samples at the end
    top5 = order[: min(5, d)]
    xc = xv.copy()
    xc[top5] = bv[top5]
    xs = bv.copy()
    xs[top5] = xv[top5]
    del_batch.append(xc)
    ins_batch.append(xs)

    all_x = np.vstack([del_batch, ins_batch])
    probs = predict_proba_fn(all_x)[:, target_class]
    m = len(fracs) + 1
    del_probs = probs[: len(fracs)]
    p_comp = float(probs[len(fracs)])
    ins_probs = probs[m : m + len(fracs)]
    p_suff = float(probs[m + len(fracs)])

    p_orig = float(del_probs[0]) if fracs[0] == 0.0 else float(predict_proba_fn(xv[None, :])[0, target_class])
    # Trapezoidal AUC over [0, 1] (NumPy 2.x removed np.trapz)
    trapz = np.trapezoid if hasattr(np, "trapezoid") else getattr(np, "trapz")
    del_auc = float(np.clip(trapz(del_probs, fracs), 0.0, 1.0))
    ins_auc = float(np.clip(trapz(ins_probs, fracs), 0.0, 1.0))
    efs = float(np.clip(0.5 * (ins_auc + (1.0 - del_auc)), 0.0, 1.0))
    comprehensiveness = float(p_orig - p_comp)
    sufficiency = float(p_orig - p_suff)

    return {
        "deletion_auc": del_auc,
        "insertion_auc": ins_auc,
        "EFS": efs,
        "comprehensiveness_top5": comprehensiveness,
        "sufficiency_top5": sufficiency,
    }


def quantus_style_sensitivity(
    explain_fn: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    a0: np.ndarray,
    noise_radius: float = 0.05,
    n_probes: int = 8,
    projector=None,
    seed: int = 42,
) -> Dict[str, float]:
    """Compute Quantus-style max-sensitivity, avg-sensitivity, and local Lipschitz estimate.

    Matches Yeh et al. (2019) / Alvarez-Melis & Jaakkola (2018) / Hedstrom et al. (2023)
    in tabular input space (works identically across RF, XGBoost, and MLP).
    """
    rng = np.random.default_rng(seed)
    xv = np.asarray(x, dtype=float).ravel()
    a0n = normalize_l1(a0)
    a0_norm = float(np.linalg.norm(a0n)) + EPS_NORM

    sens_list = []
    lip_list = []
    for _ in range(n_probes):
        noise = rng.uniform(-noise_radius, noise_radius, size=xv.shape)
        xp = xv + noise
        if projector is not None:
            xp = projector.project_std(xv, xp, noise_radius)
        dx = float(np.linalg.norm(xp.astype(float) - xv)) + EPS_NORM
        ap = explain_fn(xp)
        apn = normalize_l1(ap)
        da = float(np.linalg.norm(apn - a0n))
        sens_list.append(da / a0_norm)
        lip_list.append(da / dx)

    return {
        "max_sensitivity": float(np.max(sens_list)),
        "avg_sensitivity": float(np.mean(sens_list)),
        "local_lipschitz": float(np.max(lip_list)),
    }
