"""Statistical testing utilities: bootstrap CIs, Wilcoxon, Friedman, Holm, effect sizes, MixedLM."""

from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats


def bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
    stat_fn=np.mean,
) -> Dict[str, float]:
    """Compute point estimate and percentile bootstrap confidence interval."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return {"estimate": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "std": float("nan"), "n": 0}
    estimate = float(stat_fn(arr))
    if arr.size == 1:
        return {"estimate": estimate, "ci_low": estimate, "ci_high": estimate, "std": 0.0, "n": 1}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    boot = np.apply_along_axis(stat_fn, 1, arr[idx])
    low = float(np.percentile(boot, 100.0 * (alpha / 2.0)))
    high = float(np.percentile(boot, 100.0 * (1.0 - alpha / 2.0)))
    return {
        "estimate": estimate,
        "ci_low": low,
        "ci_high": high,
        "std": float(np.std(arr, ddof=1)),
        "median": float(np.median(arr)),
        "iqr": float(np.percentile(arr, 75) - np.percentile(arr, 25)),
        "n": int(arr.size),
    }


def paired_bootstrap_diff_ci(
    a: Sequence[float],
    b: Sequence[float],
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, float]:
    """Bootstrap CI for paired mean difference (a - b)."""
    xa = np.asarray(a, dtype=float)
    xb = np.asarray(b, dtype=float)
    mask = np.isfinite(xa) & np.isfinite(xb)
    diff = xa[mask] - xb[mask]
    return bootstrap_ci(diff, n_resamples=n_resamples, alpha=alpha, seed=seed, stat_fn=np.mean)


def cliffs_delta(x: Sequence[float], y: Sequence[float]) -> float:
    """Non-parametric Cliff's delta effect size in [-1, 1]. Positive => x tends > y."""
    a = np.asarray(x, dtype=float)
    b = np.asarray(y, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size == 0 or b.size == 0:
        return float("nan")
    # Vectorized chunked computation to avoid O(n*m) memory blowups
    gt = 0
    lt = 0
    chunk = 500
    for i in range(0, a.size, chunk):
        ac = a[i : i + chunk, None]
        diff = ac - b[None, :]
        gt += int(np.sum(diff > 0))
        lt += int(np.sum(diff < 0))
    return float((gt - lt) / (a.size * b.size))


def cliffs_delta_magnitude(delta: float) -> str:
    """Romano et al. (2006) magnitude thresholds for |Cliff's delta|."""
    d = abs(delta)
    if not np.isfinite(d):
        return "undefined"
    if d < 0.147:
        return "negligible"
    if d < 0.33:
        return "small"
    if d < 0.474:
        return "medium"
    return "large"


def cohens_d_paired(a: Sequence[float], b: Sequence[float]) -> float:
    """Paired Cohen's d_z = mean(a - b) / std(a - b)."""
    xa = np.asarray(a, dtype=float)
    xb = np.asarray(b, dtype=float)
    mask = np.isfinite(xa) & np.isfinite(xb)
    diff = xa[mask] - xb[mask]
    if diff.size < 2:
        return float("nan")
    sd = float(np.std(diff, ddof=1))
    if sd < 1e-12:
        return 0.0 if abs(float(np.mean(diff))) < 1e-12 else float(np.sign(np.mean(diff)) * np.inf)
    return float(np.mean(diff) / sd)


def rank_biserial_paired(a: Sequence[float], b: Sequence[float]) -> float:
    """Matched-pairs rank-biserial correlation r in [-1, 1]."""
    xa = np.asarray(a, dtype=float)
    xb = np.asarray(b, dtype=float)
    mask = np.isfinite(xa) & np.isfinite(xb)
    diff = xa[mask] - xb[mask]
    nonzero = diff[diff != 0.0]
    if nonzero.size == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(nonzero))
    w_plus = float(np.sum(ranks[nonzero > 0]))
    w_minus = float(np.sum(ranks[nonzero < 0]))
    total = w_plus + w_minus
    if total == 0:
        return 0.0
    return float((w_plus - w_minus) / total)


def wilcoxon_paired_test(
    a: Sequence[float],
    b: Sequence[float],
    alternative: str = "two-sided",
) -> Dict[str, float]:
    """Two-sided (default) paired Wilcoxon signed-rank test with effect sizes."""
    xa = np.asarray(a, dtype=float)
    xb = np.asarray(b, dtype=float)
    mask = np.isfinite(xa) & np.isfinite(xb)
    xa, xb = xa[mask], xb[mask]
    diff = xa - xb
    if xa.size < 2 or np.allclose(diff, 0.0):
        return {
            "n": int(xa.size),
            "statistic": 0.0,
            "p_value": 1.0,
            "mean_diff": float(np.mean(diff)) if diff.size else float("nan"),
            "median_diff": float(np.median(diff)) if diff.size else float("nan"),
            "rank_biserial": 0.0,
            "cliffs_delta": 0.0,
            "cohens_dz": 0.0,
        }
    stat, p_val = stats.wilcoxon(xa, xb, zero_method="wilcox", alternative=alternative)
    return {
        "n": int(xa.size),
        "statistic": float(stat),
        "p_value": float(p_val),
        "mean_diff": float(np.mean(diff)),
        "median_diff": float(np.median(diff)),
        "rank_biserial": rank_biserial_paired(xa, xb),
        "cliffs_delta": cliffs_delta(xa, xb),
        "cohens_dz": cohens_d_paired(xa, xb),
    }


def holm_bonferroni(p_values: Sequence[float]) -> List[float]:
    """Holm-Bonferroni step-down adjusted p-values."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, (m - rank) * float(p))
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


def friedman_with_posthoc(groups: Mapping[str, Sequence[float]]) -> Dict[str, object]:
    """Friedman omnibus test across >=3 matched groups plus Holm-corrected pairwise Wilcoxon."""
    names = list(groups.keys())
    if len(names) < 3:
        raise ValueError("Friedman test requires at least 3 matched groups.")
    mat = np.column_stack([np.asarray(groups[k], dtype=float) for k in names])
    valid_rows = np.all(np.isfinite(mat), axis=1)
    mat = mat[valid_rows]
    if mat.shape[0] < 2:
        return {
            "n": int(mat.shape[0]),
            "statistic": float("nan"),
            "p_value": float("nan"),
            "kendalls_w": float("nan"),
            "pairwise": [],
        }
    cols = [mat[:, j] for j in range(mat.shape[1])]
    stat, p_val = stats.friedmanchisquare(*cols)
    k = mat.shape[1]
    kendalls_w = float(stat / (mat.shape[0] * (k - 1))) if mat.shape[0] > 0 else float("nan")

    pairwise = []
    raw_p = []
    for i in range(k):
        for j in range(i + 1, k):
            res = wilcoxon_paired_test(cols[i], cols[j])
            res["group_a"] = names[i]
            res["group_b"] = names[j]
            pairwise.append(res)
            raw_p.append(res["p_value"])
    adj_p = holm_bonferroni(raw_p)
    for row, ap in zip(pairwise, adj_p):
        row["p_holm"] = float(ap)
        row["significant_005"] = bool(ap < 0.05)

    return {
        "n": int(mat.shape[0]),
        "k": int(k),
        "statistic": float(stat),
        "p_value": float(p_val),
        "kendalls_w": kendalls_w,
        "mean_ranks": {
            names[j]: float(np.mean(stats.rankdata(mat, axis=1)[:, j])) for j in range(k)
        },
        "pairwise": pairwise,
    }


def fit_mixed_effects(
    df: pd.DataFrame,
    formula: str,
    group_col: str,
) -> Dict[str, object]:
    """Fit statsmodels linear mixed-effects regression (with cluster-robust OLS fallback/check)."""
    import statsmodels.formula.api as smf

    clean = df.dropna().copy()
    if clean[group_col].nunique() < 2 or len(clean) < 10:
        return {"status": "skipped", "reason": "Insufficient groups or observations"}

    res = None
    used_method = None
    for meth in ("powell", "lbfgs", "cg", "nm"):
        try:
            model = smf.mixedlm(formula, data=clean, groups=clean[group_col])
            cand = model.fit(reml=False, method=meth, maxiter=300, disp=False)
            if np.all(np.isfinite(cand.params.to_numpy())) and np.all(np.isfinite(cand.bse.to_numpy()[:-1])):
                res = cand
                used_method = meth
                break
        except Exception:
            continue

    if res is not None:
        rows = []
        conf = res.conf_int()
        for name in res.params.index:
            rows.append(
                {
                    "term": str(name),
                    "coef": float(res.params[name]),
                    "std_err": float(res.bse[name]) if np.isfinite(res.bse[name]) else None,
                    "z": float(res.tvalues[name]) if np.isfinite(res.tvalues[name]) else None,
                    "p_value": float(res.pvalues[name]) if np.isfinite(res.pvalues[name]) else None,
                    "ci_low": float(conf.loc[name, 0]) if np.isfinite(conf.loc[name, 0]) else None,
                    "ci_high": float(conf.loc[name, 1]) if np.isfinite(conf.loc[name, 1]) else None,
                }
            )
        return {
            "status": "ok",
            "model_type": f"MixedLM(reml=False, method={used_method})",
            "formula": formula,
            "group_col": group_col,
            "n_obs": int(res.nobs),
            "n_groups": int(clean[group_col].nunique()),
            "converged": bool(res.converged),
            "coefficients": rows,
            "aic": float(res.aic) if np.isfinite(res.aic) else None,
            "bic": float(res.bic) if np.isfinite(res.bic) else None,
        }

    # Fallback: OLS with cluster-robust SEs grouped by group_col (never singular on zero RE var)
    ols = smf.ols(formula, data=clean).fit(cov_type="cluster", cov_kwds={"groups": clean[group_col]})
    conf = ols.conf_int()
    rows = [
        {
            "term": str(name),
            "coef": float(ols.params[name]),
            "std_err": float(ols.bse[name]),
            "z": float(ols.tvalues[name]),
            "p_value": float(ols.pvalues[name]),
            "ci_low": float(conf.loc[name, 0]),
            "ci_high": float(conf.loc[name, 1]),
        }
        for name in ols.params.index
    ]
    return {
        "status": "ok_cluster_ols_fallback",
        "model_type": "OLS(cluster_robust_SE)",
        "formula": formula,
        "group_col": group_col,
        "n_obs": int(ols.nobs),
        "n_groups": int(clean[group_col].nunique()),
        "converged": True,
        "r_squared": float(ols.rsquared),
        "adj_r_squared": float(ols.rsquared_adj),
        "coefficients": rows,
        "aic": float(ols.aic),
        "bic": float(ols.bic),
    }
