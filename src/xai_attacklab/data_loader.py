"""UNSW-NB15 parquet dataset loader with leakage-free preprocessing and repeated splits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import PRIMARY_SEED, TEST_PARQUET, TRAIN_PARQUET

# Known target / metadata / non-feature columns never passed to models
DROP_NON_FEATURE_COLS = {"id", "label", "attack_cat", "srcip", "dstip", "stime", "ltime"}


@dataclass
class DatasetBundle:
    """Container holding leakage-free train/val/test arrays and raw-space metadata."""

    split_id: str
    seed: int
    X_train_std: np.ndarray
    X_val_std: np.ndarray
    X_test_std: np.ndarray
    X_train_raw: np.ndarray
    X_val_raw: np.ndarray
    X_test_raw: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    attack_cat_test: Optional[np.ndarray]
    feature_names: List[str]
    numeric_indices: List[int]
    categorical_indices: List[int]
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    numeric_raw_dtypes: Dict[int, str]
    numeric_raw_mins: np.ndarray
    numeric_raw_maxs: np.ndarray
    numeric_raw_q01: np.ndarray
    numeric_raw_q99: np.ndarray
    # Indices into the transformed feature matrix for domain constraints
    feature_index: Dict[str, int]
    raw_df_summary: Dict[str, object]


def load_unswnb15_raw() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load cleaned UNSW-NB15 training and testing parquet files."""
    train_df = pd.read_parquet(TRAIN_PARQUET)
    test_df = pd.read_parquet(TEST_PARQUET)
    return train_df, test_df


def _identify_columns(df: pd.DataFrame) -> Tuple[List[str], List[str], Optional[str]]:
    attack_cat_col = "attack_cat" if "attack_cat" in df.columns else None
    feat_cols = [c for c in df.columns if c.lower() not in DROP_NON_FEATURE_COLS]
    cat_cols = [
        c for c in feat_cols
        if str(df[c].dtype) in ("object", "category", "string", "bool")
        or isinstance(df[c].dtype, pd.CategoricalDtype)
    ]
    # Keep boolean columns as numeric binary rather than one-hot if desired
    num_cols = []
    final_cat_cols = []
    for c in feat_cols:
        if pd.api.types.is_bool_dtype(df[c].dtype) or pd.api.types.is_numeric_dtype(df[c].dtype):
            num_cols.append(c)
        else:
            final_cat_cols.append(c)
    return num_cols, final_cat_cols, attack_cat_col


def _fit_transform_split(
    train_full: pd.DataFrame,
    test_df: pd.DataFrame,
    split_id: str,
    seed: int,
    val_fraction: float = 0.10,
    max_train: Optional[int] = None,
    max_val: Optional[int] = None,
    max_test: Optional[int] = None,
    validation_df: Optional[pd.DataFrame] = None,
) -> DatasetBundle:
    """Split train->(train,val), fit encoders & scaler on train ONLY, transform all splits."""
    y_train_full = train_full["label"].astype(int).to_numpy()
    y_test = test_df["label"].astype(int).to_numpy()

    if validation_df is None:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=val_fraction, random_state=seed)
        tr_idx, va_idx = next(sss.split(train_full, y_train_full))
        tr_df = train_full.iloc[tr_idx].reset_index(drop=True)
        va_df = train_full.iloc[va_idx].reset_index(drop=True)
    else:
        tr_df = train_full.reset_index(drop=True)
        va_df = validation_df.reset_index(drop=True)
    te_df = test_df.reset_index(drop=True)

    # Optional stratified subsampling for 16 GB RAM feasibility
    def _subsample(df_in: pd.DataFrame, limit: Optional[int], s: int) -> pd.DataFrame:
        if limit is None or len(df_in) <= limit:
            return df_in
        y_in = df_in["label"].astype(int).to_numpy()
        sub = StratifiedShuffleSplit(n_splits=1, train_size=limit, random_state=s)
        keep, _ = next(sub.split(df_in, y_in))
        return df_in.iloc[keep].reset_index(drop=True)

    tr_df = _subsample(tr_df, max_train, seed)
    va_df = _subsample(va_df, max_val, seed + 1)
    te_df = _subsample(te_df, max_test, seed + 2)

    num_cols, cat_cols, attack_cat_col = _identify_columns(tr_df)

    y_tr = tr_df["label"].astype(int).to_numpy()
    y_va = va_df["label"].astype(int).to_numpy()
    y_te = te_df["label"].astype(int).to_numpy()
    attack_cat_te = (
        te_df[attack_cat_col].astype(str).to_numpy() if attack_cat_col is not None else None
    )

    # Numeric raw arrays (cast bools to float64, replace inf/nan with train median)
    def _extract_num(d: pd.DataFrame) -> np.ndarray:
        arr = d[num_cols].astype(np.float64).to_numpy(copy=True)
        arr[~np.isfinite(arr)] = np.nan
        return arr

    X_num_tr = _extract_num(tr_df)
    X_num_va = _extract_num(va_df)
    X_num_te = _extract_num(te_df)

    col_medians = np.nanmedian(X_num_tr, axis=0)
    col_medians = np.where(np.isfinite(col_medians), col_medians, 0.0)
    for arr in (X_num_tr, X_num_va, X_num_te):
        nan_mask = np.isnan(arr)
        if nan_mask.any():
            inds = np.where(nan_mask)
            arr[inds] = col_medians[inds[1]]

    # Fit StandardScaler strictly on training numeric columns
    scaler = StandardScaler()
    X_num_tr_std = scaler.fit_transform(X_num_tr)
    X_num_va_std = scaler.transform(X_num_va)
    X_num_te_std = scaler.transform(X_num_te)
    # Guard zero-variance columns
    safe_scale = np.where(scaler.scale_ < 1e-12, 1.0, scaler.scale_)

    # One-hot encode categorical columns if present (fit strictly on train)
    if cat_cols:
        ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float64)
        X_cat_tr = ohe.fit_transform(tr_df[cat_cols].astype(str))
        X_cat_va = ohe.transform(va_df[cat_cols].astype(str))
        X_cat_te = ohe.transform(te_df[cat_cols].astype(str))
        cat_feature_names = list(ohe.get_feature_names_out(cat_cols))
    else:
        X_cat_tr = np.empty((len(tr_df), 0), dtype=np.float64)
        X_cat_va = np.empty((len(va_df), 0), dtype=np.float64)
        X_cat_te = np.empty((len(te_df), 0), dtype=np.float64)
        cat_feature_names = []

    X_tr_raw = np.hstack([X_num_tr, X_cat_tr])
    X_va_raw = np.hstack([X_num_va, X_cat_va])
    X_te_raw = np.hstack([X_num_te, X_cat_te])

    # Keep one-hot categorical columns as {0, 1} in standardized space as well
    # so models/explainers share identical columns and perturbation budgets apply cleanly to numeric features.
    X_tr_std = np.hstack([X_num_tr_std, X_cat_tr])
    X_va_std = np.hstack([X_num_va_std, X_cat_va])
    X_te_std = np.hstack([X_num_te_std, X_cat_te])

    if split_id.startswith("primary_"):
        # Different raw values may collide after float32 conversion or OHE.
        # Reject within-fold ties and exclude prior-fold keys without using labels.
        seen = set()

        def unique_mask(values):
            encoded = values.astype(np.float32)
            encoded[encoded == 0] = 0
            keys = pd.Series(list(map(bytes, encoded)))
            keep = ~keys.duplicated(keep=False) & ~keys.map(seen.__contains__)
            seen.update(keys)
            return keep.to_numpy()

        tr, va, te = map(unique_mask, (X_tr_std, X_va_std, X_te_std))
        X_tr_raw, X_tr_std, y_tr = X_tr_raw[tr], X_tr_std[tr], y_tr[tr]
        X_va_raw, X_va_std, y_va = X_va_raw[va], X_va_std[va], y_va[va]
        X_te_raw, X_te_std, y_te = X_te_raw[te], X_te_std[te], y_te[te]
        tr_df, va_df, te_df = tr_df.loc[tr], va_df.loc[va], te_df.loc[te]
        X_num_tr = X_num_tr[tr]
        if attack_cat_te is not None:
            attack_cat_te = attack_cat_te[te]

    feature_names = list(num_cols) + cat_feature_names
    numeric_indices = list(range(len(num_cols)))
    categorical_indices = list(range(len(num_cols), len(feature_names)))

    # Record raw dtype semantics for integer/binary feasibility projection
    numeric_raw_dtypes: Dict[int, str] = {}
    for idx, col in enumerate(num_cols):
        dt = tr_df[col].dtype
        if pd.api.types.is_bool_dtype(dt):
            numeric_raw_dtypes[idx] = "binary"
        elif pd.api.types.is_integer_dtype(dt):
            vals = np.unique(X_num_tr[:, idx])
            if vals.size <= 2 and set(vals.tolist()).issubset({0.0, 1.0}):
                numeric_raw_dtypes[idx] = "binary"
            else:
                numeric_raw_dtypes[idx] = "int"
        else:
            numeric_raw_dtypes[idx] = "float"

    # Full-length scaler arrays (identity for one-hot columns)
    d_total = len(feature_names)
    scaler_mean = np.zeros(d_total, dtype=np.float64)
    scaler_scale = np.ones(d_total, dtype=np.float64)
    scaler_mean[: len(num_cols)] = scaler.mean_
    scaler_scale[: len(num_cols)] = safe_scale

    # Raw domain bounds derived exclusively from training split
    raw_mins = np.min(X_num_tr, axis=0)
    raw_maxs = np.max(X_num_tr, axis=0)
    raw_q01 = np.quantile(X_num_tr, 0.01, axis=0)
    raw_q99 = np.quantile(X_num_tr, 0.99, axis=0)

    summary = {
        "split_id": split_id,
        "seed": seed,
        "n_train": int(len(tr_df)),
        "n_val": int(len(va_df)),
        "n_test": int(len(te_df)),
        "n_features": int(d_total),
        "n_numeric": int(len(num_cols)),
        "n_categorical_raw": int(len(cat_cols)),
        "n_categorical_ohe": int(len(cat_feature_names)),
        "train_pos_rate": float(np.mean(y_tr)),
        "val_pos_rate": float(np.mean(y_va)),
        "test_pos_rate": float(np.mean(y_te)),
    }

    return DatasetBundle(
        split_id=split_id,
        seed=seed,
        X_train_std=X_tr_std.astype(np.float32),
        X_val_std=X_va_std.astype(np.float32),
        X_test_std=X_te_std.astype(np.float32),
        X_train_raw=X_tr_raw.astype(np.float64),
        X_val_raw=X_va_raw.astype(np.float64),
        X_test_raw=X_te_raw.astype(np.float64),
        y_train=y_tr,
        y_val=y_va,
        y_test=y_te,
        attack_cat_test=attack_cat_te,
        feature_names=feature_names,
        numeric_indices=numeric_indices,
        categorical_indices=categorical_indices,
        scaler_mean=scaler_mean,
        scaler_scale=scaler_scale,
        numeric_raw_dtypes=numeric_raw_dtypes,
        numeric_raw_mins=raw_mins,
        numeric_raw_maxs=raw_maxs,
        numeric_raw_q01=raw_q01,
        numeric_raw_q99=raw_q99,
        feature_index={name: i for i, name in enumerate(feature_names)},
        raw_df_summary=summary,
    )


def build_predefined_split(
    val_fraction: float = 0.10,
    seed: int = PRIMARY_SEED,
    max_train: Optional[int] = None,
    max_val: Optional[int] = None,
    max_test: Optional[int] = None,
) -> DatasetBundle:
    """Build dataset bundle using the official predefined UNSW-NB15 train/test split."""
    train_df, test_df = load_unswnb15_raw()
    return _fit_transform_split(
        train_df,
        test_df,
        split_id="predefined",
        seed=seed,
        val_fraction=val_fraction,
        max_train=max_train,
        max_val=max_val,
        max_test=max_test,
    )


def primary_pool():
    """One row per predictor vector, excluding all ambiguous groups."""
    pool = pd.concat(load_unswnb15_raw(), ignore_index=True)
    numeric, categorical, _ = _identify_columns(pool)
    features = numeric + categorical
    groups = pool.groupby(features, observed=True, dropna=False, sort=False)
    ambiguous = groups.label.transform("nunique").gt(1)
    clean = pool.loc[~ambiguous].drop_duplicates(features).reset_index(drop=True)
    return clean, dict(pooled=len(pool), groups=groups.ngroups,
                       conflicts=groups.ngroups - len(clean),
                       conflicting_rows=int(ambiguous.sum()), retained=len(clean))


def build_random_split(
    seed: int,
    test_fraction: float = 0.20,
    val_fraction: float = 0.10,
    max_train: Optional[int] = None,
    max_val: Optional[int] = None,
    max_test: Optional[int] = None,
) -> DatasetBundle:
    """Pool train+test and create a stratified random split for multi-seed inference."""
    full_df, _ = primary_pool()
    y_full = full_df["label"].astype(int).to_numpy()
    sss = StratifiedShuffleSplit(n_splits=1, test_size=test_fraction, random_state=seed)
    tr_idx, te_idx = next(sss.split(full_df, y_full))
    return _fit_transform_split(
        full_df.iloc[tr_idx].reset_index(drop=True),
        full_df.iloc[te_idx].reset_index(drop=True),
        split_id=f"primary_{seed}",
        seed=seed,
        val_fraction=val_fraction,
        max_train=max_train,
        max_val=max_val,
        max_test=max_test,
    )
