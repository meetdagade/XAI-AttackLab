"""Model trainers and wrappers for Random Forest, XGBoost, and PyTorch MLP."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Dict, Optional, Tuple

import joblib
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

from .config import MODELS_CACHE_DIR, set_global_seed


class TabularMLP(nn.Module):
    """Differentiable tabular MLP with LayerNorm + SiLU + Dropout."""

    def __init__(self, in_features: int, hidden_dims: Tuple[int, ...] = (128, 64), dropout: float = 0.2):
        super().__init__()
        layers = []
        prev = in_features
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.LayerNorm(h))
            layers.append(nn.SiLU())
            layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, 2))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MLPWrapper:
    """Scikit-learn-like wrapper around PyTorch TabularMLP for unified inference."""

    def __init__(
        self,
        model: TabularMLP,
        device: Optional[str] = None,
        batch_size: int = 1024,
    ):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.model.eval()
        self.batch_size = batch_size

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        probs_list = []
        with torch.no_grad():
            for i in range(0, arr.shape[0], self.batch_size):
                xb = torch.from_numpy(arr[i : i + self.batch_size]).to(self.device)
                logits = self.model(xb)
                pb = torch.softmax(logits, dim=1).cpu().numpy()
                probs_list.append(pb)
        return np.vstack(probs_list)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1).astype(int)


def train_random_forest(
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int = 42,
    n_estimators: int = 200,
    max_depth: Optional[int] = 20,
    n_jobs: int = 1,
) -> RandomForestClassifier:
    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=seed,
        n_jobs=n_jobs,
    )
    clf.fit(X_train, y_train)
    return clf


def train_xgboost(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    seed: int = 42,
    n_estimators: int = 300,
    max_depth: int = 6,
    learning_rate: float = 0.08,
    n_jobs: int = 1,
) -> XGBClassifier:
    pos = max(int(np.sum(y_train == 1)), 1)
    neg = max(int(np.sum(y_train == 0)), 1)
    scale_pos_weight = float(neg / pos)
    clf = XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        early_stopping_rounds=25,
        scale_pos_weight=scale_pos_weight,
        tree_method="hist",
        random_state=seed,
        n_jobs=n_jobs,
    )
    clf.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    return clf


def train_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    seed: int = 42,
    hidden_dims: Tuple[int, ...] = (128, 64),
    dropout: float = 0.2,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    batch_size: int = 512,
    max_epochs: int = 40,
    patience: int = 6,
    noise_std: float = 0.0,
) -> MLPWrapper:
    """Train PyTorch MLP with validation early stopping and optional Gaussian noise augmentation."""
    set_global_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TabularMLP(X_train.shape[1], hidden_dims=hidden_dims, dropout=dropout).to(device)

    pos = max(int(np.sum(y_train == 1)), 1)
    neg = max(int(np.sum(y_train == 0)), 1)
    total = pos + neg
    weights = torch.tensor([total / (2.0 * neg), total / (2.0 * pos)], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    ds_tr = TensorDataset(
        torch.from_numpy(np.array(X_train, dtype=np.float32, copy=True)),
        torch.from_numpy(np.array(y_train, dtype=np.int64, copy=True)),
    )
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, drop_last=False)

    X_va_t = torch.from_numpy(np.array(X_val, dtype=np.float32, copy=True)).to(device)
    y_va_t = torch.from_numpy(np.array(y_val, dtype=np.int64, copy=True)).to(device)

    best_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0

    for _epoch in range(max_epochs):
        model.train()
        for xb, yb in dl_tr:
            xb = xb.to(device)
            yb = yb.to(device)
            if noise_std > 0.0:
                xb = xb + torch.randn_like(xb) * noise_std
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            va_loss = float(criterion(model(X_va_t), y_va_t).item())
        if va_loss < best_loss - 1e-4:
            best_loss = va_loss
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)
    return MLPWrapper(model, device=str(device))


def evaluate_classifier(model, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    """Compute standard binary classification metrics."""
    probs = model.predict_proba(X)[:, 1]
    preds = (probs >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y, preds)),
        "precision": float(precision_score(y, preds, zero_division=0)),
        "recall": float(recall_score(y, preds, zero_division=0)),
        "f1": float(f1_score(y, preds, zero_division=0)),
        "macro_f1": float(f1_score(y, preds, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y, probs)) if len(np.unique(y)) > 1 else float("nan"),
        "pr_auc": float(average_precision_score(y, probs)) if len(np.unique(y)) > 1 else float("nan"),
    }


def save_cached_model(model, name: str, split_id: str, cache_dir: Path = MODELS_CACHE_DIR) -> Path:
    cache_dir.mkdir(parents=True, exist_ok=True)
    if name == "mlp":
        path = cache_dir / f"{split_id}_{name}.pt"
        torch.save(
            {
                "state_dict": model.model.state_dict(),
                "in_features": model.model.net[0].in_features,
            },
            path,
        )
    else:
        path = cache_dir / f"{split_id}_{name}.joblib"
        joblib.dump(model, path, compress=3)
    return path


def load_cached_model(name: str, split_id: str, cache_dir: Path = MODELS_CACHE_DIR):
    if name == "mlp":
        path = cache_dir / f"{split_id}_{name}.pt"
        if not path.exists():
            return None
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        net = TabularMLP(ckpt["in_features"])
        net.load_state_dict(ckpt["state_dict"])
        return MLPWrapper(net)
    path = cache_dir / f"{split_id}_{name}.joblib"
    if not path.exists():
        return None
    # Safe: loads only locally generated RF/XGBoost checkpoints from RESULTS_DIR/models_cache.
    return joblib.load(path)
