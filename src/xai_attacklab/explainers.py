"""Unified explainer adapters: TreeSHAP / KernelSHAP / GradientSHAP, LIME Tabular, Captum IG."""

from __future__ import annotations

from typing import Callable, List, Optional

import numpy as np
import torch
from captum.attr import IntegratedGradients
from lime.lime_tabular import LimeTabularExplainer
import shap

from .models import MLPWrapper


class UnifiedExplainer:
    """Common attribution interface returning a 1D np.ndarray of length d for any sample x."""

    def __init__(self, model_name: str, explainer_name: str, model, X_background: np.ndarray, feature_names: List[str], seed: int = 42, lime_num_samples: int = 300, ig_steps: int = 32, shap_bg_size: int = 64, kernel_nsamples: int = 120):
        self.model_name = model_name
        self.explainer_name = explainer_name
        self.model = model
        # Avoid thread-pool spawn overhead during thousands of single-row queries
        if model_name in ("rf", "xgb") and hasattr(model, "n_jobs"):
            model.n_jobs = 1
        self.feature_names = list(feature_names)
        self.d = len(feature_names)
        self.seed = seed
        self.lime_num_samples = lime_num_samples
        self.ig_steps = ig_steps
        self.kernel_nsamples = kernel_nsamples

        rng = np.random.default_rng(seed)
        if X_background.shape[0] > shap_bg_size:
            bg_idx = rng.choice(X_background.shape[0], size=shap_bg_size, replace=False)
            self.X_bg = np.asarray(X_background[bg_idx], dtype=np.float32)
        else:
            self.X_bg = np.asarray(X_background, dtype=np.float32)

        self._shap_explainer = None
        self._lime_explainer = None
        self._ig_explainer = None
        self._bg_mean = np.mean(self.X_bg, axis=0).astype(np.float32)

        if explainer_name == "shap":
            if model_name in ("rf", "xgb"):
                self._shap_explainer = shap.TreeExplainer(model)
            else:
                # GradientSHAP is fast, accurate, and deterministic-seeded for PyTorch MLPs
                assert isinstance(model, MLPWrapper)
                self._shap_explainer = shap.GradientExplainer(
                    model.model,
                    torch.from_numpy(self.X_bg).to(model.device),
                )
        elif explainer_name == "kernel_shap":
            # Optional KernelSHAP adapter (used for TM2 Slack-style off-manifold testing)
            self._shap_explainer = shap.KernelExplainer(
                lambda z: self.model.predict_proba(z)[:, 1],
                self.X_bg[: min(40, len(self.X_bg))],
            )
        elif explainer_name == "lime":
            lime_bg = X_background
            if lime_bg.shape[0] > 1000:
                li = rng.choice(lime_bg.shape[0], size=1000, replace=False)
                lime_bg = lime_bg[li]
            self._lime_explainer = LimeTabularExplainer(
                training_data=np.asarray(lime_bg, dtype=np.float64),
                feature_names=self.feature_names,
                class_names=["normal", "attack"],
                mode="classification",
                discretize_continuous=False,
                random_state=seed,
            )
        elif explainer_name == "ig":
            if model_name != "mlp":
                raise ValueError("Captum Integrated Gradients requires a differentiable MLP model.")
            assert isinstance(model, MLPWrapper)
            self._ig_explainer = IntegratedGradients(model.model)
        else:
            raise ValueError(f"Unknown explainer: {explainer_name}")

    def _extract_class_vec(self, vals, target_class: int) -> np.ndarray:
        """Robustly extract 1D attribution vector of shape (d,) across SHAP API versions."""
        if isinstance(vals, list):
            arr = np.asarray(vals[target_class], dtype=np.float64)
            return arr.ravel()[: self.d]
        arr = np.asarray(vals, dtype=np.float64)
        if arr.ndim == 3:
            # (n, d, n_classes)
            return arr[0, :, target_class]
        if arr.ndim == 2:
            if arr.shape[0] == 1 and arr.shape[1] == self.d:
                return arr[0]
            if arr.shape[0] == self.d and arr.shape[1] == 2:
                return arr[:, target_class]
        return arr.ravel()[: self.d]

    def explain(self, x: np.ndarray, target_class: Optional[int] = None, seed_offset: int = 0) -> np.ndarray:
        """Compute 1D attribution vector for a single sample x (shape (d,))."""
        xv = np.asarray(x, dtype=np.float32).reshape(1, -1)
        if target_class is None:
            target_class = int(np.argmax(self.model.predict_proba(xv)[0]))

        if self.explainer_name == "shap":
            if self.model_name in ("rf", "xgb"):
                vals = self._shap_explainer.shap_values(xv, check_additivity=False)
                out = self._extract_class_vec(vals, target_class)
                # XGBoost binary TreeSHAP returns log-odds for class 1; negate for class 0
                if self.model_name == "xgb" and not isinstance(vals, list) and np.asarray(vals).ndim == 2 and target_class == 0:
                    out = -out
                return out.astype(np.float64)
            else:
                assert isinstance(self.model, MLPWrapper)
                xt = torch.from_numpy(xv).to(self.model.device)
                torch.manual_seed(self.seed + seed_offset)
                vals = self._shap_explainer.shap_values(
                    xt, nsamples=64, rseed=int((self.seed + seed_offset) % 1_000_000)
                )
                return self._extract_class_vec(vals, target_class).astype(np.float64)

        if self.explainer_name == "kernel_shap":
            rng_state = np.random.get_state()
            np.random.seed(int((self.seed + seed_offset) % (2**31 - 1)))
            try:
                vals = self._shap_explainer.shap_values(xv, nsamples=self.kernel_nsamples, silent=True)
            finally:
                np.random.set_state(rng_state)
            out = self._extract_class_vec(vals, 1)
            return (-out if target_class == 0 else out).astype(np.float64)

        if self.explainer_name == "lime":
            # Reset LIME internal RNG for reproducible paired clean vs perturbed comparisons
            self._lime_explainer.random_state = np.random.RandomState(self.seed + seed_offset)
            self._lime_explainer.base.random_state = self._lime_explainer.random_state
            exp = self._lime_explainer.explain_instance(
                data_row=xv[0].astype(np.float64),
                predict_fn=lambda z: self.model.predict_proba(np.asarray(z, dtype=np.float32)),
                labels=(target_class,),
                num_features=self.d,
                num_samples=self.lime_num_samples,
            )
            vec = np.zeros(self.d, dtype=np.float64)
            for idx, weight in exp.local_exp.get(target_class, []):
                if 0 <= idx < self.d:
                    vec[idx] = float(weight)
            return vec

        if self.explainer_name == "ig":
            assert isinstance(self.model, MLPWrapper)
            xt = torch.from_numpy(xv).to(self.model.device).requires_grad_(True)
            base = torch.from_numpy(self._bg_mean[None, :]).to(self.model.device)
            attr = self._ig_explainer.attribute(
                xt,
                baselines=base,
                target=target_class,
                n_steps=self.ig_steps,
                internal_batch_size=self.ig_steps,
            )
            return attr.detach().cpu().numpy().ravel().astype(np.float64)

        raise ValueError(f"Unsupported explainer: {self.explainer_name}")

    def explain_batch(self, X: np.ndarray, target_classes: Optional[np.ndarray] = None) -> np.ndarray:
        """Compute attributions for a matrix X of shape (n, d)."""
        arr = np.asarray(X, dtype=np.float32)
        out = np.zeros((arr.shape[0], self.d), dtype=np.float64)
        if target_classes is None:
            target_classes = np.argmax(self.model.predict_proba(arr), axis=1)
        for i in range(arr.shape[0]):
            out[i] = self.explain(arr[i], target_class=int(target_classes[i]), seed_offset=i)
        return out

