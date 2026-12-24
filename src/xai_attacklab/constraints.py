"""Problem-space network-flow feasibility projection and constraint validator.

Separates our prediction-preserving tabular attack from unconstrained image-style
L_p perturbations by enforcing:
1. Immutable protocol/service/state one-hot indicators and binary flags preserved.
2. Non-negativity and empirical training-set bounds [min, max] on numeric fields.
3. Port range bounds [0, 65535] and TTL bounds [0, 255] when present.
4. Integer rounding for discrete packet/byte/counter/window fields.
5. Inter-feature flow-statistic consistency relations:
   - smean = sbytes / max(spkts, 1)  (when all three present)
   - dmean = dbytes / max(dpkts, 1)  (when all three present)
   - rate  = (spkts + dpkts) / max(dur, 1e-6)  (when all four present & dur > 0)
   - tcprtt = synack + ackdat  (when all three present)
   - sloss <= spkts, dloss <= dpkts  (when present)
   - sload ~ (sbytes * 8) / max(dur, 1e-6), dload ~ (dbytes * 8) / max(dur, 1e-6)
6. Strict L_inf rejection on all standardized coordinates after float32 conversion.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

import numpy as np

from .data_loader import DatasetBundle

# Derived features recomputed deterministically from primary flow counters
DERIVED_FEATURE_NAMES = {"smean", "dmean", "rate", "tcprtt", "sload", "dload"}

# Network-layer / transport-layer hard ranges
HARD_BOUNDS: Dict[str, Tuple[float, float]] = {
    "sport": (0.0, 65535.0),
    "dsport": (0.0, 65535.0),
    "sttl": (0.0, 255.0),
    "dttl": (0.0, 255.0),
    "swin": (0.0, 65535.0),
    "dwin": (0.0, 65535.0),
    "ct_state_ttl": (0.0, 6.0),
    "is_ftp_login": (0.0, 1.0),
    "is_sm_ips_ports": (0.0, 1.0),
}

# Features treated as immutable during TM1a problem-space attacks
IMMUTABLE_NAME_PREFIXES = ("proto_", "service_", "state_")
IMMUTABLE_EXACT_NAMES = {"is_sm_ips_ports", "is_ftp_login", "ct_ftp_cmd"}


@dataclass
class FlowConstraintProjector:
    """Projects candidate perturbations back into valid UNSW-NB15 flow space."""

    feature_names: List[str]
    feature_index: Dict[str, int]
    numeric_indices: List[int]
    categorical_indices: List[int]
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    numeric_raw_dtypes: Dict[int, str]
    numeric_raw_mins: np.ndarray
    numeric_raw_maxs: np.ndarray
    mutable_indices: List[int]
    immutable_indices: Set[int]

    @classmethod
    def from_bundle(cls, bundle: DatasetBundle) -> "FlowConstraintProjector":
        immutable: Set[int] = set(bundle.categorical_indices)
        mutable: List[int] = []
        for idx in bundle.numeric_indices:
            name = bundle.feature_names[idx]
            low = name.lower()
            dtype_tag = bundle.numeric_raw_dtypes.get(idx, "float")
            if (
                low.startswith(IMMUTABLE_NAME_PREFIXES)
                or low in IMMUTABLE_EXACT_NAMES
                or dtype_tag == "binary"
            ):
                immutable.add(idx)
            elif low in DERIVED_FEATURE_NAMES:
                # Recomputed from primary counters to maintain exact flow relations
                continue
            else:
                mutable.append(idx)
        return cls(
            feature_names=bundle.feature_names,
            feature_index={k.lower(): v for k, v in bundle.feature_index.items()},
            numeric_indices=bundle.numeric_indices,
            categorical_indices=bundle.categorical_indices,
            scaler_mean=bundle.scaler_mean,
            scaler_scale=bundle.scaler_scale,
            numeric_raw_dtypes=bundle.numeric_raw_dtypes,
            numeric_raw_mins=bundle.numeric_raw_mins,
            numeric_raw_maxs=bundle.numeric_raw_maxs,
            mutable_indices=mutable,
            immutable_indices=immutable,
        )

    def std_to_raw(self, x_std: np.ndarray) -> np.ndarray:
        """Convert standardized feature vector(s) back to raw flow space."""
        return x_std * self.scaler_scale + self.scaler_mean

    def raw_to_std(self, x_raw: np.ndarray) -> np.ndarray:
        """Convert raw flow vector(s) to standardized space."""
        return (x_raw - self.scaler_mean) / self.scaler_scale

    def _idx(self, name: str) -> int | None:
        return self.feature_index.get(name.lower())

    def _recompute_derived(self, x_raw: np.ndarray, orig_raw: np.ndarray) -> np.ndarray:
        """Recompute derived UNSW-NB15 flow-statistic features deterministically."""
        out = x_raw.copy()
        sp, dp = self._idx("spkts"), self._idx("dpkts")
        sb, db = self._idx("sbytes"), self._idx("dbytes")
        dur = self._idx("dur")

        smean, dmean = self._idx("smean"), self._idx("dmean")
        if smean is not None and sb is not None and sp is not None:
            val = out[sb] / max(out[sp], 1.0) if out[sp] > 0 else 0.0
            out[smean] = float(np.clip(np.round(val), max(0.0, self.numeric_raw_mins[smean]), self.numeric_raw_maxs[smean]))
        if dmean is not None and db is not None and dp is not None:
            val = out[db] / max(out[dp], 1.0) if out[dp] > 0 else 0.0
            out[dmean] = float(np.clip(np.round(val), max(0.0, self.numeric_raw_mins[dmean]), self.numeric_raw_maxs[dmean]))

        rate_i = self._idx("rate")
        if rate_i is not None and sp is not None and dp is not None and dur is not None:
            if out[dur] > 1e-9:
                r = max(out[sp] + out[dp] - 1.0, 0.0) / out[dur]
                out[rate_i] = float(np.clip(r, max(0.0, self.numeric_raw_mins[rate_i]), self.numeric_raw_maxs[rate_i]))
            else:
                out[rate_i] = float(np.clip(orig_raw[rate_i], max(0.0, self.numeric_raw_mins[rate_i]), self.numeric_raw_maxs[rate_i]))

        sload_i, dload_i = self._idx("sload"), self._idx("dload")
        if sload_i is not None and sb is not None and dur is not None:
            if out[dur] > 1e-9:
                sl = (out[sb] * 8.0) / out[dur]
                out[sload_i] = float(np.clip(sl, max(0.0, self.numeric_raw_mins[sload_i]), self.numeric_raw_maxs[sload_i]))
            else:
                out[sload_i] = float(np.clip(orig_raw[sload_i], max(0.0, self.numeric_raw_mins[sload_i]), self.numeric_raw_maxs[sload_i]))
        if dload_i is not None and db is not None and dur is not None:
            if out[dur] > 1e-9:
                dl = (out[db] * 8.0) / out[dur]
                out[dload_i] = float(np.clip(dl, max(0.0, self.numeric_raw_mins[dload_i]), self.numeric_raw_maxs[dload_i]))
            else:
                out[dload_i] = float(np.clip(orig_raw[dload_i], max(0.0, self.numeric_raw_mins[dload_i]), self.numeric_raw_maxs[dload_i]))

        syn_i, ack_i, rtt_i = self._idx("synack"), self._idx("ackdat"), self._idx("tcprtt")
        if rtt_i is not None and syn_i is not None and ack_i is not None:
            rtt = out[syn_i] + out[ack_i]
            out[rtt_i] = float(np.clip(rtt, max(0.0, self.numeric_raw_mins[rtt_i]), self.numeric_raw_maxs[rtt_i]))
        return out

    def _enforce_numeric_bounds(self, x_raw: np.ndarray, orig_raw: np.ndarray) -> np.ndarray:
        """Apply immutable preservation, non-negativity, empirical/hard bounds, rounding, loss<=pkts."""
        out = x_raw.copy()
        for idx in self.immutable_indices:
            out[idx] = orig_raw[idx]
        for idx in self.numeric_indices:
            if idx in self.immutable_indices:
                continue
            name = self.feature_names[idx].lower()
            lo = max(0.0, float(self.numeric_raw_mins[idx]))
            hi = float(self.numeric_raw_maxs[idx])
            if name in HARD_BOUNDS:
                hlo, hhi = HARD_BOUNDS[name]
                lo = max(lo, hlo)
                hi = min(hi, hhi)
            if hi < lo:
                hi = lo
            val = float(np.clip(out[idx], lo, hi))
            if self.numeric_raw_dtypes.get(idx) == "int":
                val = float(np.round(val))
                val = float(np.clip(val, lo, hi))
            out[idx] = val
        for loss_name, pkt_name in (("sloss", "spkts"), ("dloss", "dpkts")):
            li, pi = self._idx(loss_name), self._idx(pkt_name)
            if li is not None and pi is not None:
                out[li] = min(out[li], out[pi])
        return out

    def project_std(
        self,
        x_orig_std: np.ndarray,
        x_cand_std: np.ndarray,
        eps: float,
    ) -> np.ndarray:
        """Project candidate standardized vector onto valid problem-space flow manifold.

        Enforces ||x' - x||_inf <= eps in standardized coordinates across BOTH primary
        and recomputed derived flow features (preventing ratio-amplification budget leaks).
        """
        orig_std = np.asarray(x_orig_std, dtype=np.float64).ravel()
        cand_std = np.asarray(x_cand_std, dtype=np.float64).ravel()

        # 1. Start from L_inf clip in standardized space on mutable features only
        delta = np.clip(cand_std - orig_std, -eps, eps)
        proj_std = orig_std.copy()
        for idx in self.mutable_indices:
            proj_std[idx] = orig_std[idx] + delta[idx]

        orig_raw = self.std_to_raw(orig_std)
        base_raw = self._enforce_numeric_bounds(self.std_to_raw(proj_std), orig_raw)

        # Coupled primary features that drive derived ratios
        coupled_names = ("spkts", "dpkts", "sbytes", "dbytes", "dur", "synack", "ackdat")
        coupled_idxs = [i for nm in coupled_names if (i := self._idx(nm)) is not None and i in self.mutable_indices]
        derived_idxs = [i for nm in DERIVED_FEATURE_NAMES if (i := self._idx(nm)) is not None]

        # 2. If derived features exist, damp coupled primary moves until derived deltas <= eps
        x_raw = self._recompute_derived(base_raw, orig_raw)
        if derived_idxs:
            out_std_try = self.raw_to_std(x_raw)
            if np.max(np.abs(out_std_try[derived_idxs] - orig_std[derived_idxs])) > eps:
                accepted = False
                for alpha in (0.5, 0.25, 0.125, 0.0625, 0.02, 0.005):
                    trial_std = proj_std.copy()
                    for idx in coupled_idxs:
                        trial_std[idx] = orig_std[idx] + alpha * delta[idx]
                    trial_raw = self._enforce_numeric_bounds(self.std_to_raw(trial_std), orig_raw)
                    trial_raw = self._recompute_derived(trial_raw, orig_raw)
                    trial_out_std = self.raw_to_std(trial_raw)
                    if np.max(np.abs(trial_out_std[derived_idxs] - orig_std[derived_idxs])) <= eps:
                        x_raw = trial_raw
                        accepted = True
                        break
                if not accepted:
                    # Fallback: freeze coupled primary + derived features at orig, keep all other valid moves
                    x_raw = base_raw.copy()
                    for idx in coupled_idxs + derived_idxs:
                        x_raw[idx] = orig_raw[idx]
                    # Re-check loss <= pkts after restoring spkts/dpkts
                    for loss_name, pkt_name in (("sloss", "spkts"), ("dloss", "dpkts")):
                        li, pi = self._idx(loss_name), self._idx(pkt_name)
                        if li is not None and pi is not None:
                            x_raw[li] = min(x_raw[li], x_raw[pi])

        # 3. Return in standardized space (re-enforce exact immutable std coords)
        out_std = self.raw_to_std(x_raw)
        for idx in self.immutable_indices:
            out_std[idx] = orig_std[idx]
        # Final projection after rounding, derived recomputation and storage cast.
        # Reject the entire move if clipping would break coupled/discrete fields.
        final = out_std.astype(np.float32)
        if np.max(np.abs(final.astype(np.float64) - orig_std)) <= eps:
            return final
        return np.asarray(x_orig_std).ravel().copy()

    def validate_std(
        self,
        x_orig_std: np.ndarray,
        x_cand_std: np.ndarray,
        tol: float = 1e-3,
    ) -> Tuple[bool, List[str]]:
        """Check whether candidate flow satisfies domain feasibility constraints.

        Uses scale-aware tolerance for float32 round-trip precision on large-magnitude
        fields such as TCP sequence numbers (stcpb/dtcpb ~ 1e9) and bitrates (~1e8).
        """
        violations: List[str] = []
        orig_raw = self.std_to_raw(np.asarray(x_orig_std, dtype=np.float64).ravel())
        cand_raw = self.std_to_raw(np.asarray(x_cand_std, dtype=np.float64).ravel())

        # Check immutable fields unchanged
        for idx in self.immutable_indices:
            if abs(cand_raw[idx] - orig_raw[idx]) > max(tol, 1e-5 * self.scaler_scale[idx]):
                violations.append(f"immutable_changed:{self.feature_names[idx]}")
                break

        # Check non-negativity, hard bounds, and integer validity
        for idx in self.numeric_indices:
            val = float(cand_raw[idx])
            scale_tol = max(tol, 1e-5 * float(self.scaler_scale[idx]))
            if not np.isfinite(val):
                violations.append(f"non_finite:{self.feature_names[idx]}")
                continue
            if val < -scale_tol:
                violations.append(f"negative:{self.feature_names[idx]}")
            name = self.feature_names[idx].lower()
            if name in HARD_BOUNDS:
                hlo, hhi = HARD_BOUNDS[name]
                if val < hlo - scale_tol or val > hhi + scale_tol:
                    violations.append(f"hard_bound:{name}")
            if self.numeric_raw_dtypes.get(idx) == "int":
                int_tol = max(0.05, 1e-5 * float(self.scaler_scale[idx]))
                if abs(val - round(val)) > int_tol:
                    violations.append(f"non_integer:{name}")

        # Loss <= pkts
        for loss_name, pkt_name in (("sloss", "spkts"), ("dloss", "dpkts")):
            li, pi = self._idx(loss_name), self._idx(pkt_name)
            if li is not None and pi is not None:
                if cand_raw[li] > cand_raw[pi] + 0.5:
                    violations.append(f"loss_gt_pkts:{loss_name}")

        return (len(violations) == 0, violations)
