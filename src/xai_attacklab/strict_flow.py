"""Strict raw-space tabular flow constraints for the repair-round experiments.

Float64 raw vectors preserve integer counters (including TCP sequence numbers).
The model receives a separately encoded float32 vector. Load denominators are a
specified whole-flow-duration approximation to direction-specific Argus timing.
"""
from dataclasses import dataclass

import numpy as np


DERIVED = {
    'smean': ('sbytes', 'spkts'), 'dmean': ('dbytes', 'dpkts'),
    'rate': ('spkts', 'dpkts', 'dur'),
    'sload': ('sbytes', 'spkts', 'dur'), 'dload': ('dbytes', 'dpkts', 'dur'),
    'tcprtt': ('synack', 'ackdat'),
}
# Restrict control to source-side traffic quantities. Context and destination
# measurements are immutable, except algebraically dependent observations.
MUTABLE = {'dur', 'spkts', 'sbytes', 'sloss', 'sinpkt', 'sjit'}
HARD = {'sttl': 255, 'dttl': 255, 'swin': 65535, 'dwin': 65535,
        'stcpb': 2**32-1, 'dtcpb': 2**32-1, 'is_sm_ips_ports': 1}


def identities(values, index, profile="unsw"):
    """Return exact float64 algebraic values for supported identities."""
    x = lambda name: values[..., index[name]]
    out = {}
    for target, sources in DERIVED.items():
        if target not in index or any(s not in index for s in sources):
            continue
        if target.endswith('mean'):
            byte, pkt = map(x, sources)
            mean = np.divide(byte, pkt, out=np.zeros_like(byte), where=pkt>0)
            out[target] = np.floor(mean + .5) if profile == "unsw" else mean
        elif target == 'tcprtt':
            out[target] = x('synack') + x('ackdat')
        elif target == 'rate':
            dur = x('dur')
            out[target] = np.divide(x('spkts') + x('dpkts') - (1 if profile == 'unsw' else 0), dur,
                                    out=np.zeros_like(dur), where=dur>0)
        else:
            byte, pkt, dur = map(x, sources)
            if profile == "unsw":
                out[target] = np.divide(8*byte*np.maximum(pkt-1, 0), pkt*dur,
                                        out=np.zeros_like(dur), where=(pkt>0)&(dur>0))
            else:
                out[target] = np.divide(8*byte, dur, out=np.zeros_like(dur), where=dur>0)
    return out


def canonicalize(values, index, profile="unsw"):
    out = np.array(values, dtype=np.float64, copy=True)
    for name, val in identities(out, index, profile).items():
        out[..., index[name]] = val
    return out


@dataclass
class StrictFlowEngine:
    names: list
    mean: np.ndarray
    scale: np.ndarray
    low: np.ndarray
    high: np.ndarray
    integer: np.ndarray
    mutable: np.ndarray
    immutable: np.ndarray
    categorical: np.ndarray
    profile: str = "unsw"

    @classmethod
    def from_bundle(cls, bundle, profile="unsw"):
        names = bundle.feature_names
        index = bundle.feature_index
        derived = {index[name] for name, sources in DERIVED.items()
                   if name in index and all(s in index for s in sources)}
        mutable = np.array([i for i,n in enumerate(names) if n in MUTABLE], dtype=int)
        immutable = np.array([i for i in range(len(names)) if i not in derived and i not in mutable], dtype=int)
        lo = np.zeros(len(names)); hi = np.ones(len(names))
        lo[bundle.numeric_indices] = np.maximum(0, bundle.numeric_raw_mins)
        hi[bundle.numeric_indices] = bundle.numeric_raw_maxs
        for n, bound in HARD.items():
            if n in index:
                hi[index[n]] = min(hi[index[n]], bound)
        integer = np.array([i for i,d in bundle.numeric_raw_dtypes.items() if d in ('int','binary')], dtype=int)
        return cls(names, bundle.scaler_mean, bundle.scaler_scale, lo, hi, integer,
                   mutable, immutable, np.array(bundle.categorical_indices, dtype=int), profile)

    @property
    def index(self):
        return {n:i for i,n in enumerate(self.names)}

    def encode(self, raw):
        return ((raw-self.mean)/self.scale).astype(np.float32)

    def validate(self, original, candidate, eps):
        """Validate the entire archived raw vector and encoded model budget."""
        x = np.asarray(candidate, dtype=np.float64)
        original = np.asarray(original, dtype=np.float64)
        violations = []
        if x.shape != self.mean.shape or original.shape != x.shape or not np.isfinite(x).all():
            return ['shape_or_nonfinite']
        if np.any(x[self.immutable] != original[self.immutable]):
            violations.append('immutable')
        if np.any(x < self.low) or np.any(x > self.high):
            violations.append('bounds')
        if np.any(x[self.integer] != np.floor(x[self.integer])):
            violations.append('integer')
        if np.any(~np.isin(x[self.categorical], [0,1])):
            violations.append('category')
        for prefix in ('proto_', 'service_', 'state_'):
            group = [i for i in self.categorical if self.names[i].startswith(prefix)]
            if group and x[group].sum() != 1:
                violations.append(prefix+'onehot')
        idx = self.index
        for direction in ('s','d'):
            p,b,l = (idx.get(direction+n) for n in ('pkts','bytes','loss'))
            if p is not None and b is not None:
                if (self.profile == "unsw" and x[b] < x[p]) or (x[p]==0 and x[b]!=0):
                    violations.append(direction+'packet_byte')
            if p is not None and l is not None and x[l]>x[p]:
                violations.append(direction+'loss')
        for name, expected in identities(x, idx, self.profile).items():
            if x[idx[name]] != expected:
                violations.append('identity:'+name)
        if np.max(np.abs(self.encode(x).astype(np.float64)-self.encode(original))) > eps:
            violations.append('budget')
        return violations

    def project(self, original, proposal_std, eps):
        """Project a move; return None when even the unchanged anchor is invalid."""
        original = np.asarray(original, dtype=np.float64)
        if self.validate(original, original, eps):
            return None
        target = np.asarray(proposal_std, dtype=np.float64)*self.scale+self.mean
        delta = np.clip(target-original, -eps*self.scale, eps*self.scale)
        for alpha in (1., .5, .25, .125, .0625, .03125, .015625, 0.):
            x = original.copy()
            x[self.mutable] = np.clip(original[self.mutable]+alpha*delta[self.mutable],
                                      self.low[self.mutable], self.high[self.mutable])
            # Rounded raw integers, no clipping of algebraic children.
            x[self.integer] = np.round(x[self.integer])
            x = canonicalize(x, self.index, self.profile)
            if not self.validate(original,x,eps):
                return x
        return None
