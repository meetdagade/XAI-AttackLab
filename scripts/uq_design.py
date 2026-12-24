"""Save prospective settings and a synthetic metric unit test. No model or data."""
import json
from pathlib import Path
from fractions import Fraction

settings = dict(seeds=list(range(41, 51)), partitions=[60, 20, 20], queries=320, batches=20, width=16,
                radius=0.1, k=5, repeats=20, alpha=0.05, practical=0.05,
                rope=[-0.02, 0.02], posterior=0.95, bootstrap=10000, cases=200,
                forest_trees=300, depths=[12, None], hidden=[64, 32],
                epochs=[10, 20], batch=256, learning_rate=0.001,
                background=100, lime_draws=2000, ig_steps=64, endpoint="binary",
                scout_cap=300000, eligibility=0.99, duration_ms=120000,
                prior_mean=0, prior_sd=1, tau_scale=0.1, tau_sensitivity_factor=2)


def describe(values):
    total = sum(map(abs, values))
    mass = [Fraction(abs(v), total or 1) for v in values] + [Fraction(total == 0)]
    order = sorted(range(len(values)), key=lambda i: (-abs(values[i]), i))
    top = [chr(65+i) for i in order if values[i]][:settings["k"]]
    return dict(values=values, mass=list(map(str, mass)), top=top)


examples = [describe(x) for x in ([4, -2, 1, 1, 1, 1], [4, -2, 1, 1, 0, 2], [0]*6)]
pairs = []
for i, j in [(0, 1), (0, 2), (2, 2)]:
    a, b = examples[i], examples[j]
    tv = sum(abs(Fraction(x)-Fraction(y)) for x, y in zip(a["mass"], b["mass"])) / 2
    pairs.append(dict(pair=[i, j], drift=str(tv), changed=set(a["top"]) != set(b["top"])))
Path("data/netflow_v3/design.json").write_text(json.dumps(
    dict(settings=settings, examples=examples, comparisons=pairs), indent=2))
