"""Summarize archived TM1 rows only. Run from the repository root."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("results/repair3")
OUT = Path("results/round4")
ARMS = ("protocol", "numeric", "fataki")
KEY = ["eps", "model", "explainer", "seed", "sample", "cluster"]


def paired(rows):
    a = rows.loc[rows.arm.isin(ARMS)].copy()
    if a.empty or a[KEY].isna().any().any() or a.duplicated(KEY + ["arm"]).any():
        raise ValueError("Missing or duplicate observation key")
    if not a.query_candidates.eq(6).all() or not a.preserved.eq(1).all():
        raise ValueError("Unexpected proposal count or label change")
    if (not np.isfinite(a[["radius", "ami", "eps"]]).all().all()
            or not a.ami.between(0, np.nextafter(1., 2.)).all() or not a.radius.between(0, a.eps).all()):
        raise ValueError("Invalid measurement")
    p = a.pivot(index=KEY, columns="arm", values=["radius", "ami", "query_candidates"])
    if set(a.arm) != set(ARMS) or p.isna().any().any():
        raise ValueError("Incomplete arm pairing")
    p.columns = [f"{metric}_{arm}" for metric, arm in p.columns]
    return p.reset_index()


def summarize(g, limit):
    gap = (g.radius_protocol - g.radius_numeric).abs()
    if limit is not None:
        g = g[(g.radius_protocol > 0) & (g.radius_numeric > 0) & (gap <= limit)]
    row = dict(caliper="all" if limit is None else limit, n=len(g),
               mean_gap=gap.loc[g.index].mean())
    for arm in ARMS if limit is None else ARMS[:2]:
        r, d = g["radius_" + arm], g["ami_" + arm]
        row["queries_" + arm] = int(g["query_candidates_" + arm].sum())
        row["ami_" + arm] = d.mean()
        row["radius_" + arm] = r.mean()
        row["rate_" + arm] = d.sum() / r.sum() if r.sum() else np.nan
    return row


def report():
    totals, cells = [], []
    for name, file, n, budgets in [("UNSW", "attack", 12, [.05, .1, .25, .5, 1.]),
                                   ("CIC", "cic", 6, [.25])]:
        p = paired(pd.read_csv(ROOT / f"{file}_rows.csv", dtype={"cluster": str}))
        sizes = p.groupby(KEY[:4]).size()
        if sorted(p.eps.unique()) != budgets or len(sizes) != 45 * len(budgets) or not sizes.eq(n).all():
            raise ValueError(f"Incomplete {name} design")
        for cols, target in [(KEY[:1], totals), (KEY[:3], cells), (KEY[:4], cells)]:
            for key, g in p.groupby(cols):
                for limit in [None, .02, .01, .005]:
                    target.append(dict(dataset=name, **dict(zip(cols, key)), **summarize(g, limit)))
    OUT.mkdir(exist_ok=True)
    for name, data in [("summary", totals), ("cells", cells)]:
        pd.DataFrame(data).to_csv(OUT / f"{name}.csv", index=False, float_format="%.10g")
    lines = [r"\begin{tabular}{llrrrrrrrrr}\toprule",
             r"Data & $\epsilon$ & Gap limit & $n$ & $Q$ each & $r_P$ & $r_N$ & AMI$_P$ & AMI$_N$ & Rate$_P$ & Rate$_N$ \\\midrule"]
    for t in totals:
        if t["caliper"] in ("all", .02):
            values = [t[k] for k in ("dataset", "eps", "caliper", "n", "queries_protocol")]
            values += [f"{t[m+'_'+a]:.3f}" if pd.notna(t[m+'_'+a]) else "--"
                       for m in ("radius", "ami", "rate") for a in ARMS[:2]]
            lines.append(" & ".join(map(str, values)) + r" \\")
    (OUT / "paired.tex").write_text("\n".join(lines + [r"\bottomrule\end{tabular}", ""]))


if __name__ == "__main__":
    report()
