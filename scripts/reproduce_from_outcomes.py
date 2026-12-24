"""Read just the pending outcomes CSV. Paired A4 split-then-pair bootstrap."""
import argparse
import os
from pathlib import Path
for var in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[var] = '1'
import numpy as np
import pandas as pd

DEFAULT = Path(__file__).resolve().parents[1]/'results/a4/public_case_outcomes.csv'
FIELDS = 'dataset split_key case_id pair_id arm budget radius D top_five returned violation'.split()
B = 10_000


def load(path):
    x = pd.read_csv(path, keep_default_na=False, na_values={'D':['']})
    keys = FIELDS[:3]
    if (list(x) != FIELDS or len(x) != 113574 or
            x.duplicated(keys+['arm','budget','radius']).any() or
            not x.groupby(keys).pair_id.nunique().eq(1).all() or
            not x[['case_id','pair_id']].apply(lambda s:s.str.fullmatch('[A-Z]{2}')).all().all() or
            not x[FIELDS[-3:]].isin([0,1]).all().all() or
            not x.D.notna().eq(x.returned.astype(bool)).all() or
            not x.D.dropna().between(0,1).all()):
        raise ValueError('Invalid outcomes')
    return x


def reproduce(path=DEFAULT):
    x = load(path)
    central = x[(x.budget==320) & (x.radius==.1) & x.arm.isin(['N','P','C'])]
    rows = []
    for ds in ('CIC','ToN','UNSW'):
        table = central[central.dataset==ds].pivot(
            index=['split_key','pair_id','case_id'], columns='arm', values='D')[['N','P','C']]
        if table.isna().any().any() or set(table.index.get_level_values(0)) != set(range(66,81)):
            raise ValueError('Incomplete primary returns')
        pairs = table.groupby(level=[0,1]).mean()
        n = 15
        point = pairs.groupby(level=0).mean().mean().to_numpy()
        selected = np.random.default_rng(41).integers(n, size=(B,n))
        inner = np.random.default_rng([41,1])
        sums = np.zeros((B,3))
        for j, (_, q) in enumerate(pairs.groupby(level=0)):
            indices = np.nonzero(selected==j)[0]
            m = len(q)
            weights = inner.multinomial(m, np.full(m,1/m), size=len(indices))
            np.add.at(sums, indices, weights @ q.to_numpy() / m / n)
        for i, measure in enumerate(['R_int','R_cont']):
            with np.errstate(divide='ignore',invalid='ignore'):
                values = sums[:,i] / sums[:,2]
            valid = values[np.isfinite(values)]
            lo, hi, l90, h90 = np.quantile(valid,[.025,.975,.05,.95])
            rows.append(dict(dataset=ds, measure=measure, n=len(table),
                             estimate=point[i]/point[2], draws=B, nested_invalid=B-len(valid),
                             nested_lo=lo,nested_hi=hi,nested90_lo=l90,nested90_hi=h90))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path',type=Path,nargs='?',default=DEFAULT)
    print(reproduce(parser.parse_args().path).to_csv(index=False,lineterminator='\n'),end='')
