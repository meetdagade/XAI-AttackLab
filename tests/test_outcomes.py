import numpy as np
import pandas as pd
import pytest
from scripts.reproduce_from_outcomes import DEFAULT, reproduce, load

pytestmark = pytest.mark.skipif(not DEFAULT.exists(),reason='Pending author approval, aggregate ZIP only')
BASE = DEFAULT.parent


def test_primary_intervals():
    keys = ['dataset','measure']
    ref = pd.read_csv(BASE/'ratios.csv').query("period=='A4'").set_index(keys).sort_index()
    got = reproduce().set_index(keys).sort_index()
    assert got.index.equals(ref.index)
    for col in got.columns:
        # Randomized pair order changes the assignment of bootstrap multiplicities.
        tol = .015 if col.startswith('nested') and col!='nested_invalid' else 1e-10
        np.testing.assert_allclose(got[col],ref[col],atol=tol,rtol=0)


def test_every_split_cell():
    x = load(DEFAULT).rename(columns={'split_key':'seed','top_five':'event','violation':'violations'})
    x.arm = x.arm.map(dict(zip('PNFCER',['PGD','PGDnumeric','PGDnumeric-frozen-blocks',
                                         'CAPGD','CAPGD-extended','RS+repair'])))
    primary = x[(x.radius==.1)&(x.budget==320)]
    other = x.drop(primary.index)
    ids = ['dataset','seed','case_id','pair_id']
    assert other.groupby(ids).size().eq(40).all()
    central = primary.merge(other[ids].drop_duplicates(),on=ids)
    strength = pd.concat([other,central[central.arm!='CAPGD-extended']])
    keys = ['dataset','seed','budget','radius','arm']
    for stage,data in [('primary',primary),('strength',strength)]:
        ref = pd.read_csv(BASE/f'{stage}_arm_splits.csv').set_index(keys).sort_index()
        g = data.groupby(keys)
        sums = g[['returned','violations']].sum().assign(n=g.size())
        avg = data.groupby(keys+['pair_id'])[['D','event']].mean().groupby(keys).mean()
        got = sums.join(avg)
        assert got.index.equals(ref.index)
        np.testing.assert_allclose(got,ref[got.columns],atol=1e-10,rtol=0)
