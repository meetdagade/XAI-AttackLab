import pandas as pd
import pytest

from scripts import archived_pairs as archive


def rows():
    return pd.DataFrame([
        dict(eps=.25, model="m", explainer="e", seed=1, sample=i, cluster=str(i),
             arm=arm, query_candidates=6, preserved=1, ami=d, radius=r)
        for i, (r, d) in enumerate([(0., 0.), (.125, .25), (.25, .125)])
        for arm in archive.ARMS
    ])


@pytest.mark.parametrize("fault", ["duplicate", "missing", "queries", "radius", "label"])
def test_bad_rows(fault):
    a = rows()
    if fault == "duplicate":
        a = pd.concat([a, a.iloc[:1]])
    elif fault == "missing":
        a = a.iloc[1:]
    else:
        a.loc[0, dict(queries="query_candidates", radius="radius", label="preserved")[fault]] = 2
    with pytest.raises(ValueError):
        archive.paired(a)


def test_paired_rates():
    p = archive.paired(rows())
    all_rows = archive.summarize(p, None)
    assert all_rows["queries_fataki"] == 18
    assert all_rows["rate_protocol"] == 1
    assert archive.summarize(p, .02)["n"] == 2
    p.loc[1, "radius_numeric"] = .16
    assert archive.summarize(p, .02)["n"] == 1
    empty = archive.summarize(p.iloc[:1], .02)
    assert empty["n"] == 0 and pd.isna(empty["rate_numeric"])


def test_reproduce(monkeypatch, tmp_path):
    if not archive.ROOT.exists():
        pytest.skip("Requires local historical attack and CIC case logs")
    expected = archive.OUT
    monkeypatch.setattr(archive, "OUT", tmp_path)
    archive.report()
    for name in ("summary.csv", "cells.csv", "paired.tex"):
        assert (expected / name).read_text() == (tmp_path / name).read_text()


def test_archived_threshold_transitions():
    path = archive.ROOT / "monitor_final_rows.csv"
    if not path.exists():
        pytest.skip("Requires local historical monitor rows")
    a = pd.read_csv(path, low_memory=False)
    p = a[a.condition == "adaptive"].pivot(
        index=archive.KEY[1:], columns="adaptive_weight",
        values=["score", "score_0.05", "radius", "ami"])
    assert len(p) == 540 and p.notna().all().all()
    flags = p.score > p["score_0.05"]
    assert flags.sum().to_dict() == {0: 15, 1: 14, 4: 12}
    assert not flags.loc[~flags[0]].any().any()
    assert (p.ami.sum() / p.radius.sum()).round(3).to_dict() == {0: .593, 1: .594, 4: .595}
