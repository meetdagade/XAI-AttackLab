"""Release checks deliberately work without the local experiments."""
from hashlib import sha256
from zipfile import ZipFile

import pytest

from scripts import reproduce


def test_archive_only(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(reproduce.ROOT / "scripts"))
    files = reproduce.snapshot(reproduce.ROOT)
    reproduce.ratios(files)
    reproduce.rebuild(files)
    target = tmp_path / "release.zip"
    reproduce.package(files, target)
    with ZipFile(target) as archive:
        assert set(archive.namelist()) == {"XAI-AttackLab/" + name for name in files}
        assert all(archive.read("XAI-AttackLab/" + name) == data for name, data in files.items())


@pytest.mark.parametrize("name", [
    "results/a3/p1_acceptance.csv", "results/a2/boundary.json",
    "results/repair3/vectors/example.npz", "results/raw/log.csv", "data/0.zip", "../outside",
])
def test_excluded_paths(tmp_path, name):
    (tmp_path / "SHA256SUMS").write_text(f"{'0'*64}  {name}\n")
    with pytest.raises(ValueError, match="release path"):
        reproduce.snapshot(tmp_path)


def test_newlines_and_corruption(tmp_path):
    path = tmp_path / "results/a4/ratios.csv"
    path.parent.mkdir(parents=True)
    digest = sha256(b"a\n1\n").hexdigest()
    (tmp_path / "SHA256SUMS").write_text(f"{digest}  results/a4/ratios.csv\n")
    path.write_bytes(b"a\r\n1\r\n")
    assert reproduce.snapshot(tmp_path)["results/a4/ratios.csv"] == b"a\n1\n"
    path.write_bytes(b"a\r\n2\r\n")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        reproduce.snapshot(tmp_path)
