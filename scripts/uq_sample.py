"""Count both labels on the full CSV, sample within joint strata."""
import sys
import json
import hashlib
import zipfile
from array import array
from collections import defaultdict
from pathlib import Path
import numpy as np

root = Path("data/netflow_v3")
seed = 20261220
cap = 300000


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sample(key):
    path = root / f"{key}.zip"
    out = root / f"{key}.csv"
    with zipfile.ZipFile(path) as z:
        info = max(z.infolist(), key=lambda i: i.file_size)
        manifest = z.read(next(x for x in z.namelist() if x.endswith("/manifest-sha1.txt"))).decode()
        sha = hashlib.sha1()
        strata = defaultdict(lambda: array("I"))
        with z.open(info) as f:
            header = f.readline()
            sha.update(header)
            assert header.strip().endswith(b",Label,Attack"), header
            width = header.count(b",")
            for n, row in enumerate(f, 1):
                sha.update(row)
                assert row.count(b",") == width and b'"' not in row, (n, row)
                strata[tuple(row.rstrip(b"\r\n").rsplit(b",", 2)[1:])].append(n)
        assert sha.hexdigest() in manifest
        rng = np.random.default_rng(seed)
        keys = sorted(strata)
        counts = np.array([len(strata[s]) for s in keys])
        # Guarantee representation, allocate remaining seats by largest remainder.
        seats = min(n, cap) - len(keys)
        quota = (counts - 1) * seats / (n - len(keys))
        alloc = 1 + quota.astype(int)
        alloc[np.argsort(-(quota % 1), kind="stable")[:min(n, cap)-alloc.sum()]] += 1
        chosen = np.sort(np.concatenate([rng.choice(np.asarray(strata[s]), a, replace=False)
                                        for s, a in zip(keys, alloc)]))
        np.save(root / f"{key}.rows.npy", chosen)
        with z.open(info) as f, out.open("wb") as dest:
            dest.write(f.readline())
            it = iter(chosen.tolist())
            target = next(it)
            for i, row in enumerate(f, 1):
                if i == target:
                    dest.write(row)
                    target = next(it, None)
        assert target is None
        result = dict(seed=seed, numpy=np.__version__, zip_bytes=path.stat().st_size,
                      zip_sha256=digest(path), member=info.filename, csv_bytes=info.file_size,
                      sha1=sha.hexdigest(), sample_sha256=digest(out), rows=n,
                      labels=[[b.decode(), a.decode(), int(c), int(m)]
                              for (b, a), c, m in zip(keys, counts, alloc)])
        (root / f"{key}.sample.json").write_text(json.dumps(result, indent=2))


for k in sys.argv[1:]:
    sample(k)
