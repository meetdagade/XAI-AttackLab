"""From repo root, run with dataset keys 0 1 3. Public UQ RDM only."""
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

root = Path("data/netflow_v3")
root.mkdir(parents=True, exist_ok=True)
ids = {"0": "abd2f5d8-e268-4ff0-84fb-f2f7b3ca3e8f",
       "1": "343e2e8c-6e6e-4a0c-813d-a46acea1b7f4",
       "3": "4ac221b1-6bd6-42b1-bdf7-03f4fc7efb22"}


def get(url, *args):
    return subprocess.check_output(["curl.exe", "-fsS", "--retry", "4", "--max-time", "150",
                                    *args, url])


def fetch(k):
    base = "https://api.rdm.uq.edu.au/datasets/" + ids[k]
    meta = get(base + "/file-details")
    (root / (k + ".json")).write_bytes(meta)
    link = json.loads(get(base + "/download"))
    assert link["accessType"] == "OPEN" and link["canDownload"]
    url = link["url"]
    header = get(url, "-r", "0-0", "-D", "-", "-o", str(root / (k + ".probe")))
    size = int(header.lower().split(b"content-range:")[1].splitlines()[0].split(b"/")[1])
    (root / (k + ".size")).write_bytes(header)
    step = 4 * 1024**2

    def chunk(start):
        end = min(start + step, size)
        part = root / f"{k}-{start}.chunk"
        if not part.exists() or part.stat().st_size != end - start:
            data = get(url, "-r", f"{start}-{end-1}")
            assert len(data) == end - start
            part.write_bytes(data)
        return part

    with ThreadPoolExecutor(6) as pool:
        parts = list(pool.map(chunk, range(0, size, step)))
    with (root / (k + ".zip")).open("wb") as out:
        for part in parts:
            out.write(part.read_bytes())
    for part in parts:
        part.unlink()


for key in sys.argv[1:]:
    fetch(key)
