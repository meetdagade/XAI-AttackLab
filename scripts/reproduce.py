"""Offline A4 replication and allowlisted release export. Standard library by default."""
import argparse
import csv
import hashlib
import io
import math
import re
from contextlib import chdir
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "SHA256SUMS"
SUMMARY = "RESULTS_SUMMARY_A4.md"
A4 = "results/a4/"


def canonical(path):
    return path.read_bytes().replace(b"\r\n", b"\n")


def snapshot(root):
    """Read only reviewed paths. Never discover release files by scanning the checkout."""
    files = {MANIFEST: canonical(root / MANIFEST)}
    for line in files[MANIFEST].decode("utf-8").splitlines():
        digest, name = line.split("  ", 1)
        if (not re.fullmatch(r"[a-zA-Z0-9_.-]+(?:/[a-zA-Z0-9_.-]+)*", name)
                or ".." in name or name in files
                or not re.fullmatch(
                    r"[\w.-]+|scripts/[\w.-]+\.py|src/xai_attacklab/\w+\.py|tests/test_\w+\.py"
                    r"|results/(?:summary|build1|a2|a3|a4(?:/unsw)?)/[\w.-]+\.(?:csv|jsonl?|md)", name)
                or name in {"results/a3/p1_acceptance.csv", "results/a2/boundary.json"}):
            raise ValueError(f"Invalid or duplicate release path {name}")
        path = root / name
        if path.resolve() != path.absolute():
            raise ValueError(f"Linked release path {name}")
        data = canonical(path)
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"SHA-256 mismatch for {name}")
        files[name] = data
    return files


def ratios(files):
    """Ratio of equally weighted split means on complete paired primary returns."""
    def rows(name):
        return csv.DictReader(io.StringIO(files[A4 + name + ".csv"].decode("utf-8")))

    values = {}
    for row in rows("primary_arm_splits"):
        if row["arm"] not in {"CAPGD", "PGDnumeric", "PGD"}:
            continue
        key = row["dataset"], row["arm"], int(row["seed"])
        if key in values or row["returned"] != row["n"]:
            raise ValueError(f"Duplicate or incomplete primary split {key}")
        values[key] = float(row["D"])

    estimates = {}
    for dataset in ("CIC", "ToN", "UNSW"):
        means = {arm: fmean(values[dataset, arm, seed] for seed in range(66, 81))
                 for arm in ("CAPGD", "PGDnumeric", "PGD")}
        estimates[dataset, "R_int"] = means["PGDnumeric"] / means["CAPGD"]
        estimates[dataset, "R_cont"] = means["PGD"] / means["CAPGD"]
    if len(values) != 135:
        raise ValueError("Unexpected primary split count")
    for row in rows("table_primary"):
        dataset, measure = row["dataset"], row["measure"]
        value = estimates.pop((dataset, measure))
        label = "exploratory" if dataset == "UNSW" else "confirmatory"
        if row["label"] != label or not math.isclose(value, float(row["estimate"]), rel_tol=1e-12):
            raise ValueError(f"Primary result mismatch for {dataset} {measure}")
        print(f"{dataset:4}  {measure:6}  {value:.4f}  {label}")
    if estimates:
        raise ValueError("Incomplete primary table")


def rebuild(files):
    """Run the original reporting code without access to the checkout's data directory."""
    if not __debug__:
        raise RuntimeError("Disable Python optimization for evidence checks")
    from a4_handoff import make_tables, factbook
    from a4_summary import summary
    from a4_check_handoff import verify

    outputs = {name for name in files if name.startswith((A4 + "fig_", A4 + "table_"))}
    outputs.update({SUMMARY, A4 + "paper_facts.json", A4 + "fact_checks.csv"})
    with TemporaryDirectory() as folder, chdir(folder):
        for name, data in files.items():
            if name.startswith("results/") and name not in outputs:
                path = Path(name)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
        make_tables()
        factbook()
        summary()
        verify()
        for name in sorted(outputs):
            if canonical(Path(name)) != files[name]:
                raise ValueError(f"Regenerated file differs from archive: {name}")
    print(f"Matched {len(outputs)} regenerated files (LF normalized)")


def pending(files):
    if __package__:
        from .release_guard import OUTCOMES, PENDING, NOTICE
    else:
        from release_guard import OUTCOMES, PENDING, NOTICE
    result = {**files, OUTCOMES: canonical(ROOT/OUTCOMES), PENDING: NOTICE}
    result[MANIFEST] = ''.join(f'{hashlib.sha256(data).hexdigest()}  {name}\n'
                               for name, data in sorted(result.items()) if name != MANIFEST).encode()
    return result


def package(files, destination):
    if __package__:
        from .release_guard import guard
    else:
        from release_guard import guard
    guard(files)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(destination, "x") as archive:
        for name, data in sorted(files.items()):
            archive.writestr(ZipInfo("XAI-AttackLab/" + name), data, compress_type=ZIP_DEFLATED)
    print(f"Wrote {destination} ({len(files)} files including the manifest)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true", help="Rebuild and verify the complete A4 handoff")
    parser.add_argument("--zip", type=Path, help="Create a new release ZIP after rebuilding")
    parser.add_argument('--pending-outcomes', action='store_true', help='Local author review only')
    args = parser.parse_args()
    files = snapshot(ROOT)
    print(f"Verified {len(files)-1} SHA-256 checksums (LF normalized)")
    ratios(files)
    if args.rebuild or args.zip:
        rebuild(files)
    if args.zip:
        if args.pending_outcomes:
            files = pending(files)
        elif 'PENDING_AUTHOR_APPROVAL.md' in files:
            parser.error('Use a clean aggregate inventory or explicitly request --pending-outcomes')
        package(files, args.zip)


if __name__ == "__main__":
    main()
