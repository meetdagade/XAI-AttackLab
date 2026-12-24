"""Regenerate both Markdown evidence tables from local audit outputs."""
import json
from pathlib import Path

root = Path("data/netflow_v3")
keys = ["0", "3", "1"]
names = ["UNSW", "CIC", "ToN"]


def read(suffix):
    return [json.loads((root / (k + suffix + ".json")).read_text()) for k in keys]


def table(head, rows):
    def line(row):
        return "| " + " | ".join(map(str, row)) + " |"
    return "\n".join([line(head), line(["---"] * len(head)), *map(line, rows)])


meta, samples, audits = map(read, ["", ".sample", ".audit"])
scout = ["""# UQ NetFlow v3 data scout

The [UQ portal](https://staff.itee.uq.edu.au/marius/NIDS_datasets/) links NF-UNSW-NB15-v3, NF-CSE-CIC-IDS2018-v3 and NF-ToN-IoT-v3. The middle link resolves to NF-CICIDS2018-v3 in Research Data Manager. Cite [Luay et al.](https://arxiv.org/abs/2503.04404) as requested by UQ.

All archives downloaded anonymously. Each RDM record reports OPEN access and [Permitted Re-Use with Commercial Use Restriction](https://guides.library.uq.edu.au/deposit_your_data/terms_and_conditions). Keep raw data, addresses and examples local. Check the linked terms before redistribution or commercial use. Download links below return JSON with an expiring signed archive URL. No manual fetch needed."""]
for name, k, m, s, a in zip(names, keys, meta, samples, audits):
    assert m["accessType"] == "OPEN" and m["datasetLicense"]["title"] in scout[0]
    assert sum(r[2] for r in s["labels"]) == s["rows"]
    assert sum(r[3] for r in s["labels"]) == a["rows"]
    u = m["uuid"]
    api = "https://api.rdm.uq.edu.au/datasets/" + u
    scout.append(f"""## {name} (local key {k})

[{m['name']}](https://rdm.uq.edu.au/files/{u}) · [metadata]({api}/file-details) · [download]({api}/download) · [eSpace](https://espace.library.uq.edu.au/view/{m['espacePid']})

- ZIP {s['zip_bytes']:,} bytes, SHA-256 `{s['zip_sha256']}`
- `{s['member']}` ({s['csv_bytes']:,} bytes), verified BagIt SHA-1 `{s['sha1']}`
- Sample SHA-256 `{s['sample_sha256']}`""")
    rows = s["labels"]
    for j, field in enumerate(["Label", "Attack"]):
        assert all(sum(r[3] for r in rows if r[j] == val) == n
                   for val, n in a[field]["counts"].items())
    totals = [[b, "Subtotal", *[sum(r[i] for r in rows if r[0] == b) for i in (2, 3)]]
              for b in sorted({r[0] for r in rows})]
    scout.append(table(["Label", "Attack", "Full CSV", "Sample"],
                       rows + totals + [["All", "Total", s["rows"], a["rows"]]]))

scout.append("""## Sample integrity

The UNSW sample contains missing values and infinities in the per-second byte fields. Neither other sample has incomplete rows. No full predictor vector crossed a label boundary in these samples. Removing identifiers can change that result.

Counts above come from CSV records. The portal summary can differ. Compare the UNSW Analysis and Shellcode rows with the portal. Each large archive was scanned in full. Within each dataset, reserve one slot per joint label then distribute the rest proportionally to remaining counts by largest remainder, breaking ties in sorted label order. Draw without replacement and restore source order. All diagnostics below use these samples before cleaning. Sparse strata are overrepresented slightly. Sample duplicate counts do not estimate full-file totals.

Group by exact equality of all parsed predictors including IPs and both timestamps, excluding only Label and Attack. Missing keys group together. Excess counts occurrences after the first. A collision is a distinct vector with multiple values of the indicated target. Rows count all records in those groups.""")
scout.append(table(["Sample", "Repeated vectors", "Excess", "Label collisions", "Rows", "Attack collisions", "Rows", "Missing cells"],
                   [[name, a["repeated_vectors"], a["duplicates"], a["Label"]["collisions"],
                     a["Label"]["rows"], a["Attack"]["collisions"], a["Attack"]["rows"],
                     sum(a["missing"].values())] for name, a in zip(names, audits)]))
assert all(a["columns"] == audits[0]["columns"] for a in audits)
scout.append("An independent byte comparison retains the original CSV predictor tokens. Joint collisions distinguish either label. Incomplete rows have a missing cell or infinity. Infinity is counted separately from missing values.")
scout.append(table(["Sample", "Byte excess", "Binary collisions", "Joint collisions", "Incomplete rows"],
                   [[name, *a["lexical"], a["incomplete"]] for name, a in zip(names, audits)]))
scout.append("### CSV order, inferred pandas dtype / missing / infinite")
scout.append(table(["Column", *names], [[c, *[f"{a['types'][c]} / {a['missing'][c]} / {a['infinities'].get(c, 0)}" for a in audits]]
                                       for c in audits[0]["columns"]]))
scout.append(f"""## Reproduce from the repository root

Use Windows curl.exe and the project Python environment with NumPy {samples[0]['numpy']} and pandas {audits[0]['pandas']}. Sampling uses default_rng seed {samples[0]['seed']} per dataset. The fetch script uses byte ranges for resumability. A single complete GET also works.

```powershell
.venv/Scripts/python -B scripts/uq_fetch.py 0 1 3
.venv/Scripts/python -B scripts/uq_sample.py 0 1 3
.venv/Scripts/python -B scripts/uq_audit.py 0 1 3
.venv/Scripts/python -B scripts/uq_reports.py
```

Under gitignored `data/netflow_v3/`, each key prefixes RDM metadata (.json), archive (.zip), sample (.csv), one-based data record numbers (.rows.npy), full counts and hashes (.sample.json), and diagnostics (.audit.json). The sampler checks field counts and fails on quoted records or a changed label suffix. Verify hashes before comparing reruns.""")
Path("DATA_SCOUT.md").write_text("\n\n".join(scout)+"\n", encoding="utf8")

checks = []
for test in audits[0]["tests"]:
    results = [a["tests"][test] for a in audits]
    cells = [f"{r['passed']/r['n']:.5%} ({r['fail']}/{r['n']})" for r in results]
    eligible = all(100*r["passed"] >= 99*r["n"] > 0 for r in results)
    checks.append([test, *cells, "yes" if eligible else "no"])
intro = """# Real-flow invariant audit

**Decision.** Reject duration equality, both directional IAT chains and the histogram bound as shared hard constraints. The duration ceiling clears the gate but fails on observed flows. Keep it and the application port proxies diagnostic. The added timestamp ordering, positive packet count and ICMP decomposition show no observed exceptions.

Each cell gives pass percentage and **failures / evaluated rows** on the unmodified stratified sample in [DATA_SCOUT.md](DATA_SCOUT.md), including benign and malicious flows and repeats. Eligibility requires at least 99% separately everywhere using integer counts. A rare exception still falsifies an exact identity. Eligibility alone does not establish protocol semantics.

Duration means FLOW_DURATION_MILLISECONDS, start and end use the matching millisecond fields. Comparisons are exact, including IAT averages. Packets = IN_PKTS + OUT_PKTS. The sum uses all NUM_PKTS_ columns. The ICMP decomposition follows UQ's bundled NetFlow_v3_Features.csv. TCP flags use bitwise OR.

Off-protocol tests use only rows outside the gate. TCP is PROTOCOL 6. DNS and FTP control use either endpoint port 53 and 21 respectively, following the [IANA protocol](https://www.iana.org/assignments/protocol-numbers/protocol-numbers.xhtml) and [service](https://www.iana.org/assignments/service-names-port-numbers/service-names-port-numbers.xhtml) registries. These ports are proxies. Nonstandard ports and multiplexing can break them. No unverified L7_PROTO mapping is assumed. Joint checks require every listed field in the group to be zero.

"""
tail = """
## Inspect failures

For each local key under `data/netflow_v3/`, .failures.npz maps each exact table label to every failing source record number. The .examples.csv file retains the first five available failures per relation with the full row and source_record. Empty arrays mean no observed failures. Source numbers exclude the header. No exceptions were repaired. See [the plan](ANALYSIS_PLAN.md) for the narrower frozen set and how exceptions enter denominators.
"""
Path("INVARIANT_CHECK.md").write_text(intro + table(["Relation", *names, "Eligible"], checks)
                                      + "\n" + tail, encoding="utf8")
