"""Profile sampled CSVs and retain all failure indices and example records."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

root = Path("data/netflow_v3")


def audit(k):
    d = pd.read_csv(root / f"{k}.csv", low_memory=False, float_precision="round_trip")
    ids = np.load(root / f"{k}.rows.npy")
    assert len(ids) == len(d)
    d.index = pd.Index(ids, name="source_record")
    features = d.drop(columns=["Label", "Attack"])
    numeric = d.select_dtypes(include="number")
    infinite = np.isinf(numeric)
    with (root / f"{k}.csv").open("rb") as source:
        next(source)
        raw = {}
        for line in source:
            vector, label, family = line.rstrip(b"\r\n").rsplit(b",", 2)
            raw.setdefault(vector, set()).add((label, family))
    lexical = [len(d)-len(raw), sum(len({pair[0] for pair in v}) > 1 for v in raw.values()),
               sum(len(v) > 1 for v in raw.values())]
    del raw
    groups = features.groupby(list(features), sort=False, dropna=False).ngroup()
    sizes = groups.value_counts()
    summary = dict(lexical=lexical, infinities=infinite.sum().to_dict(),
                   incomplete=int((d.isna().any(axis=1) | infinite.any(axis=1)).sum()),
                   pandas=pd.__version__, rows=len(d), columns=list(d),
                   types=d.dtypes.astype(str).to_dict(), missing=d.isna().sum().to_dict(),
                   duplicates=int(len(d)-len(sizes)), repeated_vectors=int((sizes > 1).sum()))
    for col in ["Label", "Attack"]:
        distinct = d[col].groupby(groups).nunique(dropna=False)
        summary[col] = dict(collisions=int((distinct > 1).sum()),
                            rows=int(sizes[distinct > 1].sum()),
                            counts=d[col].value_counts(dropna=False).to_dict())
    tests, failures, examples = {}, {}, []

    def check(name, ok, gate=None):
        if gate is not None:
            ok = ok[gate]
        bad = ok.index[~ok.fillna(False)]
        tests[name] = dict(n=len(ok), fail=len(bad), passed=len(ok)-len(bad))
        failures[name] = bad.to_numpy()
        if len(bad):
            examples.append(d.loc[bad[:5]].assign(relation=name))

    duration = d.FLOW_DURATION_MILLISECONDS
    delta = d.FLOW_END_MILLISECONDS - d.FLOW_START_MILLISECONDS
    check("duration = end - start", duration == delta)
    check("start <= end", delta >= 0)
    check("duration <= 120000 ms", duration <= 120000)
    check("SHORTEST_FLOW_PKT <= LONGEST_FLOW_PKT", d.SHORTEST_FLOW_PKT <= d.LONGEST_FLOW_PKT)
    check("MIN_IP_PKT_LEN <= MAX_IP_PKT_LEN", d.MIN_IP_PKT_LEN <= d.MAX_IP_PKT_LEN)
    check("MIN_TTL <= MAX_TTL", d.MIN_TTL <= d.MAX_TTL)
    for direction in ["SRC_TO_DST", "DST_TO_SRC"]:
        p = direction + "_IAT_"
        check(p + "MIN <= AVG <= MAX", d[p+"AVG"].between(d[p+"MIN"], d[p+"MAX"]))
    retrans = list(d.filter(regex="^RETRANSMITTED_"))
    for c in retrans:
        total = c.removeprefix("RETRANSMITTED_")
        check(c + " <= " + total, d[c] <= d[total])
    check("TCP_FLAGS = bitwise OR of client and server",
          d.TCP_FLAGS == (d.CLIENT_TCP_FLAGS | d.SERVER_TCP_FLAGS))
    ports = d[["L4_SRC_PORT", "L4_DST_PORT"]]
    gates = [
        ("TCP", d.PROTOCOL != 6, list(d.filter(regex="TCP_")) + retrans),
        ("DNS", ~ports.eq(53).any(axis=1), list(d.filter(regex="^DNS_"))),
        ("FTP", ~ports.eq(21).any(axis=1), ["FTP_COMMAND_RET_CODE"])]
    for protocol, mask, fields in gates:
        for field in fields:
            check("off " + protocol + " zero " + field, d[field].eq(0), mask)
        check("off " + protocol + " all zero", d[fields].eq(0).all(axis=1), mask)
    packets = d.IN_PKTS + d.OUT_PKTS
    buckets = d.filter(regex="^NUM_PKTS_")
    assert len(buckets.columns) == 5
    check("bucket sum <= packets", buckets.sum(axis=1, skipna=False) <= packets)
    check("packets > 0", packets > 0)
    check("ICMP_TYPE // 256 = ICMP_IPV4_TYPE", d.ICMP_TYPE // 256 == d.ICMP_IPV4_TYPE)
    summary["tests"] = tests
    np.savez_compressed(root / f"{k}.failures.npz", **failures)
    if examples:
        pd.concat(examples).to_csv(root / f"{k}.examples.csv")
    (root / f"{k}.audit.json").write_text(json.dumps(summary, indent=2))


for key in sys.argv[1:]:
    audit(key)
