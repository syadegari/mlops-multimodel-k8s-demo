"""Reduce request observations by phase, with completions assigned by finish time."""
import argparse
from collections import Counter
import csv
import gzip
import json
import math
from pathlib import Path


def percentile(values, p):
    if values:
        return sorted(values)[math.ceil(len(values)*p)-1]


def load(run):
    phases = json.loads((run / "schedule.json").read_text())
    with gzip.open(run / "requests.csv.gz", "rt") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in ("scheduled", "sent", "finished"):
            row[key] = float(row[key]) if row[key] else None
    start = min(r["scheduled"] for r in rows) - sum(
        p["seconds"] for p in phases[:next(i for i,p in enumerate(phases) if p["classifier"] or p["lm"])]
    )
    return phases, rows, start


def summarize(run):
    phases, rows, start = load(run)
    result = []
    for phase in phases:
        end = start + phase["seconds"]
        for svc in ("classifier", "lm"):
            local = [r for r in rows if r["service"] == svc]
            offered = [r for r in local if r["phase"] == phase["name"]]
            assert len(offered) == math.ceil(phase[svc] * phase["seconds"])
            done = [r for r in local if r["finished"] is not None and start <= r["finished"] < end]
            ok = [r for r in done if r["status"] == "200"]
            latencies = [round(1000*(r["finished"]-r["sent"]), 2) for r in ok]
            result.append(dict(phase=phase["name"], service=svc, duration_s=phase["seconds"], target_rps=phase[svc],
                offered=len(offered), sent=sum(r["sent"] is not None for r in offered),
                drops=sum(r["status"].startswith("drop") for r in offered),
                drop_reasons=dict(Counter(r["status"] for r in offered if r["status"].startswith("drop"))),
                errors=dict(Counter(r["status"] for r in offered if r["status"] != "200" and not r["status"].startswith("drop"))),
                completions=len(done), successes=len(ok), success_rps=round(len(ok)/phase["seconds"],3),
                p50_ms=percentile(latencies,.50), p95_ms=percentile(latencies,.95),
                per_pod=dict(sorted(Counter(r["pod"] for r in ok).items()))))
        start = end
    return result


def verify_fixed(run, replicas):
    with gzip.open(run / "cluster.jsonl.gz", "rt") as f:
        snapshots = [json.loads(line) for line in f]
    if not snapshots:
        raise ValueError("No cluster snapshots recorded")
    for snap in snapshots:
        if snap["hpa"] or len(snap["deploy"]) != 2 or any(
            d["ready"] != replicas or d["current"] != replicas or d["desired"] != replicas
            for d in snap["deploy"]
        ):
            raise ValueError("Fixed replica count changed during the run")
    _, rows, _ = load(run)
    # The quota snapshots enumerate non-terminating pods. During scale-down,
    # terminating pods can still report Ready after the Deployment excludes them.
    boundaries = []
    for stage in ("before", "after"):
        path = run / f"cpu-{stage}.json"
        if path.exists():
            boundaries.append(set(json.loads(path.read_text())))
    for service in ("classifier", "lm"):
        prefix = service + "-deployment-"
        served = {r["pod"] for r in rows if r["service"] == service and r["status"] == "200"}
        if len(served) != replicas or any({n for n in names if n.startswith(prefix)} != served
                                          for names in boundaries):
            raise ValueError(f"{service}: serving identities differ from the fixed replica set")
        for snap in snapshots:
            ready = {p["name"] for p in snap["pod"] if p["name"].startswith(prefix)
                     and p["ready"] == "True" and not p.get("terminating", False)}
            if not served.issubset(ready) or (not boundaries and ready != served):
                raise ValueError(f"{service}: a fixed replica was unavailable")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--fixed-replicas", type=int)
    args = parser.parse_args()
    if args.fixed_replicas is not None:
        verify_fixed(args.run, args.fixed_replicas)
    print(json.dumps(summarize(args.run), indent=2))
