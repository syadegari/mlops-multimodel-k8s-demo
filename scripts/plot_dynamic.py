"""Plot a phase schedule, completed requests and Kubernetes replica observations."""
import argparse
import gzip
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
from summarize import load, percentile


def plot(run, destination):
    phases, rows, origin = load(run)
    duration = sum(p["seconds"] for p in phases)
    with gzip.open(run / "cluster.jsonl.gz", "rt") as f:
        snapshots = [json.loads(line) for line in f]
    fig, axes = plt.subplots(4, 2, figsize=(12, 8), sharex=True, constrained_layout=True)
    colors = ("#165477", "#ca5b1d")
    boundaries = [0]
    for phase in phases:
        boundaries.append(boundaries[-1]+phase["seconds"])
    for col, service in enumerate(("classifier", "lm")):
        ax = axes[:, col]
        ax[0].set_title("MNIST classifier" if col == 0 else "GPT-2 Mini", loc="left")
        rates = [p[service] for p in phases]
        ax[0].stairs(rates, boundaries, baseline=None, label="Offered", color=colors[1])
        outcomes = [r for r in rows if r["service"] == service]
        step = 10
        bins = [dict(latency=[], drops=0, errors=0) for _ in range(math.ceil(duration / step))]
        for r in outcomes:
            event = r["finished"] if r["finished"] is not None else r["scheduled"]
            i = math.floor((event-origin)/step)
            if 0 <= i < len(bins):
                if r["status"] == "200":
                    bins[i]["latency"].append(1000*(r["finished"]-r["sent"]))
                elif r["status"].startswith("drop"):
                    bins[i]["drops"] += 1
                else:
                    bins[i]["errors"] += 1
        widths = [min(step, duration-i*step) for i in range(len(bins))]
        t = [i*step + width/2 for i, width in enumerate(widths)]
        ax[0].plot(t, [len(b["latency"])/width for b, width in zip(bins, widths)], label="Succeeded", color=colors[0])
        times, desired, ready = [], [], []
        for snap in snapshots:
            dep = next((d for d in snap.get("deploy", []) if d["name"] == service+"-deployment"), None)
            hpa = next((h for h in snap.get("hpa", []) if h["name"] == service+"-hpa"), None)
            if dep and hpa:
                times.append(snap["time"] - origin)
                desired.append(hpa["desired"] if hpa["current"] else math.nan)
                ready.append(dep["ready"])
        ax[1].step(times, desired, where="post", label="HPA desired", color=colors[1], linestyle="--")
        ax[1].step(times, ready, where="post", label="Ready", color=colors[0])
        ax[1].set_yticks(range(0, max(ready+[3])+1))
        ax[2].plot(t, [percentile(b["latency"],.95) if len(b["latency"]) >= 20 else math.nan for b in bins], color=colors[0])
        ax[3].plot(t, [b["drops"] for b in bins], label="Client drops", color=colors[1])
        ax[3].plot(t, [b["errors"] for b in bins], label="Request errors", color=colors[0], linestyle="--")
        ax[3].set_xlabel("Elapsed time (s)")
        for phase, left, right in zip(phases, boundaries, boundaries[1:]):
            if phase["name"].endswith("-high") and phase["name"].startswith(service):
                for a in ax:
                    a.axvspan(left, right, color="#e2edf1", alpha=0.45, zorder=-1)

        for i, a in enumerate(ax):
            for boundary in boundaries[1:-1]:
                a.axvline(boundary, color="#888", linestyle=":", linewidth=0.8)
            a.set_xlim(0,duration)
            a.set_ylim(bottom=0)
            a.spines[["top","right"]].set_visible(False)
            if col == 0:
                a.set_ylabel(["Requests/s","Replicas","P95 latency (ms)","Count per 10 s"][i])
            if i != 2:
                a.legend(loc="upper right", fontsize=8)
    fig.savefig(destination, dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    plot(args.run, args.destination)
