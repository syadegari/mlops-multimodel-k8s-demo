"""Plot a phase schedule, completed requests and Kubernetes replica observations."""
import argparse
import gzip
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, MaxNLocator
from summarize import load, percentile


@plt.rc_context({
    "font.family": "STIXGeneral",
    "font.size": 11,
    "axes.linewidth": 1.15,
    "axes.labelsize": 12,
    "axes.titlesize": 14,
    "lines.linewidth": 1.8,
    "patch.linewidth": 1.5,
    "legend.frameon": False,
    "legend.fontsize": 10,
    "legend.handlelength": 2.7,
})
def plot(run, destination):
    phases, rows, origin = load(run)
    duration = sum(p["seconds"] for p in phases)
    with gzip.open(run / "cluster.jsonl.gz", "rt") as f:
        snapshots = [json.loads(line) for line in f]
    fig, axes = plt.subplots(4, 2, figsize=(10.8, 7.6), sharex=True, constrained_layout=True)
    observed, reference = "#175572", "#ae4c27"
    boundaries = [0]
    for phase in phases:
        boundaries.append(boundaries[-1]+phase["seconds"])
    for col, service in enumerate(("classifier", "lm")):
        ax = axes[:, col]
        ax[0].set_title("MNIST classifier" if col == 0 else "GPT-2 Mini", loc="left", pad=6)
        rates = [p[service] for p in phases]
        ax[0].stairs(rates, boundaries, baseline=None, label="Offered", color=reference, linestyle="--", zorder=3)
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
        bin_edges = [i * step for i in range(len(bins))] + [duration]
        ax[0].stairs([len(b["latency"]) / width for b, width in zip(bins, widths)],
                     bin_edges, baseline=None, label="Successful", color=observed)
        times, desired, ready = [], [], []
        for snap in snapshots:
            dep = next((d for d in snap.get("deploy", []) if d["name"] == service+"-deployment"), None)
            hpa = next((h for h in snap.get("hpa", []) if h["name"] == service+"-hpa"), None)
            if dep and hpa:
                times.append(snap["time"] - origin)
                desired.append(hpa["desired"] if hpa["current"] else math.nan)
                ready.append(dep["ready"])
        ax[1].step(times, desired, where="post", label="HPA desired", color=reference, linestyle="--", zorder=3)
        ax[1].step(times, ready, where="post", label="Ready", color=observed)
        ax[1].set_yticks(range(0, max(ready+[3])+1))
        ax[2].plot(t, [percentile(b["latency"],.95) if len(b["latency"]) >= 20 else math.nan for b in bins], color=observed)
        ax[3].stairs([b["drops"] for b in bins], bin_edges, baseline=None, label="Client drops", color=reference)
        ax[3].stairs([b["errors"] for b in bins], bin_edges, baseline=None, label="Request errors", color=observed, linestyle="--")
        ax[3].set_xlabel("Elapsed time (s)")
        for phase, left, right in zip(phases, boundaries, boundaries[1:]):
            if phase["name"].endswith("-high") and phase["name"].startswith(service):
                for a in ax:
                    a.axvspan(left, right, color="#edf1f3", zorder=-1)

        for i, a in enumerate(ax):
            for boundary in boundaries[1:-1]:
                a.axvline(boundary, color="#9aa3aa", linestyle=":", linewidth=0.75, zorder=0)
            a.set_xlim(0, duration)
            # Leave a little space under zero so the frame cannot hide a zero trace.
            upper = a.get_ylim()[1]
            a.set_ylim(-0.035 * upper, upper * 1.04)
            a.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
            a.xaxis.set_minor_locator(AutoMinorLocator(4))
            if i != 1:
                a.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=(i == 3)))
                a.yaxis.set_minor_locator(AutoMinorLocator(2))
            a.tick_params(which="both", direction="in", top=True, right=True)
            a.tick_params(which="major", length=5.5, width=1.15)
            a.tick_params(which="minor", length=3, width=0.85)
            if col == 0:
                a.set_ylabel(["Requests/s", "Replicas", "P95 latency (ms)", "Count per 10 s"][i])
                if i != 2:
                    a.legend(loc="center" if i == 1 else "center right")
    fig.align_ylabels(axes[:, 0])
    fig.savefig(destination, dpi=220, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    plot(args.run, args.destination)
