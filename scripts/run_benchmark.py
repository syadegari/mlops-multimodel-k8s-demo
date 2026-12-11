"""Run a schedule in an existing experiment-client pod and record cluster observations."""
import argparse
import concurrent.futures
import gzip
import json
import shutil
from pathlib import Path
import subprocess
import threading
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("schedule", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--namespace", required=True)
    parser.add_argument("--context", required=True)
    args = parser.parse_args()
    phases = json.loads(args.schedule.read_text())
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    (out / "schedule.json").write_text(json.dumps(phases, indent=2) + "\n")
    k = ["kubectl", "--context", args.context, "-n", args.namespace]

    def get(*argv):
        return json.loads(subprocess.check_output(k + list(argv), timeout=12))

    def observe():
        with gzip.open(out / "cluster.jsonl.gz", "wt") as stream:
            while not stop.is_set():
                snapshot = {"time": time.time()}
                for key, cmd in queries.items():
                    try:
                        data = get(*cmd)
                        snapshot[key] = [compact(key, v) for v in data["items"]]
                    except (subprocess.SubprocessError, ValueError) as exc:
                        snapshot[key + "_error"] = str(exc)
                stream.write(json.dumps(snapshot, separators=(",", ":")) + "\n")
                stream.flush()
                stop.wait(5)

    for local, name in [(ROOT / "clients/benchmark.py", "benchmark.py"),
                        (ROOT / "clients/mnist-samples.json.gz", "samples.gz")]:
        with local.open("rb") as file:
            subprocess.run(k + ["exec", "-i", "experiment-client", "--", "tee", "/tmp/" + name],
                           stdin=file, stdout=subprocess.DEVNULL, check=True)
    queries = {
        "deploy": ["get", "deployment", "-l", "app in (classifier,lm)", "-o", "json"],
        "pod": ["get", "pod", "-l", "app in (classifier,lm)", "-o", "json"],
        "hpa": ["get", "hpa", "-o", "json"],
        "usage": ["get", "--raw", f"/apis/metrics.k8s.io/v1beta1/namespaces/{args.namespace}/pods"],
    }
    def record_quota_counters(stage):
        counters = {}
        for pod in get(*queries["pod"])["items"]:
            name = pod["metadata"]["name"]
            if pod["metadata"].get("deletionTimestamp"):
                continue
            result = subprocess.run(k + ["exec", name, "--", "cat", "/sys/fs/cgroup/cpu.stat"],
                                    text=True, capture_output=True, timeout=12)
            if result.returncode == 0:
                counters[name] = {key: int(value) for key, value in
                                  (line.split() for line in result.stdout.splitlines())}
            else:
                counters[name] = {"unavailable": result.stderr.strip()}
        (out / f"cpu-{stage}.json").write_text(json.dumps(counters, indent=2) + "\n")

    record_quota_counters("before")
    stop = threading.Event()
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        observer = pool.submit(observe)
        try:
            with gzip.open(out / "requests.csv.gz", "wb") as stream:
                # A pipe keeps the gzip stream on the host and avoids pod log rotation.
                cmd = k + ["exec", "experiment-client", "--", "python", "/tmp/benchmark.py",
                           json.dumps(phases), "/tmp/samples.gz"]
                with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
                    shutil.copyfileobj(proc.stdout, stream)
                    if proc.wait():
                        raise RuntimeError("benchmark client failed")
        finally:
            stop.set()
            observer.result()
    record_quota_counters("after")
    with gzip.open(out / "events.json.gz", "wt") as stream:
        json.dump(get("get", "events", "-o", "json"), stream)


def compact(kind, item):
    name = item["metadata"]["name"]
    state = item.get("status", {})
    if kind == "deploy":
        return {"name": name, "desired": item["spec"]["replicas"], "current": state.get("replicas", 0),
                "ready": state.get("readyReplicas", 0)}
    if kind == "pod":
        ready = next((c for c in state.get("conditions", []) if c["type"] == "Ready"), {})
        return {"name": name, "created": item["metadata"]["creationTimestamp"],
                "terminating": bool(item["metadata"].get("deletionTimestamp")), "ready": ready.get("status"),
                "transition": ready.get("lastTransitionTime"), "containers": [
                    {"restarts": c["restartCount"], "last": c.get("lastState")} for c in state.get("containerStatuses", [])]}
    if kind == "hpa":
        return {"name": name, "desired": state.get("desiredReplicas"), "current": state.get("currentReplicas"),
                "metrics": state.get("currentMetrics", [])}
    return {"name": name, "timestamp": item["timestamp"], "window": item["window"], "containers": item["containers"]}


if __name__ == "__main__":
    main()
