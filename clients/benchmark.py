"""Run an open-loop schedule from a pod in the inference services' namespace."""
import argparse
import csv
import gzip
from http.client import HTTPException
import json
import math
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

FIELDS = ["service", "phase", "scheduled", "sent", "finished", "status", "pod"]


def run(schedule, samples, concurrency, timeout):
    with gzip.open(samples, "rt") as f:
        digits = json.load(f)
    payloads = {
        "classifier": [json.dumps({"features": sample["features"]}).encode() for sample in digits],
        "lm": [b'{"prompt":"The weather today","max_new_tokens":4}'],
    }
    urls = {"classifier": "http://classifier-service:8000/predict", "lm": "http://lm-service:8000/generate"}
    writer = csv.writer(sys.stdout)
    writer.writerow(FIELDS)
    lock = threading.Lock()
    origin = time.monotonic()
    epoch = time.time()

    def timestamp(t):
        return round(epoch + (t - origin), 6)

    def send(service, phase, due, body):
        sent = time.monotonic()
        pod = ""
        try:
            req = Request(urls[service], data=body, headers={"Content-Type": "application/json", "Connection": "close"})
            with urlopen(req, timeout=timeout) as response:
                response.read()
                pod = response.headers.get("X-Pod-Name", "")
                status = response.status if pod else "missing_pod"
        except HTTPError as exc:
            status = exc.code
            exc.close()
        except (OSError, HTTPException, URLError) as exc:
            status = type(getattr(exc, "reason", exc)).__name__
        finished = time.monotonic()
        with lock:
            writer.writerow([service, phase, timestamp(due), timestamp(sent), timestamp(finished), status, pod])

    def schedule_service(service):
        start = origin
        inflight = set()
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            for phase in schedule:
                duration, rate = phase["seconds"], phase[service]
                for i in range(math.ceil(rate * duration)):
                    due = start + i / rate
                    time.sleep(max(0, due - time.monotonic()))
                    for future in tuple(inflight):
                        if future.done():
                            future.result()
                            inflight.remove(future)
                    # Missed arrivals are accounted for without a catch-up burst.
                    if len(inflight) >= concurrency or time.monotonic() - due >= 1 / rate:
                        with lock:
                            reason = "drop_full" if len(inflight) >= concurrency else "drop_late"
                            writer.writerow([service, phase["name"], timestamp(due), "", "", reason, ""])
                    else:
                        body = payloads[service][i % len(payloads[service])]
                        inflight.add(pool.submit(send, service, phase["name"], due, body))
                start += duration
            time.sleep(max(0, start - time.monotonic()))
            for future in inflight:
                future.result()

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(schedule_service, urls))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("schedule", help="JSON array with name, seconds and per-service RPS for each phase")
    parser.add_argument("samples", type=Path)
    parser.add_argument("--concurrency", type=int, default=8, help="maximum in-flight requests per service")
    parser.add_argument("--timeout", type=float, default=8)
    args = parser.parse_args()
    phases = json.loads(args.schedule)
    if args.concurrency < 1 or args.timeout <= 0 or not phases or any(
        p["seconds"] <= 0 or min(p["classifier"], p["lm"]) < 0 for p in phases
    ):
        parser.error("invalid duration, rate, concurrency or timeout")
    if len({p["name"] for p in phases}) != len(phases) or not any(p["classifier"] or p["lm"] for p in phases):
        parser.error("use distinct phase names and at least one positive offered rate")
    run(phases, args.samples, args.concurrency, args.timeout)
