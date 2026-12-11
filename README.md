# Multi-model inference on Kubernetes

How much additional demand can two CPU inference services serve when more replicas become ready on one node? This demo measures an MNIST RandomForest and a small causal language model on a local minikube cluster. Each FastAPI service has its own CPU budget, ClusterIP Service and Horizontal Pod Autoscaler (HPA).

## Measured results

### Fixed replicas

The table shows the first of two matched trials per configuration, with both services active. The low phase lasted 45 seconds and the high phase lasted 75 seconds. Synthetic CPU work was off. Rates count successful responses completed within each window.

| Service | Offered requests/s | Ready pods | Successful requests/s | P50 / P95 (ms) | Client drops | Request errors |
|---|---:|---:|---:|---:|---:|---:|
| Classifier | 16 | 1 | 16.00 | 3.2 / 4.4 | 0 | 0 |
| Classifier | 16 | 3 | 16.00 | 3.9 / 5.0 | 0 | 0 |
| Classifier | 220 | 1 | 138.01 | 44.3 / 85.8 | 6,141 | 0 |
| Classifier | 220 | 3 | 219.57 | 3.8 / 6.0 | 32 | 0 |
| Language model | 2 | 1 | 2.00 | 59.2 / 326.6 | 0 | 0 |
| Language model | 2 | 3 | 2.00 | 62.0 / 699.9 | 0 | 0 |
| Language model | 18 | 1 | 5.85 | 1296.7 / 1497.1 | 903 | 0 |
| Language model | 18 | 3 | 15.97 | 130.8 / 1170.8 | 151 | 0 |

At high demand, all six ready pods served requests. Adding replicas increased the combined classifier CPU limit from 0.5 to 1.5 cores and the LM limit from 1 to 3 cores. Both services completed more requests. The LM still dropped 151 of 1,350 offered arrivals at the client. At low demand, both configurations kept up and LM P95 latency increased with three replicas.

The reverse-order repeat gave the same throughput ordering. At high demand the classifier completed 126.23 requests/s with one pod and 219.97 with three. The LM completed 5.80 and 16.59 requests/s. The single-classifier repeat recorded six request errors during warm-up and six more at high demand. One earlier attempt at the three-pod repeat lost the recorder and was excluded. [Single-pod repeat](results/repeat-1/summary.json) · [Three-pod repeat](results/repeat-3/summary.json)

Over the entire first fixed run, the classifier cgroup was throttled in 52% of its active CPU quota periods with one replica and 0.3% across three. The corresponding LM values were 67% and 43%. These are aggregate period counts across warm-up, low and high demand. [Request and cgroup observations](results/README.md)

### Independent autoscaling

With the original CPU-based HPAs, demand rose first for the classifier and then for the LM. The classifier reached three ready pods about 69 seconds after its demand rose. The LM reached two after about 38 seconds and three after about 100 seconds. The four new pods each took 5–6 seconds from creation to Ready with their images and weights already on the node. Both services returned to one ready pod roughly six minutes after their respective demand fell. These timings are from one run, using five-second observations and a 60-second Metrics Server interval.

![Offered and successful rates, replica counts, P95 latency and dropped requests for both services during the phased run](results/dynamic/timeline.png)

Shading marks each service's high-demand phase. The P95 trace is omitted in ten-second bins with fewer than 20 successes. The short high-demand phases include time spent waiting for additional pods. [Dynamic schedule and observations](results/dynamic)

## Architecture

```mermaid
flowchart LR
    Client["In-cluster rate-controlled client"]
    Client -->|POST /predict| ClassifierSvc["classifier-service"]
    Client -->|POST /generate| LMSvc["lm-service"]
    ClassifierSvc --> Classifier["Ready RandomForest pods"]
    LMSvc --> LM["Ready GPT-2 Mini pods"]
    CHPA["Classifier CPU HPA"] -.->|sets replica count| Classifier
    LHPA["LM CPU HPA"] -.->|sets replica count| LM
    Artifacts["Versioned model artifacts"] --> Classifier
    Artifacts --> LM
```

| Service | Input and output | CPU request / limit per pod | Memory request / limit per pod | HPA range |
|---|---|---|---|---|
| Classifier | 784 normalized pixels → digit label and ten probabilities | 250m / 500m | 256 MiB / 512 MiB | 1–5 |
| Language model | Prompt and generation limit → generated text including the prompt | 500m / 1000m | 512 MiB / 1 GiB | 1–3 |

Both HPAs target 70% of the pods' CPU requests. Startup and readiness probes use `/healthz` after model initialization. The `X-Pod-Name` header identifies the serving pod. `/metrics-simple` exposes per-process request count, error count and average latency.

## Reproduce the experiment

1. Stage the classifier artifact and pinned LM checkpoint. Start a dedicated minikube profile, build the two images, deploy one replica of each service and create the client pod. [Setup commands](docs/runbook.md#cluster-and-deployment) · [Model preparation](docs/runbook.md#models-and-dependencies)
2. From the repository root, check both services and run the pilot. Set the context and namespace to your dedicated deployment.

   ```bash
   profile=mlops-demo
   ns=mlops-demo
   kubectl --context "$profile" -n "$ns" exec -i experiment-client -- python - < clients/check_services.py
   python scripts/run_benchmark.py scripts/schedules/pilot.json runs/pilot --context "$profile" --namespace "$ns"
   python scripts/summarize.py runs/pilot --fixed-replicas 1
   ```

3. Run the fixed schedule with one and three ready replicas, then enable both HPAs for the dynamic schedule. [Experiment commands and cleanup](docs/runbook.md#benchmark)

The client schedules independent arrivals for the two services, caps concurrent work, and records successful completions, latency, request errors, and dropped arrivals. Each request opens a fresh connection through the ClusterIP Service. A pod identity check verifies traffic distribution. [Measurement definitions](docs/benchmark_methodology.md) · [Raw observations and schedules](results/README.md)

## Scope

All workloads run on one CPU-only node with cached model files. The classifier uses 30 trees and the LM generates up to four new tokens per benchmark request. The client shares the node with both services. Startup times, demand levels and CPU utilization depend on these choices.

- [ ] Roll out classifier model v2 (modified, incorrect predictions), then roll back to v1 and verify that it serves predictions again.
