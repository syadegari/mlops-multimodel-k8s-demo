# Benchmark methodology

## Workload

A Python client in a separate pod calls the two ClusterIP Services by DNS name. Each request opens a fresh TCP connection. The Kubernetes dataplane chooses a backend for each connection. Successful responses must have an `X-Pod-Name` header. The benchmark records which pods served each phase.

Each service has an independent scheduler and up to eight in-flight requests. Both use a common monotonic clock with a Unix-time reference for alignment with cluster snapshots. A full worker pool or a scheduler that is late by a whole interarrival interval produces a recorded client drop. The client never retries a request. The socket timeout is eight seconds. Calls already in flight at a phase boundary can complete in the following phase.

The classifier cycles through the first ten rows of OpenML MNIST version 1. The fixture contains flattened pixels normalized by 255, paired with their labels. The language model samples up to four new tokens for the same prompt, “The weather today”. Generation may end early. Rates count HTTP requests, and sampled text varies. Synthetic CPU work is disabled for both services. The optional `ARTIFICIAL_CPU_SEC` setting adds thread CPU seconds to each inference when set above zero.

## Measurements

- A scheduled arrival counts as offered demand even when the client drops it. The raw CSV records scheduled, sent, and finished Unix timestamps, phase of arrival, HTTP status or client error, and serving pod.
- Fixed-phase successful RPS counts HTTP 200 responses with a pod header whose **completion time** lies in the phase, divided by its duration. Sent requests, drops and request errors are attributed to the **scheduled phase**. In-flight requests can make these counts differ at phase boundaries. The final drain remains in the raw data.
- P50 and P95 use nearest-rank percentiles, computed on successful requests completed in the window, from send to finish. Separate error and drop counts show work that these percentiles exclude. The timeline uses ten-second bins and displays P95 only for bins containing at least 20 successes.
- Each cluster snapshot records Deployment desired/current/ready counts, pod creation and Ready transitions, restart counts, HPA recommendations and sampled CPU utilization, and CPU/memory usage for the inference and client pods. Collection runs roughly every five seconds. Metrics Server updates more slowly and supplies its own timestamp and window. Consecutive snapshots can contain the same CPU measurement.
- The API's process-local counters include probes and metrics requests. Benchmark throughput and latency come exclusively from client inference observations. Overloaded client drops differ from service failures.
- Fixed runs require both HPAs to be absent, the requested number of pods to stay ready, and the non-terminating pods at both run boundaries to match all successful responses, and those pods to be continuously ready in the snapshots. Pods being removed can briefly retain the Ready condition. The two fixed runs use the same images, models, manifests, workload schedule, client and quotas. Increasing replica count increases the services' combined CPU allowance.
- The dynamic run starts with one ready pod per service, applies both original HPAs, raises demand independently for each service, and ends with a low-demand recovery phase. The CPU target of 70% is relative to each pod's CPU request. See the saved schedule for the phase durations.

## Raw data

Each run directory includes the schedule, compressed request CSV, compressed cluster snapshot JSON Lines, Kubernetes events and a per-phase summary. The events list is a namespace snapshot taken after the run and may also contain earlier events. Filter by timestamp when interpreting it. The environment directory identifies the measured images, models, and deployment settings. Node and service CPU quotas bound these particular runs. Tail latency and completion rates describe this workload on one machine.

The fixed schedule spends 20 seconds warming both services, 45 seconds at the lower rates, and 75 seconds at the higher rates. Only the latter two phases appear in the comparison table. The high phase was selected after the exploratory run at 220 classifier and 18 language-model requests/s exceeded what one replica sustained. The eight in-flight slots are independent per service. The high-rate runs distinguish a full pool (`drop_full`) from a missed scheduling deadline (`drop_late`).

The dynamic schedule holds both services at low demand for 60 seconds, raises classifier demand for 150 seconds, then raises language-model demand for 150 seconds while the classifier recovers. The final 450 seconds allow each original HPA's scale-down stabilization to take effect. Metrics Server in this run has a 60-second resolution. Pod creation-to-Ready time includes scheduling, container start, local model initialization and probe timing.

The fixed runs each contained three distinct Metrics Server samples for the client. The largest observed client CPU readings were 112m with one replica and 150m with three, and client memory stayed below 18 MiB in those samples. The raw drop reason records the eight-request concurrency bound separately from a scheduling delay. Throttling counters are cumulative Linux cgroup counters; subtract the before measurement from the after measurement for each pod.

In the reverse-order single-pod repeat, four retiring pods were still listed in the first pod snapshot after scale-down. The Deployment already showed one replica per service, the before/after cgroup captures identified the same two active pods, and those two handled every successful request. Only those two remained in the next snapshot, five seconds later. The repeat includes all recorded timeouts and transport errors.
