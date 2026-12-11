# Experiment artifacts

| Directory | Contents |
|---|---|
| `environment/` | Model and image identities, deployed configuration and API smoke checks |
| `pilot/` | Initial low-rate pilot using the cached runtime dependencies |
| `pilot-high/` | Higher-rate pilot with the freshly built service images |
| `fixed-1/`, `fixed-3/` | Matched fixed-replica runs with autoscaling disabled |
| `repeat-3/`, `repeat-1/` | Second matched pair, run in reverse order after the HPA recovery phase |
| `dynamic/` | Independent demand changes with autoscaling enabled |

The main README reports the findings. In each run, `schedule.json` defines the workload, `requests.csv.gz` contains request-level observations, and `summary.json` aggregates results by phase. `cluster.jsonl.gz` records Kubernetes state and resource metrics. For the higher-rate pilot and subsequent runs, `cpu-before.json` and `cpu-after.json` contain Linux cgroup CPU counters for the pods present at each boundary. Counter deltas apply to pods appearing in both files.

The initial pilot preceded a classifier validation fix and the rebuild of both images from their versioned Dockerfiles. A few separate malformed-input smoke requests also reached the single-replica services during that exploratory run. Fixed-replica comparisons use only the two matched fixed runs.

The first attempt at the three-replica repeat lost its host-side recorder during the run (exit 143). The partial trace was excluded. The replacement run began after that workload exited. Both original completed fixed trials are retained.
