# Running the two inference services

Run commands from the repository root in Bash. Choose a dedicated minikube profile and namespace. The measurements used a single Docker node with an eight-CPU quota and 16,000 MiB of memory. Check host capacity first. The model directory must contain trusted artifacts.

## Models and dependencies

Use a Python 3.11 environment for classifier training. The serving image and training script use scikit-learn 1.7.2. The measured v1 RandomForest contains 30 trees of maximum depth 10. Training fetches version 1 of OpenML's MNIST dataset, scales pixels by 255, and uses a stratified split with seed 101. An existing compatible v1 artifact can be copied into `models/`.

```bash
python -m venv .venv
source .venv/bin/activate
pip install numpy==2.3.5 scikit-learn==1.7.2 joblib==1.5.2 scipy==1.16.3
python services/classifier-service/train_mnist_rf.py \
  --n-estimators 30 --max-depth 10 --version-id mnist_rf_v1
```

To create a second artifact for a separate rollout exercise, use `--n-estimators 120 --max-depth 12 --version-id mnist_rf_v2`. Select it with `MODEL_PATH` in the classifier Deployment and verify the path reported by `/healthz`.

Stage the language model once for repeatable pod startup. The measured checkpoint is pinned. An existing local snapshot at the same revision can be copied with symlinks dereferenced.

```bash
pip install huggingface-hub==0.36.0
hf download erwanf/gpt2-mini --revision f12cc7ee54aa4d3e6366597f72ff7acb39b0ab3a \
  --include '*.json' '*.txt' 'model.safetensors' --local-dir models/lm
sha256sum models/mnist_rf_v1.joblib models/lm/model.safetensors
```

## Cluster and deployment

```bash
profile=mlops-demo
ns=mlops-demo
minikube start -p "$profile" --driver=docker --kubernetes-version=v1.34.0 \
  --cpus=8 --memory=16000 --addons=metrics-server \
  --mount --mount-string="$PWD/models:/models"
k() { kubectl --context "$profile" -n "$ns" "$@"; }
kubectl --context "$profile" create namespace "$ns"
kubectl --context "$profile" get nodes -o wide
docker inspect "$profile" --format '{{.HostConfig.NanoCpus}} {{.HostConfig.Memory}}'
```

On the measured host, minikube initially left Docker's CPU quota unlimited. For this dedicated node, `docker update --cpus=8 "$profile"` applied the intended quota. With cgroup v2, `docker exec "$profile" cat /sys/fs/cgroup/cpu.max /sys/fs/cgroup/memory.max` showed `800000 100000` and `16777216000`. The kubelet advertised the larger host capacity. Account for the node, client and system pods when choosing replica counts.

```bash
for svc in classifier lm; do
  minikube -p "$profile" image build -t "$svc-service:v1" "services/$svc-service"
  k apply -f "k8s/$svc/service.yaml"
done
k apply -f k8s/classifier/deployment.yaml
k patch --local -f k8s/lm/deployment.yaml --type=strategic -o yaml \
  -p '{"spec":{"template":{"spec":{"volumes":[{"name":"checkpoint","hostPath":{"path":"/models/lm","type":"Directory"}}],"containers":[{"name":"lm","env":[{"name":"MODEL_NAME","value":"/models/lm"},{"name":"HF_HUB_OFFLINE","value":"1"}],"volumeMounts":[{"name":"checkpoint","mountPath":"/models/lm","readOnly":true}]}]}}}}' \
  | k apply -f -
k apply -f k8s/benchmark/client.yaml
k rollout status deployment/classifier-deployment
k rollout status deployment/lm-deployment
k wait --for=condition=Ready pod/experiment-client --timeout=90s
k exec -i experiment-client -- python - < clients/check_services.py
k get endpointslices
k top pods
```

For manual inspection, forward one Service port and open `/docs`, `/healthz` or `/metrics-simple`. For example, run `k port-forward svc/lm-service 8100:8000`, then send a POST to `http://localhost:8100/generate` with `{"prompt":"The weather today","max_new_tokens":4}`. The classifier accepts a `features` array of 784 flattened normalized pixels and returns `label` plus `probabilities`. The original `clients/query_classifier.py` fetches a real MNIST sample for this purpose.

The original closed-loop load clients remain available in `clients/load_test_classifier.py` and `clients/load_test_lm.py`. Each worker waits for its last request to finish. For manual checks they accept a Service URL or a local forwarded port. A Service port-forward selects one pod. The original terminal transcript records HPA controller activity under that setup. [Original runbook and transcript](https://github.com/syadegari/mlops-multimodel-k8s-demo/blob/e9620dd/README.md)

## Benchmark

Start with one ready pod per service, no HPAs, and synthetic CPU time set to zero. The client runs inside the namespace. Each output directory must be new.

```bash
bench() { python scripts/run_benchmark.py "scripts/schedules/$1.json" "$2" --context "$profile" --namespace "$ns"; }
scale_both() {
  k scale deployment/classifier-deployment deployment/lm-deployment --replicas="$1"
  k rollout status deployment/classifier-deployment
  k rollout status deployment/lm-deployment
}
bench pilot runs/pilot
bench pilot-high runs/pilot-high
scale_both 1
bench fixed runs/fixed-1
python scripts/summarize.py runs/fixed-1 --fixed-replicas 1
scale_both 3
bench fixed runs/fixed-3
python scripts/summarize.py runs/fixed-3 --fixed-replicas 3
```

To repeat the fixed comparison, use new output directories and reverse the replica order. The fixed schedule includes a warm-up phase. Verify that every ready pod has handled inference before interpreting its measurements. Adapt request rates if local hardware or model artifacts differ. For dynamic scaling, first let the services return to the low-load baseline and check current CPU with `k top pods` before applying the HPAs.

```bash
scale_both 1
k apply -f k8s/classifier/hpa.yaml -f k8s/lm/hpa.yaml
k get hpa
bench dynamic runs/dynamic
python scripts/summarize.py runs/dynamic
pip install matplotlib
python scripts/plot_dynamic.py runs/dynamic runs/dynamic/timeline.png
```

For cleanup, use the same profile and dedicated namespace. To return to a one-pod baseline, run `k delete -f k8s/classifier/hpa.yaml -f k8s/lm/hpa.yaml --ignore-not-found` and `scale_both 1`. When finished with this dedicated demo, delete its namespace and stop its profile.

```bash
kubectl --context "$profile" delete namespace "$ns"
minikube stop -p "$profile"
```
