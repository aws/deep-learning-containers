#!/bin/bash
# Temporary check of docs/miles/deployment/eks.md on dlc-shared-cluster. Not for merge.
#
# Runs the guide's steps on two g6e.12xlarge pods: apply the RayCluster, stage the model
# and data from the head pod, launch the recipe with MILES_SCRIPT_EXTERNAL_RAY=1, then
# look for NCCL's transport lines the way the guide says to. Qwen3-4B on 4 GPUs per pod
# stands in for the guide's Qwen3-32B on p5.48xlarge.
#
# If the guide's hugepages request keeps the pods from scheduling, the run records that
# and retries without it, so the rest of the guide is still checked.
#
# Env: IMAGE_URI, EKS_CLUSTER, AWS_REGION
set -uo pipefail
: "${IMAGE_URI:?}" "${EKS_CLUSTER:?}" "${AWS_REGION:?}"

NS=ray-train
CLUSTER=miles-docs
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SUMMARY="${GITHUB_STEP_SUMMARY:-/dev/null}"
RUN_LOG=/tmp/miles-eks-run.log
NCCL_PATTERN='NET/OFI Selected provider is [a-z]+|via NET/[A-Za-z]+'
FAILED=0

note() {
  echo "=== $*"
  echo "- $*" >>"${SUMMARY}"
}

pods() { kubectl get pods -n "${NS}" -l "ray.io/cluster=${CLUSTER}" "$@"; }
head_pod() {
  kubectl get pod -n "${NS}" -l "ray.io/cluster=${CLUSTER},ray.io/node-type=head" \
    -o jsonpath='{.items[0].metadata.name}' 2>/dev/null
}

debug() {
  pods -o wide || true
  for pod in $(pods -o name 2>/dev/null); do
    echo "--- events of ${pod}"
    kubectl describe -n "${NS}" "${pod}" | sed -n '/^Events:/,$p' | tail -25
  done
  kubectl get nodeclaims -o wide 2>/dev/null | tail -10 || true
}

delete_cluster() {
  kubectl delete raycluster "${CLUSTER}" -n "${NS}" --ignore-not-found=true --timeout=180s || true
  kubectl wait --for=delete pod -l "ray.io/cluster=${CLUSTER}" -n "${NS}" --timeout=300s 2>/dev/null || true
}

cleanup() {
  echo "=== Cleanup"
  local head
  head="$(head_pod)"
  if [ -n "${head}" ]; then
    kubectl exec -n "${NS}" "${head}" -- bash -c \
      'rm -rf /root/models/* /root/datasets/* /root/shared_data/*' || true
  fi
  delete_cluster
}
trap cleanup EXIT

apply() {
  envsubst '${IMAGE_URI}' <"$1" | kubectl apply -f -
}

# Waits up to $1 seconds for both pods to be scheduled. Returns 2 if the scheduler or
# Karpenter reports a hugepages shortfall, 1 on timeout.
wait_scheduled() {
  local deadline=$((SECONDS + $1)) total scheduled
  while [ "${SECONDS}" -lt "${deadline}" ]; do
    sleep 30
    total="$(pods --no-headers 2>/dev/null | wc -l)"
    scheduled="$(pods -o jsonpath='{range .items[*]}{.status.conditions[?(@.type=="PodScheduled")].status}{"\n"}{end}' 2>/dev/null | grep -c True)"
    echo "pods: ${total}, scheduled: ${scheduled}"
    if [ "${total}" -eq 2 ] && [ "${scheduled}" -eq 2 ]; then
      return 0
    fi
    if kubectl get events -n "${NS}" -o jsonpath='{range .items[*]}{.involvedObject.name}{" "}{.message}{"\n"}{end}' 2>/dev/null \
      | grep "^${CLUSTER}" | grep -qi hugepages; then
      return 2
    fi
  done
  return 1
}

aws eks update-kubeconfig --name "${EKS_CLUSTER}" --region "${AWS_REGION}"
delete_cluster

echo "=== Applying the guide's RayCluster (with hugepages)"
apply "${DIR}/raycluster.yml"
wait_scheduled 900
status=$?
if [ "${status}" -eq 0 ]; then
  note "EKS: the guide's manifest, hugepages-2Mi request included, scheduled"
else
  debug
  if [ "${status}" -eq 2 ]; then
    note "EKS: pods requesting hugepages-2Mi did not schedule: the nodes offer no huge pages"
  else
    note "EKS: pods requesting hugepages-2Mi were not scheduled within 15 min"
  fi
  delete_cluster
  echo "=== Applying the RayCluster without the hugepages request"
  sed 's/, hugepages-2Mi: 5120Mi//' "${DIR}/raycluster.yml" >/tmp/raycluster-no-hugepages.yml
  apply /tmp/raycluster-no-hugepages.yml
  if ! wait_scheduled 1200; then
    debug
    note "EKS: pods without the hugepages request were not scheduled within 20 min either"
    exit 1
  fi
  note "EKS: without the hugepages request the pods scheduled"
fi

# The guide's wait, with more time for two 12.7 GB image pulls.
if ! kubectl wait --for=condition=Ready pod -l "ray.io/cluster=${CLUSTER}" -n "${NS}" --timeout=1800s; then
  debug
  note "EKS: pods did not become Ready"
  exit 1
fi
pods -o wide
for node in $(pods -o jsonpath='{.items[*].spec.nodeName}'); do
  note "EKS node ${node}: $(kubectl get node "${node}" -o jsonpath='{.metadata.labels.node\.kubernetes\.io/instance-type}')"
done
HEAD_POD="$(head_pod)"
kubectl exec -n "${NS}" "${HEAD_POD}" -- ray status | tee /tmp/miles-eks-ray-status.log
grep -q "8.0 GPU" /tmp/miles-eks-ray-status.log || { note "EKS: Ray does not see 8 GPUs"; FAILED=1; }

echo "=== Staging the model and data from the head pod"
start=${SECONDS}
if ! kubectl exec -n "${NS}" "${HEAD_POD}" -- bash -lc '
  hf download Qwen/Qwen3-4B --local-dir /root/models/Qwen3-4B &&
  hf download --repo-type dataset zhuzilin/dapo-math-17k --local-dir /root/datasets/dapo-math-17k &&
  hf download --repo-type dataset zhuzilin/aime-2024 --local-dir /root/datasets/aime-2024 &&
  cd /root/miles &&
  read -ra MODEL_ARGS <<< "$(python3 miles/utils/external_utils/model_args_utils.py qwen3-4B)" &&
  PYTHONPATH=/root/Megatron-LM torchrun --nproc-per-node 4 tools/convert_hf_to_torch_dist.py "${MODEL_ARGS[@]}" \
    --hf-checkpoint /root/models/Qwen3-4B --save /root/models/Qwen3-4B_torch_dist'; then
  note "EKS: staging from the head pod failed"
  exit 1
fi
note "EKS: staging (downloads + torchrun conversion) took $((SECONDS - start)) s"

echo "=== Launching the recipe from the head pod"
start=${SECONDS}
timeout 4800 kubectl exec -n "${NS}" "${HEAD_POD}" -- bash -lc '
  cd /root/miles &&
  MILES_SCRIPT_EXTERNAL_RAY=1 MASTER_ADDR=$(hostname -i) \
    python scripts/run_qwen3_dense.py --model-name Qwen3-4B --num-nodes 2 --num-gpus-per-node 4 \
    --num-rollout 2 --no-enable-eval --no-save' 2>&1 | tee "${RUN_LOG}"
rc=${PIPESTATUS[0]}
rewards="$(grep -c 'rollout/raw_reward' "${RUN_LOG}")"
note "EKS: two-node Qwen3-4B run exited ${rc} after $((SECONDS - start)) s, ${rewards} lines with rollout/raw_reward"
[ "${rc}" -eq 0 ] && [ "${rewards}" -gt 0 ] || FAILED=1

echo "=== Where NCCL's transport lines show up"
logs_count="$(kubectl logs -n "${NS}" -l "ray.io/cluster=${CLUSTER}" --tail=-1 | grep -cE 'NET/OFI|via NET/')"
note "EKS: kubectl logs (the guide's check) has ${logs_count} NET/OFI or via NET/ lines"
driver="$(grep -oE "${NCCL_PATTERN}" "${RUN_LOG}" | sort | uniq -c | tr '\n' ';')"
note "EKS: the launcher's output has: ${driver:-nothing}"
for pod in $(pods -o jsonpath='{.items[*].metadata.name}'); do
  counts="$(kubectl exec -n "${NS}" "${pod}" -- bash -c \
    "grep -rhoE '${NCCL_PATTERN}' /tmp/ray/session_latest/logs | sort | uniq -c" | tr '\n' ';')"
  note "EKS: Ray logs in ${pod}: ${counts:-nothing}"
  case "${counts}" in
    *"via NET/Socket"*) note "EKS: ${pod} fell back to TCP"; FAILED=1 ;;
    *"via NET/Libfabric"*) ;;
    *) note "EKS: ${pod} shows no NCCL connection over EFA"; FAILED=1 ;;
  esac
done

exit "${FAILED}"
