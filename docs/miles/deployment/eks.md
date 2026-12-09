# Amazon EKS Deployment

Miles runs a job on one of two cluster backends. **Ray is the default, and on Kubernetes it runs as a
[KubeRay](https://docs.ray.io/en/latest/cluster/kubernetes/getting-started.html) cluster.** Upstream calls this the well-trodden path, and it is the
one this page covers. Miles also has its own Kubernetes backend, described [at the end](#miles-kubernetes-backend).

For multi-node training, install the [EFA device plugin](https://github.com/aws/eks-charts/tree/master/stable/aws-efa-k8s-device-plugin) so pods can
request `vpc.amazonaws.com/efa`, and provide a shared filesystem such as
[FSx for Lustre](https://docs.aws.amazon.com/fsx/latest/LustreGuide/what-is.html) for models, datasets and checkpoints.

## RayCluster

Every Miles node trains or serves rollouts, so the head runs on a GPU node like the workers. This two-node cluster puts one pod on each `p5.48xlarge`
(8 GPUs and 32 EFA interfaces). Mount the shared volume at the paths Miles' recipes default to, so they need no path flags:

```yaml
apiVersion: ray.io/v1
kind: RayCluster
metadata:
  name: miles
  namespace: miles
spec:
  rayVersion: "2.58.1"
  headGroupSpec:
    rayStartParams:
      dashboard-host: "0.0.0.0"
      num-gpus: "8"
    template:
      spec:
        containers:
          - name: ray-head
            image: public.ecr.aws/deep-learning-containers/miles:0.2.0-gpu-py312-cu130-amzn2023-ec2
            env: &env
              - { name: NCCL_SOCKET_IFNAME, value: "eth0" }
              - { name: FI_EFA_USE_DEVICE_RDMA, value: "1" }
            ports:
              - { containerPort: 6379, name: gcs-server }
              - { containerPort: 8265, name: dashboard }
            resources: &resources
              limits:   { nvidia.com/gpu: "8", vpc.amazonaws.com/efa: "32", cpu: "180", memory: 1800Gi }
              requests: { nvidia.com/gpu: "8", vpc.amazonaws.com/efa: "32", cpu: "180", memory: 1800Gi }
            securityContext: &securityContext
              capabilities: { add: ["IPC_LOCK"] }
            volumeMounts: &volumeMounts
              - { name: fsx, mountPath: /root/models, subPath: models }
              - { name: fsx, mountPath: /root/datasets, subPath: datasets }
              - { name: fsx, mountPath: /root/shared_data, subPath: shared_data }
              - { name: dshm, mountPath: /dev/shm }
              - { name: ray-logs, mountPath: /tmp/ray }
            lifecycle: &lifecycle
              preStop: { exec: { command: ["/bin/sh", "-c", "ray stop"] } }
        volumes: &volumes
          - name: fsx
            persistentVolumeClaim:
              claimName: fsx-lustre-pvc
          - name: dshm
            emptyDir: { medium: Memory, sizeLimit: 64Gi }
          - { name: ray-logs, emptyDir: {} }
  workerGroupSpecs:
    - groupName: gpu-workers
      replicas: 1
      rayStartParams:
        num-gpus: "8"
      template:
        spec:
          containers:
            - name: ray-worker
              image: public.ecr.aws/deep-learning-containers/miles:0.2.0-gpu-py312-cu130-amzn2023-ec2
              env: *env
              resources: *resources
              securityContext: *securityContext
              volumeMounts: *volumeMounts
              lifecycle: *lifecycle
          volumes: *volumes
```

Four details matter:

- `rayVersion` must be the Ray in the image.
- Leave the container `command` unset, so KubeRay can inject `ray start`.
- Keep `rayStartParams.num-gpus` equal to the pod's `nvidia.com/gpu` limit, so Ray's view of capacity matches the kubelet's.
- `/dev/shm` must be large: SGLang and Ray's object store share memory through it.

`IPC_LOCK` lets the processes lock the memory that EFA registers. Leave out a `hugepages-2Mi` request unless your nodes pre-allocate huge pages: a pod
that requests them can't be scheduled on a node that has none. Use `vpc.amazonaws.com/efa: "4"` on a `p4d.24xlarge` and `"16"` on a `p5en.48xlarge`.

Apply it and wait for the pods:

```bash
kubectl apply -f raycluster.yml
kubectl wait --for=condition=Ready pod -l ray.io/cluster=miles -n miles --timeout=1800s
HEAD_POD=$(kubectl get pod -n miles -l ray.io/cluster=miles,ray.io/node-type=head \
  -o jsonpath='{.items[0].metadata.name}')
```

## Staging the Model and Data

Download and convert once from the head pod; every pod then reads the same files from the shared volume. The commands are the
[EC2 quick start's](ec2.md#quick-start-single-node), with `torchrun` running the conversion on all 8 GPUs:

```bash
kubectl exec -n miles "$HEAD_POD" -- bash -lc '
  hf download Qwen/Qwen3-4B --local-dir /root/models/Qwen3-4B &&
  hf download --repo-type dataset zhuzilin/dapo-math-17k --local-dir /root/datasets/dapo-math-17k &&
  hf download --repo-type dataset zhuzilin/aime-2024 --local-dir /root/datasets/aime-2024 &&
  cd /root/miles &&
  read -ra MODEL_ARGS <<< "$(python3 miles/utils/external_utils/model_args_utils.py qwen3-4B)" &&
  PYTHONPATH=/root/Megatron-LM torchrun --nproc-per-node 8 tools/convert_hf_to_torch_dist.py "${MODEL_ARGS[@]}" \
    --hf-checkpoint /root/models/Qwen3-4B --save /root/models/Qwen3-4B_torch_dist'
```

## Launching a Run

Launch the recipe from the head pod. `MILES_SCRIPT_EXTERNAL_RAY=1` makes the launcher submit to the running cluster instead of starting its own, and
`MASTER_ADDR` is the head pod's IP:

```bash
kubectl exec -n miles -it "$HEAD_POD" -- bash -lc '
  cd /root/miles &&
  MILES_SCRIPT_EXTERNAL_RAY=1 MASTER_ADDR=$(hostname -i) \
    python scripts/run_qwen3_dense.py --model-name Qwen3-4B --num-nodes 2'
```

Checkpoints go to `/root/shared_data/checkpoints` on the shared volume, so relaunching the same command resumes the run.

## Confirming EFA Is in Use

The image's `/etc/nccl.conf` sets `NCCL_DEBUG=INFO`, and Ray forwards every worker's output to the launcher, so the run's output shows the transport
NCCL chose for each cross-node connection. `kubectl logs` doesn't: the pods log only `ray start`. Each pod also keeps the lines in its Ray logs:

```bash
kubectl exec -n miles "$HEAD_POD" -- bash -c \
  "grep -rhoE 'NET/OFI Selected provider is [a-z]+|via NET/[A-Za-z]+' /tmp/ray/session_latest/logs | sort | uniq -c"
```

`NET/OFI Selected provider is efa` and `via NET/Libfabric` mean EFA carries the traffic; `via NET/Socket` means NCCL fell back to TCP. Then check that
the pods requested `vpc.amazonaws.com/efa`, that the EFA device plugin runs on the nodes, and that `NCCL_SOCKET_IFNAME` is `eth0`.

## Miles' Kubernetes Backend

Miles can also run without Ray on Kubernetes: its launcher installs each run as a Helm release whose worker pools are
[LeaderWorkerSets](https://github.com/kubernetes-sigs/lws), launched from a long-lived "workbench" pod. See Miles'
[Ray and Kubernetes backend](https://github.com/radixark/miles/blob/main/docs/advanced/cluster-backend.md) guide for the cluster setup: the LWS
controller, one namespace per user, and an `infra.yaml` naming the image and a shared read-write-many volume.

The image keeps the sources where Miles' charts expect them (`workingDir: /root/miles`, and `PYTHONPATH` with `/root/Megatron-LM` and
`/sgl-workspace/sglang/python`), so set `infra.image` to it and the charts work unchanged. Two caveats:

- Upstream marks this backend as under active development: flags, chart values and failure semantics still change.
- Its pods request only `nvidia.com/gpu`, with no way to add `vpc.amazonaws.com/efa`, so multi-node traffic goes over TCP. Use KubeRay for multi-node
  EFA training.
