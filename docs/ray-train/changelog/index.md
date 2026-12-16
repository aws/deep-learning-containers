# Changelog

Changelog for the Amazon Linux 2023-based Ray Train DLC images (`train-ml-cuda`).

* * *

## Ray Train v1.2 — 2026-12-09

**Tags:** `train-ml-cuda` · `train-ml-cuda-v1` · `train-ml-cuda-v1.2` · `train-ml-cuda-v1.2.0`

**Bundled versions:** Ray 2.61.0 · PyTorch 2.13.0 · `torchvision` 0.28.0 · CUDA 13.0.2 · Python 3.13 · NCCL 2.29.7 · EFA 1.52.0 · GDRCopy 2.4.4 ·
flash-attn 2.8.3 · Transformer Engine 2.13.0 · DeepSpeed 0.19.2 · PyTorch Lightning 2.6.6 · Transformers 5.13.0

### Changes

- Upgraded Ray from 2.58.0 to 2.61.0
- Ray 2.61 enables token authentication for every cluster. On {{ eks_short }}, set `spec.authOptions.mode: token` on the `RayCluster` and KubeRay
  (1.5.1 or newer) creates the token and injects it into every pod. On {{ ec2_short }}, where you run `ray start` yourself, generate one token and
  pass the same value as `RAY_AUTH_TOKEN` to the head and every worker — `ray start` exits immediately without it. Scripts that only call `ray.init()`
  are unaffected, since Ray provisions a token for a local instance
- Upgraded EFA from 1.49.0 to 1.52.0 (aws-ofi-nccl 1.23.0)
- Upgraded PyTorch Lightning from 2.6.5 to 2.6.6 and `datasets` from 5.0.0 to 5.1.0
- Removed `ray_dist.jar`, which Ray ships for its Java workers and this Python-only image never loads. Its shaded jackson, guava, and httpcore5
  classes were the image's remaining ECR scan findings

* * *

## Ray Train v1.1 — 2026-09-01

**Tags:** `train-ml-cuda` · `train-ml-cuda-v1` · `train-ml-cuda-v1.1` · `train-ml-cuda-v1.1.0`

**Bundled versions:** Ray 2.58.0 · PyTorch 2.13.0 · `torchvision` 0.28.0 · CUDA 13.0.2 · Python 3.13 · NCCL 2.29.7 · EFA 1.49.0 · GDRCopy 2.4.4 ·
flash-attn 2.8.3 · Transformer Engine 2.13.0 · DeepSpeed 0.19.2 · PyTorch Lightning 2.6.5 · Transformers 5.13.0

### Changes

- Upgraded EFA from 1.47.0 to 1.49.0 (aws-ofi-nccl 1.20.0)

* * *

## Ray Train v1.0 — 2026-08-26

**Tags:** `train-ml-cuda` · `train-ml-cuda-v1` · `train-ml-cuda-v1.0` · `train-ml-cuda-v1.0.0`

**Bundled versions:** Ray 2.58.0 · PyTorch 2.13.0 · `torchvision` 0.28.0 · CUDA 13.0.2 · Python 3.13 · NCCL 2.29.7 · EFA 1.47.0 · GDRCopy 2.4.4 ·
flash-attn 2.8.3 · Transformer Engine 2.13.0 · DeepSpeed 0.19.2 · PyTorch Lightning 2.6.5 · Transformers 5.13.0

### Highlights

- Initial release of Ray Train DLC images on Amazon Linux 2023 — the PyTorch training stack plus Ray, replacing the upstream `rayproject/ray-ml` image
  deprecated at Ray 2.31.0
- Ray 2.58.0 with the `default`, `train`, `tune`, and `data` extras; `ray[default]` supplies the dashboard and job-submission server used by
  `ray job submit` and KubeRay's health probes
- PyTorch 2.13.0 with `torchvision` 0.28.0 on CUDA 13.0.2 and Python 3.13
- EFA 1.47.0 with OpenMPI, the AWS NCCL OFI plugin, and GDRCopy 2.4.4 for multi-node collectives over EFA
- flash-attn 2.8.3 and Transformer Engine 2.13.0 for fused attention and FP8 training; DeepSpeed 0.19.2 for ZeRO sharding
- PyTorch Lightning 2.6.5 backing Ray Train's `RayFSDPStrategy` and `RayDDPStrategy` integrations, plus Transformers 5.13.0, `datasets` 5.0.0,
  `accelerate` 1.14.0, `evaluate` 0.4.6, and `torchmetrics` 1.9.0
- One image serves both Ray head and Ray worker roles, so KubeRay's `RayCluster` spec drives the pods on {{ eks_short }} and HyperPod-EKS, and
  `ray start` drives them on {{ ec2_short }}
- Ports 6379 (GCS), 8265 (dashboard and job API), and 10001 (Ray Client) exposed
- NCCL `all_reduce_perf` binary at `/usr/local/bin/all_reduce_perf` for verifying EFA connectivity
- Pre-configured OpenSSH server (port 22) for inter-node MPI launches
