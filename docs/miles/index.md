# Reinforcement Learning using Miles DLC

Production-ready Docker image for reinforcement-learning post-training of large language models with [Miles](https://github.com/radixark/miles) on
{{ aws }}. Built on Amazon Linux 2023 with ongoing security patching.

A Miles job runs two engines on one Ray cluster: [SGLang](https://github.com/sgl-project/sglang) generates rollouts from the current policy, and
[Megatron-LM](https://github.com/NVIDIA/Megatron-LM) trains on them and pushes the new weights back to the rollout engines. The image mirrors the
upstream [`radixark/miles`](https://hub.docker.com/r/radixark/miles) release image: same Miles, SGLang and Megatron-LM commits, the same Python
package versions, and the same source layout, so upstream's recipes, docs and Helm charts work unchanged.

## Images

| Platform | Architecture | Device | Image |
| --- | --- | --- | --- |
| {{ ec2_short }} / {{ eks_short }} | x86_64 | GPU (CUDA) | `public.ecr.aws/deep-learning-containers/miles:0.2.0-gpu-py312-cu130-amzn2023-ec2` |

The image is also available on the [ECR Public Gallery](https://gallery.ecr.aws/deep-learning-containers/miles). For private ECR URIs, see
[Image Access](../get_started/index.md).

## Tags

Every tag starts with the Miles version. The tags differ in how far they move:

| Tag | Updates |
| --- | --- |
| `0.2-gpu-py312-cu130-amzn2023-ec2` | The latest Miles 0.2.x image |
| `0.2-gpu-py312-cu130-amzn2023-ec2-v1` | The latest Miles 0.2.x image on major version 1 of the DLC, so no breaking changes |
| `0.2.0-gpu-py312-cu130-amzn2023-ec2` | Miles 0.2.0, updated in place with security patches and fixes |
| `0.2.0-gpu-py312-cu130-amzn2023-ec2-v1.0` | One build of Miles 0.2.0; the next build is `-v1.1` |

Each tag also has a `-soci` variant with a SOCI index for lazy loading. A new Miles version gets a new tag prefix, for example
`0.3.0-gpu-py312-cu130-amzn2023-ec2`.

## What's Included

- **[Miles](https://github.com/radixark/miles) 0.2.0** (commit `8e419cc7`), with its recipes under `/root/miles/scripts`
- **[SGLang](https://github.com/sgl-project/sglang) 0.5.24.dev96** (`sglang-miles` branch, commit `fd01715`) — the rollout engine, with
  `sglang-kernel` 0.4.10, FlashInfer 0.7.2, DeepEP (`sgl-deep-ep` 0.1.2.post1), DeepGEMM and both FlashMLA builds
- **[Megatron-LM](https://github.com/radixark/Megatron-LM)** core 0.19.0 (`miles-main`, commit `809217f`), **Megatron-Bridge** 0.7.0 and **mbridge** —
  the training backend and Hugging Face ↔ Megatron checkpoint conversion
- **[torchtitan](https://github.com/pytorch/torchtitan) 0.4.0** — the alternative training backend
- **PyTorch 2.14.1** on **CUDA 13.0.3**, with cuDNN 9.24 and **NCCL 2.30.7**
- **Attention and kernel libraries** — FlashAttention 2 and 3, flash-attn-4 4.0.0b37, Transformer Engine 2.17.0 (Miles' build), TileLang 0.1.14,
  flash-linear-attention, mamba-ssm and causal-conv1d
- **[Ray](https://docs.ray.io/) 2.58.1** — Miles' default cluster backend
- **[Mooncake](https://github.com/kvcache-ai/Mooncake) transfer engine** 0.3.13.post1, for Miles' Mooncake-backed rollout transfer
- **Transformers 5.19.0**, `datasets` 5.1.0, `peft` 0.18.1 and `wandb`
- **[EFA](https://aws.amazon.com/hpc/efa/)** with OpenMPI and the AWS NCCL OFI plugin, and the **GDRCopy** 2.5.1 userspace library, for multi-node
  training on EFA-capable instances
- **NCCL tests** — `all_reduce_perf` and the other `*_perf` binaries in `/usr/local/bin`, built against the EFA OpenMPI
- **`kubectl` and Helm** for Miles' Kubernetes launcher, and `nvtop`, `tmux` and FFmpeg
- **Python 3.12** in a venv at `/opt/venv` (`PATH` already set)

## Source Layout

The framework sources sit where the upstream image keeps them, as editable installs:

| Source | Path |
| --- | --- |
| Miles | `/root/miles` |
| Megatron-LM | `/root/Megatron-LM` |
| torchtitan | `/root/torchtitan` |
| SGLang | `/sgl-workspace/sglang` |

Each checkout is a git working tree at the pinned commit; Miles records `git diff` of its editable packages in each run's environment report. Build
provenance — every pinned commit, and the hashes of the release wheels the image installs — is in `/opt/aws/dlc/SOURCE_MANIFEST`.

## Supported GPUs

The image is built for compute capability 8.0, 8.6, 8.9, 9.0, 10.0 and 10.3: A100, A10G, L4, L40S, H100, H200, B200 and B300. Upstream's recipes
target 8-GPU H100, H200 and Blackwell nodes. Below sm90 the image keeps Transformer Engine off flash-attn-4, whose kernels need Hopper or newer, so
training falls back to FlashAttention 2 or cuDNN there.

## CUDA Forward Compatibility

The entrypoint detects host NVIDIA drivers older than the bundled `cuda-compat` layer and prepends `/usr/local/cuda/compat` to `LD_LIBRARY_PATH`, then
`exec`s the command you passed. Start containers through the entrypoint (the default), or wrap commands in `miles-entrypoint` when you `docker exec`.

## How We Build

- **Upstream parity** — every Python package shared with `radixark/miles` is pinned to the upstream release image's version through a hash-locked
  `uv.lock`, and Miles' release wheels are checked against the upstream release's hashes before they are installed. The only deviations are security
  fixes, and the binaries rebuilt for Amazon Linux 2023's glibc.
- **Regression-tested** — every release is gated on unit tests, single-GPU kernel tests, multi-GPU GRPO, checkpoint-resume and SFT runs, a two-node
  GRPO run over EFA, and upstream Miles' own CPU test suites.
- **Security-patched** — continuously maintained with security patches from {{ aws }} on an Amazon Linux 2023 base.
