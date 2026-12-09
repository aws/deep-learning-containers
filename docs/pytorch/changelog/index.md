# Changelog

Changelog for the Amazon Linux 2023-based PyTorch images (`2.15-cu134-amzn2023`, `2.15-cpu-amzn2023`, and the corresponding `*-sagemaker` variants).

* * *

## PyTorch 2.15 — 2026-12-07

**Tags:** `2.15-cu134-amzn2023` · `2.15-cpu-amzn2023` · `2.15-cu134-amzn2023-sagemaker` · `2.15-cpu-amzn2023-sagemaker`

**Bundled versions:** PyTorch 2.15.0 · `torchvision` 0.29.2 · `torchaudio` 2.11.1 · CUDA 13.4.3 · Python 3.12 · NCCL 2.30.7 · EFA 1.52.0 · GDRCopy 2.7
· flash-attn 2.8.3.post2 · Transformer Engine 2.21.0 · DeepSpeed 0.20.0

### Highlights

- Bumped PyTorch to 2.15.0, with `torchvision` 0.29.2 and `torchaudio` 2.11.1
- GPU image moves to the `cu134` wheels on a CUDA 13.4.3 base; upstream no longer builds `cu130` wheels
- EFA upgraded to 1.52.0 and GDRCopy to 2.7; flash-attn 2.8.3.post2
- Transformer Engine upgraded to 2.21.0 and DeepSpeed to 0.20.0

* * *

## PyTorch 2.14 — 2026-09-28

**Tags:** `2.14-cu133-amzn2023` · `2.14-cpu-amzn2023` · `2.14-cu133-amzn2023-sagemaker` · `2.14-cpu-amzn2023-sagemaker`

**Bundled versions:** PyTorch 2.14.0 · `torchvision` 0.29.0 · `torchaudio` 2.11.0 · CUDA 13.3.1 · Python 3.12 · NCCL 2.30.7 · EFA 1.50.0 · GDRCopy 2.6
· flash-attn 2.8.3.post1 · Transformer Engine 2.18.0 · DeepSpeed 0.19.6

### Highlights

- Bumped PyTorch to 2.14.0, with `torchvision` 0.29.0
- CUDA patched to 13.3.1 and EFA to 1.50.0; flash-attn 2.8.3.post1
- Transformer Engine upgraded to 2.18.0 and DeepSpeed to 0.19.6

* * *

## PyTorch 2.13 — 2026-07-20

**Tags:** `2.13-cu133-amzn2023` · `2.13-cpu-amzn2023` · `2.13-cu133-amzn2023-sagemaker` · `2.13-cpu-amzn2023-sagemaker`

**Bundled versions:** PyTorch 2.13.0 · `torchvision` 0.28.0 · `torchaudio` 2.11.0 · CUDA 13.3.0 · Python 3.12 · NCCL 2.30.7 · EFA 1.49.0 · GDRCopy 2.6
· flash-attn 2.8.3 · Transformer Engine 2.17.0 · DeepSpeed 0.19.2

### Highlights

- Bumped PyTorch to 2.13.0, with `torchvision` 0.28.0
- CUDA upgraded to 13.3.0 (new `cu133` tag); NCCL bumped to 2.30.7 and EFA to 1.49.0 for improved multi-node collective performance
- Transformer Engine upgraded to 2.17.0 and DeepSpeed to 0.19.2

* * *

## PyTorch 2.12 — 2026-07-02

**Tags:** `2.12-cu130-amzn2023` · `2.12-cpu-amzn2023` · `2.12-cu130-amzn2023-sagemaker` · `2.12-cpu-amzn2023-sagemaker`

**Bundled versions:** PyTorch 2.12.1 · `torchvision` 0.27.1 · `torchaudio` 2.11.0 · CUDA 13.0.2 · Python 3.12 · NCCL 2.26.2 · EFA 1.47.0 · GDRCopy
2.4.4 · flash-attn 2.8.3 · Transformer Engine 2.12.0 · DeepSpeed 0.18.8

### Highlights

- Bumped PyTorch to 2.12.1, with `torchvision` 0.27.1
- 2.12.1 fixes a Triton illegal-memory-access in the `convolution2d_bwd_weight` kernel on B100/B200 (sm100) GPUs
  ([pytorch#187081](https://github.com/pytorch/pytorch/issues/187081))

* * *

## PyTorch 2.11 — 2026-04-30

**Tags:** `2.11-cu130-amzn2023` · `2.11-cpu-amzn2023` · `2.11-cu130-amzn2023-sagemaker` · `2.11-cpu-amzn2023-sagemaker`

### Highlights

- Initial release of PyTorch DLC images on Amazon Linux 2023
- PyTorch 2.11.0 (with `torchvision` 0.26.0 and `torchaudio` 2.11.0)
- CUDA 13.0.2, Python 3.12, NCCL 2.26.2 (GPU variants)
- EFA 1.47.0 with the AWS NCCL OFI plugin and GDRCopy 2.4.4 for multi-node training
- flash-attn 2.8.3 and Transformer Engine 2.12.0 for fused attention and FP8 training
- DeepSpeed 0.18.8 for memory-efficient large-model training
- NCCL `all_reduce_perf` binary at `/usr/local/bin/all_reduce_perf` for verifying EFA connectivity
- Pre-configured OpenSSH server (port 22) for inter-node MPI/`torchrun` launches
- SageMaker variants include the `sagemaker-pytorch-training` toolkit, MLflow, SHAP, smclarify, and SageMaker-specific data libraries
