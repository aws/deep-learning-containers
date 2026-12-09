# Changelog

Changelog for the Amazon Linux 2023-based Miles DLC images.

* * *

## 0.2.0 — 2026-12-08

**Miles release:** [v0.2.0](https://github.com/radixark/miles/releases/tag/v0.2.0) · **DLC version:** v1.0

**Tags:** `0.2.0-gpu-py312-cu130-amzn2023-ec2` · `0.2.0-gpu-py312-cu130-amzn2023-ec2-v1.0` · `0.2-gpu-py312-cu130-amzn2023-ec2` ·
`0.2-gpu-py312-cu130-amzn2023-ec2-v1`

**Bundled versions:** SGLang 0.5.24.dev96 · Megatron-LM core 0.19.0 · PyTorch 2.14.1 · CUDA 13.0.3 · NCCL 2.30.7 · Ray 2.58.1 · Transformer Engine
2.17.0 · Python 3.12

### Changes

- Initial release of the Miles image for {{ ec2_short }} and {{ eks_short }}, matching the upstream `radixark/miles` v0.2.0 release image: the same
  Miles, SGLang and Megatron-LM commits, Python package versions and source layout.
- EFA with OpenMPI, the AWS NCCL OFI plugin and GDRCopy for multi-node training, and the NCCL tests in `/usr/local/bin`.
- Built for A100, A10G, L4, L40S, H100, H200, B200 and B300 GPUs.
