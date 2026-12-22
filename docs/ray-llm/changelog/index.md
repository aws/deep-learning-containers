# Changelog

Changelog for the Amazon Linux 2023-based Ray LLM DLC images (`serve-llm-cuda`).

* * *

## Ray LLM v1.2 — 2026-12-21

**Tags:** `serve-llm-cuda` · `serve-llm-cuda-v1` · `serve-llm-cuda-v1.2` · `serve-llm-cuda-v1.2.0`

### Changes

- Upgraded Ray from 2.60.0 to 2.61.0
- Ray 2.61 enables token authentication for every cluster. On {{ eks_short }}, set `authOptions.mode: token` under `rayClusterConfig` in the
  `RayService` and KubeRay (1.5.1 or newer) creates the token and injects it into every pod; see
  [Token authentication](../deployment/eks.md#token-authentication). On
  {{ ec2_short }}, `serve run` starts a local Ray instance and Ray provisions its token, so no change is needed. The Serve endpoint on port 8000
  doesn't use the token
- Upgraded vLLM from 0.29.0 to 0.34.0, the version `ray[llm]` 2.61.0 pins
- Upgraded PyTorch from 2.13.0 to 2.14.0 (`torchvision` 0.29.0; `torchaudio` stays 2.11.0)
- Upgraded Transformers from 5.17.0 to 5.22.2 and `huggingface-hub` from 1.33.0 to 2.7.0, which vLLM 0.34 needs
- Upgraded FlashInfer from 0.6.18 to 0.7.3
- Upgraded NCCL from 2.29.7 to 2.30.7

* * *

## Ray LLM v1.1 — 2026-11-07

**Tags:** `serve-llm-cuda` · `serve-llm-cuda-v1` · `serve-llm-cuda-v1.1` · `serve-llm-cuda-v1.1.0`

### Changes

- Upgraded Ray from 2.58.0 to 2.60.0
- Upgraded vLLM from 0.26.0 to 0.29.0, the version `ray[llm]` 2.60.0 pins
- Upgraded PyTorch from 2.11.0 to 2.13.0 (`torchvision` 0.28.0; `torchaudio` stays 2.11.0)
- Upgraded Transformers to 5.17.0 and FastAPI to 0.136.3
- Upgraded NCCL from 2.28.9 to 2.29.7

* * *

## Ray LLM v1.0 — 2026-08-31

**Tags:** `serve-llm-cuda` · `serve-llm-cuda-v1` · `serve-llm-cuda-v1.0` · `serve-llm-cuda-v1.0.0`

### Highlights

- Initial release of the Ray LLM DLC images on Amazon Linux 2023
- Ray Serve + vLLM for OpenAI-compatible LLM serving on GPU, via `ray[llm]`'s `build_openai_app`
- Ray 2.58.0 and vLLM 0.26.0 on PyTorch 2.11.0, CUDA 13.0.2, Python 3.13
- Single-GPU serving on {{ ec2_short }}; multi-node tensor-parallel serving on {{ eks_short }} via KubeRay
- EFA support for multi-node networking
- Shares the `ray` ECR repository with the Ray Serve (`serve-ml`) and Ray Train (`train-ml`) images
