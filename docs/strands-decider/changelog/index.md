# Changelog

Changelog for the Amazon Linux 2023-based strands-decider images.

* * *

## v1.1.0 — 2026-12-04

**Tags:** `serve-sagemaker-cuda` · `serve-sagemaker-cuda-v1` · `serve-sagemaker-cuda-v1.1` · `serve-sagemaker-cuda-v1.1.0`

**strands-decider source:** [`3890a80`](https://github.com/strands-labs/strands-decider/commit/3890a80ce2bb631f7ac0f7be75409f1029aeacc1)
(`0.4.1.dev16`)

### Highlights

- Serves the strands-decider v2 models: Gemma 4 E2B, E4B, 12B, 26B-A4B and 31B (`-v2-2611`). A v2 checkpoint holds every weight it loads, with no
  separate base model, and the container finds it under `/opt/ml/model` as it does a v1 checkpoint.
- Image input on v2 checkpoints: requests may carry base64 `images`. torchvision 0.22.1 (CUDA 12.8 build) and Pillow are added for the Gemma 4 image
  processors.
- `DECIDER_DEVICE_MAP=auto` splits v2 models across GPUs too: the 26B-A4B and 31B serve on four or eight L40S GPUs.
- v2 requests that wait longer than `DECIDER_QUEUE_TIMEOUT` (new, 45 seconds) for the model are answered with HTTP 503, inside {{ sagemaker }}'s
  60-second invocation limit. `DECIDER_MAX_CONCURRENCY=0` removes the cap for v2 as for v1.
- v1 models are served as before, with the strands-decider fixes since 0.3.1. A v1 checkpoint that lacks decoder weights is now refused at load.

### Supported Models

- v2: `strands-decider-E2B-gemma4-v2-2611` and `strands-decider-E4B-gemma4-v2-2611`, tested on one L4 (the E2B also on a {{ sagemaker }} endpoint);
  `strands-decider-12B-gemma4-v2-2611`, tested on one L40S; `strands-decider-26B-A4B-gemma4-v2-2611` and `strands-decider-31B-gemma4-v2-2611`, tested
  across L40S GPUs with `DECIDER_DEVICE_MAP=auto`.
- v1: the five models of v1.0.0, tested as before.

* * *

## v1.0.0 — 2026-11-10

**Tags:** `serve-sagemaker-cuda` · `serve-sagemaker-cuda-v1` · `serve-sagemaker-cuda-v1.0` · `serve-sagemaker-cuda-v1.0.0`

**strands-decider source:** [`9a7470e`](https://github.com/strands-labs/strands-decider/commit/9a7470eb90e5afe5ae9f0e1dfc52d65bd3ab71b7)
(`0.3.1.dev1`)

### Highlights

- Initial release of the strands-decider inference container on Amazon Linux 2023, for {{ sagemaker }} real-time endpoints on NVIDIA GPUs (port 8080).
- Serves `strands-decider serve`: `POST /invocations` and `POST /v1/systemone` answer `noul`, `choice`, and `score` questions with calibrated
  probabilities, and `GET /ping` reports readiness.
- Finds the checkpoint under `/opt/ml/model` and loads the base model from `base/` with no network access.
- Warms up before `/ping` succeeds, so the first request does not wait for kernel compiles.
- Runs one request on the model at a time by default (`DECIDER_MAX_CONCURRENCY=1`), so bursts of large requests queue instead of running out of GPU
  memory.
- Splits a model larger than one GPU across the instance's GPUs with `DECIDER_DEVICE_MAP=auto`.
- PyTorch 2.7.1 (CUDA 12.8) on the CUDA 12.9 base image, Python 3.13, transformers 5.19.0, flash-linear-attention, and a compiled causal-conv1d 1.7.0.

### Supported Models at Launch

- `strands-decider-2B-qwen3.5-v1-2610`, `strands-decider-E2B-gemma4-v1-2610`, and `strands-decider-E4B-gemma4-v1-2610`, tested on one L4.
- `strands-decider-12B-gemma4-v1-2610`, tested on one L40S.
- `strands-decider-26B-A4B-gemma4-v1-2610`, tested across L40S GPUs with `DECIDER_DEVICE_MAP=auto`.
