# Changelog

Changelog for the Ray Serve DLC images.

* * *

## v2.0.0 — 2026-12-14

**Tags:** `serve-ml-cuda-v2.0` · `serve-ml-cpu-v2.0` · `serve-ml-sagemaker-cuda-v2.0` · `serve-ml-sagemaker-cpu-v2.0`

**Bundled versions:** Ray 2.61.0 · CUDA 13.0.2 (GPU) · Python 3.13.12 · PyTorch 2.15.0 · torchaudio 2.11.1 · torchvision 0.29.2 · torchcodec 1.0.0 ·
FFmpeg 9.1 · Transformers 5.19.0

### Highlights

- CUDA 12.9.1 → 13.0.2 in the GPU images. CUDA 13 needs NVIDIA driver 580 or newer; on hosts with an older driver, the entrypoint switches to the
  bundled CUDA forward-compatibility libraries
- PyTorch 2.10.0 → 2.15.0
- FFmpeg 8.0.1 → 9.1

### Notes

- FFmpeg 9 removed the NPP filters. Use `scale_cuda` instead of `scale_npp` and `transpose_cuda` instead of `transpose_npp`
- FFmpeg 9 removed the `-vsync` option. Use the output option `-fps_mode` instead, for example `-fps_mode passthrough` for `-vsync 0`
- The v1 images (`serve-ml-*-v1`) no longer receive updates. Move to `serve-ml-*-v2`

* * *

## v1.6.0 — 2026-12-09

**Tags:** `serve-ml-cuda-v1.6` · `serve-ml-cpu-v1.6` · `serve-ml-sagemaker-cuda-v1.6` · `serve-ml-sagemaker-cpu-v1.6`

### Changes

- Upgraded Ray from 2.59.0 to 2.61.0
- Ray 2.61 requires an auth token for every cluster. The entrypoints now create one before starting Ray, so no action is needed, and requests to the
  Ray Serve HTTP endpoint don't need it. If you override the entrypoint and run `ray start` yourself, run `ray get-auth-token --generate` first or set
  `RAY_AUTH_TOKEN`
- Removed the copy of aiohttp and its dependencies that Ray bundles for its runtime-env agent, so the agent uses the image's own aiohttp

* * *

## v1.5.0 — 2026-10-08

**Tags:** `serve-ml-cuda-v1.5` · `serve-ml-cpu-v1.5` · `serve-ml-sagemaker-cuda-v1.5` · `serve-ml-sagemaker-cpu-v1.5`

### Changes

- Upgraded Ray from 2.57.0 to 2.59.0
- Upgraded Transformers to 5.19.0, uvicorn to 0.54.0 and OpenCV to 4.14.0.94
- Removed `ray_dist.jar`, which is only used by Ray Java workers, along with its bundled Java dependencies
- Refreshed the transitive dependencies, including protobuf 7.36.2

* * *

## v1.4.0 — 2026-08-12

**Tags:** `serve-ml-cuda-v1.4` · `serve-ml-cpu-v1.4` · `serve-ml-sagemaker-cuda-v1.4` · `serve-ml-sagemaker-cpu-v1.4`

### Changes

- Upgraded Ray from 2.56.1 to 2.57.0
- Added `RAYSERVE_BACKEND_TIMEOUT` to tune the adapter's internal request timeout to the Ray Serve backend

* * *

## v1.3.0 — 2026-08-05

**Tags:** `serve-ml-cuda-v1.3` · `serve-ml-cpu-v1.3` · `serve-ml-sagemaker-cuda-v1.3` · `serve-ml-sagemaker-cpu-v1.3`

### Changes

- Upgraded Ray from 2.55.1 to 2.56.1

* * *

## v1.2.0 — 2026-06-02

**Tags:** `serve-ml-cuda-v1.2` · `serve-ml-cpu-v1.2` · `serve-ml-sagemaker-cuda-v1.2` · `serve-ml-sagemaker-cpu-v1.2`

### Changes

- Fixed SageMaker adapter to forward `X-Amzn-SageMaker-*` headers through Ray Serve to deployments
- Added unit test coverage for the SageMaker serve adapter

* * *

## v1.1.0 — 2026-05-12

**Tags:** `serve-ml-cuda-v1.1` · `serve-ml-cpu-v1.1` · `serve-ml-sagemaker-cuda-v1.1` · `serve-ml-sagemaker-cpu-v1.1`

### Changes

- Upgraded Ray from 2.54.1 to 2.55.1
- Upgraded Transformers from 5.5.4 to 5.8.0

* * *

## v1.0.0 — 2026-04-23

**Tags:** `serve-ml-cuda-v1.0` · `serve-ml-cpu-v1.0` · `serve-ml-sagemaker-cuda-v1.0` · `serve-ml-sagemaker-cpu-v1.0`

### Highlights

- Initial release of Ray Serve DLC images on Amazon Linux 2023
- GPU and CPU variants for both EC2 and SageMaker
- Ray 2.54.1 with PyTorch, CUDA 12.9, Python 3.13
- Model package structure: `config.yaml` + `deployment.py` + optional `code/requirements.txt`
- SageMaker adapter with `/ping` and `/invocations` endpoints
- Automatic runtime dependency installation from `requirements.txt`
- CodeArtifact support for private dependencies
- Security-hardened Python build
