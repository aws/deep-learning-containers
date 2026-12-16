# Changelog

Changelog for the Amazon Linux 2023-based SGLang images (`server-cuda`, `server-sagemaker-cuda`).

* * *

## v1.6.0 — 2026-12-08

**Tags:** `server-sagemaker-cuda-v1.6` (SageMaker only; the EC2 image stays at `server-cuda-v1.5`)

**SGLang source:** [297e54f](https://github.com/sgl-project/sglang/commit/297e54fd105e974cdf401e5b4d20253a22c16f90) (`0.5.23+amzn2023.297e54f`),
unchanged from v1.5.0

**Bundled versions:** CUDA 13.0.3 · Python 3.12 · PyTorch 2.14.1 · sgl-kernel 0.4.10 · FlashInfer 0.7.2 · Mooncake 0.3.13.post1 · DeepEP
[874779c](https://github.com/amazon-contributing/DeepEP/commit/874779c9ccd2294b56304bd6cc5f138f1f71d097) · NCCL 2.31.2 · cuDNN 9.24.0.43

### Changes

- SageMaker `/invocations` can be routed to other SGLang routes: per request with `CustomAttributes="route=<path>"`, per endpoint with
  `SAGEMAKER_INVOCATIONS_ROUTE`, and automatically to `/v1/systemone` for decision models such as
  [Clef](../deployment/sagemaker.md#decision-models-clef). SGLang's admin routes stay unreachable through `/invocations`
  ([#7108](https://github.com/aws/deep-learning-containers/pull/7108))

* * *

## v1.5.0 — 2026-11-18

**Tags:** `server-cuda-v1.5` · `server-sagemaker-cuda-v1.5`

**SGLang source:** [297e54f](https://github.com/sgl-project/sglang/commit/297e54fd105e974cdf401e5b4d20253a22c16f90) (`0.5.23+amzn2023.297e54f`)

**Bundled versions:** CUDA 13.0.3 · Python 3.12 · PyTorch 2.14.1 · sgl-kernel 0.4.10 · FlashInfer 0.7.2 · Mooncake 0.3.13.post1 · DeepEP
[874779c](https://github.com/amazon-contributing/DeepEP/commit/874779c9ccd2294b56304bd6cc5f138f1f71d097) · NCCL 2.31.2 · cuDNN 9.24.0.43

### Changes

- Bumped SGLang to `0.5.23` (upstream commit `297e54f`), up from 0.5.19 ([#7045](https://github.com/aws/deep-learning-containers/pull/7045),
  [upstream changes](https://github.com/sgl-project/sglang/compare/0bcd822377da7b5718e674eaf9c870d349424dd1...297e54fd105e974cdf401e5b4d20253a22c16f90))
- PyTorch 2.13.0 → 2.14.1, sgl-kernel 0.4.6.post1 → 0.4.10, FlashInfer 0.6.18 → 0.7.2, cutlass-dsl 4.6.2 → 4.8.0, cuDNN 9.16.0.29 → 9.24.0.43,
  cuSparseLt 0.8.1
- FlashMLA now comes from the `sgl-flash-mla` wheel that SGLang depends on, replacing the from-source build
- Mooncake 0.3.13 → 0.3.13.post1, now installed as `mooncake-transfer-engine-cuda13`
- EFA is rebuilt daily from the latest installer ([#7056](https://github.com/aws/deep-learning-containers/pull/7056))

* * *

## v1.4.0 — 2026-09-24

**Tags:** `server-cuda-v1.4` · `server-sagemaker-cuda-v1.4`

**SGLang source:** [0bcd822](https://github.com/sgl-project/sglang/commit/0bcd822377da7b5718e674eaf9c870d349424dd1) (`0.5.19+amzn2023.0bcd822`)

**Bundled versions:** CUDA 13.0.3 · Python 3.12 · PyTorch 2.13.0 · sgl-kernel 0.4.6.post1 · FlashInfer 0.6.18 · Mooncake 0.3.13 · DeepEP
[874779c](https://github.com/amazon-contributing/DeepEP/commit/874779c9ccd2294b56304bd6cc5f138f1f71d097) · NCCL 2.31.2 · EFA 1.50.0

### Changes

- Bumped SGLang to `0.5.19` (upstream commit `0bcd822`), up from 0.5.17, with PyTorch 2.13.0 and cutlass-dsl 4.6.2
- **DeepEP v2 over EFA** ([#6745](https://github.com/aws/deep-learning-containers/pull/6745)) — DeepEP now builds from the
  [amazon-contributing/DeepEP](https://github.com/amazon-contributing/DeepEP) fork, which adds an NCCL/GIN backend for expert-parallel all-to-all over
  EFA
- NCCL 2.30.4 → 2.31.2, required by that backend and checked at runtime. EFA 1.49.0 → 1.50.0

* * *

## v1.3.0 — 2026-08-17

**Tags:** `server-cuda-v1.3` · `server-sagemaker-cuda-v1.3`

**SGLang source:** [2948168](https://github.com/sgl-project/sglang/commit/29481685462732237d80d86076d6563e1f658102) (`0.5.17+amzn2023.2948168`)

**Bundled versions:** CUDA 13.0.3 · Python 3.12 · PyTorch 2.11.0 · sgl-kernel 0.4.5 · FlashInfer 0.6.15.post1 · Mooncake 0.3.12.post1 · NCCL 2.30.4

### Highlights

- Bumped SGLang to `0.5.17` (upstream commit `2948168`)
- **Kimi-K3 support** (2.8T MoE, MXFP4) on the AL2023 image ([#6514](https://github.com/aws/deep-learning-containers/pull/6514)) — added
  `cuda-nvrtc-devel` so Kimi-K3's JIT-compiled MoE kernels build at first use (the runtime previously died in FlashInfer autotune with "ninja: build
  stopped"), plus a compile-and-link probe that fails the build rather than the model server on a future toolkit-layout change
- Upgraded stack: sgl-kernel `0.4.5`, FlashInfer `0.6.15.post1`, Mooncake `0.3.12.post1`

* * *

## v1.2.0 — 2026-07-06

**Tags:** `server-cuda-v1.2` · `server-sagemaker-cuda-v1.2`

**SGLang source:** [bc8b3ab](https://github.com/sgl-project/sglang/commit/bc8b3ab1f55c60951b586d84d4aec773a6f654df) (`0.5.14+amzn2023.bc8b3ab`)

**Bundled versions:** CUDA 13.0.3 · Python 3.12 · PyTorch 2.11.0 · sgl-kernel 0.4.4 · FlashInfer 0.6.12 · Mooncake 0.3.11.post1 · NCCL 2.30.4

### Highlights

- Bumped SGLang to `0.5.14` (upstream commit `bc8b3ab`)
- Added support for **[NVIDIA LocateAnything-3B](https://huggingface.co/nvidia/LocateAnything-3B)** — a multimodal vision-grounding model that returns
  bounding boxes (`<box>…</box>`) for objects matching a text description. Bundled the `decord`, `lmdb`, and `peft` runtime dependencies required by
  the model's custom Hugging Face processors
- Upgraded EFA to `1.49.0`
- Upgraded stack: sgl-kernel `0.4.4`, FlashInfer `0.6.12`, Mooncake `0.3.11.post1`, NCCL `2.30.4`, gdrcopy `2.6`, Rust `1.96.1`

### Security

- Allowlisted CVE-2026-27145 (Go stdlib `x509` `VerifyHostname` CPU exhaustion) — embedded in Mooncake's `libetcd_wrapper.so`; cannot be patched
  without an upstream Mooncake rebuild with Go 1.26.4+

* * *

## v1.1.0 — 2026-06-29

**Tags:** `server-cuda-v1.1` · `server-sagemaker-cuda-v1.1`

**SGLang source:** [66ab5c9](https://github.com/sgl-project/sglang/commit/66ab5c9c7a425ef746725b8a8d7210d434eadac2) (`0.5.13+amzn2023.66ab5c9`)

**Bundled versions:** CUDA 13.0.3 · Python 3.12 · PyTorch 2.11.0 · sgl-kernel 0.4.3 · FlashInfer 0.6.11.post1 · Mooncake 0.3.9 · NCCL 2.28.3

### Highlights

- Bumped SGLang to `0.5.13` (upstream commit `66ab5c9`)
- Added **[NIXL](https://github.com/ai-dynamo/nixl)** KV connector (`nixl` + matching `nixl-cu13`) for prefill/decode disaggregation KV transfer
- Added **[runai-model-streamer](https://github.com/run-ai/runai-model-streamer)** with the `[s3,gcs,azure]` extras for fast weight streaming from
  object storage (`sglang[all]` omits the `[s3]` extra)

### Security

- Patched starlette CVE [GHSA-82w8-qh3p-5jfq](https://github.com/advisories/GHSA-82w8-qh3p-5jfq) — pinned `starlette>=1.3.1`
- Removed the build-only `rust/` source tree from the runtime stage (only the compiled `sglang-router` binary ships); resolves a pyo3 CVE
  [GHSA-36hh-v3qg-5jq4](https://github.com/advisories/GHSA-36hh-v3qg-5jq4) flagged on the leftover `Cargo.lock`

* * *

## v1.0.0 — 2026-06-12

**Tags:** `server-cuda-v1.0` · `server-sagemaker-cuda-v1.0`

**SGLang source:** [578d27e](https://github.com/sgl-project/sglang/commit/578d27e56acd6786eb7067b9e1583232fd1d998e) (`0.5.12+amzn2023.578d27e`)

**Bundled versions:** CUDA 13.0.3 · Python 3.12 · PyTorch 2.11.0 · sgl-kernel 0.4.3 · FlashInfer 0.6.11.post1 · Mooncake 0.3.9 · NCCL 2.28.3

### Highlights

- Initial release of SGLang Server containers on Amazon Linux 2023
- Built from upstream SGLang source (not the pre-built `lmsysorg/sglang` image)
- Simplified tag format: `server-cuda[-vMAJOR[.MINOR[.PATCH]]]`
- OpenAI-compatible API server on port 30000 (EC2 / EKS) and 8080 (SageMaker)
- Multi-GPU inference via tensor parallelism with NCCL
- CUDA 13.0 build targeting H100 (sm_90) and Blackwell (sm_100, sm_103)
- EFA support for multi-node deployments
- DeepEP expert-parallel kernels and Mooncake KV-cache transfer bundled for large MoE models
