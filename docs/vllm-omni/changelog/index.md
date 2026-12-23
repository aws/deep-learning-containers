# Changelog

Changelog for the Amazon Linux 2023-based vLLM-Omni images (`omni-cuda`, `omni-sagemaker-cuda`).

* * *

## v1.10.0 — 2026-12-23

**Tags:** `omni-cuda-v1.10` · `omni-sagemaker-cuda-v1.10`

**vLLM-Omni source:** [v0.34.0](https://github.com/vllm-project/vllm-omni/releases/tag/v0.34.0) on upstream vLLM
[v0.34.0](https://github.com/vllm-project/vllm/releases/tag/v0.34.0) —
[full upstream diff](https://github.com/vllm-project/vllm-omni/compare/v0.32.0...v0.34.0)

**DLC PR:** [#7174](https://github.com/aws/deep-learning-containers/pull/7174)

**Bundled versions:** CUDA 13.0.2 · Python 3.12 · PyTorch 2.14.0 · FlashInfer 0.7.3 · Transformers 5.22.2 · DeepEP
[874779c](https://github.com/amazon-contributing/DeepEP/commit/874779c9ccd2294b56304bd6cc5f138f1f71d097) · NCCL 2.31.2

### Changes

- vLLM-Omni 0.32.0 → 0.34.0 on vLLM 0.32.0 → 0.34.0, PyTorch 2.13.0 → 2.14.0, FlashInfer 0.7.0.post1 → 0.7.3, Transformers 5.19.0 → 5.22.2.
- **Breaking:** a flat flag that reaches more than one stage of a multi-stage model now stops startup with
  `stage-specific flags targeting multiple stages`. For example, CosyVoice3 fails with `--enforce-eager` on EC2 or `SM_VLLM_ENFORCE_EAGER=true` on
  SageMaker. Set per-stage options with `--stage-overrides` or a deploy YAML instead.
- New smoke tests on both images for the segmentation and depth routes: `/v1/images/segmentations` and `/v1/videos/segmentations` with SAM 3, and
  `/v1/videos/depth` with Video-Depth-Anything-Small. These routes take only `multipart/form-data` with an image or video file.
- The OpenTelemetry SDK and exporters are installed with vLLM-Omni and move from 1.40.0 to 1.46.2, since vLLM-Omni 0.34.0 needs
  `opentelemetry-api>=1.45.1`.
- Mooncake 0.3.13.post1 → 0.3.14, and its Go etcd client (`libetcd_wrapper.so`) is rebuilt with Go 1.27.5.
- `model-hosting-container-standards` is upgraded to the latest 0.x on every build (0.1.17).

* * *

## v1.9.0 — 2026-11-14

**Tags:** `omni-cuda-v1.9` · `omni-sagemaker-cuda-v1.9`

**vLLM-Omni source:** [v0.32.0](https://github.com/vllm-project/vllm-omni/releases/tag/v0.32.0) on upstream vLLM
[v0.32.0](https://github.com/vllm-project/vllm/releases/tag/v0.32.0) —
[full upstream diff](https://github.com/vllm-project/vllm-omni/compare/v0.29.0rc1...v0.32.0)

**DLC PR:** [#6882](https://github.com/aws/deep-learning-containers/pull/6882)

**Bundled versions:** CUDA 13.0.2 · Python 3.12 · PyTorch 2.13.0 · FlashInfer 0.7.0.post1 · Transformers 5.19.0 · DeepEP
[874779c](https://github.com/amazon-contributing/DeepEP/commit/874779c9ccd2294b56304bd6cc5f138f1f71d097) · NCCL 2.31.2

### Changes

- vLLM-Omni 0.29.0rc1 → 0.32.0 on vLLM 0.29.0 → 0.32.0, FlashInfer 0.6.18 → 0.7.0.post1, Transformers 5.14.1 → 5.19.0. `flashinfer-cubin` is now
  installed explicitly, since upstream vLLM no longer lists it in its CUDA requirements.
- **Breaking:** vLLM-Omni 0.32.0 rejects `enable_lora` and `max_lora_rank` for diffusion stages, so a diffusion model with `SM_VLLM_ENABLE_LORA` or
  `SM_VLLM_MAX_LORA_RANK` set fails to start. Remove both variables: diffusion stages always run the PEFT LoRA manager, and `SM_VLLM_LORA_MODULES`
  still registers adapters at startup.
- SageMaker: `SM_VLLM_API_KEY` is passed to vLLM-Omni as `VLLM_API_KEY`, and `SM_VLLM_HF_TOKEN` as `HF_TOKEN`, so neither appears in the startup logs.
  `SM_VLLM_API_KEY` takes a single key; a JSON list stops the container at startup
  ([#7011](https://github.com/aws/deep-learning-containers/pull/7011)).
- `silero-vad` 6.2.3 is bundled, so server VAD on turn-based `/v1/realtime` works without network access.
- Mooncake is pinned to 0.3.13.post1, and its Go etcd client (`libetcd_wrapper.so`) is rebuilt with Go 1.27.3 and patched Go modules.
- `gradio` is no longer installed (vLLM-Omni lists it only for its demos), so Pillow moves from 12.3.0 to 13.0.0.

* * *

## v1.8.0 — 2026-09-26

**Tags:** `omni-cuda-v1.8` · `omni-sagemaker-cuda-v1.8`

**vLLM-Omni source:** `0.29.0rc1` on upstream vLLM [v0.29.0](https://github.com/vllm-project/vllm/releases/tag/v0.29.0) —
[full upstream diff](https://github.com/vllm-project/vllm-omni/compare/v0.28.0...v0.29.0rc1)

**DLC PR:** [#6736](https://github.com/aws/deep-learning-containers/pull/6736)

**Bundled versions:** CUDA 13.0.2 · Python 3.12 · FlashInfer 0.6.18 · DeepEP
[874779c](https://github.com/amazon-contributing/DeepEP/commit/874779c9ccd2294b56304bd6cc5f138f1f71d097) · NCCL 2.31.2 · EFA 1.50.0

### Changes

- Bumped vLLM-Omni to `0.29.0rc1` on vLLM 0.29.0, up from 0.28.0, with FlashInfer 0.6.18 and the `instanttensor` and `modelexpress` extras
- **DeepEP v2 over EFA** — DeepEP now builds from the [amazon-contributing/DeepEP](https://github.com/amazon-contributing/DeepEP) fork, which adds an
  NCCL/GIN backend for expert-parallel all-to-all over EFA
- NCCL 2.30.7 → 2.31.2, and NVSHMEM now comes from the `nvidia-nvshmem-cu13` wheel. EFA 1.47.0 → 1.50.0

* * *

## v1.7.0 — 2026-09-21

**Tags:** `omni-cuda-v1.7` · `omni-sagemaker-cuda-v1.7`

**vLLM-Omni source:** [v0.28.0](https://github.com/vllm-project/vllm-omni/releases/tag/v0.28.0) (upstream vLLM v0.28.0) —
[full upstream diff](https://github.com/vllm-project/vllm-omni/compare/v0.26.0...v0.28.0)

**DLC PR:** [#6680](https://github.com/aws/deep-learning-containers/pull/6680)

### Highlights

- **PEFT LoRA validated on SageMaker.** A new endpoint test deploys an SD-3.5-medium image model with a baked-in PEFT LoRA adapter registered at
  startup (`SM_VLLM_ENABLE_LORA`, `SM_VLLM_LORA_MODULES`, `SM_VLLM_MAX_LORA_RANK`) and confirms that per-request adapter selection via the `lora`
  field on `/v1/images/generations` changes the generated image.

### Changes

- **Bundled-library bumps.** FlashInfer 0.6.14 → 0.6.16.post3; DeepEP repinned; NCCL pinned to 2.30.7 because DeepEPv2's GIN backend requires NCCL ≥
  2.30.4.
- **CUDA 13 mooncake wheel.** The KV-connector install now swaps `mooncake-transfer-engine` for its `-cuda13` variant to match the CUDA 13 base.
- **`transformers` requirement** widened to `>= 5.10.1, < 5.15` (5.15 introduces a breaking change).

### Notes

- No CUDA change — still CUDA 13.0.2 and Python 3.12. This is a framework bump (v1.6 → v1.7); the EC2 and SageMaker images are rebuilt in lockstep to
  keep the paired tags aligned.

* * *

## v1.6.0 — 2026-08-25

**Tags:** `omni-cuda-v1.6` · `omni-sagemaker-cuda-v1.6`

**vLLM-Omni source:** [v0.26.0](https://github.com/vllm-project/vllm-omni/releases/tag/v0.26.0) (unchanged from v1.5)

**DLC PR:** [#6564](https://github.com/aws/deep-learning-containers/pull/6564)

### Changes

- **SageMaker entrypoint — `SM_VLLM_*` argument handling.** The entrypoint previously built argv with one token per env var, so multi-value flags such
  as `--lora-modules` (declared `nargs="+"` upstream, along with ~20 other list-typed fields) could never receive more than one value, and
  `SM_VLLM_LORA_MODULES='[{...},{...}]'` failed to parse. The entrypoint now applies the same rule as vLLM's own config-file loader: a JSON array
  expands into one argv token per element, a JSON object stays a single token, and non-JSON values pass through untouched.
  - **Behavior change:** a JSON array in a list-typed env var such as `SM_VLLM_SERVED_MODEL_NAME='["a","b"]'` now yields two values instead of one
    literal string.

### Notes

- No framework bump — still tracks vLLM-Omni 0.26.0 (upstream vLLM v0.26.0). This is a DLC-minor release (v1.5 → v1.6) scoped to the SageMaker
  `SM_VLLM_*` fix above; the EC2 image is rebuilt in lockstep to keep the paired tags aligned.

* * *

## v1.5.0 — 2026-08-07

**Tags:** `omni-cuda-v1.5` · `omni-sagemaker-cuda-v1.5`

**vLLM-Omni source:** [v0.26.0](https://github.com/vllm-project/vllm-omni/releases/tag/v0.26.0)

### Highlights

- Upgraded to vLLM-Omni 0.26.0 — the first stable release since 0.20.0, skipping the `0.21.0rc1` pre-release the DLC had been tracking — aligned with
  upstream vLLM v0.26.0.
- **vLLM v0.26.0 Rust frontend (`vllm-rs`).** The build now compiles upstream's new Rust extension (rustup + protoc + `build_rust.sh`) before the
  wheel build; `VLLM_REQUIRE_RUST_FRONTEND=1` guards against silently shipping a wheel missing the `_rust_*.so` artifacts.
- **Bidirectional WebSocket streaming on SageMaker.** The SageMaker image now advertises
  `com.amazonaws.sagemaker.capabilities.bidirectional-streaming=true` and bridges SageMaker's Bidirectional Streaming API to vLLM-Omni's native
  WebSocket routes (e.g. `/v1/audio/speech/stream`) for low-latency streaming TTS and realtime sessions. See
  [SageMaker Deployment](../deployment/sagemaker.md).
- **CosyVoice3 fixed on 0.26.0.** `s3tokenizer==0.3.0` is now bundled — CosyVoice3's model code hard-imports it at load in 0.26.0, but upstream ships
  it only in a dev extra, so the base install previously failed with `ModuleNotFoundError`.
- FlashInfer bumped to 0.6.14; the local `transformers <5.9.0` cap is dropped (0.26.0 handles the Qwen3-TTS breakage in code).

### Changes

- FlashInfer JIT-cache install switched from `--extra-index-url` to `--index-url` (flashinfer-cubin left PyPI as of 0.6.14).
- Dropped the `+PTX` suffix from `torch_cuda_arch_list` (upstream filters the global PTX flag as a no-op).

### Known Issues

- The DeepGEMM `_C` extension is not built for this bump; the image falls back to the Python path. Follow-up planned.

* * *

## v1.4.0 — 2026-07-02

**Tags:** `omni-cuda-v1.4` · `omni-sagemaker-cuda-v1.4`

**vLLM-Omni source:** [v0.21.0rc1](https://github.com/vllm-project/vllm-omni/releases/tag/v0.21.0rc1) (unchanged from v1.3)

**DLC PR:** [#6298](https://github.com/aws/deep-learning-containers/pull/6298)

### Changes

- **SageMaker `/v1/videos` and `/v1/videos/sync` now accept `application/json` again.** The routing middleware restores JSON→multipart conversion for
  the form-data video routes, so clients can send a plain JSON body instead of hand-building multipart. The existing `multipart/form-data` path is
  unchanged (byte-for-byte passthrough), so callers already sending multipart need no changes.

### Notes

- No framework bump — still tracks vLLM-Omni 0.21.0rc1 (upstream vLLM v0.21.0). This is a DLC-minor release (v1.3 → v1.4) scoped to the SageMaker
  video-route change above.

* * *

## v1.3.0 — 2026-05-21

**Tags:** `omni-cuda-v1.3` · `omni-sagemaker-cuda-v1.3`

**vLLM-Omni source:** [v0.21.0rc1](https://github.com/vllm-project/vllm-omni/releases/tag/v0.21.0rc1) (pre-release, tracking upstream vLLM v0.21.0)

**DLC PR:** [#6110](https://github.com/aws/deep-learning-containers/pull/6110)

### Highlights

- Upgraded to vLLM-Omni 0.21.0rc1, aligned with upstream vLLM v0.21.0
- Cherry-picked upstream Dockerfile fixes for cublas headers (JIT), flashinfer cubin layering, and the `nixl-cu13` install ordering for matching
  `nixl_ep_cpp.so`

### Fixes

- **Voice-clone TTS (Qwen3-TTS-Base) throughput restored** — the upstream Code2Wav decode-chunk un-batching regression flagged in v1.1 is resolved in
  vllm-omni 0.21.0rc1.

### Known Issues

- **Transformers pinned to `<5.9.0`.** Transformers 5.9.0 removed the deprecated `input_embeds` alias and the `cache_position` kwarg from
  `create_causal_mask` / `create_sliding_window_causal_mask`, which breaks Qwen3-TTS decode in vllm-omni 0.21.0rc1. Upstream fix:
  [vllm-project/vllm-omni#3786](https://github.com/vllm-project/vllm-omni/pull/3786). Pin will be dropped once a vllm-omni release containing it
  ships.

* * *

## v1.2.0 — 2026-05-18

**Tags:** `omni-cuda-v1.2` · `omni-sagemaker-cuda-v1.2`

**vLLM-Omni source:** [v0.20.0](https://github.com/vllm-project/vllm-omni/releases/tag/v0.20.0) (unchanged from v1.1)

**DLC PR:** [#6101](https://github.com/aws/deep-learning-containers/pull/6101)

### Changes

- **SageMaker `/v1/videos` and `/v1/videos/sync` now require `multipart/form-data` directly.** The routing middleware no longer auto-converts JSON
  request bodies to multipart. Clients must build the multipart body locally and pass `ContentType="multipart/form-data; boundary=..."` to
  `InvokeEndpoint`; SageMaker forwards the body and `ContentType` through to the model server unchanged.
- See `examples/vllm-omni/sagemaker/deploy_video_sync.py` for the updated invocation pattern.

### Migration

- Clients that previously sent JSON to `/v1/videos*` via SageMaker `CustomAttributes` routing must switch to a pre-built multipart body. JSON requests
  to these routes will now reach the model server unconverted and fail.

* * *

## v1.1.0 — 2026-05-12

**Tags:** `omni-cuda-v1.1` · `omni-sagemaker-cuda-v1.1`

**vLLM-Omni source:** [v0.20.0](https://github.com/vllm-project/vllm-omni/releases/tag/v0.20.0)

### Highlights

- Upgraded to vLLM-Omni 0.20.0, aligned with upstream vLLM v0.20.0
- CUDA bumped from 12.9 to 13.0
- New `/v1/audio/generate` endpoint for diffusion-based audio generation
- New `/v1/videos/sync` endpoint — blocks until complete and returns raw MP4, enabling video generation on SageMaker

### New Models

- **ERNIE-Image-Turbo** — 8-step distilled DiT image generation
- **Wan2.1-VACE-1.3B** — unified video creation/editing pipeline
- **Stable-Audio-Open-1.0** — text-to-audio diffusion
- **CosyVoice3-0.5B** — zero-shot voice cloning

### Changes

- Added `numactl` for fastsafetensors compatibility with CUDA 13
- Added `VLLM_ENABLE_CUDA_COMPATIBILITY=0` env (set to `1` for hosts with older NVIDIA drivers)
- Removed `sox` system dependency (no longer needed by vllm-omni)
- Expanded smoke-test matrix from 6 to 9 models with performance benchmarks

### Known Issues

- Voice-clone TTS (Qwen3-TTS-Base) throughput regression vs v1.0 due to upstream Code2Wav un-batching. Fix merged upstream, pending next release.

* * *

## v1.0.0 — 2026-04-24

**Tags:** `omni-cuda-v1.0` · `omni-sagemaker-cuda-v1.0`

**vLLM-Omni source:** [v0.18.0](https://github.com/vllm-project/vllm-omni/releases/tag/v0.18.0)

### Highlights

- Initial release of vLLM-Omni containers on Amazon Linux 2023
- Serves TTS, image generation, video generation, and multimodal chat through OpenAI-compatible APIs
- SageMaker routing middleware for dispatching `/invocations` to any omni endpoint via `CustomAttributes`
- Built on CUDA 12.9 with Python 3.12

### Supported Models at Launch

- Qwen3-TTS-1.7B (preset voice + voice-clone)
- FLUX.2-klein-4B (image generation)
- Wan2.1-T2V-1.3B (video generation)
- Qwen2.5-Omni-3B (multimodal chat)
