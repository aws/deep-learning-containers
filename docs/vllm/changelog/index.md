# Changelog

Changelog for the Amazon Linux 2023-based vLLM images (`vllm`: `server-cuda`, `server-sagemaker-cuda`; `vllm-arm64`: `server-cpu`,
`server-sagemaker-cpu`, `server-cuda`).

* * *

## v2.11.0 — 2026-12-15

**Tags:** `server-cuda-v2.11` · `server-sagemaker-cuda-v2.11`

**vLLM source:** [dc7e387](https://github.com/vllm-project/vllm/commit/dc7e38717f81c2a678d2e3adf26024196bfc71ac) (`0.35.0+amzn2023.dc7e3871`)

**Bundled versions:** CUDA 13.0.2 · Python 3.12 · PyTorch 2.14.0 · FlashInfer 0.7.6.post1 · DeepEP
[874779c](https://github.com/amazon-contributing/DeepEP/commit/874779c9ccd2294b56304bd6cc5f138f1f71d097) · NCCL 2.31.2 · Mooncake 0.3.14

### Changes

- vLLM moves to upstream `main` at `dc7e387`, still past the `v0.35.0` tag, to include the NemotronForDecision architecture
  ([vllm#69723](https://github.com/vllm-project/vllm/pull/69723)) and a fix that keeps the data-parallel rank in generative scoring and decisions
  ([vllm#70847](https://github.com/vllm-project/vllm/pull/70847)) ([#7153](https://github.com/aws/deep-learning-containers/pull/7153),
  [upstream changes](https://github.com/vllm-project/vllm/compare/d6ee23fd2e8e9994ce05127c154f23822e8c1b50...dc7e38717f81c2a678d2e3adf26024196bfc71ac)).
- FlashInfer 0.7.6 → 0.7.6.post1, the upstream pin at that commit.

### Known Issues

- The built-in `LMCacheConnectorV1` fails to load. The bundled lmcache 0.5.8, which is upstream vLLM's pin, no longer has the
  `lmcache.integration.vllm.vllm_v1_adapter` module it imports ([vllm#69358](https://github.com/vllm-project/vllm/issues/69358)).

* * *

## v2.10.0 — 2026-12-10

**Tags:** `server-cuda-v2.10` · `server-sagemaker-cuda-v2.10`

**vLLM source:** [d6ee23f](https://github.com/vllm-project/vllm/commit/d6ee23fd2e8e9994ce05127c154f23822e8c1b50) (`0.35.0+amzn2023.d6ee23fd`)

**Bundled versions:** CUDA 13.0.2 · Python 3.12 · PyTorch 2.14.0 · FlashInfer 0.7.6 · DeepEP
[874779c](https://github.com/amazon-contributing/DeepEP/commit/874779c9ccd2294b56304bd6cc5f138f1f71d097) · NCCL 2.31.2 · Mooncake 0.3.14

### Changes

- vLLM 0.34.0 → 0.35.0, built from upstream `main` at `d6ee23f`, past the `v0.35.0` tag, to include Ergo support
  ([vllm#71117](https://github.com/vllm-project/vllm/pull/71117)), which missed the v0.35.0 cut
  ([#7138](https://github.com/aws/deep-learning-containers/pull/7138),
  [upstream changes](https://github.com/vllm-project/vllm/compare/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca...d6ee23fd2e8e9994ce05127c154f23822e8c1b50)).
- FlashInfer 0.7.3 → 0.7.6, the upstream pin at that commit.
- The images stay on CUDA 13.0.2 and Python 3.12; upstream v0.35.0 images moved to CUDA 13.2.1 and Python 3.14.
- SageMaker AI image: `PYTHONPATH` no longer ends in an empty entry, which put the working directory on `sys.path`.

### Known Issues

- LMCache doesn't work as shipped. The built-in `LMCacheConnectorV1` fails on vLLM 0.35
  ([vllm#69358](https://github.com/vllm-project/vllm/issues/69358)). `LMCacheMPConnector`, with an `lmcache server` running next to vLLM, fails at
  startup with the bundled lmcache 0.5.7.post1, which is upstream vLLM's pin. It works after upgrading lmcache to 0.5.9 or later.

* * *

## v1.2.0 — 2026-12-10 (ARM64 CPU)

**Tags:** `server-cpu-v1.2` · `server-sagemaker-cpu-v1.2`

**vLLM source:** [v0.35.0](https://github.com/vllm-project/vllm/releases/tag/v0.35.0) (`0.35.0+amzn2023.4cc0dd4c`)

**Bundled versions:** Python 3.12 · GCC 14 · tcmalloc

### Changes

- vLLM 0.33.0 → 0.35.0, built from the upstream `v0.35.0` release tag ([#7138](https://github.com/aws/deep-learning-containers/pull/7138),
  [upstream changes](https://github.com/vllm-project/vllm/compare/v0.33.0...v0.35.0)).

* * *

## v1.0.0 — 2026-12-08 (ARM64 GPU)

**Tags:** `server-cuda-v1.0`

**vLLM source:** [v0.34.0](https://github.com/vllm-project/vllm/releases/tag/v0.34.0) (`0.34.0+amzn2023.62d4bc3c`)

**Bundled versions:** CUDA 13.0.2 · Python 3.12 · FlashInfer 0.7.3 · DeepEP
[874779c](https://github.com/amazon-contributing/DeepEP/commit/874779c9ccd2294b56304bd6cc5f138f1f71d097) · NCCL 2.31.2 · Mooncake 0.3.14

### Highlights

- **Initial release** of vLLM for arm64 GPU instances on EC2 (GB200), built from source from the same Dockerfile as the x86 images, with kernels for
  sm 9.0, 10.0 and 10.3 ([#7082](https://github.com/aws/deep-learning-containers/pull/7082),
  [#7125](https://github.com/aws/deep-learning-containers/pull/7125))
- **64 KB page kernels:** every shared library is aligned for 64 KB pages, so the image runs on hosts with 64 KB page kernels
- **Multi-node:** DeepEP over EFA, and Mooncake 0.3.14 with the EFA and MNNVL transports
- **EC2 only:** there is no SageMaker AI variant of this image

* * *

## v2.9.0 — 2026-11-29

**Tags:** `server-cuda-v2.9` · `server-sagemaker-cuda-v2.9`

**vLLM source:** [v0.34.0](https://github.com/vllm-project/vllm/releases/tag/v0.34.0) (`0.34.0+amzn2023.62d4bc3c`)

**Bundled versions:** CUDA 13.0.2 · Python 3.12 · PyTorch 2.14.0 · FlashInfer 0.7.3 · DeepEP
[874779c](https://github.com/amazon-contributing/DeepEP/commit/874779c9ccd2294b56304bd6cc5f138f1f71d097) · NCCL 2.31.2 · Mooncake 0.3.14

### Changes

- vLLM 0.33.0 → 0.34.0, built from the upstream `v0.34.0` release tag ([#7094](https://github.com/aws/deep-learning-containers/pull/7094),
  [upstream changes](https://github.com/vllm-project/vllm/compare/v0.33.0...v0.34.0)).
- FlashInfer 0.7.2.post1 → 0.7.3, Mooncake 0.3.13.post1 → 0.3.14, Transformers 5.20.2 → 5.22.0.

* * *

## v1.1.0 — 2026-11-13 (ARM64 CPU)

**Tags:** `server-cpu-v1.1` · `server-sagemaker-cpu-v1.1`

**vLLM source:** [v0.33.0](https://github.com/vllm-project/vllm/releases/tag/v0.33.0) (`0.33.0+amzn2023.4ba787ec`)

**Bundled versions:** Python 3.12 · GCC 14 · tcmalloc

### Changes

- vLLM 0.30.0 → 0.33.0, built from the upstream `v0.33.0` release tag, matching the v2.8 GPU images
  ([#7016](https://github.com/aws/deep-learning-containers/pull/7016),
  [upstream changes](https://github.com/vllm-project/vllm/compare/ec4a3a537068db40afbc9374a67da719c8c9b964...v0.33.0)).
- `setuptools` raised to `>=80.10.1,<81` so the vendored `jaraco.context` is patched for CVE-2026-23949.

* * *

## v2.8.0 — 2026-11-08

**Tags:** `server-cuda-v2.8` · `server-sagemaker-cuda-v2.8`

**vLLM source:** [v0.33.0](https://github.com/vllm-project/vllm/releases/tag/v0.33.0) (`0.33.0+amzn2023.4ba787ec`)

**Bundled versions:** CUDA 13.0.2 · Python 3.12 · PyTorch 2.14.0 · FlashInfer 0.7.2.post1 · Transformers 5.20.2 · DeepEP
[874779c](https://github.com/amazon-contributing/DeepEP/commit/874779c9ccd2294b56304bd6cc5f138f1f71d097) · NCCL 2.31.2

### Changes

- vLLM 0.31.1 → 0.33.0, built from the upstream `v0.33.0` release tag ([#6977](https://github.com/aws/deep-learning-containers/pull/6977),
  [upstream changes](https://github.com/vllm-project/vllm/compare/1a3a7a8f01a8c1a3184151b8185072efda11daab...v0.33.0)). Reflection Beam support is now
  part of upstream vLLM, so the image no longer carries the v2.7 backport.
- PyTorch 2.13.0 → 2.14.0, FlashInfer 0.7.0.post1 → 0.7.2.post1, Transformers 5.19.0 → 5.20.2.
- `flashinfer-cubin` is now installed explicitly, since upstream vLLM no longer lists it in its CUDA requirements; `gguf` 0.19.0 added for GGUF
  checkpoints.
- Removed the `requirements.txt` files that PyNvVideoCodec installs with its samples and benchmarks; they pinned `torch==2.9.1` and showed up in image
  scans.

* * *

## v2.7.0 — 2026-10-14

**Tags:** `server-cuda-v2.7` · `server-sagemaker-cuda-v2.7`

**vLLM source:** [1a3a7a8](https://github.com/vllm-project/vllm/commit/1a3a7a8f01a8c1a3184151b8185072efda11daab) (`0.31.1+amzn2023.1a3a7a8f`)

**Bundled versions:** CUDA 13.0.2 · Python 3.12 · FlashInfer 0.7.0.post1 · Transformers 5.19.0 · DeepEP
[874779c](https://github.com/amazon-contributing/DeepEP/commit/874779c9ccd2294b56304bd6cc5f138f1f71d097) · NCCL 2.31.2

### Changes

- **Reflection Beam support** — [Beam](https://huggingface.co/reflection/Beam-1.0-501B-A23B) (501B total / 23B active parameters) with the `beam`
  reasoning and tool-call parsers and DFlash2 speculative decoding, backported onto `1a3a7a8` and validated offline.
- vLLM 0.30.0 → 0.31.1, FlashInfer 0.6.18.post1 → 0.7.0.post1, Transformers 5.15.1 → 5.19.0
  ([#6880](https://github.com/aws/deep-learning-containers/pull/6880)).
- NIXL 1.4.1 → 1.5.0; Mooncake now installs its CUDA 13 wheel.

* * *

## v1.0.0 — 2026-10-01 (ARM64 CPU)

**Tags:** `server-cpu-v1.0` · `server-sagemaker-cpu-v1.0`

**vLLM source:** [ec4a3a5](https://github.com/vllm-project/vllm/commit/ec4a3a537068db40afbc9374a67da719c8c9b964) (`0.30.0+amzn2023.ec4a3a53`)

**Bundled versions:** Python 3.12 · GCC 14 · tcmalloc

### Highlights

- **Initial release** of vLLM on AWS Graviton (ARM64) CPU for EC2 and SageMaker AI, built from source with the vLLM CPU backend and bf16 kernels
  ([#6732](https://github.com/aws/deep-learning-containers/pull/6732))
- **CPU memory defaults:** `VLLM_CPU_KVCACHE_SPACE` defaults to 40% of host RAM (minimum 2 GiB), since GPU memory-utilization flags do not apply on
  CPU
- **GCC 14 in the runtime image:** torch-inductor compiles CPU kernels at inference time and emits Armv9 flags on Graviton 4, which the default AL2023
  GCC 11 cannot compile

* * *

## v2.6.0 — 2026-09-26

**Tags:** `server-cuda-v2.6` · `server-sagemaker-cuda-v2.6`

**vLLM source:** [ec4a3a5](https://github.com/vllm-project/vllm/commit/ec4a3a537068db40afbc9374a67da719c8c9b964) (`0.30.0+amzn2023.ec4a3a53`),
unchanged from v2.5

**Bundled versions:** CUDA 13.0.2 · Python 3.12 · FlashInfer 0.6.18.post1 · Transformers 5.15.1 · DeepEP
[874779c](https://github.com/amazon-contributing/DeepEP/commit/874779c9ccd2294b56304bd6cc5f138f1f71d097) · NCCL 2.31.2 · EFA 1.50.0

### Changes

- **DeepEP v2 over EFA** ([#6730](https://github.com/aws/deep-learning-containers/pull/6730)) — DeepEP now builds from the
  [amazon-contributing/DeepEP](https://github.com/amazon-contributing/DeepEP) fork, which adds an NCCL/GIN backend for expert-parallel all-to-all over
  EFA.
- NCCL 2.30.7 → 2.31.2, required by that backend and checked at runtime. NVSHMEM now comes from the `nvidia-nvshmem-cu13` wheel.
- EFA 1.47.0 → 1.50.0.

* * *

## v2.5.0 — 2026-09-23

**Tags:** `server-cuda-v2.5` · `server-sagemaker-cuda-v2.5`

**vLLM source:** [ec4a3a5](https://github.com/vllm-project/vllm/commit/ec4a3a537068db40afbc9374a67da719c8c9b964) (`0.30.0+amzn2023.ec4a3a53`)

**Bundled versions:** CUDA 13.0.2 · Python 3.12 · FlashInfer 0.6.18.post1 · Transformers 5.17.0 · DeepEP
[d4f41e4](https://github.com/deepseek-ai/DeepEP/commit/d4f41e4e93602a15e95f55f6ee8df8f1aaa0e4bb)

### Highlights

- **vLLM 0.30.0** — two minor versions up from 0.27.1 (v2.4)
  ([compare](https://github.com/vllm-project/vllm/compare/v0.27.1...ec4a3a537068db40afbc9374a67da719c8c9b964))
- **New models** — DeepSeek-V4.1-Flash, GLM-5.3-Flash, K2-Horizon, Cohere Compass, Bailing V3 VL, Nanbeige4.2
- **Fast Start** — a per-GPU weight-cache daemon serves post-quantized, TP-sharded weights over CUDA IPC with `--load-format ipc_cache`
  ([#54921](https://github.com/vllm-project/vllm/pull/54921))
- **Watermarking** — Gumbel-max generation and detection with per-request opt-out ([#54053](https://github.com/vllm-project/vllm/pull/54053))
- **HiSparse** — sparse-MLA decode spills KV pages to pinned host memory via `HiSparseConnector`
  ([#53781](https://github.com/vllm-project/vllm/pull/53781))
- **FlashInfer 0.6.18.post1** — upgraded from 0.6.16.post3

### Changes

- **Built from `ec4a3a5`, not the `v0.30.0` tag** ([#6775](https://github.com/aws/deep-learning-containers/pull/6775)) — the tag predates upstream's
  Transformers 5.17 adaptation ([#56108](https://github.com/vllm-project/vllm/pull/56108), never backported), so it cannot run 5.17.0. This ref is
  that adaptation, keeping lighton-ocr-2-1b and mellum2-12b-a2.5b-thinking working without capping Transformers.

* * *

## v2.4.0 — 2026-08-25

**Tags:** `server-cuda-v2.4` · `server-sagemaker-cuda-v2.4`

**vLLM source:** [6adad08](https://github.com/vllm-project/vllm/commit/6adad08767583f52eb4d2122111af0bf638ed5e6) (`0.27.1+amzn2023.6adad087`)

**Bundled versions:** CUDA 13.0.2 · Python 3.12 · FlashInfer 0.6.16.post3 · DeepEP
[d4f41e4](https://github.com/deepseek-ai/DeepEP/commit/d4f41e4e93602a15e95f55f6ee8df8f1aaa0e4bb)

### Highlights

- **vLLM 0.27.1** — patch bump from 0.27.0 (v2.3); built from commit
  [6adad08](https://github.com/vllm-project/vllm/commit/6adad08767583f52eb4d2122111af0bf638ed5e6)
  ([compare](https://github.com/vllm-project/vllm/compare/v0.27.0...6adad08))
- **Muse Glimmer** — new model support
- **`SM_VLLM_*` multi-value argument fix (SageMaker only)** — see below

### Changes

- **SageMaker entrypoint — `SM_VLLM_*` argument handling** ([#6564](https://github.com/aws/deep-learning-containers/pull/6564)) — the entrypoint
  previously built argv with one token per env var, so multi-value flags such as `--lora-modules` (declared `nargs="+"` upstream, along with ~20 other
  list-typed fields) could never receive more than one value, and `SM_VLLM_LORA_MODULES='[{...},{...}]'` failed to parse. The entrypoint now applies
  the same rule as vLLM's own config-file loader: a JSON array expands into one argv token per element, a JSON object stays a single token, and
  non-JSON values pass through untouched.
  - **Behavior change:** a JSON array in a list-typed env var such as `SM_VLLM_SERVED_MODEL_NAME='["a","b"]'` now yields two values instead of one
    literal string.

* * *

## v2.3.0 — 2026-08-17

**Tags:** `server-cuda-v2.3` · `server-sagemaker-cuda-v2.3`

**vLLM source:** [4bdc8a7](https://github.com/vllm-project/vllm/commit/4bdc8a788d2e2ce9165d552b3d4d8b72604626bf) (`0.27.0+amzn2023.4bdc8a78`)

**Bundled versions:** CUDA 13.0.2 · Python 3.12 · FlashInfer 0.6.16.post3 · DeepEP
[d4f41e4](https://github.com/deepseek-ai/DeepEP/commit/d4f41e4e93602a15e95f55f6ee8df8f1aaa0e4bb)

### Highlights

- **vLLM 0.27.0** — minor version bump from 0.26.0 (v2.2); ~255 upstream commits
  ([compare](https://github.com/vllm-project/vllm/compare/d223c90...v0.27.0))
- **Kimi K3** — first release carrying Kimi K3: native model support and kernels plus Rust/Python frontends
  ([#50000](https://github.com/vllm-project/vllm/pull/50000)), compressed-tensors quantized checkpoints
  ([#50500](https://github.com/vllm-project/vllm/pull/50500)), and shardable shared experts
  ([#50656](https://github.com/vllm-project/vllm/pull/50656))
- **FlashInfer 0.6.16.post3** — upgraded from 0.6.15.post1
- **NVIDIA B300 (SM103)** — build now targets arch `10.3`, so the vLLM and DeepEP wheels ship SM103 cubins
- **New models** — K-EXAONE-2.0-750B-A37B ([#50524](https://github.com/vllm-project/vllm/pull/50524)), jina-embeddings-v5-text-nano
  ([#50688](https://github.com/vllm-project/vllm/pull/50688)), and Qwen3.5 dense and MoE ([#50210](https://github.com/vllm-project/vllm/pull/50210))

### Changes

- **Frontend** — `cache_salt` in the Anthropic Messages API ([#49498](https://github.com/vllm-project/vllm/pull/49498)); Cohere chat v2 API
  ([#47189](https://github.com/vllm-project/vllm/pull/47189)); `diarized_json` for MOSS-Transcribe-Diarize
  ([#48543](https://github.com/vllm-project/vllm/pull/48543)); disaggregated-serving detokenization streaming
  ([#47301](https://github.com/vllm-project/vllm/pull/47301))
- **Speculative decoding** — multi-layer MTP speculator ([#48892](https://github.com/vllm-project/vllm/pull/48892))
- **Quantization** — ModelOpt W4A16 `--linear-backend` ([#50273](https://github.com/vllm-project/vllm/pull/50273)); W4A16 MoE / MXFP4 support
  ([#47124](https://github.com/vllm-project/vllm/pull/47124)); dynamic FP8 for Inkling ([#48876](https://github.com/vllm-project/vllm/pull/48876))
- **Bugfixes** — 56 upstream fixes, including Kimi-K3 MoE/EP correctness, Qwen3.5 transformers 5.x compatibility
  ([#50704](https://github.com/vllm-project/vllm/pull/50704)), and Mamba prefill chunk alignment
  ([#51113](https://github.com/vllm-project/vllm/pull/51113))

### New Tested Models

- **Baidu Unlimited-OCR** (`UnlimitedOCRForCausalLM`) — 3B MoE document-OCR VLM; added as a smoke test on g6.xl

* * *

## v2.2.0 — 2026-08-03

**Tags:** `server-cuda-v2.2` · `server-sagemaker-cuda-v2.2`

**vLLM source:** [d223c90](https://github.com/vllm-project/vllm/commit/d223c900d85224c02f2162ee2c757a769e99f519) (`0.26.0+amzn2023.d223c900`)

**Bundled versions:** CUDA 13.0.2 · Python 3.12 · FlashInfer 0.6.15.post1 · DeepEP
[d4f41e4](https://github.com/deepseek-ai/DeepEP/commit/d4f41e4e93602a15e95f55f6ee8df8f1aaa0e4bb)

### Highlights

- **vLLM 0.26.0** — minor version bump from 0.24.0 (v2.1); ~1264 upstream commits
  ([compare](https://github.com/vllm-project/vllm/compare/7b3d595...d223c90))
- **FlashInfer 0.6.15.post1** — upgraded from 0.6.12
- **DeepEP [d4f41e4](https://github.com/deepseek-ai/DeepEP/commit/d4f41e4e93602a15e95f55f6ee8df8f1aaa0e4bb)** — EPv2/GIN backend; requires NCCL ≥
  2.30.4 (image now pins `nvidia-nccl-cu13==2.30.7`)
- **Inkling** — piecewise CUDA graph, MTP speculative decoding, LoRA, and NVFP4 support
- **Performance** — DeepSeek-V4 routing-kernel and `fused_topk_bias` speedups; per-KV-cache-group attention backends; fp32 `lm_head` via `head_dtype`

### New Model Support

- Cosmos3 Edge Reasoner, TranslateGemma-12b-it, and `BertForMaskedLM`

### Notes

- On CUDA 13, NCCL ships as a separate wheel (not bundled in `torch/lib`); the DeepEP build and runtime venv are both pinned to the same NCCL
  (`2.30.7`) so the compiled wheel and runtime match.

* * *

## v2.1.0 — 2026-07-02

**Tags:** `server-cuda-v2.1` · `server-sagemaker-cuda-v2.1`

**vLLM source:** [7b3d595](https://github.com/vllm-project/vllm/commit/7b3d595eb197d714052ce296cc8b124f0dc8af31) (`0.24.0+amzn2023.7b3d595e`)

**Bundled versions:** CUDA 13.0.2 · Python 3.12 · FlashInfer 0.6.12 · DeepEP [73b6ea4](https://github.com/deepseek-ai/DeepEP/commit/73b6ea4)

### Highlights

- **vLLM 0.24.0** — minor version bump from 0.22.1rc0 (v2.0)
- **FlashInfer 0.6.12** — upgraded from 0.6.11.post2
- **transformers `<5.10` pin removed** — vLLM 0.24.0 requires transformers ≥ 5.5.3, so the previous pin is dropped
- **`mistral_common` now an optional import** — audio dependencies (`mistral_common[audio]`, av, scipy, soundfile) are installed explicitly for
  Voxtral / ASR serving

### New Model Support

- Mellum2-12B-A2.5B-Thinking (`MellumForCausalLM`)

### Notes

- GPU device selection refactor upstream: vLLM no longer sets `CUDA_VISIBLE_DEVICES` internally and adds a `--device-ids` flag. Single-server
  tensor-parallel serving is unaffected.
- Models removed upstream (ERNIE, Xverse, Dots1, Bamba, Mono-InternVL) are not part of the DLC test matrix.

* * *

## v2.0.0 — 2026-06-05

**Tags:** `server-cuda-v2.0` · `server-sagemaker-cuda-v2.0`

**vLLM source:** [6aabe22](https://github.com/vllm-project/vllm/commit/6aabe221a56052965e6bb0a95e9ec682d046a6e7) (`0.22.1rc0+amzn2023.6aabe221`)

**Bundled versions:** CUDA 13.0.2 · Python 3.12 · FlashInfer 0.6.11.post2 · DeepEP [73b6ea4](https://github.com/deepseek-ai/DeepEP/commit/73b6ea4)

### Highlights

- **vLLM 0.22.1rc0** — major version bump from 0.20.0.dev361 (v1.4)
- **CUDA 13.0.2** — upgraded from 12.9.1; requires NVIDIA driver 580+
- **FlashInfer 0.6.11.post2** — upgraded from 0.6.8.post1; precompiled cubins now bundled
- **EC2 entrypoint simplified** — uses `vllm serve` CLI instead of `python3 -m vllm.entrypoints.openai.api_server`
- **nixl-cu13 fix** — KV connector NIXL now correctly linked against CUDA 13
- **transformers pinned to <5.10** — avoids AttributeError on Voxtral with mistral-common 1.11.2

### New Model Support

- Qwen3-Embedding-0.6B and Qwen3-VL-Embedding-2B (embedding)
- Qwen3-Reranker-4B (reranking)
- IBM Granite-Speech-4.1-2B (ASR)
- Gemma 4 family: 26B-A4B-it, 31B-it, E4B-it, E2B-it
- Qwen3.5 (0.8B, 2B) and Qwen3.6 (27B, 35B-A3B)

### Security

- CVE-2025-33219: explicit `cuda-compat-13-0` upgrade in EC2 and SageMaker stages
- `model-hosting-container-standards` bumped to ≥0.1.15

* * *

## v1.4.0 — 2026-05-22

**Tags:** `server-cuda-v1.4` · `server-sagemaker-cuda-v1.4`

**vLLM source:** [3f5bd48](https://github.com/vllm-project/vllm/commit/3f5bd482f5c1a5dbdffbbf68d624e20bb7032013) (`0.20.0.dev361+amzn2023.3f5bd482`)

**Bundled versions:** CUDA 12.9.1 · Python 3.12 · FlashInfer 0.6.8.post1 · DeepEP [73b6ea4](https://github.com/deepseek-ai/DeepEP/commit/73b6ea4)

### Highlights

- **SageMaker route middleware** ([#6096](https://github.com/aws/deep-learning-containers/pull/6096)) — `/invocations` requests can now be routed to
  any vLLM endpoint via `X-Amzn-SageMaker-Custom-Attributes: route=<path>`
- **libsndfile** added to the SageMaker image for audio I/O in network-isolated deployments

### New Model Support

- **Voxtral-Mini-4B-Realtime-2602** — Mistral audio transcription via `/v1/audio/transcriptions`

* * *

## v1.3.0 — 2026-05-12

**Tags:** `server-cuda-v1.3` · `server-sagemaker-cuda-v1.3`

**vLLM source:** [3f5bd48](https://github.com/vllm-project/vllm/commit/3f5bd482f5c1a5dbdffbbf68d624e20bb7032013) (`0.20.0.dev361+amzn2023.3f5bd482`)

**Bundled versions:** CUDA 12.9.1 · Python 3.12 · FlashInfer 0.6.8.post1 · DeepEP commit 73b6ea4

### Highlights

- **SageMaker standard-supervisor integration** — process auto-recovery on crash, dynamic dependency installation from `requirements.txt` in model
  artifacts, and custom handler support via `model.py`
- **Gemma 4 fixes** — pipeline parallelism, MoE weight loading, CUDA graph capture, multimodal memory, tool calling stability, MTP speculative
  decoding support
- **DeepSeek V4 fixes** — numerical correctness for topk, tool calling for non-streaming, disaggregated P/D serving, performance optimizations

### SageMaker Features (new)

- Process supervision with auto-recovery (configurable via `PROCESS_AUTO_RECOVERY`)
- Dynamic `requirements.txt` installation before server startup
- Custom `/ping` and `/invocations` handler support via `model.py` in model artifacts
- LoRA adapter routing via request headers

### Model Fixes

- Gemma 4: fix PP, MoE expert weight remapping, activation mismatch, infinite loop in tool parser, chat template sync
- Gemma 4: add MTP speculative decoding support
- DeepSeek V4: fix topk numerical issue, repeated RoPE cache initialization, disaggregated serving
- DeepSeek V4: integrate tile kernel head_compute_mix_kernel for improved performance

* * *

## v1.2.0 — 2026-04-30

**Tags:** `server-cuda-v1.2` · `server-sagemaker-cuda-v1.2`

**vLLM source:** [8a8c9b5](https://github.com/vllm-project/vllm/commit/8a8c9b564ef015c76cf398200b8f0891e6e51bb8) (`0.20.0.dev60+amzn2023.8a8c9b56`)

**Bundled versions:** CUDA 12.9.1 · Python 3.12 · FlashInfer 0.6.8.post1 · DeepEP commit 73b6ea4

### Highlights

- **DeepSeek V4 support** — full model support including Pro and Flash variants, multi-stream pre-attention GEMM, MLA + group FP8 fusion
- **Qwen3.5 / Qwen3.6 / Qwen3-Coder fixes** — LoRA for MoE, double gate call fix, tool calling fix
- **Gemma 4 fixes** — multimodal embedder norm order, bidirectional vision attention for sliding layers
- Removed vLLM RayServe setup (deprecated)
- Fixed telemetry script version matching with proper PEP 440 compatibility

### New Model Support

- DeepSeek V4 Pro and Flash
- DeepSeek V4 base model

### Model Fixes

- DeepSeek V4: token leakage fix, inductor error fix, KV block release for skipped P-ranks with MLA
- Qwen3.5: LoRA support for MoE, double gate call fix
- Qwen3: tool calling fix for `<tool_call>` as implicit reasoning end
- Gemma 4: multimodal embedder norm order fix, bidirectional vision attention

* * *

## v1.1.0 — 2026-04-28

**Tags:** `server-cuda-v1.1` · `server-sagemaker-cuda-v1.1`

**vLLM source:** [6ef1efd5](https://github.com/vllm-project/vllm/commit/6ef1efd51f11106fc44deb9e7b2f5cd1247fc37e) (`0.19.1+amzn2023.6ef1efd5`)

**Bundled versions:** CUDA 12.9.1 · Python 3.12 · FlashInfer 0.6.7 · LMCache 0.4.5.dev0 (custom build)

### Highlights

- **LMCache bidirectional NIXL cache probe** — enables disaggregated prefill/decode (P/D) deployments with bidirectional cache querying between
  prefill and decode workers

### Changes

- Override LMCache with source build from commit [7f60057](https://github.com/LMCache/LMCache/commit/7f60057ce37102bf7e7a519901930d6b9a874136) for
  bidirectional NIXL feature
- LMCache version: 0.4.5.dev0+amzn2023.7f60057c

* * *

## v1.0.0 — 2026-04-25

**Tags:** `server-cuda-v1.0` · `server-sagemaker-cuda-v1.0`

**vLLM source:** [6ef1efd5](https://github.com/vllm-project/vllm/commit/6ef1efd51f11106fc44deb9e7b2f5cd1247fc37e) (`0.19.1+amzn2023.6ef1efd5`)

**Bundled versions:** CUDA 12.9.1 · Python 3.12 · FlashInfer 0.6.7

### Highlights

- Initial release of vLLM Server containers on Amazon Linux 2023
- Simplified tag format: `server-cuda[-vMAJOR[.MINOR[.PATCH]]]`
- OpenAI-compatible API server on port 8000
- Multi-GPU inference via tensor parallelism with NCCL
- EFA support for multi-node deployments
