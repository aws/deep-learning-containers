# Changelog

Changelog for the Amazon Linux 2023-based NVIDIA Dynamo images.

* * *

## v1.2.0 — 2026-12-21 (vLLM and SGLang)

**Dynamo:** 1.7.1

**Tags:** `1.7.1-<flavor>-runtime` · `-v1` · `-v1.2` · `-v1.2.0`, where `<flavor>` is `vllm`, `efa-vllm`, `sglang`, or `efa-sglang`

**Dynamo source:** [v1.7.1](https://github.com/ai-dynamo/dynamo/releases/tag/v1.7.1)

### Changes

- Dynamo 1.6.2 → 1.7.1 for the vLLM and SGLang images, so their tags now start with `1.7.1-`. If you reference an image by digest, set
  `runtimeVersionOverride: "1.7.1"` (see [Runtime version](../deployment/hyperpod.md#runtime-version)). The TensorRT-LLM images stay on Dynamo 1.6.2
  and image version 1.0.
- vLLM 0.31.0 → 0.33.0, with PyTorch 2.13.0 → 2.14.0, FlashInfer 0.7.0.post1 → 0.7.2.post1, and NCCL 2.29.7 → 2.30.7.
- SGLang 0.5.21 → 0.5.23, which fixes [CVE-2026-7302](https://github.com/advisories/GHSA-qwrp-wghp-94q2), with PyTorch 2.13.0 → 2.14.1, FlashInfer
  0.6.18 → 0.7.2, Transformers 5.12.1 → 5.19.0, NCCL 2.29.7 → 2.30.7, and FastAPI 0.162.0 → 0.168.3.
- NIXL 1.5.2 in the vLLM images too (from 1.4.1). Dynamo 1.7.1 pins NIXL 1.5.0, which has an endpoint-lock race on EFA, so both backends override it.
- The SGLang images precompile FlashInfer's sampling kernel, so the first sampled request doesn't compile it and trip the worker's liveness probe
  ([ai-dynamo/dynamo#17300](https://github.com/ai-dynamo/dynamo/issues/17300)).
- As before, the images leave out Dynamo's Planner and its AISimulate dependency, which Dynamo 1.7 packages as `aisim`.

### Known Issues

- [CVE-2026-7301](https://github.com/advisories/GHSA-gwv6-pq6m-p3rq) and [CVE-2026-7304](https://github.com/advisories/GHSA-36m8-w8qf-g76p) in SGLang
  have no upstream fix yet; see [Known Issues](../index.md#known-issues).
- The precompiled sampling kernel covers A100, A10G, L4, L40S, H100, H200, B200, B300, and RTX PRO 6000. On other GPUs the first sampled request still
  compiles it; see [Known Issues](../index.md#known-issues).

* * *

## v1.1.0 — 2026-11-20 (vLLM and SGLang)

**Dynamo:** 1.6.2

**Tags:** `1.6.2-<flavor>-runtime-v1.1` · `-v1.1.0`, where `<flavor>` is `vllm`, `efa-vllm`, `sglang`, or `efa-sglang`

### Changes

- The vLLM EFA image now builds NIXL's LIBFABRIC plugin from source against the EFA installer's libfabric, so NIXL turns off EFA's unsolicited write
  receive. It used the plugin from the NIXL 1.4.1 wheel, which is built against an older libfabric that lacks that option, so remote writes could be
  lost during KV transfer. The SGLang and TensorRT-LLM EFA images already built the plugin this way and weren't affected.
- SGLang: NIXL 1.5.0 → 1.5.2, which fixes an endpoint-lock race on EFA ([ai-dynamo/nixl#2308](https://github.com/ai-dynamo/nixl/pull/2308)).
- The ModelExpress client 0.7.0 (model-weight transfer and streaming) is added to the vLLM and SGLang images. It needs `protobuf<7`, so vLLM's
  protobuf moves from 7.36.2 to 6.33.6.

* * *

## v1.0.1 — 2026-11-13

**Dynamo:** 1.6.2

**Tags:** `1.6.2-<flavor>-runtime-v1.0.1` for each of the six images

- Weekly security patches. No change to Dynamo or the backends.

* * *

## v1.0.0 — 2026-11-12

**Dynamo:** 1.6.2

**Tags:** `1.6.2-<flavor>-runtime` · `-v1` · `-v1.0` · `-v1.0.0`, where `<flavor>` is `vllm`, `efa-vllm`, `sglang`, `efa-sglang`, `trtllm`, or
`efa-trtllm`

**Dynamo source:** [v1.6.2](https://github.com/ai-dynamo/dynamo/releases/tag/v1.6.2)

### Highlights

- Initial release of the NVIDIA Dynamo containers on Amazon Linux 2023, for disaggregated LLM serving on {{ hyperpod }} ({{ eks_short }}).
- Six images: vLLM 0.31.0, SGLang 0.5.21, and TensorRT-LLM 1.3.0rc29, each with and without EFA.
- Dynamo 1.6.2 built from source; each backend's Python environment is fully locked to the versions Dynamo 1.6.2 supports.
- KV cache transfer through NIXL over EFA (LIBFABRIC) in the EFA images; without EFA, NIXL over UCX for vLLM and SGLang, and TensorRT-LLM's own cache
  transceiver.
- CUDA 13.0, Python 3.12.
