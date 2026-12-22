# Disaggregated LLM Serving using NVIDIA Dynamo DLCs

Docker images for running [NVIDIA Dynamo](https://github.com/ai-dynamo/dynamo) with one inference backend (vLLM, SGLang, or TensorRT-LLM) on
Kubernetes, built for {{ hyperpod }} clusters orchestrated by {{ eks_short }}. Built on Amazon Linux 2023 with ongoing security patching.

Dynamo serves a model as a graph: a frontend that speaks the OpenAI API, and workers that run the backend. In disaggregated serving, prefill and
decode run in separate workers, often on separate nodes, and the KV cache moves between them through NIXL, over EFA on EFA-capable instances. On
HyperPod, the inference add-on installs the Dynamo operator, and you describe the graph as a `DynamoGraphDeployment` (see
[Deployment](deployment/hyperpod.md)).

## Images

Six images, one per backend, each with and without EFA. The vLLM and SGLang images are on Dynamo 1.7.1; the TensorRT-LLM images stay on Dynamo 1.6.2:

| Backend | EFA | Image |
| --- | --- | --- |
| vLLM 0.33.0 | No | `public.ecr.aws/deep-learning-containers/dynamo:1.7.1-vllm-runtime-v1` |
| vLLM 0.33.0 | Yes | `public.ecr.aws/deep-learning-containers/dynamo:1.7.1-efa-vllm-runtime-v1` |
| SGLang 0.5.23 | No | `public.ecr.aws/deep-learning-containers/dynamo:1.7.1-sglang-runtime-v1` |
| SGLang 0.5.23 | Yes | `public.ecr.aws/deep-learning-containers/dynamo:1.7.1-efa-sglang-runtime-v1` |
| TensorRT-LLM 1.3.0rc29 | No | `public.ecr.aws/deep-learning-containers/dynamo:1.6.2-trtllm-runtime-v1` |
| TensorRT-LLM 1.3.0rc29 | Yes | `public.ecr.aws/deep-learning-containers/dynamo:1.6.2-efa-trtllm-runtime-v1` |

All images are x86_64, for NVIDIA GPUs. They are also on the [ECR Public Gallery](https://gallery.ecr.aws/deep-learning-containers/dynamo). For
private ECR URIs, see [Image Access](../get_started/index.md).

Use an `-efa-` image on EFA-capable instances, where prefill and decode on different nodes transfer the KV cache over EFA. Without EFA, vLLM and
SGLang transfer it with NIXL over UCX, and TensorRT-LLM with its own cache transceiver.

## Tags

Every tag starts with the Dynamo version, because the Dynamo operator reads the runtime version from the image tag (see
[Runtime version](deployment/hyperpod.md#runtime-version)). After it come the backend, the EFA flavor, and the image version:

| Tag | Updates |
| --- | --- |
| `1.7.1-efa-vllm-runtime-v1` | New features and fixes for Dynamo 1.7.1, no breaking changes |
| `1.7.1-efa-vllm-runtime-v1.2` | Security patches and bug fixes only |
| `1.7.1-efa-vllm-runtime-v1.2.0` | Immutable snapshot |
| `1.7.1-efa-vllm-runtime` | The latest image for Dynamo 1.7.1 |

The same scheme applies to every backend and flavor. The TensorRT-LLM images are on image version 1.0 (`1.6.2-efa-trtllm-runtime-v1.0`); see the
[changelog](changelog/index.md) for each image version. Each tag also has a `-soci` variant with a SOCI index for lazy loading. The images are rebuilt
and released weekly with security patches, as a new patch version.

## What's Included

- **Dynamo 1.7.1** (vLLM and SGLang) or **1.6.2** (TensorRT-LLM), built from source at the release commit: `ai-dynamo`, `ai-dynamo-runtime` (frontend,
  router, and the backend components), and `gpu-memory-service`
- **One backend** at the exact version its Dynamo release supports: vLLM 0.33.0, SGLang 0.5.23, or TensorRT-LLM 1.3.0rc29, in a single locked Python
  3.12 environment
- **NIXL** for KV cache transfer between prefill and decode: its UCX plugin in every image, and its LIBFABRIC (EFA) plugin in the EFA images
- **EFA images:** the EFA installer (libfabric, aws-ofi-nccl) and nccl-tests
- **CUDA 13.0** runtime on Amazon Linux 2023

Not included: NATS and etcd (the operator uses Kubernetes for discovery), KVBM, and Dynamo's Planner and its AISimulate dependency (`aisim`,
`aisimulate` before Dynamo 1.7), so the frontend's `--router-prefill-load-model=ais` isn't available.

## Entry Points

The images have no fixed entrypoint; each graph component runs its own command:

| Component | Command |
| --- | --- |
| Frontend (OpenAI API on port 8000) | `python3 -m dynamo.frontend` |
| vLLM worker | `python3 -m dynamo.vllm --model <model> ...` |
| SGLang worker | `python3 -m dynamo.sglang --model-path <model> ...` |
| TensorRT-LLM worker | `python3 -m dynamo.trtllm --model-path <model> ...` |

## Validation

Every image is tested before release on a {{ hyperpod }} cluster with the inference add-on, with the deployment in
[Deploy on Amazon SageMaker HyperPod](deployment/hyperpod.md) for its backend: prefill and decode on two GPU nodes, KV transfer over EFA (EFA images)
or the non-EFA path, chat requests through the frontend, and a check of which NIXL backend the workers started.

## Known Issues

The SGLang images bundle SGLang 0.5.23, which is affected by two SGLang advisories. Both are in code paths that `dynamo.sglang` doesn't use by
default:

- [CVE-2026-7301](https://github.com/advisories/GHSA-gwv6-pq6m-p3rq): the multimodal generation runtime's scheduler deserializes messages from its
  socket with `pickle`. No upstream fix yet.
- [CVE-2026-7304](https://github.com/advisories/GHSA-36m8-w8qf-g76p): with `--enable-custom-logit-processor`, the server deserializes the processor
  sent in each request with `dill`. No upstream fix yet.

Until fixes ship, don't pass `--enable-custom-logit-processor` to a worker that untrusted clients can send requests to, and only run SGLang diffusion
or multimodal generation workers on networks where every client is trusted, for example behind security groups or Kubernetes network policies. The
prefill and decode workers in [Deployment](deployment/hyperpod.md) don't start the multimodal generation runtime or enable the custom logit processor.

SGLang images before v1.2 bundle SGLang 0.5.21, which is also affected by [CVE-2026-7302](https://github.com/advisories/GHSA-qwrp-wghp-94q2): the
multimodal generation runtime saves uploaded files under the client's filename. v1.2 moves to SGLang 0.5.23, which fixes it.

On SGLang workers, the first request that samples (temperature above 0) needs FlashInfer's sampling kernel. The images precompile it for compute
capability 8.0, 8.6, 8.9, 9.0, 10.0, 10.3 and 12.0 (A100, A10G, L4 and L40S, H100 and H200, B200, B300, RTX PRO 6000). On other GPUs, or with a
different `FLASHINFER_WORKSPACE_BASE`, the worker compiles the kernel on that first request, which takes a minute or more, and the liveness probe can
restart the worker before it finishes. Dynamo's worker warm-up doesn't build the kernel ahead of time
([ai-dynamo/dynamo#17300](https://github.com/ai-dynamo/dynamo/issues/17300)). On those GPUs, raise the worker's liveness probe `failureThreshold`.
