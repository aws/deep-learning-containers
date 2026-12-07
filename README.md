<div align="center"> <img src="https://aws.github.io/deep-learning-containers/assets/logos/AWS_logo_RGB.svg" alt="AWS Logo" width="30%"> </div>

<h1 align="center">AWS Deep Learning Containers</h1>

<p align="center"><strong>One stop shop for running AI/ML on AWS</strong></p>

<p align="center"><a href="https://aws.github.io/deep-learning-containers/"><strong>Docs</strong></a> ·
<a href="https://aws.github.io/deep-learning-containers/reference/available_images/"><strong>Available Images</strong></a> · <a href="https://aws.github.io/deep-learning-containers/tutorials/"><strong>Tutorials</strong></a></p>

<p align="center">
  <a href="https://github.com/aws/deep-learning-containers/actions/workflows/pytorch.autorelease-2.14-ec2.yml"><img src="https://github.com/aws/deep-learning-containers/actions/workflows/pytorch.autorelease-2.14-ec2.yml/badge.svg" alt="Auto Release - PyTorch 2.14"></a>
  <a href="https://github.com/aws/deep-learning-containers/actions/workflows/tensorflow-training.autorelease-2.21-sagemaker.yml"><img src="https://github.com/aws/deep-learning-containers/actions/workflows/tensorflow-training.autorelease-2.21-sagemaker.yml/badge.svg" alt="Auto Release - TensorFlow Training 2.21"></a>
  <a href="https://github.com/aws/deep-learning-containers/actions/workflows/tensorflow-inference.autorelease-2.21-sagemaker.yml"><img src="https://github.com/aws/deep-learning-containers/actions/workflows/tensorflow-inference.autorelease-2.21-sagemaker.yml/badge.svg" alt="Auto Release - TensorFlow Inference 2.21"></a>
  <a href="https://github.com/aws/deep-learning-containers/actions/workflows/vllm.autorelease-ec2-amzn2023.yml"><img src="https://github.com/aws/deep-learning-containers/actions/workflows/vllm.autorelease-ec2-amzn2023.yml/badge.svg" alt="Auto Release - vLLM"></a>
  <a href="https://github.com/aws/deep-learning-containers/actions/workflows/vllm-omni.autorelease-ec2.yml"><img src="https://github.com/aws/deep-learning-containers/actions/workflows/vllm-omni.autorelease-ec2.yml/badge.svg" alt="Auto Release - vLLM-Omni"></a>
  <a href="https://github.com/aws/deep-learning-containers/actions/workflows/sglang.autorelease-ec2-amzn2023.yml"><img src="https://github.com/aws/deep-learning-containers/actions/workflows/sglang.autorelease-ec2-amzn2023.yml/badge.svg" alt="Auto Release - SGLang"></a>
  <a href="https://github.com/aws/deep-learning-containers/actions/workflows/ray.autorelease-ec2.yml"><img src="https://github.com/aws/deep-learning-containers/actions/workflows/ray.autorelease-ec2.yml/badge.svg" alt="Auto Release - Ray"></a>
  <a href="https://github.com/aws/deep-learning-containers/actions/workflows/base.autorelease-cu130.yml"><img src="https://github.com/aws/deep-learning-containers/actions/workflows/base.autorelease-cu130.yml/badge.svg" alt="Auto Release - Base cu130"></a>
  <a href="https://github.com/aws/deep-learning-containers/actions/workflows/base.autorelease-cu132.yml"><img src="https://github.com/aws/deep-learning-containers/actions/workflows/base.autorelease-cu132.yml/badge.svg" alt="Auto Release - Base cu132"></a>
</p>

______________________________________________________________________

## About

AWS Deep Learning Containers (DLCs) are pre-built Docker images for running AI/ML workloads on AWS. Each image is tested and patched for security vulnerabilities. For more details, visit our [documentation](https://aws.github.io/deep-learning-containers/).

______________________________________________________________________

## 🔥 What's New

### 🚀 Release Highlights

- **[2026/12/05]** [SGLang v1.0.0 (Ubuntu)](https://gallery.ecr.aws/deep-learning-containers/sglang) — EC2: `1.0.0-gpu-py312-ec2` · SageMaker: `1.0.0-gpu-py312` · First 1.x release. New models: Kimi-K3.1-Pro, ERNIE-5.5-Flash, LFM3 (text, VL, audio, omni), Unlimited-OCR-2, MiniMax-H3-Image, HiDream-O1-Image, Praxis-1; sgl-router 0.1.0 replaces sgl-model-gateway; up to 59% more throughput per GPU for DeepSeek-V4.1-Flash PD on GB300; experimental Rust frontend server (`SGLANG_RUST_SERVER=1`). Breaking: options deprecated in 0.5 are removed, settings SGLang cannot honor now fail at startup instead of being ignored, and admin routes require `--admin-api-key`.
- **[2026/12/04]** [Strands Decider v1.1 (AL2023)](https://gallery.ecr.aws/deep-learning-containers/strands-decider) — SageMaker: `serve-sagemaker-cuda-v1` · Adds the strands-decider v2 models (Gemma 4 E2B, E4B, 12B, 26B-A4B and 31B), with image input and multi-GPU serving for the larger ones; strands-decider 0.4.1.dev16, torchvision 0.22.1.
- **[2026/11/21]** [TensorFlow 2.21 training (AL2023)](https://gallery.ecr.aws/deep-learning-containers/tensorflow-training) — SageMaker: `2.21-gpu-py312-cu129-amzn2023-sagemaker` · The GPU image's TensorFlow 2.21.0 wheel is now built from source with native NVIDIA Blackwell (`sm_120`) support, so training runs on G7 and G7e without PTX JIT compilation.
- **[2026/11/20]** [TensorFlow Serving 2.21 (AL2023)](https://gallery.ecr.aws/deep-learning-containers/tensorflow-inference) — SageMaker: `2.21-gpu-py312-cu129-amzn2023-sagemaker` · `2.21-cpu-py312-amzn2023-sagemaker` · TensorFlow Serving `2.21.0` (up from 2.20.0); the GPU model server is built from source with native NVIDIA Blackwell (`sm_120`) support for G7 and G7e, and ships `ptxas` and `libdevice` for runtime-compiled kernels such as BatchNorm. CUDA 12.9.1, cuDNN 9.24.0.43.
- **[2026/11/18]** [SGLang Server v1.5 (AL2023)](https://gallery.ecr.aws/deep-learning-containers/sglang) — EC2: `server-cuda-v1.5` · SageMaker: `server-sagemaker-cuda-v1.5` · SGLang `0.5.23` (up from 0.5.19), built from `297e54f`; PyTorch 2.14.1, sgl-kernel 0.4.10, FlashInfer 0.7.2.
- **[2026/11/18]** [vLLM v0.34.0 (Ubuntu)](https://gallery.ecr.aws/deep-learning-containers/vllm) — EC2: `0.34.0-gpu-py312-ec2` · SageMaker: `0.34.0-gpu-py312` · New models: Mistral Large 4, MiniMax-M3.1-Flash, NVIDIA Nemotron-3.5-Transcribe, Zyphra ZAYA1, Liquid AI LFM3 (text, VL, audio), NVIDIA Canary-1B-v2; extensible KV cache on by default; checkpoint/restore endpoints; fault-tolerant DP+EP scale-down. Breaking: Model Runner V1 removed, default `--block-size` is now 64 (up from 16), `gpu_memory_utilization` defaults to 1.0 when unset.
- **[2026/11/18]** [Lambda GPU v1.0 (AL2023)](https://gallery.ecr.aws/lambda) — Lambda: `base:cuda` · `cupy:cuda` · `pytorch:cuda` · `vllm:cuda` · `sglang:cuda` · Initial release: five GPU base images for GPU-accelerated Event Functions on Lambda Managed Instances, built from one multi-stage Dockerfile with CUDA 13.0.3, Python 3.13 and `awslambdaric` 4.2.2; PyTorch 2.14.1, vLLM 0.33.0, SGLang 0.5.23, CuPy 14.0.1. A Lambda extension owns the engine on the vLLM and SGLang images, FlashInfer kernels ship prebuilt for sm80/sm89/sm120f, and weights stream from Amazon S3 straight into GPU memory via the Run:ai Model Streamer.
- **[2026/11/14]** [vLLM-Omni v1.9 (AL2023)](https://gallery.ecr.aws/deep-learning-containers/vllm) — EC2: `omni-cuda-v1.9` · SageMaker: `omni-sagemaker-cuda-v1.9` · vLLM-Omni `0.32.0` (up from 0.29.0rc1) on vLLM 0.32.0; FlashInfer 0.7.0.post1, Transformers 5.19.0, Pillow 13.0.0. Breaking: diffusion models no longer accept `SM_VLLM_ENABLE_LORA` / `SM_VLLM_MAX_LORA_RANK`, and `SM_VLLM_API_KEY` takes a single key.
- **[2026/11/13]** [vLLM Server ARM64 CPU v1.1 (AL2023)](https://gallery.ecr.aws/deep-learning-containers/vllm-arm64) — EC2: `server-cpu-v1.1` · SageMaker: `server-sagemaker-cpu-v1.1` · vLLM `0.33.0` (up from 0.30.0) on AWS Graviton, built from the `v0.33.0` release tag.
- **[2026/11/12]** [NVIDIA Dynamo v1.0 (1.6.2, AL2023)](https://gallery.ecr.aws/deep-learning-containers/dynamo) — SageMaker HyperPod (EKS): `1.6.2-efa-vllm-runtime-v1` · `1.6.2-efa-sglang-runtime-v1` · `1.6.2-efa-trtllm-runtime-v1` (and non-EFA `1.6.2-<backend>-runtime-v1`) · Initial release: NVIDIA Dynamo 1.6.2 built from source with vLLM 0.31.0, SGLang 0.5.21, or TensorRT-LLM 1.3.0rc29, NIXL KV cache transfer over EFA, CUDA 13.0, Python 3.12.
- **[2026/11/10]** [Strands Decider v1.0 (AL2023)](https://gallery.ecr.aws/deep-learning-containers/strands-decider) — SageMaker: `serve-sagemaker-cuda-v1` · Initial release: serve strands-decider decision models (Qwen3.5 2B and Gemma 4 E2B, E4B, 12B and 26B-A4B adapters) that answer yes/no, choice, and score questions with calibrated probabilities; strands-decider 0.3.1.dev1, PyTorch 2.7.1 (CUDA 12.8), Python 3.13.
- **[2026/11/08]** [vLLM Server v2.8 (AL2023)](https://gallery.ecr.aws/deep-learning-containers/vllm) — EC2: `server-cuda-v2.8` · SageMaker: `server-sagemaker-cuda-v2.8` · vLLM `0.33.0` (up from 0.31.1), built from the `v0.33.0` release tag; PyTorch 2.14.0, FlashInfer 0.7.2.post1, Transformers 5.20.2.
- **[2026/11/07]** [vLLM v0.33.0 (Ubuntu)](https://gallery.ecr.aws/deep-learning-containers/vllm) — EC2: `0.33.0-gpu-py312-ec2` · SageMaker: `0.33.0-gpu-py312` · New models: Reflection Beam-1.0 with its DFlash2 drafter, AliceAI-Foundation-80B-A3B, Recursive Flint, Muse Spark Open, Step-5 Preview, NVIDIA Alpamayo 2 Super; PyTorch 2.14.0; XPress refiner and opt-in FLy verification for speculative decoding; `/v1/decisions` on by default. Breaking: Medusa and the MLP speculator removed, NIXL connector needs NIXL 1.5+.
- **[2026/11/07]** [Ray LLM v1.1 (2.60.0, AL2023)](https://gallery.ecr.aws/deep-learning-containers/ray) — EC2/EKS: `serve-llm-cuda-v1.1` · Ray `2.60.0` (up from 2.58.0) and vLLM `0.29.0` (up from 0.26.0); PyTorch 2.13.0, Transformers 5.17.0.

### 📢 Support Updates

- **[2026/04/28]** We cannot guarantee security patching on Ubuntu-based vLLM and SGLang images due to the lack of Ubuntu Pro licensing. Customers may continue using these images at their own discretion and risk. We recommend migrating to our Amazon Linux-based images.
- **[2026/02/10]** Extended support for PyTorch 2.6 Inference containers until June 30, 2026
  - PyTorch 2.6 Inference images will continue to receive security patches and updates through end of June 2026
  - For complete framework support timelines, see our [Support Policy](https://aws.github.io/deep-learning-containers/reference/support_policy/)

### 📝 Blog Posts

- **[2026/11/13]** [OpenFold3 on Amazon SageMaker JumpStart](https://aws.amazon.com/blogs/machine-learning/openfold3-on-amazon-sagemaker-jumpstart-predict-biomolecular-structures/) — Predict 3D structures of proteins, DNA, RNA, and ligand complexes with OpenFold3-preview on asynchronous SageMaker AI endpoints, including multi-GPU parallelism, bring-your-own MSAs, and scaling to zero.
- **[2026/10/28]** [Distributed Training with Ray Train DLCs and EFA on Amazon EKS](https://aws.amazon.com/blogs/machine-learning/distributed-training-with-ray-train-dlcs-and-efa-on-eks/) — Fine-tune Qwen2.5-1.5B with PyTorch FSDP across eight GPUs on two EFA-enabled `g6.12xlarge` instances using the Ray Train DLC and KubeRay — no image build required.
- **[2026/10/12]** [Multi-node Inference with Ray LLM DLCs](https://aws.amazon.com/blogs/machine-learning/run-multi-node-inference-workloads-using-ray-llm-deep-learning-containers/) — Serve one LLM across two GPU nodes on Amazon EKS with separate prefill and decode nodes behind a single OpenAI-compatible endpoint, using NIXL KV-cache transfer over EFA.
- **[2026/10/12]** [Decision Models with llama.cpp on SageMaker AI](https://aws.amazon.com/blogs/machine-learning/deploy-decision-models-with-llama-cpp-on-amazon-sagemaker-ai/) — Deploy a quantized Qwen3.5-4B to a SageMaker AI real-time endpoint with the llama.cpp DLC, on CPU or GPU, including probabilities over a fixed option set.
- **[2026/09/28]** [Real-time Voice with vLLM-Omni on SageMaker AI (Part 1)](https://aws.amazon.com/blogs/machine-learning/build-real-time-voice-applications-with-vllm-omni-on-sagemaker-ai-part-1/) — Deploy Qwen3-TTS with the vLLM-Omni DLC and stream generated speech over a persistent bidirectional connection from a Gradio application.
- **[2026/09/28]** [Image and Video Generation with vLLM-Omni on SageMaker AI (Part 2)](https://aws.amazon.com/blogs/machine-learning/generate-images-and-video-with-vllm-omni-on-sagemaker-ai-part-2/) — Generate an image with FLUX.2-klein through real-time inference, then animate it to video with Wan2.1-VACE through asynchronous inference, from one vLLM-Omni DLC.
- **[2026/09/24]** [Speaker-labeled Transcription with WhisperX on SageMaker AI](https://aws.amazon.com/blogs/machine-learning/speaker-labeled-transcription-with-whisperx-on-sagemaker-ai/) — Deploy the WhisperX DLC — Whisper, wav2vec2 forced alignment, and speaker diarization — to SageMaker AI real-time and asynchronous endpoints for word-level, speaker-labeled transcription.
- **[2026/09/09]** [TorchServe to Ray Serve DLCs](https://aws.amazon.com/blogs/machine-learning/simplify-and-support-your-torchserve-workloads-using-ray-serve-deep-learning-containers/) — Migrate TorchServe inference workloads to Ray Serve DLCs — AWS-managed, pre-tested containers without manual CUDA or version maintenance.
- **[2026/06/03]** [Faster Container Cold Starts with SOCI on DLAMI and DLCs](https://aws.amazon.com/blogs/machine-learning/reducing-container-cold-start-times-using-soci-index-on-dlami-and-dlc/) — Cut vLLM container startup from about 7 minutes to about 21 seconds on EC2 with the SOCI snapshotter, using lazy loading and parallel pull.
- **[2025/10/15]** [Distributed Training on Amazon EKS](https://aws.amazon.com/blogs/machine-learning/configure-and-verify-a-distributed-training-cluster-with-aws-deep-learning-containers-on-amazon-eks/) — Configure and validate a distributed training cluster with DLCs on Amazon EKS.
- **[2025/09/18]** [DLCs with Amazon SageMaker AI & MLflow](https://aws.amazon.com/blogs/machine-learning/use-aws-deep-learning-containers-with-amazon-sagemaker-ai-managed-mlflow/) — Use DLCs with SageMaker AI managed MLflow for experiment tracking and model management.
- **[2025/08/14]** [LLM Serving on Amazon EKS with vLLM](https://aws.amazon.com/blogs/architecture/deploy-llms-on-amazon-eks-using-vllm-deep-learning-containers/) — Deploy and serve LLMs on Amazon EKS using vLLM DLCs.
- **[2025/07/29]** [Fine-tuning Meta Llama 3.2 Vision](https://aws.amazon.com/blogs/machine-learning/fine-tune-and-deploy-meta-llama-3-2-vision-for-generative-ai-powered-web-automation-using-aws-dlcs-amazon-eks-and-amazon-bedrock/) — Fine-tune and deploy Llama 3.2 Vision for web automation using DLCs, Amazon EKS, and Amazon Bedrock.
- **[2025/07/22]** [DLCs with Amazon Q Developer and MCP](https://aws.amazon.com/blogs/machine-learning/streamline-deep-learning-environments-with-amazon-q-developer-and-mcp/) — Streamline deep learning environments with Amazon Q Developer and Model Context Protocol.

### 🎓 Workshop

- **[LLM Deployment on Amazon EKS](https://catalog.us-east-1.prod.workshops.aws/workshops/c22b50fb-64b1-4e18-8d0f-ce990f87eed3/en-US)** - Deploy and optimize LLMs on Amazon EKS using vLLM DLCs.
  See also: [Sample Code](https://github.com/aws-samples/sample-vllm-on-eks-with-dlc)

______________________________________________________________________

## License

This project is licensed under the Apache-2.0 License.
