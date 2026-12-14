<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://aws.github.io/deep-learning-containers/assets/logos/AWS_logo_RGB_REV.svg">
    <img alt="AWS" src="https://aws.github.io/deep-learning-containers/assets/logos/AWS_logo_RGB.svg" width="20%">
  </picture>
</p>

<h1 align="center">AWS Deep Learning Containers</h1>

<p align="center">
  <strong>Production-ready Docker images for AI/ML on AWS.</strong><br>
  Built, tested on real hardware, and security-patched by AWS. Free to use.
</p>

<p align="center">
  <a href="https://aws.github.io/deep-learning-containers/"><b>Documentation</b></a> ·
  <a href="https://aws.github.io/deep-learning-containers/reference/available_images/"><b>Available Images</b></a> ·
  <a href="https://aws.github.io/deep-learning-containers/tutorials/"><b>Tutorials</b></a> ·
  <a href="https://aws.github.io/deep-learning-containers/blogs/"><b>Blog Posts</b></a> ·
  <a href="https://gallery.ecr.aws/deep-learning-containers/"><b>ECR Public Gallery</b></a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="License: Apache-2.0"></a>
  <a href="https://aws.github.io/deep-learning-containers/security/cve-patching-sla/"><img src="https://img.shields.io/badge/CVE%20patching-SLA--backed-success" alt="CVE patching: SLA-backed"></a>
  <a href="https://aws.github.io/deep-learning-containers/get_started/release_notifications/"><img src="https://img.shields.io/badge/releases-subscribe%20via%20SNS-orange" alt="Release notifications"></a>
</p>

______________________________________________________________________

## Why Deep Learning Containers

- **Ready to run.** Each image pins a framework with a matching CUDA, NCCL, and Python stack. You don't have to debug driver or wheel mismatches.
- **Built for AWS.** EFA for multi-node training and inference, SageMaker AI serving integration, and model weights streamed from S3 are built in.
- **Tested before release.** Every image runs functional, model, and benchmark tests on EC2 instances before it ships.
- **Kept secure.** Supported images are rebuilt about weekly. Critical CVEs are fixed within 14 days and High within 28
  ([SLA](https://aws.github.io/deep-learning-containers/security/cve-patching-sla/)).

## Quick Start

Pull from ECR Public with no AWS credentials, and serve an LLM on any GPU machine:

```bash
docker run --gpus all -p 8000:8000 \
  public.ecr.aws/deep-learning-containers/vllm:server-cuda \
  --model openai/gpt-oss-20b

curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "openai/gpt-oss-20b", "messages": [{"role": "user", "content": "Hello!"}]}'
```

<details>
<summary><b>Deploy the same model to an Amazon SageMaker AI endpoint</b></summary>

```python
from sagemaker.model import Model
from sagemaker.predictor import Predictor
from sagemaker.serializers import JSONSerializer

model = Model(
    image_uri="763104351884.dkr.ecr.us-west-2.amazonaws.com/vllm:server-sagemaker-cuda",
    role="arn:aws:iam::<account_id>:role/<role_name>",
    predictor_cls=Predictor,
    env={"SM_VLLM_MODEL": "openai/gpt-oss-20b"},
)

predictor = model.deploy(
    instance_type="ml.g5.2xlarge",
    initial_instance_count=1,
    inference_ami_version="al2-ami-sagemaker-inference-gpu-3-1",
    serializer=JSONSerializer(),
)

print(
    predictor.predict(
        {
            "model": "openai/gpt-oss-20b",
            "messages": [{"role": "user", "content": "Hello!"}],
        }
    )
)
```

The registry account ID differs by region. See [Region Availability](https://aws.github.io/deep-learning-containers/reference/region_availability/).
For more deployment options (Boto3, EKS, ECS), see [Using DLCs](https://aws.github.io/deep-learning-containers/get_started/using_dlcs/).

</details>

## Find Your Image

| I want to…                                   | Image                                                                                                | Runs on                             | Status                                                                                                                                                                                                                                                                                                                                                                                                                            |
| -------------------------------------------- | ---------------------------------------------------------------------------------------------------- | ----------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Serve LLMs**                               | [vLLM](https://aws.github.io/deep-learning-containers/vllm/)                                         | EC2 · EKS · SageMaker AI · Graviton | [![vLLM](https://github.com/aws/deep-learning-containers/actions/workflows/vllm.autorelease-ec2-amzn2023.yml/badge.svg)](https://github.com/aws/deep-learning-containers/actions/workflows/vllm.autorelease-ec2-amzn2023.yml)                                                                                                                                                                                                     |
|                                              | [SGLang](https://aws.github.io/deep-learning-containers/sglang/)                                     | EC2 · EKS · SageMaker AI            | [![SGLang](https://github.com/aws/deep-learning-containers/actions/workflows/sglang.autorelease-ec2-amzn2023.yml/badge.svg)](https://github.com/aws/deep-learning-containers/actions/workflows/sglang.autorelease-ec2-amzn2023.yml)                                                                                                                                                                                               |
|                                              | [Ray LLM](https://aws.github.io/deep-learning-containers/ray-llm/)                                   | EC2 · EKS                           |                                                                                                                                                                                                                                                                                                                                                                                                                                   |
|                                              | [NVIDIA Dynamo](https://aws.github.io/deep-learning-containers/dynamo/) (disaggregated)              | SageMaker HyperPod                  |                                                                                                                                                                                                                                                                                                                                                                                                                                   |
|                                              | [llama.cpp](https://aws.github.io/deep-learning-containers/llama-cpp/) (GGUF, CPU or GPU)            | EC2 · SageMaker AI · Graviton       |                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| **Serve multimodal, speech, and embeddings** | [vLLM-Omni](https://aws.github.io/deep-learning-containers/vllm-omni/) (TTS, image, video)           | EC2 · EKS · SageMaker AI            | [![vLLM-Omni](https://github.com/aws/deep-learning-containers/actions/workflows/vllm-omni.autorelease-ec2.yml/badge.svg)](https://github.com/aws/deep-learning-containers/actions/workflows/vllm-omni.autorelease-ec2.yml)                                                                                                                                                                                                        |
|                                              | [WhisperX](https://aws.github.io/deep-learning-containers/whisperx/) (transcription)                 | EC2 · SageMaker AI                  |                                                                                                                                                                                                                                                                                                                                                                                                                                   |
|                                              | [TEI](https://aws.github.io/deep-learning-containers/tei/) (embeddings)                              | SageMaker AI                        |                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| **Serve classic ML models**                  | [Ray Serve](https://aws.github.io/deep-learning-containers/ray/)                                     | EC2 · EKS · SageMaker AI            | [![Ray](https://github.com/aws/deep-learning-containers/actions/workflows/ray.autorelease-ec2.yml/badge.svg)](https://github.com/aws/deep-learning-containers/actions/workflows/ray.autorelease-ec2.yml)                                                                                                                                                                                                                          |
|                                              | [TensorFlow Serving](https://aws.github.io/deep-learning-containers/tensorflow/inference/)           | SageMaker AI                        | [![TF Inference](https://github.com/aws/deep-learning-containers/actions/workflows/tensorflow-inference.autorelease-2.21-sagemaker.yml/badge.svg)](https://github.com/aws/deep-learning-containers/actions/workflows/tensorflow-inference.autorelease-2.21-sagemaker.yml)                                                                                                                                                         |
|                                              | [Strands Decider](https://aws.github.io/deep-learning-containers/strands-decider/) (decision models) | SageMaker AI                        |                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| **Train models**                             | [PyTorch](https://aws.github.io/deep-learning-containers/pytorch/)                                   | EC2 · EKS · SageMaker AI            | [![PyTorch](https://github.com/aws/deep-learning-containers/actions/workflows/pytorch.autorelease-2.15-ec2.yml/badge.svg)](https://github.com/aws/deep-learning-containers/actions/workflows/pytorch.autorelease-2.15-ec2.yml)                                                                                                                                                                                                    |
|                                              | [TensorFlow](https://aws.github.io/deep-learning-containers/tensorflow/training/)                    | SageMaker AI                        | [![TF Training](https://github.com/aws/deep-learning-containers/actions/workflows/tensorflow-training.autorelease-2.21-sagemaker.yml/badge.svg)](https://github.com/aws/deep-learning-containers/actions/workflows/tensorflow-training.autorelease-2.21-sagemaker.yml)                                                                                                                                                            |
|                                              | [Ray Train](https://aws.github.io/deep-learning-containers/ray-train/)                               | EC2 · EKS                           |                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| **Post-train LLMs with RL**                  | [Miles](https://aws.github.io/deep-learning-containers/miles/)                                       | EC2 · EKS                           |                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| **Run GPU functions**                        | [Lambda GPU](https://aws.github.io/deep-learning-containers/lambda/)                                 | Lambda Managed Instances            |                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| **Build my own image**                       | [Base](https://aws.github.io/deep-learning-containers/base/) (CUDA + Python on AL2023)               | Anywhere                            | [![cu130](https://github.com/aws/deep-learning-containers/actions/workflows/base.autorelease-cu130.yml/badge.svg)](https://github.com/aws/deep-learning-containers/actions/workflows/base.autorelease-cu130.yml) [![cu132](https://github.com/aws/deep-learning-containers/actions/workflows/base.autorelease-cu132.yml/badge.svg)](https://github.com/aws/deep-learning-containers/actions/workflows/base.autorelease-cu132.yml) |

Images for Hugging Face, AWS Neuron (Trainium and Inferentia), AutoGluon, DJL, Triton, OpenFold3, XGBoost, and scikit-learn are also published
from this repo. [Available Images](https://aws.github.io/deep-learning-containers/reference/available_images/) lists every image with its tags
and versions.

### Choosing a tag

Most images publish a floating tag plus pinned versions. Pin to a version in production:

| Tag                | Moves when                                      |
| ------------------ | ----------------------------------------------- |
| `server-cuda`      | Any new release, including framework upgrades   |
| `server-cuda-vX`   | Minor and patch releases within major version X |
| `server-cuda-vX.Y` | Patch releases only (security fixes)            |

Each version stays supported for the period set in the [Support Policy](https://aws.github.io/deep-learning-containers/reference/support_policy/).

## What's New

> [!IMPORTANT]
> Ubuntu-based vLLM and SGLang images no longer get guaranteed security patches (2026/04/28). Move to the Amazon Linux 2023 images.

| Date       | Release                                                                                                                                             | Highlights                                                                                               |
| ---------- | --------------------------------------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------- |
| 2026/12/11 | [vLLM 0.35.0 (Ubuntu)](https://aws.github.io/deep-learning-containers/vllm/)                                                                        | Python 3.14, CUDA 13.2. Breaking: Mamba1 and `lm-format-enforcer` removed. LMCache needs lmcache 0.5.9+. |
| 2026/12/10 | [vLLM Server v2.10](https://aws.github.io/deep-learning-containers/vllm/)                                                                           | vLLM 0.35.0 with Ergo support, FlashInfer 0.7.6.                                                         |
| 2026/12/09 | [Ray Train v1.2](https://aws.github.io/deep-learning-containers/ray-train/) · [Ray Serve v1.6](https://aws.github.io/deep-learning-containers/ray/) | Ray 2.61.0. Breaking: clusters now need an auth token.                                                   |
| 2026/12/08 | [vLLM Server ARM64 GPU v1.0](https://aws.github.io/deep-learning-containers/vllm/)                                                                  | Initial release: vLLM on GB200, with DeepEP over EFA.                                                    |
| 2026/12/08 | [Miles 0.2.0](https://aws.github.io/deep-learning-containers/miles/)                                                                                | Initial release: RL post-training: SGLang rollouts with Megatron-LM training.                            |
| 2026/12/07 | [PyTorch 2.15.0](https://aws.github.io/deep-learning-containers/pytorch/)                                                                           | CUDA 13.4, EFA 1.52.0, Transformer Engine 2.21.0, DeepSpeed 0.20.0.                                      |

<details>
<summary><b>Earlier releases</b></summary>

| Date       | Release                                                                                         | Highlights                                                                                          |
| ---------- | ----------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------- |
| 2026/12/10 | [vLLM Server ARM64 CPU v1.2](https://aws.github.io/deep-learning-containers/vllm/)              | vLLM 0.35.0 on Graviton.                                                                            |
| 2026/12/08 | Scikit-learn 1.9-0                                                                              | protobuf 5.29.6 (CVE-2026-0994). Breaking: `*_pb2.py` from protoc older than 3.19 won't import.     |
| 2026/12/05 | [SGLang 1.0.0 (Ubuntu)](https://aws.github.io/deep-learning-containers/sglang/)                 | First 1.x release. sgl-router replaces sgl-model-gateway. Breaking: deprecated 0.5 options removed. |
| 2026/12/04 | XGBoost 3.2-0                                                                                   | protobuf 5.29.6 (CVE-2026-0994). Breaking: `*_pb2.py` from protoc older than 3.19 won't import.     |
| 2026/12/04 | [Strands Decider v1.1](https://aws.github.io/deep-learning-containers/strands-decider/)         | Gemma 4 decider models, image input, multi-GPU serving.                                             |
| 2026/11/21 | [TensorFlow 2.21 training](https://aws.github.io/deep-learning-containers/tensorflow/training/) | Native Blackwell (`sm_120`) support for G7 and G7e.                                                 |
| 2026/11/20 | [TensorFlow Serving 2.21](https://aws.github.io/deep-learning-containers/tensorflow/inference/) | TF Serving 2.21.0 with native Blackwell support.                                                    |
| 2026/11/18 | [SGLang Server v1.5](https://aws.github.io/deep-learning-containers/sglang/)                    | SGLang 0.5.23, PyTorch 2.14.1.                                                                      |
| 2026/11/18 | [vLLM 0.34.0 (Ubuntu)](https://aws.github.io/deep-learning-containers/vllm/)                    | Breaking: Model Runner V1 removed. Default `--block-size` is now 64.                                |
| 2026/11/18 | [Lambda GPU v1.0](https://aws.github.io/deep-learning-containers/lambda/)                       | Initial release: GPU base images for Lambda Managed Instances: CUDA, CuPy, PyTorch, vLLM, SGLang.   |
| 2026/11/14 | [vLLM-Omni v1.9](https://aws.github.io/deep-learning-containers/vllm-omni/)                     | vLLM-Omni 0.32.0. Breaking: diffusion models drop the LoRA env vars.                                |
| 2026/11/13 | [vLLM Server ARM64 CPU v1.1](https://aws.github.io/deep-learning-containers/vllm/)              | vLLM 0.33.0 on Graviton.                                                                            |
| 2026/11/12 | [NVIDIA Dynamo v1.0](https://aws.github.io/deep-learning-containers/dynamo/)                    | Initial release: Dynamo 1.6.2 with vLLM, SGLang, or TensorRT-LLM backends, NIXL over EFA.           |

</details>

Each image's changelog on the [docs site](https://aws.github.io/deep-learning-containers/)
has the full notes. [Subscribe to the SNS topic](https://aws.github.io/deep-learning-containers/get_started/release_notifications/) to get
notified of new releases.

## Blog Posts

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

## Workshops and Tutorials

- **[LLM Deployment on Amazon EKS](https://catalog.us-east-1.prod.workshops.aws/workshops/c22b50fb-64b1-4e18-8d0f-ce990f87eed3/en-US)** — Deploy and optimize LLMs on Amazon EKS using vLLM DLCs ([sample code](https://github.com/aws-samples/sample-vllm-on-eks-with-dlc)).
- **[Tutorials](https://aws.github.io/deep-learning-containers/tutorials/)** — Step-by-step guides for EKS, SageMaker AI, and more.

## Security and Support

- **Patching:** supported images are rebuilt about weekly. CVEs are fixed within 14 days (Critical), 28 days (High), or 180 days (Medium) of a fix
  becoming available. See the [CVE Patching SLA](https://aws.github.io/deep-learning-containers/security/cve-patching-sla/).
- **Lifecycle:** the [Support Policy](https://aws.github.io/deep-learning-containers/reference/support_policy/) lists each framework version's
  end-of-support date.
- **Reporting a vulnerability:** use the [AWS vulnerability reporting page](https://aws.amazon.com/security/vulnerability-reporting/). Do not
  open a public GitHub issue.

## Contributing

We are not accepting external contributions at this time ([CONTRIBUTING.md](CONTRIBUTING.md)). For bugs and feature requests,
[open an issue](https://github.com/aws/deep-learning-containers/issues).

## License

This project is licensed under the [Apache-2.0 License](LICENSE).
