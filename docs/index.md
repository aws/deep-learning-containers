---
hide:
  - navigation
  - toc
---
<div align="center"> <img src="assets/logos/AWS_logo_RGB.svg#only-light" alt="AWS Logo" width="30%">
<img src="assets/logos/AWS_logo_RGB_REV.svg#only-dark" alt="AWS Logo" width="30%"> </div>

<h1 align="center">AWS Deep Learning Containers</h1>

<p align="center"><strong>Pre-built Docker images for running AI/ML workloads on AWS.</strong></p> <p align="center">Tested for performance and
patched for security vulnerabilities.</p>

* * *

## What are DLCs?

AWS Deep Learning Containers (DLCs) are Docker images pre-configured with deep learning frameworks and tools. AWS builds, tests, and security-patches
them so you can focus on your workload instead of environment setup.

Each image includes a framework (e.g. vLLM, PyTorch, Ray), its dependencies, and optimized libraries — ready to run on AWS compute services. All DLC
images are provided at no cost — you only pay for the compute resources you use.

## Getting Started

It's easy to get started. For example, to run a large language model server:

```bash
docker pull public.ecr.aws/deep-learning-containers/vllm:server-cuda
docker run --gpus all -p 8000:8000 \
  public.ecr.aws/deep-learning-containers/vllm:server-cuda \
  --model openai/gpt-oss-20b
```

Query the server:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "openai/gpt-oss-20b", "messages": [{"role": "user", "content": "Hello!"}]}'
```

LLM serving is just one example. DLCs cover a range of AI/ML workloads — explore guides by use case:

<div class="grid cards" style="grid-template-columns: repeat(3, 1fr);" markdown>

-   **Serve Large Language Models**

    ---

    Deploy large language models with vLLM, SGLang, or Ray LLM on EC2, EKS, or Amazon SageMaker AI.

    [vLLM Guide](vllm/index.md) · [SGLang Guide](sglang/index.md) · [Ray LLM Guide](ray-llm/index.md)

-   **Serve Multimodal Models**

    ---

    Serve TTS, image generation, video generation, and omni-chat models with vLLM-Omni.

    [vLLM-Omni Guide](vllm-omni/index.md)

-   **Transcribe Speech**

    ---

    Transcribe, align, and diarize audio with WhisperX on EC2 or Amazon SageMaker AI.

    [WhisperX Guide](whisperx/index.md)

-   **Serve GGUF Models on CPU or GPU**

    ---

    Serve quantized GGUF models with llama.cpp on x86 CPU, NVIDIA GPU, or Graviton (ARM64) — EC2 or Amazon SageMaker AI.

    [llama.cpp Guide](llama-cpp/index.md)

-   **Answer Decision Questions**

    ---

    Serve strands-decider models, which answer yes/no, choice, and score questions with calibrated probabilities, on Amazon SageMaker AI.

    [Strands Decider Guide](strands-decider/index.md)

-   **Disaggregated LLM Serving**

    ---

    Run NVIDIA Dynamo with vLLM, SGLang, or TensorRT-LLM, prefill and decode on separate GPU nodes over EFA, on Amazon SageMaker HyperPod.

    [NVIDIA Dynamo Guide](dynamo/index.md)

-   **Serve ML Models**

    ---

    Deploy any ML model — NLP, vision, audio, and tabular — with Ray Serve on EC2 or Amazon SageMaker AI, or TensorFlow SavedModels with TensorFlow Serving on Amazon SageMaker AI.

    [Ray Serve Guide](ray/index.md) · [TensorFlow Inference Guide](tensorflow/inference/index.md)

-   **Train Models**

    ---

    Run distributed training with PyTorch, TensorFlow, or Ray Train on GPU or CPU, with EFA and NCCL pre-installed for multi-node workloads.

    [PyTorch Guide](pytorch/index.md) · [TensorFlow Training Guide](tensorflow/training/index.md) · [Ray Train Guide](ray-train/index.md)

-   **Post-Train LLMs with Reinforcement Learning**

    ---

    Run reinforcement-learning post-training with Miles: SGLang generates rollouts and Megatron-LM trains on them, on EC2 or EKS.

    [Miles Guide](miles/index.md)

-   **Run GPU Functions on Lambda**

    ---

    Build GPU-accelerated Lambda functions with CUDA, CuPy, PyTorch, vLLM, or SGLang on Lambda Managed Instances.

    [Lambda GPU Guide](lambda/index.md)

-   **Build Your Own Image**

    ---

    Use the lightweight Base images (CUDA + Python on Amazon Linux 2023) as the `FROM` for your custom AI/ML container.

    [Base Guide](base/index.md)

</div>

For step-by-step walkthroughs on EKS, SageMaker, and more, see our [blog posts](blogs/index.md) and [tutorials](tutorials/index.md). You can also
[subscribe to release notifications](get_started/release_notifications.md) to stay up to date with new images.

Looking for something else? [Let us know on GitHub](https://github.com/aws/deep-learning-containers/issues).

* * *

<p align="center"> <a href="https://github.com/aws/deep-learning-containers">GitHub</a> ·
<a href="https://gallery.ecr.aws/deep-learning-containers">ECR Gallery</a> · <a href="reference/support_policy/">Support Policy</a> ·
<a href="security/">Security</a> </p>
