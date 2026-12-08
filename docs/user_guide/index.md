# User Guide

Choose a framework to get started:

- **[vLLM](../vllm/index.md)** — serve large language models on {{ ec2_short }}, {{ eks_short }}, or {{ sagemaker }}
- **[vLLM-Omni](../vllm-omni/index.md)** — serve multimodal models (TTS, image, video, audio, omni-chat)
- **[SGLang](../sglang/index.md)** — serve large language models on {{ ec2_short }}, {{ eks_short }}, or {{ sagemaker }}
- **[TEI](../tei/index.md)** — serve text embedding, reranker, and classification models with Text Embeddings Inference on {{ sagemaker }}
- **[Ray Serve](../ray/index.md)** — deploy any ML model with Ray Serve (NLP, vision, audio, tabular)
- **[Ray LLM](../ray-llm/index.md)** — OpenAI-compatible LLM serving with Ray Serve and vLLM on {{ ec2_short }} and {{ eks_short }}
- **[Ray Train](../ray-train/index.md)** — distributed training with Ray Train on any {{ eks_short }} cluster via KubeRay, or on {{ ec2_short }}
- **[WhisperX](../whisperx/index.md)** — transcribe, align, and diarize speech on {{ ec2_short }} or {{ sagemaker }}
- **[llama.cpp](../llama-cpp/index.md)** — serve quantized GGUF models on x86 CPU, NVIDIA GPU, or Graviton (ARM64) with the OpenAI-compatible
  llama-server API
- **[Strands Decider](../strands-decider/index.md)** — serve strands-decider decision models, which answer yes/no, choice, and score questions with
  calibrated probabilities, on {{ sagemaker }}
- **[NVIDIA Dynamo](../dynamo/index.md)** — disaggregated LLM serving with vLLM, SGLang, or TensorRT-LLM, KV cache transfer over EFA, on
  {{ hyperpod }}
- **[Miles](../miles/index.md)** — reinforcement-learning post-training of LLMs, with SGLang rollouts and Megatron-LM training on one Ray cluster, on
  {{ ec2_short }} or {{ eks_short }}
- **[PyTorch](../pytorch/index.md)** — distributed training with EFA, NCCL, flash-attn, and DeepSpeed pre-installed
- **[TensorFlow Training](../tensorflow/training/index.md)** — training on {{ sagemaker }} with EFA-capable multi-node support on Amazon Linux 2023
- **[TensorFlow Inference](../tensorflow/inference/index.md)** — serve TensorFlow SavedModels with TensorFlow Serving on {{ sagemaker }}
- **[Base](../base/index.md)** — lightweight CUDA + Python images for building your own AI/ML container
