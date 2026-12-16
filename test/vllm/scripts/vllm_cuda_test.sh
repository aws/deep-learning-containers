#!/bin/bash
set -eux

nvidia-smi
# Platform Tests (CUDA) # 4min
# Run from the repo root, as upstream CI does since vllm#71130. Child interpreters
# (`python -c` / `python -m`) put the working directory first on sys.path, so from
# tests/ upstream's tests/kernels package shadows the HF `kernels` package that
# transformers imports: "cannot import name 'CUDAProperties' from 'kernels'".
cd vllm_source
pytest -v -s tests/cuda/test_cuda_context.py
