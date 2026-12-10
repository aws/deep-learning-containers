#!/bin/bash
set -eux
nvidia-smi

UV_FLAGS=""
if [ -z "${VIRTUAL_ENV:-}" ]; then
  UV_FLAGS="--system"
fi

# Regression Test # 7min
# From the repo root, not tests/: see vllm_cuda_test.sh. The model registry inspects
# architectures in a `python -m` subprocess, which fails the same way from tests/ once the
# mounted ~/.cache/vllm/modelinfos entry no longer matches the vLLM source.
cd vllm_source
# modelscope<1.38: 1.38+ removed `revision` kwarg from LegacyHubApi.get_model_files(),
# breaking vLLM's repo_utils.py. Unpin after upstream vLLM adapts to the new API.
# unpin after https://github.com/vllm-project/vllm/pull/47325 is merged
uv pip install $UV_FLAGS "modelscope<1.38"
pytest -v -s tests/test_regression.py
