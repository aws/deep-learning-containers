#!/usr/bin/env bash
set -e

if [[ -d /usr/local/cuda/compat ]] && command -v nvidia-smi >/dev/null 2>&1; then
  # shellcheck source=scripts/docker/huggingface/vllm/start_cuda_compat.sh
  source /usr/local/bin/start_cuda_compat.sh
fi
bash /usr/local/bin/bash_telemetry.sh >/dev/null 2>&1 || true
exec python3 /app/serve.py
