#!/usr/bin/env bash
set -e

# Execute telemetry script if it exists, suppress errors
bash /usr/local/bin/bash_telemetry.sh >/dev/null 2>&1 || true

# Use the CUDA forward-compat libs when the host driver is older than the image's CUDA.
COMPAT_FILE=/usr/local/cuda/compat/libcuda.so.1
if [ -f "$COMPAT_FILE" ]; then
    COMPAT_DRIVER=$(readlink "$COMPAT_FILE" | cut -d'.' -f 3-)
    DRIVER=$(sed -n 's/^NVRM.*Kernel Module *\([0-9.]*\).*$/\1/p' /proc/driver/nvidia/version 2>/dev/null || true)
    if [ -n "$DRIVER" ] && [ "$DRIVER" != "$COMPAT_DRIVER" ] \
        && [ "$DRIVER" = "$(printf '%s\n%s\n' "$DRIVER" "$COMPAT_DRIVER" | sort -V | head -n1)" ]; then
        export LD_LIBRARY_PATH="/usr/local/cuda/compat:${LD_LIBRARY_PATH}"
    fi
fi

# Detect GPUs
if command -v nvidia-smi >/dev/null 2>&1; then
    NUM_GPUS=$(nvidia-smi --list-gpus | wc -l)
else
    NUM_GPUS=0
fi
echo "Detected ${NUM_GPUS} GPU(s)"

# Add model directory to Python path
export PYTHONPATH="/opt/ml/model:${PYTHONPATH}"

# Install runtime requirements if present
if [ -f "/opt/ml/model/code/requirements.txt" ]; then
    echo "Installing packages from /opt/ml/model/code/requirements.txt..."
    pip install -r /opt/ml/model/code/requirements.txt
fi

# Default to 127.0.0.1 to avoid exposing the serving endpoint to the network.
# Override with: docker run -e RAY_SERVE_HTTP_HOST=0.0.0.0 -e RAY_SERVE_HTTP_PORT=...
export RAY_SERVE_HTTP_HOST="${RAY_SERVE_HTTP_HOST:-127.0.0.1}"
SERVE_PORT="${RAY_SERVE_HTTP_PORT:-8000}"

# Start Ray cluster (env var must be set before this so Serve binds correctly)
# Ray 2.61+ requires an auth token; create one and discard the printed copy so it isn't logged.
ray get-auth-token --generate >/dev/null
ray start --head --port=6379 --include-dashboard=False --num-gpus=${NUM_GPUS}
sleep 5

# Explicitly start Serve on the correct host/port before deploying any app
serve start --http-host="${RAY_SERVE_HTTP_HOST}" --http-port="${SERVE_PORT}"
sleep 5

# Resolve serve target (config.yaml path or module:app import string)
# Falls back to /opt/ml/model/config.yaml if no CLI arg provided
if [ $# -gt 0 ]; then
    SERVE_TARGET="$1"
elif [ -f "/opt/ml/model/config.yaml" ]; then
    SERVE_TARGET="/opt/ml/model/config.yaml"
else
    echo "ERROR: No Ray Serve application found. Provide one of:"
    echo "  - docker run <image> /path/to/config.yaml"
    echo "  - docker run <image> module:app"
    echo "  - Place config at /opt/ml/model/config.yaml"
    exit 1
fi

echo "Starting Ray Serve: ${SERVE_TARGET}"
exec serve run "${SERVE_TARGET}"
