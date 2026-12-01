#!/bin/bash
# Check if telemetry file exists before executing
# Execute telemetry script if it exists, suppress errors
bash /usr/local/bin/bash_telemetry.sh >/dev/null 2>&1 || true

if command -v nvidia-smi >/dev/null 2>&1 && command -v nvcc >/dev/null 2>&1; then
    bash /usr/local/bin/start_cuda_compat.sh
fi

echo "Starting server"

PREFIX="SM_SGLANG_"
ARG_PREFIX="--"

ARGS=()

while IFS='=' read -r key value; do
    arg_name=$(echo "${key#"${PREFIX}"}" | tr '[:upper:]' '[:lower:]' | tr '_' '-')

    # Handle boolean flags: true -> flag only, false -> skip entirely
    lower_value=$(echo "$value" | tr '[:upper:]' '[:lower:]')
    if [ "$lower_value" = "true" ]; then
        ARGS+=("${ARG_PREFIX}${arg_name}")
    elif [ "$lower_value" = "false" ]; then
        continue
    else
        ARGS+=("${ARG_PREFIX}${arg_name}")
        if [ -n "$value" ]; then
            ARGS+=("$value")
        fi
    fi
done < <(env | grep "^${PREFIX}")

# Add default port only if not already set
if ! [[ " ${ARGS[@]} " =~ " --port " ]]; then
    ARGS+=(--port "${SM_SGLANG_PORT:-8080}")
fi

# Add default host only if not already set
if ! [[ " ${ARGS[@]} " =~ " --host " ]]; then
    ARGS+=(--host "${SM_SGLANG_HOST:-0.0.0.0}")
fi

# Add default model-path only if not already set
if ! [[ " ${ARGS[@]} " =~ " --model-path " ]]; then
    ARGS+=(--model-path "${SM_SGLANG_MODEL_PATH:-/opt/ml/model}")
fi

# Mask secret values in the logged command. SGLang reads them only from argv.
LOG_ARGS=()
mask_next=false
for arg in "${ARGS[@]}"; do
    if [ "${mask_next}" = true ]; then
        LOG_ARGS+=("***")
        mask_next=false
        continue
    fi
    case "${arg}" in
        --api-key | --admin-api-key | --ssl-keyfile-password) mask_next=true ;;
    esac
    LOG_ARGS+=("${arg}")
done

# Keep each launch a literal `exec python3 ...` line: the shared sanity test
# (test/sanity/scripts/test_sanity_vllm_sglang.py) dry-runs this script by
# replacing lines that match it.
# The amzn2023 image ships sagemaker_serve.py, which runs sglang.launch_server with
# /invocations routing to the other SGLang routes (e.g. /v1/systemone for Clef).
if [ -f /usr/local/bin/sagemaker_serve.py ]; then
    echo "Running command: exec python3 /usr/local/bin/sagemaker_serve.py ${LOG_ARGS[*]}"
    exec python3 /usr/local/bin/sagemaker_serve.py "${ARGS[@]}"
fi
echo "Running command: exec python3 -m sglang.launch_server ${LOG_ARGS[*]}"
exec python3 -m sglang.launch_server "${ARGS[@]}"
