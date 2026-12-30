ARG CUDA_VERSION
ARG CUDA_BUILD=${CUDA_VERSION:+nvidia/cuda:${CUDA_VERSION}-devel-ubuntu24.04}
ARG CUDA_RUNTIME=${CUDA_VERSION:+nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu24.04}

FROM ${CUDA_BUILD:-ubuntu:24.04} AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
  build-essential ca-certificates cmake g++-14 git libssl-dev python3 \
  && rm -rf /var/lib/apt/lists/*

ARG FRAMEWORK_VERSION
WORKDIR /src/llama.cpp
RUN git clone --depth 1 --branch "v${FRAMEWORK_VERSION}" https://github.com/ggml-org/llama.cpp.git . \
  && git rev-parse HEAD >/src/revision

COPY scripts/docker/huggingface/llamacpp/sagemaker.patch /src/
COPY scripts/docker/huggingface/llamacpp/sagemaker.hpp tools/server/
ENV CC=gcc-14 CXX=g++-14 CUDAHOSTCXX=g++-14
ARG CUDA_VERSION
ARG BUILD_PARALLEL=16
RUN git apply /src/sagemaker.patch \
  && cmake -B build -DCMAKE_BUILD_TYPE=Release \
    -DLLAMA_BUILD_IS_DEV=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
    -DGGML_NATIVE=OFF -DGGML_CPU_ALL_VARIANTS=ON -DGGML_BACKEND_DL=ON \
    -DGGML_OPENMP=ON ${CUDA_VERSION:+-DGGML_CUDA=ON} \
    -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined \
  && cmake --build build -j "${BUILD_PARALLEL}" --target llama-server llama-bench

FROM ${CUDA_RUNTIME:-ubuntu:24.04} AS sagemaker

ARG FRAMEWORK=huggingface-llamacpp
ARG FRAMEWORK_VERSION
ARG CONTAINER_TYPE=inference
ARG DLC_MAJOR_VERSION=1
ARG DLC_MINOR_VERSION=0
ARG PYTHON_VERSION=3.12
ARG CUDA_VERSION
ARG DEVICE=${CUDA_VERSION:+gpu-cuda}
ARG HUGGINGFACE_HUB_VERSION
ARG HF_XET_VERSION
ARG CACHE_REFRESH=0

LABEL maintainer="Hugging Face" \
  dlc_major_version="${DLC_MAJOR_VERSION}" \
  dlc_minor_version="${DLC_MINOR_VERSION}" \
  framework="${FRAMEWORK}" \
  framework_version="${FRAMEWORK_VERSION}"

ENV PATH="/opt/venv/bin:/app:${PATH}" \
  LD_LIBRARY_PATH="/app${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}" \
  DLC_CONTAINER_TYPE=${CONTAINER_TYPE} \
  PYTHONUNBUFFERED=1 \
  PYTHONDONTWRITEBYTECODE=1 \
  LLAMACPP_VERSION=${FRAMEWORK_VERSION} \
  HF_DLC_VERSION="${FRAMEWORK_VERSION}-v${DLC_MAJOR_VERSION}.${DLC_MINOR_VERSION}" \
  HF_HUB_USER_AGENT_ORIGIN="aws:sagemaker:${DEVICE:-cpu}:inference:hf-llamacpp" \
  HF_XET_HIGH_PERFORMANCE=1

COPY --from=ghcr.io/astral-sh/uv:0.14.0 /uv /usr/local/bin/uv
RUN apt-get update && apt-get upgrade -y \
  && apt-get install -y --no-install-recommends ca-certificates curl libgomp1 libssl3t64 python${PYTHON_VERSION} \
  && rm -rf /var/lib/apt/lists/* \
  && uv venv --seed --python /usr/bin/python${PYTHON_VERSION} /opt/venv \
  && uv pip install --no-cache --python /opt/venv/bin/python \
    "huggingface-hub==${HUGGINGFACE_HUB_VERSION}" "hf-xet==${HF_XET_VERSION}" \
    requests botocore packaging PTable

COPY scripts/docker/telemetry/deep_learning_container.py /usr/local/bin/
COPY scripts/docker/telemetry/bash_telemetry.sh.template scripts/docker/common/setup_oss_compliance.sh /tmp/
COPY --from=builder /src/revision /tmp/llama-revision
RUN sed -e "s/{{FRAMEWORK}}/${FRAMEWORK}/g" \
    -e "s/{{FRAMEWORK_VERSION}}/${FRAMEWORK_VERSION}/g" \
    -e "s/{{CONTAINER_TYPE}}/${CONTAINER_TYPE}/g" \
    /tmp/bash_telemetry.sh.template > /usr/local/bin/bash_telemetry.sh \
  && echo 'source /usr/local/bin/bash_telemetry.sh' >> /etc/bash.bashrc \
  && bash /tmp/setup_oss_compliance.sh python3 \
  && ref=$(cat /tmp/llama-revision) \
  && printf '\n** llama.cpp; version %s -- https://github.com/ggml-org/llama.cpp\n' "$ref" >> /root/BUILD_FROM_SOURCE_PACKAGES_LICENCES \
  && printf '\nllama.cpp %s https://github.com/ggml-org/llama.cpp/archive/%s.tar.gz\n' "$ref" "$ref" >> /root/THIRD_PARTY_SOURCE_CODE_URLS \
  && rm -rf /tmp/* /var/tmp/* /root/.cache

WORKDIR /app
COPY --from=builder /src/llama.cpp/build/bin/ ./
COPY --from=builder /src/llama.cpp/LICENSE ./LICENSE.llama.cpp
COPY scripts/docker/huggingface/vllm/start_cuda_compat.sh /usr/local/bin/
COPY scripts/docker/huggingface/llamacpp/*.py ./
COPY --chmod=755 scripts/docker/huggingface/llamacpp/sagemaker_entrypoint.sh /usr/local/bin/

EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/sagemaker_entrypoint.sh"]