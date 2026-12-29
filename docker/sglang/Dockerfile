# Declare the argument as default to use as input
# base image: https://hub.docker.com/r/lmsysorg/sglang/tags
ARG BASE_IMAGE=lmsysorg/sglang:v1.0.1

# Use input argument as base image
FROM $BASE_IMAGE AS base

# ====================================================
# ====================== common ======================
# ====================================================

ARG PYTHON="python3"
ARG EFA_VERSION="latest"

LABEL maintainer="Amazon AI"
LABEL dlc_major_version="1"

ENV DEBIAN_FRONTEND=noninteractive \
  LANG=C.UTF-8 \
  LC_ALL=C.UTF-8 \
  DLC_CONTAINER_TYPE=general \
  # Python won’t try to write .pyc or .pyo files on the import of source modules
  # Force stdin, stdout and stderr to be totally unbuffered. Good for logging
  PYTHONDONTWRITEBYTECODE=1 \
  PYTHONUNBUFFERED=1 \
  PYTHONIOENCODING=UTF-8 \
  LD_LIBRARY_PATH="/usr/local/lib:/opt/amazon/ofi-nccl/lib/x86_64-linux-gnu:/opt/amazon/openmpi/lib:/opt/amazon/efa/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH}" \
  PATH="/opt/amazon/openmpi/bin:/opt/amazon/efa/bin:/usr/local/cuda/bin:${PATH}"

WORKDIR /

# Install DLC dependencies
# ===============
RUN pip install \
  botocore

# patch CVEs
RUN pip install \
  "aiohttp>=3.14.0" \
  "black>=26.3.1" \
  "certifi>=2026.10.18" \
  "diffusers>=0.38.0" \
  "filelock>=4.2.1" \
  "lxml>=6.1.0" \
  "nltk>=3.10.3" \
  "oauthlib>=4.0.1" \
  "pillow>=13.0.0" \
  "pyarrow>=26.0.1" \
  "pyasn1>=0.6.3" \
  "python_multipart>=0.0.22" \
  "starlette>=1.3.1" \
  "virtualenv>=21.14.9" \
  "xgrammar>=0.1.32"

# Remove the ai-dynamo nightly that the base image installs; SGLang does not use it.
# https://github.com/NVIDIA/product-security/tree/main/2026/5916
# aisim and flax are only there for ai-dynamo; flax bundles a vulnerable pyo3 (GHSA-36hh-v3qg-5jq4).
# The import check fails the build if a new base image brings Dynamo back under another package name.
RUN pip uninstall -y ai-dynamo ai-dynamo-runtime aisim flax \
  && ! python3 -c "import dynamo" 2>/dev/null

# Copy artifacts
# ===============
COPY ./scripts/docker/telemetry/deep_learning_container.py /usr/local/bin/deep_learning_container.py
COPY ./scripts/docker/telemetry/bash_telemetry.sh.template /tmp/bash_telemetry.sh.template
ARG CACHE_REFRESH=0
COPY ./scripts/docker/common/install_efa.sh install_efa.sh
COPY ./scripts/docker/common/start_cuda_compat.sh /usr/local/bin/start_cuda_compat.sh

ARG FRAMEWORK
ARG FRAMEWORK_VERSION
ARG CONTAINER_TYPE
RUN chmod +x /usr/local/bin/deep_learning_container.py \
  && sed -e "s/{{FRAMEWORK}}/${FRAMEWORK}/g" \
    -e "s/{{FRAMEWORK_VERSION}}/${FRAMEWORK_VERSION}/g" \
    -e "s/{{CONTAINER_TYPE}}/${CONTAINER_TYPE}/g" \
    /tmp/bash_telemetry.sh.template >/usr/local/bin/bash_telemetry.sh \
  && chmod +x /usr/local/bin/bash_telemetry.sh \
  && chmod +x /usr/local/bin/start_cuda_compat.sh \
  && rm /tmp/bash_telemetry.sh.template

# Install EFA and remove vulnerable nvjpeg
# =========================================
RUN bash install_efa.sh ${EFA_VERSION} \
  && rm install_efa.sh \
  && mkdir -p /tmp/nvjpeg \
  && cd /tmp/nvjpeg \
  # latest cu12 libnvjpeg available is cu124
  && wget https://developer.download.nvidia.com/compute/cuda/redist/libnvjpeg/linux-x86_64/libnvjpeg-linux-x86_64-12.4.0.76-archive.tar.xz \
  && tar -xvf libnvjpeg-linux-x86_64-12.4.0.76-archive.tar.xz \
  && rm -rf /usr/local/cuda/targets/x86_64-linux/lib/libnvjpeg* \
  && rm -rf /usr/local/cuda/targets/x86_64-linux/include/nvjpeg.h \
  && cp libnvjpeg-linux-x86_64-12.4.0.76-archive/lib/libnvjpeg* /usr/local/cuda/targets/x86_64-linux/lib/ \
  && cp libnvjpeg-linux-x86_64-12.4.0.76-archive/include/* /usr/local/cuda/targets/x86_64-linux/include/ \
  && rm -rf /tmp/nvjpeg \
  # create symlink for python
  && rm -rf /usr/bin/python \
  && ln -s /usr/bin/python3 /usr/bin/python \
  # remove nvdisasm (cuobjdump is kept — required by deep_gemm JIT at runtime)
  && rm -rf /usr/local/cuda/bin/nvdisasm*

# Remove all Rust build-time artifacts to patch CVEs
# sglang-radix-tree target/ and Cargo.lock are leftover build output (zip crate
# reached only through tch -> torch-sys build scripts); the compiled extension
# already lives in python/sglang/srt/mem_cache/rust_tree_core/ and is a separate copy
RUN rm -rf \
  /root/.cargo/ \
  /root/.rustup/ \
  /sgl-workspace/sglang/sgl-model-gateway/bindings/python/target/ \
  /sgl-workspace/sglang/sgl-model-gateway/bindings/python/Cargo.lock \
  /sgl-workspace/sglang/sgl-model-gateway/Cargo.lock \
  /sgl-workspace/sglang/sgl-model-gateway/bindings/golang/ \
  /sgl-workspace/sglang/rust/sglang-grpc/Cargo.lock \
  /sgl-workspace/sglang/rust/Cargo.lock \
  /sgl-workspace/sglang/rust/sglang-radix-tree/target/ \
  /sgl-workspace/sglang/rust/sglang-radix-tree/Cargo.lock \
  /sgl-workspace/sglang/experimental/sgl-router/Cargo.lock \
  /sgl-workspace/sglang/sgl-router/Cargo.lock \
  && sed -i '/\.cargo\/env/d' /root/.bashrc /root/.profile 2>/dev/null || true

# Remove stray benchmarks/samples dirs from the PyNvVideoCodec wheel; their requirements.txt pins torch==2.9.1 and trips CVE-2026-24747 (installed torch is 2.15.0)
RUN rm -rf /opt/sglang/lib/python*/site-packages/benchmarks \
  /opt/sglang/lib/python*/site-packages/samples

# Remove oh-my-zsh to avoid false positive in credentials scan
# (plugins/dotenv/README.md contains example private key headers)
RUN rm -rf /root/.oh-my-zsh

# Run OSS compliance script
# ==========================
RUN echo 'source /usr/local/bin/bash_telemetry.sh' >> /etc/bash.bashrc \
  # OSS compliance - use Python zipfile instead of unzip
  && HOME_DIR=/root \
  && curl -o ${HOME_DIR}/oss_compliance.zip https://aws-dlinfra-utilities.s3.amazonaws.com/oss_compliance.zip \
  && python3 -c "import zipfile, os; zipfile.ZipFile('/root/oss_compliance.zip').extractall('/root/'); os.remove('/root/oss_compliance.zip')" \
  && cp ${HOME_DIR}/oss_compliance/test/testOSSCompliance /usr/local/bin/testOSSCompliance \
  && chmod +x /usr/local/bin/testOSSCompliance \
  && chmod +x ${HOME_DIR}/oss_compliance/generate_oss_compliance.sh \
  && ${HOME_DIR}/oss_compliance/generate_oss_compliance.sh ${HOME_DIR} ${PYTHON} \
  # clean
  && rm -rf ${HOME_DIR}/oss_compliance* \
  && rm -rf /tmp/tmp* \
  && rm -rf /tmp/uv* \
  && rm -rf /var/lib/apt/lists/* \
  && rm -rf /root/.cache | true

# =======================================================
# ====================== sagemaker ======================
# =======================================================

FROM base AS sglang-sagemaker

ARG CACHE_REFRESH=0
RUN dpkg -l | grep -E "cuda|nvidia|libnv" | awk '{print $2}' | xargs apt-mark hold \
  && apt-get update \
  && apt-get upgrade -y \
  && apt-get clean

RUN rm -rf /tmp/*

COPY ./scripts/docker/sglang/sagemaker_entrypoint.sh /usr/bin/serve
RUN chmod +x /usr/bin/serve

ENTRYPOINT ["/usr/bin/serve"]

# =======================================================
# ====================== EC2 ============================
# =======================================================

FROM base AS sglang-ec2

ARG CACHE_REFRESH=0
RUN dpkg -l | grep -E "cuda|nvidia|libnv" | awk '{print $2}' | xargs apt-mark hold \
  && apt-get update \
  && apt-get upgrade -y \
  && apt-get clean

RUN rm -rf /tmp/*

COPY ./scripts/docker/sglang/dockerd_entrypoint.sh /usr/bin/serve
RUN chmod +x /usr/bin/serve

ENTRYPOINT ["/usr/bin/serve"]