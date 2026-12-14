# Declare the argument as default to use as input
# base image: https://hub.docker.com/r/vllm/vllm-openai/tags
ARG BASE_IMAGE=vllm/vllm-openai:v0.35.0

# Use input argument as base image
FROM $BASE_IMAGE AS base

# ====================== common =========================================
ARG PYTHON="python3"
LABEL maintainer="Amazon AI"
ARG EFA_VERSION="latest"
LABEL dlc_major_version="1"
ENV DEBIAN_FRONTEND=noninteractive \
  LANG=C.UTF-8 \
  LC_ALL=C.UTF-8 \
  DLC_CONTAINER_TYPE=general \
  # Python won't try to write .pyc or .pyo files on the import of source modules
  # Force stdin, stdout and stderr to be totally unbuffered. Good for logging
  PYTHONDONTWRITEBYTECODE=1 \
  PYTHONUNBUFFERED=1 \
  PYTHONIOENCODING=UTF-8 \
  TRITON_ALLOW_NON_CONSTEXPR_GLOBALS=1 \
  LD_LIBRARY_PATH="/opt/amazon/ofi-nccl/lib:/opt/amazon/openmpi/lib:/opt/amazon/efa/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH}" \
  PATH="/opt/amazon/openmpi/bin:/opt/amazon/efa/bin:/usr/local/cuda/bin:${PATH}"

WORKDIR /

# Install DLC dependencies
# ===============
RUN uv pip install --system \
  botocore \
  packaging \
  && uv cache clean

# patch CVEs and sauron
RUN uv pip install --system \
  "cbor2>=5.9.0" \
  "pillow>=12.1.1" \
  "xgrammar>=0.1.32" \
  "PyJWT>=2.12.0" \
  "model-hosting-container-standards>=0.1.16,<1.0.0" \
  "pyasn1>=0.6.3" \
  "certifi>=2026.10.18" \
  "uv>=0.13.4" \
  "dnspython>=2.9.2" \
  "urllib3>=2.8.0" \
  && uv cache clean

# Audio deps for voxtral / ASR serving (mistral_common is an optional import in vLLM 0.24.0)
RUN uv pip install --system \
  av scipy soundfile "mistral_common[audio]" \
  && uv cache clean

COPY ./scripts/docker/telemetry/deep_learning_container.py /usr/local/bin/deep_learning_container.py
COPY ./scripts/docker/telemetry/bash_telemetry.sh.template /tmp/bash_telemetry.sh.template
COPY ./scripts/docker/common/setup_oss_compliance.sh setup_oss_compliance.sh

ARG FRAMEWORK
ARG FRAMEWORK_VERSION
ARG CONTAINER_TYPE
RUN chmod +x /usr/local/bin/deep_learning_container.py \
  && sed -e "s/{{FRAMEWORK}}/${FRAMEWORK}/g" \
    -e "s/{{FRAMEWORK_VERSION}}/${FRAMEWORK_VERSION}/g" \
    -e "s/{{CONTAINER_TYPE}}/${CONTAINER_TYPE}/g" \
    /tmp/bash_telemetry.sh.template >/usr/local/bin/bash_telemetry.sh \
  && chmod +x /usr/local/bin/bash_telemetry.sh \
  && rm /tmp/bash_telemetry.sh.template \
  && echo 'source /usr/local/bin/bash_telemetry.sh' >>/etc/bash.bashrc \
  && bash setup_oss_compliance.sh ${PYTHON} && rm setup_oss_compliance.sh \
  && ln -sf $(which python3) /usr/local/bin/python \
  # clean up
  && rm -rf ${HOME_DIR}/oss_compliance* \
  && rm -rf /tmp/tmp* \
  && rm -rf /tmp/uv* \
  && rm -rf /var/lib/apt/lists/* \
  && rm -rf /root/.cache | true

ARG CACHE_REFRESH=0
COPY ./scripts/docker/common/install_efa.sh install_efa.sh
# vllm-openai >= 0.34.0 runs a pinned EFA installer with --build-ngc, which installs the
# reduced libnccl-ofi-ngc-* plugin package (no libnccl-net.so, so NCCL silently falls back
# to sockets). Our installer prefix-matches it as libnccl-ofi and skips the full package,
# and a newer libnccl-ofi would collide with its files. Purge it so our EFA_VERSION always
# installs the full plugin. libfabric shares package names and upgrades normally.
RUN ngc_pkgs=$(dpkg-query -W -f='${db:Status-Abbrev} ${Package}\n' 'libnccl-ofi-ngc*' 2>/dev/null | awk '$1 == "ii" {print $2}') \
  && if [ -n "${ngc_pkgs}" ]; then echo "Purging upstream NGC plugin: ${ngc_pkgs}" && dpkg --purge ${ngc_pkgs}; fi \
  && bash install_efa.sh ${EFA_VERSION} \
  && rm install_efa.sh \
  && dpkg-query -W libnccl-ofi libfabric1-aws \
  && test -e /opt/amazon/ofi-nccl/lib/libnccl-net.so \
  && mkdir -p /tmp/nvjpeg \
  && cd /tmp/nvjpeg \
  && curl -O https://developer.download.nvidia.com/compute/cuda/redist/libnvjpeg/linux-x86_64/libnvjpeg-linux-x86_64-12.4.0.76-archive.tar.xz \
  && tar -xvf libnvjpeg-linux-x86_64-12.4.0.76-archive.tar.xz \
  && rm -rf /usr/local/cuda/targets/x86_64-linux/lib/libnvjpeg* \
  && rm -rf /usr/local/cuda/targets/x86_64-linux/include/nvjpeg.h \
  && cp libnvjpeg-linux-x86_64-12.4.0.76-archive/lib/libnvjpeg* /usr/local/cuda/targets/x86_64-linux/lib/ \
  && cp libnvjpeg-linux-x86_64-12.4.0.76-archive/include/* /usr/local/cuda/targets/x86_64-linux/include/ \
  && rm -rf /tmp/nvjpeg \
  # remove nvdisasm (cuobjdump is kept — required by deep_gemm JIT at runtime)
  && rm -rf /usr/local/cuda/bin/nvdisasm*

# ====================== ec2 =========================================
FROM base AS vllm-ec2

ARG CACHE_REFRESH=0
RUN dpkg -l | grep -E "cuda|nvidia|libnv" | awk '{print $2}' | xargs apt-mark hold \
  && apt-get update \
  && apt-get upgrade -y \
  && apt-get clean \
  && rm -rf /tmp/* \
  # Ubuntu python3.x updates restore the PEP 668 marker, which blocks installing extra
  # packages. Everything we ship lives in /usr/local, which apt doesn't manage.
  && rm -f /usr/lib/python3*/EXTERNALLY-MANAGED

COPY ./scripts/docker/vllm/dockerd_entrypoint.sh /usr/local/bin/dockerd_entrypoint.sh
RUN chmod +x /usr/local/bin/dockerd_entrypoint.sh

ENTRYPOINT ["/usr/local/bin/dockerd_entrypoint.sh"]

# ====================== sagemaker =========================================
FROM base AS vllm-sagemaker

ARG CACHE_REFRESH=0
RUN dpkg -l | grep -E "cuda|nvidia|libnv" | awk '{print $2}' | xargs apt-mark hold \
  && apt-get update \
  && apt-get upgrade -y \
  && apt-get clean \
  && rm -rf /tmp/* \
  # Ubuntu python3.x updates restore the PEP 668 marker, which blocks installing extra
  # packages. Everything we ship lives in /usr/local, which apt doesn't manage.
  && rm -f /usr/lib/python3*/EXTERNALLY-MANAGED

COPY ./scripts/docker/vllm/sagemaker_entrypoint.sh /usr/local/bin/sagemaker_entrypoint.sh
COPY ./scripts/docker/vllm/sagemaker_args.py /usr/local/bin/sagemaker_args.py
RUN chmod +x /usr/local/bin/sagemaker_entrypoint.sh

ENTRYPOINT ["/usr/local/bin/sagemaker_entrypoint.sh"]