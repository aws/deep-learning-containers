# OpenFold3 on DLC base image (AL2023 + CUDA 13.0), SageMaker async inference.
#
# Multi-stage build:
#   builder  — install conda env + OpenFold3 + model weights
#   runtime  — DLC devel base (kept: Triton/CUTLASS JIT compiles at warmup)

ARG BASE_IMAGE=public.ecr.aws/deep-learning-containers/base:devel-cu130-amzn2023

# =============================================================================
# builder
# =============================================================================
FROM ${BASE_IMAGE} AS builder

ARG MINIFORGE_VERSION=25.11.0-1
ARG OPENFOLD3_REF=0.4.1
ARG CHECKPOINT=of3-p2-155k.pt

# Build dependencies
RUN dnf install -y \
  wget \
  curl \
  git \
  gcc gcc-c++ make \
  && dnf clean all

# Miniforge (conda)
RUN wget -q -P /tmp \
  "https://github.com/conda-forge/miniforge/releases/download/${MINIFORGE_VERSION}/Miniforge3-Linux-x86_64.sh" \
  && bash /tmp/Miniforge3-Linux-x86_64.sh -b -p /opt/conda \
  && rm /tmp/Miniforge3-Linux-x86_64.sh
ENV PATH=/opt/conda/bin:$PATH

# Clone OpenFold3 at a pinned ref (not HEAD)
WORKDIR /opt
RUN git clone --depth 1 --branch "${OPENFOLD3_REF}" https://github.com/aqlaboratory/openfold-3.git

# Install conda environment from upstream lock file
WORKDIR /opt/openfold-3
RUN mamba install -n base -c conda-forge conda-lock --yes \
  && conda-lock install --name openfold3 environments/production-linux-64.lock \
  && mamba clean --all --yes \
  && conda clean --all --yes

ENV PATH=/opt/conda/envs/openfold3/bin:$PATH \
  CONDA_PREFIX=/opt/conda/envs/openfold3 \
  CONDA_DEFAULT_ENV=openfold3

# Third party dependencies (CUTLASS for the DeepSpeed Evoformer attention kernel)
RUN /opt/openfold-3/scripts/install_third_party_dependencies.sh

COPY ./scripts/docker/openfold3/harden_tar_extraction.py /tmp/harden_tar_extraction.py
RUN python /tmp/harden_tar_extraction.py \
  /opt/openfold-3/openfold3/core/data/tools/colabfold_msa_server.py \
  && rm /tmp/harden_tar_extraction.py

# Install openfold3
RUN pip install --no-deps --editable .

# Download model weights from the public bucket over anonymous HTTPS (curl, like
# the other DLCs) — avoids pulling in awscli/botocore, which would pin urllib3<2.7
# and conflict with the CVE remediation below.
ENV OPENFOLD_CACHE=/root/.openfold3
RUN mkdir -p /root/.openfold3 \
  && curl -fSL "https://openfold3-data.s3.amazonaws.com/openfold3-parameters/${CHECKPOINT}" \
    -o "/root/.openfold3/${CHECKPOINT}"

# Serving dependencies
RUN pip install flask gunicorn

# CVE remediation (run last so nothing reinstalls/downgrades the patched
# versions): upgrade the vulnerable conda native libs in place (openssl stays on
# 3.x, the ABI the locked env was built against), upgrade vulnerable pure-Python
# utility libs in BOTH the base and openfold3 envs, then drop the conda records
# the pip upgrades superseded and purge the conda package cache — both keep the
# old versions' METADATA that the ECR scanner flags. torch is upstream-pinned in
# OpenFold3's conda lock and is tracked via the ECR scan allowlist instead.
COPY ./scripts/docker/openfold3/prune_stale_conda_meta.py /tmp/prune_stale_conda_meta.py
RUN mamba install -n base -c conda-forge --yes \
    "openssl>=3.6.5,<4" "libcurl>=8.23.0" "brotli-python>=1.2.1" \
  && mamba install -n openfold3 -c conda-forge --yes \
    "openssl>=3.6.5,<4" "brotli>=1.2.1" "brotli-python>=1.2.1" "biopython>=1.87" \
  && for PIP in /opt/conda/bin/pip /opt/conda/envs/openfold3/bin/pip; do \
    "$PIP" install --upgrade \
      "GitPython>=3.2.1" "urllib3>=2.8.0" "pillow>=13.0.0" \
      "dulwich>=1.2.5" "msgpack>=1.2.1" "click>=8.3.3" \
      "virtualenv>=21.7.13" "certifi>=2026.10.18" "filelock>=4.2.1" \
      "h2>=4.4.1" "hpack>=4.2.0" "idna>=3.15" "requests>=2.33.0" \
      "pip>=26.2" "setuptools>=83.0.0" "wheel>=0.46.2"; \
  done \
  && /opt/conda/envs/openfold3/bin/pip install --upgrade --no-deps \
    "pytorch-lightning>=2.6.6" "fsspec>=2026.6.0" \
  && /opt/conda/envs/openfold3/bin/python /tmp/prune_stale_conda_meta.py \
    /opt/conda /opt/conda/envs/openfold3 \
  && rm -f /tmp/prune_stale_conda_meta.py \
  && rm -rf /opt/conda/pkgs/* \
  && /opt/conda/bin/conda clean --all --yes

# =============================================================================
# runtime (SageMaker)
# =============================================================================
FROM ${BASE_IMAGE} AS openfold3-sagemaker

ARG DLC_MAJOR_VERSION=1
ARG DLC_MINOR_VERSION=0

LABEL maintainer="Amazon AI"
LABEL dlc_major_version="${DLC_MAJOR_VERSION}"
LABEL dlc_minor_version="${DLC_MINOR_VERSION}"

# libgomp for OpenMP (may already be in base)
RUN dnf install -y --allowerasing libgomp && dnf clean all

ARG CACHE_REFRESH=0
RUN echo "cache refresh: ${CACHE_REFRESH}" \
  && dnf upgrade -y --security --releasever latest \
  && dnf clean all

COPY --from=builder /opt/conda /opt/conda
COPY --from=builder /opt/openfold-3 /opt/openfold-3
COPY --from=builder /root/.openfold3 /root/.openfold3

ENV PATH=/opt/conda/envs/openfold3/bin:/opt/conda/bin:$PATH \
  CONDA_PREFIX=/opt/conda/envs/openfold3 \
  CONDA_DEFAULT_ENV=openfold3 \
  OPENFOLD_CACHE=/root/.openfold3 \
  CUTLASS_PATH=/opt/openfold-3/cutlass

# CUDA forward-compat shim (shared with other DLCs)
COPY ./scripts/docker/common/start_cuda_compat.sh /usr/local/bin/start_cuda_compat.sh
RUN chmod +x /usr/local/bin/start_cuda_compat.sh

# Serving code + entrypoint
COPY ./scripts/docker/openfold3/sagemaker_handler.py /opt/ml/code/sagemaker_handler.py
COPY ./scripts/docker/openfold3/sagemaker_serve.py /opt/ml/code/sagemaker_serve.py
COPY ./scripts/docker/openfold3/sagemaker_entrypoint.sh /usr/bin/serve
RUN chmod +x /usr/bin/serve

WORKDIR /opt/ml/code
ENV SAGEMAKER_PROGRAM=sagemaker_handler.py

ENTRYPOINT ["/usr/bin/serve"]