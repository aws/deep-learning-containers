# NVIDIA Dynamo DLC

`Dockerfile.amzn2023` builds the [NVIDIA Dynamo](https://github.com/ai-dynamo/dynamo) runtime with one
inference backend, with or without EFA. Image configs: `.github/config/image/dynamo/`.

| Path                       | What                                                                                                |
| -------------------------- | --------------------------------------------------------------------------------------------------- |
| `Dockerfile.amzn2023`      | Shared base and EFA stages, Dynamo built from source, one target per backend (vllm, sglang, trtllm) |
| `<backend>/pyproject.toml` | The backend's Python environment: `ai-dynamo[<backend>]==<version>`, index and exclusions           |
| `<backend>/uv.lock`        | Every package pinned; the image installs it with `uv sync --frozen`                                 |

## How dependencies are controlled

Each Dynamo release pins the exact backend version it supports (for example `ai-dynamo[sglang]==1.7.1`
requires `sglang[diffusion]==0.5.23` and `nixl[cu13]==1.5.0`). uv resolves that into `uv.lock`, so the image gets
one consistent, reproducible environment:

- torch, torchvision and torchaudio come from the PyTorch CUDA 13.0 index (`tool.uv.sources`).
- `exclude-dependencies` drops what the image doesn't need (AISimulate: `aisim`; the CUDA 12 libraries that the `nixl` /
  `nvidia-cutlass-dsl` meta-packages always pull in).
- `override-dependencies` replaces an upstream pin only for a security or EFA-correctness fix, or when the pinned version
  isn't published, with the reason next to it (SGLang: `pillow>=13.0.0` over moviepy's `pillow<12`; TensorRT-LLM:
  `fastapi>=0.163.2` over its `fastapi<0.140`, and `1.4.0rc2.post1` for the `1.4.0rc2` wheel NVIDIA's index doesn't have).
- `ai-dynamo`, `ai-dynamo-runtime` and `gpu-memory-service` are built from source at
  `build.dynamo_ref` and installed over the locked versions. The build fails if their version
  differs from the lock, and `uv pip check` must pass apart from the declared exclusions and
  overrides (`scripts/docker/dynamo/check_environment.py`).
- CI (`dynamo.pr.yml`) runs `uv lock --check`, and `test/dynamo/test_image.py` checks that the image
  matches the lock exactly.

## Backend notes

- **TensorRT-LLM** (`trtllm`): the wheel comes from NVIDIA's index (`pypi.nvidia.com`; PyPI only has a placeholder
  sdist). It bundles UCX and NIXL (`tensorrt_llm/libs/nixl`, without a LIBFABRIC plugin), so the EFA flavor builds
  that plugin for the bundled NIXL version (`build.bundled_nixl_version`, from TensorRT-LLM's
  `docker/common/install_nixl.sh`). It imports `mpi4py`: the EFA flavor uses the EFA installer's Open MPI, the
  non-EFA flavor installs AL2023's. Over EFA, set `cache_transceiver_config.backend: NIXL` and
  `TRTLLM_NIXL_KVCACHE_BACKEND=LIBFABRIC`. x86_64 only (the aarch64 wheel needs glibc 2.39).
- **NIXL on EFA:** the EFA flavor of every backend rebuilds NIXL's LIBFABRIC plugin from source at the backend's NIXL
  version, against the EFA installer's libfabric (`scripts/docker/dynamo/nixl/`; the build fails if those headers lack the
  option below). Before NIXL 1.5.2, the nixl-cuXX wheels' own plugins are built against older libfabric headers, which
  compiles out disabling EFA's unsolicited write receive (remote writes can be lost); 1.5.2's wheel plugin is fixed,
  and the rebuild is kept for all EFA images so they take one tested path. SGLang overrides Dynamo's
  `nixl[cu13]==1.5.0` with 1.5.2 for the 1.5.0 endpoint-lock race. TensorRT-LLM's bundled 1.5.0 can't be overridden, so its
  plugin is built with that fix and the null CUDA context fix (KV cache manager V2's memory) as patches
  (`scripts/docker/dynamo/nixl/patches/1.5.0/`).
- **ModelExpress** client (vLLM, SGLang), as in NVIDIA's NGC Dynamo images.
- **KVBM** is not included for any backend (deprecated upstream; its wheel pins a NIXL that conflicts with the locks).

## Build locally

```bash
docker build -f docker/dynamo/Dockerfile.amzn2023 --target vllm \
  --build-arg BACKEND=vllm --build-arg EFA_FLAVOR=efa \
  --build-arg DYNAMO_REF=<commit> -t dynamo-vllm .
```

The target and `BACKEND` must match. CI passes every `build:` key of the config as a build arg.

## Update Dynamo (or a backend's dependencies)

1. Set the new `ai-dynamo[<backend>]==<version>` in each `<backend>/pyproject.toml`.
1. Re-lock: `uv lock --directory docker/dynamo/<backend>` (uv >= 0.13, same version as
   `UV_VERSION` in the Dockerfile). To refresh other packages within their constraints, use
   `uv lock --upgrade` (or `--upgrade-package <name>`).
1. In each config, update `metadata.framework_version` (Dynamo), `metadata.backend_version` (from the
   lock), `metadata.prod_image` and `build.dynamo_ref` (the release's commit).
1. Recheck each `override-dependencies` entry (drop it once upstream allows the fixed version) and
   the image-scan allowlist `test/security/data/ecr_scan_allowlist/dynamo/dynamo-<version>.json`
   (CVEs that a backend's exact pins block; start a new file for the new version).
1. If any backend's NIXL version changes (TensorRT-LLM: its bundled version), add the version's `v<version>` tag
   commit to `scripts/docker/dynamo/nixl/COMMITS`; the EFA build fails without it.
1. If the release moves NIXL to a version that needs a LIBFABRIC fix, add
   `scripts/docker/dynamo/nixl/patches/<nixl-version>/`; drop it once a NIXL release includes the fix. Name each
   patch `<n>-<topic>-nixl-<PR>.patch` after the upstream PR: the build links it in the image's modification notice
   (OSS attribution files).
1. A new Python package whose wheel ships no license file is left out of `/root/PYTHON_PACKAGES_LICENSES`:
   add it to `scripts/docker/dynamo/add_python_licenses.sh`.

## Add a backend

Add `<backend>/pyproject.toml` (copy an existing one and change the extra), lock it, add a
`FROM dynamo AS <backend>` target, and add configs.
