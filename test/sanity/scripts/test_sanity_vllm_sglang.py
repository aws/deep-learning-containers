#!/usr/bin/env python3
"""
GPU-free sanity tests for vLLM and SGLang DLC images.

Run inside the container:
    docker run --rm --entrypoint python3 <image> /workdir/test/sanity/scripts/test_sanity_vllm_sglang.py

With version consistency checks (env vars from image config):
    docker exec -e EXPECTED_FRAMEWORK_VERSION=0.22.1rc0 \
                -e EXPECTED_PYTHON_VERSION=3.12 \
                -e EXPECTED_CUDA_VERSION=13.0.2 \
                <container> python3 /workdir/test/sanity/scripts/test_sanity_vllm_sglang.py

Test categories:
    1. TestCudaJitDependencies  - CUDA binaries required by JIT libraries
    2. TestEntrypointArgHandling - SageMaker entrypoint env var → CLI arg translation
    3. TestPackageVersionConsistency - Declared versions vs installed versions
    4. TestEntrypointContract - Entrypoint exists, is executable, invokes correct server

Framework-aware: tests auto-detect whether the image is vLLM or SGLang based on the
entrypoint content (SM_VLLM_ vs SM_SGLANG_ prefix). Tests that don't apply to a given
image flavor (e.g. SageMaker entrypoint tests on an EC2 image) are skipped automatically.
"""

import json
import os
import re
import subprocess
import sys
import unittest


class TestCudaJitDependencies(unittest.TestCase):
    """Category 1: Verify CUDA binaries required by JIT-compiling libraries exist."""

    def setUp(self):
        # CUDA JIT toolchain + GPU-only libs (flashinfer/triton); GPU-only, gated by declared CUDA version.
        if not os.environ.get("EXPECTED_CUDA_VERSION", ""):
            self.skipTest("no CUDA version declared (CPU image)")

    # Map of binary -> list of libraries that need it
    REQUIRED_CUDA_BINARIES = {
        "nvcc": ["deep_gemm JIT", "flashinfer JIT"],
        "ptxas": ["deep_gemm JIT", "vllm custom ops", "torch inductor"],
        "cuobjdump": ["deep_gemm JIT (SASS extraction for shared memory analysis)"],
        "fatbinary": ["nvcc toolchain"],
        "nvlink": ["nvcc toolchain"],
    }

    def _find_cuda_home(self):
        """Find CUDA home the same way deep_gemm does."""
        cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
        if cuda_home:
            return cuda_home
        # Check common locations
        for path in ["/usr/local/cuda", "/usr/local/cuda-12"]:
            if os.path.isdir(path):
                return path
        self.fail("Cannot find CUDA_HOME")

    def test_cuda_binaries_present(self):
        """All CUDA binaries needed by JIT libraries must exist in the image."""
        cuda_home = self._find_cuda_home()
        bin_dir = os.path.join(cuda_home, "bin")
        missing = {}
        for binary, consumers in self.REQUIRED_CUDA_BINARIES.items():
            if not os.path.isfile(os.path.join(bin_dir, binary)):
                missing[binary] = consumers
        if missing:
            lines = [f"Missing CUDA binaries in {bin_dir}:"]
            for binary, consumers in missing.items():
                lines.append(f"  - {binary} (needed by: {', '.join(consumers)})")
            self.fail("\n".join(lines))

    def test_nvcc_runs(self):
        """nvcc must be executable and return a version string."""
        cuda_home = self._find_cuda_home()
        nvcc = os.path.join(cuda_home, "bin", "nvcc")
        result = subprocess.run([nvcc, "--version"], capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 0, f"nvcc failed: {result.stderr}")
        self.assertIn("release", result.stdout.lower())

    def test_deep_gemm_imports(self):
        """deep_gemm must import without error."""
        try:
            # Upstream now vendors DeepGEMM under vllm.third_party in the vLLM wheel
            # (see cmake/external_projects/deepgemm.cmake). Fall back to top-level
            # import for older builds that installed it as a separate wheel.
            try:
                from vllm.third_party import deep_gemm  # noqa: F811
            except ImportError:
                import deep_gemm  # noqa: F811
        except ImportError as e:
            if "libcuda" in str(e):
                self.skipTest("libcuda not available (no GPU in test environment)")
            raise
        self.assertTrue(hasattr(deep_gemm, "__version__"))

    def test_flashinfer_imports(self):
        """flashinfer must import without error."""
        import flashinfer  # noqa: F811

        self.assertTrue(hasattr(flashinfer, "__version__"))

    def test_triton_imports(self):
        """triton must import without error."""
        import triton  # noqa: F811

        self.assertTrue(hasattr(triton, "__version__"))

    def test_deep_ep_v2_available(self):
        """DeepEP v2 present (deep_ep wheel is v2.x + runtime NCCL >= 2.30.4) on amzn2023.

        Runs on both vLLM and SGLang amzn2023 images. GPU-free: asserts the v2 wheel +
        NCCL floor, NOT the ElasticBuffer v2 API (that needs `import deep_ep` = a GPU) —
        real v2 validation is the gated internode test_ep.py. The NCCL floor is read the
        way each framework supports: vLLM uses its own runtime probe of the loaded libnccl;
        SGLang (no `vllm` package) reads the nvidia-nccl wheel's libnccl.so.2 via ctypes.
        """
        import importlib.util

        try:
            with open("/etc/os-release") as f:
                os_release = f.read().lower()
        except OSError:
            self.skipTest("cannot read /etc/os-release")
        if "amzn" not in os_release:
            self.skipTest("DeepEP v2 ships only on amzn2023 images")

        self.assertIsNotNone(
            importlib.util.find_spec("deep_ep"), "deep_ep (DeepEP v2) wheel not installed"
        )
        # Assert it's the v2 fork (major >= 2), not upstream v1 — the fork ships __version__ 2.x.
        from importlib.metadata import version as pkg_version

        deep_ep_major = int(pkg_version("deep_ep").split(".")[0])
        self.assertGreaterEqual(
            deep_ep_major, 2, f"deep_ep {pkg_version('deep_ep')} is not v2 (upstream v1?)"
        )

        # NCCL floor >= 2.30.4 (23004), read per framework.
        if importlib.util.find_spec("vllm") is not None:
            # vLLM: its own probe of the actually-loaded libnccl (avoids wheel-metadata ambiguity).
            from vllm.utils.import_utils import _get_runtime_nccl_version

            nccl = _get_runtime_nccl_version()
            self.assertIsNotNone(nccl, "could not read runtime NCCL version")
            self.assertGreaterEqual(
                nccl, 23004, f"runtime NCCL {nccl} < 2.30.4; deepep_v2 won't load"
            )
        else:
            # SGLang: no `vllm` package; read the nvidia-nccl wheel's libnccl.so.2 via ctypes.
            import ctypes

            nccl_spec = importlib.util.find_spec("nvidia.nccl")
            self.assertIsNotNone(nccl_spec, "nvidia-nccl wheel is not installed")
            if nccl_spec.submodule_search_locations:
                nccl_root = list(nccl_spec.submodule_search_locations)[0]
            else:
                nccl_root = os.path.dirname(nccl_spec.origin)
            libnccl = os.path.join(nccl_root, "lib", "libnccl.so.2")
            self.assertTrue(os.path.isfile(libnccl), f"{libnccl} not found")

            lib = ctypes.CDLL(libnccl)
            nccl_version = ctypes.c_int()
            self.assertEqual(
                lib.ncclGetVersion(ctypes.byref(nccl_version)), 0, "ncclGetVersion failed"
            )
            self.assertGreaterEqual(
                nccl_version.value,
                23004,
                f"runtime NCCL {nccl_version.value} < 23004 (2.30.4)",
            )


class TestEntrypointArgHandling(unittest.TestCase):
    """Category 2: Verify sagemaker_entrypoint.sh handles env vars correctly."""

    SAGEMAKER_ENTRYPOINT = None  # auto-detected in setUp

    ENTRYPOINT_CANDIDATES = [
        "/usr/local/bin/sagemaker_entrypoint.sh",
        "/usr/bin/serve",
    ]

    MODEL_DIR = "/opt/ml/model"

    def setUp(self):
        # Find the sagemaker entrypoint
        for path in self.ENTRYPOINT_CANDIDATES:
            if os.path.isfile(path):
                with open(path) as f:
                    content = f.read()
                if "SM_VLLM_" in content or "SM_SGLANG_" in content:
                    self.SAGEMAKER_ENTRYPOINT = path
                    break
        if not self.SAGEMAKER_ENTRYPOINT:
            self.skipTest("No SageMaker entrypoint found")
        with open(self.SAGEMAKER_ENTRYPOINT) as f:
            content = f.read()
        self.content = content
        # Detect framework from entrypoint content
        if "SM_SGLANG_" in content:
            self.prefix = "SM_SGLANG_"
            self.model_key = "SM_SGLANG_MODEL_PATH"
            self.model_flag = "--model-path"
        else:
            self.prefix = "SM_VLLM_"
            self.model_key = "SM_VLLM_MODEL"
            self.model_flag = "--model"

    def _get_args(self, env_vars):
        """Run entrypoint in dry-run mode and capture the generated args."""
        with open(self.SAGEMAKER_ENTRYPOINT) as f:
            script = f.read()
        # \s* matters: an entrypoint may guard the exec inside an if-block (the
        # huggingface-vllm one prefers standard-supervisor when present), and an
        # unreplaced exec launches the real server instead of dry-running.
        script = re.sub(
            r"^\s*exec\s+(standard-supervisor\s+)?python3\s+.*$",
            'echo "__ARGS__${ARGS[@]}__END__"',
            script,
            flags=re.MULTILINE,
        )
        # Also suppress start_cuda_compat.sh if present, sourced or executed: it
        # shells out to nvidia-smi, which is slow on a GPU-less sanity runner.
        script = re.sub(
            r"^\s*(bash|source|\.)\s+\S*start_cuda_compat\.sh.*$",
            "true",
            script,
            flags=re.MULTILINE,
        )

        env = {k: v for k, v in os.environ.items()}
        # Clear any existing SM_VLLM_ / SM_SGLANG_ vars
        for k in list(env.keys()):
            if k.startswith("SM_VLLM_") or k.startswith("SM_SGLANG_"):
                del env[k]
        env.update(env_vars)

        result = subprocess.run(
            ["bash", "-c", script],
            capture_output=True,
            text=True,
            env=env,
            timeout=10,
        )
        stdout = result.stdout + result.stderr
        match = re.search(r"__ARGS__(.+?)__END__", stdout)
        if not match:
            self.fail(f"Could not capture args. stdout={result.stdout} stderr={result.stderr}")
        return match.group(1).split()

    def _model_env(self, val="x"):
        """Return env dict with model set to avoid unrelated warnings."""
        return {self.model_key: val}

    def _populate_model_dir(self):
        """Put a file in the real model dir, removing it again after the test."""
        try:
            os.makedirs(self.MODEL_DIR, exist_ok=True)
        except OSError as e:
            self.skipTest(f"cannot populate {self.MODEL_DIR}: {e}")
        marker = os.path.join(self.MODEL_DIR, "config.json")
        if os.path.exists(marker):
            return
        with open(marker, "w") as f:
            f.write("{}")
        self.addCleanup(os.remove, marker)

    def test_string_value(self):
        """Model path env var -> --model/--model-path <value>"""
        args = self._get_args({self.model_key: "/some/model/path"})
        self.assertIn(self.model_flag, args)
        idx = args.index(self.model_flag)
        self.assertEqual(args[idx + 1], "/some/model/path")

    def test_numeric_value(self):
        """Numeric env var -> --flag <number>"""
        env = self._model_env()
        env[f"{self.prefix}MAX_MODEL_LEN"] = "4096"
        args = self._get_args(env)
        self.assertIn("--max-model-len", args)
        idx = args.index("--max-model-len")
        self.assertEqual(args[idx + 1], "4096")

    def test_boolean_true_flag(self):
        """SOME_FLAG=true -> --some-flag (no 'true' value appended)"""
        env = self._model_env()
        env[f"{self.prefix}DISABLE_LOG_STATS"] = "true"
        args = self._get_args(env)
        self.assertIn("--disable-log-stats", args)
        idx = args.index("--disable-log-stats")
        if idx + 1 < len(args):
            self.assertNotEqual(
                args[idx + 1], "true", "Boolean flag should not have 'true' as value"
            )

    def test_boolean_True_flag(self):
        """SOME_FLAG=True -> --some-flag (case insensitive)"""
        env = self._model_env()
        env[f"{self.prefix}DISABLE_LOG_STATS"] = "True"
        args = self._get_args(env)
        self.assertIn("--disable-log-stats", args)
        idx = args.index("--disable-log-stats")
        if idx + 1 < len(args):
            self.assertNotEqual(args[idx + 1], "True")

    def test_boolean_false_omitted(self):
        """SOME_FLAG=false -> flag should be omitted entirely"""
        env = self._model_env()
        env[f"{self.prefix}ENABLE_CHUNKED_PREFILL"] = "false"
        args = self._get_args(env)
        self.assertNotIn("--enable-chunked-prefill", args)

    def test_default_port(self):
        """--port 8080 should always be present."""
        args = self._get_args(self._model_env())
        self.assertIn("--port", args)
        idx = args.index("--port")
        self.assertEqual(args[idx + 1], "8080")

    def test_model_autodetect(self):
        """When model env var is unset but /opt/ml/model is populated, auto-detect it."""
        self._populate_model_dir()
        args = self._get_args({})
        self.assertIn(self.model_flag, args)
        idx = args.index(self.model_flag)
        self.assertEqual(args[idx + 1], self.MODEL_DIR)

    def test_json_list_expands_to_one_token_per_element(self):
        """A JSON array value must become one argv token per element.

        Flags declared nargs='+' in vLLM (--lora-modules, --served-model-name, ...) read
        each value as its own argv token; collapsing the array into a single token makes
        them unusable. Only images whose entrypoint delegates to the arg helper do this expansion.
        """
        if "sagemaker_args.py" not in self.content:
            self.skipTest("entrypoint does not expand JSON list values")
        env = self._model_env()
        env[f"{self.prefix}LORA_MODULES"] = (
            '[{"name":"lora-a","path":"/loras/a"},{"name":"lora-b","path":"/loras/b"}]'
        )
        args = self._get_args(env)
        self.assertIn("--lora-modules", args)
        idx = args.index("--lora-modules")
        values = []
        for arg in args[idx + 1 :]:
            if arg.startswith("--"):
                break
            values.append(arg)
        self.assertEqual(len(values), 2, f"--lora-modules should get 2 argv tokens, got {values}")
        self.assertEqual(
            [json.loads(v)["name"] for v in values],
            ["lora-a", "lora-b"],
            f"each token must stay a parseable LoRA object: {values}",
        )

    def test_hf_model_id_fallback(self):
        """When model env var unset and no /opt/ml/model, fall back to HF_MODEL_ID."""
        if self.prefix == "SM_SGLANG_":
            self.skipTest("SGLang defaults to /opt/ml/model, no HF_MODEL_ID fallback needed")
        args = self._get_args({"HF_MODEL_ID": "meta-llama/Llama-3-8B"})
        self.assertIn("--model", args)
        idx = args.index("--model")
        self.assertEqual(args[idx + 1], "meta-llama/Llama-3-8B")


class TestPackageVersionConsistency(unittest.TestCase):
    """Category 3: Verify installed package versions match declared config values.

    Env vars (passed by CI from the image config):
        EXPECTED_FRAMEWORK_VERSION  - e.g. "0.22.1rc0"
        EXPECTED_PYTHON_VERSION     - e.g. "3.12"
        EXPECTED_CUDA_VERSION       - e.g. "13.0.2" (empty for CPU)
    """

    def test_framework_version(self):
        """Installed framework version should match the declared version."""
        expected = os.environ.get("EXPECTED_FRAMEWORK_VERSION", "")
        if not expected:
            self.skipTest("EXPECTED_FRAMEWORK_VERSION not set")
        expected_mm = ".".join(expected.split(".")[:2])
        try:
            import vllm

            actual = vllm.__version__
        except ImportError:
            try:
                import sglang

                actual = sglang.__version__
            except ImportError:
                self.skipTest("Neither vllm nor sglang installed")
        self.assertTrue(
            actual.startswith(expected_mm),
            f"Framework version {actual} doesn't match expected {expected_mm}",
        )

    def test_server_entrypoint_imports(self):
        """vLLM server entrypoint module must import cleanly.

        Startup guard: the vLLM process imports this module under supervisord,
        so anything that throws here crash-loops the container and fails the
        /ping health check. vLLM 0.25.1 defers the torchcodec import to runtime
        (PR vllm-project/vllm#47888), so this no longer catches a missing FFmpeg
        runtime by itself — test_torchcodec_video_backend_loads covers that. It
        still catches any import-time regression (e.g. a future re-eager import).
        """
        try:
            import vllm  # noqa: F401
        except ImportError:
            self.skipTest("vllm not installed (sglang image)")
        result = subprocess.run(
            [sys.executable, "-c", "import vllm.entrypoints.openai.api_server"],
            capture_output=True,
            text=True,
            timeout=300,
        )
        self.assertEqual(
            result.returncode,
            0,
            f"Importing vLLM server entrypoint failed:\n{result.stderr}",
        )

    def test_torchcodec_video_backend_loads(self):
        """torchcodec's video backend must load its FFmpeg-backed native lib.

        Reproduces the report's failing chain: `from torchcodec.decoders import
        VideoDecoder` dlopen's libtorchcodec_core*.so, which links
        libavutil.so.* (and siblings). Only images that ship an FFmpeg runtime
        are expected to satisfy this — the huggingface-vllm image builds FFmpeg
        from source; base vLLM / SGLang images bundle torchcodec without FFmpeg
        and are skipped. If ffmpeg is present but not built with --enable-shared
        / registered via ldconfig, the shared libs are absent and this raises.
        vLLM 0.25.1 makes the import lazy, so the failure moves from container
        start to the first actual video decode — this guards that runtime path.
        """
        import shutil

        if not shutil.which("ffmpeg"):
            self.skipTest("image ships no ffmpeg runtime (video backend N/A)")
        try:
            import torchcodec  # noqa: F401
        except ImportError:
            self.skipTest("torchcodec not installed")
        result = subprocess.run(
            [sys.executable, "-c", "from torchcodec.decoders import VideoDecoder"],
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(
            result.returncode,
            0,
            f"torchcodec failed to load its FFmpeg runtime:\n{result.stderr}",
        )

    def test_python_not_externally_managed(self):
        """Customers must be able to pip/uv install extra packages without extra flags.

        pip and uv refuse to install into an interpreter whose stdlib dir has a
        PEP 668 EXTERNALLY-MANAGED marker. Ubuntu's python3.x security updates
        restore it on rebuild, which silently broke installs on patch releases.
        """
        import sysconfig

        try:
            import vllm  # noqa: F401
        except ImportError:
            self.skipTest("vllm not installed (sglang image)")
        if os.path.isfile("/usr/local/bin/hf_optimizations.sh"):
            self.skipTest("huggingface-vllm image manages its own Python packaging")
        if sys.prefix != sys.base_prefix:
            self.skipTest("running in a venv, where PEP 668 doesn't apply")
        marker = os.path.join(sysconfig.get_path("stdlib"), "EXTERNALLY-MANAGED")
        self.assertFalse(
            os.path.exists(marker),
            f"{marker} exists; `pip install` / `uv pip install --system` will be refused",
        )

    def test_python_version(self):
        """Python major.minor should match the declared version."""
        expected = os.environ.get("EXPECTED_PYTHON_VERSION", "")
        if not expected:
            self.skipTest("EXPECTED_PYTHON_VERSION not set")
        expected_mm = ".".join(expected.split(".")[:2])
        actual = f"{sys.version_info.major}.{sys.version_info.minor}"
        self.assertEqual(
            actual, expected_mm, f"Python {actual} doesn't match expected {expected_mm}"
        )

    def test_cuda_version(self):
        """CUDA toolkit major.minor should match the declared version."""
        expected = os.environ.get("EXPECTED_CUDA_VERSION", "")
        if not expected:
            self.skipTest("EXPECTED_CUDA_VERSION not set (CPU image)")
        expected_mm = ".".join(expected.split(".")[:2])
        cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or "/usr/local/cuda"
        nvcc = os.path.join(cuda_home, "bin", "nvcc")
        result = subprocess.run([nvcc, "--version"], capture_output=True, text=True, timeout=10)
        ver_match = re.search(r"release (\d+\.\d+)", result.stdout)
        if not ver_match:
            self.skipTest("Cannot parse nvcc version output")
        actual = ver_match.group(1)
        self.assertEqual(actual, expected_mm, f"CUDA {actual} doesn't match expected {expected_mm}")

    def test_torch_cuda_matches_toolkit(self):
        """torch.version.cuda major should agree with the installed CUDA toolkit."""
        import torch

        torch_cuda = torch.version.cuda
        if not torch_cuda:
            self.skipTest("torch not built with CUDA")
        for cuda_home in [os.environ.get("CUDA_HOME", ""), "/usr/local/cuda"]:
            nvcc = os.path.join(cuda_home, "bin", "nvcc")
            if os.path.isfile(nvcc):
                result = subprocess.run(
                    [nvcc, "--version"], capture_output=True, text=True, timeout=10
                )
                match = re.search(r"release (\d+\.\d+)", result.stdout)
                if match:
                    toolkit_ver = match.group(1)
                    torch_mm = ".".join(torch_cuda.split(".")[:2])
                    # torch is built against a specific CUDA minor (e.g. 13.0) but the
                    # toolkit installed in the image may be a compatible newer minor
                    # (e.g. 13.2). Only the major version must match exactly; the toolkit
                    # minor must be >= the torch minor for forward compatibility.
                    torch_parts = torch_mm.split(".")
                    toolkit_parts = toolkit_ver.split(".")
                    self.assertEqual(
                        torch_parts[0],
                        toolkit_parts[0],
                        f"torch CUDA major {torch_parts[0]} vs toolkit major {toolkit_parts[0]}",
                    )
                    self.assertGreaterEqual(
                        int(toolkit_parts[1]),
                        int(torch_parts[1]),
                        f"toolkit CUDA minor {toolkit_parts[1]} < torch CUDA minor {torch_parts[1]} "
                        f"(torch CUDA {torch_cuda} vs toolkit {toolkit_ver})",
                    )
                    return
        self.skipTest("Cannot find nvcc to determine toolkit version")

    def test_no_duplicate_packages(self):
        """pip list should not contain duplicate package entries."""
        result = subprocess.run(
            [sys.executable, "-m", "pip", "list", "--format=json"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if result.returncode != 0:
            self.skipTest("pip list failed")
        packages = json.loads(result.stdout)
        names = [p["name"].lower() for p in packages]
        dupes = [n for n in set(names) if names.count(n) > 1]
        self.assertEqual(dupes, [], f"Duplicate packages found: {dupes}")


class TestEntrypointContract(unittest.TestCase):
    """Category 4: Verify entrypoint structural correctness."""

    SAGEMAKER_ENTRYPOINTS = ["/usr/local/bin/sagemaker_entrypoint.sh", "/usr/bin/serve"]
    EC2_ENTRYPOINT = "/usr/local/bin/dockerd_entrypoint.sh"

    def _find_sagemaker_entrypoint(self):
        for path in self.SAGEMAKER_ENTRYPOINTS:
            if os.path.isfile(path):
                with open(path) as f:
                    content = f.read()
                if "SM_VLLM_" in content or "SM_SGLANG_" in content:
                    return path
        return None

    def test_sagemaker_entrypoint_exists_and_executable(self):
        """SageMaker entrypoint must exist and be executable."""
        ep = self._find_sagemaker_entrypoint()
        if not ep:
            self.skipTest("Not a SageMaker image")
        self.assertTrue(os.access(ep, os.X_OK), f"{ep} is not executable")

    def test_sagemaker_entrypoint_invokes_server(self):
        """SageMaker entrypoint must invoke the correct server module."""
        ep = self._find_sagemaker_entrypoint()
        if not ep:
            self.skipTest("Not a SageMaker image")
        with open(ep) as f:
            content = f.read()
        has_vllm = "vllm.entrypoints.openai.api_server" in content or "vllm serve" in content
        has_sglang = "sglang.launch_server" in content
        self.assertTrue(has_vllm or has_sglang, "Entrypoint does not invoke vllm or sglang server")

    def test_ec2_entrypoint_exists_and_executable(self):
        """EC2 entrypoint must exist and be executable (if present)."""
        if not os.path.isfile(self.EC2_ENTRYPOINT):
            self.skipTest("Not an EC2 image")
        self.assertTrue(
            os.access(self.EC2_ENTRYPOINT, os.X_OK),
            f"{self.EC2_ENTRYPOINT} is not executable",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
