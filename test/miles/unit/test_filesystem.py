"""Verify provenance and license records, the source layout, and the SageMaker layout."""

import importlib.metadata
import importlib.util
import os
import re
import site
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "name",
    [
        "PYTHON_PACKAGES_LOCK",
        "SOURCE_MANIFEST",
        "WHEEL_ARTIFACTS_OFFICIAL",
        "WHEEL_ARTIFACT_DEVIATIONS.json",
        "python/uv.lock",
    ],
)
def test_provenance_record_present(name):
    assert (Path("/opt/aws/dlc") / name).is_file()


@pytest.mark.parametrize(
    "name",
    [
        "BUILD_FROM_SOURCE_PACKAGES_LICENCES",
        "LINUX_PACKAGES_LICENSES",
        "PYTHON_PACKAGES_LICENSES",
        "THIRD_PARTY_SOURCE_CODE_URLS",
    ],
)
def test_license_record_present(name):
    assert (Path("/root") / name).is_file()


# The LGPL-3.0 Python packages the image ships. Each needs its source listed at the
# installed version.
@pytest.mark.parametrize("name", ["easydict", "psycopg", "psycopg-binary"])
def test_lgpl_package_source_listed(name):
    version = importlib.metadata.version(name)
    lines = Path("/root/THIRD_PARTY_SOURCE_CODE_URLS").read_text().splitlines()
    assert any(line.split()[:2] == [name, version] for line in lines), f"{name} {version}"


# Each source URL is a tarball of the exact tag or commit the image ships, never a
# repository page: a repository URL gets cloned at its default branch, which isn't the
# shipped source.
def test_source_urls_are_versioned_tarballs():
    bad = []
    for line in Path("/root/THIRD_PARTY_SOURCE_CODE_URLS").read_text().splitlines():
        if not line.strip():
            continue
        name, version, url = line.split()[:3]
        if not (url.startswith("https://") and url.endswith(".tar.gz") and version in url):
            bad.append(line)
    assert not bad, bad


# Every binary the Dockerfile builds or downloads is tracked, with a source URL and its
# license text.
@pytest.mark.parametrize(
    "name, license_dir",
    [
        ("FFmpeg", "/opt/ffmpeg/share/licenses/FFmpeg"),
        ("GDRCopy", "/usr/local/share/licenses/GDRCopy"),
        ("nvtop", "/usr/local/share/licenses/nvtop"),
        ("nccl-tests", "/usr/local/share/licenses/nccl-tests"),
        ("kubectl", "/usr/local/share/licenses/kubectl"),
        ("Helm", "/usr/local/share/licenses/helm"),
        ("sgl-model-gateway", "/usr/local/share/licenses/sgl-model-gateway"),
    ],
)
def test_binary_tracked(name, license_dir):
    assert f"\n** {name};" in Path("/root/BUILD_FROM_SOURCE_PACKAGES_LICENCES").read_text()
    lines = Path("/root/THIRD_PARTY_SOURCE_CODE_URLS").read_text().splitlines()
    assert any(line.startswith(f"{name} ") for line in lines), name
    texts = [p for p in Path(license_dir).iterdir() if p.is_file() and p.stat().st_size > 0]
    assert texts, f"{name}: no license text in {license_dir}"


def _normalize(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def _python_license_entries():
    text = Path("/root/PYTHON_PACKAGES_LICENSES").read_text(errors="replace")
    blocks = re.split(r"(?m)^(?=Package Name: )", text)
    return {
        _normalize(block.split("\n", 1)[0].removeprefix("Package Name: ")): block
        for block in blocks
        if block.startswith("Package Name: ")
    }


def _installed_distributions():
    """The distributions installed in the environment's site-packages. A vendored copy
    that a package puts on sys.path (importing setuptools adds setuptools/_vendor) is
    attributed in that package's entry."""
    site_packages = {Path(p).resolve() for p in site.getsitepackages()}
    for dist in importlib.metadata.distributions():
        if Path(dist.locate_file("")).resolve() in site_packages:
            yield dist


# Every installed Python distribution has an attribution entry with its full license
# text, including those whose wheel names its license file in mixed case or ships none.
def test_every_python_package_has_license_text():
    entries = _python_license_entries()
    missing = set()
    for dist in _installed_distributions():
        name = dist.metadata["Name"]
        _, _, text = entries.get(_normalize(name), "").partition("Package License Text:")
        if not text.strip():
            missing.add(name)
    assert not missing, sorted(missing)


# A NOTICE file a wheel ships goes into its attribution entry (Apache-2.0 section 4(d)).
NOTICE_FILE = re.compile(r"(?i)^notice(?:\.(?:txt|md|rst))?$")


def test_python_package_notices_attributed():
    entries = _python_license_entries()
    missing = set()
    for dist in _installed_distributions():
        notices = [f for f in dist.files or [] if NOTICE_FILE.match(Path(str(f)).name)]
        entry = entries.get(_normalize(dist.metadata["Name"]), "")
        if notices and "Package Notice Text:" not in entry:
            missing.add(dist.metadata["Name"])
    assert not missing, sorted(missing)


# The attribution notes each change the image makes to third-party code: its patches, its
# rebuild of Mooncake's etcd wrapper and the upstream files its checkouts leave out
# (Apache-2.0 section 4(b)).
@pytest.mark.parametrize(
    "name",
    [
        "TransformerEngine",
        "flash-linear-attention",
        "TileLang",
        "TileKernels",
        "Mooncake etcd wrapper",
        "SGLang",
        "torchtitan",
    ],
)
def test_modification_noted(name):
    lines = Path("/root/BUILD_FROM_SOURCE_PACKAGES_LICENCES").read_text().splitlines()
    assert any(line.startswith(f"** {name};") and "(modified:" in line for line in lines), name


# No source file carries a notice for a license that isn't open source, or says it is
# adapted from Tencent's Hunyuan3D-2, whose community license isn't open source either.
# The Dockerfile leaves out the upstream files that do: torchtitan's FLUX model and
# SGLang's Hunyuan3D extensions and pipeline.
RESTRICTED_LICENSE = re.compile(
    rb"Llama ?[0-9.]* Community License|Gemma Terms of Use|Non-?Commercial License"
    rb"|adapted from:? *(?:https://github\.com/Tencent(?:-Hunyuan)?/)?Hunyuan3D-2",
    re.IGNORECASE,
)


@pytest.mark.parametrize(
    "root", ["/root/miles", "/root/Megatron-LM", "/root/torchtitan", "/sgl-workspace/sglang"]
)
def test_source_has_no_restricted_license_notice(root):
    hits = []
    for directory, subdirectories, files in os.walk(root):
        subdirectories[:] = [d for d in subdirectories if d not in (".git", "__pycache__")]
        for name in files:
            path = os.path.join(directory, name)
            if os.path.islink(path):
                continue
            with open(path, "rb") as f:
                data = f.read()
            # Skip binary files, as grep -I does.
            if b"\0" not in data[:8192] and RESTRICTED_LICENSE.search(data):
                hits.append(path)
    assert not hits, hits


# Nothing left in the SGLang checkout imports the Hunyuan3D modules the image leaves out.
LEFT_OUT_SGLANG_MODULE = re.compile(
    rb"(?:from|import)\s+sglang\.multimodal_gen\.runtime\.(?:utils\.mesh3d_utils"
    rb"|models\.(?:dits\.hunyuan3d(?:_paint)?|encoders\.hunyuan3d|schedulers\.hunyuan3d_scheduler"
    rb"|vaes\.hunyuan3d_vae)|pipelines\.hunyuan3d_pipeline"
    rb"|pipelines_core\.stages\.model_specific_stages\.hunyuan3d)\b"
)


def test_sglang_imports_no_left_out_module():
    hits = [
        str(path)
        for path in Path("/sgl-workspace/sglang/python").rglob("*.py")
        if LEFT_OUT_SGLANG_MODULE.search(path.read_bytes())
    ]
    assert not hits, hits


# The framework sources sit where the upstream radixark/miles image keeps them: Miles' Helm
# charts set workingDir /root/miles and put these checkouts on PYTHONPATH, and its recipes
# default megatron_path to /root/Megatron-LM.
@pytest.mark.parametrize(
    "module, root",
    [
        ("miles", "/root/miles"),
        ("sglang", "/sgl-workspace/sglang/python"),
        ("radix_transfer_plugins", "/sgl-workspace/sglang/radix_transfer_plugins"),
        ("megatron.core", "/root/Megatron-LM"),
        ("torchtitan", "/root/torchtitan"),
    ],
)
def test_framework_imports_from_upstream_source_layout(module, root):
    spec = importlib.util.find_spec(module)
    assert spec is not None and spec.origin is not None, f"{module} is not installed"
    assert Path(spec.origin).resolve().is_relative_to(root), spec.origin


# The test workflow sets MILES_IMAGE_TARGET from the config's build target.
@pytest.mark.skipif(
    os.environ.get("MILES_IMAGE_TARGET") != "sagemaker", reason="SageMaker target only"
)
@pytest.mark.parametrize(
    "directory", ["/opt/ml/code", "/opt/ml/input/data", "/opt/ml/model", "/opt/ml/output"]
)
def test_sagemaker_path_exists(directory):
    assert os.path.isdir(directory)
