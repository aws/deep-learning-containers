"""Complete the image's OSS attribution records after the shared generator has written them.

- PYTHON_PACKAGES_LICENSES: the shared generator gives no entry to a distribution whose license
  file it can't find, and it looks only for an upper-case LICENSE* name in a dist-info folder
  named exactly as the project. Wheels that name the file License.txt, keep it in their package
  directory, or ship none get no entry. This adds one, with the full license and notice texts,
  for every installed distribution without one.
- THIRD_PARTY_SOURCE_CODE_URLS: the generator lists some packages by repository URL, which gets
  cloned at its default branch rather than at the shipped release. This points each at the
  tarball of its release tag.
- BUILD_FROM_SOURCE_PACKAGES_LICENCES: this notes each change the image makes to third-party
  code (Apache-2.0 section 4(b)): patches, the rebuilt Mooncake etcd wrapper, and the upstream
  files the source checkouts leave out.

Exits non-zero, writing nothing, if a distribution is still without a license text, a source
URL isn't a versioned tarball, or a file a note says is left out is present. Running it again
after more packages are installed adds their entries and leaves the rest as they are.
"""

import argparse
import importlib.metadata
import importlib.util
import json
import re
import site
import sys
from pathlib import Path

LICENSE_FILE = re.compile(r"(?i)^(?:licen[cs]e|copying|copyright)")
NOTICE_FILE = re.compile(r"(?i)^notice(?:\.(?:txt|md|rst))?$")

# Distributions whose wheel ships no license file, and the license text that applies to each.
# "dist:<name>" takes the license files of another installed distribution.
FALLBACK_LICENSE = {
    # sgl-router-for-miles' LICENSE is a link to the SGLang repository's, which it doesn't carry.
    "sglang-router": ("/sgl-workspace/sglang/LICENSE", "Apache-2.0"),
    # Built from the Miles source (miles/kernels/quant/int4_fake).
    "fake-int4-quant-cuda": ("/root/miles/LICENSE", "Apache-2.0"),
    # The FlashAttention repository is BSD-3-Clause; hopper/setup.py's Apache classifier is a
    # leftover, so its license text is the repository's.
    "flash-attn-3": ("{licenses}/flash-attn-3/LICENSE", "BSD-3-Clause"),
    "loguru": ("{licenses}/loguru/LICENSE", "MIT"),
    "z3-solver": ("{licenses}/z3-solver/LICENSE.txt", "MIT"),
    # Apache-2.0 upstream; their wheels declare no license.
    "kernels-data": ("{licenses}/Apache-2.0.txt", "Apache-2.0"),
    "nvshmem4py-cu13": ("{licenses}/Apache-2.0.txt", "Apache-2.0"),
    "sentencepiece": ("{licenses}/Apache-2.0.txt", "Apache-2.0"),
    # A metapackage for the CUDA Toolkit, under the same EULA as its runtime.
    "cuda-toolkit": ("dist:nvidia-cuda-runtime", "NVIDIA CUDA Toolkit EULA"),
}

# Release tag of each package the generator lists by repository URL.
SOURCE_TAG = {"easydict": "{v}", "certifi": "{v}", "pyzmq": "v{v}", "scikit-image": "v{v}"}

# Upstream files the source checkouts leave out (see the Dockerfile's sparse checkouts).
SGLANG_LEFT_OUT = [
    "python/sglang/kernels/ops/diffusion/ext/hunyuan3d_rasterizer/",
    "python/sglang/kernels/ops/diffusion/ext/mesh_processor/",
    "python/sglang/multimodal_gen/runtime/models/dits/hunyuan3d.py",
    "python/sglang/multimodal_gen/runtime/models/dits/hunyuan3d_paint.py",
    "python/sglang/multimodal_gen/runtime/models/encoders/hunyuan3d.py",
    "python/sglang/multimodal_gen/runtime/models/schedulers/hunyuan3d_scheduler.py",
    "python/sglang/multimodal_gen/runtime/models/vaes/hunyuan3d_vae.py",
    "python/sglang/multimodal_gen/runtime/utils/mesh3d_utils.py",
    "python/sglang/multimodal_gen/runtime/pipelines/hunyuan3d_pipeline.py",
    "python/sglang/multimodal_gen/runtime/pipelines_core/stages/model_specific_stages/hunyuan3d/",
    "python/sglang/multimodal_gen/test/unit/test_disagg_roles.py",
    "python/sglang/multimodal_gen/test/unit/test_hunyuan3d_native_texture_models.py",
]
TORCHTITAN_LEFT_OUT = [
    "torchtitan/models/flux/",
    "torchtitan_recipes/models/flux.py",
    "torchtitan_recipes/tests/models/flux.py",
]


def normalize(name):
    return re.sub(r"[-_.]+", "-", name).lower()


def read(path):
    return Path(path).read_text(errors="replace").rstrip("\n")


def declared_license(dist):
    meta = dist.metadata
    for value in (meta.get("License-Expression"), meta.get("License")):
        if value and value.strip() and value.strip() != "UNKNOWN" and "\n" not in value.strip():
            return value.strip()[:100]
    classifiers = [
        c.split("::")[-1].strip()
        for c in meta.get_all("Classifier") or []
        if c.startswith("License ::")
    ]
    return " OR ".join(classifiers)


def own_files(dist, pattern):
    """The dist's files (dist-info first, then the rest of its RECORD) whose name matches."""
    files = [f for f in dist.files or [] if pattern.match(Path(str(f)).name)]
    files.sort(key=lambda f: ".dist-info/" not in str(f))
    return [str(dist.locate_file(f)) for f in files if Path(dist.locate_file(f)).is_file()]


def editable_source_files(dist, pattern):
    """License files of an editable install, from its source directory up to its repository root."""
    direct_url = dist.read_text("direct_url.json")
    if not direct_url or not json.loads(direct_url).get("dir_info", {}).get("editable"):
        return []
    directory = Path(json.loads(direct_url)["url"].removeprefix("file://"))
    while directory != directory.parent:
        found = sorted(str(p) for p in directory.iterdir() if p.is_file() and pattern.match(p.name))
        if found or (directory / ".git").exists():
            return found
        directory = directory.parent
    return []


def resolve_license(dist, licenses_dir, by_name):
    """(license files, notice files, license name) for a distribution, or None."""
    notices = own_files(dist, NOTICE_FILE)
    found = own_files(dist, LICENSE_FILE) or editable_source_files(dist, LICENSE_FILE)
    if found:
        return found, notices or editable_source_files(dist, NOTICE_FILE), declared_license(dist)
    key = normalize(dist.metadata["Name"])
    if key in FALLBACK_LICENSE:
        source, name = FALLBACK_LICENSE[key]
        if source.startswith("dist:"):
            other = by_name[normalize(source.removeprefix("dist:"))]
            return own_files(other, LICENSE_FILE), [], name
        return [source.format(licenses=licenses_dir)], notices, name
    declared = declared_license(dist)
    if re.search(r"(?i)\bapache\b", declared) and not re.search(r"\b1\.[01]\b", declared):
        return [f"{licenses_dir}/Apache-2.0.txt"], notices, declared
    return None


def license_entry(dist, license_files, notice_files, license_name):
    meta = dist.metadata
    urls = [u.split(",", 1)[-1].strip() for u in meta.get_all("Project-URL") or []]
    url = meta.get("Home-page") or next(iter(urls), "")
    lines = [f"Package Name: {meta['Name']}", f"Package Version: {dist.version}"]
    if url:
        lines.append(f"Package URL: {url}")
    lines.append(f"Package License: {license_name or 'see license text'}")
    lines += [f"Package License File: {f}" for f in license_files]
    lines += [f"Package Notice File: {f}" for f in notice_files]
    if notice_files:
        lines += ["Package Notice Text: "] + [read(f) for f in notice_files]
    lines += ["Package License Text: "] + [read(f) for f in license_files]
    return "\n".join(lines) + "\n\n\n"


def complete_python_licenses(path, licenses_dir, errors):
    text = path.read_text(errors="replace")
    blocks = {
        normalize(b.split("\n", 1)[0].removeprefix("Package Name: ")): b
        for b in re.split(r"(?m)^(?=Package Name: )", text)
        if b.startswith("Package Name: ")
    }
    # Only what is installed in site-packages: a vendored copy that a package puts on
    # sys.path (importing setuptools adds setuptools/_vendor) is attributed in its entry.
    site_packages = {Path(p).resolve() for p in site.getsitepackages()}
    by_name = {}
    for dist in importlib.metadata.distributions():
        if Path(dist.locate_file("")).resolve() in site_packages:
            by_name.setdefault(normalize(dist.metadata["Name"]), dist)
    added = []
    for key, dist in sorted(by_name.items()):
        if key in blocks:
            if own_files(dist, NOTICE_FILE) and "Package Notice Text:" not in blocks[key]:
                errors.append(
                    f"{dist.metadata['Name']}: its NOTICE is missing from the generator's entry"
                )
            continue
        resolved = resolve_license(dist, licenses_dir, by_name)
        if resolved is None or not resolved[0]:
            errors.append(
                f"{dist.metadata['Name']} {dist.version}: no license text; add it to FALLBACK_LICENSE"
            )
            continue
        added.append(license_entry(dist, *resolved))
    return text.rstrip("\n") + "\n\n\n" + "".join(added), len(added)


def complete_source_urls(path, errors):
    lines, seen = [], set()
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        name, version, url = line.split()[:3]
        if re.fullmatch(r"https://github\.com/[^/\s]+/[^/\s]+?/?", url):
            if name not in SOURCE_TAG:
                errors.append(
                    f"{name}: listed by repository URL {url}; add its tag format to SOURCE_TAG"
                )
                continue
            url = f"{url.rstrip('/')}/archive/refs/tags/{SOURCE_TAG[name].format(v=version)}.tar.gz"
        if not (url.endswith(".tar.gz") and version in url):
            errors.append(f"{name} {version}: {url} is not a tarball of the shipped version")
        entry = f"{name} {version} {url}"
        if entry not in seen:
            seen.add(entry)
            lines.append(entry)
    return "\n".join(lines) + "\n"


def go_build_info(path):
    """Go version and module dependencies of a Go binary, from its embedded build info."""
    data = Path(path).read_bytes()
    start = data.find(b"\xff Go buildinf:")
    if start < 0 or not data[start + 15] & 2:
        raise ValueError(f"{path}: no Go 1.18+ build info")

    def uvarint(pos):
        shift = value = 0
        while True:
            byte = data[pos]
            pos += 1
            value |= (byte & 0x7F) << shift
            if byte < 0x80:
                return value, pos
            shift += 7

    size, pos = uvarint(start + 32)
    version = data[pos : pos + size].decode()
    size, pos = uvarint(pos + size)
    modinfo = data[pos : pos + size][16:-16].decode()
    deps = [line.split("\t")[1:3] for line in modinfo.splitlines() if line.startswith("dep\t")]
    return version, deps


def modification_notes(args, errors):
    for root, paths in (
        ("/sgl-workspace/sglang", SGLANG_LEFT_OUT),
        ("/root/torchtitan", TORCHTITAN_LEFT_OUT),
    ):
        errors += [
            f"{root}/{p} is present, but the notes say it is left out"
            for p in paths
            if Path(root, p).exists()
        ]
    version = importlib.metadata.version
    mooncake = Path(
        importlib.util.find_spec("mooncake").submodule_search_locations[0], "libetcd_wrapper.so"
    )
    go, deps = go_build_info(mooncake)
    notes = [
        (
            "TransformerEngine",
            f"version {version('transformer_engine')}",
            "https://github.com/NVIDIA/TransformerEngine",
            "te_fa4_needs_sm90.patch changes transformer_engine/pytorch/attention/dot_product_attention/utils.py "
            "so that FlashAttention 4 isn't used on GPUs older than SM90",
        ),
        (
            "flash-linear-attention",
            f"version {version('fla-core')}",
            "https://github.com/fla-org/flash-linear-attention",
            "upstream Miles' fla_kda_hoist_next_power_of_2.patch is applied",
        ),
        (
            "TileLang",
            f"version {version('tilelang')}",
            "https://github.com/tile-ai/tilelang",
            "upstream Miles' tilelang_pack_float16x4.patch is applied",
        ),
        (
            "TileKernels",
            f"version {version('tile_kernels')}",
            "https://github.com/deepseek-ai/TileKernels",
            "upstream Miles' tile_kernels_target.patch is applied",
        ),
        (
            "Mooncake etcd wrapper",
            f"version {args.mooncake_version}",
            f"https://github.com/kvcache-ai/Mooncake/tree/v{args.mooncake_version}",
            f"libetcd_wrapper.so in mooncake-transfer-engine is rebuilt from mooncake-common/etcd with {go} "
            "and these Go modules: " + ", ".join(f"{p} {v}" for p, v in deps),
        ),
        (
            "SGLang",
            f"commit {args.sglang_commit}",
            f"https://github.com/sgl-project/sglang/tree/{args.sglang_commit}",
            "the checkout in /sgl-workspace/sglang leaves out " + ", ".join(SGLANG_LEFT_OUT),
        ),
        (
            "torchtitan",
            f"commit {args.torchtitan_commit}",
            f"https://github.com/pytorch/torchtitan/tree/{args.torchtitan_commit}",
            "the checkout in /root/torchtitan leaves out " + ", ".join(TORCHTITAN_LEFT_OUT),
        ),
    ]
    return [f"** {name}; {ver} -- {url} (modified: {change})" for name, ver, url, change in notes]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--records-dir", default="/root", type=Path)
    parser.add_argument(
        "--licenses-dir", required=True, help="License texts for wheels that ship none"
    )
    parser.add_argument("--sglang-commit", required=True)
    parser.add_argument("--torchtitan-commit", required=True)
    parser.add_argument("--mooncake-version", required=True)
    args = parser.parse_args()

    errors = []
    python_path = args.records_dir / "PYTHON_PACKAGES_LICENSES"
    urls_path = args.records_dir / "THIRD_PARTY_SOURCE_CODE_URLS"
    built_path = args.records_dir / "BUILD_FROM_SOURCE_PACKAGES_LICENCES"
    python_text, added = complete_python_licenses(python_path, args.licenses_dir, errors)
    urls_text = complete_source_urls(urls_path, errors)
    # A target that installs more packages runs this again; notes already there stay single.
    present = set(built_path.read_text().splitlines())
    notes = [note for note in modification_notes(args, errors) if note not in present]
    if errors:
        print("OSS records are incomplete:\n  " + "\n  ".join(errors), file=sys.stderr)
        return 1
    python_path.write_text(python_text)
    urls_path.write_text(urls_text)
    with built_path.open("a") as f:
        f.write("".join(f"\n{note}\n" for note in notes))
    print(f"Added {added} Python license entries and {len(notes)} modification notes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
