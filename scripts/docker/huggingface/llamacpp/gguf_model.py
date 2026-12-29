import re
from glob import escape
from pathlib import Path

from huggingface_hub import HfApi, get_cached_repo_tree, snapshot_download
from huggingface_hub.errors import CachedRepoTreeNotFoundError

_SPLIT = re.compile(r"(.+)-(\d{5})-of-(\d{5})\.gguf$")


def _primary(path):
    name = Path(path).name.lower()
    if not name.endswith(".gguf") or name.startswith(
        ("mmproj", "mtp-", "eagle3-", "dflash-", "dspark-")
    ):
        return False
    split = _SPLIT.fullmatch(path)
    return not split or split[2] == "00001"


def _select(files, filename, quant):
    if filename:
        if filename not in files or not _primary(filename):
            raise ValueError(
                "LLAMA_ARG_HF_FILE must name an existing model GGUF or its first shard"
            )
        return filename
    candidates = [path for path in files if _primary(path)]
    if quant or len(candidates) > 1:
        match = re.compile(rf"(?:^|[-./]){re.escape(quant or 'Q4_K_M')}[.-]", re.IGNORECASE)
        candidates = [path for path in candidates if match.search(path)]
    if len(candidates) != 1:
        raise ValueError(
            "Cannot select one GGUF. Set LLAMA_ARG_HF_FILE to the exact model filename"
        )
    return candidates[0]


def _shards(model, files):
    split = _SPLIT.fullmatch(model)
    if not split:
        return [model]
    count = int(split[3])
    if not 1 <= count <= len(files):
        raise ValueError("Incomplete GGUF shard set")
    parts = [f"{split[1]}-{index:05d}-of-{count:05d}.gguf" for index in range(1, count + 1)]
    if not files.issuperset(parts):
        raise ValueError("Incomplete GGUF shard set")
    return parts


def local_model(directory):
    candidates = [
        path for path in directory.rglob("*.gguf") if path.is_file() and _primary(str(path))
    ]
    if len(candidates) > 1:
        raise ValueError("Multiple GGUF models found. Set SM_LLAMACPP_MODEL to the desired path")
    return str(candidates[0]) if candidates else None


def download(repo, revision, filename, quant, auto_projector, offline):
    api = HfApi()
    ref = api.resolve_revision(repo, revision=revision, local_files_only=offline)
    try:
        files = {f.path for f in get_cached_repo_tree(repo, revision=ref)}
    except CachedRepoTreeNotFoundError:
        if offline:
            raise
        files = set(api.list_repo_files(repo, revision=ref.resolved))
    model = _select(files, filename, quant)
    selected = _shards(model, files)
    projector = None
    if auto_projector:
        projectors = [
            Path(path)
            for path in files
            if path.endswith(".gguf") and Path(path).name.lower().startswith("mmproj")
        ]
        for parent in Path(model).parents:
            matches = [path for path in projectors if path.parent == parent]
            if len(matches) > 1:
                raise ValueError(
                    "Multiple projectors found. Set LLAMA_ARG_MMPROJ or disable auto-selection"
                )
            if matches:
                projector = matches[0]
                selected.append(str(projector))
                break
    root = Path(
        snapshot_download(
            repo,
            revision=ref,
            allow_patterns=[escape(path) for path in selected],
            local_files_only=offline,
        )
    )
    return str(root / model), str(root / projector) if projector else None
