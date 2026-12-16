"""ImageConfig class and image loading utilities."""

import logging
import re
from datetime import date
from pathlib import Path
from typing import Any

from constants import DATA_DIR, GLOBAL_CONFIG, LEGACY_DIR
from utils import build_ecr_uri, build_public_ecr_uri, flatten_group_repos, load_yaml, parse_version

LOGGER = logging.getLogger(__name__)

# DLC version suffix of a tag, e.g. "server-cuda-v2.11" or "server-cuda-v2.7.4".
DLC_VERSION_TAG_RE = re.compile(r"-v(\d+)(?:\.(\d+))?(?:\.(\d+))?$")


class ImageConfig:
    """Dynamic configuration object for DLC images.

    Attributes are determined by YAML fields and accessible via obj.field or getattr().
    """

    def __init__(self, repository: str, **kwargs: Any) -> None:
        self._repository = repository
        self._data = kwargs

    @classmethod
    def from_yaml(cls, path: Path, repository: str) -> "ImageConfig":
        """Create ImageConfig from a YAML file."""
        data = load_yaml(path)
        return cls(repository, **data)

    def __getattr__(self, name: str) -> Any:
        """Get field value by reference YAML data."""
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return self._data[name]
        except KeyError:
            raise AttributeError(f"ImageConfig has no attribute '{name}'")

    def get(self, field: str, default: Any = None) -> Any:
        """Get field value with optional default."""
        return self._data.get(field, default)

    @property
    def repository(self) -> str:
        """Repository name for this image."""
        return self._repository

    @property
    def ecr_repository(self) -> str:
        """ECR repository name for image URIs. Defaults to repository, but can be overridden
        via the optional 'ecr_repository' YAML field when the data-directory key differs from
        the actual ECR repo name (e.g., data dirs 'vllm-omni' and 'vllm-server' both map to
        ECR repo 'vllm')."""
        return self._data.get("ecr_repository") or self._repository

    @property
    def framework_group(self) -> str:
        """Framework group key (or repository if not in a group)."""
        for group_key, group_config in GLOBAL_CONFIG.get("framework_groups", {}).items():
            if self._repository in flatten_group_repos(group_config):
                return group_key
        return self._repository

    @property
    def is_supported(self) -> bool:
        """Check if image is still supported based on EOP date."""
        eop = self._data.get("eop")
        if not eop:
            return True
        return date.fromisoformat(eop) >= date.today()

    @property
    def has_support_dates(self) -> bool:
        """Check if image has GA and EOP dates defined."""
        return "ga" in self._data and "eop" in self._data

    def get_image_uris(self) -> list[str]:
        """Get list of image URIs (private ECR + public ECR if available)."""
        account = self.get("example_ecr_account", GLOBAL_CONFIG["example_ecr_account"])
        region = self.get("example_region", GLOBAL_CONFIG["example_region"])
        tags = self.get("tags", [])
        if not isinstance(tags, list):
            raise ValueError(f"'tags' field must be a list in {self._repository}")

        uris = []
        for tag in tags:
            uris.append(build_ecr_uri(account, self.ecr_repository, tag, region))

        if self.get("public_registry"):
            for tag in tags:
                uris.append(build_public_ecr_uri(self.ecr_repository, tag))

        return uris

    @property
    def display_repository(self) -> str:
        """Get human-readable display name for the repository."""
        return GLOBAL_CONFIG["display_names"]["repositories"][self._repository]

    @property
    def display_tag(self) -> str:
        """Get first tag for display (used in available_images.md). Tags must be a list."""
        tags = self.get("tags", [])
        if not isinstance(tags, list):
            raise ValueError(f"'tags' field must be a list in {self._repository}")
        return tags[0] if tags else ""

    @property
    def display_framework_group(self) -> str:
        """Get human-readable display name for the framework group."""
        return GLOBAL_CONFIG["display_names"]["repositories"][self.framework_group]

    @property
    def display_framework_version(self) -> str:
        """Framework and version combined for table display."""
        return f"{self.get('framework', '')} {self.get('version', '')}"

    @property
    def display_base_framework(self) -> str:
        """Framework column for the Base tables: 'CUDA <version> [<variant>]'.

        The CUDA toolkit version replaces the 'Base' label, and the variant
        (Devel/Runtime) — taken from the trailing word of the `framework` field
        (e.g. 'Base Devel') — is appended after the version. Ubuntu images whose
        `framework` is just 'Base' render without a variant suffix.
        """
        version = self.get("version", "")
        parts = self.get("framework", "").split()
        variant = parts[-1] if len(parts) > 1 else ""
        label = f"CUDA {version}"
        return f"{label} {variant}" if variant else label

    @property
    def display_example_uri(self) -> str:
        """Example ECR URI for table display."""
        account = self.get("example_ecr_account", GLOBAL_CONFIG["example_ecr_account"])
        return f"`{build_ecr_uri(account, self.ecr_repository, self.display_tag)}`"

    @property
    def display_platform(self) -> str:
        """Platform display value with mapping applied."""
        platform = self.get("platform", GLOBAL_CONFIG["default_empty_field"])
        return GLOBAL_CONFIG["platforms"].get(platform, platform)

    @property
    def display_accelerator(self) -> str:
        """Accelerator display value with mapping applied."""
        accelerator = self.get("accelerator", GLOBAL_CONFIG["default_empty_field"])
        return GLOBAL_CONFIG["accelerators"].get(accelerator, accelerator.upper())

    def get_display(self, field: str) -> str:
        """Get display value for a field, using display_<field> property if available."""
        display_attr = f"display_{field}"
        if hasattr(self, display_attr):
            return getattr(self, display_attr)
        value = self.get(field)
        return str(value) if value is not None else GLOBAL_CONFIG["default_empty_field"]


def dates_agree(images: list[ImageConfig]) -> bool:
    """Check if all images share the same GA and EOP dates."""
    ref = images[0]
    return all(img.ga == ref.ga and img.eop == ref.eop for img in images)


def build_image_row(img: ImageConfig, columns: list[dict], overrides: dict = None) -> list[str]:
    """Build a table row from an ImageConfig using column definitions.

    In tables/<table>.yml, the <field> name will map to img.<field> / img.get(<field>) attribute.
    If you need to do string manipulation on the field, create a new property with convention display_<field>.

    Args:
        overrides: Optional dict of field -> value to override img values (e.g., {"version": "2.6"})
    """
    overrides = overrides or {}
    return [overrides.get(col["field"], img.get_display(col["field"])) for col in columns]


def load_repository_images(repository: str) -> list[ImageConfig]:
    """Load all image configurations for a repository."""
    repo_dir = DATA_DIR / repository
    if not repo_dir.exists():
        return []
    images = [ImageConfig.from_yaml(f, repository) for f in sorted(repo_dir.glob("*.yml"))]

    # Validate: images in the same repository sharing same full version must have identical GA/EOP dates
    date_by_version: dict[str, ImageConfig] = {}
    for img in images:
        if not img.has_support_dates:
            continue
        if img.version in date_by_version:
            ref = date_by_version[img.version]
            if ref.ga != img.ga or ref.eop != img.eop:
                raise ValueError(
                    f"Inconsistent dates within {repository} for version {img.version}: "
                    f"({ref.ga}, {ref.eop}) vs ({img.ga}, {img.eop})"
                )
        else:
            date_by_version[img.version] = img

    return images


def load_images_by_framework_group(
    filter_fn: callable = None,
) -> dict[str, list[ImageConfig]]:
    """Load images grouped by framework_group, optionally filtered.

    Args:
        filter_fn: Optional function to filter images (e.g., lambda img: img.is_supported)

    Returns:
        Dict mapping framework_group to list of ImageConfig objects.
    """
    table_order = GLOBAL_CONFIG["table_order"]
    images_by_group: dict[str, list[ImageConfig]] = {}

    for repository in table_order:
        for img in load_repository_images(repository):
            if filter_fn is None or filter_fn(img):
                images_by_group.setdefault(img.framework_group, []).append(img)

    return images_by_group


def load_legacy_images() -> dict[str, list[ImageConfig]]:
    """Load legacy support policy data as ImageConfig objects.

    Returns:
        Mapping of framework key to list of ImageConfig objects.
    """
    path = LEGACY_DIR / "legacy_support.yml"
    if not path.exists():
        return {}

    data = load_yaml(path)
    return {
        framework: [
            ImageConfig(framework, version=e["version"], ga=e["ga"], eop=e["eop"]) for e in entries
        ]
        for framework, entries in data.items()
    }


def dlc_version_key(img: ImageConfig) -> tuple[int, int, int]:
    """Sort key that puts the newest DLC version first, read from the first tag's -vX[.Y[.Z]] suffix.

    Two builds can share a framework version, e.g. vLLM Server v2.10 and v2.11 are both 0.35.0, built
    from different upstream commits. Their versions differ only by the commit hash, which has no order.
    Tags without the suffix tie, so they keep their load order.
    """
    tags = img.get("tags") or []
    tag = tags[0] if isinstance(tags, list) and tags else ""
    match = DLC_VERSION_TAG_RE.search(tag)
    if not match:
        return (0, 0, 0)
    major, minor, patch = (int(part or 0) for part in match.groups())
    return (-major, -minor, -patch)


def sort_by_version(
    images: list[ImageConfig],
    tiebreakers: list[callable] | None = None,
) -> list[ImageConfig]:
    """Sort ImageConfig objects by version descending, then DLC version descending, with optional tiebreakers."""

    def sort_key(img: ImageConfig):
        ver = parse_version(img.get("version"))
        keys = [-ver.major, -ver.minor, -ver.micro, dlc_version_key(img)]
        if tiebreakers:
            keys.extend(fn(img) for fn in tiebreakers)
        return tuple(keys)

    return sorted(images, key=sort_key)


def check_public_registry(images: list[ImageConfig], repository: str) -> bool:
    """Check if repository images are available in public registry."""
    if all(img.get("public_registry") for img in images):
        return True
    if any(img.get("public_registry") for img in images):
        LOGGER.warning(
            f"{repository} contains images with mixed public_registry values. "
            "Please check if this is a mistake."
        )
        return True
    return False


def get_latest_image_uri(repo: str, platform: str) -> str:
    """Get the latest image URI for a repository and platform.

    Raises:
        ValueError: If no image found for the repository and platform combination.
    """
    images = load_repository_images(repo)

    matching = [img for img in images if img.get("platform") == platform]
    if not matching:
        raise ValueError(f"Image not found for {repo} with platform {platform}")

    latest = sort_by_version(matching)[0]
    account = latest.get("example_ecr_account", GLOBAL_CONFIG["example_ecr_account"])
    return build_ecr_uri(account, latest.ecr_repository, latest.display_tag, "us-west-2")
