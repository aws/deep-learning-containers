#!/usr/bin/env python3
"""Remove conda-meta records that a later pip upgrade has superseded.

conda records every package it installs in ``<prefix>/conda-meta/<name>-<version>-<build>.json``.
When a later ``pip install --upgrade`` replaces such a package, pip rewrites the
``.dist-info`` under ``site-packages`` but leaves the conda record untouched, so the prefix
claims two different versions of the same package. Image scanners read the conda records and
report the superseded version as still installed, which surfaces as a vulnerability that the
upgrade already fixed.

For each conda record this script compares the recorded version against the version actually
installed in the prefix and deletes the record only when pip's version is strictly newer.
Equal versions (including differently zero-padded ones such as 2025.09.3 and 2025.9.3) and
records whose package pip reports as older or unparsable are left alone, so the script never
hides a version that is really installed. Only the record is removed; the files pip installed
are left in place.
"""

from __future__ import annotations

import argparse
import json
import sys
from importlib.metadata import PathDistribution
from pathlib import Path

try:  # pragma: no cover - availability depends on the environment
    from packaging.version import InvalidVersion, Version
except ModuleNotFoundError:  # pip always vendors packaging
    from pip._vendor.packaging.version import InvalidVersion, Version

# conda package name -> the ``.dist-info`` name pip uses, where the two differ.
DIST_NAME_OVERRIDES = {
    "msgpack-python": "msgpack",
    "brotli-python": "brotli",
}


def normalize(name: str) -> str:
    return name.lower().replace("_", "-")


def installed_versions(site_packages: Path) -> dict[str, str]:
    """Map normalized dist name -> version for every ``.dist-info`` in ``site_packages``."""
    versions: dict[str, str] = {}
    for dist_info in sorted(site_packages.glob("*.dist-info")):
        try:
            metadata = PathDistribution(dist_info).metadata
        except Exception:
            continue
        name, version = metadata["Name"], metadata["Version"]
        if name and version:
            versions[normalize(name)] = version
    return versions


def site_packages_dir(prefix: Path) -> Path | None:
    return next(iter(sorted(prefix.glob("lib/python3.*/site-packages"))), None)


def superseded(recorded: str, installed: str) -> bool:
    """True when ``installed`` is strictly newer than ``recorded``."""
    try:
        return Version(installed) > Version(recorded)
    except InvalidVersion:
        return False


def prune_prefix(prefix: Path, dry_run: bool) -> int:
    conda_meta = prefix / "conda-meta"
    site_packages = site_packages_dir(prefix)
    if not conda_meta.is_dir() or site_packages is None:
        print(f"{prefix}: no conda-meta or site-packages, skipping")
        return 0

    versions = installed_versions(site_packages)
    pruned = 0
    for record in sorted(conda_meta.glob("*.json")):
        try:
            data = json.loads(record.read_text())
        except (OSError, ValueError):
            continue
        name, recorded = data.get("name"), data.get("version")
        if not name or not recorded:
            continue
        dist_name = DIST_NAME_OVERRIDES.get(name, name)
        installed = versions.get(normalize(dist_name))
        # Absent from site-packages means conda is still the only owner (native
        # libraries, for instance), so the record is accurate and must be kept.
        if installed is None or not superseded(recorded, installed):
            continue
        print(f"{prefix}: {name} recorded {recorded}, pip installed {installed} -> {record.name}")
        if not dry_run:
            record.unlink()
        pruned += 1
    return pruned


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefixes", nargs="+", help="conda prefixes to prune")
    parser.add_argument("--dry-run", action="store_true", help="only report what would be removed")
    args = parser.parse_args()

    total = sum(prune_prefix(Path(p), args.dry_run) for p in args.prefixes)
    verb = "would remove" if args.dry_run else "removed"
    print(f"{verb} {total} superseded conda record(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
