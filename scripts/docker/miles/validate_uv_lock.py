#!/usr/bin/env python3
"""Check that installed distributions match the image uv lock and source manifest.

Every package the image installs from the lock must be installed at its locked
version: the project's dependencies, plus the dependency groups named with
--group, with everything they require. Anything else in the environment must be
a source build that SOURCE_MANIFEST records, so no registry or URL install can
bypass the lock, and a target cannot carry another target's group. Source builds
installed from git, or editable from a git checkout, must be at the commit
SOURCE_MANIFEST records, as must the git sources the lock resolved. Archive and
directory installs, which have no commit to check, must come from a local path.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tomllib
from importlib.metadata import distributions
from pathlib import Path
from urllib.parse import unquote, urlparse

from packaging.utils import canonicalize_name
from packaging.version import Version


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "lock",
        nargs="?",
        default="/opt/aws/dlc/python/uv.lock",
        type=Path,
    )
    parser.add_argument(
        "--source-manifest",
        default="/opt/aws/dlc/SOURCE_MANIFEST",
        type=Path,
    )
    parser.add_argument(
        "--group",
        action="append",
        default=[],
        dest="groups",
        help="a dependency group the image installs on top of the project's dependencies",
    )
    return parser.parse_args()


def required_packages(packages: dict[str, dict], groups: list[str]) -> list[dict]:
    """The locked packages the project's dependencies and the given groups pull in.

    Markers are ignored: the lock targets a single platform.
    """
    (project,) = (p for p in packages.values() if "virtual" in p.get("source", {}))
    dependencies = list(project.get("dependencies", []))
    for group in groups:
        dependencies += project["dev-dependencies"][group]
    seen: set[tuple[str, str | None]] = set()
    pending = [(d["name"], extra) for d in dependencies for extra in (None, *d.get("extra", []))]
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        name, extra = node
        package = packages[canonicalize_name(name)]
        if extra is None:
            nested = package.get("dependencies", [])
        else:
            nested = package.get("optional-dependencies", {}).get(extra, [])
        pending += [(d["name"], e) for d in nested for e in (None, *d.get("extra", []))]
    return [packages[name] for name in sorted({canonicalize_name(name) for name, _ in seen})]


def read_lock(path: Path, groups: list[str]) -> tuple[dict[str, str], dict[str, str]]:
    packages = {
        canonicalize_name(package["name"]): package
        for package in tomllib.loads(path.read_text())["package"]
    }
    locked: dict[str, str] = {}
    git_commits: dict[str, str] = {}
    for package in required_packages(packages, groups):
        source = package.get("source", {})
        if {"virtual", "editable", "directory"} & source.keys():
            continue
        name = canonicalize_name(package["name"])
        locked[name] = package["version"]
        if "git" in source:
            git_commits[name] = source["git"].rpartition("#")[2]
    return locked, git_commits


def read_manifest(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in path.read_text().splitlines():
        key, separator, value = line.partition("=")
        if separator and key and value:
            values[canonicalize_name(key)] = value
    return values


def installed_commit(direct_url: dict) -> str | None:
    """Commit of a VCS install, or of the checkout behind an editable install."""
    if "vcs_info" in direct_url:
        return direct_url["vcs_info"]["commit_id"]
    if direct_url.get("dir_info", {}).get("editable"):
        checkout = unquote(urlparse(direct_url["url"]).path)
        result = subprocess.run(
            ["git", "-C", checkout, "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        return result.stdout.strip() if result.returncode == 0 else ""
    return None


def main() -> None:
    args = parse_args()
    locked, lock_git_commits = read_lock(args.lock, args.groups)
    manifest = read_manifest(args.source_manifest)
    installed: dict[str, str] = {}
    source_commits: dict[str, str] = {}
    unverifiable_sources: dict[str, str] = {}
    unverified_direct_installs: list[str] = []
    unlocked_registry: list[str] = []
    for distribution in distributions():
        name = distribution.metadata.get("Name")
        if not name:
            continue
        name = canonicalize_name(name)
        installed[name] = distribution.version
        direct_url = distribution.read_text("direct_url.json")
        if direct_url:
            direct_url = json.loads(direct_url)
            commit = installed_commit(direct_url)
            if commit is None:
                url = direct_url["url"]
                unverifiable_sources[name] = url
                # Archive and directory installs have no commit to check. Accept only
                # local ones, and only for a locked package or a source build that
                # SOURCE_MANIFEST records, so nothing fetched from a URL ships unchecked.
                if urlparse(url).scheme != "file" or (name not in locked and name not in manifest):
                    unverified_direct_installs.append(name)
            else:
                source_commits[name] = commit
        elif name not in locked:
            unlocked_registry.append(name)

    missing = sorted(locked.keys() - installed.keys())
    mismatched = {
        name: {"installed": installed[name], "locked": version}
        for name, version in sorted(locked.items())
        if name in installed and Version(installed[name]) != Version(version)
    }
    commit_mismatches = {
        name: {"built": manifest.get(name), "installed": commit}
        for name, commit in sorted(source_commits.items())
        if manifest.get(name) != commit
    }
    lock_commit_mismatches = {
        name: {"built": manifest.get(name), "locked": commit}
        for name, commit in sorted(lock_git_commits.items())
        if manifest.get(name) != commit
    }
    report = {
        "commit_mismatches": commit_mismatches,
        "lock_commit_mismatches": lock_commit_mismatches,
        "locked": len(locked),
        "missing": missing,
        "mismatched": mismatched,
        "source_commits_verified": sorted(set(source_commits) - set(commit_mismatches)),
        "unlocked_registry_installs": sorted(unlocked_registry),
        "unverifiable_sources": dict(sorted(unverifiable_sources.items())),
        "unverified_direct_installs": sorted(unverified_direct_installs),
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    if (
        missing
        or mismatched
        or unlocked_registry
        or unverified_direct_installs
        or commit_mismatches
        or lock_commit_mismatches
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
