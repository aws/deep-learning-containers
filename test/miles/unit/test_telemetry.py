"""Verify the image reports DLC telemetry as this Miles release.

The shared telemetry suite checks that interactive shells report the image and
that OPT_OUT_TRACKING turns it off. These tests cover what it doesn't: the
reported framework, version and container type, and the entrypoint's report for
the command it launches.
"""

import importlib.util
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

TELEMETRY_HOOK = Path("/usr/local/bin/bash_telemetry.sh")
TELEMETRY_SCRIPT = Path("/usr/local/bin/deep_learning_container.py")
SOURCE_MANIFEST = Path("/opt/aws/dlc/SOURCE_MANIFEST")
ENTRYPOINT = "/usr/local/bin/miles-entrypoint"


@pytest.fixture(scope="module")
def manifest():
    values = {}
    for line in SOURCE_MANIFEST.read_text().splitlines():
        key, separator, value = line.partition("=")
        if separator and key and value:
            values[key] = value
    return values


@pytest.fixture(scope="module")
def reported():
    """The --framework, --framework-version and --container-type the hook passes."""
    return dict(re.findall(r'--([a-z-]+) "([^"]*)"', TELEMETRY_HOOK.read_text()))


def test_telemetry_reports_this_release(reported, manifest):
    assert reported == {
        "framework": "miles",
        "framework-version": manifest["framework_version"],
        "container-type": "training",
    }


def test_telemetry_script_accepts_the_reported_values(reported, monkeypatch):
    spec = importlib.util.spec_from_file_location("deep_learning_container", TELEMETRY_SCRIPT)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    argv = [arg for key, value in reported.items() for arg in (f"--{key}", value)]
    monkeypatch.setattr(sys, "argv", [str(TELEMETRY_SCRIPT), *argv])
    # argparse exits if "miles" is not a --framework choice or the version is not PEP 440.
    args = script.parse_args()
    assert (args.framework, args.framework_version, args.container_type) == (
        reported["framework"],
        reported["framework-version"],
        reported["container-type"],
    )


def run_through_entrypoint(tmp_path, **env):
    """Run a command through the entrypoint with `python` stubbed to log its arguments.

    The hook runs the telemetry script as `python ...` from PATH, so the stub records
    the report instead of sending it. The command outlives the hook's background launch.
    """
    log = tmp_path / "python-calls.log"
    stub = tmp_path / "bin" / "python"
    stub.parent.mkdir()
    stub.write_text(f'#!/bin/sh\nprintf "%s\\n" "$*" >>"{log}"\n')
    stub.chmod(0o755)
    base = {key: value for key, value in os.environ.items() if key != "OPT_OUT_TRACKING"}
    base["PATH"] = f"{stub.parent}:{base['PATH']}"
    result = subprocess.run(
        [ENTRYPOINT, "sleep", "1"], env={**base, **env}, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    return log


def test_entrypoint_reports_telemetry(tmp_path):
    log = run_through_entrypoint(tmp_path)
    deadline = time.monotonic() + 10
    while not log.exists() and time.monotonic() < deadline:
        time.sleep(0.1)
    calls = log.read_text().splitlines() if log.exists() else []
    assert any(str(TELEMETRY_SCRIPT) in call for call in calls), calls


def test_entrypoint_honors_opt_out(tmp_path):
    log = run_through_entrypoint(tmp_path, OPT_OUT_TRACKING="true")
    assert not log.exists(), log.read_text()
