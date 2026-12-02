"""Unit tests for the SGLang SageMaker entrypoint (sagemaker_entrypoint.sh).

CPU-only, no container: the shipped script runs under bash with each `exec` line
replaced by a probe that records the command line the server would start with.
"""

import os
import re
import subprocess
from pathlib import Path

import pytest

ENTRYPOINT = (
    Path(__file__).resolve().parents[3]
    / "scripts"
    / "docker"
    / "sglang"
    / "sagemaker_entrypoint.sh"
)
SERVE_IN_IMAGE = "/usr/local/bin/sagemaker_serve.py"

# Low entropy so secret scanners leave it alone; the leading dashes check that a
# value which looks like a flag is still masked.
FAKE_SECRET = "--fake-key-" + "x" * 16


def run_entrypoint(env, tmp_path, with_serve=True):
    """Run the entrypoint up to the exec it takes. Returns (command, argv, output)."""
    serve = tmp_path / "sagemaker_serve.py"
    if with_serve:
        serve.write_text("")
    script = ENTRYPOINT.read_text().replace(SERVE_IN_IMAGE, str(serve))
    # Only meaningful in the image; keep a GPU host's tools out of the test.
    script = script.replace("bash /usr/local/bin/start_cuda_compat.sh", ":")
    # An exec never returns, so the script stops once the probe has recorded it.
    record = f'printf "%s\\0" "$@" >"{tmp_path}/exec"'
    script, count = re.subn(
        r"^(\s*)exec (.+)$",
        lambda m: f"{m.group(1)}( set -- {m.group(2)}; {record} ); exit 0",
        script,
        flags=re.MULTILINE,
    )
    assert count >= 1, "the entrypoint should start the server with exec"
    result = subprocess.run(
        ["bash", "-c", script],
        env={"PATH": os.environ["PATH"], **env},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    words = (tmp_path / "exec").read_text().split("\0")[:-1]
    # Everything before the first --flag is the command; the rest is SGLang's argv.
    split = next(i for i, word in enumerate(words) if word.startswith("--"))
    return words[:split], words[split:], result.stdout + result.stderr


def test_server_starts_through_the_routing_launcher(tmp_path):
    command, _, _ = run_entrypoint({"SM_SGLANG_MODEL_PATH": "Cloudflare/clef"}, tmp_path)
    assert command == ["python3", str(tmp_path / "sagemaker_serve.py")]


def test_without_the_launcher_the_server_starts_as_before(tmp_path):
    """The Ubuntu image shares this script but does not ship sagemaker_serve.py."""
    command, _, _ = run_entrypoint(
        {"SM_SGLANG_MODEL_PATH": "Cloudflare/clef"}, tmp_path, with_serve=False
    )
    assert command == ["python3", "-m", "sglang.launch_server"]


def test_sagemaker_defaults_and_flags_reach_the_server(tmp_path):
    _, argv, _ = run_entrypoint(
        {"SM_SGLANG_MODEL_PATH": "Cloudflare/clef", "SM_SGLANG_CONTEXT_LENGTH": "16384"},
        tmp_path,
    )
    assert argv[argv.index("--port") + 1] == "8080"
    assert argv[argv.index("--host") + 1] == "0.0.0.0"
    assert argv[argv.index("--model-path") + 1] == "Cloudflare/clef"
    assert argv[argv.index("--context-length") + 1] == "16384"


def test_routing_setting_is_not_passed_to_sglang_as_a_flag(tmp_path):
    _, argv, _ = run_entrypoint({"SAGEMAKER_INVOCATIONS_ROUTE": "/v1/systemone"}, tmp_path)
    assert not any("invocations-route" in token for token in argv)


@pytest.mark.parametrize(
    ("env_key", "flag"),
    [
        ("SM_SGLANG_API_KEY", "--api-key"),
        ("SM_SGLANG_ADMIN_API_KEY", "--admin-api-key"),
        ("SM_SGLANG_SSL_KEYFILE_PASSWORD", "--ssl-keyfile-password"),
    ],
)
def test_logged_command_masks_secrets_that_still_reach_sglang(env_key, flag, tmp_path):
    _, argv, output = run_entrypoint({env_key: FAKE_SECRET}, tmp_path)
    # SGLang reads these only from argv, so the server must still get them...
    assert argv[argv.index(flag) + 1] == FAKE_SECRET
    # ...but the startup log line must not show them.
    assert FAKE_SECRET not in output
    assert f"{flag} ***" in output
