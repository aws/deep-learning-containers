import os
import signal
import subprocess
from pathlib import Path

import gguf_model
import hf_telemetry
from huggingface_hub import constants


def _settings(env):
    return {
        key.removeprefix("SM_LLAMACPP_").lower().replace("_", "-"): value
        for key, value in env.items()
        if key.startswith("SM_LLAMACPP_")
    }


def _source(env, flags, directory):
    path = flags.pop("model", None) or env.get("LLAMA_ARG_MODEL")
    repo = flags.pop("hf-repo", None) or env.get("LLAMA_ARG_HF_REPO")
    if path and repo:
        raise ValueError("Choose a local GGUF or a Hub repo, not both")
    if path or repo:
        return path, repo
    for key in ("model-url", "models-dir", "models-preset", "docker-repo"):
        if key in flags or env.get(f"LLAMA_ARG_{key.upper().replace('-', '_')}"):
            return None, None
    path = gguf_model.local_model(directory)
    if path:
        return path, None
    if repo := env.get("HF_MODEL_ID"):
        return None, repo
    raise ValueError("Set HF_MODEL_ID or supply a GGUF under /opt/ml/model")


def _auto_projector(env, flags):
    if any(key in flags for key in ("mmproj", "mmproj-url", "no-mmproj", "no-mmproj-auto")):
        return False
    if env.get("LLAMA_ARG_MMPROJ") or env.get("LLAMA_ARG_MMPROJ_URL"):
        return False
    enabled = flags.get("mmproj-auto", env.get("LLAMA_ARG_MMPROJ_AUTO", "1"))
    return enabled.upper() in constants.ENV_VARS_TRUE_VALUES


def _command(env, flags, path, repo, port):
    for key in ("LLAMA_ARG_MODEL", "LLAMA_ARG_HF_REPO", "LLAMA_ARG_HOST", "LLAMA_ARG_PORT"):
        env.pop(key, None)
    flags.pop("host", None)
    flags.pop("port", None)
    if token := flags.pop("hf-token", None):
        env["HF_TOKEN"] = token
    filename = flags.pop("hf-file", None) or env.get("LLAMA_ARG_HF_FILE")
    env.pop("LLAMA_ARG_HF_FILE", None)
    if constants.is_offline_mode():
        env["LLAMA_ARG_OFFLINE"] = "1"
    if repo:
        model_id, _, quant = repo.partition(":")
        if "alias" not in flags:
            env.setdefault("LLAMA_ARG_ALIAS", model_id)
    if repo and (env.get("HF_MODEL_ID") == repo or env.get("HF_REVISION")):
        offline = (
            flags.get("offline", "false").lower() != "false"
            or env.get("LLAMA_ARG_OFFLINE", "").upper() in constants.ENV_VARS_TRUE_VALUES
        )
        path, projector = gguf_model.download(
            model_id, env.get("HF_REVISION"), filename, quant, _auto_projector(env, flags), offline
        )
        if projector:
            env["LLAMA_ARG_MMPROJ"] = projector
    elif repo:
        env["LLAMA_ARG_HF_REPO"] = repo
        if filename:
            env["LLAMA_ARG_HF_FILE"] = filename
    if path:
        env["LLAMA_ARG_MODEL"] = path

    args = ["llama-server"]
    for key, value in flags.items():
        if value.lower() == "false":
            continue
        args.append(f"--{key}")
        if value and value.lower() != "true":
            args.append(value)
    return [*args, "--host", env.get("LLAMACPP_SAGEMAKER_HOST", "0.0.0.0"), "--port", str(port)]


def main():
    env = os.environ
    flags = _settings(env)
    path, repo = _source(env, flags, Path("/opt/ml/model"))
    port = int(env.get("SAGEMAKER_BIND_TO_PORT") or env.get("LLAMACPP_SAGEMAKER_PORT", "8080"))
    with hf_telemetry.lifecycle(repo.partition(":")[0] if repo else None, port):
        args = _command(env, flags, path, repo, port)
        with subprocess.Popen(args) as server:
            for sig in (signal.SIGINT, signal.SIGTERM):
                signal.signal(sig, lambda signum, _frame: server.send_signal(signum))
            status = server.wait()
            return status if status >= 0 else 128 - status


if __name__ == "__main__":
    raise SystemExit(main())
