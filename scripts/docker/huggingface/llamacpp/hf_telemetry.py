import os
import re
import subprocess
import time
from contextlib import closing, contextmanager
from http.client import HTTPConnection, HTTPException
from threading import Event, Thread
from uuid import uuid4

from huggingface_hub import constants

_PING_SECONDS = 900
_POLL_SECONDS = 1
_SHUTDOWN_SECONDS = 1.5


def _enabled():
    if os.getenv("HF_ENABLE_TELEMETRY") != "1":
        return False
    if constants.is_offline_mode() or constants.HF_HUB_DISABLE_TELEMETRY:
        return False
    for key in ("OPT_OUT_TRACKING", "TRANSFORMERS_OFFLINE"):
        if os.getenv(key, "").strip().upper() in constants.ENV_VARS_TRUE_VALUES:
            return False
    return all(os.getenv(key, "0") == "0" for key in ("WORKER_INDEX", "NODE_RANK", "RANK"))


def _label(value):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_")[:80] or "unknown"


def _gpu_fields():
    try:
        names = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2,
        ).splitlines()
    except (OSError, subprocess.SubprocessError):
        names = []
    return {"gpu": _label(names[0]) if names else "unknown", "gpu_count": str(len(names))}


def _model_fields(model_id):
    fields = {
        "model_id": "custom",
        "model_org": "custom",
        "model_name": "custom",
        "model_arch": "unknown",
    }
    if model_id is None:
        return dict(fields, model_source="local")
    if not re.fullmatch(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+", model_id):
        return dict(fields, model_source="unknown")

    import httpx2
    from huggingface_hub import HfApi

    fields["model_source"] = "hub"
    try:
        info = HfApi(token=False).model_info(
            model_id, token=False, timeout=2, expand=["private", "config"]
        )
    except (httpx2.HTTPError, OSError, ValueError):
        return fields
    if info.private is False:
        org, name = model_id.split("/")
        config = info.config if isinstance(info.config, dict) else {}
        architectures = config.get("architectures")
        arch = (
            architectures[0]
            if isinstance(architectures, list) and architectures
            else config.get("model_type")
        )
        fields.update(model_id=f"{org}--{name}", model_org=org, model_name=name)
        if isinstance(arch, str):
            fields["model_arch"] = _label(arch)
    return fields


def _ready(port):
    try:
        with closing(HTTPConnection("127.0.0.1", port, timeout=1)) as connection:
            connection.request("GET", "/ping")
            with connection.getresponse() as response:
                return response.status == 200
    except (OSError, HTTPException):
        return False


def _report(model_id, port, start, stopped):
    from huggingface_hub.utils import _telemetry, send_telemetry

    engine = _label(os.getenv("LLAMACPP_VERSION", ""))
    sagemaker = os.getenv("AWS_EXECUTION_ENV", "").lower().startswith("aws_sagemaker") or any(
        os.getenv(key)
        for key in ("SAGEMAKER_REGION", "SAGEMAKER_BIND_TO_PORT", "SAGEMAKER_CONTAINER_LOG_LEVEL")
    )
    region = (
        os.getenv("AWS_REGION")
        or os.getenv("AWS_DEFAULT_REGION")
        or os.getenv("SAGEMAKER_REGION", "")
    )
    fields = dict(
        engine="llamacpp",
        engine_version=engine,
        dlc="huggingface-llamacpp",
        dlc_version=_label(os.getenv("HF_DLC_VERSION", "")),
        session_id=uuid4().hex,
        lifecycle="subprocess",
        service="sagemaker" if sagemaker else "unknown",
        region=_label(region),
        machine_type=_label(os.getenv("SM_CURRENT_INSTANCE_TYPE", "")),
        cpu_count=str(os.cpu_count() or 0),
        **_gpu_fields(),
        **_model_fields(model_id),
    )

    def emit(event, timestamp, **extra):
        uptime = str(int(timestamp - start))
        if event == "ready":
            fields["startup_s"] = uptime
        send_telemetry(
            topic=f"aws-containers/llamacpp/{event}",
            library_name="aws-containers",
            library_version=engine,
            user_agent=dict(fields, event=event, uptime_s=uptime, **extra),
        )

    emit("start", start)
    while not stopped.is_set() and not _ready(port):
        stopped.wait(_POLL_SECONDS)
    if not stopped.is_set():
        emit("ready", time.monotonic())
        while not stopped.wait(_PING_SECONDS):
            emit("ping", time.monotonic(), ping_interval_s=str(_PING_SECONDS))
    emit("stop", time.monotonic())
    _telemetry._TELEMETRY_QUEUE.join()


@contextmanager
def lifecycle(model_id, port):
    if not _enabled():
        yield
        return

    stopped = Event()
    worker = Thread(target=_report, args=(model_id, port, time.monotonic(), stopped), daemon=True)
    try:
        worker.start()
    except RuntimeError:
        yield
        return
    try:
        yield
    finally:
        stopped.set()
        worker.join(_SHUTDOWN_SECONDS)
