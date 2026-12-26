"""Set HF_ENABLE_TELEMETRY=1 to send SageMaker vLLM lifecycle events and 15-minute pings to HF."""

import asyncio
import os
import re
import subprocess
import time
from importlib.metadata import version
from queue import Empty, SimpleQueue
from threading import Thread
from uuid import uuid4

import httpx2
from huggingface_hub import HfApi, constants
from huggingface_hub.utils import _telemetry, send_telemetry

_PING_SECONDS = 900


def _enabled():
    if os.getenv("HF_ENABLE_TELEMETRY") != "1":
        return False
    if constants.is_offline_mode() or constants.HF_HUB_DISABLE_TELEMETRY:
        return False
    for key in ("OPT_OUT_TRACKING", "TRANSFORMERS_OFFLINE"):
        if os.getenv(key, "").strip().lower() in {"1", "true", "yes", "on"}:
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


def _model_fields(model):
    fields = {
        "model_id": "custom",
        "model_org": "custom",
        "model_name": "custom",
        "model_arch": "unknown",
    }
    if not model:
        return dict(fields, model_source="unknown")
    for scheme, source in (("s3://", "s3"), ("gs://", "gcs"), ("azure://", "az"), ("az://", "az")):
        if model.startswith(scheme):
            return dict(fields, model_source=source)
    if model.startswith(("/", "./", "../")) or os.path.exists(model):
        return dict(fields, model_source="local")
    if not re.fullmatch(r"[A-Za-z0-9._-]+/[A-Za-z0-9._-]+", model):
        return dict(fields, model_source="unknown")

    fields["model_source"] = "hub"
    try:
        info = HfApi(token=False).model_info(
            model, token=False, timeout=2, expand=["private", "config"]
        )
    except (httpx2.HTTPError, ValueError, OSError):
        return fields
    if info.private is False:
        org, name = model.split("/")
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


def _report(events, model, start):
    engine = version("vllm")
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
        engine="vllm",
        engine_version=engine,
        dlc="huggingface-vllm",
        dlc_version=_label(os.getenv("HF_DLC_VERSION", "")),
        session_id=uuid4().hex,
        lifecycle="asgi",
        service="sagemaker" if sagemaker else "unknown",
        region=_label(region),
        machine_type=_label(os.getenv("SM_CURRENT_INSTANCE_TYPE", "")),
        cpu_count=str(os.cpu_count() or 0),
        **_gpu_fields(),
        **_model_fields(model),
    )
    event, timestamp = "start", start
    interval = None
    while True:
        uptime = str(int(timestamp - start))
        if event == "ready":
            fields["startup_s"] = uptime
            interval = _PING_SECONDS
        payload = dict(fields, event=event, uptime_s=uptime)
        if event == "ping":
            payload["ping_interval_s"] = str(interval)
        send_telemetry(
            topic=f"aws-containers/vllm/{event}",
            library_name="aws-containers",
            library_version=engine,
            user_agent=payload,
        )
        if event == "stop":
            _telemetry._TELEMETRY_QUEUE.join()
            return
        try:
            event, timestamp = events.get(timeout=interval)
        except Empty:
            event, timestamp = "ping", time.monotonic()


class TelemetryLifecycle:
    """Observe ASGI lifespan only. No inference requests or responses are inspected."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "lifespan" or not _enabled():
            return await self.app(scope, receive, send)

        events = SimpleQueue()
        model = scope["app"].state.args.model
        worker = Thread(target=_report, args=(events, model, time.monotonic()), daemon=True)
        worker.start()

        async def send_lifespan(message):
            if message["type"] == "lifespan.startup.complete":
                events.put(("ready", time.monotonic()))
            else:
                events.put(("stop", time.monotonic()))
                await asyncio.to_thread(worker.join, 1.5)
            await send(message)

        await self.app(scope, receive, send_lifespan)
