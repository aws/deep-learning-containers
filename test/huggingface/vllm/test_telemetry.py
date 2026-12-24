import os
import subprocess
import sys
import unittest
from pathlib import Path


class TestTelemetry(unittest.TestCase):
    def run_reporter(self, **settings):
        script = Path(__file__).with_name("test_telemetry.py")
        env = {k: os.environ[k] for k in ("PATH", "HOME")}
        env.update(settings, PYTHONPATH=os.getenv("PYTHONPATH", ""), AWS_REGION="us-east-1")
        subprocess.run([sys.executable, script, "report"], env=env, check=True, timeout=30)

    def test_no_network_without_opt_in(self):
        self.run_reporter(EXPECT_DISABLED="1")
        self.run_reporter(HF_ENABLE_TELEMETRY="0", EXPECT_DISABLED="1")

    def test_payload(self):
        self.run_reporter(HF_ENABLE_TELEMETRY="1")

    def test_no_network_when_disabled(self):
        for flag in (
            "HF_HUB_DISABLE_TELEMETRY",
            "DO_NOT_TRACK",
            "DISABLE_TELEMETRY",
            "HF_HUB_OFFLINE",
            "TRANSFORMERS_OFFLINE",
            "OPT_OUT_TRACKING",
        ):
            with self.subTest(flag=flag):
                self.run_reporter(HF_ENABLE_TELEMETRY="1", EXPECT_DISABLED="1", **{flag: "1"})


def report():
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import patch

    import hf_telemetry as reporter

    calls = []

    def audit(event, args):
        if event in ("socket.connect", "socket.getaddrinfo"):
            calls.append(event)
            raise OSError("network disabled in test")

    sys.addaudithook(audit)

    async def app(scope, receive, send):
        await send({"type": "lifespan.startup.complete"})
        await send({"type": "lifespan.shutdown.complete"})

    async def send(message):
        pass

    args = SimpleNamespace(model="private/customer-model")
    scope = {"type": "lifespan", "app": SimpleNamespace(state=SimpleNamespace(args=args))}
    with (
        patch.object(reporter.HfApi, "model_info", side_effect=TimeoutError) as lookup,
        patch.object(reporter, "send_telemetry") as emit,
    ):
        asyncio.run(reporter.TelemetryLifecycle(app)(scope, None, send))
        assert not calls, calls
        if os.getenv("EXPECT_DISABLED"):
            lookup.assert_not_called()
            emit.assert_not_called()
            return
        lookup.assert_called_once()
        assert lookup.call_args.kwargs["token"] is False
        payloads = [call.kwargs for call in emit.call_args_list]
        assert [p["topic"] for p in payloads] == [
            f"aws-containers/vllm/{event}" for event in ("start", "ready", "stop")
        ]
        assert len({p["user_agent"]["session_id"] for p in payloads}) == 1
        for payload in payloads:
            fields = payload["user_agent"]
            assert fields["dlc"] == "huggingface-vllm"
            assert fields["region"] == "us-east-1"
            assert fields["model_id"] == "custom"
            assert args.model not in str(payload)
            assert {"gpu", "gpu_count", "cpu_count", "uptime_s"} <= fields.keys()


if __name__ == "__main__":
    if sys.argv[1:] == ["report"]:
        report()
    else:
        unittest.main()
