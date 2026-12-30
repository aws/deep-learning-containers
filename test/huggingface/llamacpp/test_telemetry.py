import importlib
import os
import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import call, patch

import httpx2
from huggingface_hub import HfApi, constants
from huggingface_hub.utils import _telemetry

SCRIPTS = Path(__file__).resolve().parents[3] / "scripts/docker/huggingface/llamacpp"
with patch.object(sys, "path", [str(SCRIPTS), *sys.path]):
    import hf_telemetry


class TestTelemetry(unittest.TestCase):
    def setUp(self):
        self.addCleanup(importlib.reload, constants)
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "HF_ENABLE_TELEMETRY": "1",
                    "HF_DLC_VERSION": "1.2.0-1",
                    "LLAMACPP_VERSION": "1.2.0",
                    "SAGEMAKER_BIND_TO_PORT": "9090",
                    "AWS_REGION": "us-east-1",
                    "HF_TOKEN": "secret-token",
                },
                clear=True,
            )
        )
        importlib.reload(constants)
        self.lookup = self.enterContext(patch.object(HfApi, "model_info"))
        self.emit = self.enterContext(patch("huggingface_hub.utils.send_telemetry"))
        self.connect = self.enterContext(patch.object(hf_telemetry, "HTTPConnection"))
        self.gpu = self.enterContext(patch.object(hf_telemetry.subprocess, "check_output"))
        self.gpu.side_effect = FileNotFoundError

    def test_no_calls_without_opt_in_or_when_disabled(self):
        settings = [{}, {"HF_ENABLE_TELEMETRY": "0"}, {"HF_ENABLE_TELEMETRY": "true"}]
        for key in (
            "HF_HUB_DISABLE_TELEMETRY",
            "DO_NOT_TRACK",
            "DISABLE_TELEMETRY",
            "HF_HUB_OFFLINE",
            "TRANSFORMERS_OFFLINE",
            "OPT_OUT_TRACKING",
            "WORKER_INDEX",
            "NODE_RANK",
            "RANK",
        ):
            settings.append({"HF_ENABLE_TELEMETRY": "1", key: "1"})
        for env in settings:
            with self.subTest(env=env), patch.dict(os.environ, env, clear=True):
                importlib.reload(constants)
                with hf_telemetry.lifecycle("customer/private", 9090):
                    pass
                self.lookup.assert_not_called()
                self.connect.assert_not_called()
                self.gpu.assert_not_called()
                self.emit.assert_not_called()

    def test_public_model_ready_and_periodic_pings(self):
        self.lookup.return_value = SimpleNamespace(
            private=False, config={"architectures": ["LlamaForCausalLM"]}
        )
        self.gpu.side_effect = None
        self.gpu.return_value = "NVIDIA L4\nNVIDIA L4\n"
        connection = self.connect.return_value
        connection.getresponse.side_effect = [
            ConnectionRefusedError,
            nullcontext(SimpleNamespace(status=503)),
            nullcontext(SimpleNamespace(status=200)),
        ]
        ping = Event()

        def observe(**payload):
            if payload["user_agent"]["event"] == "ping":
                ping.set()

        self.emit.side_effect = observe
        with (
            patch.object(hf_telemetry, "_POLL_SECONDS", 0),
            patch.object(hf_telemetry, "_PING_SECONDS", 0.01),
            hf_telemetry.lifecycle("org/public-GGUF", 9090),
        ):
            self.assertTrue(ping.wait(2))

        self.assertEqual(self.connect.call_args_list, [call("127.0.0.1", 9090, timeout=1)] * 3)
        self.assertEqual(connection.request.call_args_list, [call("GET", "/ping")] * 3)
        self.lookup.assert_called_once_with(
            "org/public-GGUF", token=False, timeout=2, expand=["private", "config"]
        )
        payloads = [c.kwargs for c in self.emit.call_args_list]
        events = [p["user_agent"]["event"] for p in payloads]
        self.assertEqual(events[:2], ["start", "ready"])
        self.assertEqual(set(events[2:-1]), {"ping"})
        self.assertEqual(events[-1], "stop")
        self.assertEqual(len({p["user_agent"]["session_id"] for p in payloads}), 1)
        self.assertNotIn("secret-token", str(payloads))
        for payload in payloads:
            fields = payload["user_agent"]
            self.assertEqual(payload["topic"], f"aws-containers/llamacpp/{fields['event']}")
            self.assertEqual(payload["library_name"], "aws-containers")
            self.assertEqual(payload["library_version"], "1.2.0")
            self.assertEqual(fields["engine"], "llamacpp")
            self.assertEqual(fields["engine_version"], "1.2.0")
            self.assertEqual(fields["dlc"], "huggingface-llamacpp")
            self.assertEqual(fields["dlc_version"], "1.2.0-1")
            self.assertEqual(fields["service"], "sagemaker")
            self.assertEqual(fields["region"], "us-east-1")
            self.assertEqual(fields["gpu"], "NVIDIA_L4")
            self.assertEqual(fields["gpu_count"], "2")
            self.assertEqual(fields["model_id"], "org--public-GGUF")
            self.assertEqual(fields["model_arch"], "LlamaForCausalLM")
            if fields["event"] != "start":
                self.assertEqual(fields["startup_s"], payloads[1]["user_agent"]["uptime_s"])
            if fields["event"] == "ping":
                self.assertEqual(fields["ping_interval_s"], "0.01")

    def test_private_or_unverified_models_remain_anonymous(self):
        for result in (
            SimpleNamespace(private=True, config={"model_type": "private-arch"}),
            SimpleNamespace(private=None, config={"model_type": "private-arch"}),
            TimeoutError,
            httpx2.ConnectTimeout("unavailable"),
        ):
            with self.subTest(result=result):
                self.lookup.side_effect = [result]
                self.emit.reset_mock()
                with hf_telemetry.lifecycle("customer/proprietary", 9090):
                    pass
                self.assertIs(self.lookup.call_args.kwargs["token"], False)
                self.assertTrue(self.emit.called)
                for event in self.emit.call_args_list:
                    fields = event.kwargs["user_agent"]
                    self.assertEqual(fields["model_source"], "hub")
                    self.assertEqual(fields["model_id"], "custom")
                    self.assertNotIn("customer", str(event))
                    self.assertNotIn("proprietary", str(event))
                    self.assertNotIn("private-arch", str(event))

    def test_failed_local_start_preserves_error_and_bounds_shutdown(self):
        polled, release, drained = Event(), Event(), Event()

        def unavailable():
            polled.set()
            raise ConnectionRefusedError

        def drain():
            release.wait(3)
            drained.set()

        self.connect.return_value.getresponse.side_effect = unavailable
        with (
            patch.object(_telemetry._TELEMETRY_QUEUE, "join", drain),
            patch.object(hf_telemetry, "_SHUTDOWN_SECONDS", 0.05),
        ):
            try:
                with self.assertRaisesRegex(RuntimeError, "server failed"):
                    with hf_telemetry.lifecycle(None, 9090):
                        self.assertTrue(polled.wait(2))
                        raise RuntimeError("server failed")
                self.assertFalse(drained.is_set())
            finally:
                release.set()
                self.assertTrue(drained.wait(2))
        self.lookup.assert_not_called()
        fields = [c.kwargs["user_agent"] for c in self.emit.call_args_list]
        self.assertEqual([f["event"] for f in fields], ["start", "stop"])
        self.assertEqual(fields[0]["model_source"], "local")
        self.assertEqual(fields[0]["gpu_count"], "0")
        self.assertNotIn("startup_s", fields[-1])


if __name__ == "__main__":
    unittest.main()
