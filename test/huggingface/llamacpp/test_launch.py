import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[3] / "scripts/docker/huggingface/llamacpp"
with patch.object(sys, "path", [str(SCRIPTS), *sys.path]):
    import gguf_model
    import serve


class TestLaunch(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def launch(self, env):
        flags = serve._settings(env)
        path, repo = serve._source(env, flags, self.directory)
        return serve._command(env, flags, path, repo, 8080)

    def test_artifact_wins_over_hf_model_id(self):
        folder = self.directory / "weights"
        folder.mkdir()
        for name in ("mmproj-f16.gguf", "m-00001-of-00002.gguf", "m-00002-of-00002.gguf"):
            (folder / name).touch()
        env = {"HF_MODEL_ID": "org/another", "LLAMA_ARG_HF_FILE": "other.gguf"}
        self.launch(env)
        self.assertEqual(env["LLAMA_ARG_MODEL"], str(folder / "m-00001-of-00002.gguf"))
        self.assertNotIn("LLAMA_ARG_HF_FILE", env)
        self.assertNotIn("LLAMA_ARG_ALIAS", env)
        self.assertNotIn("LLAMA_ARG_HF_REPO", env)

    def test_ambiguous_artifact_requires_explicit_path(self):
        for name in ("a.gguf", "b.gguf"):
            (self.directory / name).touch()
        with self.assertRaisesRegex(ValueError, "SM_LLAMACPP_MODEL"):
            self.launch({})
        path = str(self.directory / "b.gguf")
        env = {"SM_LLAMACPP_MODEL": path, "HF_MODEL_ID": "org/repo"}
        self.launch(env)
        self.assertEqual(env["LLAMA_ARG_MODEL"], path)

    def test_legacy_hub_and_native_flags(self):
        env = {
            "SM_LLAMACPP_HF_REPO": "org/model:Q8_0",
            "LLAMA_ARG_HF_FILE": "weights/q8.gguf",
            "SM_LLAMACPP_HF_TOKEN": "private-value",
            "SM_LLAMACPP_CTX_SIZE": "8192",
            "SM_LLAMACPP_CHAT_TEMPLATE": "a b",
            "SM_LLAMACPP_JINJA": "true",
            "SM_LLAMACPP_VERBOSE": "false",
            "SM_LLAMACPP_PORT": "5555",
            "LLAMA_ARG_PORT": "6666",
        }
        args = self.launch(env)
        self.assertEqual(env["LLAMA_ARG_HF_REPO"], "org/model:Q8_0")
        self.assertEqual(env["LLAMA_ARG_ALIAS"], "org/model")
        self.assertEqual(env["LLAMA_ARG_HF_FILE"], "weights/q8.gguf")
        self.assertNotIn("private-value", args)
        self.assertEqual(env["HF_TOKEN"], "private-value")
        self.assertEqual(args[args.index("--ctx-size") + 1], "8192")
        self.assertEqual(args[args.index("--chat-template") + 1], "a b")
        self.assertIn("--jinja", args)
        self.assertNotIn("--verbose", args)
        self.assertEqual(args.count("--port"), 1)
        self.assertEqual(args[args.index("--port") + 1], "8080")
        self.assertNotIn("LLAMA_ARG_PORT", env)

    def test_explicit_alias_wins(self):
        env = {"LLAMA_ARG_HF_REPO": "org/model", "LLAMA_ARG_ALIAS": "custom"}
        self.launch(env)
        self.assertEqual(env["LLAMA_ARG_ALIAS"], "custom")
        env = {"SM_LLAMACPP_HF_REPO": "org/model", "SM_LLAMACPP_ALIAS": "custom"}
        args = self.launch(env)
        self.assertEqual(args[args.index("--alias") + 1], "custom")
        self.assertNotIn("LLAMA_ARG_ALIAS", env)

    def test_reject_conflicting_sources_and_missing_model(self):
        with self.assertRaisesRegex(ValueError, "not both"):
            self.launch({"SM_LLAMACPP_MODEL": "/m.gguf", "LLAMA_ARG_HF_REPO": "org/repo"})
        with self.assertRaisesRegex(ValueError, "HF_MODEL_ID"):
            self.launch({})

    def test_pinned_snapshot_selects_only_shards_and_projector(self):
        first = "q/m-Q4_K_M-00001-of-00002.gguf"
        second = "q/m-Q4_K_M-00002-of-00002.gguf"
        files = [first, second, "q/mmproj-f16.gguf", "mmproj.gguf", "m-Q8_0.gguf"]
        ref = SimpleNamespace(resolved="a" * 40)
        with (
            patch.object(gguf_model.HfApi, "resolve_revision", return_value=ref) as resolve,
            patch.object(
                gguf_model,
                "get_cached_repo_tree",
                return_value=[SimpleNamespace(path=p) for p in files],
            ),
            patch.object(gguf_model, "snapshot_download", return_value="/cache") as download,
        ):
            env = {"HF_MODEL_ID": "org/model", "HF_REVISION": "stable", "LLAMA_ARG_OFFLINE": "1"}
            self.launch(env)
        resolve.assert_called_once_with("org/model", revision="stable", local_files_only=True)
        download.assert_called_once_with(
            "org/model",
            revision=ref,
            allow_patterns=[first, second, "q/mmproj-f16.gguf"],
            local_files_only=True,
        )
        self.assertEqual(env["LLAMA_ARG_MODEL"], f"/cache/{first}")
        self.assertEqual(env["LLAMA_ARG_ALIAS"], "org/model")
        self.assertEqual(env["LLAMA_ARG_MMPROJ"], "/cache/q/mmproj-f16.gguf")
        self.assertNotIn("LLAMA_ARG_HF_REPO", env)

    def test_ambiguous_quant_and_malformed_shards(self):
        files = {"m-Q8_0.gguf", "m-BF16.gguf", "mmproj-f16.gguf"}
        for quant in ("", "F16"):
            with self.assertRaisesRegex(ValueError, "LLAMA_ARG_HF_FILE"):
                gguf_model._select(files, None, quant)
        self.assertEqual(gguf_model._select(files, None, "q8_0"), "m-Q8_0.gguf")
        self.assertEqual(gguf_model._select(files, "m-BF16.gguf", "Q8_0"), "m-BF16.gguf")
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            gguf_model._shards("m-00001-of-00002.gguf", {"m-00001-of-00002.gguf", "other.gguf"})
        with self.assertRaisesRegex(ValueError, "first shard"):
            gguf_model._select({"m-00002-of-00002.gguf"}, "m-00002-of-00002.gguf", "")
