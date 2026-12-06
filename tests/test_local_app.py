#!/usr/bin/env python3

import base64
import http.client
import importlib.util
import io
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import struct
import sys
import tempfile
import threading
import time
import traceback
import unittest
import zipfile
from unittest import mock
from urllib.parse import urlsplit


APP_PATH = Path(sys.argv.pop(1)).resolve()
spec = importlib.util.spec_from_file_location("vrambridge_app", APP_PATH)
assert spec is not None and spec.loader is not None
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)

HYBRID_METADATA = {
    "general.architecture": "gpt-oss", "general.file_type": 38,
    "gpt-oss.block_count": 36, "gpt-oss.embedding_length": 2880,
    "gpt-oss.feed_forward_length": 2880, "gpt-oss.expert_count": 128,
    "gpt-oss.expert_used_count": 4,
}

MTP_METADATA = {
    "general.architecture": "qwen4exp", "general.file_type": 2,
    "qwen4exp.block_count": 2, "qwen4exp.embedding_length": 2560,
    "qwen4exp.expert_count": 512, "qwen4exp.expert_used_count": 10,
    "qwen4exp.expert_feed_forward_length": 640, "qwen4exp.vocab_size": 151936,
}


def write_metadata(path, metadata):
    def string(value):
        raw = value.encode()
        return struct.pack("<Q", len(raw)) + raw
    entries = []
    for key, value in metadata.items():
        if isinstance(value, list):
            kind, raw = 9, struct.pack("<IQ", 4, len(value)) + b"".join(struct.pack("<I", item) for item in value)
        else:
            kind, raw = (8, string(value)) if isinstance(value, str) else (4, struct.pack("<I", value))
        entries.append(string(key) + struct.pack("<I", kind) + raw)
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(entries)) + b"".join(entries))


class LocalAppTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name).resolve()
        self.backend = self.root / "llama-server.py"
        shutil.copyfile(Path(__file__).with_name("fake_llama_server.py"), self.backend)
        self.backend.chmod(0o755)
        self.model = self.root / "model with spaces.gguf"
        self.model.write_bytes(b"GGUF-test-model")
        self.runtime = app.Runtime(str(self.backend))
        self.server = app.AppServer(("127.0.0.1", 0), self.runtime)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.port = self.server.server_address[1]

    def tearDown(self):
        self.runtime.stop(closing=True)
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=3)
        self.temporary.cleanup()

    def configure_strata(self, model, context=8192):
        write_metadata(model, {**HYBRID_METADATA, "gpt-oss.context_length": context})
        configuration = self.root / "strata-config.json"
        configuration.write_text("{}")

        def identity(path):
            info = path.stat()
            return {"path": str(path), "size": info.st_size, "mtime_ns": info.st_mtime_ns}

        profile = self.root / "strata-profile.json"
        profile.write_text(json.dumps({
            "schema_version": 1, "executable": str(self.backend), "configuration": str(configuration),
            "model": identity(model), "minimum_vram_mib": 14336, "maximum_context": 16384,
            "cache_mib": 4096, "cache_slots": 128, "build_files": [identity(self.backend), identity(configuration)],
            "qualification_sha256": "0" * 64}))
        self.runtime.strata = app._strata.Installation(profile)
        self.runtime.native_cache_available = False

    def configure_hy4(self):
        executable = self.root / "llama-server-hy4.py"
        shutil.copyfile(self.backend, executable)
        runtime = app.Runtime(str(self.backend), hy4_executable=executable)
        self.addCleanup(runtime.stop, closing=True)
        return runtime, executable

    @unittest.skipUnless(sys.platform == "linux", "Optional Hy4 CUDA backend is Linux-only.")
    def test_hy4_opt_in_routes_by_architecture_and_preserves_legacy_commands(self):
        runtime, executable = self.configure_hy4()
        model = self.root / "arbitrary.gguf"
        write_metadata(model, {"general.architecture": "hy_v4_flash"})
        self.assertEqual(runtime.precheck({"model": str(model)})["automatic"]["execution_profile"], "hy4-standard")
        for extra in ({"execution_mode": "hybrid"}, {"placement": "cpu"}, {"context": 32768},
                      {"fit_target_mib": 1024}, {"expert_cache_mib": 4096}):
            with self.assertRaises(app.AppError):
                runtime.load({"model": str(model), **extra})
        runtime.load({"model": str(model), "execution_mode": "auto"})
        deadline = time.monotonic() + 6
        while runtime.status()["state"] == "loading" and time.monotonic() < deadline:
            time.sleep(.025)
        status = runtime.status()
        self.assertEqual(status["state"], "ready", status["logs"])
        self.assertTrue(status["hy4_verified"])
        self.assertEqual(status["context"], 16384)
        self.assertEqual(status["fit_target_mib"], 2048)
        self.assertEqual(runtime.executable, str(executable))
        runtime.stop()
        self.assertEqual(runtime.executable, str(self.backend))
        for architecture in ("qwen3moe", "qwen4exp", "gpt-oss"):
            # A misleading filename must not affect engine selection.
            legacy = self.root / f"Hy4-{architecture}.gguf"
            write_metadata(legacy, {"general.architecture": architecture})
            commands = []
            for candidate in (self.runtime, runtime):
                candidate.load({"model": str(legacy), "context": 8192})
                command = candidate.process.args.copy()
                for flag in ("--api-key", "--port"):
                    command[command.index(flag) + 1] = "[dynamic]"
                commands.append(command)
                self.assertFalse(candidate.status()["hy4_active"])
                candidate.stop()
            self.assertEqual(*commands)

    @unittest.skipUnless(sys.platform == "linux", "Optional Hy4 CUDA backend is Linux-only.")
    def test_hy4_missing_engram_marker_fails_without_fallback(self):
        runtime, executable = self.configure_hy4()
        model = self.root / "hy4-missing-engram.gguf"
        write_metadata(model, {"general.architecture": "hy_v4_flash"})
        with mock.patch.object(app, "SPECULATION_VERIFICATION_TIMEOUT", .25):
            runtime.load({"model": str(model)})
            deadline = time.monotonic() + 6
            while runtime.status()["state"] in ("loading", "stopping") and time.monotonic() < deadline:
                time.sleep(.025)
        status = runtime.status()
        self.assertEqual(status["state"], "error", status["logs"])
        self.assertIn("engram", status["error"])
        self.assertFalse(status["hy4_verified"])
        self.assertEqual(runtime.executable, str(executable))

    @unittest.skipUnless(sys.platform == "linux", "Optional Hy4 CUDA backend is Linux-only.")
    def test_hy4_auto_tune_remembers_the_choice_for_only_its_backend_identity(self):
        _, executable = self.configure_hy4()
        self.runtime.hy4_executable = str(executable)
        model = self.root / "tuning-hy4.gguf"
        write_metadata(model, {"general.architecture": "hy_v4_flash", "hy_v4_flash.context_length": 1048576})
        code, _, body = self.request("POST", "/api/v1/tuning/start",
                                     {"model": str(model), "confirm": True})
        self.assertEqual(code, 202, body)
        report = self.wait_tuning("completed")
        settings = [trial["settings"] for trial in report["trials"]]
        self.assertEqual([entry["context"] for entry in settings], [8192, 16384])
        self.assertTrue(all(entry["fit_target_mib"] == 2048 and entry["execution_mode"] == "standard"
                            for entry in settings))
        machine = self.server._machine()
        self.assertIsNone(self.server.choices.lookup(model, "f16", machine))
        self.assertIsNotNone(self.server.choices.lookup(model, "f16", self.runtime.hy4_machine(machine)))
        self.runtime.stop()
        self.runtime.load({"model": str(model), "execution_mode": "auto"})
        status = self.wait_state("ready")
        self.assertTrue(status["hy4_verified"])
        self.assertEqual(status["engine_source"], "measured")

    def configure_causal(self, model):
        write_metadata(model, {"general.architecture": app._causal.ARCHITECTURE,
                               f"{app._causal.ARCHITECTURE}.context_length": 131072})
        directory = self.root / "causal-bin"
        directory.mkdir()
        shutil.copyfile(self.backend, directory / "llama-server")
        (directory / "llama-server").chmod(0o755)
        components = {}
        for name in app._causal.COMPONENTS:
            path = directory / name
            if name != "llama-server":
                path.write_bytes(name.encode())
            components[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        profile = self.root / "causal-profile.json"
        profile.write_text(json.dumps({"schema_version": 1, "backend_dir": str(directory), "model": str(model)}))
        patches = (
            mock.patch.object(app._causal, "COMPONENTS", components),
            mock.patch.object(app._causal, "MODEL_SHA256", hashlib.sha256(model.read_bytes()).hexdigest()),
            mock.patch.object(app._causal, "cpu_model", return_value=app._causal.CPU_MODEL),
            mock.patch.object(app._causal, "driver_version", return_value=app._causal.DRIVER_VERSION),
            mock.patch.object(app._causal.platform, "machine", return_value="x86_64"),
            mock.patch.object(app._causal, "native_cannot_load", return_value=True),
            mock.patch.object(app, "available_cpus", return_value=set(range(32))),
            mock.patch.object(self.server.tuner, "cpu_threads", return_value=16),
        )
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.runtime.causal = app._causal.Installation(profile)
        self.runtime.causal.verify_mappings = mock.Mock()
        self.runtime.machine = lambda: {"platform": "Linux", "gpus": [
            {"name": app._causal.GPU_MODEL, "vram_total_bytes": 16 * 1024**3}]}

    @unittest.skipUnless(sys.platform == "linux", "The qualified provider is Linux-only.")
    def test_automatic_causal_provider_requires_execution_and_restores_standard(self):
        model = self.root / "causal.gguf"
        self.configure_causal(model)
        state = self.load(model=str(model), execution_mode="auto", context=16384)
        self.assertTrue(state["causal_verified"])
        self.assertEqual(state["execution_profile_id"], "causal-single-token")
        self.assertEqual(state["context"], 16384)
        self.assertEqual((state["cpu_threads"], state["batch_threads"]), (8, 16))
        self.assertGreaterEqual(self.runtime.causal.verify_mappings.call_count, 2)
        self.runtime.stop()
        self.assertFalse(self.runtime.status()["causal_active"])
        self.assertEqual(self.runtime.executable, str(self.backend))
        self.assertFalse(self.load()["causal_active"])

    @unittest.skipUnless(sys.platform == "linux", "The qualified provider is Linux-only.")
    def test_causal_missing_or_early_execution_marker_fails_closed(self):
        for name in ("causal-no-markers", "causal-early-marker"):
            with self.subTest(name=name):
                model = self.root / f"{name}.gguf"
                if self.runtime.causal.data is None:
                    self.configure_causal(model)
                else:
                    write_metadata(model, {"general.architecture": app._causal.ARCHITECTURE,
                                           f"{app._causal.ARCHITECTURE}.context_length": 131072})
                    self.runtime.causal.data["model"] = str(model)
                with mock.patch.object(app, "SPECULATION_VERIFICATION_TIMEOUT", 0.3):
                    code, _, _ = self.request("POST", "/api/v1/model/load",
                                              {"model": str(model), "execution_mode": "causal", "context": 4096})
                    self.assertEqual(code, 202)
                    state = self.wait_state("error")
                    self.assertFalse(state["causal_verified"])
                    self.runtime.stop()

    @unittest.skipUnless(sys.platform == "linux", "The qualified provider is Linux-only.")
    def test_causal_rejects_wrong_runtime_context_cache_microbatch_and_placement(self):
        names = ("causal-wrong-microbatch", "causal-wrong-context", "causal-wrong-cache", "causal-no-gpu")
        for name in names:
            with self.subTest(name=name):
                model = self.root / f"{name}.gguf"
                if self.runtime.causal.data is None:
                    self.configure_causal(model)
                else:
                    write_metadata(model, {"general.architecture": app._causal.ARCHITECTURE,
                                           f"{app._causal.ARCHITECTURE}.context_length": 131072})
                    self.runtime.causal.data["model"] = str(model)
                with mock.patch.object(app, "SPECULATION_VERIFICATION_TIMEOUT", 0.3):
                    code, _, _ = self.request("POST", "/api/v1/model/load",
                                              {"model": str(model), "execution_mode": "causal", "context": 4096})
                    self.assertEqual(code, 202)
                    state = self.wait_state("error")
                    self.assertFalse(state["causal_verified"])
                    self.assertIsNotNone(self.runtime.process.poll())
                    self.runtime.stop()

    @unittest.skipUnless(sys.platform == "linux", "The qualified provider is Linux-only.")
    def test_causal_rejects_wrong_library_mappings_without_fallback(self):
        model = self.root / "causal-bad-mapping.gguf"
        self.configure_causal(model)
        self.runtime.causal.verify_mappings.side_effect = ValueError("unbound library")
        code, _, _ = self.request("POST", "/api/v1/model/load",
                                  {"model": str(model), "execution_mode": "causal", "context": 4096})
        self.assertEqual(code, 202)
        state = self.wait_state("error")
        self.assertIn("library verification failed", state["error"])
        self.assertIsNotNone(self.runtime.process.poll())

    @unittest.skipUnless(sys.platform == "linux", "The qualified provider is Linux-only.")
    def test_causal_rejects_unqualified_overrides_before_starting(self):
        model = self.root / "causal-overrides.gguf"
        self.configure_causal(model)
        for override in ({"kv_cache_type": "q8_0"}, {"placement": "cpu"}, {"expert_cache_mib": 1024},
                         {"cpu_threads": 4}, {"context": 131073}):
            with self.subTest(override=override):
                code, _, _ = self.request("POST", "/api/v1/model/load",
                                          {"model": str(model), "execution_mode": "causal", **override})
                self.assertEqual(code, 400)
                self.assertEqual(self.runtime.status()["state"], "stopped")

    @unittest.skipUnless(sys.platform == "linux", "The qualified provider is Linux-only.")
    def test_auto_tune_measures_remembers_and_reloads_when_native_cannot_load(self):
        model = self.root / "causal-tuning.gguf"
        self.configure_causal(model)
        self.runtime.native_cache_available = False
        self.runtime.preferred_context = 4096
        self.server._gpu_identity = lambda: [{"name": app._causal.GPU_MODEL,
                                               "vram_total_bytes": 16 * 1024**3}]
        self.runtime.machine = self.server._machine
        code, _, body = self.request("POST", "/api/v1/tuning/start",
                                     {"model": str(model), "context": 4096, "confirm": True})
        self.assertEqual(code, 202, body)
        report = self.wait_tuning("completed")
        self.assertEqual(report["recommendation"]["settings"]["execution_mode"], "causal")
        self.assertFalse(report["trials"][0]["capacity_passed"])
        self.assertTrue(report["trials"][1]["capacity_passed"])
        choice = self.server.choices.lookup(model, "f16", self.server._machine())
        self.assertEqual(choice["profile_id"], "causal-single-token")
        self.assertTrue(self.runtime.status()["causal_verified"])

    def test_model_library_catalog_requires_explicit_curated_download(self):
        code, _, body = self.request("GET", "/api/v1/models/library")
        self.assertEqual(code, 200)
        catalog = json.loads(body)
        self.assertTrue(catalog["models"])
        for model in catalog["models"]:
            files = model.get("files", [model])
            self.assertTrue(files)
            self.assertEqual(model["size"], sum(file["size"] for file in files))
            self.assertTrue(all(file["size"] > 0 and len(file["sha256"]) == 64 for file in files))
        for data in ({"model": "not-listed", "directory": str(self.root), "confirm": True},
                     {"model": catalog["models"][0]["id"], "directory": str(self.root), "confirm": False}):
            code, _, _ = self.request("POST", "/api/v1/models/download", data)
            self.assertEqual(code, 400)
        self.assertFalse(self.server.model_library.snapshot()["active"])
        code, _, _ = self.request("GET", "/api/v1/models/library?directory=relative")
        self.assertEqual(code, 400)

    def test_model_library_discovers_real_metadata_and_first_shard(self):
        model = self.root / "clover-00001-of-00002.gguf"
        write_metadata(model, {"general.architecture": "clover_moe"})
        (self.root / "clover-00002-of-00002.gguf").write_bytes(b"GGUFshard")
        code, _, body = self.request("POST", "/api/v1/models/discover", {"directory": str(self.root)})
        self.assertEqual(code, 202, body)
        self.server.model_library.scan_worker.join(timeout=5)
        code, _, body = self.request("GET", "/api/v1/models/library?directory=" + str(self.root))
        self.assertEqual(code, 200)
        state = json.loads(body)["discovery"]
        row = next(item for item in state["models"] if item["name"] == model.name)
        self.assertEqual(row["architecture"], "clover_moe")
        self.assertIn("default installer backend", row["note"])
        self.assertEqual(row["missing_shards"], [])
        self.assertFalse(any(item["name"].endswith("-00002-of-00002.gguf") for item in state["models"]))

    @unittest.skipUnless(sys.platform == "linux", "The qualified provider is Linux-only.")
    def test_model_library_reports_bound_provider_without_claiming_runtime_verification(self):
        model = self.root / "locally-bound.gguf"
        self.configure_causal(model)
        code, _, _ = self.request("POST", "/api/v1/models/discover", {"directory": str(self.root)})
        self.assertEqual(code, 202)
        self.server.model_library.scan_worker.join(timeout=5)
        row = next(item for item in self.server.model_library.discovery()["models"] if item["path"] == str(model))
        self.assertIn("provider is registered", row["note"])
        self.assertIn("runtime verification", row["note"])

    @unittest.skipUnless(sys.platform == "linux", "The qualified provider is Linux-only.")
    def test_precheck_reports_registered_provider_as_an_unverified_candidate(self):
        model = self.root / "precheck-bound.gguf"
        self.configure_causal(model)
        code, _, body = self.request("POST", "/api/v1/model/precheck", {"model": str(model)})
        self.assertEqual(code, 200)
        result = json.loads(body)
        self.assertEqual(result["automatic"]["execution_profile"], "provider-candidate")
        self.assertIn("verification", result["automatic"]["reason"])

    def test_model_library_download_and_picker_through_api(self):
        content = b"GGUF fixture"
        model = {"id": "test", "name": "Fixture", "repo": "publisher/repo", "revision": "a" * 40,
                 "filename": "test.gguf", "size": len(content), "sha256": hashlib.sha256(content).hexdigest(),
                 "license": "MIT", "gain": None, "evidence": "fixture"}
        self.server.model_library.catalog = {"test": model}
        opener = mock.Mock()
        opener.open.return_value = io.BytesIO(content)
        with mock.patch("synapse_app.model_library.urllib.request.build_opener", return_value=opener), \
                mock.patch("synapse_app.model_library.shutil.disk_usage") as disk:
            disk.return_value.free = 2 * 1024**3
            code, _, body = self.request("POST", "/api/v1/models/download",
                                         {"model": "test", "directory": str(self.root), "confirm": True})
            self.assertEqual(code, 202, body)
            self.server.model_library.worker.join(timeout=5)
        code, _, body = self.request("GET", "/api/v1/models/library?directory=" + str(self.root))
        self.assertEqual(code, 200)
        listing = json.loads(body)
        self.assertEqual(listing["download"]["state"], "completed")
        self.assertTrue(listing["models"][0]["installed"])
        self.assertEqual(Path(listing["models"][0]["path"]).read_bytes(), content)

    def test_shared_context_default_applies_to_each_model_and_respects_limits(self):
        self.runtime.preferred_context = 131072
        write_metadata(self.model, {**HYBRID_METADATA, "gpt-oss.context_length": 262144})
        state = self.load()
        self.assertEqual(state["context"], 131072)
        self.runtime.stop()
        other = self.root / "limited.gguf"
        write_metadata(other, {**HYBRID_METADATA, "gpt-oss.context_length": 32768})
        state = self.load(model=str(other))
        self.assertEqual(state["context"], 32768)
        self.assertIn("advertised", state["context_warning"])
        self.runtime.stop()
        self.assertEqual(self.load(model=str(other), context=8192)["context"], 8192)

    def test_shared_context_tuning_is_fixed_and_does_not_reuse_shorter_contexts(self):
        self.runtime.preferred_context = 131072
        self.runtime.native_cache_available = False
        write_metadata(self.model, {**HYBRID_METADATA, "gpt-oss.context_length": 131072})
        code, _, body = self.request("POST", "/api/v1/tuning/start", {"model": str(self.model), "confirm": True})
        self.assertEqual(code, 202, body)
        report = self.wait_tuning("completed")
        self.assertEqual(report["target_context"], 131072)
        self.assertTrue(all(trial["settings"]["context"] == 131072 for trial in report["trials"]))
        self.assertEqual(self.runtime.status()["context"], 131072)

    def test_require_hybrid_uses_profile_context_instead_of_shared_default(self):
        self.hybrid_runtime(hybrid_generic=True, hybrid_context=2048, hybrid_cache_mib=64,
                            hybrid_generic_cache_mib=32)
        self.runtime.preferred_context = 4096
        for metadata, cache in ((HYBRID_METADATA, 64), (MTP_METADATA, 32)):
            with self.subTest(architecture=metadata["general.architecture"]):
                write_metadata(self.model, metadata)
                expected = self.precheck()["required_hybrid"]
                state = self.load(execution_mode="hybrid")
                self.assertEqual(state["context"], expected["context"])
                self.assertEqual(state["context"], 2048)
                self.assertEqual(state["expert_cache_mib"], cache)
                self.assertTrue(state["hybrid_verified"])
                self.assertEqual(self.runtime.preferred_context, 4096)
                self.runtime.stop()
                code, _, _ = self.request("POST", "/api/v1/model/load",
                                         {"model": str(self.model), "execution_mode": "hybrid", "context": 4096})
                self.assertEqual(code, 400)
        self.assertEqual(self.load(execution_mode="auto")["context"], 4096)
        self.assertFalse(self.runtime.status()["hybrid_active"])

    @unittest.skipUnless(sys.platform == "linux", "Strata qualification is Linux-only.")
    def test_strata_auto_tune_verifies_remembers_and_reloads_the_provider(self):
        model = self.root / "tuning-strata-fast.gguf"
        self.configure_strata(model)
        hardware = {"platform": "Linux", "gpus": [{"name": "NVIDIA fixture", "vram_total_bytes": 16 * 1024**3}]}
        with mock.patch.object(self.server.tuner, "hardware", return_value=hardware):
            code, _, body = self.request("POST", "/api/v1/tuning/start", {"model": str(model), "confirm": True})
            self.assertEqual(code, 202, body)
            report = self.wait_tuning("completed")
        self.assertEqual(report["recommendation"]["settings"]["execution_mode"], "strata")
        choice = self.server.choices.lookup(model, "f16", self.server._machine())
        self.assertEqual(choice["profile_id"], "strata-mtp")
        self.runtime.stop()
        status = self.load(model=str(model), execution_mode="auto")
        self.assertTrue(status["strata_verified"])
        self.assertEqual(status["backend_kind"], "strata")
        self.assertEqual(status["execution_profile_id"], "strata-mtp")
        self.assertEqual(status["execution_mode"], "auto")

    @unittest.skipUnless(sys.platform == "linux", "Strata qualification is Linux-only.")
    def test_strata_missing_activation_fails_without_native_fallback(self):
        model = self.root / "strata-no-markers.gguf"
        self.configure_strata(model)
        with mock.patch.object(app, "SPECULATION_VERIFICATION_TIMEOUT", 0.1):
            code, _, body = self.request("POST", "/api/v1/model/load",
                                         {"model": str(model), "execution_mode": "strata", "context": 4096})
            self.assertEqual(code, 202, body)
            state = self.wait_state("error")
        self.assertFalse(state["strata_verified"])
        self.assertIn("fallback", state["error"])
        self.assertIsNotNone(self.runtime.process.poll())

    @unittest.skipUnless(sys.platform == "linux", "Strata qualification is Linux-only.")
    def test_standard_only_tuning_does_not_enable_strata(self):
        model = self.root / "tuning-strata-fast.gguf"
        self.configure_strata(model)
        hardware = {"platform": "Linux", "gpus": [{"name": "NVIDIA fixture", "vram_total_bytes": 16 * 1024**3}]}
        with mock.patch.object(self.server.tuner, "hardware", return_value=hardware):
            code, _, body = self.request("POST", "/api/v1/tuning/start",
                                         {"model": str(model), "confirm": True, "include_hybrid": False})
            self.assertEqual(code, 202, body)
            report = self.wait_tuning("completed")
        self.assertFalse(report["strata_candidate"])
        self.assertFalse(self.runtime.status()["strata_active"])
        self.assertTrue(all(trial["settings"]["execution_mode"] == "standard" for trial in report["trials"]))

    @unittest.skipUnless(sys.platform == "linux", "Strata qualification is Linux-only.")
    def test_strata_balanced_reports_its_supported_context_without_shortening_maximum(self):
        model = self.root / "tuning-strata-fast.gguf"
        self.configure_strata(model, context=32768)
        hardware = {"platform": "Linux", "gpus": [{"name": "NVIDIA fixture", "vram_total_bytes": 16 * 1024**3}]}
        with mock.patch.object(self.server.tuner, "hardware", return_value=hardware):
            for goal, expected_mode, expected_context in (("balanced", "strata", 16384),
                                                           ("maximum", "standard", 32768)):
                self.runtime.stop()
                code, _, body = self.request("POST", "/api/v1/tuning/start",
                                             {"model": str(model), "goal": goal, "confirm": True})
                self.assertEqual(code, 202, body)
                report = self.wait_tuning("completed")
                self.assertEqual(report["recommendation"]["settings"]["execution_mode"], expected_mode)
                self.assertEqual(report["recommendation"]["settings"]["context"], expected_context)

    def test_native_cache_refines_the_measured_fit_boundary(self):
        model = self.root / "tuning-native-cache-refine.gguf"
        write_metadata(model, {**HYBRID_METADATA, "gpt-oss.context_length": 8192})
        hardware = {"platform": "Linux", "gpus": [{"name": "NVIDIA fixture", "vram_total_bytes": 16 * 1024**3}]}
        with mock.patch.object(self.server.tuner, "hardware", return_value=hardware):
            code, _, body = self.request("POST", "/api/v1/tuning/start", {"model": str(model), "confirm": True})
            self.assertEqual(code, 202, body)
            report = self.wait_tuning("completed")
        self.assertEqual(report["recommendation"]["settings"]["expert_cache_mib"], 10240)
        self.assertTrue(self.runtime.status()["native_cache_verified"])
        if sys.platform == "linux":
            cached = [trial for trial in report["trials"] if trial.get("cache_statistics")]
            self.assertTrue(cached)
            self.assertIn("uploaded_mib", next(iter(cached[0]["cache_statistics"].values())))

    def request(self, method, path, data=None, headers=None, *, port=None):
        connection = http.client.HTTPConnection("127.0.0.1", self.port if port is None else port, timeout=5)
        try:
            supplied = {"Content-Type": "application/json"}
            supplied.update(headers or {})
            body = json.dumps(data) if data is not None else None
            connection.request(method, path, body=body, headers=supplied)
            response = connection.getresponse()
            return response.status, dict(response.getheaders()), response.read()
        finally:
            connection.close()

    def wait_state(self, wanted):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            status = self.runtime.status()
            if status["state"] == wanted:
                return status
            time.sleep(0.03)
        self.fail(f"Expected {wanted}: {self.runtime.status()}")

    def open_chat(self, prompt="hello", *, stream=False):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        connection.request("POST", "/v1/chat/completions",
                           json.dumps({"messages": [{"role": "user", "content": prompt}], "stream": stream}),
                           {"Content-Type": "application/json"})
        self.addCleanup(connection.close)
        return connection

    def wait_queued(self, count):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            if self.server.status()["chat_queued"] == count:
                return
            time.sleep(0.01)
        self.fail(f"Expected {count} queued requests: {self.server.status()}")

    def load(self, model=None, **extra):
        code, _, body = self.request("POST", "/api/v1/model/load",
                                    {"model": str(model or self.model), **extra})
        self.assertEqual(code, 202, body)
        self.assertEqual(json.loads(body)["state"], "loading")
        return self.wait_state("ready")

    def test_shutdown_stops_the_owned_backend_and_preserves_saved_settings(self):
        self.load()
        process = self.runtime.process
        saved = self.runtime.status()["saved_model_settings"]
        self.assertEqual(self.request("POST", "/api/v1/shutdown", {"force": True})[0], 400)
        code, _, body = self.request("POST", "/api/v1/shutdown", {})
        self.assertEqual(code, 202)
        self.assertEqual(json.loads(body), {"app_name": "SYNAPSE", "state": "stopping"})
        process.wait(timeout=5)
        self.thread.join(timeout=3)
        self.assertFalse(self.thread.is_alive())
        self.assertTrue(self.runtime.closed)
        self.assertTrue(self.server.stop_requested)
        self.assertIsNone(self.runtime.process)
        self.assertEqual(self.runtime.status()["saved_model_settings"], saved)

    def test_shutdown_cancels_active_and_queued_chats(self):
        self.load()
        process = self.runtime.process
        first = self.open_chat("wait", stream=True).getresponse()
        self.assertEqual(first.status, 200)
        queued = self.open_chat("continue")
        self.wait_queued(1)
        self.assertEqual(self.request("POST", "/api/v1/shutdown", {})[0], 202)
        process.wait(timeout=5)
        self.thread.join(timeout=3)
        response = queued.getresponse()
        self.assertEqual(response.status, 503)
        self.assertIn(b"model changed", response.read())
        first.close()
        self.assertFalse(self.thread.is_alive())

    def test_shutdown_cancels_auto_tune_without_restoring_a_model(self):
        model = self.root / "tuning-shutdown.gguf"
        write_metadata(model, {"general.architecture": "fixture", "fixture.context_length": 8192})
        started = threading.Event()

        def probe(runtime, context):
            started.set()
            self.server.tuner.cancelled.wait(3)
            raise app._tuning.Cancelled("Shutdown requested.")

        with mock.patch.object(self.server.tuner, "_probe", side_effect=probe):
            self.assertEqual(self.request("POST", "/api/v1/tuning/start",
                                         {"model": str(model), "confirm": True})[0], 202)
            self.assertTrue(started.wait(3))
            process = self.runtime.process
            self.assertEqual(self.request("POST", "/api/v1/shutdown", {})[0], 202)
            process.wait(timeout=5)
            self.thread.join(timeout=3)
            self.server.tuner.worker.join(timeout=3)
        self.assertFalse(self.server.tuner.worker.is_alive())
        self.assertIsNone(self.runtime.process)
        self.assertTrue(self.runtime.closed)

    def test_cli_stop_exits_the_app_with_a_loaded_model(self):
        process = subprocess.Popen(
            [sys.executable, str(APP_PATH), "--port", "0", "--no-browser", "--no-update-check",
             "--llama-server", str(self.backend), "--execution-mode", "standard"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            env={**os.environ, "XDG_CONFIG_HOME": str(self.root / "cli-config"), "HOME": str(self.root),
                 "LOCALAPPDATA": str(self.root / "cli-config")})
        try:
            line = process.stdout.readline()
            self.assertIn("http://127.0.0.1:", line)
            port = urlsplit(line.split(" ", 1)[1].strip()).port
            self.assertEqual(self.request("POST", "/api/v1/model/load",
                                         {"model": str(self.model)}, port=port)[0], 202)
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                status = json.loads(self.request("GET", "/api/v1/status", port=port)[2])
                if status["state"] == "ready":
                    break
                time.sleep(0.03)
            self.assertEqual(status["state"], "ready")
            result = subprocess.run(
                [sys.executable, str(APP_PATH), "--stop", "--port", str(port),
                 "--hybrid-profile", str(self.root / "missing-profile.json")],
                capture_output=True, text=True, timeout=40)
            self.assertEqual(result.returncode, 0,
                             f"{result.stdout}{result.stderr}\nApp exit status: {process.poll()}")
            self.assertIn("Stopped SYNAPSE", result.stdout)
            stdout, stderr = process.communicate(timeout=10)
            self.assertEqual(process.returncode, 0, stdout + stderr)
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate(timeout=10)

    def test_cli_stop_reports_a_missing_server_and_rejects_port_zero(self):
        with app.socket.socket() as reservation:
            reservation.bind(("127.0.0.1", 0))
            port = reservation.getsockname()[1]
        result = subprocess.run([sys.executable, str(APP_PATH), "--stop", "--port", str(port)],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 1)
        self.assertIn("Cannot stop SYNAPSE", result.stderr)
        result = subprocess.run([sys.executable, str(APP_PATH), "--stop", "--port", "0"],
                                capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 2)
        self.assertIn("listening port", result.stderr)

    def test_cli_stop_refuses_another_service_without_posting_shutdown(self):
        response = mock.Mock(status=200)
        response.read.return_value = b'{"app_name": "another-app", "api_version": 1}'
        connection = mock.Mock()
        connection.getresponse.return_value = response
        with mock.patch.object(app.http.client, "HTTPConnection", return_value=connection), \
                self.assertRaisesRegex(ValueError, "no shutdown was requested"):
            app.stop_server(8080)
        self.assertEqual(connection.request.call_count, 1)
        self.assertEqual(connection.request.call_args.args[:2], ("GET", "/api/v1/status"))
        connection.close.assert_called_once()

    def test_cli_stop_does_not_report_success_for_an_unfinished_shutdown(self):
        response = mock.Mock(status=200)
        response.read.side_effect = [
            b'{"app_name": "SYNAPSE", "api_version": 1}',
            b'{"app_name": "SYNAPSE", "state": "stopping"}',
        ]
        connection = mock.Mock()
        connection.getresponse.return_value = response
        with mock.patch.object(app.http.client, "HTTPConnection", return_value=connection), \
                mock.patch.object(app.time, "monotonic", side_effect=[0, 31]), \
                self.assertRaisesRegex(RuntimeError, "did not close its listener"):
            app.stop_server(8080)

    def test_cli_stop_handles_shutdown_socket_races_with_time_for_connection_refusal(self):
        for interrupted in (BrokenPipeError("app exiting"), b"", b"{", http.client.BadStatusLine("HTTP/")):
            with self.subTest(interrupted=interrupted):
                response = mock.Mock(status=200)
                response.read.side_effect = [
                    b'{"app_name": "SYNAPSE", "api_version": 1}',
                    b'{"app_name": "SYNAPSE", "state": "stopping"}',
                    interrupted,
                ]
                connection = mock.Mock()
                connection.getresponse.return_value = response
                connection.request.side_effect = [None, None, None, ConnectionRefusedError()]
                with mock.patch.object(app.http.client, "HTTPConnection", return_value=connection) as connect, \
                        mock.patch.object(app.time, "sleep"):
                    app.stop_server(8080)
                self.assertEqual(connect.call_count, 4)
                self.assertTrue(all(call.kwargs["timeout"] == 5 for call in connect.call_args_list))
                self.assertEqual(connection.close.call_count, 4)

    def test_cli_stop_rejects_malformed_identity_before_requesting_shutdown(self):
        response = mock.Mock(status=200)
        response.read.return_value = b""
        connection = mock.Mock()
        connection.getresponse.return_value = response
        with mock.patch.object(app.http.client, "HTTPConnection", return_value=connection), \
                self.assertRaises(json.JSONDecodeError):
            app.stop_server(8080)
        self.assertEqual(connection.request.call_count, 1)
        self.assertEqual(connection.request.call_args.args[:2], ("GET", "/api/v1/status"))

    def wait_tuning(self, wanted):
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            result = self.server.tuner.snapshot()
            if not result["active"] and result["state"] == wanted:
                return result
            time.sleep(0.03)
        self.fail(f"Expected tuning {wanted}: {self.server.tuner.snapshot()}")

    def test_static_assets_status_and_unknown_routes(self):
        for path, expected in (("/", b"SYNAPSE"), ("/app.js", b"textContent"),
                               ("/chat-stream.mjs", b"class ChatStream"),
                               ("/chat-input.mjs", b"bindChatInput"), ("/theme.js", b"synapse.theme"),
                               ("/model-controls.mjs", b"bindReasoningEffort"),
                               ("/monitor.mjs", b"class MonitorView"), ("/navigation.mjs", b"viewForHash"),
                               ("/updates.mjs", b"class UpdateView"),
                               ("/icon.svg", b"<svg"),
                               ("/style.css", b"@media")):
            code, headers, body = self.request("GET", path)
            self.assertEqual(code, 200)
            self.assertIn(expected, body)
            self.assertIn("frame-ancestors 'none'", headers["Content-Security-Policy"])
            self.assertEqual(headers["Cache-Control"], "no-store")
        code, _, body = self.request("GET", "/api/v1/status")
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(body)["state"], "stopped")
        for path in ("/../app.py", "/%2e%2e/app.py", "/api/v2/status"):
            self.assertEqual(self.request("GET", path)[0], 404)

    def test_successful_poll_logs_use_debug_but_errors_and_actions_remain_visible(self):
        self.load()
        for path in ("/api/v1/status", "/api/v1/monitor?after=0", "/v1/models"):
            with self.subTest(path=path), self.assertLogs("synapse", level="DEBUG") as logs:
                self.assertEqual(self.request("GET", path)[0], 200)
            requests = [record for record in logs.records if f"GET {path} HTTP" in record.getMessage()]
            self.assertEqual(len(requests), 1)
            self.assertEqual(requests[0].levelname, "DEBUG")
        for method, path, data, headers, expected in (
                ("GET", "/api/v1/status", None, {"Origin": "https://invalid.example"}, 403),
                ("GET", "/api/v1/not-found", None, None, 404),
                ("POST", "/api/v1/model/unload", {}, None, 200)):
            with self.subTest(path=path, expected=expected), self.assertLogs("synapse", level="INFO") as logs:
                self.assertEqual(self.request(method, path, data, headers)[0], expected)
            self.assertTrue(any(f"{method} {path} HTTP" in record.getMessage() for record in logs.records))

    def test_process_telemetry_is_sampled_once_per_second_without_slowing_lifecycle_checks(self):
        clock, sampled = [0.0], []
        process = mock.Mock()
        process.poll.side_effect = lambda: None if clock[0] < 2.2 else 0
        self.runtime.process, self.runtime.state = process, "ready"

        def advance(seconds):
            clock[0] = round(clock[0] + seconds, 2)

        try:
            with mock.patch.object(app.time, "monotonic", side_effect=lambda: clock[0]), \
                    mock.patch.object(app.time, "sleep", side_effect=advance), \
                    mock.patch.object(self.runtime, "_sample_resources", side_effect=lambda _: sampled.append(clock[0])), \
                    self.assertLogs("synapse", level="ERROR"):
                self.runtime._watch(process)
            self.assertEqual(sampled, [0.0, 1.0, 2.0])
            self.assertEqual(process.poll.call_count, 12)
            self.assertEqual(self.runtime.state, "error")
        finally:
            self.runtime.process = None

    def test_loopback_startup_does_not_require_reverse_dns(self):
        runtime = app.Runtime(str(self.backend))
        with mock.patch.object(app.socket, "getfqdn", side_effect=AssertionError("Unexpected DNS lookup")):
            server = app.AppServer(("127.0.0.1", 0), runtime)
        try:
            self.assertEqual(server.server_name, "localhost")
            self.assertEqual(server.server_port, server.server_address[1])
        finally:
            server.server_close()
            runtime.stop(closing=True)

    def test_missing_backend_is_explicit(self):
        self.runtime.executable = None
        self.assertFalse(self.runtime.status()["backend_available"])
        code, _, body = self.request("POST", "/api/v1/model/load", {"model": str(self.model)})
        self.assertEqual(code, 503)
        self.assertIn(b"--llama-server", body)

    def test_model_settings_survive_restart_without_loading(self):
        store = self.root / "config" / "model-settings.json"
        self.runtime.model_settings = app._settings.ModelSettings(store)
        settings = {"execution_mode": "standard", "context": 131072, "placement": "cpu",
                    "cpu_threads": 1, "batch_threads": min(2, len(app.available_cpus())),
                    "cpu_poll": 0, "host_op_offload": False, "op_offload_min_batch": 256,
                    "load_mode": "none", "expert_cache_mib": 0, "fit_target_mib": 2048}
        self.load(**settings)
        saved = json.loads(store.read_text())["settings"]
        self.assertEqual(saved, self.runtime.status()["saved_model_settings"])
        self.assertEqual({key: saved[key] for key in settings}, settings)
        self.assertEqual(saved["model"], str(self.model))
        if os.name != "nt":
            self.assertEqual(store.stat().st_mode & 0o777, 0o600)
            self.assertEqual(store.parent.stat().st_mode & 0o777, 0o700)
        self.runtime.stop()
        with mock.patch.object(app.subprocess, "Popen", side_effect=AssertionError("Unexpected autoload")):
            restarted = app.Runtime(str(self.backend), execution_mode="auto", settings_store=store)
            try:
                status = restarted.status()
                self.assertEqual(status["state"], "stopped")
                self.assertIsNone(status["model"])
                self.assertIsNone(restarted.process)
                self.assertEqual(status["execution_mode"], "auto")
                self.assertEqual(status["saved_model_settings"], saved)
            finally:
                restarted.stop(closing=True)

    def test_projector_is_verified_saved_and_restored_by_auto_tune(self):
        store = self.root / "model-settings.json"
        self.runtime.model_settings = app._settings.ModelSettings(store)
        write_metadata(self.model, {"general.architecture": "fixture", "fixture.context_length": 1024})
        projector = self.root / "projector.gguf"
        projector.write_bytes(b"GGUF-test-projector")
        status = self.load(mmproj=str(projector), execution_mode="auto")
        self.assertTrue(status["mmproj_verified"])
        self.assertIn("Vision projectors use Standard", status["selection_reason"])
        self.assertEqual(status["saved_model_settings"]["mmproj"], str(projector))
        code, _, body = self.request("POST", "/api/v1/tuning/start",
                                     {"model": str(self.model), "context": 1024, "confirm": True})
        self.assertEqual(code, 202, body)
        report = self.wait_tuning("completed")
        self.assertEqual(report["trials"][0]["settings"]["mmproj"], str(projector))
        self.assertEqual(self.runtime.status()["mmproj"], str(projector))
        machine = self.server._machine()
        self.assertIsNone(self.server.choices.lookup(self.model, "f16", machine))
        projector_machine = app._tuning.EngineChoices.projector_machine(machine, str(projector))
        self.assertIsNotNone(self.server.choices.lookup(self.model, "f16", projector_machine))
        saved = json.loads(store.read_text())
        saved["settings"].pop("mmproj")
        store.write_text(json.dumps(saved))
        self.assertIsNone(app._settings.ModelSettings(store).settings["mmproj"])

    def test_projector_never_silently_falls_back_to_text_only(self):
        projector = self.root / "mmproj-unconfirmed.gguf"
        projector.write_bytes(b"GGUF-test-projector")
        with mock.patch.object(app, "PROJECTOR_VERIFICATION_TIMEOUT", 0.1):
            self.assertEqual(self.request("POST", "/api/v1/model/load",
                                          {"model": str(self.model), "mmproj": str(projector)})[0], 202)
            status = self.wait_state("error")
        self.assertIn("No text-only fallback", status["error"])
        self.runtime.stop()
        for data in ({"mmproj": str(self.model)}, {"mmproj": str(projector), "expert_cache_mib": 1024},
                     {"mmproj": str(projector), "execution_mode": "hybrid"}):
            self.assertEqual(self.request("POST", "/api/v1/model/load", {"model": str(self.model), **data})[0], 400)
        write_metadata(self.model, {"general.architecture": "fixture", "fixture.context_length": 1024})
        self.load()
        process = self.runtime.process
        code, _, _ = self.request("POST", "/api/v1/tuning/start",
                                  {"model": str(self.model), "mmproj": str(self.model), "confirm": True})
        self.assertEqual(code, 400)
        self.assertIs(self.runtime.process, process)
        self.assertEqual(self.runtime.status()["state"], "ready")

    def test_model_settings_keep_requested_context_when_backend_adjusts_it(self):
        store = self.root / "model-settings.json"
        self.runtime.model_settings = app._settings.ModelSettings(store)
        model = self.root / "context-cap.gguf"
        model.write_bytes(b"GGUF-test-model")
        status = self.load(model=model, execution_mode="standard", context=8192)
        self.assertEqual(status["context"], 2048)
        self.assertEqual(status["saved_model_settings"]["context"], 8192)
        self.assertEqual(json.loads(store.read_text())["settings"]["context"], 8192)

    def test_failed_cancelled_and_trial_loads_do_not_replace_model_settings(self):
        store = self.root / "model-settings.json"
        self.runtime.model_settings = app._settings.ModelSettings(store)
        self.load(execution_mode="standard", context=16384)
        original = store.read_bytes()
        self.runtime.stop()
        failed = self.root / "fail.gguf"
        failed.write_bytes(b"GGUF-test-model")
        self.assertEqual(self.request("POST", "/api/v1/model/load", {"model": str(failed)})[0], 202)
        self.wait_state("error")
        self.assertEqual(store.read_bytes(), original)
        self.runtime.stop()
        slow = self.root / "slow.gguf"
        slow.write_bytes(b"GGUF-test-model")
        self.assertEqual(self.request("POST", "/api/v1/model/load", {"model": str(slow)})[0], 202)
        self.assertEqual(self.request("POST", "/api/v1/model/unload", {})[0], 200)
        self.assertEqual(store.read_bytes(), original)
        self.runtime.load({"model": str(self.model), "context": 8192}, remember=False)
        self.wait_state("ready")
        self.assertEqual(store.read_bytes(), original)

    def test_invalid_model_settings_are_reported_without_starting_a_backend(self):
        store = self.root / "model-settings.json"
        self.load(execution_mode="standard")
        valid = self.runtime.status()["saved_model_settings"]
        malformed = ["not JSON", "x" * (64 * 1024 + 1), "{}"]
        malformed.extend(json.dumps({"schema_version": 1, "settings": {**valid, **changes}})
                         for changes in ({"context": True}, {"execution_mode": "fast"},
                                         {"draft_model": {}}, {"model": ""}, {"cpu_poll": 101}))
        for text in malformed:
            with self.subTest(text=text[:80]):
                store.write_text(text)
                with self.assertLogs("synapse.settings", level="ERROR"):
                    saved = app._settings.ModelSettings(store)
                self.assertIsNone(saved.settings)
                self.assertIn("Saved model settings unavailable", saved.error)
        self.assertEqual(app._settings.ModelSettings(self.root / "absent.json").error, None)

    def test_model_settings_save_errors_are_visible_and_recoverable(self):
        blocked = self.root / "blocked"
        blocked.write_text("not a folder")
        self.runtime.model_settings = app._settings.ModelSettings(None)
        self.runtime.model_settings.store = blocked / "model-settings.json"
        with self.assertLogs("synapse.settings", level="ERROR"):
            self.load(execution_mode="standard")
        code, _, body = self.request("GET", "/api/v1/status")
        status = json.loads(body)
        self.assertEqual(code, 200)
        self.assertEqual(status["state"], "ready")
        self.assertIn("Could not save model settings", status["settings_error"])
        self.assertIsNone(status["saved_model_settings"])
        self.runtime.stop()
        self.runtime.model_settings.store = self.root / "model-settings.json"
        self.load(execution_mode="standard", context=8192)
        self.assertIsNone(self.runtime.status()["settings_error"])
        self.assertEqual(self.runtime.status()["saved_model_settings"]["context"], 8192)

    def test_auto_tune_saves_only_its_applied_final_model_settings(self):
        store = self.root / "model-settings.json"
        self.runtime.model_settings = app._settings.ModelSettings(store)
        write_metadata(self.model, {"general.architecture": "fixture", "fixture.context_length": 8192})
        self.load(execution_mode="standard", context=4096)
        original = store.read_bytes()
        probe = self.server.tuner._probe
        observed = []

        def checking_probe(runtime, context):
            observed.append(store.read_bytes())
            return probe(runtime, context)

        with mock.patch.object(self.server.tuner, "_probe", side_effect=checking_probe):
            self.assertEqual(self.request("POST", "/api/v1/tuning/start",
                                         {"model": str(self.model), "confirm": True})[0], 202)
            self.wait_tuning("completed")
        self.assertTrue(observed)
        self.assertTrue(all(saved == original for saved in observed))
        saved = json.loads(store.read_text())["settings"]
        self.assertEqual(saved["context"], 8192)
        self.assertEqual(saved["model"], str(self.model))
        self.assertEqual(saved, self.runtime.status()["saved_model_settings"])

    def test_cancelled_auto_tune_preserves_saved_manual_settings(self):
        store = self.root / "model-settings.json"
        self.runtime.model_settings = app._settings.ModelSettings(store)
        write_metadata(self.model, {"general.architecture": "fixture", "fixture.context_length": 8192})
        self.load(execution_mode="standard", context=4096)
        original = store.read_bytes()
        probe = self.server.tuner._probe

        def cancel_probe(runtime, context):
            self.server.tuner.cancel()
            return probe(runtime, context)

        with mock.patch.object(self.server.tuner, "_probe", side_effect=cancel_probe):
            self.assertEqual(self.request("POST", "/api/v1/tuning/start",
                                         {"model": str(self.model), "confirm": True})[0], 202)
            self.wait_tuning("cancelled")
        self.assertEqual(store.read_bytes(), original)
        self.assertEqual(self.runtime.status()["saved_model_settings"]["execution_mode"], "standard")
        self.assertEqual(self.runtime.status()["context"], 4096)

    def test_model_settings_atomic_save_failure_keeps_previous_file(self):
        store = self.root / "model-settings.json"
        self.runtime.model_settings = app._settings.ModelSettings(store)
        self.load(execution_mode="standard", context=8192)
        original = store.read_bytes()
        saved = self.runtime.status()["saved_model_settings"]
        with mock.patch.object(app._settings.Path, "replace", side_effect=PermissionError("read-only")), \
                self.assertLogs("synapse.settings", level="ERROR"):
            self.runtime.model_settings.remember({**saved, "context": 16384})
        self.assertEqual(store.read_bytes(), original)
        self.assertEqual(self.runtime.model_settings.settings, saved)
        self.assertIn("Could not save model settings", self.runtime.model_settings.error)
        self.assertEqual(list(self.root.glob(".model-settings-*")), [])

    def test_launcher_reads_saved_model_settings_but_does_not_autoload(self):
        config = self.root / "config"
        directory = (self.root / "Library/Application Support/SYNAPSE" if sys.platform == "darwin" else
                     config / "SYNAPSE" if sys.platform == "win32" else config / "synapse")
        store = directory / "model-settings.json"
        self.runtime.model_settings = app._settings.ModelSettings(store)
        self.load(execution_mode="standard", context=131072)
        saved = self.runtime.status()["saved_model_settings"]
        self.runtime.stop()
        process = subprocess.Popen(
            [sys.executable, str(APP_PATH), "--port", "0", "--no-browser", "--no-update-check",
             "--llama-server", str(self.backend), "--execution-mode", "standard"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            env={**os.environ, "XDG_CONFIG_HOME": str(config), "HOME": str(self.root),
                 "LOCALAPPDATA": str(config)},
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0)
        try:
            line = process.stdout.readline()
            self.assertIn("http://127.0.0.1:", line)
            connection = http.client.HTTPConnection("127.0.0.1", urlsplit(line.split(" ", 1)[1].strip()).port,
                                                    timeout=5)
            try:
                connection.request("GET", "/api/v1/status")
                response = connection.getresponse()
                status = json.loads(response.read())
                self.assertEqual(response.status, 200)
                self.assertEqual(status["state"], "stopped")
                self.assertIsNone(status["model"])
                self.assertEqual(status["saved_model_settings"], saved)
            finally:
                connection.close()
        finally:
            if sys.platform == "win32":
                process.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                process.terminate()
            process.communicate(timeout=10)

    def test_update_status_and_installation_guards(self):
        self.server.updates.automatic = False
        code, _, body = self.request("GET", "/api/v1/update")
        self.assertEqual(code, 200)
        self.assertFalse(json.loads(body)["managed"])
        with mock.patch.object(self.server.updates, "check") as check:
            self.assertEqual(self.request("POST", "/api/v1/update/check", {})[0], 202)
            check.assert_called_once_with(force=True)
        self.assertEqual(self.request("POST", "/api/v1/update/apply", {"version": "1.0.0"})[0], 400)
        self.runtime.chat_lock.acquire()
        try:
            self.assertEqual(self.request("POST", "/api/v1/update/apply", {"version": "1.0.0"})[0], 409)
        finally:
            self.runtime.chat_lock.release()
        self.assertEqual(self.request("POST", "/api/v1/update/check", {},
                                     {"Origin": "https://untrusted.invalid"})[0], 403)

    def test_managed_update_checks_artifact_and_requests_an_idle_restart(self):
        archive = self.root / "SYNAPSE.pyz"
        archive.write_bytes(b"previous app")
        (self.root / "install.json").write_text(json.dumps(
            {"schema_version": 1, "app": "SYNAPSE", "mode": "managed"}))
        self.server.updates = app._updates.UpdateManager("0.1.0rc1", archive, automatic=False)
        self.server.updates.state = "available"
        self.server.updates.release = {"tag": "v0.2.0rc1", "version": "0.2.0rc1"}
        payload = io.BytesIO()
        with zipfile.ZipFile(payload, "w") as output:
            output.writestr("__main__.py", "")
            output.writestr("synapse_app/app.py", "")
            output.writestr("synapse_app/__init__.py", '__version__ = "0.2.0rc1"')
        body = payload.getvalue()
        checksum = (hashlib.sha256(body).hexdigest() + "  SYNAPSE.pyz\n").encode()
        with mock.patch.object(app._updates, "download", side_effect=[checksum, body]):
            code, _, response = self.request("POST", "/api/v1/update/apply", {"version": "0.2.0rc1"})
            self.assertEqual(code, 202, response)
            self.thread.join(timeout=5)
        self.assertFalse(self.thread.is_alive())
        self.assertTrue(self.server.restart_requested)
        self.assertEqual(app._updates.validate_archive(archive), "0.2.0rc1")
        self.assertEqual(archive.with_suffix(".pyz.previous").read_bytes(), b"previous app")

    def test_update_restart_never_interrupts_a_chat_that_started_during_download(self):
        self.runtime.chat_lock.acquire()
        try:
            with self.assertRaisesRegex(RuntimeError, "chat started"):
                self.server.install_update(self.root / "unused.pyz", {})
            self.assertFalse(self.server.restart_requested)
            self.assertFalse(self.runtime.closed)
        finally:
            self.runtime.chat_lock.release()

    def test_model_browser_only_lists_folders_and_gguf_files(self):
        (self.root / "nested folder").mkdir()
        (self.root / "ignored.txt").write_text("private contents must not be returned")
        (self.root / ".hidden.gguf").write_bytes(b"GGUF")
        code, _, body = self.request("POST", "/api/v1/models/browse", {"path": str(self.root)})
        self.assertEqual(code, 200, body)
        data = json.loads(body)
        self.assertEqual(data["path"], str(self.root))
        self.assertEqual([e["name"] for e in data["entries"]], ["nested folder", self.model.name])
        self.assertTrue(data["entries"][0]["directory"])
        self.assertFalse(data["entries"][1]["directory"])
        self.assertNotIn(b"private contents", body)
        self.assertNotIn(b"GGUF-test-model", body)
        self.assertFalse(data["truncated"])
        self.assertIsNone(self.runtime.process)
        code, _, body = self.request("POST", "/api/v1/models/browse", {"path": str(self.model)})
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(body)["path"], str(self.root))

    def test_model_browser_validates_paths_permissions_and_request_guard(self):
        for value in ("", "relative/folder", True, 5, [], "x" * 4097):
            with self.subTest(value=str(value)[:30]):
                self.assertEqual(self.request("POST", "/api/v1/models/browse", {"path": value})[0], 400)
        self.assertEqual(self.request("POST", "/api/v1/models/browse", {"unknown": 1})[0], 400)
        self.assertEqual(self.request("POST", "/api/v1/models/browse", {"path": str(self.root / "absent")})[0], 404)
        with mock.patch.object(app.os, "scandir", side_effect=PermissionError("denied")):
            self.assertEqual(self.request("POST", "/api/v1/models/browse", {"path": str(self.root)})[0], 403)
        with mock.patch.object(Path, "home", return_value=self.root):
            code, _, body = self.request("POST", "/api/v1/models/browse", {})
            self.assertEqual(code, 200)
            self.assertEqual(json.loads(body)["path"], str(self.root))
        self.assertEqual(self.request("POST", "/api/v1/models/browse", {},
                                     {"Origin": "https://untrusted.invalid"})[0], 403)
        root = Path(self.root.anchor)
        with mock.patch.object(app.os, "scandir") as scan:
            scan.return_value.__enter__.return_value = iter([])
            self.assertIsNone(app.browse_models(str(root))["parent"])

    def test_model_browser_listing_is_bounded_and_surfaces_truncation(self):
        entry = mock.Mock(name="entry")
        entry.name = "model.gguf"
        entry.is_dir.return_value = False
        entry.is_file.return_value = True
        with mock.patch.object(app.os, "scandir") as scan:
            scan.return_value.__enter__.return_value = iter([entry] * 5000)
            data = app.browse_models(str(self.root))
        self.assertEqual(len(data["entries"]), 512)
        self.assertTrue(data["truncated"])
        self.assertEqual(entry.is_dir.call_count, 4096)

    def test_load_models_api_and_unload(self):
        status = self.load()
        self.assertEqual(status["model"], str(self.model))
        self.assertEqual(status["placement"], "auto")
        code, _, body = self.request("GET", "/v1/models")
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(body)["data"][0]["id"], "local-model")
        self.assertEqual(self.request("POST", "/api/v1/model/load", {"model": str(self.model)})[0], 409)
        process = self.runtime.process
        self.assertIsNotNone(process)
        self.assertEqual(self.request("POST", "/api/v1/model/unload", {})[0], 200)
        self.assertIsNotNone(process.poll())
        self.assertEqual(self.runtime.status()["state"], "stopped")
        self.assertEqual(self.request("GET", "/v1/models")[0], 503)

    def test_standard_context_boundaries_and_ui_limit(self):
        code, _, body = self.request("GET", "/")
        self.assertEqual(code, 200)
        self.assertRegex(body.decode(), r'<input id="context"[^>]*max="1048576"')
        for context in (512, 65536, 65537, 131072, 262144):
            with self.subTest(context=context):
                status = self.load(context=context, execution_mode="standard")
                self.assertEqual(status["requested_context"], context)
                self.assertEqual(status["context"], context)
                arguments = self.runtime.process.args
                self.assertEqual(arguments[arguments.index("--ctx-size") + 1], str(context))
                self.assertNotIn("--no-kv-offload", arguments)
                self.runtime.stop()

    def test_experimental_1m_context_uses_verified_host_attention_cache_and_saves_context(self):
        write_metadata(self.model, {"general.architecture": "fixture", "fixture.context_length": 1048576})
        status = self.load(context=1048576, execution_mode="standard")
        self.assertEqual(status["context"], 1048576)
        self.assertTrue(status["host_attention_cache_verified"])
        self.assertIn("--no-kv-offload", self.runtime.process.args)
        self.assertIn("experimental", status["context_warning"])
        self.assertEqual(status["saved_model_settings"]["context"], 1048576)

    def test_experimental_1m_context_rejects_unknown_model_limit_or_unsupported_backend(self):
        for limit in (None, 262144):
            metadata = {"general.architecture": "fixture"}
            if limit is not None:
                metadata["fixture.context_length"] = limit
            write_metadata(self.model, metadata)
            code, _, body = self.request("POST", "/api/v1/model/load",
                                        {"model": str(self.model), "context": 1048576, "execution_mode": "standard"})
            self.assertEqual(code, 400, body)
            self.assertIsNone(self.runtime.process)
        write_metadata(self.model, {"general.architecture": "fixture", "fixture.context_length": 1048576})
        self.runtime.host_kv_available = False
        code, _, body = self.request("POST", "/api/v1/model/load",
                                    {"model": str(self.model), "context": 1048576, "execution_mode": "standard"})
        self.assertEqual(code, 400, body)
        self.assertIn(b"--no-kv-offload", body)
        self.assertIsNone(self.runtime.process)

    def test_experimental_long_context_rejects_gpu_cache_and_shorter_context_fallback(self):
        for name in ("host-kv-gpu", "host-kv-short-context", "host-kv-unconfirmed"):
            with self.subTest(name=name):
                model = self.root / (name + ".gguf")
                write_metadata(model, {"general.architecture": "fixture", "fixture.context_length": 1048576})
                with mock.patch.object(app, "KV_VERIFICATION_TIMEOUT", 0.2):
                    code, _, body = self.request("POST", "/api/v1/model/load",
                                                {"model": str(model), "context": 1048576, "execution_mode": "standard"})
                    self.assertEqual(code, 202, body)
                    status = self.wait_state("error")
                self.assertFalse(status["host_attention_cache_verified"])
                self.assertIsNotNone(status["error"])
                self.runtime.stop()

    def test_large_context_prompt_body_is_forwarded(self):
        self.load(context=262144)
        payload = {"model": "local-model", "messages": [{"role": "user", "content": "sample " * 220000}]}
        self.assertGreater(len(json.dumps(payload).encode()), 1024 * 1024)
        code, _, body = self.request("POST", "/v1/chat/completions", payload)
        self.assertEqual(code, 200, body)
        self.assertEqual(json.loads(body)["choices"][0]["message"]["content"], "Hello")

    def test_loading_progress_and_cancellation_are_visible(self):
        model = self.root / "slow.gguf"
        model.write_bytes(b"GGUF")
        code, _, body = self.request("POST", "/api/v1/model/load", {"model": str(model)})
        self.assertEqual(code, 202)
        loading = json.loads(body)["loading"]
        self.assertIsNotNone(loading)
        self.assertGreaterEqual(loading["elapsed_seconds"], 0)
        self.assertEqual(loading["phase"], "Starting backend")
        self.assertEqual(self.request("POST", "/api/v1/model/unload", {})[0], 200)
        self.assertEqual(self.runtime.status()["state"], "stopped")
        self.assertIsNone(self.runtime.status()["loading"])
        self.assertIsNone(self.runtime.process)

    def test_hybrid_verification_has_visible_pending_checks_and_separate_deadline(self):
        self.hybrid_runtime(load_timeout=5)
        model = self.root / "hybrid-no-markers.gguf"
        write_metadata(model, HYBRID_METADATA)
        with mock.patch.object(app, "HYBRID_VERIFICATION_TIMEOUT", 0.5):
            started = time.monotonic()
            self.assertEqual(self.request("POST", "/api/v1/model/load", {"model": str(model)})[0], 202)
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline:
                current = self.runtime.status()
                if current["loading"] and current["loading"]["waiting_for"]:
                    break
                time.sleep(0.03)
            self.assertEqual(current["loading"]["phase"], "Verifying experimental hybrid execution")
            self.assertIn("hybrid dispatcher activation", current["loading"]["waiting_for"])
            failed = self.wait_state("error")
            self.assertIn("Unconfirmed", failed["error"])
            self.assertLess(time.monotonic() - started, 3)

    def test_auto_tune_balanced_measures_capacity_applies_and_saves_app_limits(self):
        write_metadata(self.model, {"general.architecture": "fixture", "fixture.context_length": 262144})
        self.server.tuner.store = self.root / "tuning.json"
        code, _, body = self.request("POST", "/api/v1/tuning/start",
                                    {"model": str(self.model), "confirm": True})
        self.assertEqual(code, 202, body)
        result = self.wait_tuning("completed")
        self.assertEqual([trial["settings"]["context"] for trial in result["trials"]], [8192, 16384, 32768])
        self.assertTrue(all(trial["capacity_passed"] for trial in result["trials"]))
        self.assertEqual(self.runtime.status()["context"], 32768)
        apps = result["recommendation"]["apps"]
        self.assertEqual(apps["maxInputTokens"], 24576)
        self.assertEqual(apps["maxOutputTokens"], 4096)
        self.assertLess(apps["maxInputTokens"] + apps["maxOutputTokens"], apps["context"])
        self.assertEqual(json.loads(self.server.tuner.store.read_text())["state"], "completed")
        self.assertNotIn("ANCHOR", self.server.tuner.store.read_text())
        code, _, body = self.request("GET", "/api/v1/status")
        self.assertEqual(json.loads(body)["tuning"]["state"], "completed")

    def test_auto_tune_maximum_respects_model_context_limit(self):
        write_metadata(self.model, {"general.architecture": "fixture", "fixture.context_length": 65536})
        code, _, body = self.request("POST", "/api/v1/tuning/start",
                                    {"model": str(self.model), "goal": "maximum", "confirm": True})
        self.assertEqual(code, 202, body)
        result = self.wait_tuning("completed")
        self.assertEqual(result["recommendation"]["settings"]["context"], 65536)
        self.assertEqual(max(trial["settings"]["context"] for trial in result["trials"]), 65536)

    def test_auto_tune_cancel_restores_model_and_excludes_other_operations(self):
        write_metadata(self.model, {"general.architecture": "fixture", "fixture.context_length": 32768})
        self.load(context=4096)
        entered = threading.Event()

        def probe(runtime, context):
            entered.set()
            self.server.tuner.cancelled.wait(5)
            raise app._tuning.Cancelled("Cancelled fixture probe.")

        with mock.patch.object(self.server.tuner, "_probe", side_effect=probe):
            self.assertEqual(self.request("POST", "/api/v1/tuning/start",
                                         {"model": str(self.model), "confirm": True})[0], 202)
            self.assertTrue(entered.wait(3))
            for path, payload in (("/api/v1/model/load", {"model": str(self.model)}),
                                  ("/api/v1/model/unload", {}),
                                  ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hello"}]}),
                                  ("/api/v1/tuning/start", {"model": str(self.model), "confirm": True})):
                self.assertEqual(self.request("POST", path, payload)[0], 409, path)
            with self.assertRaisesRegex(RuntimeError, "Auto Tune"):
                self.server.install_update(self.root / "unused.pyz", {})
            self.assertEqual(self.request("POST", "/api/v1/tuning/cancel", {})[0], 202)
            self.assertEqual(self.wait_tuning("cancelled")["recommendation"], None)
        self.assertEqual(self.runtime.status()["state"], "ready")
        self.assertEqual(self.runtime.status()["context"], 4096)

    def test_auto_tune_failed_probe_restores_previous_model_without_recommendations(self):
        model = self.root / "tuning-wrong-answer.gguf"
        write_metadata(model, {"general.architecture": "fixture", "fixture.context_length": 32768})
        self.load(model=model, context=4096)
        self.assertEqual(self.request("POST", "/api/v1/tuning/start",
                                     {"model": str(model), "confirm": True})[0], 202)
        result = self.wait_tuning("error")
        self.assertIn("No context passed", result["error"])
        self.assertIn("anchors", result["trials"][0]["error"])
        self.assertIsNone(result["recommendation"])
        self.assertEqual(self.runtime.status()["context"], 4096)

    def test_auto_tune_validates_consent_goal_and_hybrid_opt_in(self):
        for changes in ({}, {"confirm": False}, {"confirm": True, "goal": "unknown"},
                        {"confirm": True, "include_hybrid": "yes"},
                        {"confirm": True, "include_hybrid": True}, {"confirm": True, "unknown": 1}):
            with self.subTest(changes=changes):
                self.assertEqual(self.request("POST", "/api/v1/tuning/start",
                                             {"model": str(self.model), **changes})[0], 400)
        self.assertFalse(self.server.tuner.active)
        self.runtime.chat_lock.acquire()
        try:
            self.assertEqual(self.request("POST", "/api/v1/tuning/start",
                                         {"model": str(self.model), "confirm": True})[0], 409)
        finally:
            self.runtime.chat_lock.release()
        self.assertEqual(self.request("POST", "/api/v1/tuning/cancel", {"unknown": True})[0], 400)

    def test_auto_tune_hybrid_trials_reduce_unbound_cache_without_changing_the_plan(self):
        self.hybrid_runtime(hybrid_generic=True, hybrid_context=8192, hybrid_cache_mib=8192)
        model = self.root / "tuning-cache-limit.gguf"
        metadata = {"general.architecture": "qwen2moe", "general.file_type": 7,
                    "qwen2moe.block_count": 3, "qwen2moe.embedding_length": 96,
                    "qwen2moe.feed_forward_length": 192, "qwen2moe.expert_count": 7,
                    "qwen2moe.expert_used_count": 3, "qwen2moe.context_length": 16384}
        write_metadata(model, metadata)
        original = self.plan.read_bytes()
        code, _, body = self.request("POST", "/api/v1/tuning/start",
                                    {"model": str(model), "confirm": True, "include_hybrid": True})
        self.assertEqual(code, 202, body)
        result = self.wait_tuning("completed")
        trials = [trial for trial in result["trials"] if trial["settings"]["execution_mode"] == "hybrid"]
        self.assertEqual([trial["settings"]["expert_cache_mib"] for trial in trials], [8192, 6144, 4096])
        self.assertFalse(trials[0]["capacity_passed"])
        self.assertFalse(trials[1]["capacity_passed"])
        self.assertTrue(trials[2]["capacity_passed"])
        self.assertEqual(self.plan.read_bytes(), original)
        self.assertEqual(self.runtime.status()["state"], "ready")
        self.assertEqual(self.runtime.status()["context"], 16384)

    def tuning_hybrid_model(self, stem):
        self.hybrid_runtime(hybrid_generic=True, hybrid_context=8192, hybrid_cache_mib=8192)
        model = self.root / f"{stem}.gguf"
        write_metadata(model, {"general.architecture": "qwen2moe", "general.file_type": 7,
                               "qwen2moe.block_count": 3, "qwen2moe.embedding_length": 96,
                               "qwen2moe.feed_forward_length": 192, "qwen2moe.expert_count": 7,
                               "qwen2moe.expert_used_count": 3, "qwen2moe.context_length": 8192})
        return model

    def test_auto_tune_retains_early_memory_failure_before_generic_loader_errors(self):
        model = self.tuning_hybrid_model("tuning-cache-limit-tail")
        code, _, body = self.request("POST", "/api/v1/tuning/start",
                                    {"model": str(model), "confirm": True, "include_hybrid": True})
        self.assertEqual(code, 202, body)
        result = self.wait_tuning("completed")
        trials = [trial for trial in result["trials"] if trial["settings"]["execution_mode"] == "hybrid"]
        self.assertEqual([trial["settings"]["expert_cache_mib"] for trial in trials], [8192, 6144, 4096])
        for trial in trials[:2]:
            self.assertFalse(trial["capacity_passed"])
            self.assertIn("out of memory", trial["error"])
            self.assertIn("failed to create_context", trial["error"])
        self.assertTrue(trials[2]["capacity_passed"])
        self.assertEqual(self.runtime.status()["state"], "ready")

    def test_auto_tune_balanced_selects_hybrid_by_generation_speed(self):
        for stem, mode in (("tuning-hybrid-decode", "hybrid"), ("tuning-hybrid-slow-decode", "standard")):
            model = self.tuning_hybrid_model(stem)
            code, _, body = self.request("POST", "/api/v1/tuning/start",
                                        {"model": str(model), "confirm": True, "include_hybrid": True})
            self.assertEqual(code, 202, body)
            result = self.wait_tuning("completed")
            speeds = {trial["settings"]["execution_mode"]: trial["decode_tokens_per_second"]
                      for trial in result["trials"]}
            self.assertEqual(speeds["standard"], 100.0)
            self.assertEqual(result["recommendation"]["settings"]["execution_mode"], mode)
            self.assertEqual(result["recommendation"]["selection_metric"], "generation speed")
            self.assertEqual(result["recommendation"]["decode_tokens_per_second"], speeds[mode])
            status = self.runtime.status()
            self.assertEqual(status["execution_mode"], "auto")
            self.assertEqual(status["hybrid_active"], mode == "hybrid")
            self.assertEqual(status["engine_source"], "measured")
            identifier = "hybrid-classic" if mode == "hybrid" else "standard-auto"
            self.assertEqual(status["execution_profile_id"], identifier)
            measured = self.server.choices.lookup(model, "f16", self.server._machine())
            self.assertEqual(measured["profile_id"], identifier)
            self.assertEqual(measured["profile_revision"], app._profiles.revision(identifier))
            self.runtime.stop()

    def test_automatic_reuses_the_measured_engine_until_settings_conflict(self):
        model = self.tuning_hybrid_model("tuning-hybrid-decode")
        status = self.load(model=str(model), execution_mode="auto")
        self.assertEqual(status["engine_source"], "default")
        self.assertIn("Run Auto Tune", status["engine_summary"])
        self.runtime.stop()
        self.assertEqual(self.request("POST", "/api/v1/tuning/start", {"model": str(model), "confirm": True})[0], 202)
        self.wait_tuning("completed")
        self.runtime.stop()
        status = self.load(model=str(model), execution_mode="auto")
        self.assertTrue(status["hybrid_active"])
        self.assertEqual(status["engine_source"], "measured")
        self.assertIn("150 tok/s vs 100 tok/s standard", status["engine_summary"])
        self.runtime.stop()
        status = self.load(model=str(model), execution_mode="auto", kv_cache_type="q8_0")
        self.assertEqual(status["engine_source"], "default")
        self.runtime.stop()
        status = self.load(model=str(model), execution_mode="standard")
        self.assertFalse(status["hybrid_active"])
        self.assertEqual(status["engine_source"], "manual")

    def test_auto_tune_standard_only_keeps_hybrid_off_and_preserves_the_automatic_winner(self):
        model = self.tuning_hybrid_model("tuning-hybrid-decode")
        self.assertEqual(self.request("POST", "/api/v1/tuning/start",
                                     {"model": str(model), "confirm": True})[0], 202)
        self.wait_tuning("completed")
        previous = self.server.choices.lookup(model, "f16", self.server._machine())
        self.assertIsNotNone(previous)
        self.assertEqual(previous["settings"]["execution_mode"], "hybrid")
        self.assertEqual(self.request("POST", "/api/v1/tuning/start",
                                     {"model": str(model), "confirm": True, "include_hybrid": False})[0], 202)
        result = self.wait_tuning("completed")
        self.assertTrue(result["trials"])
        self.assertTrue(all(trial["settings"]["execution_mode"] == "standard" for trial in result["trials"]))
        status = self.runtime.status()
        self.assertEqual(status["execution_mode"], "standard")
        self.assertFalse(status["hybrid_active"])
        self.assertEqual(self.server.choices.lookup(model, "f16", self.server._machine()), previous)
        self.assertEqual(status["saved_model_settings"]["execution_mode"], "standard")

    def test_auto_tune_measures_hosted_when_the_plugin_supports_it(self):
        self.plugin = self.root / "libggml-cuda.so"
        self.plugin.write_bytes(b"patched plugin GGML_CUDA_HOST_MAILBOX")
        model = self.root / "tuning-hosted-decode.gguf"
        write_metadata(model, {"general.architecture": "qwen2moe", "general.file_type": 7,
                               "qwen2moe.block_count": 3, "qwen2moe.embedding_length": 96,
                               "qwen2moe.feed_forward_length": 192, "qwen2moe.expert_count": 7,
                               "qwen2moe.expert_used_count": 3, "qwen2moe.context_length": 8192})
        self.plan = self.root / "hot experts.txt"
        self.plan.write_text("0 1\n")
        self.runtime = app.Runtime(str(self.backend), hybrid_plan="auto", hybrid_cuda_plugin=self.plugin,
                                   hybrid_generic=True, hybrid_context=8192, hybrid_transfer="direct",
                                   execution_mode="auto")
        self.server.runtime = self.runtime
        self.assertTrue(self.runtime.status()["engine_capabilities"]["hosted"])
        self.assertEqual(self.request("POST", "/api/v1/tuning/start", {"model": str(model), "confirm": True})[0], 202)
        result = self.wait_tuning("completed")
        variants = [(trial["settings"]["execution_mode"], trial["settings"]["hybrid_variant"],
                     trial["decode_tokens_per_second"]) for trial in result["trials"]
                    if trial["settings"]["execution_mode"] == "hybrid" or not trial["settings"]["expert_cache_mib"]]
        self.assertEqual(variants, [("standard", "classic", 100.0), ("hybrid", "classic", 120.0),
                                    ("hybrid", "hosted", 150.0)])
        self.assertEqual(result["recommendation"]["settings"]["hybrid_variant"], "hosted")
        status = self.runtime.status()
        self.assertTrue(status["hybrid_hosted"])
        self.assertEqual(json.loads(status["logs"][0])["hybrid_hosted"], "1")
        self.assertIn("(in-graph)", status["engine_summary"])

    def test_stock_plugin_does_not_offer_hosted_and_rejects_explicit_requests(self):
        self.hybrid_runtime()
        self.assertFalse(self.runtime.status()["engine_capabilities"]["hosted"])
        code, _, body = self.request("POST", "/api/v1/model/load",
                                     {"model": str(self.model), "hybrid_variant": "hosted"})
        self.assertEqual(code, 400, body)
        self.assertIn(b"in-graph expert calls", body)
        self.assertIsNone(self.runtime.process)

    def test_engine_choices_persist_and_reject_invalid_files(self):
        store = self.root / "engine-choices.json"
        choices = app._tuning.EngineChoices(store)
        entry = {"settings": {"execution_mode": "hybrid", "hybrid_variant": "classic", "context": 8192,
                              "placement": "auto", "cpu_threads": 8, "batch_threads": 16,
                              "expert_cache_mib": 4096, "kv_cache_type": "f16"},
                 "goal": "balanced", "measured_at": 1.0, "decode_tokens_per_second": 120.0,
                 "standard_decode_tokens_per_second": 100.0}
        machine = {"gpus": [], "ram_gib": 64}
        choices.remember(self.model, machine, entry)
        self.assertEqual(app._tuning.EngineChoices(store).lookup(self.model, "f16", machine), entry)
        self.assertIsNone(app._tuning.EngineChoices(store).lookup(self.model, "f16", {**machine, "ram_gib": 32}))
        self.assertIsNone(app._tuning.EngineChoices(store).lookup(self.model, "q8_0", machine))
        with self.assertRaises(ValueError):
            choices.remember(self.model, machine, {**entry, "goal": "fastest"})
        store.write_text('{"schema_version": 1, "entries": {"x": {"settings": {}}}}')
        reloaded = app._tuning.EngineChoices(store)
        self.assertEqual(reloaded.entries, {})
        self.assertIn("unsupported format", reloaded.error)

    def test_auto_tune_maximum_selects_hybrid_by_long_prompt_time(self):
        model = self.tuning_hybrid_model("tuning-hybrid-decode")
        probe = self.server.tuner._probe

        def timed(runtime, context):
            result = probe(runtime, context)
            result["request_seconds"] = 20.0 if runtime.hybrid_active else 10.0
            return result

        with mock.patch.object(self.server.tuner, "_probe", side_effect=timed):
            code, _, body = self.request("POST", "/api/v1/tuning/start", {
                "model": str(model), "confirm": True, "include_hybrid": True, "goal": "maximum"})
            self.assertEqual(code, 202, body)
            result = self.wait_tuning("completed")
        self.assertEqual(result["recommendation"]["settings"]["execution_mode"], "standard")
        self.assertEqual(result["recommendation"]["selection_metric"], "long-prompt request time")

    def test_auto_tune_requires_a_reported_generation_speed(self):
        model = self.root / "tuning-no-decode.gguf"
        write_metadata(model, {"general.architecture": "fixture", "fixture.context_length": 8192})
        self.assertEqual(self.request("POST", "/api/v1/tuning/start",
                                     {"model": str(model), "confirm": True})[0], 202)
        result = self.wait_tuning("error")
        self.assertFalse(result["trials"][0]["capacity_passed"])
        self.assertIn("generation speed", result["trials"][0]["error"])

    def test_auto_tune_cancellation_while_applying_restores_previous_settings(self):
        write_metadata(self.model, {"general.architecture": "fixture", "fixture.context_length": 8192})
        self.load(context=4096)
        apply = self.server.tuner._apply

        def cancel_apply(runtime, settings, budget, *, restoring, **extra):
            if not restoring:
                self.server.tuner.cancel()
            return apply(runtime, settings, budget, restoring=restoring, **extra)

        with mock.patch.object(self.server.tuner, "_apply", side_effect=cancel_apply):
            self.assertEqual(self.request("POST", "/api/v1/tuning/start",
                                         {"model": str(self.model), "confirm": True})[0], 202)
            result = self.wait_tuning("cancelled")
        self.assertIsNone(result["recommendation"])
        self.assertEqual(self.runtime.status()["context"], 4096)

    def test_auto_tune_refuses_to_start_without_ram_headroom(self):
        write_metadata(self.model, {"general.architecture": "fixture", "fixture.context_length": 8192})
        with mock.patch.object(self.server.tuner, "memory", return_value=(16 * 1024**3, 1024**3)):
            code, _, body = self.request("POST", "/api/v1/tuning/start",
                                        {"model": str(self.model), "confirm": True})
        self.assertEqual(code, 409)
        self.assertIn(b"RAM safety reserve", body)
        self.assertFalse(self.server.tuner.active)
        self.assertIsNone(self.runtime.process)

    def test_cpu_flags_and_environment_isolation(self):
        reference_flags = {"GGML_CPU_BF16_F32": "1", "GGML_CPU_REFERENCE_F32": "1",
                           "GGML_CUDA_REFERENCE_F32": "1"}
        with mock.patch.dict(os.environ, {"LLAMA_ARG_MODEL": "bad",
                                         "GGML_CUDA_ENABLE_UNIFIED_MEMORY": "1",
                                         "VRAMBRIDGE_HYBRID_PLAN": "/unexpected/plan",
                                         "VRAMBRIDGE_HYBRID_DIRECT": "1",
                                         "GGML_CUDA_REGISTER_HOST": "1", **reference_flags}), \
                mock.patch.object(app.subprocess, "Popen", wraps=subprocess.Popen) as launched:
            status = self.load(placement="cpu")
        environments = [call.kwargs["env"] for call in launched.call_args_list
                        if "env" in call.kwargs and "--model" in call.args[0]]
        self.assertEqual(len(environments), 1)
        self.assertTrue(all(name not in environments[0] for name in reference_flags))
        self.assertIn('"gpu_layers": "0"', "\n".join(status["logs"]))
        self.assertIn('"inherited_override": false', "\n".join(status["logs"]))
        self.assertIn('"managed_memory": false', "\n".join(status["logs"]))
        self.assertNotIn(self.runtime.key, "\n".join(status["logs"]))
        flags = json.loads(status["logs"][0])
        self.assertIsNone(flags["hybrid_plan"])
        self.assertIsNone(flags["hybrid_direct"])
        self.assertIsNone(flags["register_host"])
        self.assertEqual(status["execution_profile"], "standard")
        self.assertIsNone(status["execution_warning"])

    def test_auto_flags(self):
        status = self.load()
        self.assertIn('"gpu_layers": "auto"', "\n".join(status["logs"]))
        self.assertIn('"fit_target": "1024"', "\n".join(status["logs"]))

    def test_q8_cache_requires_explicit_selection_and_is_backend_verified(self):
        default = self.load()
        self.assertEqual(default["kv_cache_type"], "f16")
        arguments = self.runtime.process.args
        self.assertNotIn("--cache-type-k", arguments)
        self.assertNotIn("--cache-type-v", arguments)
        self.assertNotIn("--flash-attn", arguments)
        self.assertNotIn("--log-verbosity", arguments)
        self.runtime.stop()
        selected = self.load(kv_cache_type="q8_0")
        arguments = self.runtime.process.args
        self.assertEqual(arguments[arguments.index("--cache-type-k") + 1], "q8_0")
        self.assertEqual(arguments[arguments.index("--cache-type-v") + 1], "q8_0")
        self.assertEqual(arguments[arguments.index("--flash-attn") + 1], "on")
        self.assertEqual(arguments.count("--flash-attn"), 1)
        self.assertEqual(arguments[arguments.index("--log-verbosity") + 1], "4")
        self.assertTrue(selected["kv_cache_verified"])
        self.assertTrue(selected["flash_attention_verified"])
        self.assertEqual(selected["kv_cache_type"], "q8_0")
        retained_logs = "\n".join(selected["logs"])
        self.assertNotIn("api_keys:", retained_logs)
        self.assertNotIn("[fixture marker]", retained_logs)
        self.assertIn("Backend authentication configured.", selected["logs"])

    def test_q8_cache_rejects_invalid_values_and_unsupported_backends(self):
        for value in (None, True, 0, "q4_0", "unknown"):
            self.assertEqual(self.request("POST", "/api/v1/model/load",
                                         {"model": str(self.model), "kv_cache_type": value})[0], 400)
        self.runtime.backend_kind = "ik_llama.cpp"
        code, _, body = self.request("POST", "/api/v1/model/load",
                                    {"model": str(self.model), "kv_cache_type": "q8_0"})
        self.assertEqual(code, 400)
        self.assertIn(b"official llama.cpp", body)
        self.assertIsNone(self.runtime.process)

    def test_q8_cache_does_not_accept_a_silent_precision_fallback(self):
        model = self.root / "q8-cache-fallback.gguf"
        model.write_bytes(b"GGUF")
        self.assertEqual(self.request("POST", "/api/v1/model/load",
                                     {"model": str(model), "kv_cache_type": "q8_0"})[0], 202)
        failed = self.wait_state("error")
        self.assertIn("No precision fallback was accepted", failed["error"])
        self.assertFalse(failed["kv_cache_verified"])

    def test_auto_tune_preserves_explicit_q8_precision_in_trials_and_applied_result(self):
        write_metadata(self.model, {"general.architecture": "fixture", "fixture.context_length": 8192})
        self.assertEqual(self.request("POST", "/api/v1/tuning/start",
                                     {"model": str(self.model), "confirm": True, "kv_cache_type": "q8_0"})[0], 202)
        result = self.wait_tuning("completed")
        self.assertEqual(result["recommendation"]["settings"]["kv_cache_type"], "q8_0")
        self.assertTrue(all(trial["settings"]["kv_cache_type"] == "q8_0" for trial in result["trials"]))
        self.assertEqual(self.runtime.status()["kv_cache_type"], "q8_0")
        self.assertTrue(self.runtime.status()["kv_cache_verified"])

    def hybrid_runtime(self, **extra):
        self.plan = self.root / "hot experts.txt"
        self.plan.write_text("# training-only test plan\n0 7\n35 127\n")
        self.plugin = self.root / "libggml-cuda.so"
        self.plugin.write_bytes(b"test-plugin")
        write_metadata(self.model, HYBRID_METADATA)
        extra.setdefault("hybrid_layout", app.moe_layout(HYBRID_METADATA))
        self.runtime = app.Runtime(str(self.backend), hybrid_plan=self.plan,
                                   hybrid_cuda_plugin=self.plugin, **extra)
        self.server.runtime = self.runtime

    def test_hybrid_profile_flags_environment_and_readiness(self):
        self.hybrid_runtime()
        self.assertEqual(self.runtime.status()["context"], 16384)
        self.assertFalse(self.runtime.status()["hybrid_verified"])
        with mock.patch.dict(os.environ, {"VRAMBRIDGE_HYBRID_BATCH": "32",
                                         "VRAMBRIDGE_HYBRID_REPACK": "1",
                                         "VRAMBRIDGE_HYBRID_PLAN": "/unexpected/plan",
                                         "GGML_BACKEND_PATH": "/unexpected/plugin",
                                         "VRAMBRIDGE_HYBRID_OVERLAP": "1",
                                         "VRAMBRIDGE_HYBRID_FUSE_GATE_UP": "1",
                                         "GGML_CUDA_REGISTER_HOST": "0"}):
            status = self.load()
        flags = json.loads(status["logs"][0])
        self.assertEqual(status["execution_profile"], "experimental-hybrid-direct")
        self.assertTrue(status["hybrid_verified"])
        self.assertFalse(status["fit_enabled"])
        self.assertFalse(status["speculation_enabled"])
        self.assertIn("remain failed", status["execution_warning"])
        self.assertEqual(status["context"], 16384)
        self.assertEqual(flags["fit"], "off")
        self.assertEqual(flags["gpu_layers"], "all")
        self.assertIsNone(flags["fit_target"])
        self.assertTrue(flags["cpu_moe"])
        self.assertTrue(flags["no_host"])
        self.assertTrue(flags["no_repack"])
        self.assertTrue(flags["no_op_offload"])
        self.assertEqual(flags["expert_cache_mib"], "10240")
        self.assertEqual(flags["hybrid_plan"], str(self.plan))
        self.assertEqual(flags["cuda_plugin"], str(self.plugin))
        for field in ("hybrid_adapt", "hybrid_async", "hybrid_direct", "register_host"):
            self.assertEqual(flags[field], "1")
        self.assertIsNone(flags["hybrid_batch"])
        self.assertIsNone(flags["hybrid_repack"])
        self.assertIsNone(flags["hybrid_overlap"])
        self.assertIsNone(flags["hybrid_fuse_gate_up"])
        self.assertIsNone(flags["draft_model"])
        process = self.runtime.process
        self.runtime.stop()
        self.assertIsNotNone(process.poll())
        self.assertFalse(self.runtime.status()["hybrid_verified"])
        self.assertTrue(self.load()["hybrid_verified"])

    def precheck(self, model=None):
        code, _, body = self.request("POST", "/api/v1/model/precheck",
                                    {"model": str(model or self.model)})
        self.assertEqual(code, 200, body)
        return json.loads(body)

    def test_precheck_inspects_without_a_profile_and_rejects_invalid_requests(self):
        write_metadata(self.model, HYBRID_METADATA)
        with mock.patch.object(app.subprocess, "Popen") as launch:
            result = self.precheck()
            launch.assert_not_called()
        self.assertFalse(result["hybrid_candidate"])
        self.assertEqual(result["required_hybrid"]["reason_code"], "no_profile")
        self.assertEqual(result["automatic"]["execution_profile"], "standard")
        self.assertEqual(result["layout"]["expert_count"], 128)
        profiles = {item["id"]: item for item in result["profiles"]}
        self.assertEqual(profiles["standard-auto"]["eligibility"], "candidate")
        self.assertEqual(profiles["hybrid-classic"]["eligibility"], "unavailable")
        self.assertIn("hybrid", profiles["hybrid-classic"]["missing_requirements"])
        self.assertIn("unverified", " ".join(result["limitations"]))
        self.assertIsNone(self.runtime.process)
        self.assertEqual(self.runtime.state, "stopped")
        for payload in ({}, {"model": False}, {"model": str(self.root / "absent.gguf")},
                        {"model": str(self.model), "execution_mode": "hybrid"}):
            code, _, body = self.request("POST", "/api/v1/model/precheck", payload)
            self.assertEqual(code, 400, body)
        self.assertEqual(self.request("POST", "/api/v1/model/precheck", {"model": str(self.model)},
                                     {"Origin": "https://untrusted.invalid"})[0], 403)
        for raw in (b"not GGUF", b"GGUF", b"GGUF" + struct.pack("<IQQ", 3, 0, 100001)):
            self.model.write_bytes(raw)
            code, _, body = self.request("POST", "/api/v1/model/precheck", {"model": str(self.model)})
            self.assertEqual(code, 400, body)
            self.assertIn(b"error", body)

    def test_precheck_trained_selection_matches_loading_and_does_not_disturb_a_live_model(self):
        self.hybrid_runtime(execution_mode="auto")
        result = self.precheck()
        self.assertTrue(result["hybrid_candidate"])
        self.assertEqual(result["required_hybrid"]["initialization"], "trained")
        status = self.load()
        for key in ("execution_profile", "context"):
            self.assertEqual(status[key], result["automatic"][key])
        self.assertEqual(status["expert_cache_mib"], result["automatic"]["cache_mib"])
        before = {key: status[key] for key in ("model", "state", "selection_reason", "hybrid_verified",
                                               "hybrid_plan_sha256", "logs", "execution_profile")}
        process = self.runtime.process
        dense = self.root / "dense.gguf"
        write_metadata(dense, {"general.architecture": "gemma3"})
        with mock.patch.object(app.subprocess, "Popen") as launch:
            result = self.precheck(dense)
            launch.assert_not_called()
        self.assertFalse(result["hybrid_candidate"])
        self.assertIs(self.runtime.process, process)
        after = self.runtime.status()
        self.assertEqual(before, {key: after[key] for key in before})

    def test_precheck_explains_missing_descriptors_and_bound_plan_mismatches(self):
        self.hybrid_runtime(execution_mode="auto")
        for architecture in ("gemma3", "qwen3", "qwen35", "lfm2", "unknown"):
            with self.subTest(architecture=architecture):
                write_metadata(self.model, {"general.architecture": architecture})
                result = self.precheck()
                self.assertFalse(result["hybrid_candidate"])
                self.assertIsNone(result["layout"])
                self.assertEqual(result["required_hybrid"]["reason_code"], "no_descriptor")
                self.assertIn("may be dense or", result["required_hybrid"]["reason"])
        write_metadata(self.model, {**HYBRID_METADATA, "gpt-oss.expert_used_count": 129})
        self.assertEqual(self.precheck()["required_hybrid"]["reason_code"], "no_descriptor")
        write_metadata(self.model, {**HYBRID_METADATA, "general.file_type": 7})
        result = self.precheck()
        self.assertIsNotNone(result["layout"])
        self.assertEqual(result["required_hybrid"]["reason_code"], "plan_mismatch")
        self.assertIn("trained-plan layout", result["required_hybrid"]["reason"])
        code, _, body = self.request("POST", "/api/v1/model/load",
                                    {"model": str(self.model), "execution_mode": "hybrid"})
        self.assertEqual(code, 400, body)
        self.assertIn(b"trained-plan layout", body)

    def test_precheck_generic_candidate_has_no_architecture_allowlist_and_preserves_native_preference(self):
        self.hybrid_runtime(execution_mode="auto", hybrid_generic=True, hybrid_cache_mib=64,
                            hybrid_context=2048, hybrid_generic_cache_mib=32, hybrid_generic_transfer="staged")
        metadata = {"general.architecture": "future-moe", "future-moe.block_count": 3,
                    "future-moe.embedding_length": 96, "future-moe.feed_forward_length": [64, 96, 128],
                    "future-moe.expert_count": 7, "future-moe.expert_used_count": [1, 2, 3],
                    "future-moe.context_length": 1024}
        write_metadata(self.model, metadata)
        result = self.precheck()
        self.assertTrue(result["hybrid_candidate"])
        self.assertEqual(result["automatic"]["reason_code"], "native_budget")
        self.assertEqual(result["automatic"]["execution_profile"], "standard")
        self.assertEqual(result["required_hybrid"]["context"], 1024)
        self.assertEqual(result["required_hybrid"]["cache_mib"], 32)
        self.assertEqual(result["required_hybrid"]["initialization"], "causal")
        self.assertEqual(result["required_hybrid"]["transfer"], "staged")
        profiles = {item["id"]: item for item in result["profiles"]}
        self.assertEqual(profiles["hybrid-classic"]["eligibility"], "candidate")
        self.assertIn("direct", profiles["hybrid-hosted"]["missing_requirements"])
        status = self.load()
        self.assertEqual(status["selection_reason"], result["automatic"]["reason"])
        self.runtime.stop()
        for size in (64 * 1024 * 1024, 64 * 1024 * 1024 + 1):
            with self.model.open("r+b") as source:
                source.truncate(size)
            result = self.precheck()
            self.assertEqual(result["automatic"]["reason_code"], "native_budget" if size == 64*1024*1024 else "hybrid")
        status = self.load()
        self.assertEqual(status["selection_reason"], result["automatic"]["reason"])
        self.assertEqual(status["expert_cache_mib"], result["automatic"]["cache_mib"])
        self.runtime.stop()
        write_metadata(self.model, {**metadata, "split.count": 2})
        self.assertEqual(self.precheck()["automatic"]["reason_code"], "hybrid")
        self.assertIn("all split shards", " ".join(self.precheck()["limitations"]))
        write_metadata(self.model, {**metadata, "future-moe.context_length": 1})
        code, _, body = self.request("POST", "/api/v1/model/precheck", {"model": str(self.model)})
        self.assertEqual(code, 400, body)
        self.assertIn(b"context limit", body)

    def test_hybrid_cannot_report_ready_without_verified_execution(self):
        self.hybrid_runtime(load_timeout=0.4)
        for name in ("hybrid-no-markers", "hybrid-wrong-context", "hybrid-partial-coverage"):
            model = self.root / f"{name}.gguf"
            write_metadata(model, HYBRID_METADATA)
            code, _, _ = self.request("POST", "/api/v1/model/load", {"model": str(model)})
            self.assertEqual(code, 202)
            status = self.wait_state("error")
            self.assertIn("Backend context" if name == "hybrid-wrong-context" else "hybrid readiness timed out",
                          status["error"])
            self.assertFalse(status["hybrid_verified"])
            self.runtime.process.wait(timeout=5)
            self.assertIsNotNone(self.runtime.process.poll())

    def test_decode_pipeline_flags_activation_and_standard_rollback(self):
        self.hybrid_runtime(hybrid_decode_pipeline=True)
        status = self.load()
        flags = json.loads(status["logs"][0])
        self.assertTrue(status["hybrid_decode_pipeline"])
        self.assertTrue(status["hybrid_overlap_verified"])
        self.assertTrue(status["hybrid_gate_up_verified"])
        self.assertTrue(status["hybrid_verified"])
        for field in ("hybrid_stage_input", "hybrid_overlap", "hybrid_fuse_gate_up"):
            self.assertEqual(flags[field], "1")
        self.assertEqual(flags["hybrid_boundary"], "gpu")
        self.runtime.stop()
        status = self.load(execution_mode="standard")
        flags = json.loads(status["logs"][0])
        for field in ("hybrid_stage_input", "hybrid_overlap", "hybrid_boundary", "hybrid_fuse_gate_up"):
            self.assertIsNone(flags[field])
        for field in ("hybrid_decode_pipeline", "hybrid_overlap_verified", "hybrid_gate_up_verified"):
            self.assertFalse(status[field])

    def test_decode_pipeline_requires_backend_acknowledgement(self):
        self.hybrid_runtime(hybrid_decode_pipeline=True, load_timeout=0.4)
        model = self.root / "hybrid-no-pipeline.gguf"
        write_metadata(model, HYBRID_METADATA)
        self.request("POST", "/api/v1/model/load", {"model": str(model)})
        status = self.wait_state("error")
        self.assertIn("hybrid readiness timed out", status["error"])
        self.assertFalse(status["hybrid_verified"])

    def test_async_ids_require_verified_backend_and_do_not_leak_into_standard(self):
        self.hybrid_runtime(hybrid_decode_pipeline=True, hybrid_async_ids=True)
        status = self.load()
        self.assertTrue(status["hybrid_async_ids"])
        self.assertTrue(status["hybrid_async_ids_verified"])
        self.assertEqual(json.loads(status["logs"][0])["hybrid_async_ids"], "1")
        self.runtime.stop()
        missing = self.root / "hybrid-no-async-ids.gguf"
        write_metadata(missing, HYBRID_METADATA)
        with mock.patch.object(self.runtime, "load_timeout", 0.4):
            self.request("POST", "/api/v1/model/load", {"model": str(missing)})
            status = self.wait_state("error")
        self.assertFalse(status["hybrid_verified"])
        self.assertIn("async-ids", status["error"])
        self.runtime.stop()
        status = self.load(execution_mode="standard")
        self.assertFalse(status["hybrid_async_ids"])
        self.assertFalse(status["hybrid_async_ids_verified"])
        self.assertIsNone(json.loads(status["logs"][0])["hybrid_async_ids"])

    def test_hosted_moe_requires_markers_and_sets_validated_policy(self):
        self.hybrid_runtime(hybrid_decode_pipeline=True, hybrid_async_ids=True, hybrid_hosted=True)
        self.assertTrue(self.runtime.status()["engine_capabilities"]["hosted"])
        status = self.load()
        self.assertFalse(status["hybrid_hosted"])
        self.assertEqual(status["hybrid_variant"], "classic")
        self.assertIsNone(json.loads(status["logs"][0])["hybrid_hosted"])
        self.runtime.stop()
        status = self.load(hybrid_variant="hosted")
        self.assertTrue(status["hybrid_verified"])
        self.assertTrue(status["hybrid_hosted"])
        self.assertTrue(status["hybrid_hosted_verified"])
        launch = json.loads(status["logs"][0])
        self.assertEqual(launch["hybrid_hosted"], "1")
        self.assertEqual(launch["host_mailbox"], "1")
        self.assertEqual(launch["hybrid_policy"], "lfu")
        self.assertEqual(launch["hybrid_lfu"], ["1", "6"])
        self.assertIsNone(launch["hybrid_stage_input"])
        self.assertIsNone(launch["hybrid_boundary"])
        self.assertEqual(launch["hybrid_async_ids"], "1")
        self.runtime.stop()
        missing = self.root / "hybrid-hosted-missing.gguf"
        write_metadata(missing, HYBRID_METADATA)
        with mock.patch.object(self.runtime, "load_timeout", 0.4):
            self.request("POST", "/api/v1/model/load", {"model": str(missing), "hybrid_variant": "hosted"})
            status = self.wait_state("error")
        self.assertFalse(status["hybrid_verified"])
        self.assertIn("hosted", status["error"])
        self.runtime.stop()
        status = self.load(execution_mode="standard")
        self.assertFalse(status["hybrid_hosted"])
        launch = json.loads(status["logs"][0])
        self.assertIsNone(launch["hybrid_hosted"])
        self.assertIsNone(launch["host_mailbox"])

    def test_rejected_backend_arguments_explain_the_wrong_or_old_executable(self):
        for stem, expected in (("not-a-server", "not a llama.cpp server"), ("old-server", "rejected --load-mode")):
            model = self.root / f"{stem}.gguf"
            write_metadata(model, {"general.architecture": "qwen3"})
            code, _, body = self.request("POST", "/api/v1/model/load", {"model": str(model)})
            self.assertEqual(code, 202, body)
            status = self.wait_state("error")
            self.assertIn(expected, status["error"])
            self.runtime.stop()

    def test_hosted_moe_rejects_staged_transfer_and_mtp(self):
        self.runtime.stop(closing=True)
        self.hybrid_runtime(hybrid_hosted=True, hybrid_transfer="staged")
        code, _, body = self.request("POST", "/api/v1/model/load",
                                     {"model": str(self.model), "hybrid_variant": "hosted"})
        self.assertEqual(code, 400, body)
        self.assertIn(b"direct registered transfers", body)
        self.assertIsNone(self.runtime.process)
        self.runtime.stop(closing=True)
        self.hybrid_runtime(enable_speculation=True, hybrid_generic=True, execution_mode="auto", hybrid_hosted=True,
                            hybrid_generic_transfer="direct")
        draft = self.mtp_models()
        code, _, body = self.request("POST", "/api/v1/model/load", {
            "model": str(self.model), "execution_mode": "hybrid", "draft_type": "mtp",
            "draft_model": str(draft), "draft_tokens": 4, "expert_cache_mib": 64, "hybrid_variant": "hosted",
        })
        self.assertEqual(code, 400, body)
        self.assertIn(b"not been validated with MTP", body)
        self.assertIsNone(self.runtime.process)

    def test_decode_pipeline_does_not_claim_overlap_from_configuration_alone(self):
        self.hybrid_runtime(hybrid_decode_pipeline=True)
        model = self.root / "hybrid-pipeline-pending.gguf"
        write_metadata(model, HYBRID_METADATA)
        status = self.load(model=str(model))
        self.assertTrue(status["hybrid_verified"])
        self.assertTrue(status["hybrid_decode_pipeline"])
        self.assertFalse(status["hybrid_overlap_verified"])
        self.assertFalse(status["hybrid_gate_up_verified"])

    def test_hybrid_rejects_conflicting_settings_before_spawning(self):
        self.hybrid_runtime()
        for extra in ({"placement": "cpu"}, {"context": 8192}, {"load_mode": "none"},
                      {"expert_cache_mib": 0}, {"host_op_offload": True},
                      {"fit_target_mib": 512}, {"op_offload_min_batch": 128},
                      {"draft_model": str(self.model)}):
            with self.subTest(extra=extra):
                code, _, body = self.request("POST", "/api/v1/model/load", {"model": str(self.model), **extra})
                self.assertEqual(code, 400, body)
                self.assertIsNone(self.runtime.process)

    def test_hybrid_large_context_requires_explicit_profile_budget(self):
        self.hybrid_runtime(hybrid_context=262144)
        code, _, body = self.request("POST", "/api/v1/model/load",
                                    {"model": str(self.model), "context": 65536})
        self.assertEqual(code, 400, body)
        self.assertIn(b"262144 context", body)
        self.assertIsNone(self.runtime.process)
        status = self.load()
        self.assertEqual(status["requested_context"], 262144)
        self.assertEqual(status["context"], 262144)
        self.assertTrue(status["hybrid_verified"])

    def test_hybrid_context_budget_validation(self):
        for context in (True, 511, 262145, 262144.0, "262144"):
            with self.subTest(context=context), self.assertRaises(ValueError):
                app.Runtime(str(self.backend), hybrid_context=context)

    def test_monitor_cursor_validation_and_bounded_endpoint(self):
        for query in ("after=-1", "after=1.5", "after=abc", "after=", "after=1&after=2",
                      "after=99999999999999999", "unknown=0"):
            with self.subTest(query=query):
                self.assertEqual(self.request("GET", "/api/v1/monitor?" + query)[0], 400)
        self.runtime.monitor.stop_event.set()
        self.assertEqual(self.request("GET", "/api/v1/monitor?after=0")[0], 200)

    def test_proxy_observes_actual_timings_without_retaining_content(self):
        self.load()
        code, _, _ = self.request("POST", "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "reasoning"}], "stream": True,
            "stream_options": {"include_usage": True}})
        self.assertEqual(code, 200)
        metrics = self.runtime._monitor_backend()
        self.assertEqual(metrics["last_tokens_per_second"], 123.5)
        self.assertEqual(metrics["tokens_per_second"], 123.5)
        self.assertEqual(metrics["speed_source"], "backend_final_timings")
        self.assertEqual(self.runtime._monitor_backend()["tokens_per_second"], 0)
        self.assertEqual(metrics["output_tokens"], 730)
        self.assertFalse(metrics["generation_active"])
        self.assertEqual(metrics["context_source"], "backend_slot")
        self.assertNotIn("Working on the answer", json.dumps(metrics))
        self.assertNotIn("not executable", json.dumps(metrics))
        self.runtime.stop()
        self.assertIsNone(self.runtime._monitor_backend()["last_tokens_per_second"])

    def test_automatic_profile_selects_supported_layout_and_standard_for_other_models(self):
                patched = self.root / "patched-server.py"
                shutil.copyfile(self.backend, patched)
                patched.chmod(0o755)
                self.hybrid_runtime(execution_mode="auto", hybrid_executable=str(patched))
                status = self.load()
                self.assertEqual(status["execution_mode"], "auto")
                self.assertEqual(status["backend"], str(patched))
                self.assertEqual(status["execution_profile"], "experimental-hybrid-direct")
                self.assertTrue(status["hybrid_verified"])
                self.runtime.stop()
                write_metadata(self.model, {"general.architecture": "gemma3", "general.file_type": 15})
                status = self.load()
                self.assertEqual(status["execution_profile"], "standard")
                self.assertEqual(status["backend"], str(self.backend))
                self.assertFalse(status["hybrid_verified"])
                self.assertIn("not supported", status["selection_reason"])
                self.assertIsNone(status["execution_warning"])
                flags = json.loads(status["logs"][0])
                self.assertIsNone(flags["hybrid_plan"])
                self.assertIsNone(flags["register_host"])
                self.runtime.stop()
                code, _, body = self.request("POST", "/api/v1/model/load",
                                            {"model": str(self.model), "execution_mode": "hybrid"})
                self.assertEqual(code, 400, body)
                self.assertIsNone(self.runtime.process)
                write_metadata(self.model, HYBRID_METADATA)
                self.assertTrue(self.load()["hybrid_verified"])

    def test_standard_override_uses_original_backend_even_for_a_supported_model(self):
                self.hybrid_runtime(execution_mode="auto")
                status = self.load(execution_mode="standard")
                self.assertEqual(status["execution_profile"], "standard")
                self.assertFalse(status["hybrid_verified"])
                self.assertIsNone(json.loads(status["logs"][0])["hybrid_plan"])
                self.runtime.stop()
                self.assertEqual(self.load()["execution_profile"], "experimental-hybrid-direct")

    def test_a_different_quantization_or_layout_does_not_reuse_a_bound_training_plan(self):
                self.hybrid_runtime(execution_mode="auto")
                for field, value in (("general.file_type", 7), ("gpt-oss.block_count", 24),
                                     ("gpt-oss.expert_used_count", 8), ("gpt-oss.feed_forward_length", 5760)):
                    write_metadata(self.model, {**HYBRID_METADATA, field: value})
                    status = self.load()
                    self.assertEqual(status["execution_profile"], "standard")
                    self.runtime.stop()
                self.assertFalse(app.supports_hybrid({**HYBRID_METADATA, "gpt-oss.expert_used_count": True}))

    def test_bad_metadata_is_not_a_silent_standard_fallback(self):
                self.hybrid_runtime(execution_mode="auto")
                for data in (b"GGUF", b"GGUF" + struct.pack("<IQQ", 3, 0, 100001),
                             b"GGUF" + struct.pack("<IQQQ", 3, 0, 1, 65537)):
                    self.model.write_bytes(data)
                    code, _, body = self.request("POST", "/api/v1/model/load", {"model": str(self.model)})
                    self.assertEqual(code, 400, body)
                    self.assertIn(b"Cannot select", body)
                    self.assertIsNone(self.runtime.process)

    def test_metadata_reader_skips_vocabulary_arrays_and_bounds_allocations(self):
        def string(value):
                    raw = value.encode()
                    return struct.pack("<Q", len(raw)) + raw
        architecture = string("general.architecture") + struct.pack("<I", 8) + string("qwen3")
        vocabulary = (string("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 2) +
                              string("hello") + string("world"))
        self.model.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 2) + architecture + vocabulary)
        self.assertEqual(app.model_metadata(self.model), {"general.architecture": "qwen3"})
        for suffix in (struct.pack("<I", 99), struct.pack("<IIQ", 9, 4, 1000001),
                               struct.pack("<IIQ", 9, 4, 999999), struct.pack("<I", 8) + struct.pack("<Q", 2**40)):
                    self.model.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 2) +
                                           architecture + string("unused.key") + suffix)
                    with self.assertRaises(ValueError):
                        app.model_metadata(self.model)
        self.model.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 2) + architecture * 2)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
                    app.model_metadata(self.model)

    def test_invalid_installed_profile_fails_before_binding_or_loading(self):
        path = self.root / "invalid-profile.json"
        path.write_text('{"schema_version": 99}')
        result = subprocess.run([sys.executable, str(APP_PATH), "--port", "0", "--no-browser",
                                         "--hybrid-profile", str(path)], capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode, 2)
        self.assertIn("Invalid pinned hybrid installation profile", result.stderr)
        self.assertNotIn("SYNAPSE: http", result.stdout)

    def test_persistent_profile_requires_pinned_identity_and_absolute_paths(self):
                self.hybrid_runtime()
                path = self.root / "profile.json"
                profile = {"schema_version": 1, "backend_commit": app.PINNED_LLAMA_COMMIT,
                           "executable": str(self.backend), "plan": str(self.plan), "cuda_plugin": str(self.plugin)}
                path.write_text(json.dumps(profile))
                options = app.read_hybrid_profile(path)
                self.assertEqual(options["hybrid_plan"], self.plan)
                self.assertFalse(options["hybrid_decode_pipeline"])
                path.write_text(json.dumps({**profile, "decode_pipeline": True}))
                self.assertTrue(app.read_hybrid_profile(path)["hybrid_decode_pipeline"])
                path.write_text(json.dumps({**profile, "decode_pipeline": True, "async_ids": True}))
                self.assertTrue(app.read_hybrid_profile(path)["hybrid_async_ids"])
                self.assertFalse(app.read_hybrid_profile(path)["hybrid_hosted"])
                path.write_text(json.dumps({**profile, "hosted_moe": True}))
                self.assertTrue(app.read_hybrid_profile(path)["hybrid_hosted"])
                for changes in ({"schema_version": True}, {"backend_commit": "wrong"},
                                {"executable": "relative"}, {"plan": None}, {"unexpected": 1},
                                {"decode_pipeline": "true"}, {"decode_pipeline": 1},
                                {"async_ids": "true"}, {"async_ids": 1}, {"async_ids": True},
                                {"hosted_moe": "true"}, {"hosted_moe": 1}):
                    path.write_text(json.dumps({**profile, **changes}))
                    with self.assertRaises(ValueError):
                        app.read_hybrid_profile(path)

    def test_generic_layout_detection_does_not_require_a_model_name_or_quantization(self):
        for architecture, experts, active, width, ff in (
                        ("llama", 8, 2, 4096, 14336), ("qwen2moe", 60, 4, 2048, 1408),
                        ("qwen3moe", 128, 8, 2048, 768), ("cohere2moe", 64, 4, 1536, 512),
                        ("future-moe", 7, 3, 96, 192)):
                    metadata = {"general.architecture": architecture, "general.file_type": 15,
                                f"{architecture}.block_count": 48, f"{architecture}.embedding_length": width,
                                f"{architecture}.feed_forward_length": ff, f"{architecture}.expert_count": experts,
                                f"{architecture}.expert_used_count": active}
                    with self.subTest(architecture=architecture):
                        self.assertTrue(app.supports_hybrid(metadata))
                        self.assertEqual(app.moe_layout(metadata)["expert_count"], experts)
        metadata = {"general.architecture": "future-moe", "future-moe.block_count": 3,
                            "future-moe.embedding_length": 96, "future-moe.expert_count": 7,
                            "future-moe.expert_used_count": [1, 2, 3], "future-moe.expert_feed_forward_length": [64, 96, 128]}
        self.assertTrue(app.supports_hybrid(metadata))
        for changes in ({"future-moe.expert_used_count": [1, 2]},
                                {"future-moe.expert_used_count": [1, 2, 8]},
                                {"future-moe.expert_used_count": True}):
                    self.assertFalse(app.supports_hybrid({**metadata, **changes}))

    def test_generic_plan_does_not_reuse_a_different_models_trained_experts(self):
        self.hybrid_runtime(hybrid_generic=True, hybrid_context=2048, hybrid_cache_mib=64)
        other = {"general.architecture": "qwen2moe", "general.file_type": 7,
                         "qwen2moe.block_count": 3, "qwen2moe.embedding_length": 96,
                         "qwen2moe.feed_forward_length": 192, "qwen2moe.expert_count": 7, "qwen2moe.expert_used_count": 3,
                         "qwen2moe.context_length": 1024}
        write_metadata(self.model, other)
        status = self.load(execution_mode="hybrid")
        self.assertEqual(status["execution_profile"], "experimental-hybrid-staged")
        self.assertTrue(status["hybrid_verified"])
        self.assertEqual(status["context"], 1024)
        self.assertEqual(status["hybrid_context"], 1024)
        self.assertEqual(status["hybrid_context_budget"], 2048)
        self.assertEqual(status["expert_cache_mib"], 64)
        self.assertIsNone(status["hybrid_plan_sha256"])
        flags = json.loads(status["logs"][0])
        self.assertEqual(flags["hybrid_plan"], "auto")
        self.assertIsNone(flags["hybrid_direct"])
        self.assertIsNone(flags["register_host"])
        self.runtime.stop()
        status = self.load(execution_mode="auto")
        self.assertEqual(status["execution_profile"], "standard")
        self.assertIn("native fitting is preferred", status["selection_reason"])
        self.runtime.stop()
        with self.model.open("r+b") as model:
                    model.truncate(64*1024*1024 + 1)
        status = self.load(execution_mode="auto")
        self.assertEqual(status["execution_profile"], "experimental-hybrid-staged")
        self.assertTrue(status["hybrid_verified"])

    def test_rejected_concurrent_model_load_does_not_poison_active_plan_markers(self):
        self.hybrid_runtime(hybrid_generic=True)
        slow = self.root / "slow.gguf"
        write_metadata(slow, HYBRID_METADATA)
        code, _, _ = self.request("POST", "/api/v1/model/load", {"model": str(slow), "execution_mode": "hybrid"})
        self.assertEqual(code, 202)
        before = self.runtime.status()
        expected_experts = self.runtime.hybrid_experts
        write_metadata(self.model, {"general.architecture": "qwen2moe", "general.file_type": 7,
                                   "qwen2moe.block_count": 3, "qwen2moe.embedding_length": 96,
                                   "qwen2moe.feed_forward_length": 192, "qwen2moe.expert_count": 7,
                                   "qwen2moe.expert_used_count": 3})
        code, _, _ = self.request("POST", "/api/v1/model/load", {"model": str(self.model), "execution_mode": "hybrid"})
        self.assertEqual(code, 409)
        self.assertEqual(self.runtime.hybrid_experts, expected_experts)
        self.assertEqual(self.runtime.status()["hybrid_plan_sha256"], before["hybrid_plan_sha256"])
        self.assertEqual(self.runtime.status()["model"], str(slow))

    def test_manual_causal_budget_does_not_change_automatic_or_bound_plan_budgets(self):
        self.hybrid_runtime(hybrid_generic=True, hybrid_context=2048, hybrid_cache_mib=64,
                            hybrid_generic_cache_mib=32, hybrid_generic_transfer="direct")
        other = {"general.architecture": "future-moe", "future-moe.block_count": 3,
                 "future-moe.embedding_length": 96, "future-moe.feed_forward_length": 192,
                 "future-moe.expert_count": 7, "future-moe.expert_used_count": 3,
                 "future-moe.context_length": 1024, "split.count": 2}
        write_metadata(self.model, other)
        status = self.load(execution_mode="hybrid", expert_cache_mib=24)
        self.assertEqual(status["expert_cache_mib"], 24)
        self.assertEqual(status["hybrid_generic_cache_mib"], 32)
        self.assertEqual(status["hybrid_cache_mib"], 64)
        self.assertIn("Explicit causal residency budget: 24 MiB", status["selection_reason"])
        flags = json.loads(status["logs"][0])
        self.assertEqual(flags["hybrid_plan"], "auto")
        self.assertEqual(flags["expert_cache_mib"], "24")
        self.runtime.stop()
        for value in (0, -1, True, 65537):
            code, _, _ = self.request("POST", "/api/v1/model/load",
                                     {"model": str(self.model), "execution_mode": "hybrid", "expert_cache_mib": value})
            self.assertEqual(code, 400)
        code, _, _ = self.request("POST", "/api/v1/model/load",
                                 {"model": str(self.model), "execution_mode": "auto", "expert_cache_mib": 24})
        self.assertEqual(code, 400)
        write_metadata(self.model, HYBRID_METADATA)
        code, _, _ = self.request("POST", "/api/v1/model/load",
                                 {"model": str(self.model), "execution_mode": "hybrid", "expert_cache_mib": 24})
        self.assertEqual(code, 400)
        status = self.load(execution_mode="hybrid")
        self.assertEqual(status["expert_cache_mib"], 64)
        self.assertEqual(json.loads(status["logs"][0])["hybrid_plan"], str(self.plan))

    def test_generic_budget_and_direct_transfer_are_independent_of_bound_plan(self):
        self.hybrid_runtime(hybrid_generic=True, hybrid_context=2048, hybrid_cache_mib=64,
                            hybrid_generic_cache_mib=32, hybrid_generic_transfer="direct")
        other = {"general.architecture": "future-moe", "future-moe.block_count": 3,
                 "future-moe.embedding_length": 96, "future-moe.feed_forward_length": 192,
                 "future-moe.expert_count": 7, "future-moe.expert_used_count": 3,
                 "future-moe.context_length": 1024}
        write_metadata(self.model, other)
        status = self.load(execution_mode="hybrid")
        self.assertEqual(status["expert_cache_mib"], 32)
        self.assertEqual(status["hybrid_cache_mib"], 64)
        self.assertEqual(status["hybrid_generic_cache_mib"], 32)
        self.assertEqual(status["hybrid_generic_transfer"], "direct")
        self.assertEqual(status["execution_profile"], "experimental-hybrid-direct")
        self.assertTrue(status["hybrid_verified"])
        flags = json.loads(status["logs"][0])
        self.assertEqual(flags["hybrid_plan"], "auto")
        self.assertEqual(flags["expert_cache_mib"], "32")
        self.assertEqual(flags["hybrid_direct"], "1")
        self.assertEqual(flags["register_host"], "1")
        self.runtime.stop()
        write_metadata(self.model, HYBRID_METADATA)
        status = self.load(execution_mode="hybrid")
        self.assertEqual(status["expert_cache_mib"], 64)
        self.assertEqual(status["hybrid_plan_sha256"], self.runtime.hybrid_plan_sha256)
        self.assertEqual(json.loads(status["logs"][0])["hybrid_plan"], str(self.plan))

    def test_generic_budget_requests_do_not_poison_live_model(self):
        self.hybrid_runtime(hybrid_generic=True, hybrid_cache_mib=64, hybrid_generic_cache_mib=32)
        other = {"general.architecture": "future-moe", "future-moe.block_count": 3,
                 "future-moe.embedding_length": 96, "future-moe.feed_forward_length": 192,
                 "future-moe.expert_count": 7, "future-moe.expert_used_count": 3, "split.count": 2}
        write_metadata(self.model, other)
        before = self.load(execution_mode="hybrid")
        for mode, expected_code, message in (("auto", 400, "32 MiB residency"),
                                             ("hybrid", 409, "Unload the current model")):
            with self.subTest(mode=mode):
                code, _, body = self.request("POST", "/api/v1/model/load",
                                            {"model": str(self.model), "execution_mode": mode,
                                             "expert_cache_mib": 64})
                self.assertEqual(code, expected_code, body)
                self.assertIn(message, body.decode())
                status = self.runtime.status()
                self.assertEqual(status["hybrid_plan_sha256"], before["hybrid_plan_sha256"])
                self.assertEqual(status["expert_cache_mib"], 32)
                self.assertTrue(status["hybrid_verified"])

    def test_generic_options_are_validated_and_preserve_auto_plan_defaults(self):
        self.hybrid_runtime()
        profile = {"schema_version": 2, "backend_commit": app.PINNED_LLAMA_COMMIT,
                   "executable": str(self.backend), "plan": "auto", "cuda_plugin": str(self.plugin),
                   "context": 2048, "cache_mib": 64, "transfer": "direct"}
        path = self.root / "generic-options.json"
        path.write_text(json.dumps(profile))
        runtime = app.Runtime(str(self.backend), **app.read_hybrid_profile(path))
        self.assertEqual(runtime.hybrid_generic_cache_mib, 64)
        self.assertEqual(runtime.active_hybrid_transfer, "direct")
        for changes in ({"generic_cache_mib": None}, {"generic_cache_mib": True},
                        {"generic_cache_mib": 0}, {"generic_cache_mib": 65537},
                        {"generic_cache_mib": "32"}, {"generic_transfer": None},
                        {"generic_transfer": "unknown"}, {"generic_transfer": True}):
            path.write_text(json.dumps({**profile, **changes}))
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                app.read_hybrid_profile(path)
        path.write_text(json.dumps({**profile, "generic_cache_mib": 32, "generic_transfer": "staged"}))
        runtime = app.Runtime(str(self.backend), **app.read_hybrid_profile(path))
        self.assertEqual(runtime.expert_cache_mib, 32)
        self.assertEqual(runtime.active_hybrid_transfer, "staged")
        for changes in ({"hybrid_generic_cache_mib": True}, {"hybrid_generic_cache_mib": 0},
                        {"hybrid_generic_cache_mib": 65537}, {"hybrid_generic_transfer": "unknown"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                app.Runtime(str(self.backend), **changes)

    def test_generic_installation_profile_accepts_causal_initialization_and_binds_trained_plans(self):
        self.hybrid_runtime()
        path = self.root / "generic-profile.json"
        profile = {"schema_version": 2, "backend_commit": app.PINNED_LLAMA_COMMIT,
                           "executable": str(self.backend), "plan": "auto", "cuda_plugin": str(self.plugin),
                           "context": 2048, "cache_mib": 64, "transfer": "staged"}
        path.write_text(json.dumps(profile))
        options = app.read_hybrid_profile(path)
        self.assertEqual(options["hybrid_plan"], "auto")
        self.assertTrue(options["hybrid_generic"])
        runtime = app.Runtime(str(self.backend), execution_mode="auto", **options)
        self.assertEqual(runtime.hybrid_cache_mib, 64)
        self.assertIsNone(runtime.hybrid_plan_sha256)
        path.write_text(json.dumps({**profile, "plan": str(self.plan)}))
        with self.assertRaisesRegex(ValueError, "requires model_layout"):
                    app.read_hybrid_profile(path)
        path.write_text(json.dumps({**profile, "plan": str(self.plan), "model_layout": app.moe_layout(HYBRID_METADATA)}))
        self.assertEqual(app.read_hybrid_profile(path)["hybrid_layout"], app.moe_layout(HYBRID_METADATA))

    def test_native_backend_context_adjustment_is_visible_and_reports_actual_size(self):
        model = self.root / "context-cap.gguf"
        model.write_bytes(b"GGUF")
        status = self.load(model=model, context=4096)
        self.assertEqual(status["requested_context"], 4096)
        self.assertEqual(status["context"], 2048)
        self.assertIn("adjusted", status["context_warning"])
        self.assertEqual(status["state"], "ready")

    def test_hybrid_validates_launch_paths_and_plan(self):
        self.hybrid_runtime()
        for extra in ({"hybrid_plan": self.plan}, {"hybrid_cuda_plugin": self.plugin},
                      {"hybrid_plan": self.plan, "hybrid_cuda_plugin": self.plugin,
                       "backend_kind": "ik_llama.cpp"}):
            with self.subTest(extra=extra):
                with self.assertRaises(ValueError):
                    app.Runtime(str(self.backend), **extra)
        for content in ("", "0 7\n0 7\n", "36 0\n", "0 128\n", "not a plan\n", "#"*(1024*1024 + 1)):
            self.plan.write_text(content)
            with self.assertRaises(ValueError):
                app.Runtime(str(self.backend), hybrid_plan=self.plan, hybrid_cuda_plugin=self.plugin,
                            hybrid_layout=app.moe_layout(HYBRID_METADATA))
        code, _, body = self.request("POST", "/api/v1/model/load", {"model": str(self.model)})
        self.assertEqual(code, 400, body)
        self.assertIsNone(self.runtime.process)

    def test_host_execution_controls_are_explicit(self):
        status = self.load(host_op_offload=False, cpu_poll=0, op_offload_min_batch=128)
        self.assertFalse(status["host_op_offload"])
        self.assertEqual(status["cpu_poll"], 0)
        flags = json.loads(status["logs"][0])
        self.assertTrue(flags["no_op_offload"])
        self.assertEqual(flags["poll"], "0")
        self.assertEqual(status["op_offload_min_batch"], 128)
        self.assertEqual(flags["op_offload_min_batch"], "128")

    def test_host_execution_defaults_preserve_backend_behavior(self):
        status = self.load()
        flags = json.loads(status["logs"][0])
        self.assertFalse(flags["no_op_offload"])
        self.assertEqual(flags["poll"], "50")
        self.assertEqual(flags["op_offload_min_batch"], "32")

    def test_offload_threshold_cannot_be_overridden_by_shell(self):
        with mock.patch.dict(os.environ, {"GGML_OP_OFFLOAD_MIN_BATCH": "1"}):
            status = self.load()
        self.assertEqual(json.loads(status["logs"][0])["op_offload_min_batch"], "32")

    def test_invalid_host_execution_controls_are_rejected(self):
        for extra in ({"host_op_offload": 0}, {"host_op_offload": "false"},
                      {"cpu_poll": True}, {"cpu_poll": -1}, {"cpu_poll": 101},
                      {"op_offload_min_batch": True}, {"op_offload_min_batch": 0},
                      {"op_offload_min_batch": 8193}):
            code, _, _ = self.request("POST", "/api/v1/model/load", {"model": str(self.model), **extra})
            self.assertEqual(code, 400)
        self.runtime.backend_kind = "ik_llama.cpp"
        for extra in ({"host_op_offload": False}, {"cpu_poll": 0}, {"op_offload_min_batch": 128}):
            code, _, _ = self.request("POST", "/api/v1/model/load", {"model": str(self.model), **extra})
            self.assertEqual(code, 400)
        self.assertIsNone(self.runtime.process)

    def test_explicit_execution_settings_and_cache_flags(self):
        write_metadata(self.model, HYBRID_METADATA)
        threads = min(2, os.cpu_count() or 1)
        status = self.load(cpu_threads=threads, batch_threads=1, load_mode="none",
                           expert_cache_mib=8192)
        self.assertEqual(status["cpu_threads"], threads)
        self.assertEqual(status["batch_threads"], 1)
        self.assertEqual(status["load_mode"], "none")
        self.assertEqual(status["expert_cache_mib"], 8192)
        flags = json.loads(status["logs"][0])
        self.assertEqual(flags["threads"], str(threads))
        self.assertEqual(flags["batch_threads"], "1")
        self.assertEqual(flags["load_mode"], "none")
        self.assertEqual(flags["expert_cache_mib"], "8192")
        self.assertEqual(flags["gpu_layers"], "all")
        self.assertTrue(flags["cpu_moe"])
        self.assertTrue(status["native_cache_active"])
        self.assertEqual(status["execution_profile_id"], "standard-native-cache")

    def test_native_cache_requires_activation_and_clears_verification_on_unload(self):
        write_metadata(self.model, HYBRID_METADATA)
        status = self.load(expert_cache_mib=4096, execution_mode="standard")
        self.assertTrue(status["native_cache_active"])
        self.assertEqual(status["native_cache_mib"], 4096)
        self.runtime.stop()

        self.assertFalse(self.runtime.status()["native_cache_active"])
        for stem in ("native-cache-no-markers", "native-cache-disabled", "native-cache-partial"):
            model = self.root / (stem + ".gguf")
            write_metadata(model, HYBRID_METADATA)
            with mock.patch.object(app, "NATIVE_CACHE_VERIFICATION_TIMEOUT", 0.1):
                code, _, body = self.request("POST", "/api/v1/model/load",
                                             {"model": str(model), "execution_mode": "standard", "expert_cache_mib": 4096})
                self.assertEqual(code, 202, body)
                status = self.wait_state("error")
            self.assertFalse(status["native_cache_active"])
            self.assertIn("cache", status["error"].lower())
            if stem == "native-cache-partial":
                self.assertIn("partial cache activation is not accepted", status["error"])
            self.assertIsNotNone(self.runtime.process.poll())
            self.runtime.stop()

    def test_native_cache_does_not_inherit_unqualified_sharing_or_precision_bundles(self):
        write_metadata(self.model, HYBRID_METADATA)
        with mock.patch.dict(os.environ, {"LLAMA_MOE_CPU": "auto", "LLAMA_MOE_TAIL_SKIP": "7",
                                         "GGML_CUDA_Q8_CACHE": "1"}):
            status = self.load(execution_mode="standard", expert_cache_mib=4096)
        flags = json.loads(status["logs"][0])
        self.assertIsNone(flags["native_cpu_share"])
        self.assertIsNone(flags["native_q8_cache"])
        self.assertEqual(flags["native_defaults_off"], "1")
        self.assertEqual(flags["native_tail_skip"], "0")
        self.assertTrue(status["native_cache_verified"])

    def test_legacy_native_cache_retains_counters_without_cpu_miss_count(self):
        write_metadata(self.model, HYBRID_METADATA)
        settings = {"model": str(self.model), "execution_mode": "standard", "expert_cache_mib": 4096}
        capabilities = self.runtime.status()["engine_capabilities"]
        self.assertTrue(capabilities["native_cache"])
        self.assertFalse(capabilities["native_cache_cpu_share"])
        status = self.load(**settings)
        self.assertTrue(status["native_cache_verified"])
        self.assertEqual(status["native_cache_statistics"], {})
        self.runtime.stop()
        stats = self.runtime.status()["native_cache_statistics"]["ubatch <= 8"]
        self.assertEqual((stats["hits"], stats["misses"], stats["hit_rate_percent"], stats["uploaded_mib"]),
                         (80, 20, 80.0, 12.5))
        self.assertNotIn("cpu_misses", stats)

    def test_native_cache_cpu_share_is_diagnostic_only(self):
        write_metadata(self.model, HYBRID_METADATA)
        backend = self.root / "llama-server-cpu-share.py"
        shutil.copyfile(self.backend, backend)
        self.runtime.stop(closing=True)
        self.runtime = self.server.runtime = app.Runtime(str(backend))
        self.assertTrue(self.runtime.status()["engine_capabilities"]["native_cache_cpu_share"])
        with mock.patch.dict(os.environ, {"LLAMA_ARG_MOE_CACHE_CPU_SHARE": "1"}):
            status = self.load(execution_mode="standard", expert_cache_mib=4096, moe_cache_cpu_share=0.95)
        self.assertNotIn("--moe-cache-cpu-share", self.runtime.process.args)
        self.assertIsNone(json.loads(status["logs"][0])["inherited_cache_cpu_share"])
        self.assertTrue(status["native_cache_verified"])
        self.assertEqual(status["native_cache_statistics"], {})
        self.runtime.stop()
        stats = self.runtime.status()["native_cache_statistics"]
        self.assertEqual(stats["ubatch <= 8"]["cpu_misses"], 15)
        self.assertEqual(stats["ubatch <= 8"]["misses"], 20)
        self.assertEqual(stats["ubatch  > 8"]["cpu_misses"], 0)
        self.assertEqual(stats["ubatch  > 8"]["uploaded_mib"], 24.0)

    def test_auto_tune_remembers_native_cache_winner_and_falls_back_after_allocation_failures(self):
        hardware = {"platform": "Linux", "gpus": [{"name": "NVIDIA fixture", "vram_total_bytes": 16 * 1024**3}]}
        for stem, expected in (("tuning-native-cache-fast", 15360), ("tuning-native-cache-limit", 4096),
                               ("tuning-native-cache-slow", 0)):
            model = self.root / (stem + ".gguf")
            write_metadata(model, {**HYBRID_METADATA, "gpt-oss.context_length": 8192})
            with mock.patch.object(self.server.tuner, "hardware", return_value=hardware):
                code, _, body = self.request("POST", "/api/v1/tuning/start", {"model": str(model), "confirm": True})
                self.assertEqual(code, 202, body)
                report = self.wait_tuning("completed")
            self.assertEqual(report["recommendation"]["settings"]["expert_cache_mib"], expected)
            status = self.runtime.status()
            self.assertEqual(status["execution_mode"], "auto")
            self.assertEqual(status["expert_cache_mib"], expected)
            self.assertFalse(status["hybrid_active"])
            self.assertEqual(status["native_cache_active"], bool(expected))
            choice = self.server.choices.lookup(model, "f16", self.server._machine())
            self.assertEqual(choice["profile_id"], "standard-native-cache" if expected else "standard-auto")
            self.runtime.stop()

    def test_auto_tune_capacity_probe_requests_low_reasoning_without_model_name_rules(self):
        model = self.root / "tuning-reasoning.gguf"
        write_metadata(model, {"general.architecture": "gpt-oss", "gpt-oss.context_length": 1024})
        code, _, body = self.request("POST", "/api/v1/tuning/start", {"model": str(model), "confirm": True})
        self.assertEqual(code, 202, body)
        report = self.wait_tuning("completed")
        self.assertTrue(report["trials"][0]["capacity_passed"])

    def test_auto_tune_retries_only_the_reported_thinking_setting_conflict(self):
        for name, state in (("tuning-thinking-conflict", "completed"),
                            ("tuning-thinking-other-error", "error")):
            with self.subTest(name=name):
                model = self.root / f"{name}.gguf"
                write_metadata(model, {"general.architecture": "gpt-oss", "gpt-oss.context_length": 1024})
                code, _, body = self.request("POST", "/api/v1/tuning/start",
                                             {"model": str(model), "confirm": True})
                self.assertEqual(code, 202, body)
                report = self.wait_tuning(state)
                if state == "completed":
                    self.assertTrue(report["trials"][0]["capacity_passed"])
                else:
                    self.assertIn("Unexpected template error", report["trials"][0]["error"])
                self.runtime.stop()

    def test_auto_tune_does_not_retry_an_unconfirmed_native_cache(self):
        model = self.root / "native-cache-no-markers.gguf"
        write_metadata(model, {**HYBRID_METADATA, "gpt-oss.context_length": 1024})
        hardware = {"platform": "Linux", "gpus": [{"name": "NVIDIA fixture", "vram_total_bytes": 16 * 1024**3}]}
        with mock.patch.object(self.server.tuner, "hardware", return_value=hardware), \
             mock.patch.object(app, "NATIVE_CACHE_VERIFICATION_TIMEOUT", 0.1):
            self.assertEqual(self.request("POST", "/api/v1/tuning/start", {"model": str(model), "confirm": True})[0], 202)
            report = self.wait_tuning("completed")
        cached = [trial for trial in report["trials"] if trial["settings"]["expert_cache_mib"]]
        self.assertEqual(len(cached), 1)
        self.assertFalse(cached[0]["capacity_passed"])
        self.assertEqual(report["recommendation"]["settings"]["expert_cache_mib"], 0)

    def test_engine_choices_invalidate_when_a_native_backend_library_changes(self):
        library = self.backend.parent / "libllama.so"
        library.write_bytes(b"first library build")
        machine = self.server._machine()
        entry = {"settings": {**app._profiles.settings("standard-auto"), "context": 8192,
                              "cpu_threads": 8, "batch_threads": 16, "expert_cache_mib": 0, "kv_cache_type": "f16"},
                 "goal": "balanced", "measured_at": 1.0, "decode_tokens_per_second": 100.0,
                 "standard_decode_tokens_per_second": 100.0}
        self.server.choices.remember(self.model, machine, entry)
        self.assertIsNotNone(self.server.choices.lookup(self.model, "f16", self.server._machine()))
        library.write_bytes(b"second, different library build")
        self.assertIsNone(self.server.choices.lookup(self.model, "f16", self.server._machine()))

    def test_invalid_execution_settings(self):
        for extra in ({"cpu_threads": True}, {"cpu_threads": 0},
                      {"cpu_threads": (os.cpu_count() or 1) + 1},
                      {"batch_threads": 0}, {"batch_threads": "4"},
                      {"load_mode": "unrestricted"}, {"expert_cache_mib": -1},
                      {"expert_cache_mib": True}, {"expert_cache_mib": 65537},
                      {"expert_cache_mib": 1024, "placement": "cpu"}):
            code, _, body = self.request("POST", "/api/v1/model/load",
                                        {"model": str(self.model), **extra})
            self.assertEqual(code, 400, body)
        self.assertIsNone(self.runtime.process)

    def test_default_threads_count_physical_cores_within_affinity(self):
        def topology(path, *args, **kwargs):
            cpu = int(path.parent.parent.name.removeprefix("cpu"))
            return "0" if path.name == "physical_package_id" else str(cpu % 2)
        with mock.patch.object(app, "available_cpus", return_value={0, 1, 2, 3}), \
                mock.patch.object(app.sys, "platform", "linux"):
            with mock.patch.object(Path, "read_text", autospec=True, side_effect=topology):
                self.assertEqual(app.default_cpu_threads(), 2)

    def test_portable_thread_default_does_not_read_linux_topology(self):
        with mock.patch.object(app, "available_cpus", return_value={0, 1, 2, 3}), \
                mock.patch.object(app.sys, "platform", "darwin"), \
                mock.patch.object(Path, "read_text", side_effect=AssertionError("Linux topology read")):
            self.assertEqual(app.default_cpu_threads(), 4)

    def test_explicit_experimental_backend_adapter(self):
        self.runtime.backend_kind = "ik_llama.cpp"
        status = self.load(load_mode="none")
        self.assertEqual(status["backend_kind"], "ik_llama.cpp")
        flags = json.loads(status["logs"][0])
        self.assertEqual(flags["gpu_layers"], "999")
        self.assertEqual(flags["fit"], "enabled")
        self.assertEqual(flags["fit_margin"], "1024")
        self.assertTrue(flags["no_mmap"])
        self.assertIsNone(flags["fit_target"])

    def test_experimental_backend_rejects_unverified_modes(self):
        self.runtime.backend_kind = "ik_llama.cpp"
        for extra in ({"placement": "cpu"}, {"expert_cache_mib": 1024}):
            code, _, body = self.request("POST", "/api/v1/model/load",
                                        {"model": str(self.model), **extra})
            self.assertEqual(code, 400, body)
            self.assertIn(b"experimental ik_llama.cpp", body)
        self.assertIsNone(self.runtime.process)

    def test_dflash_flags_are_explicit_and_backend_specific(self):
        self.runtime.enable_speculation = True
        draft = self.root / "draft.gguf"
        draft.write_bytes(b"GGUF")
        status = self.load(draft_model=str(draft), draft_tokens=5, fit_target_mib=4096)
        flags = json.loads(status["logs"][0])
        self.assertEqual(status["draft_model"], str(draft))
        self.assertEqual(status["draft_type"], "dflash")
        self.assertTrue(status["speculation_verified"])
        self.assertEqual(status["fit_target_mib"], 4096)
        self.assertEqual(flags["spec_type"], "draft-dflash")
        self.assertEqual(flags["draft_tokens"], "5")
        self.assertEqual(flags["draft_gpu_layers"], "all")
        self.assertEqual(flags["fit_target"], "4096")
        self.assertTrue(flags["jinja"])
        self.assertEqual(flags["flash_attn"], "on")
        self.runtime.stop()
        self.runtime.backend_kind = "ik_llama.cpp"
        status = self.load(draft_model=str(draft), draft_tokens=9, fit_target_mib=4096)
        flags = json.loads(status["logs"][0])
        self.assertEqual(flags["spec_type"], "dflash:n_max=9,p_min=0.0")
        self.assertEqual(flags["draft_gpu_layers"], "999")
        self.assertEqual(flags["fit_margin"], "4096")

    def test_invalid_dflash_configuration(self):
        self.runtime.enable_speculation = True
        draft = self.root / "draft.gguf"
        draft.write_bytes(b"GGUF")
        for extra in ({"draft_model": "/missing.gguf"}, {"draft_model": str(self.model)},
                      {"draft_tokens": True}, {"draft_tokens": 0}, {"draft_tokens": 33},
                      {"fit_target_mib": True}, {"fit_target_mib": 127},
                      {"draft_model": str(draft), "placement": "cpu"},
                      {"draft_model": str(draft), "expert_cache_mib": 1024}):
            code, _, body = self.request("POST", "/api/v1/model/load",
                                        {"model": str(self.model), **extra})
            self.assertEqual(code, 400, body)
        self.assertIsNone(self.runtime.process)

    def test_dflash_is_disabled_by_default(self):
        draft = self.root / "draft.gguf"
        draft.write_bytes(b"GGUF")
        code, _, body = self.request("POST", "/api/v1/model/load",
                                    {"model": str(self.model), "draft_model": str(draft)})
        self.assertEqual(code, 400)
        self.assertIn(b"--experimental-speculation", body)
        self.assertFalse(self.runtime.status()["speculation_enabled"])
        self.assertIsNone(self.runtime.process)

    def mtp_models(self):
        write_metadata(self.model, MTP_METADATA)
        draft = self.root / "native-mtp.gguf"
        write_metadata(draft, {**MTP_METADATA, "qwen4exp.block_count": 3,
                               "qwen4exp.nextn_predict_layers": 1})
        return draft

    def test_mtp_is_explicit_and_verified_in_standard_mode(self):
        self.runtime.enable_speculation = True
        draft = self.mtp_models()
        status = self.load(draft_model=str(draft), draft_type="mtp")
        flags = json.loads(status["logs"][0])
        self.assertEqual(flags["spec_type"], "draft-mtp")
        self.assertEqual(flags["draft_tokens"], "4")
        self.assertEqual(flags["draft_gpu_layers"], "all")
        self.assertFalse(flags["jinja"])
        self.assertIsNone(flags["flash_attn"])
        self.assertEqual(status["draft_type"], "mtp")
        self.assertTrue(status["speculation_verified"])
        self.runtime.stop()
        status = self.load()
        self.assertEqual(status["draft_type"], "none")
        self.assertFalse(status["speculation_verified"])
        self.assertIsNone(json.loads(status["logs"][0])["draft_model"])

    def test_hybrid_mtp_uses_explicit_native_optin_and_bounded_target_batch(self):
        self.runtime.stop(closing=True)
        self.hybrid_runtime(enable_speculation=True, hybrid_generic=True, execution_mode="auto")
        draft = self.mtp_models()
        with mock.patch.dict(os.environ, {"VRAMBRIDGE_HYBRID_MTP": "0", "VRAMBRIDGE_HYBRID_BATCH": "32"}):
            status = self.load(execution_mode="hybrid", draft_type="mtp", draft_model=str(draft),
                               draft_tokens=4, expert_cache_mib=64)
        flags = json.loads(status["logs"][0])
        self.assertEqual(flags["spec_type"], "draft-mtp")
        self.assertEqual(flags["hybrid_mtp"], "1")
        self.assertEqual(flags["hybrid_batch"], "5")
        self.assertEqual(flags["hybrid_plan"], "auto")
        self.assertEqual(status["draft_type"], "mtp")
        self.assertTrue(status["hybrid_verified"])
        self.assertTrue(status["speculation_verified"])
        self.runtime.stop()
        code, _, body = self.request("POST", "/api/v1/model/load", {
            "model": str(self.model), "execution_mode": "hybrid", "draft_type": "mtp",
            "draft_model": str(draft), "draft_tokens": 32, "expert_cache_mib": 64,
        })
        self.assertEqual(code, 400, body)
        self.assertIn(b"31 draft tokens", body)
        self.assertIsNone(self.runtime.process)

    def test_configuring_speculation_does_not_enable_a_draft_and_hybrid_dflash_stays_blocked(self):
        self.runtime.stop(closing=True)
        self.hybrid_runtime(enable_speculation=True)
        status = self.load()
        self.assertTrue(status["hybrid_verified"])
        self.assertEqual(status["draft_type"], "none")
        self.assertIsNone(status["draft_model"])
        self.assertIsNone(json.loads(status["logs"][0])["hybrid_mtp"])
        self.runtime.stop()
        draft = self.root / "dflash.gguf"
        draft.write_bytes(b"GGUF")
        code, _, body = self.request("POST", "/api/v1/model/load", {
            "model": str(self.model), "draft_type": "dflash", "draft_model": str(draft),
        })
        self.assertEqual(code, 400, body)
        self.assertIn(b"Standard mode for DFlash", body)
        self.assertIsNone(self.runtime.process)

    def test_invalid_mtp_configuration_fails_before_starting_backend(self):
        self.runtime.enable_speculation = True
        draft = self.mtp_models()
        for extra in ({"draft_type": "unknown"}, {"draft_type": ["mtp"]},
                      {"draft_type": "mtp"}, {"draft_type": "none", "draft_model": str(draft)},
                      {"draft_type": "mtp", "draft_model": str(self.model)},
                      {"draft_type": "mtp", "draft_model": str(draft), "placement": "cpu"}):
            code, _, body = self.request("POST", "/api/v1/model/load", {"model": str(self.model), **extra})
            self.assertEqual(code, 400, body)
            self.assertIsNone(self.runtime.process)
        for changes in ({"general.architecture": "qwen4exp-mtp"},
                        {"qwen4exp.embedding_length": 128},
                        {"qwen4exp.nextn_predict_layers": 0},
                        {"qwen4exp.vocab_size": 32}):
            write_metadata(draft, {**MTP_METADATA, "qwen4exp.nextn_predict_layers": 1, **changes})
            code, _, body = self.request("POST", "/api/v1/model/load", {
                "model": str(self.model), "draft_type": "mtp", "draft_model": str(draft),
            })
            self.assertEqual(code, 400, body)
            self.assertIn(b"Cannot use draft model", body)
            self.assertIsNone(self.runtime.process)
        self.runtime.backend_kind = "ik_llama.cpp"
        code, _, body = self.request("POST", "/api/v1/model/load", {
            "model": str(self.model), "draft_type": "mtp", "draft_model": str(draft),
        })
        self.assertEqual(code, 400, body)
        self.assertIn(b"official llama.cpp", body)

    def test_mtp_target_only_fallback_cannot_be_marked_ready(self):
        self.runtime.enable_speculation = True
        draft = self.mtp_models()
        model = self.root / "mtp-fallback.gguf"
        write_metadata(model, MTP_METADATA)
        with mock.patch.object(app, "SPECULATION_VERIFICATION_TIMEOUT", 0.1):
            code, _, body = self.request("POST", "/api/v1/model/load", {
                "model": str(model), "draft_type": "mtp", "draft_model": str(draft),
            })
            self.assertEqual(code, 202, body)
            with self.assertLogs("synapse", level="ERROR"):
                status = self.wait_state("error")
        self.assertFalse(status["speculation_verified"])
        self.assertIn("Target-only fallback is not accepted", status["error"])
        self.assertIsNotNone(self.runtime.process.poll())

    def test_auto_tune_cancellation_restores_mtp_method_and_verified_draft(self):
        self.runtime.enable_speculation = True
        draft = self.mtp_models()
        write_metadata(self.model, {**MTP_METADATA, "qwen4exp.context_length": 8192})
        self.load(draft_type="mtp", draft_model=str(draft), context=4096)
        apply = self.server.tuner._apply

        def cancel_apply(runtime, settings, budget, *, restoring, **extra):
            if not restoring:
                self.server.tuner.cancel()
            return apply(runtime, settings, budget, restoring=restoring, **extra)

        with mock.patch.object(self.server.tuner, "_apply", side_effect=cancel_apply):
            self.assertEqual(self.request("POST", "/api/v1/tuning/start",
                                         {"model": str(self.model), "confirm": True})[0], 202)
            result = self.wait_tuning("cancelled")
        self.assertIsNone(result["recommendation"])
        status = self.runtime.status()
        self.assertEqual(status["draft_type"], "mtp")
        self.assertEqual(status["draft_model"], str(draft))
        self.assertEqual(status["context"], 4096)
        self.assertTrue(status["speculation_verified"])

    def test_hybrid_mtp_requires_backend_confirmation_of_target_verification_batch(self):
        self.runtime.stop(closing=True)
        self.hybrid_runtime(enable_speculation=True, hybrid_generic=True)
        draft = self.mtp_models()
        model = self.root / "hybrid-mtp-no-batch.gguf"
        write_metadata(model, MTP_METADATA)
        with mock.patch.object(app, "HYBRID_VERIFICATION_TIMEOUT", 0.1):
            code, _, body = self.request("POST", "/api/v1/model/load", {
                "model": str(model), "draft_type": "mtp", "draft_model": str(draft),
                "expert_cache_mib": 64, "execution_mode": "hybrid",
            })
            self.assertEqual(code, 202, body)
            with self.assertLogs("synapse", level="ERROR"):
                status = self.wait_state("error")
        self.assertTrue(status["speculation_verified"])
        self.assertFalse(status["hybrid_verified"])
        self.assertIn("Unconfirmed: mtp", status["error"])

    def test_process_resource_usage(self):
        self.load()
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            status = self.runtime.status()
            resources = status["resources"]
            if resources and resources["cpu_logical_cores"] is not None:
                break
            time.sleep(0.05)
        self.assertIsNotNone(resources)
        self.assertGreater(resources["rss_bytes"], 0)
        for key in ("anonymous_bytes", "file_backed_bytes"):
            if resources[key] is not None:
                self.assertGreaterEqual(resources[key], 0)
        self.assertGreater(resources["system_available_ram_bytes"], 0)
        self.assertGreaterEqual(resources["cpu_logical_cores"], 0)
        self.assertIsNone(status["resource_error"])
        self.runtime.stop()
        self.assertIsNone(self.runtime.status()["resources"])

    def test_resource_sampling_failure_is_visible(self):
        self.load()
        with mock.patch.object(app.system_probe(), "process", side_effect=PermissionError("test denied")):
            self.runtime._sample_resources(self.runtime.process)
            self.assertIn("test denied", self.runtime.status()["resource_error"])
            self.assertIsNone(self.runtime.status()["resources"])
            self.assertEqual(self.runtime.status()["state"], "ready")

    def test_invalid_load_inputs(self):
        for values in ({}, {"model": 5}, {"model": "/missing.gguf"},
                       {"model": str(self.model), "context": True},
                       {"model": str(self.model), "context": 511},
                       {"model": str(self.model), "context": 262145},
                       {"model": str(self.model), "context": 262144.0},
                       {"model": str(self.model), "context": "262144"},
                       {"model": str(self.model), "placement": "magic"}):
            self.assertEqual(self.request("POST", "/api/v1/model/load", values)[0], 400)
        self.model.write_bytes(b"not-a-model")
        self.assertEqual(self.request("POST", "/api/v1/model/load", {"model": str(self.model)})[0], 400)

    def test_backend_failure_and_recovery(self):
        failed = self.root / "fail.gguf"
        failed.write_bytes(b"GGUF")
        self.assertEqual(self.request("POST", "/api/v1/model/load", {"model": str(failed)})[0], 202)
        status = self.wait_state("error")
        self.assertIn("code 7", status["error"])
        self.load()
        self.assertIsNone(self.runtime.status()["error"])

    def test_loading_is_cancellable(self):
        slow = self.root / "slow.gguf"
        slow.write_bytes(b"GGUF")
        self.assertEqual(self.request("POST", "/api/v1/model/load", {"model": str(slow)})[0], 202)
        process = self.runtime.process
        self.request("POST", "/api/v1/model/unload", {})
        self.assertIsNotNone(process.poll())
        time.sleep(0.3)
        self.assertEqual(self.runtime.status()["state"], "stopped")

    def test_loading_timeout(self):
        slow = self.root / "slow.gguf"
        slow.write_bytes(b"GGUF")
        self.runtime.load_timeout = 0.1
        self.request("POST", "/api/v1/model/load", {"model": str(slow)})
        status = self.wait_state("error")
        self.assertIn("timed out", status["error"])
        self.assertIsNotNone(self.runtime.process.poll())

    def test_backend_crash_after_ready(self):
        self.load()
        self.runtime.process.terminate()
        self.runtime.process.wait(timeout=5)
        self.assertIn("exited", self.wait_state("error")["error"])
        self.assertEqual(self.request("GET", "/v1/models")[0], 503)

    def test_gpu_init_failure_is_not_a_successful_cpu_fallback(self):
        model = self.root / "gpu-fail.gguf"
        model.write_bytes(b"GGUF")
        code, _, _ = self.request("POST", "/api/v1/model/load", {"model": str(model)})
        self.assertEqual(code, 202)
        status = self.wait_state("error")
        self.assertIn("CUDA initialization failed", status["error"])
        self.assertIn("CPU-only", status["error"])
        self.assertEqual(self.request("GET", "/v1/models")[0], 503)
        self.runtime.process.wait(timeout=6)
        self.assertIsNotNone(self.runtime.process.poll())
        self.assertEqual(self.runtime.status()["state"], "error")

    def test_explicit_cpu_mode_does_not_require_cuda(self):
        model = self.root / "gpu-fail.gguf"
        model.write_bytes(b"GGUF")
        status = self.load(model=model, placement="cpu")
        self.assertEqual(status["state"], "ready")
        self.assertIsNone(status["error"])

    def test_chat_and_backend_errors(self):
        self.load()
        payload = {"messages": [{"role": "user", "content": "hello"}], "model": "anything"}
        code, _, body = self.request("POST", "/v1/chat/completions", payload)
        self.assertEqual(code, 200)
        self.assertEqual(json.loads(body)["model"], "local-model")
        payload["messages"][0]["content"] = "backend-error"
        code, _, body = self.request("POST", "/v1/chat/completions", payload)
        self.assertEqual(code, 400)
        self.assertIn(b"Context limit", body)

    def test_stream_and_finite_request_admission(self):
        self.load()
        payload = {"messages": [{"role": "user", "content": "hello"}], "stream": True}
        code, headers, body = self.request("POST", "/v1/chat/completions", payload)
        self.assertEqual(code, 200)
        self.assertIn("text/event-stream", headers["Content-Type"])
        self.assertIn(b"data: [DONE]", body)
        self.assertIn(b"<script>not executable</script>", body)
        self.runtime.chat_lock.acquire()
        try:
            serial = self.runtime.generation_serial
            with mock.patch.object(app, "CHAT_QUEUE_TIMEOUT", 0.05):
                code, _, body = self.request("POST", "/v1/chat/completions", payload)
            self.assertEqual(code, 503)
            self.assertIn(b"Timed out waiting", body)
            self.assertTrue(self.runtime.chat_lock.locked())
            self.assertEqual(self.runtime.generation_serial, serial)
            self.wait_queued(0)
        finally:
            self.runtime.chat_lock.release()

    def test_overlapping_compaction_requests_wait_in_fifo_order(self):
        self.load()
        first = self.open_chat("wait", stream=True)
        response = first.getresponse()
        self.assertEqual(response.status, 200)
        self.assertTrue(self.runtime.chat_lock.locked())
        second = self.open_chat("compaction")
        self.wait_queued(1)
        third = self.open_chat("continue")
        self.wait_queued(2)
        self.assertEqual(self.request("GET", "/v1/models")[0], 200)
        self.assertEqual(self.request("GET", "/api/v1/status")[0], 200)
        self.assertIn(b"data: [DONE]", response.read())
        for expected, client in ((2, second), (3, third)):
            reply = client.getresponse()
            self.assertEqual(reply.status, 200)
            self.assertEqual(json.loads(reply.read())["fixture_request_index"], expected)
        self.wait_queued(0)
        self.assertTrue(self.runtime.chat_lock.acquire(timeout=1))
        self.runtime.chat_lock.release()

    def test_cancelled_queue_head_is_removed_without_running_its_prompt(self):
        self.load()
        self.runtime.chat_lock.acquire()
        held = True
        try:
            cancelled = self.open_chat("cancelled compaction")
            self.wait_queued(1)
            following = self.open_chat("continue")
            self.wait_queued(2)
            serial = self.runtime.generation_serial
            cancelled.close()
            self.wait_queued(1)
            self.assertEqual(self.runtime.generation_serial, serial)
            self.runtime.chat_lock.release()
            held = False
            response = following.getresponse()
            self.assertEqual(response.status, 200)
            self.assertEqual(json.loads(response.read())["fixture_request_index"], 1)
            self.wait_queued(0)
        finally:
            if held:
                self.runtime.chat_lock.release()

    def test_chat_queue_has_exact_capacity_and_rejects_tuning(self):
        self.load()
        self.runtime.chat_lock.acquire()
        clients = []
        try:
            for count in range(1, app.MAX_QUEUED_CHATS + 1):
                clients.append(self.open_chat())
                self.wait_queued(count)
            code, _, body = self.request("POST", "/v1/chat/completions",
                                        {"messages": [{"role": "user", "content": "overflow"}]})
            self.assertEqual(code, 429)
            self.assertIn(b"queue is full", body)
            self.assertEqual(self.server.status()["chat_queued"], 4)
            code, _, body = self.request("POST", "/api/v1/tuning/start",
                                        {"model": str(self.model), "confirm": True})
            self.assertEqual(code, 409)
            self.assertIn(b"queued chat", body)
        finally:
            for client in clients:
                client.close()
            self.wait_queued(0)
            self.runtime.chat_lock.release()
        reply = self.open_chat().getresponse()
        self.assertEqual(json.loads(reply.read())["fixture_request_index"], 1)

    def test_unloading_model_cancels_waiting_requests(self):
        self.load()
        self.runtime.chat_lock.acquire()
        try:
            waiting = self.open_chat()
            self.wait_queued(1)
            self.assertEqual(self.request("POST", "/api/v1/model/unload", {})[0], 200)
            response = waiting.getresponse()
            self.assertEqual(response.status, 503)
            self.assertIn(b"model changed", response.read())
            self.wait_queued(0)
            self.assertIsNone(self.runtime.process)
        finally:
            self.runtime.chat_lock.release()

    def test_closing_server_cancels_waiting_requests(self):
        self.load()
        self.runtime.chat_lock.acquire()
        try:
            waiting = self.open_chat()
            self.wait_queued(1)
            self.server.closing.set()
            response = waiting.getresponse()
            self.assertEqual(response.status, 503)
            self.assertIn(b"model changed", response.read())
            self.wait_queued(0)
        finally:
            self.runtime.chat_lock.release()

    def test_disconnect_cancels_prompt_processing_before_response_headers(self):
        self.load()
        client = self.open_chat("prefill-wait")
        deadline = time.monotonic() + 3
        while not any("fixture: waiting for first response" in line for line in self.runtime.status()["logs"]):
            if time.monotonic() >= deadline:
                self.fail("Backend did not begin processing the prompt.")
            time.sleep(0.01)
        self.assertTrue(self.runtime.chat_lock.locked())
        messages = []
        with mock.patch.object(app.LOG, "info", side_effect=lambda text, *args: messages.append(text % args)):
            client.close()
            deadline = time.monotonic() + 1
            while self.runtime.chat_lock.locked() and time.monotonic() < deadline:
                time.sleep(0.01)
        stacks = [[f"{entry.name}:{entry.lineno}" for entry in traceback.extract_stack(frame)
                   if entry.name in ("_proxy", "watch_client")]
                  for frame in sys._current_frames().values()]
        self.assertFalse(self.runtime.chat_lock.locked(),
                         f"Cancellation messages: {messages[-6:]}; proxy/watcher stacks: {[s for s in stacks if s]}")
        self.wait_queued(0)

    def test_client_reset_during_prefill_shuts_down_the_upstream_socket(self):
        self.load()
        original_select = app.select.select
        for response_ready in (False, True):
            with self.subTest(response_ready=response_ready):
                backend_waiting, cancelled = threading.Event(), threading.Event()
                client = mock.Mock()
                upstream = mock.Mock()
                upstream.shutdown.side_effect = lambda _: cancelled.set()
                connection = mock.Mock(sock=upstream, timeout=120)

                def reset(*args):
                    self.assertTrue(backend_waiting.wait(2))
                    raise ConnectionResetError("simulated Windows client reset")

                def getresponse():
                    self.assertTrue(response_ready, "Cancelled prefill must not enter the blocking header read.")
                    backend_waiting.set()
                    self.assertTrue(cancelled.wait(2), "Client reset did not interrupt the upstream response wait.")
                    raise http.client.RemoteDisconnected("cancelled")

                client.recv.side_effect = reset
                connection.getresponse.side_effect = getresponse
                handler = app.Handler.__new__(app.Handler)
                handler.server, handler.connection = self.server, client

                def readable(readers, writers, errors, timeout):
                    if readers == [client]:
                        return readers, [], []
                    if readers == [upstream]:
                        if not response_ready:
                            backend_waiting.set()
                        return (readers, [], []) if response_ready else ([], [], [])
                    return original_select(readers, writers, errors, timeout)

                with mock.patch.object(app.select, "select", side_effect=readable), \
                        mock.patch.object(self.runtime, "connection", return_value=(connection, "fixture-key")):
                    handler._proxy("POST", "/v1/chat/completions",
                                   {"messages": [{"role": "user", "content": "prefill-wait"}]})
                self.assertTrue(cancelled.wait(2))
                upstream.shutdown.assert_called_once_with(app.socket.SHUT_RDWR)
                connection.close.assert_called_once()
                self.assertFalse(self.runtime.chat_lock.locked())

    def test_disconnect_cancels_stream(self):
        self.load()
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        payload = {"messages": [{"role": "user", "content": "wait"}], "stream": True}
        connection.request("POST", "/v1/chat/completions", json.dumps(payload),
                           {"Content-Type": "application/json"})
        response = connection.getresponse()
        self.assertEqual(response.status, 200)
        self.assertTrue(self.runtime.chat_lock.locked())
        response.close()
        connection.close()
        deadline = time.monotonic() + 2
        while self.runtime.chat_lock.locked() and time.monotonic() < deadline:
            time.sleep(0.03)
        self.assertFalse(self.runtime.chat_lock.locked())

    def test_reasoning_usage_and_timings_are_forwarded(self):
        self.load()
        for prompt in ("reasoning", "reasoning-limit"):
            payload = {
                "messages": [{"role": "user", "content": prompt}], "stream": True,
                "max_tokens": 8192, "stream_options": {"include_usage": True},
                "timings_per_token": True,
            }
            code, _, body = self.request("POST", "/v1/chat/completions", payload)
            self.assertEqual(code, 200)
            events = [json.loads(line[6:]) for line in body.splitlines()
                      if line.startswith(b"data: ") and line != b"data: [DONE]"]
            self.assertEqual(events[0]["choices"][0]["delta"]["reasoning_content"],
                             "Working on the answer.")
            self.assertEqual(events[-1]["usage"]["completion_tokens"], 730)
            self.assertEqual(events[-2]["timings"]["predicted_per_second"], 123.5)
            self.assertEqual(events[-2]["choices"][0]["finish_reason"],
                             "length" if prompt == "reasoning-limit" else "stop")

    def test_host_and_origin_restrictions(self):
        for headers in ({"Host": "attacker.example"},
                        {"Origin": "https://attacker.example"},
                        {"Origin": "null"},
                        {"Sec-Fetch-Site": "cross-site"}):
            self.assertEqual(self.request("GET", "/api/v1/status", headers=headers)[0], 403)
            self.assertEqual(self.request("POST", "/api/v1/model/unload", {}, headers)[0], 403)
            self.assertEqual(self.request("POST", "/api/v1/shutdown", {}, headers)[0], 403)
        self.assertEqual(self.request("GET", "/api/v1/status",
                                     headers={"Origin": f"http://127.0.0.1:{self.port}"})[0], 200)

    def test_network_access_requires_authentication_and_keeps_host_checks(self):
        token = "test-network-token"
        runtime = app.Runtime(str(self.backend))
        server = app.AppServer(("0.0.0.0", 0), runtime, access_token=token)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        port = server.server_address[1]

        def request(headers=None, path="/api/v1/status", method="GET", data=None):
            connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                supplied = {"Content-Type": "application/json"} if data is not None else {}
                supplied.update(headers or {})
                connection.request(method, path, body=json.dumps(data) if data is not None else None,
                                   headers=supplied)
                response = connection.getresponse()
                return response.status, dict(response.getheaders()), response.read()
            finally:
                connection.close()

        try:
            status, headers, _ = request()
            self.assertEqual(status, 200)
            self.assertNotIn("WWW-Authenticate", headers)

            basic = base64.b64encode(f"synapse:{token}".encode()).decode()
            self.assertEqual(request({"Authorization": f"Basic {basic}"})[0], 200)
            self.assertEqual(request({"Authorization": f"Bearer {token}"})[0], 200)
            self.assertEqual(request({"Authorization": f"Bearer wrong", "Host": "attacker.example"})[0], 403)
            self.assertEqual(request({"Authorization": f"Bearer {token}",
                                      "Origin": "http://attacker.example"})[0], 403)
            self.assertEqual(request({"Authorization": f"Basic {basic}"}, "/")[0], 200)

            settings = request(path="/api/v1/network/access")
            self.assertEqual(settings[0], 200)
            self.assertEqual(json.loads(settings[2]), {"network_access": True, "token": token})
            rotated = request(path="/api/v1/network/access/rotate", method="POST", data={})
            self.assertEqual(rotated[0], 200)
            self.assertNotEqual(json.loads(rotated[2])["token"], token)
        finally:
            runtime.stop(closing=True)
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)

    def test_network_guard_rejects_unauthenticated_nonlocal_peer(self):
        handler = object.__new__(app.Handler)
        handler.server = type("TestServer", (), {
            "server_address": ("0.0.0.0", 8080), "access_token": "test-network-token",
        })()
        handler.client_address = ("192.168.1.50", 12345)
        handler.connection = mock.Mock()
        handler.connection.getsockname.return_value = ("192.168.1.10", 8080)
        headers = {"Host": "192.168.1.10:8080"}
        handler.headers = mock.Mock()
        handler.headers.get.side_effect = lambda name, default=None: headers.get(name, default)
        with self.assertRaises(app.AppError) as error:
            handler._guard()
        self.assertEqual(error.exception.status, 401)
        with self.assertRaises(app.AppError) as error:
            handler._require_local_client()
        self.assertEqual(error.exception.status, 403)

    def test_network_cli_binds_and_prints_temporary_access_token(self):
        process = subprocess.Popen(
            [sys.executable, str(APP_PATH), "--host", "0.0.0.0", "--port", "0", "--no-browser",
             "--no-update-check", "--execution-mode", "standard"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        try:
            url_line = process.stdout.readline().strip()
            listener_line = process.stdout.readline().strip()
            token_line = process.stdout.readline().strip()
            self.assertTrue(url_line.startswith("SYNAPSE: http://127.0.0.1:"), url_line)
            self.assertIn("Listening on 0.0.0.0:", listener_line)
            self.assertTrue(token_line.startswith("Network access token (valid until shutdown): "), token_line)
            port = urlsplit(url_line.split(" ", 1)[1]).port
            token = token_line.rsplit(" ", 1)[1]
            for headers, expected in (({}, 200), ({"Authorization": f"Bearer {token}"}, 200)):
                connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                try:
                    connection.request("GET", "/api/v1/status", headers=headers)
                    response = connection.getresponse()
                    self.assertEqual(response.status, expected)
                    response.read()
                finally:
                    connection.close()
        finally:
            process.terminate()
            process.communicate(timeout=10)

    def test_request_validation(self):
        self.assertEqual(self.request("POST", "/api/v1/model/load", [])[0], 400)
        self.assertEqual(self.request("POST", "/api/v1/model/load", {},
                                     {"Content-Type": "text/plain"})[0], 415)
        self.assertEqual(self.request("POST", "/api/v1/model/load", {},
                                     {"Transfer-Encoding": "chunked"})[0], 400)
        self.assertEqual(self.request("POST", "/v1/chat/completions", {"messages": []})[0], 400)
        self.assertEqual(self.request("POST", "/v1/chat/completions",
                                     {"messages": [{}], "stream": "yes"})[0], 400)

    def test_request_size_boundary_is_checked_before_reading_oversized_body(self):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            connection.putrequest("POST", "/api/v1/model/load")
            connection.putheader("Content-Type", "application/json")
            connection.putheader("Content-Length", str(app.BODY_LIMIT + 1))
            connection.endheaders()
            response = connection.getresponse()
            self.assertEqual(response.status, 413)
            self.assertIn(b"8 MiB", response.read())
        finally:
            connection.close()
        base = json.dumps({"model": 3, "padding": ""})
        body = json.dumps({"model": 3, "padding": "x" * (app.BODY_LIMIT - len(base))})
        self.assertEqual(len(body.encode()), app.BODY_LIMIT)
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            connection.request("POST", "/api/v1/model/load", body, {"Content-Type": "application/json"})
            response = connection.getresponse()
            self.assertEqual(response.status, 400)
            self.assertIn(b"local GGUF", response.read())
        finally:
            connection.close()
        self.assertIsNone(self.runtime.process)

    @unittest.skipIf(sys.platform == "win32", "Windows TerminateProcess does not deliver a Python SIGTERM")
    def test_launcher_shuts_down_on_sigterm(self):
        process = subprocess.Popen(
            [sys.executable, str(APP_PATH), "--port", "0", "--no-browser",
             "--llama-server", str(self.backend), "--execution-mode", "standard"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            env={**os.environ, "XDG_CONFIG_HOME": str(self.root / "config"), "HOME": str(self.root)},
        )
        try:
            line = process.stdout.readline()
            self.assertIn("http://127.0.0.1:", line)
            port = urlsplit(line.split(" ", 1)[1].strip()).port
            backend_pid = None
            client = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                client.request("POST", "/api/v1/model/load",
                               json.dumps({"model": str(self.model)}),
                               {"Content-Type": "application/json"})
                response = client.getresponse()
                self.assertEqual(response.status, 202)
                response.read()
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline:
                    client.request("GET", "/api/v1/status")
                    response = client.getresponse()
                    status = json.loads(response.read())
                    if status["state"] == "ready":
                        backend_pid = json.loads(status["logs"][0])["pid"]
                        break
                    time.sleep(0.03)
                self.assertIsNotNone(backend_pid)
            finally:
                client.close()
            process.terminate()
            stdout, stderr = process.communicate(timeout=5)
            self.assertEqual(process.returncode, 0, stdout + stderr)
            with self.assertRaises(ProcessLookupError):
                os.kill(backend_pid, 0)
        finally:
            if process.poll() is None:
                process.kill()
                process.communicate(timeout=5)


if __name__ == "__main__":
    unittest.main()
