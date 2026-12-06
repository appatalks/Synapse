#!/usr/bin/env python3
"""SYNAPSE: local models, a local API, and live hardware monitoring."""

from __future__ import annotations

import argparse
import base64
from collections import deque
from functools import lru_cache
import hashlib
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import import_module
from importlib.resources import files
import ipaddress
import json
import logging
import os
from pathlib import Path
import platform
import re
import secrets
import select
import shutil
import signal
import socket
from socketserver import TCPServer
import struct
import subprocess
import sys
import threading
import tempfile
import time
from urllib.parse import parse_qs, urlsplit
import webbrowser

APP_PACKAGE = __package__ or Path(__file__).resolve().parent.name
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
__version__ = import_module(APP_PACKAGE).__version__
_telemetry = import_module(f"{APP_PACKAGE}.telemetry")
HardwareMonitor, number, rate, system_probe = (
    _telemetry.HardwareMonitor, _telemetry.number, _telemetry.rate, _telemetry.system_probe)
_updates = import_module(f"{APP_PACKAGE}.updates")
_tuning = import_module(f"{APP_PACKAGE}.tuning")
_settings = import_module(f"{APP_PACKAGE}.settings")
_profiles = import_module(f"{APP_PACKAGE}.profiles")
_strata = import_module(f"{APP_PACKAGE}.strata_profile")
_causal = import_module(f"{APP_PACKAGE}.causal_profile")
_model_library = import_module(f"{APP_PACKAGE}.model_library")

LOG = logging.getLogger("synapse")
WEB_ROOT = Path(__file__).with_name("web")
BODY_LIMIT = 8 * 1024 * 1024
RESPONSE_LIMIT = 8 * 1024 * 1024
MAX_QUEUED_CHATS = 4
CHAT_QUEUE_TIMEOUT = 15 * 60
MAX_CONTEXT = 1048576
STANDARD_CONTEXT_LIMIT = 262144
LONG_CONTEXT_WARNING = ("Contexts above 256K are experimental and not fully quality-qualified. "
                        "Attention cache uses host RAM; full-window prompts may take hours. "
                        "Capacity and performance depend on the model and available RAM.")
HYBRID_VERIFICATION_TIMEOUT = 60
KV_VERIFICATION_TIMEOUT = 60
SPECULATION_VERIFICATION_TIMEOUT = 60
NATIVE_CACHE_VERIFICATION_TIMEOUT = 60
PROJECTOR_VERIFICATION_TIMEOUT = 60
HYBRID_CHECK_LABELS = {
    "hybrid": "hybrid dispatcher activation", "coverage": "full routed-layer coverage",
    "context": "actual context size", "direct": "direct transfers", "registered": "host-memory registration",
    "staged": "bounded staging", "pipeline": "decode pipeline configuration", "async-ids": "protected GPU IDs",
    "mtp": "bounded MTP target verification batches",
}
PINNED_LLAMA_COMMIT = "620d2225cc436ab0b001e3200e590e3b286ef9ab"
HYBRID_WARNING = (
    "Experimental tensor-derived MoE dispatch. Measured speedups cover limited tested MoE configurations, not every model. "
    "Strict model diagnostics and an answer check remain failed. About 57 GiB of RAM stays pinned "
    "during the measured 120B direct-DMA profile; other layouts and staged transfers differ. "
    "Direct registration enforces a 64 GiB cap and 24 GiB available-RAM headroom. "
    "Unload releases resources. Speculation is disabled by default."
)


def available_cpus() -> set[int]:
    if hasattr(os, "sched_getaffinity"):
        return set(os.sched_getaffinity(0))
    return set(range(os.cpu_count() or 1))


def user_config_dir() -> Path:
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local")) / "SYNAPSE"
    if sys.platform == "darwin":
        return Path.home() / "Library/Application Support/SYNAPSE"
    return Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "synapse"


def default_cpu_threads() -> int:
    cpus = available_cpus()
    if sys.platform != "linux":
        return min(8, len(cpus))
    try:
        physical = set()
        for cpu in cpus:
            root = Path("/sys/devices/system/cpu") / f"cpu{cpu}" / "topology"
            physical.add(((root / "physical_package_id").read_text().strip(),
                          (root / "core_id").read_text().strip()))
        return max(1, len(physical))
    except OSError as exc:
        LOG.warning("Physical CPU topology unavailable; using affinity-based thread count: %s", exc)
        return max(1, len(cpus) - 2)


def backend_executable(value: str) -> str | None:
    path = Path(value).expanduser()
    if path.suffix.lower() == ".py" and path.is_file():
        return str(path.resolve())
    return shutil.which(value)


@lru_cache(maxsize=16)
def _llama_help_options(executable: str, size: int, modified: int) -> frozenset[str]:
    command = ([sys.executable] if executable.lower().endswith(".py") else []) + [executable, "--help"]
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith(("LLAMA_", "GGML_", "STRATA_", "VRAMBRIDGE_"))}
    environment["CUDA_VISIBLE_DEVICES"] = ""
    try:
        with tempfile.TemporaryFile() as output:
            result = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, env=environment, timeout=3)
            output.seek(0)
            text = output.read(65536).decode("utf-8", errors="replace")
        if result.returncode == 0:
            declarations = re.findall(r"(?m)^[ \t]*(-{1,2}[\w-]+(?:,[ \t]*-{1,2}[\w-]+)*)(?=[ \t\r]|$)", text)
            return frozenset(option.strip() for declaration in declarations for option in declaration.split(","))
    except (OSError, subprocess.SubprocessError):
        pass
    return frozenset()


def llama_help_options(executable: str | None) -> frozenset[str]:
    if executable is None:
        return frozenset()
    try:
        path = Path(executable).resolve(strict=True)
        info = path.stat()
        return _llama_help_options(str(path), info.st_size, info.st_mtime_ns)
    except OSError:
        return frozenset()


NATIVE_CACHE_FLAGS = {"--cpu-moe", "--moe-cache-mib"}
HY4_FLAGS = {"--lazy-mode", "--load-mode", "--fit-target", "--jinja"}
HY4_MARKERS = {"engram", "cuda", "context"}
NATIVE_CACHE_CPU_SHARE_FLAG = "--moe-cache-cpu-share"
NATIVE_CACHE_COUNTERS = re.compile(
    r"\bllama_moe_cache: (?P<bucket>ubatch\s*[<>]=?\s*8): hits = (?P<hits>\d+), "
    r"misses = (?P<misses>\d+)(?: \((?P<cpu_misses>\d+) on the CPU\))?, "
    r"hit rate = (?P<hit_rate>\d+(?:\.\d+)?)%, uploaded = (?P<uploaded>\d+(?:\.\d+)?) MiB")


BACKEND_ARGUMENT_ERROR = re.compile(
    r"(?:invalid argument|unknown argument|unrecognized arguments?|unknown option|unknown flag)[:\s]+'?(-{1,2}[\w-]+)",
    re.IGNORECASE)


def backend_argument_error(argument: str, executable: str | None) -> str:
    name = Path(executable or "llama-server").name
    if argument in ("--model", "-m", "--port", "--host", "--api-key"):
        return (f"{name} does not accept {argument}, so it is not a llama.cpp server. Point SYNAPSE at the "
                "llama-server executable (llama-server.exe on Windows) from the same llama.cpp release, "
                "not llama-cli, llama, LM Studio or Ollama tools.")
    return (f"{name} rejected {argument}. This llama-server build is older or different from the "
            f"llama.cpp b11669 (commit {PINNED_LLAMA_COMMIT[:7]}) release SYNAPSE targets; install that "
            "release or newer. See backend output below.")


class AppError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def browse_models(value: object = None) -> dict:
    if value is not None and (not isinstance(value, str) or not value.strip() or len(value) > 4096):
        raise AppError(400, "Enter a local folder path or leave it unspecified to start at Home.")
    try:
        folder = Path.home() if value is None else Path(value).expanduser()
        if not folder.is_absolute():
            raise AppError(400, "Use an absolute local folder path.")
        folder = folder.resolve(strict=True)
        if folder.is_file() and folder.suffix.lower() == ".gguf":
            folder = folder.parent
        if not folder.is_dir():
            raise AppError(400, "Choose a folder or a local GGUF model.")
        entries = []
        scanned, truncated = 0, False
        with os.scandir(folder) as iterator:
            for entry in iterator:
                scanned += 1
                if scanned > 4096:
                    truncated = True
                    break
                if entry.name.startswith("."):
                    continue
                directory = entry.is_dir()
                if directory or entry.name.lower().endswith(".gguf") and entry.is_file():
                    entries.append({"name": entry.name, "path": str(folder / entry.name),
                                    "directory": directory})
        entries.sort(key=lambda entry: (not entry["directory"], entry["name"].casefold(), entry["name"]))
        truncated = truncated or len(entries) > 512
        return {"path": str(folder), "parent": str(folder.parent) if folder.parent != folder else None,
                "home": str(Path.home()), "root": folder.anchor, "entries": entries[:512],
                "truncated": truncated}
    except FileNotFoundError as exc:
        raise AppError(404, "That folder no longer exists. Check the path and try again.") from exc
    except PermissionError as exc:
        raise AppError(403, "SYNAPSE does not have permission to browse that folder.") from exc
    except (OSError, RuntimeError, ValueError) as exc:
        raise AppError(400, f"Cannot browse this folder: {exc}") from exc


def readable_gguf(value: object, label: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise AppError(400, f"Enter the path to a local GGUF {label.lower()}.")
    try:
        path = Path(value).expanduser().resolve()
        if not path.is_file() or path.suffix.lower() != ".gguf":
            raise AppError(400, f"{label} must be an existing, readable .gguf file.")
        with path.open("rb") as source:
            if source.read(4) != b"GGUF":
                raise AppError(400, f"{label} does not have a GGUF header.")
        return path
    except (OSError, ValueError) as exc:
        raise AppError(400, f"Cannot read {label.lower()}: {exc}") from exc


def validate_hybrid_plan(path: Path, layout: dict | None = None) -> int:
    if path.stat().st_size > 1024 * 1024:
        raise ValueError("Hybrid plan exceeds 1 MiB.")
    selected = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) != 2:
            raise ValueError("Hybrid plan rows must contain layer and expert integers.")
        layer, expert = map(int, fields)
        layers = layout["block_count"] if layout else 32768
        experts = layout["expert_count"] if layout else 1048576
        if not 0 <= layer < layers or not 0 <= expert < experts or (layer, expert) in selected:
            raise ValueError("Hybrid plan contains an invalid or duplicate expert.")
        selected.add((layer, expert))
    if not selected:
        raise ValueError("A trained plan must contain experts; use the auto plan for causal cold-start admission.")
    return len(selected)


def model_metadata(path: Path, *, architecture_only: bool = False) -> dict:
    """Read bounded GGUF metadata without mapping weights or allocating vocabulary arrays."""
    limit = min(path.stat().st_size, 64 * 1024 * 1024)
    result = {}
    scalar = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i",
              6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    wanted = {"general.architecture", "general.file_type", "general.name", "split.count"}
    dimensions = {"block_count", "embedding_length", "feed_forward_length",
                  "expert_feed_forward_length", "expert_count", "expert_used_count", "context_length",
                  "nextn_predict_layers", "vocab_size"}
    with path.open("rb") as source:
        def read(count):
            if count < 0 or source.tell() + count > limit:
                raise ValueError("GGUF metadata exceeds the file or 64 MiB read limit.")
            data = source.read(count)
            if len(data) != count:
                raise ValueError("GGUF metadata is truncated.")
            return data

        def number(fmt):
            return struct.unpack("<" + fmt, read(struct.calcsize("<" + fmt)))[0]

        def skip(count):
            if count < 0 or source.tell() + count > limit:
                raise ValueError("GGUF metadata exceeds the file or 64 MiB read limit.")
            source.seek(count, 1)

        def string(keep):
            count = number("Q")
            if keep:
                if count > 65536:
                    raise ValueError("GGUF metadata string exceeds 64 KiB.")
                return read(count).decode("utf-8")
            skip(count)
            return None

        def value(kind, keep, depth=0):
            if kind in scalar:
                item = number(scalar[kind])
                return item if keep else None
            if kind == 8:
                return string(keep)
            if kind == 9 and depth < 2:
                element, count = number("I"), number("Q")
                if count > 1000000:
                    raise ValueError("GGUF metadata array exceeds one million entries.")
                if keep:
                    if element not in (4, 5, 10, 11) or count > 32768:
                        raise ValueError("Model dimension arrays must be bounded integer arrays.")
                    return [number(scalar[element]) for _ in range(count)]
                if element in scalar:
                    skip(count * struct.calcsize("<" + scalar[element]))
                else:
                    for _ in range(count):
                        value(element, False, depth + 1)
                return None
            raise ValueError("Unsupported GGUF metadata value type.")

        if read(4) != b"GGUF" or number("I") not in (2, 3):
            raise ValueError("Expected a little-endian GGUF v2/v3 file.")
        number("Q")  # tensor count
        count = number("Q")
        if count > 100000:
            raise ValueError("GGUF metadata has too many keys.")
        seen = set()
        for _ in range(count):
            key = string(True)
            if key in seen:
                raise ValueError("Duplicate GGUF metadata key.")
            seen.add(key)
            keep = key in wanted or key.rsplit(".", 1)[-1] in dimensions
            item = value(number("I"), keep)
            if keep:
                result[key] = item
                if architecture_only and key == "general.architecture" and isinstance(item, str):
                    return result
    if not isinstance(result.get("general.architecture"), str):
        raise ValueError("Select the first GGUF shard with architecture metadata.")
    return result


def validate_mtp_draft(target: dict, draft: dict) -> None:
    architecture = target.get("general.architecture")
    if not isinstance(architecture, str) or draft.get("general.architecture") != architecture:
        raise ValueError("MTP draft and target must have the same model architecture.")
    prefix = architecture + "."
    embedding = target.get(prefix + "embedding_length")
    if (type(embedding) is not int or embedding <= 0 or
            type(draft.get(prefix + "embedding_length")) is not int or
            draft.get(prefix + "embedding_length") != embedding):
        raise ValueError("MTP draft and target must have matching embedding dimensions.")
    layers = draft.get(prefix + "nextn_predict_layers")
    if type(layers) is not int or layers < 1:
        raise ValueError("MTP draft must declare at least one nextn prediction layer; use a native MTP GGUF, not a Strata runtime pack.")
    for metadata in (target, draft):
        vocabulary = metadata.get(prefix + "vocab_size")
        if vocabulary is not None and (type(vocabulary) is not int or vocabulary <= 0):
            raise ValueError("MTP vocabulary dimensions must be positive integers.")
    target_vocabulary, draft_vocabulary = target.get(prefix + "vocab_size"), draft.get(prefix + "vocab_size")
    if target_vocabulary is not None and draft_vocabulary is not None and target_vocabulary != draft_vocabulary:
        raise ValueError("MTP draft and target have different vocabulary sizes.")


def moe_layout(metadata: dict) -> dict | None:
    architecture = metadata.get("general.architecture")
    if not isinstance(architecture, str):
        return None
    if metadata.get("general.file_type") is not None and type(metadata["general.file_type"]) is not int:
        return None
    prefix = architecture + "."
    layout = {name: metadata.get(prefix + name) for name in
              ("block_count", "embedding_length", "expert_count", "expert_used_count")}
    layout["expert_feed_forward_length"] = metadata.get(
        prefix + "expert_feed_forward_length", metadata.get(prefix + "feed_forward_length"))
    for name, maximum in (("block_count", 32768), ("embedding_length", 16777216), ("expert_count", 1048576)):
        if type(layout[name]) is not int or not 1 <= layout[name] <= maximum:
            return None
    if layout["expert_count"] < 2:
        return None
    for name, maximum in (("expert_used_count", layout["expert_count"]),
                          ("expert_feed_forward_length", 16777216)):
        values = layout[name] if isinstance(layout[name], list) else [layout[name]]
        if (not values or (isinstance(layout[name], list) and len(values) != layout["block_count"]) or
                any(type(value) is not int or not 1 <= value <= maximum for value in values)):
            return None
    return {"architecture": architecture, "file_type": metadata.get("general.file_type"), **layout}


HOSTED_PLUGIN_MARKER = b"GGML_CUDA_HOST_MAILBOX"


def plugin_supports_hosted(plugin: Path | None) -> bool:
    """True when the CUDA plugin was built from the research patch with in-graph host expert calls."""
    if plugin is None:
        return False
    try:
        with plugin.open("rb") as library:
            tail = b""
            while chunk := library.read(8 * 1024 * 1024):
                if HOSTED_PLUGIN_MARKER in tail + chunk:
                    return True
                tail = chunk[-len(HOSTED_PLUGIN_MARKER):]
    except OSError as exc:
        LOG.warning("Could not inspect the hybrid CUDA plugin for hosted support: %s", exc)
    return False


def engine_label(hybrid: bool, hosted: bool, placement: str) -> str:
    if hybrid:
        return "GPU + CPU expert sharing" + (" (in-graph)" if hosted else "")
    return "CPU only" if placement == "cpu" else "Standard GPU/CPU placement"


def supports_hybrid(metadata: dict) -> bool:
    return moe_layout(metadata) is not None


def select_hybrid_policy(metadata: dict, model_bytes: int, *, mode: str, bound_layout: dict | None,
                         generic: bool, automatic_plan: bool, cache_mib: int) -> dict:
    if mode not in ("auto", "hybrid", "standard"):
        raise ValueError("Unknown hybrid selection policy.")
    if mode == "standard":
        return {"hybrid": False, "automatic_plan": False, "reason": "standard"}
    layout = moe_layout(metadata)
    matched = bound_layout is None or layout == bound_layout
    if layout is None:
        return {"hybrid": False, "automatic_plan": False, "reason": "no_descriptor"}
    if not matched and not generic:
        return {"hybrid": False, "automatic_plan": False, "reason": "plan_mismatch"}
    cold_start = automatic_plan or not matched
    if (mode == "auto" and generic and cold_start and metadata.get("split.count", 1) == 1 and
            model_bytes <= cache_mib*1024*1024):
        return {"hybrid": False, "automatic_plan": True, "reason": "native_budget"}
    return {"hybrid": True, "automatic_plan": cold_start, "reason": "hybrid"}


def read_hybrid_profile(path: Path) -> dict:
    if path.stat().st_size > 65536:
        raise ValueError("Hybrid installation profile exceeds 64 KiB.")
    data = json.loads(path.read_text(encoding="utf-8"))
    required = {"schema_version", "backend_commit", "executable", "plan", "cuda_plugin"}
    optional = {"model_layout", "context", "cache_mib", "transfer", "decode_pipeline", "async_ids",
                "generic_cache_mib", "generic_transfer", "hosted_moe"}
    if (not isinstance(data, dict) or not required <= set(data) or set(data) - required - optional or
            type(data["schema_version"]) is not int or data["schema_version"] not in (1, 2) or
            data["backend_commit"] != PINNED_LLAMA_COMMIT or
            type(data.get("decode_pipeline", False)) is not bool or
            type(data.get("async_ids", False)) is not bool or
            type(data.get("hosted_moe", False)) is not bool or
            (data.get("async_ids", False) and not data.get("decode_pipeline", False)) or
            ("generic_cache_mib" in data and (type(data["generic_cache_mib"]) is not int or
                                             not 1 <= data["generic_cache_mib"] <= 65536)) or
            ("generic_transfer" in data and data["generic_transfer"] not in ("direct", "staged")) or
            any(not isinstance(data[key], str) or not Path(data[key]).is_absolute()
                for key in ("executable", "cuda_plugin")) or not isinstance(data["plan"], str) or
            (data["plan"] != "auto" and not Path(data["plan"]).is_absolute())):
        raise ValueError("Invalid pinned hybrid installation profile.")
    layout = data.get("model_layout")
    if data["schema_version"] == 1:
        # Preserve the old model-bound installation, not an engine-wide architecture allowlist.
        layout = {"architecture": "gpt-oss", "file_type": 38, "block_count": 36,
                  "embedding_length": 2880, "expert_feed_forward_length": 2880,
                  "expert_count": 128, "expert_used_count": 4}
    elif data["plan"] != "auto" and layout is None:
        raise ValueError("A version-2 trained plan requires model_layout; use auto for an untrained causal plan.")
    if layout is not None:
        if not isinstance(layout, dict) or not isinstance(layout.get("architecture"), str):
            raise ValueError("Invalid trained-plan model layout.")
        normalized = moe_layout({"general.architecture": layout["architecture"],
                                 "general.file_type": layout.get("file_type"),
                                 **{layout["architecture"] + "." + key: value for key, value in layout.items()
                                    if key not in ("architecture", "file_type")}})
        if normalized != layout:
            raise ValueError("Invalid trained-plan model layout.")
    return {"hybrid_executable": data["executable"],
            "hybrid_plan": "auto" if data["plan"] == "auto" else Path(data["plan"]),
            "hybrid_cuda_plugin": Path(data["cuda_plugin"]), "hybrid_layout": layout,
            "hybrid_generic": data["schema_version"] == 2,
            "hybrid_context": data.get("context", 16384), "hybrid_cache_mib": data.get("cache_mib", 10240),
            "hybrid_transfer": data.get("transfer", "direct" if data["schema_version"] == 1 else "staged"),
            "hybrid_decode_pipeline": data.get("decode_pipeline", False),
            "hybrid_async_ids": data.get("async_ids", False),
            "hybrid_hosted": data.get("hosted_moe", False),
            "hybrid_generic_cache_mib": data.get("generic_cache_mib"),
            "hybrid_generic_transfer": data.get("generic_transfer")}


class Runtime:
    def __init__(self, executable: str, load_timeout: float = 600,
                 backend_kind: str = "llama.cpp", enable_speculation: bool = False,
                 hybrid_plan: Path | str | None = None, hybrid_cuda_plugin: Path | None = None,
                 hybrid_executable: str | None = None, execution_mode: str | None = None,
                 hybrid_layout: dict | None = None, hybrid_generic: bool = False,
                 hybrid_context: int = 16384, hybrid_cache_mib: int = 10240, hybrid_transfer: str = "direct",
                 hybrid_decode_pipeline: bool = False, hybrid_async_ids: bool = False,
                 hybrid_generic_cache_mib: int | None = None, hybrid_generic_transfer: str | None = None,
                 hybrid_hosted: bool = False, settings_store: Path | None = None,
                 strata_profile: Path | None = None, causal_profile: Path | None = None,
                 default_context: int | None = None, hy4_executable: Path | None = None):
        if backend_kind not in ("llama.cpp", "ik_llama.cpp"):
            raise ValueError("Unsupported backend kind.")
        if (hybrid_plan is None) != (hybrid_cuda_plugin is None):
            raise ValueError("Hybrid execution requires both a plan and the matching CUDA plugin.")
        self.default_execution_mode = execution_mode or ("hybrid" if hybrid_plan is not None else "standard")
        if self.default_execution_mode not in ("auto", "standard", "hybrid"):
            raise ValueError("Execution mode must be auto, standard, or hybrid.")
        if self.default_execution_mode == "hybrid" and hybrid_plan is None:
            raise ValueError("Hybrid mode requires an installed or explicit plan/plugin profile.")
        self.execution_mode = self.default_execution_mode
        if default_context is not None and (type(default_context) is not int or not 512 <= default_context <= MAX_CONTEXT):
            raise ValueError("Invalid shared default context.")
        self.preferred_context = default_context
        self.hybrid_active = hybrid_plan is not None and self.execution_mode == "hybrid"
        self.selection_reason = ("Hybrid direct DMA explicitly selected." if self.hybrid_active else
                                 "Automatic mode selects a profile from GGUF metadata when a model is loaded."
                                 if self.execution_mode == "auto" and hybrid_plan is not None else
                                 "Standard execution; no compatible hybrid installation selected.")
        if (type(hybrid_context) is not int or not 512 <= hybrid_context <= STANDARD_CONTEXT_LIMIT or
                type(hybrid_cache_mib) is not int or not 1 <= hybrid_cache_mib <= 65536 or
                hybrid_transfer not in ("direct", "staged") or type(hybrid_generic) is not bool or
                (hybrid_generic_cache_mib is not None and (type(hybrid_generic_cache_mib) is not int or
                                                         not 1 <= hybrid_generic_cache_mib <= 65536)) or
                (hybrid_generic_transfer is not None and hybrid_generic_transfer not in ("direct", "staged")) or
                type(hybrid_decode_pipeline) is not bool or type(hybrid_async_ids) is not bool or
                type(hybrid_hosted) is not bool or
                (hybrid_async_ids and not hybrid_decode_pipeline)):
            raise ValueError("Invalid generic hybrid context, residency budget, or transfer policy.")
        self.hybrid_plan = "auto" if hybrid_plan == "auto" else Path(hybrid_plan).resolve(strict=True) if hybrid_plan is not None else None
        self.hybrid_layout = hybrid_layout
        self.hybrid_generic = hybrid_generic
        self.hybrid_context = hybrid_context
        self.hybrid_cache_mib = hybrid_cache_mib
        self.hybrid_transfer = hybrid_transfer
        self.hybrid_generic_cache_mib = hybrid_cache_mib if hybrid_generic_cache_mib is None else hybrid_generic_cache_mib
        self.hybrid_generic_transfer = (hybrid_transfer if hybrid_plan == "auto" else "staged") if hybrid_generic_transfer is None else hybrid_generic_transfer
        self.hybrid_decode_pipeline = hybrid_decode_pipeline
        self.hybrid_async_ids = hybrid_async_ids
        self.hybrid_hosted = hybrid_hosted
        self.hosted_capable = False
        self.active_hosted = False
        self.engine_choices = None
        self.machine = None
        self.engine_source = "default"
        self.engine_summary = None
        self.native_cache_requested = False
        self.native_cache_mib = 0.0
        self.native_cache_allocations: dict[str, float] = {}
        self.native_cache_statistics = {}
        self.log_thread = None
        self.strata = _strata.Installation(strata_profile)
        self.strata_active = False
        self.strata_verified = False
        self.strata_cache_mib = 0.0
        self.strata_backend_pid = None
        self.causal = _causal.Installation(causal_profile)
        self.causal_active = False
        self.causal_markers: set[str] = set()
        self.causal_warmup_started = False
        self.causal_mappings_verified = False
        self.active_hybrid_transfer = self.hybrid_generic_transfer if hybrid_plan == "auto" else hybrid_transfer
        self.required_hybrid_markers = {"hybrid", "context", "coverage", "direct", "registered"} if self.active_hybrid_transfer == "direct" else {"hybrid", "context", "coverage", "staged"}
        self.hybrid_cuda_plugin = hybrid_cuda_plugin.resolve(strict=True) if hybrid_cuda_plugin is not None else None
        self.hybrid_experts = 0
        self.hybrid_plan_sha256 = None
        if self.hybrid_plan is not None:
            if backend_kind != "llama.cpp":
                raise ValueError("Hybrid execution requires the patched official backend.")
            if self.hybrid_plan != "auto":
                self.hybrid_experts = validate_hybrid_plan(self.hybrid_plan, self.hybrid_layout)
                self.hybrid_plan_sha256 = hashlib.sha256(self.hybrid_plan.read_bytes()).hexdigest()
            if not self.hybrid_cuda_plugin.is_file():
                raise ValueError("Hybrid CUDA plugin must be a matching shared-library file.")
            with self.hybrid_cuda_plugin.open("rb") as plugin:
                if not plugin.read(1):
                    raise ValueError("Hybrid CUDA plugin is empty.")
            # A profile may declare hosted support; otherwise it is detected from the plugin itself.
            self.hosted_capable = hybrid_hosted or plugin_supports_hosted(self.hybrid_cuda_plugin)
        self.hybrid_markers: set[str] = set()
        self.backend_kind = backend_kind
        self.enable_speculation = enable_speculation
        self.executable = backend_executable(executable)
        self.requested_executable = executable
        self.standard_executable = self.executable
        self.hy4_executable = None
        self.hy4_active = False
        self.hy4_markers: set[str] = set()
        if hy4_executable is not None:
            if sys.platform != "linux" or backend_kind != "llama.cpp":
                raise ValueError("The optional Hy4 backend requires Linux/CUDA and the llama.cpp adapter.")
            executable_path = backend_executable(str(hy4_executable.expanduser().resolve()))
            if (not executable_path or
                    (self.standard_executable and Path(executable_path).samefile(self.standard_executable)) or
                    not HY4_FLAGS <= llama_help_options(executable_path)):
                raise ValueError("--hy4-llama-server requires a separate Hy4-capable llama-server build.")
            self.hy4_executable = executable_path
        options = llama_help_options(self.standard_executable) if backend_kind == "llama.cpp" else frozenset()
        self.native_cache_available = NATIVE_CACHE_FLAGS <= options
        self.host_kv_available = "--no-kv-offload" in options
        self.long_context_active = False
        self.long_context_markers: set[str] = set()
        self.native_cache_cpu_share_available = NATIVE_CACHE_CPU_SHARE_FLAG in options
        self.hybrid_executable = backend_executable(hybrid_executable or executable) if hybrid_plan is not None else None
        if hybrid_plan is not None and not self.hybrid_executable:
            raise ValueError("The configured patched hybrid executable was not found.")
        if self.hybrid_active:
            self.executable = self.hybrid_executable
        self.load_timeout = load_timeout
        self.lock = threading.RLock()
        self.chat_lock = threading.Lock()
        self.model_settings = _settings.ModelSettings(settings_store)
        self.remember_load = True
        self.process: subprocess.Popen[str] | None = None
        self.state = "stopped"
        self.model: str | None = None
        self.error: str | None = None
        self.readiness_error: str | None = None
        self.logs: deque[str] = deque(maxlen=80)
        self.port = 0
        self.key = ""
        self.context = default_context or 4096
        self.placement = "auto"
        self.cpu_threads = default_cpu_threads()
        self.batch_threads = self.cpu_threads
        self.load_mode = "auto"
        self.expert_cache_mib = 0
        self.fit_target_mib = 1024
        self.host_op_offload = True
        self.cpu_poll = 50
        self.op_offload_min_batch = 32
        self.kv_cache_type = "f16"
        self.kv_cache_verified = False
        self.flash_attention_verified: bool | None = None
        self.draft_model: str | None = None
        self.mmproj: str | None = None
        self.mmproj_verified = False
        self.draft_type = "none"
        self.draft_tokens = 9
        self.speculation_verified = False
        self.resources: dict | None = None
        self.resource_error: str | None = None
        self.cpu_sample: tuple[float, float] | None = None
        self.closed = False
        if self.hybrid_active:
            self.context = self.hybrid_context
            self.cpu_threads = min(8, len(available_cpus()))
            self.batch_threads = min(16, len(available_cpus()))
            self.expert_cache_mib = self.hybrid_generic_cache_mib if self.hybrid_plan == "auto" else self.hybrid_cache_mib
            self.host_op_offload = False
        self.requested_context = self.context
        self.context_warning: str | None = None
        self.load_started: float | None = None
        self.last_output_at: float | None = None
        self.backend_ready_at: float | None = None
        self.loading_phase = "Starting backend"
        self.generation_serial = 0
        self.generation = {}
        self.slot_sample: tuple[int, float, float] | None = None
        self.monitor = HardwareMonitor(self._monitor_backend)

    def begin_generation(self) -> int:
        with self.lock:
            self.generation_serial += 1
            self.generation = {"active": True, "tokens_per_second": None, "output_tokens": None,
                               "prompt_tokens": None, "error": None}
            self.slot_sample = None
            return self.generation_serial

    def observe_generation(self, serial: int, data: object) -> None:
        if not isinstance(data, dict):
            return
        with self.lock:
            if serial != self.generation_serial:
                return
            timings, usage = data.get("timings", {}), data.get("usage", {})
            if isinstance(timings, dict):
                for source, target in (("predicted_per_second", "tokens_per_second"),
                                       ("predicted_n", "output_tokens"), ("prompt_n", "prompt_tokens")):
                    if source in timings:
                        self.generation[target] = number(timings[source])
                        if self.generation[target] is None:
                            self.generation["error"] = f"Backend timing {source} is invalid"
            if isinstance(usage, dict):
                for source, target in (("completion_tokens", "output_tokens"), ("prompt_tokens", "prompt_tokens")):
                    if source in usage:
                        self.generation[target] = number(usage[source])
                        if self.generation[target] is None:
                            self.generation["error"] = f"Backend usage {source} is invalid"

    def end_generation(self, serial: int) -> None:
        with self.lock:
            if serial == self.generation_serial:
                self.generation["active"] = False
                self.generation["final_pending"] = self.generation.get("tokens_per_second") is not None

    def _backend_slots(self, port: int, key: str, timeout: float = 0.5) -> list[dict]:
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
        try:
            connection.request("GET", "/slots", headers={"Authorization": f"Bearer {key}"})
            response = connection.getresponse()
            body = response.read(1024 * 1024 + 1)
            if response.status != 200 or len(body) > 1024 * 1024:
                raise ValueError(f"Slot counters unavailable (HTTP {response.status})")
            slots = json.loads(body)
            if not isinstance(slots, list) or not slots or any(not isinstance(slot, dict) for slot in slots):
                raise ValueError("Backend did not provide slot counters")
            return slots
        finally:
            connection.close()

    def _monitor_backend(self) -> dict:
        with self.lock:
            process = self.process
            running = process is not None and process.poll() is None
            resources = dict(self.resources or {}) if running else {}
            state, context, port, key = self.state, self.context, self.port, self.key
            generation = dict(self.generation)
            if generation.get("final_pending"):
                self.generation["final_pending"] = False
            serial = self.generation_serial
            resource_error = self.resource_error
        result = {"state": state, "generation_active": generation.get("active", False),
                  "tokens_per_second": generation.get("tokens_per_second")
                  if generation.get("active") or generation.get("final_pending") else 0,
                  "last_tokens_per_second": generation.get("tokens_per_second"),
                  "output_tokens": generation.get("output_tokens"), "context_used": None,
                  "context_total": context if running else None, "context_source": None,
                  "speed_source": "backend_final_timings" if generation.get("final_pending") else
                  "backend_timings" if generation.get("tokens_per_second") is not None else None,
                  "rss_bytes": resources.get("rss_bytes"), "cpu_logical_cores": resources.get("cpu_logical_cores"),
                  "pid": process.pid if running else None, "read_bytes": resources.get("read_bytes"),
                  "errors": {}}
        if resource_error:
            result["errors"]["process"] = resource_error
        if generation.get("error"):
            result["errors"]["generation"] = generation["error"]
        if state == "ready" and running:
            try:
                slots = self._backend_slots(port, key)
                slot = slots[0]
                result["context_used"] = number(slot.get("n_prompt_tokens"))
                if result["context_used"] is not None:
                    result["context_source"] = "backend_slot"
                decoded = slot.get("next_token", [])
                count = number(decoded[0].get("n_decoded")) if decoded and isinstance(decoded[0], dict) else None
                now = time.monotonic()
                with self.lock:
                    if count is not None and generation.get("active") and serial == self.generation_serial:
                        if result["tokens_per_second"] is None and self.slot_sample and self.slot_sample[0] == serial:
                            result["tokens_per_second"] = rate(count, self.slot_sample[2], now - self.slot_sample[1])
                            result["speed_source"] = "backend_slot_counter"
                        self.slot_sample = serial, now, count
            except (OSError, http.client.HTTPException, ValueError, TypeError) as exc:
                result["errors"]["context"] = str(exc)
        if result["context_used"] is None and running:
            prompt, output = generation.get("prompt_tokens"), generation.get("output_tokens")
            if prompt is not None:
                result["context_used"] = prompt + (output or 0)
                result["context_source"] = "reported_usage"
        with self.lock:
            if process is not self.process:
                return {"state": self.state, "generation_active": False, "errors": {"context": "Model changed during sample"}}
        return result

    def status(self) -> dict:
        with self.lock:
            now = time.monotonic()
            pending = self.required_hybrid_markers - self.hybrid_markers if self.hybrid_active else set()
            waiting = [HYBRID_CHECK_LABELS.get(check, check) for check in sorted(pending)]
            if self.kv_cache_type == "q8_0":
                if not self.kv_cache_verified:
                    waiting.append("Q8 attention K/V cache precision")
                if self.flash_attention_verified is not True:
                    waiting.append("Flash Attention activation")
            if self.native_cache_requested and not self.native_cache_mib:
                waiting.append("Native GPU expert-cache allocation")
            if self.draft_model is not None and self.backend_kind == "llama.cpp" and not self.speculation_verified:
                waiting.append(f"{self.draft_type.upper()} speculative decoder activation")
            if self.mmproj is not None and not self.mmproj_verified:
                waiting.append("vision projector activation")
            if self.causal_active:
                waiting.extend(sorted({"context", "microbatch", "causal", "kv", "gpu", "execution"} -
                                      self.causal_markers))
                if not self.causal_mappings_verified:
                    waiting.append("qualified backend library bindings")
            loading = None
            if self.state == "loading" and self.load_started is not None:
                loading = {
                    "phase": self.loading_phase,
                    "elapsed_seconds": now - self.load_started,
                    "last_output_age_seconds": now - self.last_output_at if self.last_output_at is not None else None,
                    "latest_output": self.logs[-1][:300] if self.logs else None,
                    "waiting_for": waiting if self.backend_ready_at is not None else [],
                    "timeout_seconds": self.load_timeout,
                }
            return {
                "api_version": 1,
                "app_name": "SYNAPSE",
                "app_version": __version__,
                "default_context": self.preferred_context,
                "state": self.state,
                "model": self.model,
                "error": self.error,
                "saved_model_settings": dict(self.model_settings.settings) if self.model_settings.settings else None,
                "settings_error": self.model_settings.error,
                "readiness_error": self.readiness_error,
                "loading": loading,
                "logs": list(self.logs),
                "backend_available": self.executable is not None or self.hybrid_executable is not None,
                "backend": self.executable or self.requested_executable,
                "backend_kind": "strata" if self.strata_active else self.backend_kind,
                "speculation_enabled": self.enable_speculation,
                "speculation_verified": self.speculation_verified or self.strata_verified,
                "execution_mode": self.execution_mode,
                "hybrid_available": self.hybrid_plan is not None,
                "hybrid_plan_sha256": self.hybrid_plan_sha256,
                "hybrid_model_layout": self.hybrid_layout,
                "hybrid_generic": self.hybrid_generic,
                "hybrid_initialization": "auto" if self.hybrid_plan == "auto" else "trained",
                "selection_reason": self.selection_reason,
                "execution_profile": ("hy4-standard" if self.hy4_active else
                                      "experimental-causal-single-token" if self.causal_active else
                                      "experimental-strata-mtp" if self.strata_active else
                                      f"experimental-hybrid-{self.active_hybrid_transfer}" if self.hybrid_active else "standard"),
                "execution_profile_id": _profiles.identify({
                    "execution_mode": ("causal" if self.causal_active else "strata" if self.strata_active else
                                       "hybrid" if self.hybrid_active else "standard"),
                    "placement": self.placement, "hybrid_variant": "hosted" if self.active_hosted else "classic",
                    "expert_cache_mib": self.expert_cache_mib if self.native_cache_requested else 0}),
                "hybrid_transfer": self.active_hybrid_transfer if self.hybrid_active else None,
                "hybrid_decode_pipeline": self.hybrid_active and self.hybrid_decode_pipeline,
                "hybrid_async_ids": self.hybrid_active and self.hybrid_async_ids,
                "hybrid_async_ids_verified": self.hybrid_active and "async-ids" in self.hybrid_markers,
                "hybrid_hosted": self.hybrid_active and self.active_hosted,
                "hybrid_variant": ("hosted" if self.active_hosted else "classic") if self.hybrid_active else "auto",
                "hybrid_active": self.hybrid_active,
                "engine_capabilities": {"standard": True, "hybrid": self.hybrid_plan is not None,
                                        "hosted": self.hybrid_plan is not None and self.hosted_capable,
                                        "native_cache": self.native_cache_available,
                                        "long_context": self.host_kv_available,
                                        "native_cache_cpu_share": self.native_cache_cpu_share_available,
                                        "strata": self.strata.available(),
                                        "causal": self.causal.available(), "hy4": self.hy4_executable is not None},
                "hy4_active": self.hy4_active,
                "hy4_verified": self.hy4_active and HY4_MARKERS <= self.hy4_markers,
                "causal_active": self.causal_active,
                "causal_verified": (self.causal_active and self.causal_mappings_verified and
                                    {"context", "microbatch", "causal", "kv", "gpu", "execution"} <= self.causal_markers),
                "causal_error": self.causal.error,
                "strata_available": self.strata.available(),
                "strata_active": self.strata_active,
                "strata_verified": self.strata_verified,
                "strata_cache_mib": self.strata_cache_mib,
                "strata_error": self.strata.error,
                "native_cache_available": self.native_cache_available,
                "native_cache_cpu_share_available": self.native_cache_cpu_share_available,
                "native_cache_active": self.native_cache_requested and self.native_cache_mib > 0,
                "native_cache_verified": self.native_cache_requested and self.native_cache_mib > 0 and self.kv_cache_verified,
                "native_cache_mib": self.native_cache_mib,
                "native_cache_statistics": {key: dict(value) for key, value in self.native_cache_statistics.items()},
                "engine_source": self.engine_source,
                "engine_summary": self.engine_summary,
                "hybrid_hosted_verified": self.hybrid_active and {"hosted", "lfu"} <= self.hybrid_markers,
                "hybrid_overlap_verified": self.hybrid_active and "overlap" in self.hybrid_markers,
                "hybrid_gate_up_verified": self.hybrid_active and "gate-up" in self.hybrid_markers,
                "hybrid_context": self.context if self.hybrid_active else self.hybrid_context,
                "hybrid_context_budget": self.hybrid_context,
                "hybrid_cache_mib": self.hybrid_cache_mib,
                "hybrid_generic_cache_mib": self.hybrid_generic_cache_mib,
                "hybrid_generic_transfer": self.hybrid_generic_transfer,
                "execution_warning": LONG_CONTEXT_WARNING if self.long_context_active else HYBRID_WARNING if self.hybrid_active else None,
                "host_attention_cache_verified": self.long_context_active and {"cpu", "kv", "context"} <= self.long_context_markers,
                "hybrid_verified": self.hybrid_active and self.required_hybrid_markers <= self.hybrid_markers,
                "fit_enabled": not self.hybrid_active and self.placement == "auto",
                "context": self.context,
                "requested_context": self.requested_context,
                "context_warning": self.context_warning,
                "placement": self.placement,
                "cpu_threads": self.cpu_threads,
                "batch_threads": self.batch_threads,
                "load_mode": self.load_mode,
                "expert_cache_mib": self.expert_cache_mib,
                "fit_target_mib": self.fit_target_mib,
                "host_op_offload": self.host_op_offload,
                "cpu_poll": self.cpu_poll,
                "op_offload_min_batch": self.op_offload_min_batch,
                "kv_cache_type": self.kv_cache_type,
                "kv_cache_verified": self.kv_cache_verified,
                "flash_attention_verified": self.flash_attention_verified,
                "draft_model": self.draft_model,
                "mmproj": self.mmproj,
                "mmproj_verified": self.mmproj_verified,
                "draft_type": self.draft_type,
                "draft_tokens": self.draft_tokens,
                "logical_cpus": len(available_cpus()),
                "resources": self.resources,
                "resource_error": self.resource_error,
                "chat_busy": self.chat_lock.locked(),
            }

    def hy4_machine(self, machine: dict) -> dict:
        executable = Path(self.hy4_executable).resolve()
        libraries = {path.resolve() for pattern in ("libllama.so*", "libggml*.so*", "libmtmd.so*")
                     for path in executable.parent.glob(pattern)}
        components = []
        for path in (executable, *sorted(libraries)):
            try:
                stat = path.stat()
                components.append([str(path), stat.st_size, stat.st_mtime_ns])
            except OSError:
                components.append([str(path), None, None])
        return {**machine, "hy4": components}

    def _learned_choice(self, model: Path, mode: str, data: dict, *, hy4: bool = False) -> dict | None:
        """The Auto Tune winner for this model and machine, applied only by Automatic without conflicting input."""
        if mode != "auto" or self.engine_choices is None or self.machine is None:
            return None
        if data.get("draft_model") not in (None, "") or data.get("draft_type", "none") != "none":
            return None
        machine = self.machine()
        machine = _tuning.EngineChoices.projector_machine(machine, data.get("mmproj") or None)
        if hy4 and machine is not None:
            machine = self.hy4_machine(machine)
        entry = self.engine_choices.lookup(model, data.get("kv_cache_type", "f16"), machine)
        if entry is None:
            return None
        settings = entry["settings"]
        if settings["execution_mode"] == "strata" and not self.strata.available(model):
            return None
        if settings["execution_mode"] == "causal" and not self.causal.available(model):
            return None
        if (settings["execution_mode"] == "hybrid" and self.hybrid_plan is None) or any(
                key in data and data[key] != settings[key] and not (key == "hybrid_variant" and data[key] == "auto")
                for key in ("context", "placement", "cpu_threads", "batch_threads", "expert_cache_mib",
                            "hybrid_variant")):
            return None
        return {**settings, "decode_tokens_per_second": entry["decode_tokens_per_second"],
                "standard_decode_tokens_per_second": entry["standard_decode_tokens_per_second"]}

    def _select_execution(self, metadata: dict, model_bytes: int, mode: str,
                          learned: dict | None = None) -> dict:
        hybrid = False
        selected_plan = self.hybrid_plan
        transfer = self.hybrid_transfer
        selected_cache_mib = self.hybrid_cache_mib
        layout = moe_layout(metadata)
        context_limit = None
        reason = "Standard execution explicitly selected."
        reason_code = "standard"
        if mode != "standard" and self.hybrid_plan is not None:
            context_limit = metadata.get(metadata["general.architecture"] + ".context_length")
            if context_limit is not None and (type(context_limit) is not int or context_limit < 512):
                raise AppError(400, "The model context limit is invalid or below the application's 512-token minimum.")
            policy = select_hybrid_policy(metadata, model_bytes, mode=mode,
                                          bound_layout=self.hybrid_layout, generic=self.hybrid_generic,
                                          automatic_plan=self.hybrid_plan == "auto", cache_mib=self.hybrid_cache_mib)
            hybrid = policy["hybrid"]
            reason_code = policy["reason"]
            if hybrid and policy["automatic_plan"]:
                selected_plan = "auto"
                transfer = self.hybrid_generic_transfer
                selected_cache_mib = self.hybrid_generic_cache_mib
            if policy["reason"] == "native_budget":
                reason = ("MoE weight file fits the configured residency budget; native fitting is preferred "
                          "to avoid hybrid scheduling overhead. This is not a fit or speed guarantee.")
            elif hybrid:
                reason = (f"Tensor-derived {metadata['general.architecture']} MoE descriptor selected; "
                          f"{'bound training plan' if selected_plan != 'auto' else 'causal cold-start plan'}, "
                          f"{transfer} transfers. Runtime operation/coverage validation is required.")
            elif reason_code == "plan_mismatch":
                reason = (f"{metadata['general.architecture']} does not match the installed trained-plan layout, "
                          "and generic causal dispatch is not enabled; standard execution selected.")
            else:
                reason = (f"{metadata['general.architecture']} is not supported by hybrid dispatch: no complete "
                          "routed-MoE descriptor was found. Expert count, active count, layer count and dimensions "
                          "must be present and valid. The model may be dense or have missing/unsupported metadata; "
                          "standard execution selected.")
        if mode != "standard" and self.hybrid_plan is None:
            reason_code = "no_profile"
            reason = "No hybrid installation profile found; standard execution selected."
        if hybrid and learned is not None:
            selected_cache_mib = learned["expert_cache_mib"]
        hybrid_context = learned["context"] if learned is not None else self.hybrid_context
        planned_context = min(hybrid_context if hybrid else 4096, context_limit) if context_limit else (
            hybrid_context if hybrid else 4096)
        if self.preferred_context is not None and mode in ("auto", "standard") and learned is None:
            limit = metadata.get(str(metadata.get("general.architecture")) + ".context_length", MAX_CONTEXT)
            if type(limit) is not int or limit < 512:
                raise AppError(400, "The model has an invalid context limit.")
            planned_context = min(self.preferred_context, limit)
            if mode == "auto":
                hybrid = False
                reason = "Shared default context selected; Auto Tune must measure an engine at this context."
                reason_code = "context_policy"
        return {"hybrid": hybrid, "plan": selected_plan, "transfer": transfer,
                "cache_mib": selected_cache_mib if hybrid else 0, "layout": layout,
                "context": planned_context, "reason": reason, "reason_code": reason_code,
                "execution_profile": f"experimental-hybrid-{transfer}" if hybrid else "standard"}

    def precheck(self, data: dict) -> dict:
        if set(data) - {"model"}:
            raise AppError(400, "Model pre-check accepts only a local GGUF model path.")
        model = readable_gguf(data.get("model"), "Model")
        try:
            metadata = model_metadata(model)
            model_bytes = model.stat().st_size
        except (OSError, ValueError) as exc:
            raise AppError(400, f"Cannot inspect model: {exc}") from exc
        automatic = self._select_execution(metadata, model_bytes, "auto")
        required = self._select_execution(metadata, model_bytes, "hybrid")
        causal_candidate = self.causal.bound_model(model)

        def summary(selection):
            hybrid = selection["hybrid"]
            return {"execution_profile": selection["execution_profile"],
                    "reason_code": selection["reason_code"], "reason": selection["reason"],
                    "context": selection["context"], "cache_mib": selection["cache_mib"],
                    "initialization": ("causal" if selection["plan"] == "auto" else "trained") if hybrid else None,
                    "transfer": selection["transfer"] if hybrid else None}

        automatic_summary = summary(automatic)
        if causal_candidate and _causal.native_cannot_load(self.standard_executable):
            automatic_summary.update(
                execution_profile="provider-candidate", reason_code="provider_candidate",
                reason="A registered provider can be selected after model, machine and runtime verification.")
        if self.hy4_executable and metadata["general.architecture"] == _tuning.HY4_ARCHITECTURE:
            automatic_summary.update(execution_profile="hy4-standard", reason_code="hy4_backend",
                                     reason="The optional Hy4 backend will verify CUDA placement and on-demand Engram reads.",
                                     context=_tuning.HY4_CONTEXTS[-1], cache_mib=0, initialization=None, transfer=None)
            required.update(hybrid=False, reason_code="hy4_standard_only", cache_mib=0,
                            reason="The optional Hy4 backend supports Standard execution only.", execution_profile="standard")

        return {
            "api_version": 1, "model": str(model), "architecture": metadata["general.architecture"],
            "file_type": metadata.get("general.file_type"), "file_size_bytes": model_bytes,
            "layout": required["layout"], "hybrid_candidate": required["hybrid"],
            "profiles": _profiles.assess({
                "moe": required["layout"] is not None, "hybrid": required["hybrid"],
                "hosted": self.hosted_capable, "direct": required["transfer"] == "direct",
                "native_cache": self.native_cache_available, "strata": self.strata.available(model),
                "causal": causal_candidate}),
            "automatic": automatic_summary, "required_hybrid": summary(required),
            "scope": "Read-only GGUF metadata and installed-profile defaults; no weights loaded or backend started.",
            "limitations": [
                "Expert tensor layouts, quantization kernels and precision requirements are unverified.",
                "GPU availability, VRAM/RAM fit, all split shards and runtime activation/coverage are unverified.",
                "Speed and answer quality are unverified; a candidate is not a tested or quality-qualified model.",
                "Manual settings and file/profile changes require checks again at load time.",
            ],
        }

    def remember_settings(self) -> None:
        with self.lock:
            if self.state != "ready" or self.closed:
                return
            current = self.status()
            settings = {key: current[key] for key in _tuning.LOAD_FIELDS}
            settings["context"] = self.requested_context
            if self.execution_mode == "auto":
                settings["hybrid_variant"] = "auto"
            self.model_settings.remember(settings)

    def load(self, data: dict, *, remember: bool = True) -> None:
        model_value = data.get("model")
        model = readable_gguf(model_value, "Model")
        projector_value = data.get("mmproj")
        projector = readable_gguf(projector_value, "Vision projector") if projector_value not in (None, "") else None
        if projector is not None and projector.samefile(model):
            raise AppError(400, "The vision projector must be a separate GGUF file.")
        if projector is not None and self.backend_kind != "llama.cpp":
            raise AppError(400, "Vision projectors require a supported official llama.cpp backend.")
        if projector is not None:
            data = {**data, "mmproj": str(projector)}
        mode = data.get("execution_mode", self.default_execution_mode)
        if mode not in ("auto", "standard", "hybrid", "strata", "causal"):
            raise AppError(400, "Execution mode must be auto, standard, hybrid, or an installed provider.")
        if projector is not None and mode not in ("auto", "standard"):
            raise AppError(400, "Vision projectors are currently supported with Standard execution only.")
        variant = data.get("hybrid_variant", "auto")
        if variant not in ("auto", "classic", "hosted"):
            raise AppError(400, "Hybrid variant must be auto, classic, or hosted.")
        metadata = {}
        context_policy_warning = None
        hy4 = False
        if self.hy4_executable:
            try:
                hy4 = (model_metadata(model, architecture_only=True).get("general.architecture")
                       == _tuning.HY4_ARCHITECTURE)
            except (OSError, ValueError):
                # Keep the existing backend's validation and diagnostics for other or unreadable models.
                LOG.debug("Cannot detect optional Hy4 routing for %s", model, exc_info=True)
            if hy4 and mode not in ("auto", "standard"):
                raise AppError(400, "The optional Hy4 backend supports Automatic or Standard execution only.")
        if not hy4 and mode != "standard" and self.hybrid_plan is not None:
            try:
                metadata = model_metadata(model)
            except (OSError, ValueError) as exc:
                raise AppError(400, f"Cannot select an execution profile: {exc}") from exc
        if not hy4 and mode in ("auto", "standard") and self.preferred_context is not None and "context" not in data:
            try:
                metadata = metadata or model_metadata(model)
                limit = metadata.get(metadata["general.architecture"] + ".context_length", MAX_CONTEXT)
                if type(limit) is not int or limit < 512:
                    raise ValueError("Invalid model context limit.")
                requested = min(self.preferred_context, limit)
                if requested < self.preferred_context:
                    context_policy_warning = (f"Shared {self.preferred_context} context default is capped at this "
                                              f"model's advertised {limit}-token limit.")
                data = {**data, "context": requested}
            except (OSError, ValueError) as exc:
                raise AppError(400, f"Cannot apply shared context: {exc}") from exc
        learned = self._learned_choice(model, mode, data, hy4=hy4)
        strata = (learned["execution_mode"] if learned else mode) == "strata"
        causal = ((learned["execution_mode"] if learned else mode) == "causal" or
                  (not hy4 and mode == "auto" and learned is None and self.causal.available(model) and
                   _causal.native_cannot_load(self.standard_executable)))
        if causal:
            if not self.causal.available(model):
                raise AppError(400, "No current qualified causal provider binding exists for this model.")
            metadata = metadata or model_metadata(model)
        if strata:
            if not self.strata.available(model):
                raise AppError(400, "No current qualified Strata pack/component binding exists for this model.")
            metadata = metadata or model_metadata(model)
            if moe_layout(metadata) is None:
                raise AppError(400, "Strata requires a complete routed-MoE descriptor.")
        selection = self._select_execution(metadata, model.stat().st_size,
                                           "standard" if strata or causal or hy4 or projector is not None else learned["execution_mode"] if learned else mode, learned)
        if learned is not None and selection["hybrid"] != (learned["execution_mode"] == "hybrid"):
            learned = None
            selection = self._select_execution(metadata, model.stat().st_size, mode)
        if learned is not None:
            if not selection["hybrid"]:
                selection["context"] = learned["context"]
            selection["reason"] = "Auto Tune measured this engine and settings as the best choice on this machine."
        hybrid, selected_plan = selection["hybrid"], selection["plan"]
        transfer, selected_cache_mib = selection["transfer"], selection["cache_mib"]
        layout, planned_context = selection["layout"], selection["context"]
        reason = selection["reason"]
        if projector is not None and mode == "auto" and learned is None:
            reason = "Vision projectors use Standard execution; accelerated profiles are not qualified with projectors."
        selected_experts = 0
        selected_plan_sha256 = None
        if mode == "hybrid" and not hybrid:
            raise AppError(400, "Hybrid mode requires an installed plan policy and a compatible routed-MoE descriptor. "
                           + reason)
        selected_executable = (self.hybrid_executable if hybrid else
                               self.standard_executable if self.hybrid_plan is not None or self.strata_active or self.causal_active or self.hy4_active else
                               self.executable)
        if hy4:
            selected_executable = self.hy4_executable
            reason = "GGUF architecture matched the optional Hy4 backend."
            if learned is None:
                planned_context = _tuning.HY4_CONTEXTS[-1]
        if strata:
            selected_executable = backend_executable(self.strata.data["executable"])
        if causal:
            selected_executable = backend_executable(self.causal.executable())
        context = data.get("context", planned_context)
        placement = data.get("placement", learned["placement"] if learned else "auto")
        cpu_threads = data.get("cpu_threads", learned["cpu_threads"] if learned else
                               min(16, len(available_cpus())) if hy4 else
                               min(8, len(available_cpus())) if hybrid or causal else default_cpu_threads())
        batch_threads = data.get("batch_threads", learned["batch_threads"] if learned else
                                 min(16, len(available_cpus())) if hybrid or causal or hy4 else cpu_threads)
        load_mode = data.get("load_mode", "auto")
        expert_cache_mib = data.get("expert_cache_mib", learned["expert_cache_mib"] if learned else
                                   selected_cache_mib if hybrid else 0)
        fit_target_mib = data.get("fit_target_mib", _tuning.HY4_FIT_MIB if hy4 else 1024)
        host_op_offload = data.get("host_op_offload", not hybrid)
        cpu_poll = data.get("cpu_poll", 50)
        op_offload_min_batch = data.get("op_offload_min_batch", 32)
        kv_cache_type = data.get("kv_cache_type", "f16")
        draft_value = data.get("draft_model")
        draft_type = data.get("draft_type", "dflash" if draft_value not in (None, "") else "none")
        draft_tokens = data.get("draft_tokens", 4 if draft_type == "mtp" else 9)
        if projector is not None and (hy4 or strata or causal or expert_cache_mib or draft_type != "none"):
            raise AppError(400, "Vision projectors are not qualified with providers, expert caches or speculative decoding.")
        if hy4 and (type(context) is not int or not _tuning.HY4_CONTEXTS[0] <= context <= _tuning.HY4_CONTEXTS[-1] or
                    placement != "auto" or kv_cache_type != "f16" or expert_cache_mib != 0 or
                    load_mode != "auto" or draft_type != "none" or draft_value not in (None, "") or
                    type(fit_target_mib) is not int or fit_target_mib < _tuning.HY4_FIT_MIB):
            raise AppError(400, "Hy4 requires 8192-16384 context, automatic placement and load mode, F16 KV, "
                           "at least 2048 MiB GPU reserve, and no drafts or expert-cache overrides.")
        if strata and (placement != "auto" or kv_cache_type != "f16" or expert_cache_mib != 0 or
                       draft_type != "none" or load_mode != "auto" or context > self.strata.data["maximum_context"]):
            raise AppError(400, "Strata uses its verified F16/MTP/cache profile, automatic placement and qualified context; "
                           "native cache/draft overrides are not compatible.")
        if causal:
            machine = self.machine() if self.machine is not None else None
            if not self.causal.eligible(model, metadata, machine, context):
                raise AppError(400, "The installed causal provider does not match this model, machine or context.")
            if (self.backend_kind != "llama.cpp" or placement != "auto" or kv_cache_type != "f16" or
                    expert_cache_mib != 0 or draft_type != "none" or draft_value not in (None, "") or
                    load_mode != "auto" or cpu_threads != 8 or batch_threads != 16 or fit_target_mib != 1024 or
                    host_op_offload is not True or cpu_poll != 50 or op_offload_min_batch != 32):
                raise AppError(400, "The qualified provider requires automatic placement, F16 cache, 8/16 threads, "
                               "a 1024 MiB fit target and no drafts or expert-cache overrides.")
        if draft_type not in ("none", "dflash", "mtp"):
            raise AppError(400, "Draft type must be none, dflash, or mtp.")
        if draft_type == "none" and draft_value not in (None, ""):
            raise AppError(400, "Draft decoding is off, but a draft model was supplied.")
        if draft_type != "none" and draft_value in (None, ""):
            raise AppError(400, "Select a matching draft GGUF or turn speculative decoding off.")
        if draft_type != "none" and not self.enable_speculation:
            raise AppError(400, "Speculative decoding is disabled. Restart with --experimental-speculation "
                           "and a compatible backend and target-trained draft.")
        if draft_type == "mtp" and self.backend_kind != "llama.cpp":
            raise AppError(400, "Native MTP requires the official llama.cpp backend with draft-mtp support.")
        if hybrid and draft_type == "dflash":
            raise AppError(400, "Hybrid speculation supports native MTP only; use Standard mode for DFlash.")
        if type(context) is not int or not 512 <= context <= MAX_CONTEXT:
            raise AppError(400, f"Context must be an integer between 512 and {MAX_CONTEXT}.")
        long_context = context > STANDARD_CONTEXT_LIMIT
        if long_context:
            if (self.backend_kind != "llama.cpp" or not self.host_kv_available or
                    hybrid or strata or causal or hy4 or kv_cache_type != "f16" or draft_type != "none"):
                raise AppError(400, "Contexts above 256K require Standard llama.cpp execution with "
                               "--no-kv-offload support, F16 attention cache and no speculative decoding.")
            try:
                metadata = metadata or model_metadata(model)
                limit = metadata.get(metadata["general.architecture"] + ".context_length")
                if type(limit) is not int or limit < context:
                    raise ValueError("The GGUF must advertise at least the requested context.")
            except (OSError, ValueError, KeyError) as exc:
                raise AppError(400, f"Cannot enable experimental long context: {exc}") from exc
        if placement not in ("auto", "cpu"):
            raise AppError(400, "Placement must be 'auto' or 'cpu'.")
        if kv_cache_type not in ("f16", "q8_0"):
            raise AppError(400, "KV cache precision must be f16 or q8_0.")
        if kv_cache_type != "f16" and self.backend_kind != "llama.cpp":
            raise AppError(400, "The Q8 KV cache preset requires the official llama.cpp backend.")
        for name, value in (("CPU threads", cpu_threads), ("Batch threads", batch_threads)):
            if type(value) is not int or not 1 <= value <= len(available_cpus()):
                raise AppError(400, f"{name} must be an integer between 1 and {len(available_cpus())}.")
        if load_mode not in ("auto", "none"):
            raise AppError(400, "Load mode must be 'auto' or 'none'.")
        if type(expert_cache_mib) is not int or not 0 <= expert_cache_mib <= 65536:
            raise AppError(400, "Expert cache must be an integer between 0 and 65536 MiB.")
        if hybrid and mode == "hybrid" and selected_plan == "auto":
            if expert_cache_mib == 0:
                raise AppError(400, "A causal hybrid cache must have a positive residency budget.")
            if expert_cache_mib != selected_cache_mib:
                reason += f" Explicit causal residency budget: {expert_cache_mib} MiB; fit is still model-dependent."
            selected_cache_mib = expert_cache_mib
        if expert_cache_mib and placement != "auto":
            raise AppError(400, "The experimental GPU expert cache requires automatic placement.")
        native_cache = not hybrid and not strata and not causal and expert_cache_mib > 0 and self.backend_kind == "llama.cpp"
        if native_cache:
            if not self.native_cache_available:
                raise AppError(400, "This native backend does not declare GPU expert-cache support.")
            try:
                if moe_layout(metadata or model_metadata(model)) is None:
                    raise ValueError("A complete routed-MoE descriptor is required.")
            except (OSError, ValueError) as exc:
                raise AppError(400, f"Cannot use the native GPU expert cache: {exc}") from exc
        if self.backend_kind == "ik_llama.cpp" and (placement != "auto" or expert_cache_mib):
            raise AppError(400, "The experimental ik_llama.cpp adapter currently supports "
                           "automatic placement without an explicit expert cache.")
        if type(fit_target_mib) is not int or not 128 <= fit_target_mib <= 65536:
            raise AppError(400, "VRAM reserve must be an integer between 128 and 65536 MiB.")
        if type(host_op_offload) is not bool:
            raise AppError(400, "Host operation offload must be a boolean.")
        if type(cpu_poll) is not int or not 0 <= cpu_poll <= 100:
            raise AppError(400, "CPU polling must be an integer between 0 and 100.")
        if type(op_offload_min_batch) is not int or not 1 <= op_offload_min_batch <= 8192:
            raise AppError(400, "Operation offload minimum batch must be an integer between 1 and 8192.")
        if hybrid:
            if (placement != "auto" or context != planned_context or load_mode != "auto" or
                    expert_cache_mib != selected_cache_mib or host_op_offload or
                    fit_target_mib != 1024 or op_offload_min_batch != 32):
                raise AppError(400, "The experimental hybrid profile requires automatic CPU/GPU execution, "
                               f"{planned_context} context, default loading, {selected_cache_mib} MiB residency, host-op offload off, "
                               "1024 MiB reserve placeholder (fitting is off), and batch threshold 32.")
            try:
                selected_experts = validate_hybrid_plan(selected_plan, layout) if selected_plan != "auto" else 0
                selected_plan_sha256 = hashlib.sha256(selected_plan.read_bytes()).hexdigest() if selected_plan != "auto" else None
            except (OSError, ValueError) as exc:
                raise AppError(400, f"Cannot use hybrid plan: {exc}") from exc
        if self.backend_kind != "llama.cpp" and (
            not host_op_offload or cpu_poll != 50 or op_offload_min_batch != 32
        ):
            raise AppError(400, "Explicit host-operation and polling tuning requires the official llama.cpp backend.")
        if type(draft_tokens) is not int or not 1 <= draft_tokens <= 32:
            raise AppError(400, "Draft tokens must be an integer between 1 and 32.")
        hosted = hybrid and (variant == "hosted" or
                             (variant == "auto" and learned is not None and learned["hybrid_variant"] == "hosted"))
        if hosted and not self.hosted_capable:
            raise AppError(400, "This installation's GPU backend was not built with in-graph expert calls; "
                           "use the classic hybrid method.")
        if hosted and transfer != "direct":
            raise AppError(400, "Hosted MoE execution requires direct registered transfers.")
        if hosted and draft_type == "mtp":
            raise AppError(400, "Hosted MoE execution has not been validated with MTP drafting; disable one of them.")
        if hybrid and draft_type == "mtp" and draft_tokens > 31:
            raise AppError(400, "Hybrid MTP allows at most 31 draft tokens: target verification includes one additional token.")
        draft = None
        if draft_value not in (None, ""):
            if placement != "auto" or (draft_type == "dflash" and expert_cache_mib):
                raise AppError(400, "Draft decoding requires automatic placement; DFlash also requires no explicit expert cache.")
            draft = readable_gguf(draft_value, "Draft model")
            try:
                if draft.samefile(model):
                    raise ValueError("The draft must be a separate, target-trained model.")
                if draft_type == "mtp":
                    validate_mtp_draft(metadata or model_metadata(model), model_metadata(draft))
            except (OSError, ValueError) as exc:
                raise AppError(400, f"Cannot use draft model: {exc}") from exc
        with self.lock:
            if self.closed:
                raise AppError(503, "The application is shutting down.")
            if self.state == "stopping" or (self.process is not None and self.process.poll() is None):
                raise AppError(409, "Unload the current model before loading another.")
            if not selected_executable:
                raise AppError(503, "llama-server was not found. Install llama.cpp and restart "
                               "with --llama-server /path/to/llama-server.")
            if self.chat_lock.locked():
                raise AppError(409, "Wait for the previous chat request to finish.")
            with socket.socket() as reservation:
                reservation.bind(("127.0.0.1", 0))
                self.port = reservation.getsockname()[1]
            self.key = secrets.token_hex(32)
            command = [
                selected_executable, "--model", str(model), "--alias", "local-model",
                "--host", "127.0.0.1", "--port", str(self.port),
                "--api-key", self.key, "--ctx-size", str(context), "--parallel", "1",
                "--threads", str(cpu_threads), "--threads-batch", str(batch_threads),
            ]
            if selected_executable.lower().endswith(".py"):
                command.insert(0, sys.executable)
            if projector is not None:
                command += ["--mmproj", str(projector)]
            if self.backend_kind == "llama.cpp":
                command += ["--slots"]
            if hybrid:
                command += ["--n-gpu-layers", "all", "--cpu-moe", "--fit", "off",
                            "--no-repack", "--no-host", "--moe-cache-mib", str(expert_cache_mib)]
            elif self.backend_kind == "ik_llama.cpp":
                command += ["--n-gpu-layers", "999", "--fit", "--fit-margin", str(fit_target_mib)]
                if load_mode == "none":
                    command += ["--no-mmap"]
            elif placement == "auto":
                command += ["--n-gpu-layers", "all" if expert_cache_mib else "auto",
                            "--fit", "on", "--fit-target", str(fit_target_mib)]
                if expert_cache_mib:
                    command += ["--cpu-moe", "--moe-cache-mib", str(expert_cache_mib)]
            else:
                command += ["--n-gpu-layers", "0", "--device", "none"]
            if load_mode != "auto" and self.backend_kind == "llama.cpp":
                command += ["--load-mode", load_mode]
            if self.backend_kind == "llama.cpp":
                command += ["--poll", str(cpu_poll)]
                if not host_op_offload:
                    command += ["--no-op-offload"]
            if long_context:
                command += ["--no-kv-offload", "--cache-type-k", "f16", "--cache-type-v", "f16",
                            "--log-verbosity", "4"]
            if draft is not None:
                command += ["--model-draft", str(draft)]
                if self.backend_kind == "llama.cpp":
                    command += ["--spec-type", f"draft-{draft_type}", "--spec-draft-n-max", str(draft_tokens),
                                "--gpu-layers-draft", "all"]
                    if draft_type == "dflash":
                        command += ["--jinja"]
                else:
                    command += ["--spec-type", f"dflash:n_max={draft_tokens},p_min=0.0",
                                "--gpu-layers-draft", "999"]
            if kv_cache_type == "q8_0":
                command += ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--log-verbosity", "4"]
            elif native_cache:
                command += ["--cache-type-k", "f16", "--cache-type-v", "f16", "--log-verbosity", "4"]
            if causal:
                command += ["--ubatch-size", "1", "--spec-type", "none", "--cache-type-k", "f16",
                            "--cache-type-v", "f16", "--no-warmup", "--log-verbosity", "4"]
            if hy4:
                command += ["--load-mode", "mmap", "--lazy-mode", "on", "--jinja", "--log-verbosity", "4"]
            if draft_type == "dflash" or kv_cache_type == "q8_0":
                command += ["--flash-attn", "on"]
            # Do not inherit placement overrides or credentials from a developer's shell.
            environment = {
                key: value for key, value in os.environ.items()
                if not key.startswith(("LLAMA_ARG_", "GGML_CUDA_ENABLE_UNIFIED_MEMORY", "VRAMBRIDGE_HYBRID_"))
                and key not in ("GGML_OP_OFFLOAD_MIN_BATCH", "GGML_CUDA_REGISTER_HOST", "GGML_CUDA_HOST_MAILBOX",
                                "GGML_CPU_BF16_F32", "GGML_CPU_REFERENCE_F32", "GGML_CUDA_REFERENCE_F32")
            }
            if native_cache:
                environment = {key: value for key, value in environment.items()
                               if not key.startswith(("LLAMA_", "GGML_", "STRATA_", "VRAMBRIDGE_"))}
                environment.update(LLAMA_MOE_NO_DEFAULTS="1", LLAMA_MOE_TAIL_SKIP="0")
            if strata:
                environment = {key: value for key, value in environment.items()
                               if not key.startswith(("LLAMA_", "GGML_", "STRATA_", "VRAMBRIDGE_"))}
                environment["VRAMBRIDGE_STRATA_CONFIG"] = self.strata.data["configuration"]
            if causal:
                environment = {key: value for key, value in environment.items()
                               if not key.startswith(("LLAMA_", "GGML_", "STRATA_", "VRAMBRIDGE_", "LD_")) and
                               key not in ("CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER")}
                environment.update(VRAMBRIDGE_EXPERIMENT_CAUSAL_SINGLE_TOKEN="1", GGML_CPU_TILED_MM="1")
            if hy4:
                environment = {key: value for key, value in environment.items()
                               if not key.startswith(("LLAMA_", "GGML_", "STRATA_", "VRAMBRIDGE_", "LD_"))}
            if hybrid:
                environment.update(
                    GGML_BACKEND_PATH=str(self.hybrid_cuda_plugin),
                    VRAMBRIDGE_HYBRID_PLAN=str(selected_plan),
                    VRAMBRIDGE_HYBRID_ADAPT="1", VRAMBRIDGE_HYBRID_ASYNC="1",
                )
                if transfer == "direct":
                    environment.update(VRAMBRIDGE_HYBRID_DIRECT="1", GGML_CUDA_REGISTER_HOST="1")
                if self.hybrid_decode_pipeline:
                    environment.update(
                        VRAMBRIDGE_HYBRID_STAGE_INPUT="1", VRAMBRIDGE_HYBRID_OVERLAP="1",
                        VRAMBRIDGE_HYBRID_BOUNDARY="gpu", VRAMBRIDGE_HYBRID_FUSE_GATE_UP="1")
                if self.hybrid_async_ids:
                    environment["VRAMBRIDGE_HYBRID_ASYNC_IDS"] = "1"
                if hosted:
                    # Expert calls run inside the graph; staged input and the boundary split belong to the
                    # classic dispatcher. LFU 1/6 and the CUDA mailbox were validated on three MoE families.
                    for name in ("VRAMBRIDGE_HYBRID_STAGE_INPUT", "VRAMBRIDGE_HYBRID_BOUNDARY"):
                        environment.pop(name, None)
                    environment.update(
                        VRAMBRIDGE_HYBRID_HOSTED="1", GGML_CUDA_HOST_MAILBOX="1",
                        VRAMBRIDGE_HYBRID_POLICY="lfu", VRAMBRIDGE_HYBRID_LFU_FILL="1",
                        VRAMBRIDGE_HYBRID_LFU_ADMIT="6")
                if draft_type == "mtp":
                    environment["VRAMBRIDGE_HYBRID_BATCH"] = str(draft_tokens + 1)
            if draft_type == "mtp":
                environment["VRAMBRIDGE_HYBRID_MTP"] = "1"
            if self.backend_kind == "llama.cpp":
                environment["GGML_OP_OFFLOAD_MIN_BATCH"] = str(op_offload_min_batch)
            self.logs.clear()
            self.hybrid_markers.clear()
            self.native_cache_requested = native_cache
            self.native_cache_mib = 0.0
            self.native_cache_allocations.clear()
            self.native_cache_statistics = {}
            self.strata_active = strata
            self.strata_verified = False
            self.strata_cache_mib = 0.0
            self.strata_backend_pid = None
            self.causal_active = causal
            self.hy4_active = hy4
            self.hy4_markers.clear()
            self.causal_markers.clear()
            self.causal_warmup_started = False
            self.causal_mappings_verified = False
            self.executable = selected_executable
            self.hybrid_active = hybrid
            self.hybrid_experts = selected_experts
            self.hybrid_plan_sha256 = selected_plan_sha256
            self.active_hybrid_transfer = transfer
            self.required_hybrid_markers = ({"hybrid", "context", "coverage", "direct", "registered"}
                                            if transfer == "direct" else {"hybrid", "context", "coverage", "staged"})
            if hybrid and hosted:
                self.required_hybrid_markers |= {"hosted", "lfu"}
                if self.hybrid_decode_pipeline:
                    self.required_hybrid_markers.add("gate-up")
            elif hybrid and self.hybrid_decode_pipeline:
                self.required_hybrid_markers.add("pipeline")
            if hybrid and self.hybrid_async_ids:
                self.required_hybrid_markers.add("async-ids")
            if hybrid and draft_type == "mtp":
                self.required_hybrid_markers.add("mtp")
            self.execution_mode = mode
            self.active_hosted = hosted
            self.engine_source = "measured" if learned else "manual" if mode != "auto" else "default"
            label = "Hy4 compatibility backend" if hy4 else "Automatic provider" if strata or causal else engine_label(hybrid, hosted, placement)
            if learned and hybrid:
                self.engine_summary = (f"{label}: measured fastest on this machine by Auto Tune "
                                       f"({learned['decode_tokens_per_second']:.0f} tok/s vs "
                                       f"{learned['standard_decode_tokens_per_second']:.0f} tok/s standard).")
            elif learned:
                self.engine_summary = (f"{label}: measured by Auto Tune on this machine "
                                       f"({learned['decode_tokens_per_second']:.0f} tok/s).")
            elif mode == "auto":
                self.engine_summary = (f"{label}: default for this model. Run Auto Tune to measure the fastest "
                                       "engine on this machine.")
            else:
                self.engine_summary = f"{label}: selected manually."
            self.selection_reason = reason
            if causal and learned is None and mode == "auto":
                self.selection_reason = "The installed default backend does not support this model; its qualified provider was selected."
            self.error = None
            self.readiness_error = None
            self.model = str(model)
            self.context = context
            self.requested_context = context
            self.context_warning = context_policy_warning
            self.long_context_active = long_context
            self.long_context_markers = set()
            if long_context:
                self.context_warning = LONG_CONTEXT_WARNING
                LOG.warning("%s", LONG_CONTEXT_WARNING)
            self.placement = placement
            self.cpu_threads = cpu_threads
            self.batch_threads = batch_threads
            self.load_mode = load_mode
            self.expert_cache_mib = expert_cache_mib
            self.fit_target_mib = fit_target_mib
            self.host_op_offload = host_op_offload
            self.cpu_poll = cpu_poll
            self.op_offload_min_batch = op_offload_min_batch
            self.kv_cache_type = kv_cache_type
            self.kv_cache_verified = False
            self.flash_attention_verified = None
            self.draft_model = str(draft) if draft is not None else None
            self.mmproj = str(projector) if projector is not None else None
            self.mmproj_verified = False
            self.draft_type = draft_type
            self.draft_tokens = draft_tokens
            self.speculation_verified = False
            self.resources = None
            self.resource_error = None
            self.cpu_sample = None
            self.generation_serial += 1
            self.generation = {}
            self.slot_sample = None
            self.remember_load = remember
            try:
                process = subprocess.Popen(
                    command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace",
                    env=environment,
                    creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0,
                )
            except OSError as exc:
                self.state = "error"
                self.error = f"Could not start llama-server: {exc}"
                LOG.error("%s", self.error)
                raise AppError(503, self.error) from exc
            self.process = process
            self.state = "loading"
            self.load_started = time.monotonic()
            self.last_output_at = None
            self.backend_ready_at = None
            self.loading_phase = "Starting backend"
            self.log_thread = threading.Thread(target=self._read_logs, args=(process, self.key), daemon=True)
            self.log_thread.start()
            threading.Thread(target=self._watch, args=(process,), daemon=True).start()

    def _read_logs(self, process: subprocess.Popen[str], key: str) -> None:
        assert process.stdout is not None
        try:
            for line in process.stdout:
                backend_failed = False
                with self.lock:
                    if self.process is process:
                        self.logs.append(("Backend authentication configured." if "api_keys:" in line
                                          else line.rstrip().replace(key, "[redacted]"))[:2000])
                        self.last_output_at = time.monotonic()
                        lower = line.lower()
                        if self.long_context_active:
                            buffer = re.search(r"(\S+)\s+KV buffer size\s*=\s*([0-9.]+)\s*MiB", line)
                            if buffer and float(buffer[2]) > 0:
                                if buffer[1] == "CPU":
                                    self.long_context_markers.add("cpu")
                                else:
                                    self.state = "error"
                                    self.error = "Experimental long context requires CPU attention cache; GPU cache fallback was not accepted."
                                    LOG.error("%s", self.error)
                                    backend_failed = True
                        if self.mmproj is not None and "loaded multimodal model" in lower and self.mmproj in line:
                            self.mmproj_verified = True
                        if self.hy4_active:
                            if "tensor per_layer_token_embd.weight " in lower and "lazy read enabled" in lower:
                                self.hy4_markers.add("engram")
                            cuda = re.search(r"CUDA\d+ model buffer size\s*=\s*(\d+(?:\.\d+)?)\s+MiB", line)
                            if cuda and float(cuda[1]) > 0:
                                self.hy4_markers.add("cuda")
                            if re.search(rf"n_slots\s*=\s*1,\s*n_ctx_slot\s*=\s*{self.requested_context}\b", line):
                                self.hy4_markers.add("context")
                        if "warmup" in lower or "warm-up" in lower:
                            self.loading_phase = "Warming up the backend"
                        elif "listening on" in lower or "model loaded" in lower:
                            self.loading_phase = "Checking the local API"
                        elif "allocat" in lower or "buffer size" in lower or "kv cache" in lower:
                            self.loading_phase = "Allocating model and context memory"
                        elif "load_tensors" in lower or "model_loader" in lower or "loading model" in lower:
                            self.loading_phase = "Reading model weights"
                        cache = re.search(r"K \(([^)]+)\):.*V \(([^)]+)\):", line)
                        if cache and "kv_cache" in lower:
                            self.kv_cache_verified = cache[1] == cache[2] == self.kv_cache_type
                            if self.long_context_active and self.kv_cache_verified:
                                self.long_context_markers.add("kv")
                            if self.causal_active:
                                if self.kv_cache_verified:
                                    self.causal_markers.add("kv")
                                else:
                                    self.state = "error"
                                    self.error = "The qualified provider did not confirm F16 K/V cache precision."
                                    backend_failed = True
                            if (self.long_context_active or self.kv_cache_type == "q8_0" or self.native_cache_requested) and not self.kv_cache_verified:
                                self.state = "error"
                                self.error = (f"Requested {self.kv_cache_type} attention cache, but backend reported K={cache[1]}, "
                                              f"V={cache[2]}. No precision fallback was accepted.")
                                if self.kv_cache_type == "q8_0":
                                    self.error = self.error.replace("Requested q8_0", "Requested Q8")
                                LOG.error("%s", self.error)
                                backend_failed = True
                        if self.causal_active:
                            microbatch = re.search(r"n_ubatch\s*=\s*(\d+)\b", line)
                            causal = re.search(r"causal_attn\s*=\s*(\d+)\b", line)
                            slots = re.search(r"n_slots\s*=\s*(\d+),\s*n_ctx_slot\s*=\s*(\d+)\b", line)
                            for label, match, expected in (
                                    ("microbatch", microbatch, (1,)), ("causal", causal, (1,)),
                                    ("context", slots, (1, self.requested_context))):
                                if match:
                                    if tuple(int(value) for value in match.groups()) == expected:
                                        self.causal_markers.add(label)
                                    else:
                                        self.state = "error"
                                        self.error = f"The qualified provider reported an incompatible {label}."
                                        backend_failed = True
                            allocation = re.search(r"CUDA\d+ model buffer size\s*=\s*(\d+(?:\.\d+)?)\s+MiB", line)
                            if allocation and float(allocation[1]) > 0:
                                self.causal_markers.add("gpu")
                            if "EXPERIMENT_CAUSAL_SINGLE_TOKEN prefill executed" in line:
                                if self.causal_warmup_started:
                                    self.causal_markers.add("execution")
                                else:
                                    self.state = "error"
                                    self.error = "The provider execution marker appeared before its verification request."
                                    backend_failed = True
                        if self.native_cache_requested:
                            counters = NATIVE_CACHE_COUNTERS.search(line)
                            if counters:
                                statistics = {
                                    "hits": int(counters["hits"]), "misses": int(counters["misses"]),
                                    "hit_rate_percent": float(counters["hit_rate"]),
                                    "uploaded_mib": float(counters["uploaded"]),
                                    "scope": "Cumulative backend load; <=8 includes decode and small input batches."}
                                if counters["cpu_misses"] is not None:
                                    statistics["cpu_misses"] = int(counters["cpu_misses"])
                                self.native_cache_statistics[counters["bucket"]] = statistics
                            allocation = re.search(r"(\S+)\s+MoE cache size\s*=\s*([\d.]+)\s+MiB", line)
                            if allocation and not allocation[1].startswith("CPU"):
                                amount = float(allocation[2])
                                if 0 < amount <= self.expert_cache_mib:
                                    self.native_cache_allocations[allocation[1]] = amount
                                    self.native_cache_mib = sum(self.native_cache_allocations.values())
                            if "moe cache is disabled" in lower or "the cache is disabled" in lower:
                                self.state = "error"
                                self.error = "Requested native GPU expert cache was disabled by the backend; fallback is not accepted."
                                backend_failed = True
                            if re.search(r"moe cache budget is too small for \d+ layers, they are not cached", lower):
                                self.native_cache_mib = 0.0
                                self.native_cache_allocations.clear()
                                self.state = "error"
                                self.error = ("Native GPU expert-cache budget leaves some expert layers uncached. "
                                              "Choose a larger cache or Standard without an expert cache; "
                                              "partial cache activation is not accepted.")
                                LOG.error("%s", self.error)
                                backend_failed = True
                        if self.strata_active and line.startswith("SYNAPSE_STRATA_VERIFIED "):
                            try:
                                facts = json.loads(line.partition(" ")[2])
                                pid = facts["pid"]
                                if (facts["context"] != self.context or facts["kv"] != "fp16" or
                                        facts["mtp"] is not True or facts["full_routing"] is not True or
                                        facts["cache_slots"] != self.strata.data["cache_slots"] or
                                        type(facts["cache_mib"]) not in (int, float) or
                                        not 0 < facts["cache_mib"] <= self.strata.data["cache_mib"] or
                                        type(pid) is not int or pid <= 0):
                                    raise ValueError("Unexpected Strata activation facts.")
                                if pid != process.pid:
                                    stat = Path(f"/proc/{pid}/stat").read_text()
                                    if int(stat[stat.rfind(")") + 2:].split()[1]) != process.pid:
                                        raise ValueError("Strata telemetry PID is not the owned provider child.")
                                self.strata_verified = True
                                self.strata_cache_mib = facts["cache_mib"]
                                self.strata_backend_pid = pid
                            except (OSError, ValueError, KeyError, TypeError):
                                self.state = "error"
                                self.error = "Strata did not confirm its bound full-routing/F16/MTP/cache contract."
                                backend_failed = True
                        attention = re.search(r"flash_attn\s*=\s*(on|off|enabled|disabled|true|false|1|0)\b", lower)
                        if attention:
                            self.flash_attention_verified = attention[1] in ("on", "enabled", "true", "1")
                        if self.hybrid_active:
                            if f"EXPERIMENTAL HYBRID enabled: {self.hybrid_experts} selected experts; adaptive admissions" in line:
                                self.hybrid_markers.add("hybrid")
                            if "direct asynchronous admissions; immutable registered sources, no staging copies" in line:
                                self.hybrid_markers.add("direct")
                            if "immutable source bytes" in line and "cap 64 GiB, headroom 24 GiB" in line:
                                self.hybrid_markers.add("registered")
                            if "adaptive admissions enabled;" in line and "bounded staging, asynchronous uploads" in line:
                                self.hybrid_markers.add("staged")
                            coverage = re.search(r"tensor-derived hybrid coverage=(\d+)/(\d+) routed layers", line)
                            if coverage and int(coverage[1]) > 0 and coverage[1] == coverage[2]:
                                self.hybrid_markers.add("coverage")
                            batch = re.search(r"hybrid batch limit=(\d+); multi-position dispatch freezes residency", line)
                            if self.draft_type == "mtp" and batch and int(batch[1]) == self.draft_tokens + 1:
                                self.hybrid_markers.add("mtp")
                            if self.active_hosted:
                                if "VRAMBridge hosted MoE enabled:" in line and "in-graph host expert calls" in line:
                                    self.hybrid_markers.add("hosted")
                                if "admission policy=lfu;" in line:
                                    self.hybrid_markers.add("lfu")
                            if self.hybrid_decode_pipeline:
                                if "VRAMBridge decode pipeline configured: staged input, guarded overlap, GPU boundary, gate/up fusion" in line:
                                    self.hybrid_markers.add("pipeline")
                                if "VRAMBridge guarded expert overlap active" in line:
                                    self.hybrid_markers.add("overlap")
                                if "VRAMBridge resident gate/up projection fusion active" in line:
                                    self.hybrid_markers.add("gate-up")
                            if (self.hybrid_async_ids and "asynchronous GPU ID handoff:" in line and
                                    "per-layer pinned staging; protected reuse" in line):
                                self.hybrid_markers.add("async-ids")
                        reported_context = re.search(r"n_ctx_slot\s*=\s*'?(\d+)", line)
                        if reported_context:
                            actual = int(reported_context[1])
                            if actual != self.requested_context and self.long_context_active:
                                self.state = "error"
                                self.error = (f"Backend context {actual} does not match the requested experimental "
                                              f"{self.requested_context}. No shorter context fallback was accepted.")
                                LOG.error("%s", self.error)
                                backend_failed = True
                            elif actual != self.requested_context and self.causal_active:
                                self.state = "error"
                                self.error = (f"Backend context {actual} does not match the qualified provider context "
                                              f"{self.requested_context}. No context fallback was accepted.")
                                backend_failed = True
                            elif actual != self.requested_context and self.hybrid_active:
                                self.state = "error"
                                self.error = (f"Backend context {actual} does not match planned hybrid context "
                                              f"{self.requested_context}. Check the model limit and installation policy.")
                                LOG.error("%s", self.error)
                                backend_failed = True
                            elif actual > 0:
                                self.context = actual
                                self.context_warning = LONG_CONTEXT_WARNING if self.long_context_active else None
                                if self.long_context_active:
                                    self.long_context_markers.add("context")
                                if self.hybrid_active:
                                    self.hybrid_markers.add("context")
                                elif actual != self.requested_context:
                                    self.context_warning = (f"Backend adjusted the requested {self.requested_context} context "
                                                            f"to {actual}. The displayed context is the actual slot size.")
                                    LOG.warning("%s", self.context_warning)
                        rejected = BACKEND_ARGUMENT_ERROR.search(line)
                        if rejected and self.state == "loading":
                            self.state = "error"
                            self.error = backend_argument_error(rejected[1], self.executable)
                            LOG.error("%s", self.error)
                            backend_failed = True
                        if self.placement == "auto" and "ggml_cuda_init: failed to initialize CUDA:" in line:
                            self.state = "error"
                            self.error = ("CUDA initialization failed. Automatic GPU placement was stopped "
                                          "instead of silently running CPU-only. Recover the GPU driver "
                                          "or explicitly select CPU-only mode. See backend output.")
                            LOG.error("%s", self.error)
                            backend_failed = True
                        if backend_failed:
                            self.state = "stopping"
                if backend_failed:
                    self._terminate(process)
                    with self.lock:
                        if self.process is process and self.state == "stopping":
                            self.state = "error"
                    return
        finally:
            process.stdout.close()

    def _verify_causal_request(self, process, port, key):
        if not self.causal.available(self.model):
            raise ValueError("The qualified model or backend changed before verification.")
        self.causal.verify_mappings(process.pid)
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        try:
            connection.request("POST", "/completion", json.dumps({
                "prompt": "Verify this local model using a short, ordinary causal prefill request.",
                "n_predict": 1, "temperature": 0, "cache_prompt": False,
            }), {"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
            response = connection.getresponse()
            body = response.read(1024 * 1024 + 1)
            if response.status != 200 or len(body) > 1024 * 1024:
                raise ValueError("The provider verification request failed.")
            result = json.loads(body)
            if (not isinstance(result, dict) or not isinstance(result.get("timings"), dict) or
                    type(result["timings"].get("prompt_n")) is not int or result["timings"]["prompt_n"] < 10):
                raise ValueError("The provider verification request did not process enough prompt tokens.")
            self.causal.verify_mappings(process.pid)
            if not self.causal.available(self.model):
                raise ValueError("The qualified model or backend changed during verification.")
            with self.lock:
                if self.process is process and self.state == "loading":
                    self.causal_mappings_verified = True
        finally:
            connection.close()

    def _watch(self, process: subprocess.Popen[str]) -> None:
        deadline = time.monotonic() + self.load_timeout
        next_resources = 0.0
        while True:
            with self.lock:
                if self.process is not process or self.state in ("stopping", "error"):
                    return
                code = process.poll()
                if code is not None:
                    self.state = "error"
                    self.error = f"llama-server exited with code {code}. See backend output below."
                    LOG.error("%s", self.error)
                    return
                loading = self.state == "loading"
                port, key = self.port, self.key
                verify_speculation = self.draft_model is not None and self.backend_kind == "llama.cpp"
            now = time.monotonic()
            if now >= next_resources:
                self._sample_resources(process)
                next_resources = now + 1
            if loading:
                connection = http.client.HTTPConnection("127.0.0.1", port, timeout=1)
                try:
                    connection.request("GET", "/v1/models", headers={"Authorization": f"Bearer {key}"})
                    response = connection.getresponse()
                    if response.status == 200:
                        with self.lock:
                            self.readiness_error = None
                            if self.process is process and self.state == "loading":
                                if self.backend_ready_at is None:
                                    self.backend_ready_at = time.monotonic()
                                if self.hybrid_active and not self.required_hybrid_markers <= self.hybrid_markers:
                                    self.loading_phase = "Verifying experimental hybrid execution"
                                if self.native_cache_requested and not (self.native_cache_mib > 0 and self.kv_cache_verified):
                                    self.loading_phase = "Verifying native GPU expert cache"
                                if self.strata_active and not self.strata_verified:
                                    self.loading_phase = "Verifying measured provider"
                                if self.causal_active:
                                    self.loading_phase = "Verifying measured provider"
                                if self.kv_cache_type == "q8_0" and (
                                        not self.kv_cache_verified or self.flash_attention_verified is not True):
                                    self.loading_phase = "Verifying Q8 cache and Flash Attention"
                                if verify_speculation and not self.speculation_verified:
                                    self.loading_phase = f"Verifying {self.draft_type.upper()} speculative decoding"
                                if self.mmproj is not None and not self.mmproj_verified:
                                    self.loading_phase = "Verifying vision projector"
                                if self.long_context_active and not {"cpu", "kv", "context"} <= self.long_context_markers:
                                    self.loading_phase = "Verifying experimental host-RAM attention cache"
                        if verify_speculation:
                            slots = self._backend_slots(port, key, timeout=1)
                            if not all(slot.get("speculative") is True for slot in slots):
                                raise ValueError("Backend did not confirm active speculative decoding in every slot.")
                            with self.lock:
                                if self.process is process and self.state == "loading":
                                    self.speculation_verified = True
                        with self.lock:
                            verify_causal = (self.process is process and self.state == "loading" and
                                             self.causal_active and not self.causal_warmup_started)
                            if verify_causal:
                                self.causal_warmup_started = True
                        if verify_causal:
                            try:
                                self._verify_causal_request(process, port, key)
                            except (OSError, ValueError, http.client.HTTPException) as exc:
                                with self.lock:
                                    if self.process is process and self.state == "loading":
                                        self.state = "stopping"
                                        self.error = f"Provider execution or library verification failed: {exc}"
                                self._terminate(process)
                                with self.lock:
                                    if self.process is process and self.state == "stopping":
                                        self.state = "error"
                                return
                        with self.lock:
                            if (self.process is process and self.state == "loading" and
                                    (not self.hybrid_active or
                                     self.required_hybrid_markers <= self.hybrid_markers) and
                                    (not self.native_cache_requested or
                                     (self.native_cache_mib > 0 and self.kv_cache_verified)) and
                                    (not self.strata_active or self.strata_verified) and
                                    (not self.hy4_active or HY4_MARKERS <= self.hy4_markers) and
                                    (not self.causal_active or (
                                        self.causal_mappings_verified and
                                        {"context", "microbatch", "causal", "kv", "gpu", "execution"} <= self.causal_markers)) and
                                    (self.kv_cache_type != "q8_0" or
                                     (self.kv_cache_verified and self.flash_attention_verified is True)) and
                                    (self.mmproj is None or self.mmproj_verified) and
                                    (not self.long_context_active or {"cpu", "kv", "context"} <= self.long_context_markers) and
                                    (not verify_speculation or self.speculation_verified)):
                                self.state = "ready"
                                if self.remember_load:
                                    self.remember_settings()
                    else:
                        with self.lock:
                            if self.process is process:
                                self.readiness_error = f"Backend readiness returned HTTP {response.status}"
                except (OSError, http.client.HTTPException, ValueError, TypeError) as exc:
                    with self.lock:
                        if self.process is process:
                            self.readiness_error = f"Backend readiness is unavailable: {exc}"
                finally:
                    connection.close()
                with self.lock:
                    verification_expired = (self.hybrid_active and self.backend_ready_at is not None and
                                            time.monotonic() - self.backend_ready_at >= HYBRID_VERIFICATION_TIMEOUT)
                    cache_expired = (self.kv_cache_type == "q8_0" and self.backend_ready_at is not None and
                                     time.monotonic() - self.backend_ready_at >= KV_VERIFICATION_TIMEOUT and
                                     (not self.kv_cache_verified or self.flash_attention_verified is not True))
                    speculation_expired = (verify_speculation and not self.speculation_verified and
                                           self.backend_ready_at is not None and
                                           time.monotonic() - self.backend_ready_at >= SPECULATION_VERIFICATION_TIMEOUT)
                    native_cache_expired = (self.native_cache_requested and self.backend_ready_at is not None and
                                            time.monotonic() - self.backend_ready_at >= NATIVE_CACHE_VERIFICATION_TIMEOUT and
                                            not (self.native_cache_mib > 0 and self.kv_cache_verified))
                    strata_expired = (self.strata_active and not self.strata_verified and self.backend_ready_at is not None and
                                      time.monotonic() - self.backend_ready_at >= SPECULATION_VERIFICATION_TIMEOUT)
                    causal_expired = (self.causal_active and self.backend_ready_at is not None and
                                      time.monotonic() - self.backend_ready_at >= SPECULATION_VERIFICATION_TIMEOUT and
                                      not (self.causal_mappings_verified and
                                           {"context", "microbatch", "causal", "kv", "gpu", "execution"} <= self.causal_markers))
                    hy4_expired = (self.hy4_active and self.backend_ready_at is not None and
                                   time.monotonic() - self.backend_ready_at >= SPECULATION_VERIFICATION_TIMEOUT and
                                   not HY4_MARKERS <= self.hy4_markers)
                    projector_expired = (self.mmproj is not None and not self.mmproj_verified and
                                         self.backend_ready_at is not None and
                                         time.monotonic() - self.backend_ready_at >= PROJECTOR_VERIFICATION_TIMEOUT)
                    long_context_expired = (self.long_context_active and self.backend_ready_at is not None and
                                            time.monotonic() - self.backend_ready_at >= KV_VERIFICATION_TIMEOUT and
                                            not {"cpu", "kv", "context"} <= self.long_context_markers)
                    if (self.process is process and self.state == "loading"
                            and (time.monotonic() >= deadline or verification_expired or cache_expired or
                                 speculation_expired or native_cache_expired or strata_expired or causal_expired or hy4_expired or
                                 projector_expired or long_context_expired)):
                        self._terminate(process)
                        self.state = "error"
                        missing = ", ".join(sorted(self.required_hybrid_markers - self.hybrid_markers))
                        self.error = ("Experimental hybrid readiness timed out: selected transfers, full routed-layer coverage, "
                                      "adaptive residency, requested pipeline settings and actual context must all be confirmed. "
                                      f"Unconfirmed: {missing or 'backend readiness response'}. "
                                      "Check the patched backend, plan and matching CUDA plugin."
                                      if self.hybrid_active else
                                      "Model loading timed out. See backend output; try a smaller model or CPU mode. "
                                      + (self.readiness_error or ""))
                        if self.hy4_active and not HY4_MARKERS <= self.hy4_markers:
                            missing = ", ".join(sorted(HY4_MARKERS - self.hy4_markers))
                            self.error = f"Hy4 backend did not confirm {missing}. No fallback backend was started."
                        if cache_expired or (self.kv_cache_type == "q8_0" and self.backend_ready_at is not None and
                                             (not self.kv_cache_verified or self.flash_attention_verified is not True)):
                            self.error = ("Q8 cache verification timed out: the backend must confirm q8_0 for both "
                                          "attention K/V caches and enabled Flash Attention. Check backend output.")
                        if verify_speculation and not self.speculation_verified:
                            self.error = (f"{self.draft_type.upper()} speculation verification timed out: "
                                          "the backend must confirm an active speculative decoder in every slot. "
                                          "Target-only fallback is not accepted. " + (self.readiness_error or "Check backend output."))
                        if self.native_cache_requested and not (self.native_cache_mib > 0 and self.kv_cache_verified):
                            self.error = ("Native GPU expert-cache verification timed out: GPU cache allocation and "
                                          "requested KV precision must be confirmed. No uncached fallback was accepted.")
                        if self.strata_active and not self.strata_verified:
                            self.error = "Strata provider verification timed out. No native or target-only fallback was accepted."
                        if self.causal_active:
                            self.error = "Provider verification timed out. No unverified execution fallback was accepted."
                        if self.mmproj is not None and not self.mmproj_verified:
                            self.error = "Vision projector activation was not confirmed. No text-only fallback was accepted."
                        if self.long_context_active and not {"cpu", "kv", "context"} <= self.long_context_markers:
                            self.error = ("Experimental long-context verification timed out: host-RAM attention cache, "
                                          "F16 precision and exact requested slot context must be confirmed.")
                        LOG.error("%s", self.error)
                        return
            time.sleep(0.2)

    def _sample_resources(self, process: subprocess.Popen[str]) -> None:
        try:
            probe = system_probe()
            resources = probe.process(self.strata_backend_pid or process.pid)
            cpu_seconds = resources.pop("cpu_seconds")
            _, available = probe.memory()
            now = time.monotonic()
            with self.lock:
                if self.process is not process:
                    return
                cores = None
                if self.cpu_sample is not None:
                    previous_time, previous_cpu = self.cpu_sample
                    if now > previous_time:
                        cores = max(0.0, (cpu_seconds - previous_cpu) / (now - previous_time))
                self.cpu_sample = now, cpu_seconds
                self.resources = {**resources, "cpu_logical_cores": cores,
                                  "system_available_ram_bytes": available}
                self.resource_error = None
        except FileNotFoundError:
            # The exit monitor handles a process that ended during sampling.
            return
        except (OSError, ValueError, IndexError, KeyError, StopIteration) as exc:
            message = f"Process telemetry unavailable: {exc}"
            with self.lock:
                if self.process is process:
                    if self.resource_error != message:
                        LOG.warning("%s", message)
                    self.resource_error = message
                    self.resources = None

    @staticmethod
    def _terminate(process: subprocess.Popen[str]) -> None:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)

    def stop(self, closing: bool = False) -> None:
        with self.lock:
            self.closed = self.closed or closing
            self.state = "stopping"
            process = self.process
        if process is not None:
            self._terminate(process)
            thread = self.log_thread
            if thread is not None and thread is not threading.current_thread():
                thread.join(timeout=2)
        with self.lock:
            if self.process is process:
                self.process = None
                self.state = "stopped"
                self.error = None
                self.readiness_error = None
                self.model = None
                self.mmproj = None
                self.mmproj_verified = False
                self.long_context_active = False
                self.long_context_markers.clear()
                self.resources = None
                self.resource_error = None
                self.cpu_sample = None
                self.hybrid_markers.clear()
                self.native_cache_requested = False
                self.native_cache_mib = 0.0
                self.native_cache_allocations.clear()
                if self.strata_active or self.causal_active or self.hy4_active:
                    self.executable = self.standard_executable
                self.hy4_active = False
                self.hy4_markers.clear()
                self.strata_active = False
                self.strata_verified = False
                self.strata_cache_mib = 0.0
                self.strata_backend_pid = None
                self.causal_active = False
                self.causal_markers.clear()
                self.causal_warmup_started = False
                self.causal_mappings_verified = False
                self.speculation_verified = False
                self.generation_serial += 1
                self.generation = {}
                self.slot_sample = None
        if closing:
            self.monitor.close()

    def connection(self) -> tuple[http.client.HTTPConnection, str]:
        with self.lock:
            if self.closed or self.state != "ready" or self.process is None or self.process.poll() is not None:
                raise AppError(503, "No model is ready. Load a model and check its status first.")
            return http.client.HTTPConnection("127.0.0.1", self.port, timeout=120), self.key


class AppServer(ThreadingHTTPServer):
    daemon_threads = True
    block_on_close = False

    def __init__(self, address: tuple[str, int], runtime: Runtime, *, update_checks: bool = True,
                 tuning_store: Path | None = None, model_library_dir: str | None = None,
         model_search_roots: list[str] | None = None, access_token: str | None = None):
        self.choices = _tuning.EngineChoices(tuning_store.parent / "engine-choices.json" if tuning_store else None)
        self._gpus: list[dict] | None = None
        self.runtime = runtime
        self.access_token = access_token
        self.operation_lock = threading.RLock()
        self.chat_queue: deque[object] = deque()
        self.closing = threading.Event()
        self.tuner = _tuning.AutoTuner(
            lambda: self.runtime, metadata=model_metadata, compatible=supports_hybrid, layout=moe_layout,
            memory=lambda: system_probe().memory(), hardware=self._tuning_hardware,
            cpu_threads=default_cpu_threads, cpu_count=lambda: len(available_cpus()),
            runtime_error=AppError, maximum=STANDARD_CONTEXT_LIMIT, store=tuning_store,
            choices=self.choices, machine=self._machine)
        archive = Path(sys.argv[0]).resolve() if sys.argv[0].endswith(".pyz") else None
        self.updates = _updates.UpdateManager(__version__, archive, automatic=update_checks)
        self.model_library = _model_library.ModelLibrary(
            model_library_dir, search_roots=model_search_roots,
            metadata=lambda path: model_metadata(path, architecture_only=True),
            registered_provider=lambda path: self.runtime.causal.bound_model(path))
        self.restart_requested = False
        self.stop_requested = False
        super().__init__(address, Handler)

    def shutdown_app(self) -> None:
        self.stop_requested = True
        self.closing.set()
        self.model_library.close()
        self.runtime.stop(closing=True)
        self.tuner.close()
        self.shutdown()

    def install_update(self, staged: Path, receipt: dict) -> None:
        with self.operation_lock:
            if self.tuner.active:
                raise RuntimeError("Auto Tune is running. Cancel it or wait before updating.")
            if not self.runtime.chat_lock.acquire(blocking=False):
                raise RuntimeError("A chat started while downloading. Wait for it to finish and retry the update.")
            if self.runtime.closed or self.runtime.state in ("loading", "stopping"):
                self.runtime.chat_lock.release()
                raise RuntimeError("The model is changing. Wait until it is idle before updating.")
            self.runtime.closed = True
        try:
            self.runtime.stop()
            _updates.install_archive(staged, self.updates.archive, receipt)
            self.restart_requested = True
            with self.updates.lock:
                self.updates.state = "restarting"
            threading.Thread(target=self.shutdown, daemon=True).start()
        except (OSError, ValueError, RuntimeError):
            with self.runtime.lock:
                self.runtime.closed = False
            raise
        finally:
            self.runtime.chat_lock.release()

    def _tuning_hardware(self) -> dict:
        snapshot = self.runtime.monitor.snapshot()
        samples = snapshot["samples"]
        devices = samples[-1]["gpus"] if samples else self._gpu_identity()
        return {"platform": snapshot["platform"],
                "gpus": [{"name": device.get("name"), "vram_total_bytes": device.get("vram_total_bytes")}
                         for device in devices]}

    @property
    def runtime(self) -> Runtime:
        return self._runtime

    @runtime.setter
    def runtime(self, runtime: Runtime) -> None:
        runtime.engine_choices, runtime.machine = self.choices, self._machine
        self._runtime = runtime

    def _gpu_identity(self) -> list[dict]:
        # Probed once directly: the live monitor only starts sampling when a client first asks for it.
        if self._gpus is None:
            try:
                probe = _telemetry.NvidiaProbe()
                try:
                    self._gpus = [{"name": device["name"], "vram_total_bytes": device.get("vram_total_bytes")}
                                  for device in probe.sample()]
                finally:
                    probe.close()
            except OSError as exc:
                LOG.info("No NVIDIA GPU identity for remembered engine choices: %s", exc)
                self._gpus = []
        return self._gpus

    def _machine(self) -> dict | None:
        """Identity of this machine and backend; remembered engine choices apply only while it is unchanged."""
        runtime = self.runtime
        backend = []
        paths = [runtime.standard_executable, runtime.hybrid_executable, runtime.hybrid_cuda_plugin]
        if runtime.standard_executable is not None:
            directory = Path(runtime.standard_executable).resolve().parent
            libraries = {path.resolve() for pattern in
                         ("libllama.so*", "libggml*.so*", "llama.dll", "ggml*.dll",
                          "libllama*.dylib", "libggml*.dylib")
                         for path in directory.glob(pattern)}
            paths.extend(sorted(libraries))
        for path in paths:
            if path is not None:
                try:
                    info = Path(path).stat()
                    backend.append([str(path), info.st_size, info.st_mtime_ns])
                except OSError:
                    backend.append([str(path), None, None])
        identity = {"platform": platform.system(), "gpus": self._gpu_identity(), "logical_cpus": len(available_cpus()),
                "ram_gib": round(system_probe().memory()[0] / 1024 ** 3), "backend": backend,
                "hosted": runtime.hosted_capable}
        if runtime.strata.data is not None:
            identity["strata"] = runtime.strata.identity()
        if runtime.causal.data is not None:
            identity["causal"] = runtime.causal.identity()
        return identity

    def status(self) -> dict:
        with self.operation_lock:
            queued = len(self.chat_queue)
        return {**self.runtime.status(), "chat_queued": queued, "tuning": self.tuner.snapshot()}

    def server_bind(self) -> None:
        TCPServer.server_bind(self)
        # The loopback listener needs no potentially blocking reverse-DNS lookup.
        self.server_name = "localhost"
        self.server_port = self.server_address[1]

    def server_close(self) -> None:
        self.closing.set()
        self.model_library.close()
        self.tuner.close()
        self.runtime.monitor.close()
        super().server_close()


class Handler(BaseHTTPRequestHandler):
    server: AppServer
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: object) -> None:
        LOG.info("%s %s", self.client_address[0], format % args)

    def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
        if self.command == "GET" and str(code) == "200" and urlsplit(self.path).path in (
                "/api/v1/status", "/api/v1/monitor", "/v1/models"):
            LOG.debug('%s "%s" %s %s', self.client_address[0], self.requestline, code, size)
        else:
            super().log_request(code, size)

    def _guard(self) -> None:
        port = self.server.server_address[1]
        destination = self.connection.getsockname()[0]
        destination_host = f"[{destination}]" if ":" in destination else destination
        hosts = {f"{destination_host}:{port}"}
        try:
            if ipaddress.ip_address(destination).is_loopback:
                hosts.add(f"localhost:{port}")
        except ValueError:
            pass
        if self.headers.get("Host") not in hosts:
            raise AppError(403, "The request host does not match the connected address.")
        origin = self.headers.get("Origin")
        if origin is not None and origin not in {f"http://{host}" for host in hosts}:
            raise AppError(403, "Cross-origin requests are not allowed.")
        if self.headers.get("Sec-Fetch-Site") == "cross-site":
            raise AppError(403, "Cross-site requests are not allowed.")
        if self.server.access_token is not None and not self._is_local_client() and not self._authorized():
            raise AppError(401, "Network access requires authentication.")

    def _is_local_client(self) -> bool:
        try:
            peer = ipaddress.ip_address(self.client_address[0])
            destination = ipaddress.ip_address(self.connection.getsockname()[0])
        except ValueError:
            return False
        return peer.is_loopback or (not destination.is_unspecified and peer == destination)

    def _require_local_client(self) -> None:
        if not self._is_local_client():
            raise AppError(403, "Network token settings are available only from this computer.")

    def _authorized(self) -> bool:
        authorization = self.headers.get("Authorization", "")
        scheme, separator, credentials = authorization.partition(" ")
        if not separator:
            return False
        if scheme.lower() == "bearer":
            supplied = credentials
        elif scheme.lower() == "basic":
            try:
                decoded = base64.b64decode(credentials, validate=True).decode("utf-8")
            except (ValueError, UnicodeDecodeError):
                return False
            username, separator, supplied = decoded.partition(":")
            if not separator or username != "synapse":
                return False
        else:
            return False
        return secrets.compare_digest(supplied.encode("utf-8"), self.server.access_token.encode("ascii"))

    def _send(self, status: int, body: bytes, content_type: str,
              extra_headers: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self._headers(content_type)
        for name, value in (extra_headers or {}).items():
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _headers(self, content_type: str) -> None:
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; connect-src 'self'; script-src 'self'; "
                         "style-src 'self'; img-src 'self'; frame-ancestors 'none'; "
                         "base-uri 'none'; form-action 'none'")

    def _json(self, status: int, data: dict, extra_headers: dict[str, str] | None = None) -> None:
        self._send(status, json.dumps(data).encode(), "application/json; charset=utf-8", extra_headers)

    def _body(self) -> dict:
        if self.headers.get("Transfer-Encoding"):
            raise AppError(400, "Chunked request bodies are not supported.")
        if self.headers.get_content_type() != "application/json":
            raise AppError(415, "Content-Type must be application/json.")
        lengths = self.headers.get_all("Content-Length", [])
        if len(lengths) != 1:
            raise AppError(411, "Exactly one Content-Length header is required.")
        try:
            length = int(lengths[0])
        except ValueError as exc:
            raise AppError(400, "Invalid Content-Length.") from exc
        if not 0 < length <= BODY_LIMIT:
            raise AppError(413, "Request body must be between 1 byte and 8 MiB.")
        self.connection.settimeout(15)
        raw = self.rfile.read(length)
        if len(raw) != length:
            raise AppError(400, "Incomplete request body.")
        try:
            value = json.loads(raw)
        except (ValueError, UnicodeDecodeError) as exc:
            raise AppError(400, "Request body must be valid JSON.") from exc
        if not isinstance(value, dict):
            raise AppError(400, "Request body must be a JSON object.")
        return value

    def do_GET(self) -> None:
        self._dispatch("GET")

    def do_POST(self) -> None:
        self._dispatch("POST")

    def _dispatch(self, method: str) -> None:
        try:
            self._guard()
            path = urlsplit(self.path).path
            if method == "GET" and path == "/api/v1/network/access":
                self._require_local_client()
                self._json(200, {"network_access": self.server.access_token is not None,
                                 "token": self.server.access_token})
            elif method == "POST" and path == "/api/v1/network/access/rotate":
                self._require_local_client()
                if self._body():
                    raise AppError(400, "Token rotation accepts an empty JSON object.")
                if self.server.access_token is None:
                    raise AppError(409, "Network access is disabled. Restart with a non-loopback --host first.")
                self.server.access_token = secrets.token_urlsafe(32)
                self._json(200, {"network_access": True, "token": self.server.access_token})
            elif method == "GET" and path == "/api/v1/status":
                self._json(200, self.server.status())
            elif method == "GET" and path == "/api/v1/models/library":
                query = parse_qs(urlsplit(self.path).query, keep_blank_values=True)
                if set(query) - {"directory"} or any(len(values) != 1 for values in query.values()):
                    raise AppError(400, "Provide one model library directory.")
                runtime = self.server.runtime
                saved = runtime.model_settings.settings or {}
                try:
                    listing = self.server.model_library.listing(
                        query.get("directory", [None])[0], recent=[runtime.model, saved.get("model")])
                except ValueError as exc:
                    raise AppError(400, str(exc)) from exc
                self._json(200, listing)
            elif method == "POST" and path == "/api/v1/models/discover":
                data = self._body()
                if set(data) - {"directory"}:
                    raise AppError(400, "Discovery accepts only the model library directory.")
                runtime = self.server.runtime
                saved = runtime.model_settings.settings or {}
                try:
                    self.server.model_library.discover(
                        data.get("directory"), recent=[runtime.model, saved.get("model")], force=True)
                except ValueError as exc:
                    raise AppError(400, str(exc)) from exc
                self._json(202, self.server.model_library.discovery())
            elif method == "POST" and path == "/api/v1/models/download":
                data = self._body()
                if set(data) != {"model", "directory", "confirm"}:
                    raise AppError(400, "Provide model, directory and download confirmation.")
                try:
                    result = self.server.model_library.start(data["model"], data["directory"], data["confirm"])
                except ValueError as exc:
                    raise AppError(400, str(exc)) from exc
                except RuntimeError as exc:
                    raise AppError(409, str(exc)) from exc
                self._json(202, result)
            elif method == "POST" and path == "/api/v1/models/download/cancel":
                if self._body():
                    raise AppError(400, "Cancel download accepts an empty JSON object.")
                self._json(202, self.server.model_library.cancel())
            elif method == "POST" and path == "/api/v1/shutdown":
                if self._body():
                    raise AppError(400, "Shutdown accepts an empty JSON object.")
                self._json(202, {"app_name": "SYNAPSE", "state": "stopping"})
                self.close_connection = True
                threading.Thread(target=self.server.shutdown_app, daemon=True).start()
            elif method == "POST" and path == "/api/v1/tuning/start":
                data = self._body()
                data["model"] = str(readable_gguf(data.get("model"), "Model"))
                if data.get("mmproj") not in (None, ""):
                    projector = readable_gguf(data["mmproj"], "Vision projector")
                    if projector.samefile(data["model"]):
                        raise AppError(400, "The vision projector must be a separate GGUF file.")
                    data["mmproj"] = str(projector)
                elif "mmproj" in data:
                    data["mmproj"] = None
                try:
                    with self.server.operation_lock:
                        if self.server.chat_queue:
                            raise AppError(409, "Wait for queued chat requests to finish before starting Auto Tune.")
                        self.server.tuner.start(data)
                except ValueError as exc:
                    raise AppError(400, str(exc)) from exc
                except RuntimeError as exc:
                    raise AppError(409, str(exc)) from exc
                self._json(202, self.server.status())
            elif method == "POST" and path == "/api/v1/tuning/cancel":
                if self._body():
                    raise AppError(400, "Cancel tuning accepts an empty JSON object.")
                self.server.tuner.cancel()
                self._json(202, self.server.status())
            elif method == "GET" and path == "/api/v1/update":
                self.server.updates.check()
                self._json(200, self.server.updates.snapshot())
            elif method == "POST" and path == "/api/v1/update/check":
                self._body()
                self.server.updates.check(force=True)
                self._json(202, self.server.updates.snapshot())
            elif method == "POST" and path == "/api/v1/update/apply":
                data = self._body()
                if (self.server.runtime.chat_lock.locked() or self.server.chat_queue or
                        self.server.runtime.state in ("loading", "stopping")):
                    raise AppError(409, "Wait until the model is idle before updating.")
                try:
                    self.server.updates.apply(data.get("version"), self.server.install_update)
                except ValueError as exc:
                    raise AppError(400, str(exc)) from exc
                self._json(202, self.server.updates.snapshot())
            elif method == "GET" and path == "/api/v1/monitor":
                query = parse_qs(urlsplit(self.path).query, keep_blank_values=True)
                values = query.get("after", ["0"])
                if set(query) - {"after"} or len(values) != 1 or not values[0].isascii() or not values[0].isdigit():
                    raise AppError(400, "Use a single nonnegative integer monitor cursor.")
                if len(values[0]) > 16:
                    raise AppError(400, "Monitor cursor is too large.")
                self._json(200, self.server.runtime.monitor.snapshot(int(values[0])))
            elif method == "POST" and path == "/api/v1/model/load":
                data = self._body()
                with self.server.operation_lock:
                    if self.server.tuner.active:
                        raise AppError(409, "Auto Tune owns the model. Cancel it or wait before loading another model.")
                    self.server.runtime.load(data)
                self._json(202, self.server.status())
            elif method == "POST" and path == "/api/v1/models/browse":
                data = self._body()
                if set(data) - {"path"}:
                    raise AppError(400, "Model browsing accepts only a local folder path.")
                self._json(200, browse_models(data.get("path")))
            elif method == "POST" and path == "/api/v1/model/precheck":
                self._json(200, self.server.runtime.precheck(self._body()))
            elif method == "POST" and path == "/api/v1/model/unload":
                self._body()
                with self.server.operation_lock:
                    if self.server.tuner.active:
                        raise AppError(409, "Cancel Auto Tune to stop its trial and restore the previous model.")
                    self.server.runtime.stop()
                self._json(200, self.server.status())
            elif path == "/v1/models" and method == "GET":
                self._proxy(method, path, None)
            elif path == "/v1/chat/completions" and method == "POST":
                data = self._body()
                messages = data.get("messages")
                if not isinstance(messages, list) or not messages:
                    raise AppError(400, "messages must be a non-empty array.")
                if "stream" in data and not isinstance(data["stream"], bool):
                    raise AppError(400, "stream must be a boolean.")
                self._proxy(method, path, data)
            elif method == "GET" and path in ("/", "/app.js", "/chat-stream.mjs", "/chat-input.mjs", "/model-controls.mjs", "/theme.js", "/monitor.mjs", "/navigation.mjs", "/updates.mjs",
                                             "/style.css", "/icon.svg"):
                name, mime = {
                    "/": ("index.html", "text/html; charset=utf-8"),
                    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
                    "/chat-stream.mjs": ("chat-stream.mjs", "text/javascript; charset=utf-8"),
                    "/chat-input.mjs": ("chat-input.mjs", "text/javascript; charset=utf-8"),
                    "/model-controls.mjs": ("model-controls.mjs", "text/javascript; charset=utf-8"),
                    "/theme.js": ("theme.js", "text/javascript; charset=utf-8"),
                    "/monitor.mjs": ("monitor.mjs", "text/javascript; charset=utf-8"),
                    "/navigation.mjs": ("navigation.mjs", "text/javascript; charset=utf-8"),
                    "/updates.mjs": ("updates.mjs", "text/javascript; charset=utf-8"),
                    "/icon.svg": ("icon.svg", "image/svg+xml"),
                    "/style.css": ("style.css", "text/css; charset=utf-8"),
                }[path]
                self._send(200, files(APP_PACKAGE).joinpath("web", name).read_bytes(), mime)
            else:
                raise AppError(404, "Endpoint not found.")
        except AppError as exc:
            self.close_connection = True
            headers = {"WWW-Authenticate": 'Basic realm="SYNAPSE", charset="UTF-8"'} if exc.status == 401 else None
            self._json(exc.status, {"error": {"message": str(exc), "type": "vrambridge_error"}}, headers)
        except (BrokenPipeError, ConnectionResetError):
            LOG.info("Local client disconnected.")
        except (OSError, http.client.HTTPException) as exc:
            LOG.error("Request failed: %s", exc)
            self.close_connection = True
            self._json(502, {"error": {"message": f"Local service request failed: {exc}",
                                     "type": "vrambridge_error"}})

    def _admit_chat(self, runtime: Runtime, disconnected: threading.Event) -> bool:
        ticket = object()
        deadline = time.monotonic() + CHAT_QUEUE_TIMEOUT
        with self.server.operation_lock:
            if self.server.tuner.active:
                raise AppError(409, "Auto Tune owns the model. Cancel it or wait before sending chat requests.")
            with runtime.lock:
                process = runtime.process
                if self.server.closing.is_set() or runtime.closed or runtime.state != "ready" or process is None:
                    raise AppError(503, "No model is ready. Load a model and check its status first.")
            if disconnected.is_set():
                return False
            if not self.server.chat_queue and runtime.chat_lock.acquire(blocking=False):
                return True
            if len(self.server.chat_queue) >= MAX_QUEUED_CHATS:
                raise AppError(429, "The chat queue is full. Wait for current requests to finish before retrying.")
            self.server.chat_queue.append(ticket)
            LOG.info("Chat request queued (%s waiting).", len(self.server.chat_queue))
        try:
            while not disconnected.is_set():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise AppError(503, "Timed out waiting for the current chat. Stop it or retry when the model is idle.")
                with self.server.operation_lock:
                    with runtime.lock:
                        if (self.server.closing.is_set() or runtime.closed or self.server.runtime is not runtime or
                                runtime.process is not process or runtime.state != "ready"):
                            raise AppError(503, "The model changed while this chat was queued. Check its status and retry.")
                    if self.server.tuner.active:
                        raise AppError(409, "Auto Tune owns the model. Cancel it or wait before sending chat requests.")
                    if self.server.chat_queue[0] is ticket and runtime.chat_lock.acquire(blocking=False):
                        return True
                disconnected.wait(min(0.1, remaining))
            LOG.info("Queued chat cancelled by local client.")
            return False
        finally:
            with self.server.operation_lock:
                self.server.chat_queue.remove(ticket)

    def _proxy(self, method: str, path: str, data: dict | None) -> None:
        runtime = self.server.runtime
        chat = path == "/v1/chat/completions"
        connection: http.client.HTTPConnection | None = None
        upstream_socket: socket.socket | None = None
        admitted = False
        streaming_started = False
        finished = threading.Event()
        disconnected = threading.Event()
        serial = None
        event_lines: list[bytes] = []
        event_bytes = 0

        def watch_client() -> None:
            while not finished.wait(0.1):
                try:
                    readable, _, _ = select.select([self.connection], [], [], 0)
                    if not readable or self.connection.recv(1, socket.MSG_PEEK):
                        continue
                except OSError as exc:
                    if finished.is_set():
                        return
                    LOG.debug("Local client connection lost: %s", exc)
                disconnected.set()
                if upstream_socket is not None:
                    try:
                        upstream_socket.shutdown(socket.SHUT_RDWR)
                    except OSError as exc:
                        LOG.debug("Upstream connection already closed during client cancellation: %s", exc)
                return

        def observe(payload: bytes) -> None:
            if serial is None or not payload or payload.strip() == b"[DONE]":
                return
            try:
                runtime.observe_generation(serial, json.loads(payload))
            except (ValueError, UnicodeDecodeError) as exc:
                LOG.warning("Backend telemetry event unavailable: %s", exc)
        try:
            if chat:
                threading.Thread(target=watch_client, daemon=True).start()
                if not self._admit_chat(runtime, disconnected):
                    return
                admitted = True
                serial = runtime.begin_generation()
            connection, key = runtime.connection()
            connection.connect()
            upstream_socket = connection.sock
            if disconnected.is_set():
                LOG.info("Chat cancelled before forwarding to the backend.")
                return
            if data is not None:
                data["model"] = "local-model"
            connection.request(method, path, body=json.dumps(data) if data is not None else None,
                               headers={"Content-Type": "application/json",
                                        "Authorization": f"Bearer {key}"})
            if chat:
                # Windows socket shutdown may not wake another thread's blocking header read.
                header_deadline = time.monotonic() + connection.timeout
                while not disconnected.is_set():
                    remaining = header_deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("Backend response headers timed out.")
                    readable, _, _ = select.select([upstream_socket], [], [], min(0.1, remaining))
                    if readable:
                        break
                if disconnected.is_set():
                    LOG.info("Chat cancelled before backend response headers.")
                    return
            response = connection.getresponse()
            streaming = data is not None and data.get("stream") is True and response.status == 200
            if not streaming:
                body = response.read(RESPONSE_LIMIT + 1)
                if len(body) > RESPONSE_LIMIT:
                    raise AppError(502, "Backend response exceeded the 8 MiB limit.")
                if chat and response.status == 200:
                    observe(body)
                self._send(response.status, body, "application/json; charset=utf-8")
                return
            self.send_response(200)
            self._headers("text/event-stream; charset=utf-8")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            streaming_started = True
            while True:
                line = response.readline(1024 * 1024)
                if not line:
                    break
                if line.startswith(b"data:"):
                    event_bytes += len(line)
                    if event_bytes <= 1024 * 1024:
                        event_lines.append(line[5:].strip())
                elif not line.strip():
                    if event_bytes <= 1024 * 1024:
                        observe(b"\n".join(event_lines))
                    else:
                        LOG.warning("Backend telemetry event exceeded the 1 MiB capture limit.")
                    event_lines, event_bytes = [], 0
                self.wfile.write(line)
                self.wfile.flush()
            if not disconnected.is_set():
                LOG.info("Chat stream completed.")
        except (OSError, http.client.HTTPException) as exc:
            if disconnected.is_set():
                LOG.info("Chat cancelled by local client.")
                return
            if not streaming_started:
                raise
            LOG.error("Chat stream interrupted: %s", exc)
            if not isinstance(exc, (BrokenPipeError, ConnectionResetError)):
                event = json.dumps({"error": {"message": "Backend stream interrupted. Check model status."}})
                self.wfile.write(f"data: {event}\n\ndata: [DONE]\n\n".encode())
                self.wfile.flush()
        finally:
            finished.set()
            if connection is not None:
                connection.close()
            if admitted:
                if serial is not None:
                    runtime.end_generation(serial)
                runtime.chat_lock.release()


def stop_server(port: int) -> None:
    def request(method: str, path: str, data: dict | None = None, *, timeout: float = 5) -> dict:
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
        try:
            connection.request(method, path, json.dumps(data) if data is not None else None,
                               {"Content-Type": "application/json"})
            response = connection.getresponse()
            body = response.read(RESPONSE_LIMIT + 1)
            if len(body) > RESPONSE_LIMIT:
                raise ValueError("The local server response exceeds 8 MiB.")
            if response.status not in (200, 202):
                raise RuntimeError(f"Local server {path} returned HTTP {response.status}: "
                                   f"{body[:300].decode(errors='replace')}")
            result = json.loads(body)
            if not isinstance(result, dict):
                raise ValueError("The local server did not return a JSON object.")
            return result
        finally:
            connection.close()

    identity = request("GET", "/api/v1/status")
    if identity.get("app_name") != "SYNAPSE" or identity.get("api_version") != 1:
        raise ValueError(f"Port {port} is not a supported SYNAPSE app; no shutdown was requested.")
    result = request("POST", "/api/v1/shutdown", {})
    if result.get("app_name") != "SYNAPSE" or result.get("state") != "stopping":
        raise ValueError("The app did not acknowledge the shutdown request.")
    deadline = time.monotonic() + 30
    while (remaining := deadline - time.monotonic()) > 0:
        try:
            request("GET", "/api/v1/status", timeout=min(5, remaining))
        except ConnectionRefusedError:
            return
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, TimeoutError,
                http.client.BadStatusLine, http.client.IncompleteRead, json.JSONDecodeError) as exc:
            LOG.debug("Local response interrupted while waiting for shutdown: %s", exc)
        time.sleep(min(0.1, max(0, deadline - time.monotonic())))
    raise RuntimeError("The app acknowledged shutdown but did not close its listener within 30 seconds.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", action="version", version=f"SYNAPSE {__version__}")
    parser.add_argument("--llama-server", default=os.environ.get("LLAMA_SERVER", "llama-server"),
                        help="llama-server executable or path (also LLAMA_SERVER)")
    parser.add_argument("--hy4-llama-server", type=Path,
                        help="optional separate Linux/CUDA llama-server for Hy4 Flash GGUF models only")
    parser.add_argument("--backend-kind", choices=("llama.cpp", "ik_llama.cpp"), default="llama.cpp",
                        help="explicit backend flag adapter; ik_llama.cpp is experimental")
    parser.add_argument("--experimental-speculation", action="store_true",
                        help="allow opt-in DFlash or native MTP drafts; Hybrid supports MTP only, with a compatible patched backend")
    parser.add_argument("--experimental-hybrid-plan",
                        help="require experimental routed-MoE execution with a model-specific plan file, or auto for causal cold start")
    parser.add_argument("--hybrid-cuda-plugin", type=Path,
                        help="matching pinned CUDA shared-library file; required with --experimental-hybrid-plan")
    parser.add_argument("--execution-mode", choices=("auto", "standard", "hybrid"), default="auto",
                        help="default model selection policy; auto uses an installed hybrid profile only for matching models")
    parser.add_argument("--hybrid-profile", type=Path,
                        help="optional Linux/CUDA experimental installation JSON; legacy VRAMBridge profiles are supported")
    parser.add_argument("--port", type=int, default=8080, help="local app port; 0 chooses a free port")
    parser.add_argument("--host", default="127.0.0.1",
                        help="IPv4 bind address; non-loopback addresses require an access token")
    parser.add_argument("--stop", action="store_true",
                        help="gracefully stop the local SYNAPSE app and its owned model backend on --port")
    parser.add_argument("--configure-pi", action="store_true",
                        help="explicitly refresh Pi provider limits from the model loaded on --port")
    parser.add_argument("--check-pi", action="store_true",
                        help="check the configured Pi provider against the running model")
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser")
    parser.add_argument("--no-update-check", action="store_true", help="disable automatic GitHub release checks")
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")
    try:
        bind_address = ipaddress.ip_address(args.host)
    except ValueError:
        parser.error("--host must be an IPv4 address")
    if bind_address.version != 4:
        parser.error("--host must be an IPv4 address")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if args.check_pi:
        if args.stop or args.configure_pi:
            parser.error("--check-pi cannot be combined with --stop or --configure-pi.")
        from synapse_app.pi_setup import check_pi
        try:
            check_pi()
        except (OSError, ValueError, http.client.HTTPException) as error:
            parser.exit(1, f"Cannot start Synapse Pi: {error}\n")
        return
    if args.configure_pi:
        if args.stop or args.port == 0:
            parser.error("--configure-pi requires the running app's port and cannot be combined with --stop.")
        from synapse_app.pi_setup import configure_pi, loaded_context
        try:
            context = loaded_context(args.port)
            directory = configure_pi(context=context, port=args.port, refresh=True)
        except (OSError, ValueError, http.client.HTTPException) as error:
            parser.exit(1, f"Cannot configure Pi: {error}\n")
        print(f"Pi configured in {directory} for the actual {context}-token context. Reload Pi and select Synapse Local.")
        return
    if args.stop:
        if args.port == 0:
            parser.error("--stop requires the app's listening port, not --port 0.")
        try:
            stop_server(args.port)
        except (OSError, ValueError, RuntimeError, http.client.HTTPException) as exc:
            parser.exit(1, f"Cannot stop SYNAPSE on port {args.port}: {exc}\n")
        print(f"Stopped SYNAPSE on port {args.port}, including its owned model backend.")
        return
    try:
        profile = {}
        explicit = args.experimental_hybrid_plan is not None or args.hybrid_cuda_plugin is not None
        if explicit:
            profile = {"hybrid_plan": args.experimental_hybrid_plan, "hybrid_cuda_plugin": args.hybrid_cuda_plugin}
        elif args.execution_mode != "standard":
            config = user_config_dir()
            legacy = Path.home() / ".local/share/vrambridge/hybrid-profile.json"
            path = args.hybrid_profile or config / "hybrid-profile.json"
            if not path.exists() and args.hybrid_profile is None and sys.platform == "linux" and legacy.exists():
                path = legacy
            if args.hybrid_profile is not None or path.exists():
                profile = read_hybrid_profile(path)
        if profile and sys.platform != "linux":
            raise ValueError("The experimental hybrid engine is Linux/CUDA-only in this release. Use --execution-mode standard.")
        mode = "hybrid" if explicit and args.execution_mode == "auto" else args.execution_mode
        runtime = Runtime(args.llama_server, backend_kind=args.backend_kind,
                          hy4_executable=args.hy4_llama_server,
                          enable_speculation=args.experimental_speculation,
                          execution_mode=mode, settings_store=user_config_dir() / "model-settings.json",
                          strata_profile=user_config_dir() / "strata-profile.json",
                          causal_profile=user_config_dir() / "causal-profile.json",
                          default_context=_settings.read_context_policy(user_config_dir() / "context-policy.json"), **profile)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if runtime.hybrid_plan is not None:
        LOG.warning("%s", HYBRID_WARNING)
    try:
        library_file = user_config_dir() / "model-library.json"
        library_dir = None
        search_roots = []
        if library_file.exists():
            if library_file.stat().st_size > 4096:
                raise ValueError("Model library configuration exceeds 4 KiB.")
            library_config = json.loads(library_file.read_text())
            library_dir = library_config.get("directory") if isinstance(library_config, dict) else None
            if not isinstance(library_dir, str) or not Path(library_dir).expanduser().is_absolute():
                raise ValueError("Model library directory must be an absolute path.")
            search_roots = library_config.get("search_roots", [])
            if (not isinstance(search_roots, list) or len(search_roots) > 16 or
                    any(not isinstance(root, str) or not Path(root).expanduser().is_absolute()
                        for root in search_roots)):
                raise ValueError("Model search roots must be a list of absolute paths.")
        access_token = None if bind_address.is_loopback else secrets.token_urlsafe(32)
        server = AppServer((str(bind_address), args.port), runtime, update_checks=not args.no_update_check,
                           tuning_store=user_config_dir() / "tuning.json", model_library_dir=library_dir,
                           model_search_roots=search_roots, access_token=access_token)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Cannot start local app: {exc}\n")
    url_host = "127.0.0.1" if args.host == "0.0.0.0" else args.host
    url = f"http://{url_host}:{server.server_address[1]}"

    def shutdown(signum: int, frame: object) -> None:
        threading.Thread(target=server.shutdown_app, daemon=True).start()

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, shutdown)
    print(f"SYNAPSE: {url}", flush=True)
    if access_token is not None:
        print(f"Listening on {args.host}:{server.server_address[1]} with network authentication enabled.", flush=True)
        print(f"Network access token (valid until shutdown): {access_token}", flush=True)
    if not runtime.executable:
        LOG.warning("llama-server not found. The UI will show backend setup instructions.")
    if not args.no_browser and not webbrowser.open(url):
        LOG.warning("Could not open a browser. Open %s manually.", url)
    try:
        server.serve_forever(poll_interval=0.2)
    finally:
        runtime.stop(closing=True)
        server.server_close()
    if server.restart_requested and not server.stop_requested:
        os.execv(sys.executable, [sys.executable, *sys.argv, "--host", str(bind_address),
                                 "--port", str(server.server_address[1]), "--no-browser"])


if __name__ == "__main__":
    main()
