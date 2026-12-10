# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# GPU Optimizer

"""Local performance decisions only; callers still validate current operands."""

import functools
import hashlib
import importlib.metadata
import inspect
import json
import logging
import math
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path

import torch

if __package__:
    from .fusion.kernels import _fatal_cuda_error
else:
    from fusion.kernels import _fatal_cuda_error

log = logging.getLogger("GPUOptimizer")
_SCHEMA = 1
_MAX_ENTRIES = 2048
# Retry native winners periodically; timing can change under load.
_NATIVE_TTL_NS = 7 * 24 * 60 * 60 * 10**9
_MISSING = object()


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _stable(value):
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if isinstance(value, torch.dtype):
        return ["dtype", str(value)]
    if isinstance(value, torch.device):
        return ["device", str(value)]
    if isinstance(value, type):
        return ["type", value.__module__, value.__qualname__]
    if type(value) in (tuple, list, torch.Size):
        return ["sequence", [_stable(v) for v in value]]
    if type(value) in (set, frozenset):
        return ["set", sorted((_stable(v) for v in value), key=lambda v: json.dumps(v, sort_keys=True))]
    raise TypeError("unsupported cache metadata")


def function_id(fn):
    # Stable callable identity across processes.
    try:
        raw = inspect.unwrap(fn)
        return (raw.__module__, raw.__qualname__, hashlib.sha256(inspect.getsource(raw).encode()).hexdigest())
    except (AttributeError, OSError, TypeError, ValueError):
        return None


@functools.lru_cache(maxsize=1)
def _driver_version():
    try:
        import pynvml
        pynvml.nvmlInit()
        try:
            version = pynvml.nvmlSystemGetDriverVersion()
            return version.decode() if isinstance(version, bytes) else str(version)
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        pass
    # Fallback when NVML is unavailable.
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                capture_output=True, text=True, timeout=2, check=True,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        versions = sorted(set(line.strip() for line in result.stdout.splitlines() if line.strip()))
        return ",".join(versions) if versions else None
    except (OSError, subprocess.SubprocessError):
        return None


def _version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _source_id(path):
    source = Path(path)
    data = source.read_bytes()
    if source.suffix == ".py":
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def _comfy_revision(path):
    root = next((p.parent for p in Path(path).resolve().parents if p.name == "comfy"), None)
    if root is None:
        return None
    git = root / ".git"
    if git.is_file():
        pointer = git.read_text(encoding="utf-8").strip()
        if pointer.startswith("gitdir: "):
            git = (root / pointer[8:]).resolve()
    head = git / "HEAD"
    if head.is_file():
        value = head.read_text(encoding="utf-8").strip()
        if not value.startswith("ref: "):
            return value
        ref = value[5:]
        ref_path = git / ref
        if ref_path.is_file():
            return ref_path.read_text(encoding="utf-8").strip()
        common = git / "commondir"
        if common.is_file():
            git = (git / common.read_text(encoding="utf-8").strip()).resolve()
            ref_path = git / ref
            if ref_path.is_file():
                return ref_path.read_text(encoding="utf-8").strip()
        packed = git / "packed-refs"
        if packed.is_file():
            for line in packed.read_text(encoding="utf-8").splitlines():
                if line.endswith(" " + ref):
                    return line.split(" ", 1)[0]
    version_file = root / "comfyui_version.py"
    return _source_id(version_file) if version_file.is_file() else None


@functools.lru_cache(maxsize=16)
def _environment(device, namespace):
    # CUDA hardware cache only.
    if device.type != "cuda" or torch.version.hip is not None or not torch.cuda.is_initialized():
        return None
    try:
        props = torch.cuda.get_device_properties(device)
        driver = _driver_version()
        if not driver:
            return None
        root = Path(__file__).resolve().parent
        source_names = ("autotune_cache.py", "quantized_gemm.py", "gpu_compute.py",
                        "fusion/h3.py", "fusion/kernels.py", "fusion/__init__.py")
        sources = [(name, _source_id(root / name)) for name in source_names]
        # Hash upstream sources as well as package versions.
        required = {"gemm": ("comfy.ops", "comfy.model_prefetch", "comfy_kitchen"),
                    "h3": ("comfy.ldm.minimax.model", "comfy.model_prefetch"),
                    "attention": ("comfy.ldm.modules.attention",)}[namespace]
        upstream = []
        comfy_revision = None
        comfy_version = None
        for name in required:
            module = sys.modules.get(name)
            path = getattr(module, "__file__", None)
            if not path:
                return None
            upstream.append((name, _source_id(path)))
            if name.startswith("comfy.") and comfy_revision is None:
                comfy_revision = _comfy_revision(path)
                comfy_root = next((p.parent for p in Path(path).resolve().parents if p.name == "comfy"), None)
                if comfy_root is not None:
                    version_file = comfy_root / "comfyui_version.py"
                    if version_file.is_file():
                        comfy_version = _source_id(version_file)
        packages = [(name, _version(name)) for name in
                    ("torch", "triton", "triton-windows", "comfy-kitchen", "flash-attn",
                     "sageattention", "xformers", "nvidia-cublas-cu12", "nvidia-cublas-cu13")]
        # Include registry/layout sources before lazy imports.
        if namespace == "gemm":
            kitchen = Path(sys.modules["comfy_kitchen"].__file__).resolve().parent
            for name in ("comfy_kitchen.registry", "comfy_kitchen.tensor.fp8",
                         "comfy_kitchen.tensor.mxfp8", "comfy_kitchen.tensor.nvfp4"):
                relative = Path(*name.split(".")[1:])
                loaded = getattr(sys.modules.get(name), "__file__", None)
                path = next((p for p in (kitchen / relative.with_suffix(".py"),
                                          kitchen / relative / "__init__.py") if p.is_file()), None)
                if loaded and (path is None or Path(loaded).resolve() != path.resolve()):
                    # Reject shadowed modules.
                    return None
                if path is not None:
                    upstream.append((name, _source_id(path)))
        return _digest([_SCHEMA, namespace, sys.platform, sys.version_info[:3],
                        props.name, props.major, props.minor, props.total_memory,
                        props.multi_processor_count, str(getattr(props, "uuid", "")),
                        str(torch.__version__), torch.version.cuda, driver,
                        comfy_version, comfy_revision, packages, sources, upstream])
    except Exception as error:
        if _fatal_cuda_error(error):
            raise
        log.debug("[GPU Optimizer] Autotune fingerprint unavailable: %s", error)
        return None


def _cache_path():
    if os.name == "nt":
        root = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        root = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return root / "solricks" / "gpu-optimizer" / "cache" / "autotune-v1.sqlite3"


class PlanCache:
    """Store opaque keys and candidate IDs, never executable objects or tensors."""

    def __init__(self, device, namespace, path=None):
        self.device = device
        self.namespace = namespace
        self.path = Path(path) if path is not None else None
        self.hits = self.saved = 0
        self._fingerprint = _MISSING
        self._unavailable = False
        self._busy = False
        self._rows = None

    def begin_session(self):
        # Refresh the disk snapshot per sampler session.
        self._busy = False
        self._rows = None

    def _key(self, metadata):
        if not self.available():
            return None
        try:
            return _digest([self._fingerprint, _stable(metadata)])
        except (TypeError, ValueError, OverflowError):
            return None

    def _connect(self):
        if self.path is None:
            self.path = _cache_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path, timeout=0.1)
        try:
            conn.execute("CREATE TABLE IF NOT EXISTS plans (key TEXT PRIMARY KEY, candidate TEXT NOT NULL, stamp INTEGER NOT NULL)")
        except BaseException:
            conn.close()
            raise
        return conn

    def _failed(self, error):
        if isinstance(error, sqlite3.OperationalError):
            code = getattr(error, "sqlite_errorcode", None)
            if code is not None:
                busy = code & 0xFF in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
            else:
                busy = str(error).lower().startswith(("database is locked", "database is busy",
                                                     "database table is locked", "database schema is locked"))
            if busy:
                self._busy = True
                log.debug("[GPU Optimizer] Autotune disk cache busy; retry next session: %s", error)
                return
        self._unavailable = True
        log.debug("[GPU Optimizer] Autotune disk cache unavailable: %s", error)

    def available(self):
        if self._unavailable or self._busy:
            return False
        if self._fingerprint is _MISSING:
            self._fingerprint = _environment(self.device, self.namespace)
        return self._fingerprint is not None

    def has_file(self):
        try:
            return (self.path or _cache_path()).is_file()
        except OSError as error:
            self._failed(error)
            return False

    def lookup(self, metadata, candidates):
        key = self._key(metadata)
        if key is None:
            return None
        try:
            if self._rows is None:
                path = self.path or _cache_path()
                if not path.is_file():
                    self._rows = {}
                else:
                    conn = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=0.1)
                    try:
                        self._rows = {k: (candidate, stamp) for k, candidate, stamp in conn.execute(
                            "SELECT key, candidate, stamp FROM plans ORDER BY stamp DESC LIMIT ?", (_MAX_ENTRIES,))}
                    finally:
                        conn.close()
            row = self._rows.get(key)
            if row:
                for candidate in candidates:
                    if row[0] == _digest(_stable(candidate)):
                        if candidate == "native" and not 0 <= time.time_ns() - row[1] < _NATIVE_TTL_NS:
                            return None
                        return candidate
            log.debug("[GPU Optimizer] Autotune %s miss: env=%s key=%s (%s)",
                      self.namespace, self._fingerprint[:12], key[:12], "candidate/TTL" if row else "layout")
        except (OSError, sqlite3.Error, TypeError, ValueError) as error:
            self._failed(error)
        return None

    def record(self, metadata, candidate):
        key = self._key(metadata)
        if key is None or candidate is None:
            return
        try:
            value = _digest(_stable(candidate))
            stamp = time.time_ns()
            conn = self._connect()
            try:
                with conn:
                    conn.execute("INSERT OR REPLACE INTO plans VALUES (?, ?, ?)", (key, value, stamp))
                    conn.execute("DELETE FROM plans WHERE key IN (SELECT key FROM plans ORDER BY stamp DESC LIMIT -1 OFFSET ?)", (_MAX_ENTRIES,))
            finally:
                conn.close()
            if self._rows is not None:
                self._rows[key] = (value, stamp)
                if len(self._rows) > _MAX_ENTRIES:
                    self._rows.pop(min(self._rows, key=lambda k: self._rows[k][1]))
            self.saved += 1
            log.debug("[GPU Optimizer] Autotune %s saved: env=%s key=%s candidate=%s",
                      self.namespace, self._fingerprint[:12], key[:12], candidate)
        except (OSError, sqlite3.Error, TypeError, ValueError, OverflowError) as error:
            self._failed(error)

    def accepted(self):
        self.hits += 1

    def discard(self, metadata):
        key = self._key(metadata)
        if key is None:
            return
        try:
            conn = self._connect()
            try:
                with conn:
                    conn.execute("DELETE FROM plans WHERE key=?", (key,))
            finally:
                conn.close()
            if self._rows is not None:
                self._rows.pop(key, None)
        except (OSError, sqlite3.Error) as error:
            self._failed(error)
