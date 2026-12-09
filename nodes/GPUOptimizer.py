# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# GPU Optimizer

from __future__ import annotations

import inspect
import importlib
import logging
import math
import os
import threading
import time
import uuid
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable, Iterator, NamedTuple, TypeVar

import torch

if __package__:
    from .fusion import _FUSION_MARK, _fusion_setup, _fusion_scope, _PointwiseFusion, _owned_fusion, _source_matches, _source_tree, _transformer
    from .fusion.kernels import _candidate_error, _capturing, _compiling, _fatal_cuda_error, _installed
else:
    from fusion import _FUSION_MARK, _fusion_setup, _fusion_scope, _PointwiseFusion, _owned_fusion, _source_matches, _source_tree, _transformer
    from fusion.kernels import _candidate_error, _capturing, _compiling, _fatal_cuda_error, _installed


__version__ = "0.5.0"
log = logging.getLogger("GPUOptimizer")
_TAG = "solricks.gpu_optimizer"
_OVERRIDE = "optimized_attention_override"
_COMPILE = "torch.compile"
_COMPILE_OPTIONS = "torch_compile_kwargs"
_COMPILE_OWNER = _TAG + ".compiler"
_MIB = 1024 ** 2
_POWER_TEMP_LIMIT = 82
_NVML_JOIN_TIMEOUT = 1.0
_T = TypeVar("_T")

# Attention probes: memory budget, cache size and timing threshold.
_MAX_PROBE_BYTES = 96 * _MIB
_MIN_PROBE_FREE = 768 * _MIB
_MAX_ATTENTION_PROBES = 4
_MAX_ATTENTION_CACHE = 128
_PROBE_SPEED_RATIO = 0.90
_OOM_RETRY_SECONDS = 5.0

_KERNELS = {
    "Adaptive dense": ("pytorch", "flash"),
    "Preserve": (),
    "PyTorch SDPA": ("pytorch",),
    "FlashAttention": ("flash",),
    "SageAttention (INT8)": ("sage",),
}
_ATTENTION = tuple(_KERNELS)
_COMPILERS = ("Off", "Inductor blocks", "Inductor model")
_PREVIEWS = ("Disabled", "Every 4 steps", "Every 2 steps", "Keep")
_DENSE = {"attention_basic", "attention_pytorch", "attention_flash",
          "attention_split", "attention_sub_quad", "attention_xformers"}
_EXPLICIT = _DENSE | {"attention_sage", "attention3_sage"}
_TOLERANCE = {torch.float16: (0.002, 0.005, 0.0015),
              torch.bfloat16: (0.008, 0.02, 0.005)}
_BLOCKS = ("transformer_blocks", "single_transformer_blocks", "double_blocks",
           "single_blocks", "blocks", "layers", "video_blocks", "audio_blocks")


def _device(model: Any) -> torch.device | None:
    device = torch.device(model.load_device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    return device if device.index is not None else torch.device("cuda", torch.cuda.current_device())


def _is_hip() -> bool:
    return bool(getattr(torch.version, "hip", None))


def _multi_gpu(model: Any) -> bool:
    get = getattr(model, "get_additional_models_with_key", None)
    return bool(callable(get) and get("multigpu"))


def _native_function(fn: Callable[..., Any]) -> Callable[..., Any]:
    return getattr(fn, "__wrapped__", fn)


def _same_function(a: Callable[..., Any], b: Callable[..., Any]) -> bool:
    return _native_function(a) is _native_function(b)


def _info(device: torch.device) -> str:
    packages = [label for module, label in (("triton", "Triton"),
                ("flash_attn", "FlashAttention"), ("sageattention", "SageAttention"))
                if _installed(module)]
    if _is_hip():
        props = torch.cuda.get_device_properties(device)
        arch = getattr(props, "gcnArchName", None) or "ROCm"
        runtime = f"HIP {torch.version.hip}"
    else:
        major, minor = torch.cuda.get_device_capability(device)
        arch = f"SM{major}{minor}"
        runtime = f"CUDA {torch.version.cuda}"
    return (f"{torch.cuda.get_device_name(device)} ({arch}), "
            f"{runtime}, Torch {torch.__version__}; "
            f"packages: {', '.join(packages) or 'none'}")


def _nvml_uuid(value: Any) -> str | None:
    if isinstance(value, (bytes, bytearray, memoryview)):
        value = bytes(value)
        if len(value) == 16:
            return "GPU-" + str(uuid.UUID(bytes=value))
        value = value.decode("ascii")
    if value is None:
        return None
    text = str(value).strip()
    if text.startswith("MIG-"):
        return None
    return "GPU-" + str(uuid.UUID(text.removeprefix("GPU-")))


class _Settings(NamedTuple):
    mode: str
    preview: str
    telemetry: bool
    precise_timing: bool


_PREVIEW_SOURCE = _source_tree("""
def callback(step, x0, x, total_steps):
    if x0_output_dict is not None:
        x0_output_dict["x0"] = x0
    preview_bytes = None
    if previewer:
        if x0.is_nested:
            x0 = x0.tensors[0]
        preview_bytes = previewer.decode_latent_to_preview_image(preview_format, x0)
    pbar.update_absolute(step + 1, total_steps, preview_bytes)
""")


def _preview_callback(callback: Any, policy: str) -> Any:
    if policy == "Keep" or not callable(callback):
        return callback
    if (getattr(callback, "__module__", None), getattr(callback, "__qualname__", None)) != (
            "latent_preview", "prepare_callback.<locals>.callback"):
        return callback
    if not _source_matches(callback, _PREVIEW_SOURCE, "latent_preview"):
        log.info("[GPU Optimizer] Preview callback changed; retaining native preview")
        return callback
    try:
        from latent_preview import LatentPreviewer
        state = inspect.getclosurevars(callback).nonlocals
    except (ImportError, AttributeError, ValueError, TypeError):
        return callback
    if set(state) != {"pbar", "preview_format", "previewer", "x0_output_dict"}:
        log.info("[GPU Optimizer] Preview callback state changed; retaining native preview")
        return callback
    previewer, store, pbar = state["previewer"], state["x0_output_dict"], state["pbar"]
    if previewer is None:
        return callback
    decode = getattr(LatentPreviewer, "decode_latent_to_preview_image", None)
    if (not callable(getattr(pbar, "update_absolute", None))
            or (store is not None and type(store) is not dict)
            or getattr(decode, "__module__", None) != "latent_preview"
            or getattr(decode, "__qualname__", None) != "LatentPreviewer.decode_latent_to_preview_image"
            or getattr(getattr(previewer, "decode_latent_to_preview_image", None), "__func__", None) is not decode):
        log.info("[GPU Optimizer] Custom preview decoder or state; retaining native preview")
        return callback
    interval = {"Every 4 steps": 4, "Every 2 steps": 2}.get(policy)

    def reduced(step: int, x0: torch.Tensor, x: torch.Tensor, total_steps: int) -> Any:
        if (interval and ((step + 1) % interval == 0 or step + 1 == total_steps)
                or getattr(getattr(previewer, "decode_latent_to_preview_image", None), "__func__", None) is not decode
                or getattr(LatentPreviewer, "decode_latent_to_preview_image", None) is not decode):
            return callback(step, x0, x, total_steps)
        if store is not None:
            store["x0"] = x0
        pbar.update_absolute(step + 1, total_steps, None)

    return reduced


def _power_state_dir() -> Path:
    if os.name == "nt":
        root = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        root = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state")
    return root / "solricks" / "gpu-optimizer"


def _warn_pending_power_recovery() -> str:
    # Old versions may have left the driver power limit raised after a crash.
    try:
        root = _power_state_dir()
        if next(root.glob("*.json"), None) is not None:
            message = (f"Legacy power recovery record in {root}. "
                       "Verify the GPU power limit with nvidia-smi; see the GPU Optimizer section in README.md. "
                       "No power settings or recovery files were changed.")
            log.warning("[GPU Optimizer] %s", message)
            return message
    except OSError as error:
        log.debug("[GPU Optimizer] Cannot check legacy power records: %s", error)
    return ""


class _NVMLSession:
    """Read-only GPU telemetry with a bounded wait for the polling thread."""
    def __init__(self, device: torch.device, settings: _Settings) -> None:
        self.device = device
        self.settings = settings
        self.api = None
        self.handle = None
        self.initialized = False
        self.closed = False
        self.stop = threading.Event()
        self.worker: threading.Thread | None = None
        self.sample_totals = [0.0] * 4
        self.sample_counts = [0] * 4

    def _errors(self) -> tuple[type[Exception], ...]:
        error = getattr(self.api, "NVMLError", None)
        errors = (OSError,)
        if isinstance(error, type) and issubclass(error, Exception):
            errors += (error,)
        return errors

    def _read(self, name: str, *args: Any) -> Any:
        read = getattr(self.api, name, None)
        if not callable(read):
            return None
        try:
            return read(self.handle, *args)
        except self._errors():
            return None

    def _temperature(self) -> int | None:
        sensor = getattr(self.api, "NVML_TEMPERATURE_GPU", None)
        return None if sensor is None else self._read("nvmlDeviceGetTemperature", sensor)

    def _open(self) -> bool:
        try:
            self.api = importlib.import_module("pynvml")
        except (ImportError, OSError):
            log.info("[GPU Optimizer] NVML unavailable")
            return False
        init = getattr(self.api, "nvmlInit", None)
        shutdown = getattr(self.api, "nvmlShutdown", None)
        get_handle = getattr(self.api, "nvmlDeviceGetHandleByUUID", None)
        if not all(callable(fn) for fn in (init, shutdown, get_handle)):
            log.info("[GPU Optimizer] NVML API incomplete")
            return False
        # CUDA and NVML indices may differ.
        try:
            identity = _nvml_uuid(getattr(torch.cuda.get_device_properties(self.device), "uuid", None))
        except (TypeError, ValueError) as error:
            log.info("[GPU Optimizer] CUDA device UUID: %s", error)
            return False
        if identity is None:
            log.info("[GPU Optimizer] CUDA device UUID unavailable or MIG; NVML skipped")
            return False
        try:
            init()
            self.initialized = True
            self.handle = get_handle(identity.encode("ascii"))
            return True
        except self._errors() as error:
            log.info("[GPU Optimizer] NVML: %s", error)
            return False

    def _poll(self) -> None:
        temperature = self._temperature()
        if self.settings.telemetry:
            utilization = self._read("nvmlDeviceGetUtilizationRates")
            clock_type = getattr(self.api, "NVML_CLOCK_SM", None)
            clock = None if clock_type is None else self._read("nvmlDeviceGetClockInfo", clock_type)
            power = self._read("nvmlDeviceGetPowerUsage")
            values = (temperature, getattr(utilization, "gpu", None), clock,
                      None if power is None else power / 1000)
            for i, value in enumerate(values):
                if isinstance(value, (int, float)) and math.isfinite(value):
                    self.sample_totals[i] += value
                    self.sample_counts[i] += 1

    def _run(self) -> None:
        try:
            while not self.stop.wait(0.5):
                try:
                    self._poll()
                except Exception:
                    log.exception("[GPU Optimizer] GPU polling stopped")
                    return
        finally:
            # The polling thread owns shutdown once started; never close NVML during a read.
            self._shutdown()

    def _shutdown(self) -> None:
        if self.initialized:
            try:
                self.api.nvmlShutdown()
            except self._errors():
                log.warning("[GPU Optimizer] NVML shutdown failed")
            finally:
                self.initialized = False

    def __enter__(self) -> _NVMLSession:
        if _is_hip() or not self.settings.telemetry:
            return self
        try:
            if self._open():
                self._poll()
                self.worker = threading.Thread(target=self._run, name="solricks-gpu-monitor", daemon=True)
                self.worker.start()
        except self._errors() as error:
            self.__exit__(type(error), error, error.__traceback__)
            log.warning("[GPU Optimizer] NVML session disabled: %s", error)
        except BaseException as error:
            self.__exit__(type(error), error, error.__traceback__)
            raise
        return self

    def __exit__(self, *exc: Any) -> bool:
        if self.closed:
            return False
        self.closed = True
        self.stop.set()
        if self.worker is not None and self.worker.ident is not None:
            self.worker.join(timeout=_NVML_JOIN_TIMEOUT)
            if self.worker.is_alive():
                log.warning("[GPU Optimizer] NVML polling shutdown timed out; worker will close NVML when it returns")
                return False
        else:
            self._shutdown()
        if any(self.sample_counts):
            def average(i: int) -> str:
                count = self.sample_counts[i]
                return f"{self.sample_totals[i]/count:.1f}" if count else "n/a"
            log.info("[GPU Optimizer] Avg GPU: %s%% | SM clock: %s MHz | power: %s W | temperature: %s C",
                     average(1), average(2), average(3), average(0))
        return False


class _Sampler:
    def __init__(self, settings: _Settings, device: torch.device, fusion: Any = None) -> None:
        self.settings = settings
        self.device = device
        self.fusion = fusion

    def __call__(self, executor: Callable[..., _T], *args: Any, **kwargs: Any) -> _T:
        cfg = self.settings
        guider = args[0] if args else kwargs.get("model_wrap")
        patcher = getattr(guider, "model_patcher", None)
        if patcher is not None and (_device(patcher) != self.device or _multi_gpu(patcher)):
            log.warning("[GPU Optimizer] Sampler device or GPU topology changed; sampler controls skipped")
            with _fusion_scope(None):
                return executor(*args, **kwargs)
        if cfg.mode == "Optimize" and cfg.preview != "Keep":
            if len(args) > 3:
                args = (*args[:3], _preview_callback(args[3], cfg.preview), *args[4:])
            elif "callback" in kwargs:
                kwargs["callback"] = _preview_callback(kwargs["callback"], cfg.preview)
        if cfg.precise_timing:
            torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        fusion = self.fusion
        before = fusion.snapshot() if fusion is not None else (0, 0, 0)
        row_checks = fusion.inference_row_checks if fusion is not None else 0
        indexed = fusion.indexed_calls if fusion is not None else 0
        session = _NVMLSession(self.device, cfg) if cfg.telemetry and not _is_hip() else nullcontext()
        try:
            with session, _fusion_scope(fusion):
                result = executor(*args, **kwargs)
                if cfg.precise_timing:
                    torch.cuda.synchronize(self.device)
        except BaseException:
            log.info("[GPU Optimizer] Sampling stopped after %.2f s", time.perf_counter() - start)
            raise
        log.info("[GPU Optimizer] Sampling %.2f s (%s)", time.perf_counter() - start,
                 "synchronized" if cfg.precise_timing else "wall time")
        if fusion is not None:
            calls, elements, skipped = (a - b for a, b in zip(fusion.snapshot(), before))
            if isinstance(fusion, _PointwiseFusion):
                log.info("[GPU Optimizer] %s: %d fused calls, %.1fM elements, %d native calls",
                         fusion.label, calls, elements / 1e6, skipped)
            else:
                log.info("[GPU Optimizer] H3 modulation: %d fused segments, %.1fM elements, %d native segments",
                         calls, elements / 1e6, skipped)
                log.info("[GPU Optimizer] H3 row maps: %d indexed fused segments, %d inference validations",
                         fusion.indexed_calls - indexed, fusion.inference_row_checks - row_checks)
        return result


def _eligible(core: Any, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
              heads: int, mask: torch.Tensor | None, precision: torch.dtype | None,
              reshape: bool, kwargs: dict[str, Any], device: torch.device) -> bool:
    """Reject attention layouts and options not validated by the candidate kernels."""
    if not all(isinstance(t, torch.Tensor) for t in (q, k, v)):
        return False
    if q.device != device or q.dtype not in (torch.float16, torch.bfloat16):
        return False
    if any(t.device != q.device or t.dtype != q.dtype for t in (k, v)):
        return False
    # Unsupported options must keep their original attention semantics.
    if mask is not None or kwargs.get("enable_gqa", False) or not kwargs.get("low_precision_attention", True):
        return False
    if set(kwargs) - {"transformer_options", "_inside_attn_wrapper", "enable_gqa", "low_precision_attention", "scale"}:
        return False
    if precision not in (None, q.dtype):
        return False
    get_precision = getattr(core, "get_attn_precision", None)
    if not callable(get_precision) or get_precision(precision, q.dtype) not in (None, q.dtype):
        return False
    if "scale" in kwargs:
        scale = kwargs["scale"]
        if not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
            return False
    # Layout checks apply to both flattened and pre-reshaped QKV tensors.
    if not isinstance(heads, int) or heads < 1:
        return False
    if any(t.ndim != (4 if reshape else 3) or t.numel() == 0 for t in (q, k, v)):
        return False
    if k.shape != v.shape or q.shape[0] != k.shape[0]:
        return False
    if reshape:
        return q.shape[1] == k.shape[1] == heads and q.shape[-1] == k.shape[-1]
    return q.shape[-1] == k.shape[-1] and q.shape[-1] % heads == 0


def _signature(original: Callable[..., Any], q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
               heads: int, reshape: bool, output_reshape: bool, scale: float | None) -> tuple[Any, ...]:
    return (original, q.dtype, tuple((tuple(t.shape), tuple(t.stride())) for t in (q, k, v)),
            heads, reshape, output_reshape, scale)


def _timed(fn: Callable[[], _T], device: torch.device) -> tuple[_T, float]:
    with torch.cuda.device(device):
        stream = torch.cuda.current_stream(device)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record(stream)
        result = fn()
        end.record(stream)
        end.synchronize()
        return result, start.elapsed_time(end)


def _equivalent(a: Any, b: Any) -> bool:
    """Check shape, dtype, device, finite values and both pointwise and RMS error."""
    if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
        return False
    if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
        return False
    tolerance = _TOLERANCE.get(a.dtype)
    if tolerance is None or not a.numel():
        return False
    atol, rtol, rms_limit = tolerance
    ref, candidate = a.float(), b.float()
    if not bool(torch.isfinite(ref).all() and torch.isfinite(candidate).all()):
        return False
    if not torch.allclose(candidate, ref, rtol=rtol, atol=atol):
        return False
    error = torch.linalg.vector_norm(candidate - ref)
    norm = torch.linalg.vector_norm(ref).clamp_min(0.01 * math.sqrt(ref.numel()))
    return bool(error <= norm * rms_limit)


class _Attention:
    """Select a compatible attention kernel without replacing external overrides."""
    def __init__(self, core: Any, mode: str, device: torch.device,
                 kernels: dict[str, Callable[..., Any] | None]) -> None:
        self.core = core
        self.mode = mode
        self.device = device
        self.kernels = kernels
        self.capability = tuple(torch.cuda.get_device_capability(device))
        self.cache: dict[tuple[Any, ...], Callable[..., Any] | None] = {}
        self.retry_after: dict[tuple[Any, ...], float] = {}
        self.lock = threading.Lock()
        self.probes = 0

    def __deepcopy__(self, memo: dict[int, Any]) -> _Attention:
        existing = memo.get(id(self))
        if existing is not None:
            return existing
        other = object.__new__(type(self))
        memo[id(self)] = other
        other.__dict__ = {**self.__dict__, "kernels": self.kernels.copy(),
                          "cache": {}, "retry_after": {}, "lock": threading.Lock(), "probes": 0}
        return other

    def _candidates(self, original: Callable[..., Any], q: torch.Tensor, heads: int,
                    reshape: bool) -> Iterator[tuple[str, Callable[..., Any]]]:
        dim = q.shape[-1] if reshape else q.shape[-1] // heads
        for name in _KERNELS[self.mode]:
            fn = self.kernels.get(name)
            if not callable(fn) or _same_function(fn, original):
                continue
            if name == "flash" and (self.capability < (8, 0) or dim % 8 or not 0 < dim <= 256):
                continue
            if name == "sage" and (self.capability < (8, 0) or dim not in (64, 128)):
                continue
            yield name, fn

    def _probe_allowed(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> bool:
        if _compiling():
            return False
        if _capturing(self.device):
            return False
        size = sum(t.numel() * t.element_size() for t in (q, k, v))
        if size > _MAX_PROBE_BYTES:
            return False
        free, _ = torch.cuda.mem_get_info(self.device)
        return free >= max(_MIN_PROBE_FREE, 8 * size)

    def _remember_native(self, key: tuple[Any, ...]) -> None:
        if key in self.cache or len(self.cache) < _MAX_ATTENTION_CACHE:
            self.cache[key] = None

    def __call__(self, original: Callable[..., Any], q: torch.Tensor, k: torch.Tensor,
                 v: torch.Tensor, heads: int, mask: torch.Tensor | None = None,
                 attn_precision: torch.dtype | None = None, skip_reshape: bool = False,
                 skip_output_reshape: bool = False, **kwargs: Any) -> Any:
        args = (q, k, v, heads)
        opts = dict(kwargs, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape,
                    skip_output_reshape=skip_output_reshape, _inside_attn_wrapper=True)

        def run(fn: Callable[..., Any]) -> Any:
            return fn(*args, **opts)

        allowed = _DENSE if self.mode == "Adaptive dense" else _EXPLICIT
        if (getattr(original, "__module__", None) != self.core.__name__
                or getattr(original, "__name__", None) not in allowed
                or not _eligible(self.core, q, k, v, heads, mask, attn_precision,
                                 skip_reshape, kwargs, self.device)):
            return run(original)

        b, d = q.shape[0], q.shape[-1] if skip_reshape else q.shape[-1] // heads
        length = q.shape[2] if skip_reshape else q.shape[1]
        expected = (b, heads, length, d) if skip_output_reshape else (b, length, heads * d)
        if _compiling():
            if self.mode == "Adaptive dense":
                return run(original)
            candidate = next(self._candidates(original, q, heads, skip_reshape), None)
            return run(candidate[1] if candidate else original)
        key = _signature(original, q, k, v, heads, skip_reshape,
                         skip_output_reshape, kwargs.get("scale"))
        if self.mode != "Adaptive dense":
            with self.lock:
                retry = self.retry_after.get(key)
                use_native = key in self.cache or (retry is not None and retry > time.monotonic())
            if use_native:
                return run(original)
            candidate = next(self._candidates(original, q, heads, skip_reshape), None)
            if candidate is None:
                return run(original)
            return self._dispatch(run, original, candidate[1], q, expected, key)

        cached, selected, candidates = self._reserve_probe(key, original, q, k, v, heads, skip_reshape)
        if cached:
            return self._dispatch(run, original, selected, q, expected, key) if selected else run(original)
        if not candidates:
            return run(original)

        return self._run_probe(run, original, q, key, candidates)

    def _reserve_probe(self, key: tuple[Any, ...], original: Callable[..., Any],
                       q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, heads: int,
                       skip_reshape: bool) -> tuple[bool, Callable[..., Any] | None, tuple[tuple[str, Callable[..., Any]], ...]]:
        """Reserve one probe per signature; concurrent calls use native attention."""
        with self.lock:
            cached = key in self.cache
            selected = self.cache.get(key)
            candidates = ()
            if not cached and self.probes < _MAX_ATTENTION_PROBES:
                size = sum(t.numel() * t.element_size() for t in (q, k, v))
                if size > _MAX_PROBE_BYTES:
                    self._remember_native(key)
                    log.debug("[GPU Optimizer] Attention probe skipped: %.1f MiB QKV", size / _MIB)
                else:
                    candidates = tuple(self._candidates(original, q, heads, skip_reshape))
                    if not candidates:
                        self._remember_native(key)
                    elif self._probe_allowed(q, k, v):
                        self.probes += 1
                        # Reserve the slot before releasing the lock; no duplicate GPU probe.
                        self.cache[key] = None
                    else:
                        candidates = ()
        return cached, selected, candidates

    def _run_probe(self, run: Callable[..., Any], original: Callable[..., Any], q: torch.Tensor,
                   key: tuple[Any, ...], candidates: tuple[tuple[str, Callable[..., Any]], ...]) -> Any:
        reference = run(original)
        # The reference call also warms the native kernel; keep two timed samples.
        try:
            selected, base_ms, best_ms, label = self._benchmark(run, original, reference, candidates)
        except torch.cuda.OutOfMemoryError as error:
            if _fatal_cuda_error(error):
                raise
            log.info("[GPU Optimizer] Attention probe ran out of VRAM")
        else:
            with self.lock:
                self.cache[key] = selected
            log.info("[GPU Optimizer] Attention %s: %.3f -> %.3f ms (%s)",
                     tuple(q.shape), base_ms, best_ms, label)
        return reference

    def _dispatch(self, run: Callable[..., Any], original: Callable[..., Any],
                  candidate: Callable[..., Any], q: torch.Tensor, expected: tuple[int, ...],
                  key: tuple[Any, ...] | None = None) -> Any:
        if _capturing(self.device):
            return run(original)
        transient = False
        try:
            output = run(candidate)
            if (isinstance(output, torch.Tensor) and output.shape == expected
                    and output.dtype == q.dtype and output.device == q.device):
                return output
            del output
            log.warning("[GPU Optimizer] Attention output mismatch; using existing kernel")
        except (RuntimeError, NotImplementedError) as error:
            if not _candidate_error(error):
                raise
            log.info("[GPU Optimizer] Attention fallback: %s", error)
            transient = isinstance(error, torch.cuda.OutOfMemoryError)
        if key is not None:
            with self.lock:
                if transient and self.mode != "Adaptive dense":
                    if key in self.retry_after or len(self.retry_after) < _MAX_ATTENTION_CACHE:
                        self.retry_after[key] = time.monotonic() + _OOM_RETRY_SECONDS
                else:
                    self._remember_native(key)
        return run(original)

    def _benchmark(self, run: Callable[..., Any], original: Callable[..., Any], reference: torch.Tensor,
                   candidates: tuple[tuple[str, Callable[..., Any]], ...]) -> tuple[Callable[..., Any] | None, float, float, str]:
        def measure(fn: Callable[..., Any]) -> tuple[Any, float]:
            return _timed(lambda: run(fn), self.device)

        baseline = []
        for _ in range(2):
            output, elapsed = measure(original)
            del output
            baseline.append(elapsed)
        base_ms = best_ms = min(baseline)
        if any(not math.isfinite(ms) or ms <= 0 for ms in baseline):
            return None, base_ms, base_ms, "existing"
        best, label = None, "existing"
        for name, fn in candidates:
            try:
                timings = self._probe_candidate(run, measure, fn, reference)
            except (RuntimeError, NotImplementedError) as error:
                if not _candidate_error(error):
                    raise
                log.info("[GPU Optimizer] %s probe skipped: %s", name, error)
                continue
            if (timings and all(math.isfinite(ms) and ms > 0 for ms in timings)
                    and max(timings) < best_ms * _PROBE_SPEED_RATIO):
                best, best_ms, label = fn, max(timings), name
        return best, base_ms, best_ms, label

    @staticmethod
    def _probe_candidate(run: Callable[..., Any], measure: Callable[..., tuple[Any, float]],
                         fn: Callable[..., Any], reference: torch.Tensor) -> list[float] | None:
        output = run(fn)
        valid = _equivalent(reference, output)
        del output
        if not valid:
            return None
        timings = []
        for _ in range(2):
            output, elapsed = measure(fn)
            valid = _equivalent(reference, output)
            del output
            if not valid:
                return None
            timings.append(elapsed)
        return timings


def _attention_setup(model: Any, mode: str, device: torch.device) -> str:
    if mode == "Preserve":
        return "attention=existing"
    options = _transformer(model)
    if _OVERRIDE in options:
        return "attention=existing model override"
    try:
        from comfy.ldm.modules import attention as core
    except (ImportError, OSError):
        return "attention=API unavailable"
    get = getattr(core, "get_attention_function", None)
    if not callable(get):
        return "attention=API unavailable"
    layer_type = getattr(core, "ComfyAttention", None)
    modules = getattr(model.model, "modules", None)
    if isinstance(layer_type, type) and callable(modules):
        if any(isinstance(m, layer_type) and getattr(m, "function", None) is not None for m in modules()):
            return "attention=existing layer configuration"
    kernels = {name: get(name, None) for name in ("pytorch", "flash", "sage")}
    requested = None if mode == "Adaptive dense" else _KERNELS[mode][0]
    if requested and not callable(kernels[requested]):
        return f"attention={mode} unavailable"
    if requested in ("flash", "sage") and torch.cuda.get_device_capability(device) < (8, 0):
        return f"attention={mode} unavailable on this GPU"
    if not any(callable(fn) for fn in kernels.values()):
        return "attention=no registered kernel"
    options[_OVERRIDE] = _Attention(core, mode, device, kernels)
    return f"attention={mode}"


def _compile_targets(model: Any, mode: str) -> list[str]:
    if mode == "Inductor model":
        return ["diffusion_model"]
    root = model.get_model_object("diffusion_model")
    keys, seen = [], set()
    for name in _BLOCKS:
        group = getattr(root, name, None)
        if not isinstance(group, torch.nn.ModuleList):
            continue
        for index, block in enumerate(group):
            if id(block) not in seen:
                keys.append(f"diffusion_model.{name}.{index}")
                seen.add(id(block))
    return keys


def _compile_setup(model: Any, mode: str, apply_kind: Any) -> str:
    if mode == "Off":
        return "compile=off"
    dynamic = getattr(model, "is_dynamic", None)
    if not callable(dynamic) or dynamic():
        return "compile=skipped; dynamic VRAM retained"
    if model.get_wrappers(apply_kind, _COMPILE) or _COMPILE_OPTIONS in model.model_options:
        return "compile=existing"
    if not callable(getattr(torch, "compile", None)) or not _installed("triton"):
        return "compile=Torch/Triton unavailable"
    try:
        from comfy_api.torch_helpers import set_torch_compile_wrapper
        from torch._inductor import list_options
    except (ImportError, OSError):
        return "compile=API unavailable"
    try:
        if "triton.cudagraphs" not in list_options():
            return "compile=unsupported Inductor options"
        keys = _compile_targets(model, mode)
    except (ImportError, OSError, RuntimeError, TypeError, AttributeError, ValueError) as error:
        log.info("[GPU Optimizer] Compiler discovery: %s", error)
        return "compile=unavailable"
    if not keys:
        return "compile=no recognized blocks"
    try:
        set_torch_compile_wrapper(model=model, backend="inductor", keys=keys, fullgraph=False,
                                  dynamic=None, options={"triton.cudagraphs": False})
        wrappers = model.get_wrappers(apply_kind, _COMPILE)
        if len(wrappers) != 1:
            raise RuntimeError("unexpected compiler wrapper layout")
    except (ImportError, OSError, RuntimeError, TypeError, AttributeError, ValueError) as error:
        model.remove_wrappers_with_key(apply_kind, _COMPILE)
        model.model_options.pop(_COMPILE_OPTIONS, None)
        log.warning("[GPU Optimizer] Compiler setup: %s", error)
        return "compile=setup failed"
    native = wrappers[0]

    def compiled(executor: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        try:
            return native(executor, *args, **kwargs)
        except Exception as error:
            if type(error).__module__.startswith(("torch._dynamo", "torch._inductor", "triton")):
                log.error("[GPU Optimizer] Compiler failed at runtime; set compile_mode=Off: %s", error)
            raise

    model.remove_wrappers_with_key(apply_kind, _COMPILE)
    model.add_wrapper_with_key(apply_kind, _COMPILE, compiled)
    model.model_options[_COMPILE_OWNER] = compiled
    return f"compile={mode}, {len(keys)} target(s)"


def _clear_owned(model: Any, sampler_kind: Any, apply_kind: Any) -> None:
    model.remove_wrappers_with_key(sampler_kind, _TAG)
    patches = getattr(model, "object_patches", {})
    for name, value in list(patches.items()):
        if _owned_fusion(value):
            del patches[name]
    options = _transformer(model)
    options.pop(_FUSION_MARK, None)
    if isinstance(options.get(_OVERRIDE), _Attention):
        options.pop(_OVERRIDE)
    owner = model.model_options.pop(_COMPILE_OWNER, None)
    wrappers = model.get_wrappers(apply_kind, _COMPILE)
    if owner is not None and any(wrapper is owner for wrapper in wrappers):
        remaining = [wrapper for wrapper in wrappers if wrapper is not owner]
        model.remove_wrappers_with_key(apply_kind, _COMPILE)
        for wrapper in remaining:
            model.add_wrapper_with_key(apply_kind, _COMPILE, wrapper)
        if not remaining:
            model.model_options.pop(_COMPILE_OPTIONS, None)


def _configure_compute(cloned: Any, cfg: _Settings, device: torch.device, attention_backend: str,
                       compile_mode: str, apply_kind: Any) -> tuple[Any, str, str, str]:
    """Configure only the compute paths that the cloned patcher can safely use."""
    fusion, fusion_status = None, "fusion=off"
    attention_status, compile_status = "attention=existing", "compile=off"

    if _is_hip():
        if cfg.mode == "Optimize":
            fusion_status = "fusion=skipped; ROCm"
        attention_status = "attention=existing; ROCm"
        if compile_mode != "Off":
            compile_status = "compile=skipped; ROCm"
        if cfg.telemetry:
            log.info("[GPU Optimizer] NVML settings ignored on ROCm")

    elif cfg.mode == "Optimize":
        compile_status = _compile_setup(cloned, compile_mode, apply_kind) if compile_mode != "Off" else "compile=off"
        compiled = (_COMPILE_OPTIONS in cloned.model_options
                    or bool(cloned.get_wrappers(apply_kind, _COMPILE)))

        if compiled and attention_backend == "Adaptive dense":
            attention_status = "attention=existing; adaptive probing disabled during compilation"
        else:
            attention_status = _attention_setup(cloned, attention_backend, device)

        if compiled:
            fusion_status = "fusion=skipped; compile active"
        else:
            fusion, fusion_status = _fusion_setup(cloned, device)

    return fusion, attention_status, compile_status, fusion_status


_MODEL_NAMES = {
    "MiniMaxH3": "MiniMax H3 Video",
    "MiniMaxH3Image": "MiniMax H3 Image",
    "Flux": "FLUX.1",
    "FluxInpaint": "FLUX.1 Inpaint",
    "FluxSchnell": "FLUX.1 Schnell",
    "Flux2": "FLUX.2",
    "Flux3": "FLUX 3",
    "Krea2": "Krea 2",
    "ZImage": "Z-Image",
    "ZImagePixelSpace": "Z-Image Pixel Space",
    "Lumina2": "Lumina 2",
    "QwenImage": "Qwen-Image",
    "QwenImage21": "Qwen-Image 2.1",
    "Ideogram4": "Ideogram 4.0",
    "SD15": "Stable Diffusion 1.5",
    "SD20": "Stable Diffusion 2",
    "SDXL": "SDXL",
    "SDXLRefiner": "SDXL Refiner",
}
_MODEL_CLASSES = {
    ("comfy.ldm.minimax.model", "MiniMaxH3Model"): "MiniMax H3 Video",
    ("comfy.ldm.minimax.model", "MiniMaxH3ImageModel"): "MiniMax H3 Image",
    ("comfy.ldm.flux.model", "Flux"): "FLUX",
    ("comfy.ldm.flux3.model", "Flux3"): "FLUX 3",
    ("comfy.ldm.krea2.model", "SingleStreamDiT"): "Krea 2",
    ("comfy.ldm.lumina.model", "NextDiT"): "Z-Image / Lumina",
    ("comfy.ldm.lumina.model", "NextDiTPixelSpace"): "Z-Image Pixel Space",
    ("comfy.ldm.qwen_image.model", "QwenImageTransformer2DModel"): "Qwen-Image",
    ("comfy.ldm.qwen_image21.model", "QwenImage21Transformer2DModel"): "Qwen-Image 2.1",
    ("comfy.ldm.ideogram4.model", "Ideogram4Transformer"): "Ideogram 4.0",
    ("comfy.ldm.ideogram4.model", "Ideogram4Transformer2DModel"): "Ideogram 4.0",
    ("comfy.ldm.modules.diffusionmodules.openaimodel", "UNetModel"): "U-Net",
}


def _model_label(model: Any) -> str:
    config = getattr(getattr(model, "model", None), "model_config", None)
    cls = type(config)
    if cls.__module__ == "comfy.supported_models" and cls.__name__ in _MODEL_NAMES:
        return _MODEL_NAMES[cls.__name__]
    try:
        root = model.get_model_object("diffusion_model")
    except (AttributeError, KeyError, TypeError):
        return "Unknown"
    if root is None:
        return "Unknown"
    cls = type(root)
    return _MODEL_CLASSES.get((cls.__module__, cls.__name__), cls.__name__)


class GPUOptimizer:
    @classmethod
    def INPUT_TYPES(cls) -> dict[str, dict[str, tuple[Any, ...]]]:
        return {"required": {
            "model": ("MODEL",),
            "mode": (["Optimize", "Monitor"], {"default": "Optimize"}),
            "preview": (list(_PREVIEWS), {"default": "Disabled", "tooltip": "Live preview frequency."}),
        }, "optional": {
            "power_headroom_percent": ("INT", {"default": 0,
                "tooltip": "Legacy workflow setting; ignored. Board power is unchanged."}),
            "precise_timing": ("BOOLEAN", {"default": False,
                "tooltip": "Synchronize GPU work at sampler boundaries."}),
            "attention_backend": (list(_ATTENTION), {"default": "Adaptive dense",
                "tooltip": "Dense kernel benchmark with FP16/BF16 tolerances; explicit modes skip numerical probes; Sage INT8 may change output quality."}),
            "compile_mode": (list(_COMPILERS), {"default": "Off",
                "tooltip": "Compile static model patchers with Inductor."}),
            "collect_telemetry": ("BOOLEAN", {"default": False,
                "tooltip": "Collect GPU telemetry in Optimize; always enabled in Monitor."}),
            "power_temperature_limit_c": ("INT", {"default": _POWER_TEMP_LIMIT,
                "tooltip": "Legacy workflow setting; ignored."}),
            "dry_run": ("BOOLEAN", {"default": False,
                "tooltip": "Report device and requested settings without patching the model."}),
        }}

    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "status")
    FUNCTION = "execute"
    CATEGORY = "SOLRICKS/Optimization"
    DESCRIPTION = "Automatic model-specific kernel fusion, GPU kernel selection and sampler monitoring."

    def execute(self, model: Any, **kwargs: Any) -> dict[str, Any]:
        result = self.patch(model, **kwargs)
        return {"ui": {"gpu_optimizer_model": [_model_label(result[0])],
                       "gpu_optimizer_status": [result[1]]},
                "result": result}

    def patch(self, model: Any, mode: str = "Optimize", preview: str = "Disabled",
              power_headroom_percent: Any = 0, precise_timing: bool = False,
              attention_backend: str = "Adaptive dense", compile_mode: str = "Off",
              collect_telemetry: bool = False, power_temperature_limit_c: Any = _POWER_TEMP_LIMIT,
              dry_run: bool = False) -> tuple[Any, str]:
        """Clone and configure a supported patcher without changing weights or board power."""
        if mode not in ("Optimize", "Monitor") or preview not in _PREVIEWS:
            raise ValueError("Invalid GPU Optimizer mode or preview policy")
        if attention_backend not in _ATTENTION or compile_mode not in _COMPILERS:
            raise ValueError("Invalid GPU Optimizer compute mode")
        # Keep the old widget slots for saved workflows, but never use their values.
        if (type(power_headroom_percent) is not int or power_headroom_percent != 0
                or type(power_temperature_limit_c) is not int
                or power_temperature_limit_c != _POWER_TEMP_LIMIT):
            log.info("[GPU Optimizer] Legacy power settings ignored; board power unchanged")

        warning = _warn_pending_power_recovery()
        notice = f" | WARNING: {warning}" if warning else ""

        if dry_run:
            device = _device(model)
            hardware = _info(device) if device is not None else "no CUDA/HIP device"
            status = (f"Dry run | {hardware} | mode={mode}; attention={attention_backend}; "
                      f"compile={compile_mode}; preview={preview}; multi-GPU={_multi_gpu(model)}; "
                      f"telemetry={mode == 'Monitor' or bool(collect_telemetry)}; "
                      "board power unchanged; "
                      "model unchanged; kernels not tested")
            log.info("[GPU Optimizer %s] %s", __version__, status)
            return model, f"GPU Optimizer {__version__} | {status}{notice}"

        try:
            from comfy.patcher_extension import WrappersMP
            sampler_kind, apply_kind = WrappersMP.SAMPLER_SAMPLE, WrappersMP.APPLY_MODEL
        except (ImportError, AttributeError):
            return model, "GPU Optimizer: ComfyUI wrapper API unavailable" + notice

        if not all(callable(getattr(model, name, None)) for name in (
                "clone", "get_wrappers", "add_wrapper_with_key", "remove_wrappers_with_key")):
            return model, "GPU Optimizer: unsupported model patcher" + notice

        device = _device(model)
        if device is None or _multi_gpu(model):
            reason = "no CUDA/HIP device" if device is None else "multi-GPU model retained"
            owned = (model.get_wrappers(sampler_kind, _TAG)
                     or isinstance(_transformer(model, create=False).get(_OVERRIDE), _Attention)
                     or _COMPILE_OWNER in model.model_options
                     or any(_owned_fusion(v) for v in getattr(model, "object_patches", {}).values()))
            if owned:
                model = model.clone()
                _clear_owned(model, sampler_kind, apply_kind)
            return model, f"GPU Optimizer: {reason}{notice}"

        cloned = model.clone()
        _clear_owned(cloned, sampler_kind, apply_kind)

        cfg = _Settings(mode, preview, mode == "Monitor" or bool(collect_telemetry),
                        bool(precise_timing))

        fusion, attention_status, compile_status, fusion_status = _configure_compute(
            cloned, cfg, device, attention_backend, compile_mode, apply_kind)

        cloned.add_wrapper_with_key(sampler_kind, _TAG, _Sampler(cfg, device, fusion))
        status = f"{mode} | {_info(device)} | {attention_status}; {compile_status}; {fusion_status}"
        log.info("[GPU Optimizer %s] %s", __version__, status)
        return cloned, f"GPU Optimizer {__version__} | {status}{notice}"


NODE_CLASS_MAPPINGS = {"GPUOptimizer": GPUOptimizer}
NODE_DISPLAY_NAME_MAPPINGS = {"GPUOptimizer": "GPU Optimizer"}
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
