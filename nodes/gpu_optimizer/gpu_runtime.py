# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# GPU Optimizer

"""GPU detection, sampler execution, previews and optional telemetry."""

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
from typing import Any, Callable, NamedTuple, TypeVar

import torch

if __package__:
    from . import runtime_profile, sparse_attention, quantized_gemm, memory_scheduler, residual_reuse
    from .fusion import _fusion_scope, _source_matches, _source_tree
    from .fusion.kernels import _installed
else:
    import runtime_profile
    import sparse_attention
    import quantized_gemm
    import memory_scheduler
    import residual_reuse
    from fusion import _fusion_scope, _source_matches, _source_tree
    from fusion.kernels import _installed


log = logging.getLogger("GPUOptimizer")
OPTIMIZE = "Optimize"
MONITOR = "Monitor"
_POWER_TEMP_LIMIT = 82
_NVML_JOIN_TIMEOUT = 1.0
_NVML_POLL_SECONDS = 0.5
_T = TypeVar("_T")
_PREVIEWS = ("Disabled", "Every 4 steps", "Every 2 steps", "Keep")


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
    runtime_profile: bool = False
    sparse_requested: bool = False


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


def _comfy_version() -> str:
    # The source/closure checks are authoritative; a release label alone cannot
    # identify a locally modified callback or a nightly build.
    try:
        from comfyui_version import __version__ as version
    except (ImportError, AttributeError):
        return "unknown"
    return str(version)


def _preview_callback(callback: Any, policy: str) -> Any:
    if policy == "Keep" or not callable(callback):
        return callback
    if (getattr(callback, "__module__", None), getattr(callback, "__qualname__", None)) != (
            "latent_preview", "prepare_callback.<locals>.callback"):
        return callback
    if not _source_matches(callback, _PREVIEW_SOURCE, "latent_preview"):
        log.info("[GPU Optimizer] Preview callback changed; retaining native preview (ComfyUI %s)",
                 _comfy_version())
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
        except Exception as error:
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
        except Exception as error:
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
            while not self.stop.wait(_NVML_POLL_SECONDS):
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
            except Exception:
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
        except Exception as error:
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
    def __init__(self, settings: _Settings, device: torch.device, fusion: Any = None,
                 gemm: Any = None, memory: Any = None, reuse: Any = None) -> None:
        self.settings = settings
        self.device = device
        self.fusion = fusion
        self.gemm = gemm
        self.memory = memory
        self.reuse = reuse

    def _device_changed(self, patcher: Any) -> bool:
        return patcher is not None and (_device(patcher) != self.device or _multi_gpu(patcher))

    def _prepare_preview(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[tuple[Any, ...], dict[str, Any]]:
        cfg = self.settings
        if cfg.mode == OPTIMIZE and cfg.preview != "Keep":
            if len(args) > 3:
                args = (*args[:3], _preview_callback(args[3], cfg.preview), *args[4:])
            elif "callback" in kwargs:
                kwargs["callback"] = _preview_callback(kwargs["callback"], cfg.preview)
        return args, kwargs

    def _sample(self, executor: Callable[..., _T], patcher: Any,
                args: tuple[Any, ...], kwargs: dict[str, Any], start: float,
                summary: list[str]) -> _T:
        cfg = self.settings
        fusion = self.fusion
        session = _NVMLSession(self.device, cfg) if cfg.telemetry and not _is_hip() else nullcontext()
        gemm = self.gemm if self.gemm is not None and self.gemm.matches(patcher) else None
        try:
            with (session, _fusion_scope(fusion), runtime_profile.scope(cfg.runtime_profile, self.device,
                      h3=bool(getattr(fusion, "profile_phases", False))),
                  sparse_attention.scope(cfg.sparse_requested, summary), quantized_gemm.scope(gemm, summary),
                  memory_scheduler.scope(self.memory, summary), residual_reuse.scope(self.reuse, summary)):
                result = executor(*args, **kwargs)
                if cfg.precise_timing:
                    torch.cuda.synchronize(self.device)
        except BaseException:
            log.info("[GPU Optimizer] Sampling stopped after %.2f s", time.perf_counter() - start)
            raise
        return result

    def _report(self, start: float, before: Any, summary: list[str]) -> None:
        elapsed = time.perf_counter() - start
        clock = "synchronized" if self.settings.precise_timing else "wall time"
        if self.fusion is not None:
            summary.append(self.fusion.log_stats(before))
        log.info("[GPU Optimizer] %s", " | ".join([f"Sampling {elapsed:.2f} s ({clock})", *summary]))

    def __call__(self, executor: Callable[..., _T], *args: Any, **kwargs: Any) -> _T:
        guider = args[0] if args else kwargs.get("model_wrap")
        patcher = getattr(guider, "model_patcher", None)
        if self._device_changed(patcher):
            log.warning("[GPU Optimizer] Sampler device or GPU topology changed; sampler controls skipped")
            with (_fusion_scope(None), quantized_gemm.scope(None), memory_scheduler.scope(None), residual_reuse.scope(None)):
                return executor(*args, **kwargs)
        if self.settings.mode == OPTIMIZE and guider is not None:
            if __package__:
                from .gpu_compute import _Attention, _OVERRIDE
            else:
                from gpu_compute import _Attention, _OVERRIDE
            options = getattr(guider, "model_options", None)
            if options is None:
                options = getattr(patcher, "model_options", {})
            attention = options.get("transformer_options", {}).get(_OVERRIDE)
            if isinstance(attention, _Attention) and attention.mode == "Adaptive dense":
                attention.disk_cache.begin_session()
        args, kwargs = self._prepare_preview(args, kwargs)
        if self.settings.precise_timing:
            torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        before = self.fusion.stats_snapshot() if self.fusion is not None else None
        summary: list[str] = []
        result = self._sample(executor, patcher, args, kwargs, start, summary)
        self._report(start, before, summary)
        return result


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
    "WAN21_T2V": "WAN 2.1 T2V",
    "WAN21_I2V": "WAN 2.1 I2V",
    "WAN22_T2V": "WAN 2.2",
    "LTXV": "LTX Video",
    "LTXAV": "LTX Audio-Video",
    "HunyuanVideo": "HunyuanVideo",
    "HunyuanVideoI2V": "HunyuanVideo I2V",
    "HunyuanVideo15": "HunyuanVideo 1.5",
    "HunyuanImage21": "HunyuanImage 2.1",
    "SD3": "Stable Diffusion 3 / 3.5",
    "CosmosT2IPredict2": "NVIDIA Cosmos Predict2",
    "CosmosI2VPredict2": "NVIDIA Cosmos Predict2 I2V",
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
    ("comfy.ldm.wan.model", "WanModel"): "WAN 2.1 / 2.2",
    ("comfy.ldm.lightricks.model", "LTXVModel"): "LTX Video",
    ("comfy.ldm.lightricks.av_model", "LTXAVModel"): "LTX Audio-Video",
    ("comfy.ldm.hunyuan_video.model", "HunyuanVideo"): "HunyuanVideo",
    ("comfy.ldm.modules.diffusionmodules.mmdit", "MMDiT"): "Stable Diffusion 3 / 3.5",
    ("comfy.ldm.modules.diffusionmodules.mmdit", "OpenAISignatureMMDITWrapper"): "Stable Diffusion 3 / 3.5",
    ("comfy.ldm.cosmos.predict2", "MiniTrainDIT"): "NVIDIA Cosmos Predict2",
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
