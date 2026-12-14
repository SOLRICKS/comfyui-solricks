# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# TrueHDR

from __future__ import annotations

import errno
import logging
import math
import mmap
import os
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from .truehdr.hdr_engine import (
    VERSION,
    PROFILES,
    TemporalState,
    enhance_frame,
    enhance_video_frame,
)
from .truehdr.hdr10 import SOURCE_FORMATS, resolve_source
from .truehdr.hdr_metadata import install_bridge, is_hdr_format
from .truehdr.transfer import HostTransfer

if TYPE_CHECKING:
    from comfy.utils import ProgressBar

log = logging.getLogger("SOLRICKS")

_GIB = 1024**3
_SPILL_MIN = 2 * _GIB
_FLUSH_BYTES = 128 * 1024**2
_MAX_FLUSH_BYTES = 512 * 1024**2


def _register_video_format() -> None:
    try:
        import folder_paths
    except ImportError:
        return
    directory = Path(__file__).resolve().parent / "truehdr" / "hdr_formats"
    if not (directory / "TrueHDR-HDR10.json").is_file():
        log.warning("TrueHDR HDR10 video format not found")
        return
    key = "VHS_video_formats"
    paths, extensions = folder_paths.folder_names_and_paths.get(key, ([], set()))
    path = str(directory)
    if path not in paths or ".json" not in extensions:
        folder_paths.folder_names_and_paths[key] = (
            list(dict.fromkeys([*paths, path])), set(extensions) | {".json"}
        )
        folder_paths.filename_list_cache.pop(key, None)


_register_video_format()


def _device() -> torch.device:
    if not torch.cuda.is_available():
        return torch.device("cpu")
    try:
        import comfy.model_management as mm
    except ImportError:
        return torch.device("cuda", torch.cuda.current_device())
    device = torch.device(mm.get_torch_device())
    if device.type != "cuda":
        return torch.device("cpu")
    return device if device.index is not None else torch.device("cuda", torch.cuda.current_device())


def _gpu_output_fits(images: torch.Tensor, device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    try:
        free, total = torch.cuda.mem_get_info(device)
    except (RuntimeError, ValueError, AssertionError):
        return False
    try:
        cached = max(0, torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device))
        free = min(total, free + cached)
    except (RuntimeError, ValueError, AssertionError):
        pass
    frame_bytes = math.prod(images.shape[1:]) * 4
    reserve = max(768 * 1024**2, frame_bytes * 32, free // 4)
    return images.numel() * 4 <= max(0, free - reserve)


def _allocate_output(images: torch.Tensor, device: torch.device,
                     prefer_cuda: bool, *, reserve_batches: int = 2) -> torch.Tensor:
    if prefer_cuda and _gpu_output_fits(images, device):
        try:
            output = torch.empty(images.shape, dtype=torch.float32, device=device)
            log.info("TrueHDR | VRAM output | %.2f GiB | FP32", images.numel() * 4 / _GIB)
            return output
        except torch.cuda.OutOfMemoryError:
            pass
        with torch.cuda.device(device):
            torch.cuda.empty_cache()
    return _allocate_host_output(images, reserve_batches=reserve_batches)


def _direct_video_output(prompt: dict | None, unique_id: str | None) -> bool:
    if not isinstance(prompt, dict) or unique_id is None:
        return False
    found = False
    for node in prompt.values():
        if not isinstance(node, dict):
            continue
        for name, value in node.get("inputs", {}).items():
            if not (isinstance(value, (list, tuple)) and len(value) == 2 and
                    str(value[0]) == str(unique_id) and value[1] == 0):
                continue
            if node.get("class_type") != "VHS_VideoCombine" or name != "images":
                return False
            found = True
    return found


def _downstream_reserve(prompt: dict | None, unique_id: str | None) -> int:
    if not isinstance(prompt, dict) or unique_id is None:
        return 2
    found = False
    for node in prompt.values():
        if not isinstance(node, dict):
            continue
        links = node.get("inputs", {}).values()
        if not any(isinstance(v, (tuple, list)) and len(v) == 2 and
                   str(v[0]) == str(unique_id) and v[1] == 0 for v in links):
            continue
        found = True
        if str(node.get("class_type", "")).lower() not in ("vhs_videocombine", "previewimage", "saveimage"):
            return 2
    return 0 if found else 2


def _available_ram() -> int | None:
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except (ImportError, OSError, AttributeError):
        return None


def _host_reserve(images: torch.Tensor, available: int, reserve_batches: int = 2) -> int:
    scratch = max(_GIB, math.prod(images.shape[1:]) * 32, min(4 * _GIB, available // 10))
    downstream = images.numel() * 4 * reserve_batches if images.numel() * 4 >= _SPILL_MIN else 0
    return scratch + downstream


def _should_spill(images: torch.Tensor, available: int | None, reserve_batches: int = 2) -> bool:
    needed = images.numel() * 4
    if available is None:
        return needed >= _SPILL_MIN
    return needed + _host_reserve(images, available, reserve_batches) > available


def _writeback_bytes(available: int | None) -> int:
    if available is None:
        return _FLUSH_BYTES
    return max(_FLUSH_BYTES, min(_MAX_FLUSH_BYTES, available // 32))


def _temp_directories() -> list[str]:
    paths = []
    try:
        import folder_paths
        paths.append(folder_paths.get_temp_directory())
    except (ImportError, AttributeError):
        pass
    paths.append(tempfile.gettempdir())
    return list(dict.fromkeys(os.path.abspath(p) for p in paths))


def _mapped_output(images: torch.Tensor) -> torch.Tensor:
    size = images.numel() * 4
    errors = []
    for directory in _temp_directories():
        mapping = None
        try:
            os.makedirs(directory, exist_ok=True)
            if shutil.disk_usage(directory).free < size + max(_GIB, size // 20):
                raise OSError(errno.ENOSPC, "insufficient temporary disk space")
            with tempfile.TemporaryFile(dir=directory, prefix="truehdr-") as handle:
                handle.truncate(size)
                if hasattr(os, "posix_fallocate"):
                    try:
                        os.posix_fallocate(handle.fileno(), 0, size)
                    except OSError as e:
                        if e.errno not in (errno.ENOSYS, errno.EOPNOTSUPP, errno.EINVAL):
                            raise
                mapping = mmap.mmap(handle.fileno(), size, access=mmap.ACCESS_WRITE)
            output = torch.frombuffer(mapping, dtype=torch.float32, count=images.numel()).reshape(images.shape)
            output._solricks_memory_map = mapping
            output._solricks_flush_offset = 0
            return output
        except (OSError, RuntimeError, ValueError, MemoryError) as e:
            if mapping is not None:
                try:
                    mapping.close()
                except BufferError:
                    pass
            errors.append(f"{directory}: {e}")
    raise RuntimeError("TrueHDR cannot allocate temporary FP32 storage: " + "; ".join(errors))


def _allocate_host_output(images: torch.Tensor, *, reserve_batches: int = 2) -> torch.Tensor:
    available = _available_ram()
    needed = images.numel() * 4
    if _should_spill(images, available, reserve_batches):
        try:
            output = _mapped_output(images)
            output._solricks_flush_bytes = _writeback_bytes(available)
            output._solricks_adaptive_writeback = True
            log.info("TrueHDR | file-backed output | %.2f GiB | FP32 | async writeback %.0f MiB",
                     needed / _GIB, output._solricks_flush_bytes / 1024**2)
            return output
        except RuntimeError as e:
            if available is None or needed + _host_reserve(images, available, reserve_batches) > available:
                raise RuntimeError(f"{e}. Use shorter video batches or free temporary disk space.") from e
            log.warning("%s; using available RAM", e)
    log.info("TrueHDR | RAM output | %.2f GiB | FP32", needed / _GIB)
    return torch.empty(images.shape, dtype=torch.float32, device="cpu")


def _flush_range(mapping: mmap.mmap, start: int, end: int) -> None:
    mapping.flush(start, end - start)
    if hasattr(mapping, "madvise") and hasattr(mmap, "MADV_DONTNEED"):
        try:
            mapping.madvise(mmap.MADV_DONTNEED, start, end - start)
        except (OSError, ValueError):
            pass


def _flush_output(output: torch.Tensor, completed: int, *, final: bool = False,
                  writer: ThreadPoolExecutor | None = None) -> None:
    mapping = getattr(output, "_solricks_memory_map", None)
    if mapping is None:
        return
    start = output._solricks_flush_offset
    end = completed * math.prod(output.shape[1:]) * 4
    if not final:
        end -= end % mmap.ALLOCATIONGRANULARITY
        threshold = getattr(output, "_solricks_flush_bytes", _FLUSH_BYTES)
        if end - start >= threshold and getattr(output, "_solricks_adaptive_writeback", False):
            available = _available_ram()
            if available is not None and available >= 4 * _GIB:
                threshold = max(threshold, min(_GIB, available // 8))
        if end - start < threshold:
            return
    pending = getattr(output, "_solricks_writeback", None)
    if pending is not None:
        pending.result()
        del output._solricks_writeback
    if end > start:
        if writer is not None and not final:
            output._solricks_writeback = writer.submit(_flush_range, mapping, start, end)
        else:
            _flush_range(mapping, start, end)
        output._solricks_flush_offset = end
        if hasattr(output, "_solricks_flush_bytes"):
            output._solricks_flush_bytes = _writeback_bytes(_available_ram())
    if final:
        del output._solricks_memory_map, output._solricks_flush_offset
        if hasattr(output, "_solricks_flush_bytes"):
            del output._solricks_flush_bytes
        if hasattr(output, "_solricks_adaptive_writeback"):
            del output._solricks_adaptive_writeback


def _copy_completed_frames(host: torch.Tensor, output: torch.Tensor, count: int,
                           writer: ThreadPoolExecutor | None = None) -> None:
    frame_bytes = math.prod(host.shape[1:]) * 4
    chunk = max(1, _FLUSH_BYTES // frame_bytes)
    for start in range(0, count, chunk):
        end = min(start + chunk, count)
        host[start:end].copy_(output[start:end])
        _flush_output(host, end, writer=writer)


def _install_bridge_on_prompt(prompt: dict) -> dict:
    graph = prompt.get('prompt', prompt)
    if isinstance(graph, dict) and any(
            isinstance(node, dict) and node.get('class_type') == 'VHS_VideoCombine' and
            is_hdr_format(node.get('inputs', {}).get('format')) for node in graph.values()):
        try:
            install_bridge(_device)
        except RuntimeError as e:
            log.error('%s', e)
    return prompt


try:
    from server import PromptServer
except ImportError:
    pass
else:
    register = getattr(getattr(PromptServer, 'instance', None), 'add_on_prompt_handler', None)
    if callable(register):
        register(_install_bridge_on_prompt)


def _progress(count: int) -> ProgressBar | None:
    try:
        from comfy.utils import ProgressBar
    except ImportError:
        return None
    return ProgressBar(count)


def _interrupt() -> None:
    try:
        from comfy.model_management import throw_exception_if_processing_interrupted
    except ImportError:
        return
    throw_exception_if_processing_interrupted()


def _process(frame: torch.Tensor, device: torch.device, mode: str, strength: float,
             state: TemporalState | None = None, temporal: bool = False
             ) -> tuple[torch.Tensor, TemporalState | None]:
    frame = frame.to(device=device, dtype=torch.float32)
    if temporal:
        return enhance_video_frame(frame, mode, strength, state)
    return enhance_frame(frame, mode, strength), None


def _render(frame: torch.Tensor, device: torch.device, mode: str, strength: float,
            state: TemporalState | None, temporal: bool, peak_nits: int | None,
            source: str) -> tuple[torch.Tensor, TemporalState | None]:
    if source == "HDR10 (BT.2020 PQ)":
        frame = frame.to(device=device, dtype=torch.float32)
        return torch.nan_to_num(frame, nan=0., posinf=1., neginf=0.).clamp(0, 1), None
    return _process(frame, device, mode, strength, state, temporal)


class SolricksTrueHDR:
    VERSION = VERSION
    CATEGORY = "SOLRICKS"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "apply"
    DESCRIPTION = "Video enhancement with SDR preview and HDR10 export through Video Combine."

    @classmethod
    def INPUT_TYPES(cls) -> dict[str, dict[str, tuple]]:
        return {"required": {
            "images": ("IMAGE",),
            "mode": (list(PROFILES), {"default": "Natural"}),
            "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
            "peak_nits": ("INT", {"default": 1000, "min": 400, "max": 2000, "step": 100}),
            "format": (["SDR", "HDR10"], {"default": "HDR10"}),
        }, "optional": {
            "source_format": (list(SOURCE_FORMATS), {"default": "SDR (sRGB)"}),
        }, "hidden": {"prompt": "PROMPT", "unique_id": "UNIQUE_ID"}}

    @torch.inference_mode()
    def apply(self, images: torch.Tensor, mode: str = "Natural",
              strength: float = 1.0, peak_nits: int = 1000,
              format: str = "HDR10", source_format: str = "SDR (sRGB)",
              prompt: dict | None = None, unique_id: str | None = None) -> tuple[torch.Tensor]:
        if format not in ("SDR", "HDR10"):
            raise ValueError(f"Unknown TrueHDR format: {format}")
        if not math.isfinite(peak_nits) or not 400 <= peak_nits <= 2000:
            raise ValueError("peak_nits must be between 400 and 2000")
        source = resolve_source(source_format)
        if format == "SDR" and source == "HDR10 (BT.2020 PQ)":
            raise ValueError("TrueHDR does not tone-map HDR10 sources to SDR; select HDR10 output")
        if format == "HDR10":
            install_bridge(_device)
        result, = self._enhance(images, mode, strength,
                                peak_nits if format == "HDR10" else None, source,
                                prefer_cuda=_direct_video_output(prompt, unique_id),
                                reserve_batches=_downstream_reserve(prompt, unique_id))
        if result is images:
            result = images.view_as(images) if format == "HDR10" or hasattr(images, "_solricks_truehdr_format") else images
        if result is not images:
            result._solricks_truehdr_format = format
            result._solricks_truehdr_peak = (int(peak_nits) if format == "HDR10" and
                                             source != "HDR10 (BT.2020 PQ)" else None)
            result._solricks_truehdr_transfer = (
                None if source == "HDR10 (BT.2020 PQ)" else
                "BT.709 / gamma 2.4" if source == "SDR (BT.709)" else "sRGB"
            )
        return (result,)

    @torch.inference_mode()
    def _enhance(self, images: torch.Tensor, mode: str = "Natural",
                 strength: float = 1.0, peak_nits: int | None = None,
                 source: str = "SDR (sRGB)", *, prefer_cuda: bool = False,
                 reserve_batches: int | None = None) -> tuple[torch.Tensor]:
        if images.ndim != 4 or images.shape[-1] != 3 or min(images.shape[1:3]) < 1:
            raise ValueError("TrueHDR expects BHWC RGB IMAGE tensors")
        if not images.is_floating_point():
            raise TypeError("TrueHDR expects floating-point IMAGE tensors")
        if mode not in PROFILES:
            raise ValueError(f"Unknown TrueHDR mode: {mode}")
        strength = float(strength)
        if not math.isfinite(strength) or not 0 <= strength <= 2:
            raise ValueError("strength must be finite and between 0 and 2")
        if images.shape[0] == 0 or (strength == 0 and source != "HDR10 (BT.2020 PQ)"):
            return (images,)
        device = _device()
        reserve_batches = 0 if prefer_cuda else (2 if reserve_batches is None else reserve_batches)
        started = time.perf_counter()
        output = _allocate_output(images, device,
                                  prefer_cuda=prefer_cuda or images.device == device,
                                  reserve_batches=reserve_batches)
        allocation_seconds = time.perf_counter() - started
        progress = _progress(len(images))
        log.info("TrueHDR | %s | strength %.2f | %s | %d frame(s) | %s", mode, strength, device, len(images), source)
        temporal = len(images) > 1 and strength > 0 and source != "HDR10 (BT.2020 PQ)"
        state = None
        transfer = None
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="truehdr-io") as writer:
            if device.type == "cuda" and output.device.type == "cpu" and torch.cuda.is_available():
                transfer = HostTransfer.create(output, device, _available_ram(),
                                               lambda completed: _flush_output(output, completed, writer=writer))
                if transfer is not None:
                    log.info("TrueHDR | async host transfer | %d frame block(s)", transfer.count)
            try:
                for i in range(len(images)):
                    _interrupt()
                    oom = False
                    result = next_state = None
                    try:
                        result, next_state = _render(images[i], device, mode, strength, state, temporal, peak_nits, source)
                        if transfer is None:
                            output[i].copy_(result)
                        else:
                            transfer.submit(i, result)
                        state = next_state
                        del result, next_state
                    except torch.cuda.OutOfMemoryError:
                        if device.type != "cuda":
                            raise
                        oom = True
                    if oom:
                        result = next_state = None
                        if transfer is not None:
                            transfer.finish()
                            transfer = None
                        if output.device.type == "cuda":
                            host = _allocate_host_output(images, reserve_batches=reserve_batches)
                            _copy_completed_frames(host, output, i, writer=writer)
                            output = host
                            del host
                            log.warning("TrueHDR output moved to RAM after CUDA OOM")
                            with torch.cuda.device(device):
                                torch.cuda.empty_cache()
                            retry_oom = False
                            try:
                                result, next_state = _render(images[i], device, mode, strength, state, temporal, peak_nits, source)
                                output[i].copy_(result)
                                state = next_state
                                del result, next_state
                            except torch.cuda.OutOfMemoryError:
                                retry_oom = True
                            if not retry_oom:
                                _flush_output(output, i + 1, writer=writer)
                                if progress is not None:
                                    progress.update(1)
                                continue
                            result = next_state = None
                        log.warning("TrueHDR CUDA OOM; remaining frames will use CPU")
                        with torch.cuda.device(device):
                            torch.cuda.empty_cache()
                        device = torch.device("cpu")
                        if state is not None:
                            state = state.to(device)
                        result, state = _render(images[i], device, mode, strength, state, temporal, peak_nits, source)
                        output[i].copy_(result)
                        del result
                    if transfer is None:
                        _flush_output(output, i + 1, writer=writer)
                    if progress is not None:
                        progress.update(1)
                if transfer is not None:
                    transfer.finish()
                    transfer = None
                _flush_output(output, len(images), final=True, writer=writer)
            finally:
                if transfer is not None:
                    transfer.close()
        if output.device.type == "cuda":
            torch.cuda.current_stream(output.device).synchronize()
        log.info("TrueHDR | completed %d frame(s) | %.2fs | allocation %.2fs",
                 len(images), time.perf_counter() - started, allocation_seconds)
        return (output,)


NODE_CLASS_MAPPINGS = {"SolricksTrueHDR": SolricksTrueHDR}
NODE_DISPLAY_NAME_MAPPINGS = {"SolricksTrueHDR": "TrueHDR"}
