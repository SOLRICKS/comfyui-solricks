# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS

"""Opt-in sampler profiler. The normal inference path never starts a profiler."""

import logging
import threading
import sys
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar

import torch

if __package__:
    from .fusion.kernels import _fatal_cuda_error
else:
    from fusion.kernels import _fatal_cuda_error

log = logging.getLogger("GPUOptimizer")
_lock = threading.Lock()
_PHASES = ContextVar("solricks_cuda_phases", default=None)
_MAX_PHASE_EVENTS = 8192


def active():
    return _PHASES.get() is not None


@contextmanager
def phase(name):
    state = _PHASES.get()
    if state is None or len(state[1]) >= _MAX_PHASE_EVENTS or state[2]:
        yield
        return
    device, events = state[:2]
    try:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record(torch.cuda.current_stream(device))
    except (RuntimeError, ValueError, AttributeError) as error:
        if _fatal_cuda_error(error):
            raise
        state[2] = True
        log.warning("[GPU Optimizer] CUDA phase profiler unavailable: %s", error)
        yield
        return
    try:
        yield
    finally:
        sampling_failed = sys.exc_info()[0] is not None
        try:
            end.record(torch.cuda.current_stream(device))
            events.append((name, start, end))
        except (RuntimeError, ValueError, AttributeError) as error:
            if not sampling_failed and _fatal_cuda_error(error):
                raise
            state[2] = True
            log.warning("[GPU Optimizer] CUDA phase event unavailable: %s", error)


@contextmanager
def phase_scope(device):
    # No Kineto, worker-thread registration or global torch hooks.
    if not _lock.acquire(blocking=False):
        log.warning("[GPU Optimizer] Runtime profile already active; skipped")
        yield
        return
    state = [device, [], False]
    token = _PHASES.set(state)
    try:
        _memory_snapshot(device)
        log.info("[GPU Optimizer] H3 CUDA phase profiler: enabled (Kineto-free)")
        try:
            yield
        finally:
            sampling_failed = sys.exc_info()[0] is not None
            if not sampling_failed:
                try:
                    if state[1]:
                        # One synchronization at the end, not at each block.
                        torch.cuda.synchronize(device)
                        totals = defaultdict(float)
                        counts = defaultdict(int)
                        for name, start, end in state[1]:
                            totals[name] += start.elapsed_time(end)
                            counts[name] += 1
                        total = sum(totals.values())
                        log.info("[GPU Optimizer] Profile H3 CUDA phase sums (stream elapsed, not exclusive kernel time): %.2f ms", total)
                        for name, value in sorted(totals.items(), key=lambda item: item[1], reverse=True):
                            log.info("[GPU Optimizer] Profile phase: %.2f ms | %.1f%% | %d calls | %s",
                                     value, 100 * value / max(total, 1e-9), counts[name], name)
                    else:
                        log.warning("[GPU Optimizer] Profile: no H3 CUDA phase events recorded")
                    if state[2] or len(state[1]) >= _MAX_PHASE_EVENTS:
                        log.warning("[GPU Optimizer] Profile report is partial")
                    _memory_snapshot(device)
                except Exception as error:
                    if _fatal_cuda_error(error):
                        raise
                    log.warning("[GPU Optimizer] CUDA phase profile report unavailable: %s", error)
    finally:
        _PHASES.reset(token)
        _lock.release()



def category(name):
    name = name.lower()
    if any(x in name for x in ("memcpy", "memset", "copy_", "aten::to", "transfer")):
        return "transfer / copy"
    if any(x in name for x in ("attention", "flash", "fmha", "sageattn", "sdpa", "qk_int_sv", "qk_int8", "sage_attention")):
        return "attention"
    if any(x in name for x in ("gemm", "matmul", "cublas", "cutlass", "convrot", "w4a", "w6a", "int8_mm", "aten::mm", "aten::linear", "aten::addmm", "aten::bmm")):
        return "GEMM / linear"
    if any(x in name for x in ("norm", "silu", "gelu", "swiglu", "geglu", "modulation", "rope")):
        return "normalization / activation"
    if "launchkernel" in name or "launch_kernel" in name:
        return "CPU kernel launch"
    return "other / unclassified"


def report(prof):
    totals = defaultdict(float)
    launches = 0.0
    top = defaultdict(float)
    for event in prof.events():
        name = event.name
        if str(event.device_type).endswith("CUDA"):
            elapsed = float(event.device_time_total)
            if elapsed > 0:
                totals[category(name)] += elapsed
                top[name] += elapsed
        elif category(name) == "CPU kernel launch":
            launches += float(event.self_cpu_time_total)
    log.info("[GPU Optimizer] Profile device event sums (overlap possible; not wall time): %s",
             " | ".join(f"{name}={value / 1000:.2f} ms" for name, value in sorted(totals.items())) or "no CUDA events")
    log.info("[GPU Optimizer] Profile CPU kernel launch self time: %.2f ms", launches / 1000)
    for name, value in sorted(top.items(), key=lambda item: item[1], reverse=True)[:8]:
        log.info("[GPU Optimizer] Profile kernel: %.2f ms | %s", value / 1000, name)


def _memory_snapshot(device):
    if device is None:
        return
    try:
        log.info("[GPU Optimizer] Profile memory snapshot: allocated=%.1f MiB | reserved=%.1f MiB",
                 torch.cuda.memory_allocated(device) / 2**20, torch.cuda.memory_reserved(device) / 2**20)
    except (RuntimeError, ValueError, AttributeError) as error:
        if _fatal_cuda_error(error):
            raise
        log.warning("[GPU Optimizer] Profile memory snapshot unavailable: %s", error)


@contextmanager
def scope(enabled, device=None, *, h3=False):
    if not enabled:
        yield
        return
    if h3 and device is not None and device.type == "cuda":
        with phase_scope(device):
            yield
        return
    if not _lock.acquire(blocking=False):
        log.warning("[GPU Optimizer] Runtime profile already active; skipped")
        yield
        return
    try:
        try:
            _memory_snapshot(device)
            prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                     torch.profiler.ProfilerActivity.CUDA],
                                          record_shapes=False, profile_memory=False, with_stack=False)
            prof.start()
        except Exception as error:
            if _fatal_cuda_error(error):
                raise
            log.warning("[GPU Optimizer] Runtime profiler unavailable: %s", error)
            yield
            return
        try:
            yield
        finally:
            # Never rerun or mask an exception from the sampler for a diagnostic report.
            sampling_failed = sys.exc_info()[0] is not None
            try:
                prof.stop()
                report(prof)
                _memory_snapshot(device)
            except Exception as error:
                if not sampling_failed and _fatal_cuda_error(error):
                    raise
                log.exception("[GPU Optimizer] Runtime profile report unavailable")
    finally:
        _lock.release()
