# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# GPU Optimizer

import functools
import importlib
import importlib.util
import sys

import torch


_FATAL_CUDA_ERRORS = ("illegal memory access", "device-side assert",
                       "launch failure", "device lost", "misaligned address",
                       "illegal instruction", "context is destroyed", "launch timeout",
                       "memory access fault", "illegal address", "gpu reset", "uncorrectable ecc")
_UNSUPPORTED_KERNEL_ERRORS = (
    "no available kernel", "no viable backend", "no suitable kernel",
    "no kernel image is available", "not implemented for", "requires compute capability",
    # Platform-level refusals (GPU generation, ROCm, Windows builds) are recognized, not bugs.
    "only supports", "is not supported", "unsupported architecture", "unsupported gpu",
)
_TRITON_SETUP_ERRORS = (
    "active drivers", "cannot find compiler", "c compiler",
    "unsupported gpu", "unsupported architecture", "ptxas error", "`ptxas` failed",
    "libdevice",
)


def _installed(name):
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError, AttributeError):
        return False


def _fatal_cuda_error(error):
    return any(token in str(error).lower() for token in _FATAL_CUDA_ERRORS)


def _candidate_error(error):
    if _fatal_cuda_error(error):
        return False
    if isinstance(error, (torch.cuda.OutOfMemoryError, NotImplementedError)):
        return True
    # Older backend APIs may report unsupported kernels as RuntimeError.
    return isinstance(error, RuntimeError) and any(
        token in str(error).lower() for token in _UNSUPPORTED_KERNEL_ERRORS)


def _triton_probe_error(error):
    if _fatal_cuda_error(error):
        return False
    if _candidate_error(error) or isinstance(error, (ImportError, OSError)):
        return True
    for module, names in (
        ("triton.compiler.errors", ("CompilationError",)),
        ("triton.runtime.errors", ("OutOfResources", "PTXASError")),
        ("triton", ("CompilationError", "OutOfResources")),
    ):
        loaded = sys.modules.get(module)
        for name in names:
            cls = getattr(loaded, name, None)
            if isinstance(cls, type) and issubclass(cls, Exception) and isinstance(error, cls):
                return True
    return isinstance(error, RuntimeError) and any(
        token in str(error).lower() for token in _TRITON_SETUP_ERRORS)


def _is_hip():
    return bool(getattr(torch.version, "hip", None))


def _capability(device):
    """NVIDIA (major, minor) for CUDA devices; (0, 0) for CPU, HIP and other backends.

    HIP reports gfx identifiers through the same API, so they must never be
    compared with NVIDIA SM levels.
    """
    if _is_hip() or getattr(device, "type", None) != "cuda":
        return (0, 0)
    try:
        major, minor = torch.cuda.get_device_capability(device)
    except (AssertionError, RuntimeError, TypeError, ValueError):
        return (0, 0)
    return (int(major), int(minor))


def _compiling():
    check = getattr(getattr(torch, "compiler", None), "is_compiling", None)
    return bool(callable(check) and check())


def _capturing(device):
    with torch.cuda.device(device):
        return torch.cuda.is_current_stream_capturing()


@functools.lru_cache(maxsize=1)
def _load_modulation_kernel():
    import triton
    import triton.language as tl

    @triton.jit(do_not_specialize=["N", "ROW", "ROWS_COUNT"])
    def modulation(H, Shift, Scale, Rows, N, ROW, ROWS_COUNT,
                   WIDTH: tl.constexpr, SHIFT_STRIDE: tl.constexpr,
                   SCALE_STRIDE: tl.constexpr, INDEXED: tl.constexpr,
                   TILE: tl.constexpr):
        i = tl.program_id(0) * TILE + tl.arange(0, TILE)
        valid = i < N
        col = i % WIDTH
        if INDEXED:
            row = tl.load(Rows + i // WIDTH, valid, other=0).to(tl.int32)
            row = tl.where(row < 0, row + ROWS_COUNT, row)
            valid = valid & (row >= 0) & (row < ROWS_COUNT)
        else:
            row = ROW
        dtype: tl.constexpr = H.dtype.element_ty
        h = tl.load(H + i, valid, other=0).to(tl.float32)
        scale = tl.load(Scale + row * SCALE_STRIDE + col, valid, other=0)
        shift = tl.load(Shift + row * SHIFT_STRIDE + col, valid, other=0)
        scale = scale.to(dtype).to(tl.float32)
        shift = shift.to(dtype).to(tl.float32)
        # Round after each operation, as in the unfused PyTorch path.
        gain = (1.0 + scale).to(dtype).to(tl.float32)
        product = (h * gain).to(dtype).to(tl.float32)
        tl.store(H + i, (product + shift).to(dtype), valid)

    return modulation



@functools.lru_cache(maxsize=1)
def _load_h3_row_kernel():
    import triton
    import triton.language as tl

    @triton.jit(do_not_specialize=["ROWS", "ROW", "TABLE_ROWS"])
    def row_modulation(H, Shift, Scale, Rows, ROWS, ROW, TABLE_ROWS,
                       WIDTH: tl.constexpr, SHIFT_STRIDE: tl.constexpr,
                       SCALE_STRIDE: tl.constexpr, INDEXED: tl.constexpr,
                       BR: tl.constexpr, BC: tl.constexpr):
        r = tl.program_id(0) * BR + tl.arange(0, BR)
        c = tl.program_id(1) * BC + tl.arange(0, BC)
        valid = (r[:, None] < ROWS) & (c[None, :] < WIDTH)
        if INDEXED:
            index = tl.load(Rows + r, r < ROWS, other=0).to(tl.int32)
            index = tl.where(index < 0, index + TABLE_ROWS, index)
            index_valid = (index >= 0) & (index < TABLE_ROWS)
            valid = valid & index_valid[:, None]
            scale = tl.load(Scale + index[:, None] * SCALE_STRIDE + c[None, :], valid, other=0)
            shift = tl.load(Shift + index[:, None] * SHIFT_STRIDE + c[None, :], valid, other=0)
        else:
            # Reuse the modulation vector across multiple rows within one CTA.
            scale = tl.load(Scale + ROW * SCALE_STRIDE + c, c < WIDTH, other=0)[None, :]
            shift = tl.load(Shift + ROW * SHIFT_STRIDE + c, c < WIDTH, other=0)[None, :]
        dtype: tl.constexpr = H.dtype.element_ty
        h = tl.load(H + r[:, None] * WIDTH + c[None, :], valid, other=0).to(tl.float32)
        scale = scale.to(dtype).to(tl.float32)
        shift = shift.to(dtype).to(tl.float32)
        gain = (1.0 + scale).to(dtype).to(tl.float32)
        product = (h * gain).to(dtype).to(tl.float32)
        tl.store(H + r[:, None] * WIDTH + c[None, :], (product + shift).to(dtype), valid)

    return row_modulation


@functools.lru_cache(maxsize=1)
def _load_h3_indexed_gate_kernel():
    import triton
    import triton.language as tl

    @triton.jit(do_not_specialize=["ROWS", "TABLE_ROWS"])
    def indexed_gate(X, Other, Gate, Indices, ROWS, TABLE_ROWS,
                     WIDTH: tl.constexpr, GATE_STRIDE: tl.constexpr,
                     BR: tl.constexpr, BC: tl.constexpr):
        r = tl.program_id(0) * BR + tl.arange(0, BR)
        c = tl.program_id(1) * BC + tl.arange(0, BC)
        index = tl.load(Indices + r, r < ROWS, other=0).to(tl.int32)
        index = tl.where(index < 0, index + TABLE_ROWS, index)
        valid = ((r[:, None] < ROWS) & (c[None, :] < WIDTH)
                 & (index[:, None] >= 0) & (index[:, None] < TABLE_ROWS))
        offset = r[:, None] * WIDTH + c[None, :]
        dtype: tl.constexpr = X.dtype.element_ty
        x = tl.load(X + offset, valid, other=0).to(tl.float32)
        other = tl.load(Other + offset, valid, other=0).to(tl.float32)
        gate = tl.load(Gate + index[:, None] * GATE_STRIDE + c[None, :], valid, other=0)
        gate = gate.to(dtype).to(tl.float32)
        # Native addcmul uses a single accumulation, unlike multiply then add.
        tl.store(X + offset, tl.fma(other, gate, x).to(dtype), valid)

    return indexed_gate

def _libdevice(tl):
    """Return the module or namespace that provides exp and erf for this Triton release."""
    for name in ("triton.language.extra.cuda.libdevice", "triton.language.extra.libdevice"):
        try:
            module = importlib.import_module(name)
        except ImportError:
            continue
        if callable(getattr(module, "exp", None)) and callable(getattr(module, "erf", None)):
            return module
    math = getattr(tl, "math", None)
    if callable(getattr(math, "exp", None)) and callable(getattr(math, "erf", None)):
        return math
    raise ImportError("Triton libdevice exp/erf is unavailable")


@functools.lru_cache(maxsize=1)
def _load_pointwise_kernel():
    import triton
    import triton.language as tl

    libdevice = _libdevice(tl)

    @triton.jit(do_not_specialize=["N", "SEQ"])
    def pointwise(X, Y, Z, Out, N, SEQ, WIDTH: tl.constexpr,
                  XB: tl.constexpr, XS: tl.constexpr, YB: tl.constexpr,
                  YS: tl.constexpr, ZB: tl.constexpr, ZS: tl.constexpr,
                  OP: tl.constexpr, TILE: tl.constexpr):
        i = tl.program_id(0) * TILE + tl.arange(0, TILE)
        valid = i < N
        col = i % WIDTH
        row = i // WIDTH
        batch, seq = row // SEQ, row % SEQ
        dtype: tl.constexpr = X.dtype.element_ty
        x = tl.load(X + batch * XB + seq * XS + col, valid, other=0).to(tl.float32)
        y = tl.load(Y + batch * YB + seq * YS + col, valid, other=0).to(tl.float32)
        if OP == 0:
            act = tl.div_rn(x, 1.0 + libdevice.exp(-x))
            value = act.to(dtype).to(tl.float32) * y
        elif OP == 1:
            act = (0.5 * x) * (1.0 + libdevice.erf(x * 0.7071067811865476))
            value = act.to(dtype).to(tl.float32) * y
        elif OP == 2:
            z = tl.load(Z + batch * ZB + seq * ZS + col, valid, other=0).to(tl.float32)
            gain = (1.0 + y).to(dtype).to(tl.float32)
            value = tl.fma(x, gain, z)
        elif OP == 3:
            z = tl.load(Z + batch * ZB + seq * ZS + col, valid, other=0).to(tl.float32)
            # Native gate * hidden is rounded before the residual addition.
            product = (y * z).to(dtype).to(tl.float32)
            value = x + product
        elif OP == 4:
            z = tl.load(Z + batch * ZB + seq * ZS + col, valid, other=0).to(tl.float32)
            gain = (1.0 + y).to(dtype).to(tl.float32)
            product = (gain * x).to(dtype).to(tl.float32)
            value = product + z
        elif OP == 5:
            gain = (1.0 + y).to(dtype).to(tl.float32)
            value = x * gain
        else:
            z = tl.load(Z + batch * ZB + seq * ZS + col, valid, other=0).to(tl.float32)
            # CUDA addcmul rounds x * y in FP32 before accumulation.
            product = (x + x * y).to(dtype).to(tl.float32)
            value = product + z
        tl.store(Out + i, value.to(dtype), valid)

    return pointwise


def _matrix_strides(tensor):
    if tensor.ndim == 2:
        return 0, 0 if tensor.shape[0] == 1 else tensor.stride(0)
    return (0 if tensor.shape[0] == 1 else tensor.stride(0),
            0 if tensor.shape[1] == 1 else tensor.stride(1))


def _pointwise_launch(kernel, op, x, y, z=None, *, out=None):
    if out is None:
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    xb, xs = _matrix_strides(x)
    yb, ys = _matrix_strides(y)
    zb, zs = _matrix_strides(z) if z is not None else (0, 0)
    tile = 256
    with torch.cuda.device(x.device):
        kernel[((x.numel() + tile - 1) // tile,)](
            x, y, x if z is None else z, out, x.numel(), x.shape[-2], x.shape[-1],
            xb, xs, yb, ys, zb, zs, op, tile, num_warps=4, enable_fp_fusion=False)
    return out
