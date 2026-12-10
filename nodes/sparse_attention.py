# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS

"""Experimental content-selected block attention with FlexAttention and SDPA candidates."""

import math
import logging
import functools
import inspect
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import torch
import torch.nn.functional as F

if __package__:
    from .fusion.kernels import _installed, _fatal_cuda_error, _triton_probe_error
else:
    from fusion.kernels import _installed, _fatal_cuda_error, _triton_probe_error


MODE = "Sparse"
BLOCK = 128
MIN_TOKENS = 2048
MAX_TOKENS = 16384
SCRATCH_LIMIT = 64 * 1024**2
log = logging.getLogger("GPUOptimizer")


@dataclass
class _Stats:
    calls: int = 0
    dense_pairs: int = 0
    selected_pairs: int = 0


_active_stats = ContextVar("solricks_sparse_stats", default=None)


@contextmanager
def scope(enabled, summary: list[str] | None = None):
    if not enabled:
        yield
        return
    stats = _Stats()
    token = _active_stats.set(stats)
    try:
        yield
    finally:
        _active_stats.reset(token)
        if summary is not None:
            summary.append(f"Sparse: {stats.calls} accepted calls")
        if stats.calls:
            log.debug("[GPU Optimizer] Sparse experimental: %d accepted cached calls; "
                     "%.2f%% of dense token pairs (including 5 query checks; excludes probe and selection costs)",
                     stats.calls, 100 * stats.selected_pairs / stats.dense_pairs)
        else:
            log.debug("[GPU Optimizer] Sparse experimental: no cached sparse calls accepted")


def record(q, heads, reshape, divisor=4):
    stats = _active_stats.get()
    if stats is None:
        return
    b, n = q.shape[0], q.shape[2 if reshape else 1]
    count = math.ceil(n / BLOCK)
    keep = max(4, math.ceil(count / divisor))
    stats.calls += 1
    stats.dense_pairs += b * heads * n * n
    # Count padded tiles conservatively; the tail keys are masked.
    stats.selected_pairs += b * heads * (count * BLOCK * keep * BLOCK + 5 * n)


def supported(q, k, v, heads, reshape):
    if (not all(type(t) is torch.Tensor for t in (q, k, v))
            or q.shape != k.shape or q.shape != v.shape or torch.is_grad_enabled()
            or any(t.device != q.device or t.dtype != q.dtype for t in (k, v))
            or type(heads) is not int or heads < 1
            or q.ndim != (4 if reshape else 3)):
        return False
    if (reshape and q.shape[1] != heads) or (not reshape and q.shape[-1] % heads):
        return False
    if torch.is_autocast_enabled() or q.dtype not in (torch.float16, torch.bfloat16):
        return False
    if reshape:
        b, h, n, d = q.shape
    else:
        b, n, width = q.shape
        h, d = heads, width // heads
    if not (b > 0 and h > 0 and MIN_TOKENS <= n <= MAX_TOKENS and d in (64, 128)):
        return False
    count = math.ceil(n / BLOCK)
    keep = max(4, math.ceil(count / 4))
    return (2 * b * h * keep * BLOCK * d * q.element_size() <= SCRATCH_LIMIT
            and 4 * b * h * count * count <= SCRATCH_LIMIT)


def _close(reference, candidate):
    """Approximate mode only: bounded global and per-token RMS on observed outputs."""
    if (not isinstance(candidate, torch.Tensor) or reference.shape != candidate.shape
            or reference.dtype != candidate.dtype or reference.device != candidate.device):
        return False
    a, b = reference.float(), candidate.float()
    if not bool(torch.isfinite(a).all() and torch.isfinite(b).all()):
        return False
    error = (a - b).square().mean(dim=-1).sqrt()
    signal = a.square().mean(dim=-1).sqrt().clamp_min(0.05)
    global_error = error.square().mean().sqrt()
    global_signal = signal.square().mean().sqrt()
    return bool(global_error <= 0.05 * global_signal and (error <= 0.10 * signal).all())


def _pad_tokens(tensor, block):
    tail = tensor.shape[-2] % block
    return F.pad(tensor, (0, 0, 0, block - tail)) if tail else tensor


def _selected_blocks(qb, kb, valid_tokens, block, keep):
    # Compute the small block score grid once instead of launching a separate
    # matmul/topk sequence for every gathered query group.
    count = qb.shape[-3]
    if 4 * math.prod(qb.shape[:-3]) * count * count > SCRATCH_LIMIT:
        raise NotImplementedError("Sparse block scores exceed scratch budget")
    qs = qb.mean(dim=-2, dtype=torch.float32)
    ks = kb.mean(dim=-2, dtype=torch.float32)
    tail = valid_tokens % block
    if tail:
        qs[..., -1, :].mul_(block / tail)
        ks[..., -1, :].mul_(block / tail)
    scores = qs @ ks.transpose(-2, -1)
    local = torch.arange(count, device=qb.device).view(*([1] * (scores.ndim - 2)), count, 1)
    local = local.expand(*scores.shape[:-1], 1)
    # Always include the aligned block; other tiles are selected by content.
    scores.scatter_(-1, local, float("-inf"))
    return torch.cat((local, scores.topk(keep - 1, dim=-1).indices), dim=-1)


def _blocks(q, k, v, scale, block=BLOCK, keep=None):
    """q/k/v: [batch, heads, tokens, dim]. No dense token-by-token score matrix."""
    b, h, n, d = q.shape
    count = math.ceil(n / block)
    keep = max(4, math.ceil(count / 4)) if keep is None else keep
    batch = b * h
    qb, kb, vb = (_pad_tokens(t, block).reshape(batch, count, block, d) for t in (q, k, v))
    if not 1 <= keep <= count:
        raise ValueError("Invalid sparse tile count")
    per_group = 2 * batch * keep * block * d * q.element_size()
    if per_group > SCRATCH_LIMIT:
        raise NotImplementedError("Sparse gather exceeds scratch budget")
    groups = min(4, max(1, SCRATCH_LIMIT // per_group))
    chosen_blocks = _selected_blocks(qb, kb, n, block, keep)
    out = torch.empty_like(qb)
    ids = torch.arange(batch, device=q.device)[:, None, None]
    offsets = torch.arange(block, device=q.device) if n % block else None
    for start in range(0, count, groups):
        end = min(start + groups, count)
        size = end - start
        chosen = chosen_blocks[:, start:end]
        keys = kb[ids, chosen].reshape(batch * size, 1, keep * block, d)
        values = vb[ids, chosen].reshape(batch * size, 1, keep * block, d)
        queries = qb[:, start:end].reshape(batch * size, 1, block, d)
        # Padded keys must never participate in softmax normalization.
        if offsets is None:
            result = F.scaled_dot_product_attention(queries, keys, values, dropout_p=0.0, scale=scale)
        else:
            mask = (chosen[..., None] * block + offsets < n).reshape(batch * size, 1, 1, keep * block)
            result = F.scaled_dot_product_attention(queries, keys, values, attn_mask=mask, dropout_p=0.0, scale=scale)
        out[:, start:end] = result.reshape(batch, size, block, d)
        del keys, values, queries, result
    return out.reshape(b, h, count * block, d)[..., :n, :]


def flex_available():
    return callable(getattr(torch, "compile", None)) and _installed("triton")


def _full_block_mask(q, k, divisor, mask_type, valid_tokens=None):
    b, h, n, d = q.shape
    valid_tokens = n if valid_tokens is None else valid_tokens
    count = n // BLOCK
    keep = max(4, math.ceil(count / divisor))
    qb, kb = (t.reshape(b, h, count, BLOCK, d) for t in (q, k))
    chosen = _selected_blocks(qb, kb, valid_tokens, BLOCK, keep).to(torch.int32)
    # BlockMask requires the full grid dimensions, even though only the first
    # keep indices of each query block are visited. All selected tiles are full
    # except the final key tile when the input length is not block-aligned.
    full_counts = torch.full((b, h, count), keep, dtype=torch.int32, device=q.device)
    if valid_tokens == n:
        full_indices = F.pad(chosen, (0, count - keep)).contiguous()
        return mask_type.from_kv_blocks(torch.zeros_like(full_counts), torch.zeros_like(full_indices),
                                        full_counts, full_indices, BLOCK_SIZE=BLOCK,
                                        seq_lengths=(n, n), compute_q_blocks=False)
    partial_counts = (chosen == count - 1).sum(dim=-1, dtype=torch.int32)
    # The last index sorts to the end of the selected full block list. Counts
    # exclude it; the partial list applies the real-token mask to that block.
    full_indices = F.pad(chosen.sort(dim=-1).values, (0, count - keep)).contiguous()
    partial_indices = torch.zeros_like(full_indices)
    partial_indices[..., 0] = count - 1

    def valid_key(b, h, q_idx, kv_idx):
        return kv_idx < valid_tokens

    return mask_type.from_kv_blocks(partial_counts.contiguous(), partial_indices,
                                    (full_counts - partial_counts).contiguous(), full_indices,
                                    BLOCK_SIZE=BLOCK, mask_mod=valid_key,
                                    seq_lengths=(n, n), compute_q_blocks=False)


@functools.lru_cache(maxsize=1)
def _compiled_flex():
    from torch.nn.attention.flex_attention import BlockMask, flex_attention

    params = inspect.signature(BlockMask.from_kv_blocks).parameters
    if not {"seq_lengths", "compute_q_blocks"} <= set(params):
        raise NotImplementedError("Unsupported FlexAttention BlockMask API")
    return BlockMask, torch.compile(flex_attention, backend="inductor", fullgraph=True,
                                   dynamic=False, options={"triton.cudagraphs": False})


def _flex_blocks(q, k, v, scale, divisor):
    if q.device.type != "cuda" or not flex_available():
        raise NotImplementedError("Compiled FlexAttention requires CUDA and Triton")
    if any(t.stride(-1) != 1 for t in (q, k, v)):
        raise NotImplementedError("FlexAttention requires contiguous head dimensions")
    try:
        mask_type, compiled = _compiled_flex()
        valid_tokens = q.shape[-2]
        q, k, v = (_pad_tokens(t, BLOCK) for t in (q, k, v))
        mask = _full_block_mask(q, k, divisor, mask_type, valid_tokens)
        return compiled(q, k, v, block_mask=mask, scale=scale)[..., :valid_tokens, :]
    except Exception as error:
        if _fatal_cuda_error(error):
            raise
        compiler_errors = {"BackendCompilerFailed", "Unsupported", "InductorError", "CppCompileError"}
        if (_triton_probe_error(error) or
                (type(error).__module__.startswith(("torch._dynamo", "torch._inductor"))
                 and type(error).__name__ in compiler_errors)):
            raise NotImplementedError("Sparse FlexAttention backend unavailable") from error
        raise


def _run(q, k, v, heads, mask, skip_reshape, skip_output_reshape, scale, backend, divisor):
    if mask is not None or not supported(q, k, v, heads, skip_reshape):
        raise NotImplementedError("Sparse attention layout unsupported")
    if not skip_reshape:
        b, n, width = q.shape
        q, k, v = (t.reshape(b, n, heads, width // heads).transpose(1, 2) for t in (q, k, v))
    b, h, n, d = q.shape
    out = _blocks(q, k, v, scale) if backend == "sdpa" else _flex_blocks(q, k, v, scale, divisor)
    # The cache covers layouts, not content: recheck representative queries every call.
    indices = torch.tensor([0, n // 4, n // 2, 3 * n // 4, n - 1], device=q.device)
    sample = F.scaled_dot_product_attention(q.index_select(2, indices), k, v,
                                            dropout_p=0.0, scale=scale)
    if not _close(sample, out.index_select(2, indices)):
        raise NotImplementedError("Sparse sampled output exceeds error budget")
    return out if skip_output_reshape else out.transpose(1, 2).reshape(b, n, h * d)


def attention(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False,
              skip_output_reshape=False, **kwargs):
    return _run(q, k, v, heads, mask, skip_reshape, skip_output_reshape, kwargs.get("scale"), "sdpa", 4)


def flex_quarter(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False,
                 skip_output_reshape=False, **kwargs):
    return _run(q, k, v, heads, mask, skip_reshape, skip_output_reshape, kwargs.get("scale"), "flex", 4)


def flex_half(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False,
              skip_output_reshape=False, **kwargs):
    return _run(q, k, v, heads, mask, skip_reshape, skip_output_reshape, kwargs.get("scale"), "flex", 2)


def divisor_for(candidate):
    if candidate is flex_half:
        return 2
    if candidate is attention or candidate is flex_quarter:
        return 4
    return None
