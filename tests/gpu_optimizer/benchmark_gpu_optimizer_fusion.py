# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# GPU Optimizer

"""CUDA microbenchmarks of the fusion paths; not full-model inference benchmarks."""

import argparse
import os
import statistics
import sys
import types
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
COMFY = Path(os.environ.get('SOLRICKS_COMFY_DIR', str(ROOT.parent.parent)))
sys.path.insert(0, str(COMFY))
sys.path.insert(0, str(ROOT / 'nodes'))

from gpu_optimizer.fusion import _PointwiseFusion, flux, h3, kernels, krea, qwen, unet, zimage


def timing(fn, repeat):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(repeat):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        out = fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
        del out
    return statistics.median(times)


def equal(a, b):
    if isinstance(a, tuple):
        return isinstance(b, tuple) and len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    return isinstance(b, torch.Tensor) and a.shape == b.shape and a.dtype == b.dtype and torch.equal(a, b)


def cases(x, y):
    identity = torch.nn.Identity()
    silu = torch.nn.SiLU()
    pair = torch.cat((x, y), dim=-1)
    width = x.shape[-1]
    params = torch.cat((x[:, 0], y[:, 0], x[:, -1]), dim=-1)
    shift, scale, gate = (p.unsqueeze(1) for p in params.chunk(3, dim=-1))
    block = types.SimpleNamespace(gate_fn=silu)
    yield 'FLUX SwiGLU (split)', lambda: silu(x).mul_(y), lambda run: flux._silu(block, run, None, pair)
    yak = types.SimpleNamespace(act_fn=silu, gate_proj=identity, up_proj=lambda _: y, down_proj=identity)
    yield 'FLUX YakMLP', lambda: silu(x) * y, lambda run: flux._yak(yak, run, None, x)
    single = types.SimpleNamespace(yak_mlp=True, mlp_act=silu, mlp_hidden_dim_first=2 * width)
    yield 'FLUX single stream', lambda: silu(y) * x, lambda run: flux._single(single, run, None, pair)
    krea_block = types.SimpleNamespace(gate=identity, up=lambda _: y, down=identity)
    yield 'Krea 2', lambda: F.silu(x).mul_(y), lambda run: krea._swiglu(krea_block, run, None, x)
    try:
        from comfy.ldm.lumina.model import clamp_fp16
    except (ImportError, OSError) as error:
        print(f'Z-Image / Ideogram 4: SKIP (ComfyUI Lumina API unavailable: {error})')
    else:
        yield 'Z-Image / Ideogram 4 (shared)', lambda: clamp_fp16(F.silu(x) * y), lambda run: zimage._gating(None, run, None, x, y)
    yield 'Qwen-Image modulation', lambda: (torch.addcmul(shift, x, 1 + scale), gate), lambda run: qwen._modulate(None, run, None, x, params)
    qwen_block = types.SimpleNamespace(fused=False, gate_layer=identity, proj=lambda _: y, out=identity)
    yield 'Qwen-Image 2.1 (unfused)', lambda: F.silu(x) * y, lambda run: qwen._swiglu(qwen_block, run, None, x)
    unet_block = types.SimpleNamespace(proj=lambda _: pair)
    yield 'SD 1.5 / SDXL (shared GEGLU)', lambda: x * F.gelu(y), lambda run: unet._geglu(unet_block, run, None, x)


def report(label, native, candidate, runtime, repeat):
    ref = native()
    try:
        exact = equal(ref, candidate())
        base_ms = timing(native, repeat)
        fused_ms = timing(candidate, repeat)
    except Exception as error:
        if not kernels._triton_probe_error(error):
            raise
        print(f'{label}: candidate unavailable ({error})')
        exact, base_ms, fused_ms = False, None, None
    if not equal(ref, runtime()) or not equal(ref, runtime()):
        raise AssertionError(f'{label}: runtime output differs from native')
    if base_ms is not None:
        print(f'{label}: raw exact={exact}; native={base_ms:.4f} ms; candidate={fused_ms:.4f} ms; '
              f'raw speedup={base_ms / max(fused_ms, 1e-9):.3f}x; runtime exact=True', end='; ')
    else:
        print(f'{label}: runtime exact=True', end='; ')


def benchmark_images(x, y, repeat):
    try:
        kernel = kernels._load_pointwise_kernel()
    except Exception as error:
        if not kernels._triton_probe_error(error):
            raise
        print(f'Image pointwise: SKIP ({error})')
        return
    for label, native, adapter in cases(x, y):
        state = _PointwiseFusion(label, x.device, kernel)

        def raw(op, reference, a, b, c=None):
            return kernels._pointwise_launch(kernel, op, a, b, c)

        report(label, native, lambda: adapter(raw), lambda: adapter(state), repeat)
        print(f'policy={"fused" if state.calls else "native"}')


def benchmark_h3(x, repeat):
    x = x.flatten(0, 1)
    shift = torch.randn(4, x.shape[-1], dtype=x.dtype, device=x.device)
    scale = torch.randn_like(shift)

    def native(h, shift, scale, segments):
        for a, b, row in segments:
            h[a:b].mul_(1.0 + scale[row].to(h.dtype)).add_(shift[row].to(h.dtype))
        return h

    try:
        kernel = kernels._load_modulation_kernel()
    except Exception as error:
        if not kernels._triton_probe_error(error):
            raise
        print(f'H3 modulation: SKIP ({error})')
        return
    for label, row in (('scalar', 0), ('indexed', torch.arange(x.shape[0], device=x.device) % 4)):
        state = h3._H3Fusion(native, kernel, x.device)
        segments = [(0, x.shape[0], row)]

        def raw():
            out = x.clone()
            state._launch(out, shift, scale, row)
            return out

        report(f'H3 Video / Image (shared, {label})', lambda: native(x.clone(), shift, scale, segments),
               raw, lambda: state(x.clone(), shift, scale, segments), repeat)
        print(f'policy={"fused" if state.calls else "native"} (includes clone in both timings)')


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tokens', type=int, default=1024)
    parser.add_argument('--width', type=int, default=1024)
    parser.add_argument('--repeat', type=int, default=20)
    args = parser.parse_args()
    if (args.tokens < 2 or args.width < 8 or args.width % 8 or args.width > 16384
            or args.tokens * args.width < 8192 or args.tokens * args.width > 8 * 1024**2
            or args.repeat < 1):
        parser.error('Use a positive repeat count and an 8-aligned width; tokens * width must be 8192–8388608.')
    if not torch.cuda.is_available() or torch.version.hip or not kernels._installed('triton'):
        print('NVIDIA CUDA and Triton required. No GPU measurements collected.', file=sys.stderr)
        return 2
    import triton
    torch.manual_seed(42)
    device = torch.device('cuda', torch.cuda.current_device())
    print(f'{torch.cuda.get_device_name(device)} | Torch {torch.__version__} | Triton {triton.__version__}')
    print('Synthetic tensor microbenchmarks only. Projection weights and complete workflows are not measured.')
    print('FLUX 3 and fused Qwen-Image 2.1 projections retain their existing native kernels.')
    for dtype in (torch.float16, torch.bfloat16):
        if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
            print('BF16: SKIP (unsupported)')
            continue
        x = torch.randn(2, args.tokens, args.width, device=device, dtype=dtype)
        y = torch.randn_like(x)
        print(f'\n{dtype} {tuple(x.shape)}; median of {args.repeat} CUDA event measurements')
        benchmark_h3(x, args.repeat)
        benchmark_images(x, y, args.repeat)
    return 0


if __name__ == '__main__':
    sys.exit(main())
