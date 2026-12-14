# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# HDR10 Engine

from __future__ import annotations

import math

import torch


REFERENCE_WHITE = 203.0
TRANSFERS = ("sRGB", "BT.709 / gamma 2.4")
SOURCE_FORMATS = ("SDR (sRGB)", "SDR (BT.709)", "HDR10 (BT.2020 PQ)")


def resolve_source(source_format: str) -> str:
    if source_format not in SOURCE_FORMATS:
        raise ValueError(f"Unknown source format: {source_format}")
    return source_format


def pq_encode(nits: torch.Tensor) -> torch.Tensor:
    x = (nits / 10000).clamp(0, 1).pow(2610 / 16384)
    return ((3424 / 4096 + (2413 / 128) * x) /
            (1 + (2392 / 128) * x)).pow(2523 / 32)


def pq_decode(signal: torch.Tensor) -> torch.Tensor:
    x = signal.clamp(0, 1).pow(32 / 2523)
    return 10000 * ((x - 3424 / 4096).clamp_min(0) /
                    (2413 / 128 - (2392 / 128) * x)).pow(16384 / 2610)


def _linear(x: torch.Tensor, transfer: str) -> torch.Tensor:
    if transfer == "sRGB":
        return torch.where(x <= .04045, x / 12.92, ((x + .055) / 1.055).pow(2.4))
    if transfer == "BT.709 / gamma 2.4":
        return x.pow(2.4)
    raise ValueError(f"Unknown SDR transfer: {transfer}")


@torch.inference_mode()
def expand_sdr(frame: torch.Tensor, peak_nits: float = 1000,
               transfer: str = "sRGB") -> torch.Tensor:
    if frame.ndim != 3 or frame.shape[-1] != 3 or min(frame.shape[:2]) < 1:
        raise ValueError("Expected HWC RGB")
    if not math.isfinite(peak_nits) or not 400 <= peak_nits <= 2000:
        raise ValueError("peak_nits must be between 400 and 2000")
    if not frame.is_floating_point():
        raise TypeError("Expected floating-point SDR RGB")
    x = _linear(torch.nan_to_num(frame.float(), nan=0., posinf=1., neginf=0.).clamp(0, 1), transfer)
    matrix = x.new_tensor(((.627404, .329283, .043313),
                           (.069097, .919540, .011362),
                           (.016391, .088013, .895595)))
    rgb = (x @ matrix.T).clamp_min(0)
    y = (rgb * rgb.new_tensor((.2627, .6780, .0593))).sum(-1, keepdim=True)
    t = ((y - .60) / .40).clamp(0, 1)
    gain = REFERENCE_WHITE + (peak_nits - REFERENCE_WHITE) * t.square() * (3 - 2 * t)
    rgb = rgb * gain
    return rgb * (peak_nits / rgb.amax(-1, keepdim=True).clamp_min(1e-6)).clamp(max=1)


@torch.inference_mode()
def to_hdr10(frame: torch.Tensor, peak_nits: float = 1000,
             transfer: str = "sRGB") -> torch.Tensor:
    return pq_encode(expand_sdr(frame, peak_nits, transfer)).contiguous()
