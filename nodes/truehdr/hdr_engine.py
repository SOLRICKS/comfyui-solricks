# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# HDR Engine

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

import torch.nn.functional as F


VERSION = "0.2.0"


@dataclass(frozen=True)
class Profile:
    black: float
    white: float
    contrast: float
    broad: float
    local: float
    micro: float
    saturation: float
    warmth: float


PROFILES = {
    "Natural": Profile(.012, .99, .10, .27, .62, .95, .07, .004),
    "Strong": Profile(.025, .965, .22, .62, 1.35, 2.20, .15, .008),
    "Cinematic": Profile(.021, .975, .17, .48, 1.00, 1.50, .09, .009),
}


def _mean(x: torch.Tensor, radius: int) -> torch.Tensor:
    if radius <= 0:
        return x
    k = 2 * radius + 1
    x = F.avg_pool2d(F.pad(x, (radius, radius, 0, 0), mode="replicate"), (1, k), stride=1)
    return F.avg_pool2d(F.pad(x, (0, 0, radius, radius), mode="replicate"), (k, 1), stride=1)


def _guided(x: torch.Tensor, radius: int, epsilon: float, scale: int) -> torch.Tensor:
    h, w = x.shape[-2:]
    size = (max(1, math.ceil(h / scale)), max(1, math.ceil(w / scale)))
    small = x if size == (h, w) else F.interpolate(x, size=size, mode="area")
    mean = _mean(small, radius)
    variance = (_mean(small.square(), radius) - mean.square()).clamp_min(0)
    a = variance / (variance + epsilon)
    b = mean * (1 - a)
    a, b = _mean(a, radius), _mean(b, radius)
    if size != (h, w):
        a = F.interpolate(a, size=(h, w), mode="bilinear", align_corners=False)
        b = F.interpolate(b, size=(h, w), mode="bilinear", align_corners=False)
    return a * x + b


def _limited(band: torch.Tensor, gain: float, limit: float, threshold: float) -> torch.Tensor:
    magnitude = band.abs()
    gate = magnitude / (magnitude + threshold)
    return limit * torch.tanh(band * gain * gate / limit)


def _smoothstep(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    z = ((x - lo) / (hi - lo)).clamp(0, 1)
    return z.square() * (3 - 2 * z)


def _exposure_guard(y: torch.Tensor) -> torch.Tensor:
    h, w = y.shape[-2:]
    sample = F.adaptive_avg_pool2d(y, (min(h, 64), min(w, 64))).flatten()
    q = torch.quantile(sample, y.new_tensor([.10, .50, .95]))
    bright = _smoothstep(q[2], .76, .90)
    spread = _smoothstep(q[2] - q[0], .48, .72)
    return bright * torch.maximum(spread, _smoothstep(q[1], .58, .78))


def _contrast_guard(y: torch.Tensor) -> torch.Tensor:
    h, w = y.shape[-2:]
    sample = F.adaptive_avg_pool2d(y, (min(h, 64), min(w, 64))).flatten()
    q = torch.quantile(sample, y.new_tensor([.10, .90]))
    spread = _smoothstep(q[1] - q[0], .35, .70)
    return 1 - .45 * spread


def _shadow_floor(y: torch.Tensor) -> torch.Tensor:
    return y * (.90 - .90 * _smoothstep(y, .12, .32))


def _highlight_room(y: torch.Tensor) -> torch.Tensor:
    return 1 - _smoothstep(y, .58, .82)


def _tone(y: torch.Tensor, p: Profile, amount: float) -> torch.Tensor:
    black = p.black * amount
    white = 1 - (1 - p.white) * amount
    z = ((y - black) / max(.30, white - black)).clamp(0, 1)
    z = z + p.contrast * amount * z * (1 - z) * (2 * z - 1)
    return z * (1 - .10 * amount) + y * (.10 * amount)


@torch.inference_mode()
def enhance_frame(frame: torch.Tensor, mode: str = "Natural", strength: float = 1.0) -> torch.Tensor:
    p = PROFILES[mode]
    strength = float(strength)
    if not math.isfinite(strength) or not 0 <= strength <= 2:
        raise ValueError("strength must be finite and between 0 and 2")
    if frame.ndim != 3 or frame.shape[-1] != 3 or min(frame.shape[:2]) < 1:
        raise ValueError("Expected a non-empty HWC RGB frame")
    frame = torch.nan_to_num(frame.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0, 1)
    if strength == 0:
        return frame.contiguous()
    x = frame.permute(2, 0, 1).unsqueeze(0)
    r, g, b = x.unbind(1)
    y = (r * .2126 + g * .7152 + b * .0722).unsqueeze(1)
    h, w = y.shape[-2:]
    mid_scale = max(1, round(min(h, w) / 360))
    broad_scale = max(2, round(min(h, w) / 120))
    micro = _mean(y, 1)
    mid = _guided(y, 4, .005, mid_scale)
    broad = _guided(y, 8, .018, broad_scale)
    amount = min(strength, 1.0)
    extra = max(0.0, strength - 1.0)
    detail_strength = strength if strength <= 1 else 1 + .55 * extra
    tone = _tone(y, p, amount)
    tone = tone + extra * .07 * tone * (1 - tone) * (2 * tone - 1)
    tone = torch.lerp(y, tone, _contrast_guard(y))
    guard = _exposure_guard(y)
    room = _highlight_room(y)
    change = tone - y
    tone = y + change.clamp_min(0) * (1 - guard) * room + change.clamp_max(0) * (1 - .55 * guard)
    coarse = _limited(mid - broad, p.broad * detail_strength, .075, .007)
    del broad
    local = _limited(micro - mid, p.local * detail_strength, .065, .004)
    del mid
    fine = _limited(y - micro, p.micro * detail_strength, .065, .003)
    del micro
    protection = (4 * y * (1 - y)).clamp(0, 1).sqrt()
    headroom = (4 * tone * (1 - tone)).clamp(0, 1).sqrt()
    coarse.add_(local).add_(fine).mul_(protection).mul_(headroom)
    del local, fine, headroom
    detail = coarse
    detail = detail.clamp_min(0) * room + detail.clamp_max(0)
    out_y = torch.maximum((tone + detail).clamp(0, 1), _shadow_floor(y))
    del coarse, detail, tone, guard, room, change
    preserve = _smoothstep(y, .80, .97)
    out_y = torch.lerp(out_y, y, preserve)
    chroma = x - y
    span = x.amax(1, keepdim=True) - x.amin(1, keepdim=True)
    sat = 1 + (p.saturation * amount + .025 * extra) * (1 - .85 * span)
    sat = 1 + (sat - 1) * _smoothstep(y, .035, .20)
    brightness = 1 + .65 * ((out_y / y.clamp_min(.035)).clamp(.80, 1.22) - 1)
    chroma = chroma * sat * brightness
    warm = p.warmth * amount * protection * (span / .13).clamp(0, 1)
    # Zero-luma warmth vector (Rec.709).
    chroma = chroma + torch.cat((warm, -warm * .1963, -warm), dim=1)
    pos = chroma.amax(1, keepdim=True).clamp_min(1e-6)
    neg = (-chroma.amin(1, keepdim=True)).clamp_min(1e-6)
    gamut = torch.minimum((1 - out_y) / pos, out_y / neg).clamp(0, 1)
    result = torch.lerp(out_y + chroma * gamut, x, preserve).clamp(0, 1)
    return result.squeeze(0).permute(1, 2, 0).contiguous()


@dataclass(frozen=True)
class TemporalState:
    rgb: torch.Tensor
    correction: torch.Tensor
    activity: torch.Tensor
    extrema: torch.Tensor
    shape: tuple[int, int]

    def to(self, device: torch.device) -> TemporalState:
        return TemporalState(self.rgb.to(device), self.correction.to(device),
                             self.activity.to(device), self.extrema.to(device), self.shape)


def _luma(x: torch.Tensor) -> torch.Tensor:
    return .2126 * x[:, 0:1] + .7152 * x[:, 1:2] + .0722 * x[:, 2:3]


@torch.inference_mode()
def stabilize_frame(frame: torch.Tensor, enhanced: torch.Tensor,
                    state: TemporalState | None = None, strength: float = 1.0
                    ) -> tuple[torch.Tensor, TemporalState | None]:
    if strength == 0:
        return enhanced, None
    h, w = frame.shape[:2]
    long_side = min(256, max(64, math.ceil(max(h, w) / 8)))
    scale = max(1.0, max(h, w) / long_side)
    size = (max(1, round(h / scale)), max(1, round(w / scale)))
    x = torch.nan_to_num(frame.float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0, 1).permute(2, 0, 1).unsqueeze(0)
    out = enhanced.permute(2, 0, 1).unsqueeze(0)
    rgb = F.adaptive_avg_pool2d(x, size)
    y = _luma(x)
    delta = _luma(out) - y
    correction = F.adaptive_avg_pool2d(delta, size)
    activity = F.adaptive_avg_pool2d((y - _mean(y, 1)).abs(), size)
    extrema = torch.cat((F.adaptive_max_pool2d(y, size),
                         -F.adaptive_max_pool2d(-y, size)), dim=1)
    shape = (h, w)
    if state is None or state.shape != shape or state.rgb.shape[-2:] != size:
        return enhanced, TemporalState(rgb, correction, activity, extrema, shape)
    if state.rgb.device != rgb.device:
        state = state.to(rgb.device)
    color_diff = (rgb - state.rgb).abs().mean(1, keepdim=True)
    texture_diff = (activity - state.activity).abs()
    # Local extrema retain small objects lost in the average.
    peak_diff = (extrema - state.extrema).abs().amax(1, keepdim=True)
    motion = torch.maximum(color_diff + 2.5 * texture_diff, .65 * peak_diff)
    motion = F.max_pool2d(motion, 3, 1, 1)
    scene_cut = (color_diff.mean() > .105) | ((color_diff > .13).float().mean() > .48)
    confidence = (1 - _smoothstep(motion, .008, .045)) * (~scene_cut).to(rgb.dtype)
    cap = .022 * min(float(strength), 1.0)
    shift = ((state.correction - correction) * (.72 * confidence)).clamp(-cap, cap)
    offset = F.interpolate(shift, size=shape, mode="bilinear", align_corners=False)
    room = _highlight_room(y)
    offset = offset.clamp_min(0) * room + offset.clamp_max(0) * (1 - _smoothstep(y, .80, .97))
    offset = torch.maximum(offset, (_shadow_floor(y) - _luma(out)).clamp_max(0))
    offset = torch.maximum(torch.minimum(offset, 1 - out.amax(1, keepdim=True)), -out.amin(1, keepdim=True))
    result = (out + offset).clamp(0, 1)
    actual = F.adaptive_avg_pool2d(offset, size)
    next_state = TemporalState(rgb, correction + actual, activity, extrema, shape)
    return result.squeeze(0).permute(1, 2, 0).contiguous(), next_state


@torch.inference_mode()
def enhance_video_frame(frame: torch.Tensor, mode: str = "Natural", strength: float = 1.0,
                        state: TemporalState | None = None
                        ) -> tuple[torch.Tensor, TemporalState | None]:
    enhanced = enhance_frame(frame, mode, strength)
    return stabilize_frame(frame, enhanced, state, strength)
