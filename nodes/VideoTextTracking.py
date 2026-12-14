# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# Video Text Tracking

from collections import Counter, deque
import base64
import logging
import math
import mmap
import os
import shutil
import sys
import tempfile
import time
from typing import NamedTuple, Optional

import cv2
import numpy as np
import torch

if __package__:
    from . import VideoTextGeometry as geom
else:
    import VideoTextGeometry as geom


if os.name == "nt":
    import ctypes
    import msvcrt
    import stat
    from ctypes import wintypes

    _SetFileInformationByHandle = ctypes.WinDLL("kernel32", use_last_error=True).SetFileInformationByHandle
    _SetFileInformationByHandle.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
    _SetFileInformationByHandle.restype = wintypes.BOOL


log = logging.getLogger("SOLRICKS")

_MAX_REFERENCE_VIEWS = 8
_CONFIDENCE_RANGE = (0.5, 0.99)
_REPORT_FRAME_LIMIT = 20
_MODES = ("Auto", "Logo + Text", "Asset Surface", "Validate Only")
_SPILL_BYTES = 512 * 1024**2
_PATCH_SPOOL_BYTES = 16 * 1024**2
_DISK_HEADROOM_BYTES = 256 * 1024**2
_EPS = 1e-6
_OPAQUE = 0.98
_SAMPLE_LIMIT = 12_000
_MIN_EDIT_PIXELS = 24
_MIN_BLEND_SIDE = 9
_BLEND_BORDER = 4
_TEMPLATE_MIN_STD = 0.03
# Relative support from one or two adjacent frames; last cap uses luma units.
_TEMPORAL_ONE_NEIGHBOR = 0.65
_TEMPORAL_BOTH = 0.45
_TEMPORAL_SLACK = 0.035
_FLICKER_LIMIT = 0.04
_GLYPH_CONTRAST = 0.07
_GLYPH_MIN_PIXELS = 4
_GLYPH_MAX_SCALE = 1.6
_LUMA = np.array((0.2126, 0.7152, 0.0722), dtype=np.float32)


# RGB / normalized luma in [0, 1], except detector and audit pixel thresholds.
_VALID_ALPHA = 0.85
_MEASURE_ALPHA = 0.75
_MIN_SURFACE_PIXELS = 32
_MIN_ALIGNMENT_PIXELS = 128
_REPORT_PREVIEW_SIDE = 320


class _LightingGate:
    MIN_LUMA_SPAN = 0.08
    FLAT_OFFSET_LIMIT = 0.15
    GAIN_RANGE = (0.5, 1.6)
    OFFSET_LIMIT = 0.18
    RESIDUAL_FLOOR = 0.012
    MIN_VARIANCE = 0.0005


class _AlignmentGate:
    MAX_SIDE = 640
    MIN_ECC = 0.80
    MIN_SHIFT_PX = 0.05
    MIN_BLUR_SCALE = 1.4
    MIN_BLUR_SPEED_PX = 2
    TEXTURE_FLOOR = 0.008
    LOSS_FRACTION = 0.80
    BLUR_SIGMAS = (0.65, 1.2, 2.0, 3.0)
    BLUR_MAX_LOSS = 0.93
    TRANSLATION_MAX_LOSS = 0.99


class _OcclusionGate:
    MEDIAN_ERROR = 0.20
    NOISE_FLOOR = 0.105
    MAD_MULTIPLIER = 3.5
    MIN_REGION_FRACTION = 0.012
    MAX_BLOCKED_FRACTION = 0.65


class _DetailGate:
    MISSING_CONTRAST = 0.12
    MISSING_RANGE = 0.28
    BLUR_CONTRAST = 0.24
    BLUR_RANGE = 0.36
    BLUR_WEIGHT = 0.75
    MIN_ALPHA = 0.10
    DENSITY_THRESHOLD = 0.14
    DENSITY_RANGE = 0.24
    MIN_WEIGHT = 0.05
    MIN_PROPOSAL = 0.20
    MIN_COMPONENT = 0.46
    CONFIDENCE_FLOOR = 0.50
    CONFIDENCE_RANGE = 0.40
    SHIFT_CORRELATION = 0.72
    SHIFT_IMPROVEMENT = 0.055
    BLEND_CORRELATION = 0.62
    BLEND_MIN_WEIGHT = 0.04
    BLEND_LOST_EDGE_FRACTION = 0.12
    BLEND_ADDED_EDGE_FRACTION = 0.25


class _GlyphGate:
    SHARPNESS_RATIO = 1.1
    MIN_DEFICIT = 0.045
    WEIGHT_FLOOR = 0.035
    WEIGHT_RANGE = 0.14
    MIN_EDIT_WEIGHT = 0.01
    MIN_INK_ERROR = 0.10
    MAX_RESULT_ERROR = 0.90
    TEMPORAL_EVIDENCE = 0.012
    MIN_NEIGHBORS = 2
    MIN_CHANGED_FRACTION = 0.003
    MIN_TOTAL_CHANGE = 1.5
    MIN_PIXEL_CHANGE = 2 / 255


class _PrintGate:
    MIN_SIDE = 28
    CONFIDENCE = 0.90
    INK_FLOOR = 0.035
    STROKE_FLOOR = 0.025
    MIN_LAYOUT = 0.78
    CLEAN_SHAPE = 0.975
    LOCAL_DAMAGE_SHAPE = 0.94
    FALSE_STROKE = 0.06
    MIN_FALSE_FRACTION = 0.01
    MIN_SHAPE_GAIN = 0.015
    UPSCALE = 1.3
    NATIVE_SHARPNESS = 3.6
    NATIVE_SHAPE_MATCH = 0.93
    MAGNIFIED_PAPER_INK = 0.045
    MAGNIFIED_GAIN_LIMIT = 2.4
    CONTRAST_GAIN = (0.85, 1.6)
    PAPER_SAMPLE_INK = 0.018
    PAPER_MIN_SUPPORT = 0.09
    INK_SOFT_RANGE = 0.025
    MIN_RUN = 3
    FADE_FRAMES = 3


_TEMPORAL_CHANGE_FLOOR = 0.015
_TEMPORAL_MIN_WEIGHT = 0.04
_TEMPORAL_MIN_PIXELS = 8
_TEMPORAL_REJECTION_DELTA = 0.05
_TEMPORAL_WINDOW_RADIUS = 3
_FLICKER_WINDOW = (12, 12)
_AUDIT_MAX_POINTS = 192
_AUDIT_MAX_LK_ERROR = 35


class Patch(NamedTuple):
    x: int
    y: int
    rgb: np.ndarray
    alpha: np.ndarray
    error_before: float
    measure_at: float
    mix: Optional[np.ndarray] = None
    transform: Optional[np.ndarray] = None
    surface: Optional["geom.SurfaceWarp"] = None
    repair: Optional[np.ndarray] = None
    ink_mix: Optional[np.ndarray] = None
    artwork: bool = False
    reconstruction: bool = False

    def pixels(self):
        return self.rgb if self.repair is None else self.repair


def _blend_weight(patch, strength):
    weight = np.multiply(patch.alpha, patch.mix, dtype=np.float32)
    weight *= np.float32(strength)
    return weight


def _fit_light(x, y):
    x, y = x.astype(np.float64), y.astype(np.float64)
    lo, hi = np.percentile(x, (15, 85))
    if hi - lo < _LightingGate.MIN_LUMA_SPAN:
        return 1.0, float(np.clip(np.median(y - x), -_LightingGate.FLAT_OFFSET_LIMIT, _LightingGate.FLAT_OFFSET_LIMIT))

    low, high = x <= lo, x >= hi
    span = np.median(x[high]) - np.median(x[low])
    if span < _LightingGate.MIN_LUMA_SPAN:
        return 1.0, float(np.clip(np.median(y - x), -_LightingGate.FLAT_OFFSET_LIMIT, _LightingGate.FLAT_OFFSET_LIMIT))
    gain = (np.median(y[high]) - np.median(y[low])) / span
    gain = np.clip(gain, *_LightingGate.GAIN_RANGE)
    offset = np.median(y - gain * x)
    for _ in range(3):
        residual = np.abs(y - gain * x - offset)
        weights = np.minimum(1.0, max(_LightingGate.RESIDUAL_FLOOR, 2.0 * np.median(residual)) / np.maximum(residual, _EPS))
        weights /= weights.sum()
        center = weights @ x
        dx = x - center
        variance = weights @ (dx * dx)
        if variance < _LightingGate.MIN_VARIANCE:
            break
        gain = np.clip((weights * dx) @ y / variance, *_LightingGate.GAIN_RANGE)
        offset = weights @ y - gain * center
    return float(gain), float(np.clip(offset, -_LightingGate.OFFSET_LIMIT, _LightingGate.OFFSET_LIMIT))


def _relight(source, target, valid, preserve_color):
    indices = np.flatnonzero(valid)
    indices = indices[::max(1, math.ceil(len(indices) / _SAMPLE_LIMIT))]
    src = source.reshape(-1, 3)[indices]
    dst = target.reshape(-1, 3)[indices]
    if preserve_color:
        gain, offset = _fit_light(src @ _LUMA, dst @ _LUMA)
        peak = source.max(axis=2, keepdims=True)
        floor = source.min(axis=2, keepdims=True)
        gain = np.minimum(gain, (1.0 - offset) / np.maximum(peak, _EPS))
        gain = np.minimum(gain, 1.0 / np.maximum(peak - floor, _EPS))
        offset = np.maximum(offset, -floor * gain)
    else:
        gain, offset = np.array([_fit_light(x, y) for x, y in zip(src.T, dst.T)], np.float32).T
    return np.clip(source * gain + offset, 0.0, 1.0).astype(np.float32, copy=False)


def _refine_translation(source, target, alpha, maximum):
    if min(alpha.shape) < 24:
        return None
    h, w = alpha.shape
    src = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
    dst = cv2.cvtColor(target, cv2.COLOR_RGB2GRAY)
    if max(h, w) > _AlignmentGate.MAX_SIDE:
        ratio = _AlignmentGate.MAX_SIDE / max(h, w)
        size = (round(w * ratio), round(h * ratio))
        if min(size) < 12:
            return None
        src = cv2.resize(src, size, interpolation=cv2.INTER_AREA)
        dst = cv2.resize(dst, size, interpolation=cv2.INTER_AREA)
        alpha = cv2.resize(alpha, size, interpolation=cv2.INTER_AREA)
    mask = (alpha >= _OPAQUE).astype(np.uint8) * 255
    if cv2.countNonZero(mask) < _MIN_ALIGNMENT_PIXELS:
        return None

    try:
        correlation, warp = cv2.findTransformECC(
            dst, src, np.eye(2, 3, dtype=np.float32), cv2.MOTION_TRANSLATION,
            (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 1e-4),
            mask, 5,
        )
    except cv2.error:
        return None

    delta = -warp[:, 2] * np.array((w / src.shape[1], h / src.shape[0]))
    if not np.isfinite(delta).all() or not math.isfinite(correlation):
        return None
    distance = float(np.linalg.norm(delta))
    if correlation < _AlignmentGate.MIN_ECC or not _AlignmentGate.MIN_SHIFT_PX <= distance <= maximum:
        return None

    correction = np.eye(3, dtype=np.float64)
    correction[:2, 2] = delta
    return correction


def _match_softness(source, target, alpha, magnification, velocity=None):
    min_scale = _AlignmentGate.MIN_BLUR_SCALE
    speed = 0 if velocity is None else np.linalg.norm(velocity)
    if magnification < min_scale and speed < _AlignmentGate.MIN_BLUR_SPEED_PX:
        return source

    valid = alpha >= _OPAQUE
    gray = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
    texture = np.abs(gray - cv2.GaussianBlur(gray, (0, 0), 1.5))
    textured = texture > _AlignmentGate.TEXTURE_FLOOR
    positions = np.flatnonzero(valid & textured)
    if len(positions) < _MIN_ALIGNMENT_PIXELS:
        return source
    positions = positions[::max(1, math.ceil(len(positions) / _SAMPLE_LIMIT))]
    goal = target.reshape(-1, 3)[positions]

    keep = max(1, int(len(positions) * _AlignmentGate.LOSS_FRACTION))

    def loss(candidate):
        residuals = np.abs(candidate.reshape(-1, 3)[positions] - goal).mean(axis=1)
        residuals.partition(keep - 1)
        return float(residuals[:keep].mean())

    best, baseline = source, loss(source)
    best_loss = baseline
    weighted = source * alpha[..., None]
    if speed >= _AlignmentGate.MIN_BLUR_SPEED_PX:
        radius = min(6, max(1, round(speed * 0.2)))
        axis = np.rint(velocity * radius / speed).astype(int)
        kernel = np.zeros((2 * radius + 1,) * 2, np.float32)
        cv2.line(kernel, tuple(radius - axis), tuple(radius + axis), 1.0)
        blur = cv2.filter2D(weighted, -1, kernel)
        weight = cv2.filter2D(alpha, -1, kernel)
        candidate = blur / np.maximum(weight[..., None], _EPS)
        error = loss(candidate)
        if error < best_loss:
            best, best_loss = candidate, error

    for sigma in (_AlignmentGate.BLUR_SIGMAS if magnification >= min_scale else ()):
        blur = cv2.GaussianBlur(weighted, (0, 0), sigma)
        weight = cv2.GaussianBlur(alpha, (0, 0), sigma)
        candidate = blur / np.maximum(weight[..., None], _EPS)
        error = loss(candidate)
        if error < best_loss:
            best, best_loss = candidate, error

    required_loss = baseline * _AlignmentGate.BLUR_MAX_LOSS
    return np.clip(best, 0.0, 1.0) if best_loss < required_loss else source


def _protect_occlusion(source, target, alpha):
    valid = alpha >= _VALID_ALPHA
    pixels = int(valid.sum())
    if pixels < _MIN_SURFACE_PIXELS:
        return None

    sigma = max(1.5, min(7.0, min(alpha.shape) / 65.0))
    delta = (source - target) * valid[..., None]
    weight = cv2.GaussianBlur(valid.astype(np.float32), (0, 0), sigma)
    smoothed = cv2.GaussianBlur(delta, (0, 0), sigma)
    residual = np.abs(smoothed / np.maximum(weight[..., None], _EPS)).mean(axis=2)
    sample = residual[valid]
    center = float(np.median(sample))
    if center > _OcclusionGate.MEDIAN_ERROR:
        return None

    deviation = float(np.median(np.abs(sample - center)))
    cutoff = max(_OcclusionGate.NOISE_FLOOR, center + _OcclusionGate.MAD_MULTIPLIER * deviation)
    suspect = ((residual > cutoff) & valid).astype(np.uint8)
    if not suspect.any():
        return alpha

    _, labels, stats, _ = cv2.connectedComponentsWithStats(suspect, connectivity=8)
    min_area = max(20, round(pixels * _OcclusionGate.MIN_REGION_FRACTION))
    blocked = stats[:, cv2.CC_STAT_AREA] >= min_area
    blocked[0] = False
    if not blocked.any():
        return alpha

    occlusion = blocked[labels].astype(np.float32)
    radius = max(2, min(12, round(sigma * 2)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1,) * 2)
    occlusion = cv2.dilate(occlusion, kernel)
    max_blocked = pixels * _OcclusionGate.MAX_BLOCKED_FRACTION
    if np.count_nonzero((occlusion > 0.5) & valid) > max_blocked:
        return None
    softened = cv2.GaussianBlur(occlusion, (0, 0), max(1.0, radius * 0.5))
    return alpha * (1.0 - np.maximum(occlusion, softened))


def _detail_weight(source, target, alpha, confidence):
    a = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
    b = cv2.cvtColor(target, cv2.COLOR_RGB2GRAY)
    radius = max(2, min(5, round(min(a.shape) / 100)))
    window = (radius * 2 + 1,) * 2
    kernel = np.ones(window, np.uint8)
    low = cv2.erode(b, kernel)
    high = cv2.dilate(b, kernel)
    missing = np.maximum(low - a, a - high)
    lost = np.clip((missing - _DetailGate.MISSING_CONTRAST) / _DetailGate.MISSING_RANGE, 0, 1)

    contrast = cv2.dilate(a, kernel) - cv2.erode(a, kernel)
    blurred = np.clip((contrast - (high - low) - _DetailGate.BLUR_CONTRAST) / _DetailGate.BLUR_RANGE, 0, 1)
    damage = np.maximum(lost, blurred * _DetailGate.BLUR_WEIGHT) * (alpha > _DetailGate.MIN_ALPHA)
    density = cv2.blur(damage, (4 * radius + 1,) * 2)
    strength = np.clip((density - _DetailGate.DENSITY_THRESHOLD) / _DetailGate.DENSITY_RANGE, 0, 1)
    strength = cv2.dilate(strength, kernel)
    strength = cv2.GaussianBlur(strength, (0, 0), radius * 0.7)
    strength *= np.clip((confidence - _DetailGate.CONFIDENCE_FLOOR) / _DetailGate.CONFIDENCE_RANGE, 0, 1)
    strength[strength < _DetailGate.MIN_WEIGHT] = 0
    return strength


def _ink_contrast(gray, radius):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    paper = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    return np.maximum(paper - gray, 0)


def _ink_similarity(a, b, mask):
    a, b = a[mask], b[mask]
    length = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / length) if length > _EPS else 0.0


def _paper_ink(image, ink, valid, radius):
    samples = (valid & (ink <= _PrintGate.PAPER_SAMPLE_INK)).astype(np.float32)
    sigma = max(1.2, radius * 0.75)
    mass = cv2.GaussianBlur(samples, (0, 0), sigma)
    weighted = cv2.GaussianBlur(image * samples[..., None], (0, 0), sigma)
    paper = weighted / np.maximum(mass[..., None], _EPS)
    supported = (mass >= _PrintGate.PAPER_MIN_SUPPORT) & valid
    matte = np.clip((ink - _PrintGate.PAPER_SAMPLE_INK) / _PrintGate.INK_SOFT_RANGE, 0., 1.)
    dark = np.maximum(paper - image, 0.) * (matte * supported)[..., None]
    return dark, supported


def _rebuild_magnified_print(source, target, safe, zone, text, magnification, radius):
    stroke_radius = max(2, min(6, round(magnification * 1.5)))
    sigma = max(2.0, min(6.0, radius * 0.5))

    def paper(image):
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        strokes = _ink_contrast(gray, stroke_radius)
        sample = ((strokes < _PrintGate.MAGNIFIED_PAPER_INK) & safe).astype(np.float32)
        mass = cv2.GaussianBlur(sample, (0, 0), sigma)
        color = cv2.GaussianBlur(image * sample[..., None], (0, 0), sigma)
        return color / np.maximum(mass[..., None], _EPS), mass

    ref_paper, ref_mass = paper(source)
    dst_paper, dst_mass = paper(target)
    ink = np.maximum(ref_paper - source, 0)
    old = np.maximum(dst_paper - target, 0)
    ref_gray = cv2.cvtColor(ink, cv2.COLOR_RGB2GRAY)
    old_gray = cv2.cvtColor(old, cv2.COLOR_RGB2GRAY)
    eligible = zone & (ref_mass >= _PrintGate.PAPER_MIN_SUPPORT) & (dst_mass >= _PrintGate.PAPER_MIN_SUPPORT)
    native = old_gray[eligible & (old_gray > _PrintGate.MAGNIFIED_PAPER_INK)]
    reference = ref_gray[text & eligible]
    if min(native.size, reference.size) < _MIN_SURFACE_PIXELS:
        return None, "insufficient paper support"

    gain = np.float32(np.clip(np.percentile(native, 90) / max(_PrintGate.INK_FLOOR, np.percentile(reference, 90)),
                             _PrintGate.CONTRAST_GAIN[0], _PrintGate.MAGNIFIED_GAIN_LIMIT))
    ink = np.clip((ink + np.float32(0.95) * (ink - cv2.GaussianBlur(ink, (0, 0), 0.75))) * gain, 0, 1)
    erase = np.clip((old_gray - 0.015) / _PrintGate.INK_SOFT_RANGE, 0, 1)
    repaired = np.clip(target + (dst_paper - target) * erase[..., None] - ink, 0, 1)
    strokes = ((np.maximum(ref_gray, old_gray) > _PrintGate.STROKE_FLOOR) & eligible).astype(np.float32)
    mask = cv2.GaussianBlur(cv2.dilate(strokes, np.ones((5, 5), np.uint8)), (3, 3), 0.5)
    mask *= eligible
    return (repaired, mask), None


def _print_reconstruction(source, target, alpha, magnification, artwork):
    a, b = (cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in (source, target))
    valid = (alpha >= _VALID_ALPHA).astype(np.uint8)
    _, _, w, h = cv2.boundingRect(valid)
    if min(w, h) < _PrintGate.MIN_SIDE:
        return None, "print projection too small"
    radius = max(2, min(12, round(min(w, h) / 13)))
    safe = cv2.erode(valid, None, iterations=2) > 0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
    ink_a, ink_b = _ink_contrast(a, radius), _ink_contrast(b, radius)
    text = (ink_a > _PrintGate.INK_FLOOR) & safe
    if text.sum() < _MIN_SURFACE_PIXELS:
        return None, "insufficient reference ink"
    zone = (cv2.dilate(text.astype(np.uint8), kernel) > 0) & safe
    observed = ink_b[zone & (ink_b > _PrintGate.INK_FLOOR)]
    if observed.size < _MIN_SURFACE_PIXELS:
        return None, "insufficient visible ink"
    sigma = max(0.8, min(2.0, min(w, h) / 65))
    layout = _ink_similarity(cv2.GaussianBlur(ink_a, (0, 0), sigma),
                             cv2.GaussianBlur(ink_b, (0, 0), sigma), zone)
    if layout < _PrintGate.MIN_LAYOUT:
        return None, "print layout mismatch"
    score = _ink_similarity(ink_a, ink_b, zone)
    if score >= _PrintGate.CLEAN_SHAPE:
        return None, "print intact"
    if not artwork and magnification > _PrintGate.UPSCALE:
        ea, eb = (cv2.Laplacian(im, cv2.CV_32F)[zone] for im in (a, b))
        if float(np.mean(eb ** 2)) > _PrintGate.NATIVE_SHARPNESS * max(_EPS, float(np.mean(ea ** 2))):
            # Compare at reference resolution before protecting sharp native strokes.
            sigma = max(0.75, magnification * 0.55)
            native_shape = _ink_similarity(cv2.GaussianBlur(ink_a, (0, 0), sigma),
                                           cv2.GaussianBlur(ink_b, (0, 0), sigma), zone)
            if native_shape >= _PrintGate.NATIVE_SHAPE_MATCH:
                return None, "sharper native print"
            return _rebuild_magnified_print(source, target, safe, zone, text, magnification, radius)

    contrast = float(np.percentile(observed, 85) / max(_EPS, np.percentile(ink_a[text], 85)))
    gain = np.float32(np.clip(contrast, *_PrintGate.CONTRAST_GAIN))
    if not artwork and score >= _PrintGate.LOCAL_DAMAGE_SHAPE:
        expected = ink_a * gain
        extra = (ink_b - cv2.dilate(expected, None) > _PrintGate.FALSE_STROKE) & zone
        if extra.sum() < max(_GLYPH_MIN_PIXELS * 2, _PrintGate.MIN_FALSE_FRACTION * text.sum()):
            return None, "localized missing ink"
        missing = (expected - cv2.dilate(ink_b, None) > _PrintGate.FALSE_STROKE) & zone
        affected = cv2.dilate((extra | missing).astype(np.uint8), kernel) > 0
        zone &= affected
    old_ink, target_support = _paper_ink(target, ink_b, valid > 0, radius)
    ink, ref_support = _paper_ink(source, ink_a, valid > 0, radius)
    zone &= target_support & ref_support
    if not artwork:
        amount = np.float32(np.clip(0.4 + (magnification - 1.) * 0.4, 0.4, 0.9))
        ink = np.clip(ink + amount * (ink - cv2.GaussianBlur(ink, (0, 0), 0.65)), 0, 1)
    repaired = np.clip(target + old_ink - ink * gain, 0, 1)
    strokes = ((np.maximum(ink_a, ink_b) > _PrintGate.STROKE_FLOOR) & zone).astype(np.float32)
    strokes = cv2.GaussianBlur(cv2.dilate(strokes, None), (3, 3), 0.45)
    strokes *= safe
    return (repaired, strokes), None


def _glyph_proposal(source, target, alpha, magnification):
    a = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
    b = cv2.cvtColor(target, cv2.COLOR_RGB2GRAY)
    ok = alpha >= _VALID_ALPHA
    mix = np.zeros_like(alpha)
    if np.count_nonzero(ok) < _MIN_SURFACE_PIXELS:
        return target, mix, "empty glyph support"
    _, _, w, h = cv2.boundingRect(ok.astype(np.uint8))
    radius = max(2, min(8, round(min(w, h) / 16)))
    ink_a, ink_b = _ink_contrast(a, radius), _ink_contrast(b, radius)
    if magnification > _GLYPH_MAX_SCALE:
        # A magnified low-res reference must not replace sharper native text.
        ea = cv2.Laplacian(a, cv2.CV_32F)[ok]
        eb = cv2.Laplacian(b, cv2.CV_32F)[ok]
        if np.mean(eb ** 2) > _GlyphGate.SHARPNESS_RATIO * np.mean(ea ** 2):
            return target, mix, "reference undersampled"

    nearby = cv2.dilate(ink_b, np.ones((3, 3), np.uint8))
    deficit = ink_a - nearby
    possible = ok & (ink_a >= _GLYPH_CONTRAST) & (deficit > _GlyphGate.MIN_DEFICIT)
    delta = np.minimum(np.maximum(ink_a - ink_b, 0), np.maximum(b - a, 0))
    possible &= delta > _GlyphGate.MIN_DEFICIT
    if not possible.any():
        return target, mix, "no missing ink"
    mix = np.where(possible, np.clip((deficit - _GlyphGate.WEIGHT_FLOOR) / _GlyphGate.WEIGHT_RANGE, 0, 1), 0).astype(np.float32)
    count, labels, stats, _ = cv2.connectedComponentsWithStats((mix > 0).astype(np.uint8))
    keep = stats[:, cv2.CC_STAT_AREA] >= _GLYPH_MIN_PIXELS
    keep[0] = False
    mix[~keep[labels]] = 0
    if not mix.any():
        return target, mix, "no missing ink"
    repaired = np.clip(target - np.where(mix > 0, delta, 0)[..., None], 0, 1)
    return repaired, mix, None


def _glyph_improves(patch, target, strength):
    if patch.ink_mix is None:
        return True
    weight = _blend_weight(patch, strength)
    edited = weight > _GlyphGate.MIN_EDIT_WEIGHT
    if np.count_nonzero(edited) < _GLYPH_MIN_PIXELS:
        return False
    a = cv2.cvtColor(np.asarray(patch.rgb, dtype=np.float32), cv2.COLOR_RGB2GRAY)
    target = np.asarray(target, dtype=np.float32)
    b = cv2.cvtColor(target, cv2.COLOR_RGB2GRAY)
    delta = np.subtract(patch.pixels(), target, dtype=np.float32)
    out = cv2.cvtColor(target + delta * weight[..., None], cv2.COLOR_RGB2GRAY)
    _, _, w, h = cv2.boundingRect((patch.alpha >= patch.measure_at).astype(np.uint8))
    region = cv2.dilate(edited.astype(np.uint8), None) > 0
    radius = (max(2, min(12, round(min(w, h) / 13))) if patch.reconstruction
              else max(2, min(8, round(min(w, h) / 16))))
    ref_ink, original_ink, output_ink = (_ink_contrast(im, radius) for im in (a, b, out))
    if patch.reconstruction:
        before = _ink_similarity(ref_ink, original_ink, region)
        after = _ink_similarity(ref_ink, output_ink, region)
        return after - before >= _PrintGate.MIN_SHAPE_GAIN * min(1., strength)
    before = np.abs(ref_ink - original_ink)[region].sum()
    after = np.abs(ref_ink - output_ink)[region].sum()
    return before > _GlyphGate.MIN_INK_ERROR and after < before * _GlyphGate.MAX_RESULT_ERROR


def _shifted_print(src, dst, radius):
    if min(src.shape) < 2 * radius + 8:
        return True
    inner = src[radius:-radius, radius:-radius]
    if inner.std() < _TEMPLATE_MIN_STD:
        return True
    scores = cv2.matchTemplate(dst, inner, cv2.TM_CCOEFF_NORMED)
    _, best, _, (x, y) = cv2.minMaxLoc(scores)
    offset = math.hypot(x - radius, y - radius)
    return offset >= 1 and best > _DetailGate.SHIFT_CORRELATION and best - scores[radius, radius] > _DetailGate.SHIFT_IMPROVEMENT


def _blend_risk(src, dst, weight):
    if src.ndim != 2 or src.shape != dst.shape or src.shape != weight.shape:
        return "invalid region"
    if min(src.shape) < _MIN_BLEND_SIDE:
        return "small region"
    proposed = dst + (src - dst) * weight
    area = weight > _DetailGate.BLEND_MIN_WEIGHT
    if not area.any():
        return "weak"

    def edges(im):
        return cv2.Canny(np.rint(im * 255).astype(np.uint8), 60, 140) > 0

    ref_edges, original, result = map(edges, (src, dst, proposed))
    nearby = cv2.dilate(ref_edges.astype(np.uint8), None) > 0
    ghosts = result & ~nearby & area
    added = result & nearby & ~original & area
    border = min(_BLEND_BORDER, (min(src.shape) - 3) // 2)
    template = src[border:-border, border:-border]
    if min(template.shape) < 3 or template.std() < _TEMPLATE_MIN_STD:
        return "insufficient local texture"
    similarity = cv2.matchTemplate(dst, template, cv2.TM_CCOEFF_NORMED).max()
    if (similarity > _DetailGate.BLEND_CORRELATION and np.count_nonzero(ghosts & original) >= 5 and
            np.count_nonzero(added & (cv2.dilate(ghosts.astype(np.uint8), None, iterations=4) > 0)) >= 4):
        return "ghost"
    lost = original & nearby & area & (cv2.dilate(result.astype(np.uint8), None) == 0)
    if lost.sum() > max(3, _DetailGate.BLEND_LOST_EDGE_FRACTION * np.count_nonzero(original & nearby & area)):
        return "quality"
    if ghosts.sum() > np.count_nonzero(original & ~nearby & area) + max(3, _DetailGate.BLEND_ADDED_EDGE_FRACTION * added.sum()):
        return "quality"
    return None


class PrintHistory:
    def __init__(self):
        self.rejected = Counter()
        self.peaks = []
        self.reset()

    def reset(self):
        self.deltas = ()
        self.indices = ()

    def filter(self, patch, target, confidence, peak, strength):
        if patch.ink_mix is not None:
            ink = np.asarray(patch.ink_mix, dtype=np.float32)
            if patch.reconstruction:
                return ink if confidence >= _PrintGate.CONFIDENCE else np.zeros_like(ink)
            gain = np.float32(np.clip((confidence - _DetailGate.CONFIDENCE_FLOOR) / _DetailGate.CONFIDENCE_RANGE, 0, 1))
            return ink * gain
        raw = _detail_weight(patch.rgb, target, patch.alpha / peak, confidence)
        h, w = raw.shape
        accepted = np.zeros_like(raw)
        if raw.max() >= _DetailGate.MIN_PROPOSAL:
            src = cv2.cvtColor(patch.rgb, cv2.COLOR_RGB2GRAY)
            dst = cv2.cvtColor(target, cv2.COLOR_RGB2GRAY)
            _, labels, stats, _ = cv2.connectedComponentsWithStats((raw > 0).astype(np.uint8))
            radius = max(3, min(8, round(min(w, h) / 70)))
            pad = radius + 5
            for label, (x, y, width, height, size) in enumerate(stats[1:], 1):
                if size < _MIN_EDIT_PIXELS:
                    self.rejected["small region"] += 1
                    continue
                region = np.s_[max(0, y - pad):y + height + pad, max(0, x - pad):x + width + pad]
                mask = labels[region] == label
                local = np.where(mask, raw[region], 0)
                if local.max() < _DetailGate.MIN_COMPONENT:
                    self.rejected["weak"] += 1
                    continue
                local_radius = min(radius, (min(local.shape) - 8) // 2)
                if local_radius < 1:
                    self.rejected["small region"] += 1
                    continue
                if _shifted_print(src[region], dst[region], local_radius):
                    self.rejected["alignment"] += 1
                    continue
                local = np.where(mask, cv2.dilate(local, None, iterations=2), 0)
                risk = _blend_risk(src[region], dst[region], local * (patch.alpha[region] / peak) * strength)
                if risk:
                    self.rejected[risk] += 1
                    continue
                np.copyto(accepted[region], local, where=mask)
        return accepted

    def evidence(self, patch, target, shape, spread=True):
        if not patch.mix.any():
            return None
        diff = cv2.cvtColor(np.subtract(patch.pixels(), target, dtype=np.float32), cv2.COLOR_RGB2GRAY)
        delta = diff * _blend_weight(patch, _MEASURE_ALPHA / patch.measure_at)
        if patch.surface is not None:
            delta = patch.surface.flatten(delta)
        aligned = cv2.warpPerspective(delta, patch.transform, shape[::-1],
                                      flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        signed = cv2.merge((np.maximum(aligned, 0), np.maximum(-aligned, 0)))
        return cv2.dilate(signed, None) if spread else signed

    def consensus(self, patch, target, left, right, final=False):
        if not patch.mix.any():
            return patch
        if patch.reconstruction:
            return patch
        if left is None and right is None:
            self.rejected["unconfirmed"] += 1
            return patch._replace(mix=np.zeros_like(patch.mix, dtype=np.float32))
        h, w = patch.alpha.shape
        diff = cv2.cvtColor(np.subtract(patch.pixels(), target, dtype=np.float32), cv2.COLOR_RGB2GRAY)
        def support(neighbor):
            if neighbor is None:
                return np.float32(0)
            sampled = cv2.warpPerspective(neighbor, patch.transform, (w, h))
            if patch.surface is not None:
                sampled = patch.surface.sample(sampled)
            return np.where(diff > 0, sampled[..., 0], sampled[..., 1])

        a, b = support(left), support(right)
        common = np.minimum(a, b)
        limit = (np.maximum(a, b) + _TEMPORAL_SLACK if final
                 else _TEMPORAL_ONE_NEIGHBOR * np.maximum(a, b) + _TEMPORAL_BOTH * common)
        change = np.abs(diff) * _blend_weight(patch, _MEASURE_ALPHA / patch.measure_at)
        gain = np.minimum(1, limit / np.maximum(change, _TEMPORAL_CHANGE_FLOOR))
        if not final:
            gain = np.minimum(gain, cv2.blur(gain, (3, 3)) * 1.5)
        mix = np.multiply(patch.mix, gain, dtype=np.float32)
        mix[mix < _TEMPORAL_MIN_WEIGHT] = 0
        if np.count_nonzero(mix) < _TEMPORAL_MIN_PIXELS:
            self.rejected["unconfirmed"] += 1
            mix.fill(0)
        if final and np.any(patch.mix - mix > _TEMPORAL_REJECTION_DELTA):
            self.rejected["temporal"] += 1
        return patch._replace(mix=mix)

    def observe(self, index, patch, target, ref_shape, strength):
        h, w = ref_shape
        if patch.mix.any():
            delta = cv2.cvtColor(np.subtract(patch.pixels(), target, dtype=np.float32), cv2.COLOR_RGB2GRAY)
            delta *= _blend_weight(patch, strength)
            if patch.surface is not None:
                delta = patch.surface.flatten(delta)
            change = cv2.warpPerspective(delta, patch.transform, (w, h),
                                         flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        else:
            change = np.zeros((h, w), np.float32)
        if len(self.deltas) >= 2:
            left, mid = self.deltas[-2:]
            impulse = np.minimum(np.abs(mid - left), np.abs(mid - change))
            impulse[(mid - left) * (mid - change) <= 0] = 0
            peak = float(cv2.blur(impulse, _FLICKER_WINDOW).max())
            self.peaks.append((peak, self.indices[-1]))
        if len(self.deltas) == 3:
            left, a, b = self.deltas
            # Two-frame plateaus have zero single-frame impulse.
            same = ((a - left) * (a - change) > 0) & ((b - left) * (b - change) > 0)
            same &= (a - left) * (b - left) > 0
            pulse = np.minimum.reduce([abs(a - left), abs(a - change), abs(b - left), abs(b - change)])
            peak = float(cv2.blur(np.where(same, pulse, 0), _FLICKER_WINDOW).max())
            if peak > _FLICKER_LIMIT:
                self.peaks.extend((peak, i) for i in self.indices[-2:])
        self.deltas = (*self.deltas[-2:], change)
        self.indices = (*self.indices[-2:], index)

    def report(self):
        rejected = ", ".join(f"{k}={v}" for k, v in self.rejected.most_common())
        line = "\nRejected regions: " + (rejected or "none")
        if not self.peaks:
            return line + "\nLocal edit flicker: n/a"
        by_frame = {}
        for value, index in self.peaks:
            by_frame[index] = max(value, by_frame.get(index, 0.0))
        index = max(by_frame, key=by_frame.get)
        peak = by_frame[index]
        flags = [str(i) for i, value in sorted(by_frame.items()) if value > _FLICKER_LIMIT]
        line += f"\nLocal edit flicker: {len(flags)}/{len(by_frame)} | peak {peak:.4f}"
        if peak > 0:
            line += f" at frame {index}"
        if flags:
            line += "\nFlicker frames (zero-based): " + ", ".join(flags[:20])
        return line


class MotionAudit:
    def __init__(self):
        self.samples = []
        self.reset()

    def reset(self):
        self.older = self.middle = None

    def observe(self, gray, pose, scale, output):
        result = gray
        if output is not None:
            rgb, _ = geom._pixels(output)
            if rgb is None:
                self.reset()
                return
            result, _ = geom._gray(rgb, geom._TRACK_SIDE)

        old, mid = self.older, self.middle
        self.older = mid
        points = getattr(pose, "audit_points", None)
        self.middle = gray, result, pose.frame_points if points is None else points
        if old is None:
            return
        if all(frame[0] is frame[1] for frame in (old, mid, self.middle)):
            return

        # Same middle-frame points for both directions and both clips.
        points = mid[2]
        points = np.ascontiguousarray(points[::max(1, math.ceil(len(points) / _AUDIT_MAX_POINTS))])
        valid = np.ones(len(points), dtype=bool)
        extra = np.zeros_like(points)
        for neighbor in (old, self.middle):
            for channel, sign in ((0, -1), (1, 1)):
                q, ok, err = cv2.calcOpticalFlowPyrLK(
                    mid[channel], neighbor[channel], points, None, winSize=(21, 21), maxLevel=2,
                )
                if q is None or ok is None or err is None:
                    return
                valid &= (ok.ravel() > 0) & (err.ravel() < _AUDIT_MAX_LK_ERROR) & np.isfinite(q).all(axis=1)
                extra += sign * (q - points)
        if valid.sum() >= max(geom._MIN_MATCHES, len(points) // 2):
            delta = np.linalg.norm(extra[valid] / np.diag(scale)[:2], axis=1)
            self.samples.append(float(np.percentile(delta, 90)))

    def report(self):
        if not self.samples:
            return "\nTemporal consistency score: n/a"
        rms = float(np.sqrt(np.mean(np.square(self.samples))))
        return (f"\nTemporal consistency score: {100 / (1 + rms):.2f}/100"
                f"\nAdded jitter p90 RMS: {rms:.4f} px/frame² ({len(self.samples)} samples)")


def _project_asset(ref, support, work_matrix, original_matrix, shape, backend, sharp=False):
    if backend is not None and backend.device is not None:
        try:
            return backend.warp(ref, support, work_matrix, original_matrix, shape, sharp=sharp)
        except torch.cuda.OutOfMemoryError:
            backend.disable()
    coverage = cv2.warpPerspective(support, work_matrix, shape, flags=cv2.INTER_LINEAR)
    opacity = cv2.warpPerspective(ref.alpha, original_matrix, shape, flags=cv2.INTER_LINEAR)
    interpolation = cv2.INTER_CUBIC if sharp else cv2.INTER_LINEAR
    premultiplied = cv2.warpPerspective(ref.premultiplied, original_matrix, shape, flags=interpolation)
    color_alpha = (cv2.warpPerspective(ref.alpha, original_matrix, shape, flags=interpolation)
                   if sharp else opacity)
    color = np.clip(premultiplied / np.maximum(color_alpha[..., None], _EPS), 0.0, 1.0)
    return color, np.clip(opacity * coverage, 0.0, 1.0)


def _make_patch(
    ref, pose, frame, scale, mode,
    preserve_color, relighting, protect, backend=None, frame_alpha=None, velocity=None, diagnostics=None,
):
    support = geom._edit_mask(ref, pose, mode)
    if support is None:
        return None, "insufficient surface coverage"

    transform = pose.matrix
    if ref.detail and pose.panel_adjustment is None:
        return None, "artwork requires a verified panel"
    if pose.panel_adjustment is not None:
        transform = pose.print_matrix if pose.print_matrix is not None else transform @ pose.panel_adjustment
    to_frame = np.linalg.inv(scale) @ transform
    projected = geom._project(geom._corners(ref.gray.shape), to_frame)
    if projected is None:
        return None, "invalid projection"
    h, w = frame.shape[:2]
    x0 = max(0, math.floor(float(projected[:, 0].min())) - 2)
    y0 = max(0, math.floor(float(projected[:, 1].min())) - 2)
    x1 = min(w, math.ceil(float(projected[:, 0].max())) + 3)
    y1 = min(h, math.ceil(float(projected[:, 1].max())) + 3)
    if x1 - x0 < _MIN_BLEND_SIDE or y1 - y0 < _MIN_BLEND_SIDE:
        return None, "surface outside frame"

    offset = np.array(((1, 0, -x0), (0, 1, -y0), (0, 0, 1)), dtype=np.float64)
    work_to_roi = offset @ to_frame
    original_to_roi = work_to_roi @ ref.scale
    shape = (x1 - x0, y1 - y0)
    peak_alpha = ref.peak_alpha
    visible = None if frame_alpha is None else frame_alpha[y0:y1, x0:x1] > 0
    if pose.panel_adjustment is not None:
        panel = geom._project(pose.frame_points, offset @ np.linalg.inv(scale))
        if panel is None:
            return None, "invalid panel"
        inside = np.zeros(shape[::-1], np.uint8)
        cv2.fillConvexPoly(inside, np.rint(panel).astype(np.int32), 1)
        # ECC moves the print, not its physical border.
        inside = cv2.erode(inside, None, iterations=2).astype(bool)
        visible = inside if visible is None else visible & inside

    verified_print = pose.print_matrix is not None and pose.confidence >= _PrintGate.CONFIDENCE
    sharp = verified_print and ref.panel is not None and mode != "Asset Surface"

    def warp_asset(work_matrix, original_matrix):
        color, opacity = _project_asset(ref, support, work_matrix, original_matrix, shape, backend, sharp=sharp)
        opacity /= peak_alpha
        if visible is not None:
            opacity *= visible
        return color, opacity

    source, alpha = warp_asset(work_to_roi, original_to_roi)
    target = frame[y0:y1, x0:x1]
    magnification = math.sqrt(
        float(cv2.contourArea(projected)) / max(1, ref.alpha.size)
    )

    correction = (_refine_translation(source, target, alpha, max(1.5, 2.5 / scale[0, 0]))
                  if pose.panel_adjustment is None else None)
    if correction is not None:
        shifted, shifted_alpha = warp_asset(
            correction @ work_to_roi, correction @ original_to_roi,
        )
        interior = (alpha >= _OPAQUE) & (shifted_alpha >= _OPAQUE)
        if int(interior.sum()) >= _MIN_ALIGNMENT_PIXELS:
            before = np.mean(np.abs(source[interior] - target[interior]))
            after = np.mean(np.abs(shifted[interior] - target[interior]))
            if after < before * _AlignmentGate.TRANSLATION_MAX_LOSS:
                source, alpha = shifted, shifted_alpha
                work_to_roi = correction @ work_to_roi

    src_points = geom._project(pose.reference_points, work_to_roi)
    dst_points = geom._project(pose.frame_points, offset @ np.linalg.inv(scale))
    matches = None if src_points is None or dst_points is None else (src_points, dst_points)
    try:
        surface = (geom._surface_warp(source, target, alpha, matches, diagnostics)
                   if pose.panel_adjustment is None else None)
    except cv2.error as exc:
        log.debug("Local registration failed: %s", exc)
        surface = None
    if surface is not None:
        source = surface.sample(source)
        alpha = surface.sample(alpha) * surface.reliable
        if visible is not None:
            alpha *= visible
    elif pose.coarse:
        return None, "unverified deformation"

    return _finish_patch(source, target, alpha, peak_alpha, x0, y0, work_to_roi,
                         surface, magnification, velocity, preserve_color, relighting, protect,
                         panel=ref.panel is not None and mode != "Asset Surface", diagnostics=diagnostics,
                         trusted=getattr(ref, "detail", False),
                         verified_print=verified_print)


def _finish_patch(source, target, alpha, peak_alpha, x0, y0, work_to_roi,
                  surface, magnification, velocity, preserve_color, relighting, protect,
                  panel=False, diagnostics=None, trusted=False, verified_print=False):
    source = np.asarray(source, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    alpha = np.asarray(alpha, dtype=np.float32)
    valid = alpha >= _VALID_ALPHA
    if int(valid.sum()) < _MIN_SURFACE_PIXELS:
        return None, "empty surface"

    if relighting:
        source = _relight(source, target, valid, preserve_color)
    print_source = source if verified_print and panel else None
    if not trusted:
        source = _match_softness(source, target, alpha, magnification, velocity)
    if protect:
        protected_alpha = _protect_occlusion(source, target, alpha)
        if protected_alpha is None:
            return None, "occlusion or appearance mismatch"
        alpha = protected_alpha

    alpha = np.clip(alpha * np.float32(peak_alpha), 0.0, 1.0)
    valid = alpha >= _MEASURE_ALPHA * peak_alpha
    if int(valid.sum()) < _MIN_SURFACE_PIXELS:
        return None, "no reliable visible surface"
    error = float(np.mean(np.abs(source[valid] - target[valid])))
    patch = Patch(x0, y0, np.ascontiguousarray(source, dtype=np.float32), np.ascontiguousarray(alpha, dtype=np.float32), error,
                  _MEASURE_ALPHA * peak_alpha, transform=work_to_roi, surface=surface)
    if panel:
        coverage = alpha / peak_alpha
        if print_source is not None:
            rebuilt, reason = _print_reconstruction(print_source, target, coverage, magnification, trusted)
            if rebuilt is not None:
                replacement, ink_mix = rebuilt
                print_error = float(np.mean(np.abs(print_source[valid] - target[valid])))
                return patch._replace(rgb=np.ascontiguousarray(print_source), error_before=print_error,
                                      repair=replacement, ink_mix=ink_mix, artwork=trusted,
                                      reconstruction=True), "surface accepted"
            if diagnostics is not None and reason:
                diagnostics[reason] += 1
        replacement, ink_mix, reason = _glyph_proposal(source, target, coverage, magnification)
        if reason and diagnostics is not None:
            diagnostics[reason] += 1
        patch = patch._replace(repair=np.asarray(replacement, dtype=np.float32),
                               ink_mix=np.asarray(ink_mix, dtype=np.float32))
    return patch, "surface accepted"


def _device():
    if not torch.cuda.is_available():
        return None
    try:
        import comfy.model_management as mm
    except ImportError:
        return torch.device("cuda", torch.cuda.current_device())
    device = torch.device(mm.get_torch_device())
    return device if device.type == "cuda" else None


def _linux_filesystem(fd):
    with open(f"/proc/self/fdinfo/{fd}", "rb") as info:
        mount = next((line.split()[1] for line in info if line.startswith(b"mnt_id:")), None)
    if mount is None:
        raise OSError("Missing mount ID for temporary file")
    with open("/proc/self/mountinfo", "rb") as mounts:
        for line in mounts:
            if line.startswith(mount + b" "):
                _, sep, tail = line.partition(b" - ")
                if sep and tail.strip():
                    return tail.split()[0].decode("ascii", errors="replace")
    raise OSError("Temporary mount not found in /proc/self/mountinfo")


_FILE_ALLOCATION_INFO = 5


def _reserve_windows(fd, size):
    attrs = os.fstat(fd).st_file_attributes
    if attrs & (stat.FILE_ATTRIBUTE_COMPRESSED | stat.FILE_ATTRIBUTE_SPARSE_FILE):
        raise OSError("Video Text Tracking needs an uncompressed, non-sparse temporary file")

    allocation = ctypes.c_longlong(size)
    handle = msvcrt.get_osfhandle(fd)
    if not _SetFileInformationByHandle(
        handle, _FILE_ALLOCATION_INFO, ctypes.byref(allocation), ctypes.sizeof(allocation)
    ):
        raise ctypes.WinError(ctypes.get_last_error())


class _MappedStorage(mmap.mmap):
    """Buffer owner shared by the tensor storage and all of its views."""

    def __new__(cls, file, size):
        options = {"trackfd": False} if os.name == "posix" and sys.version_info >= (3, 13) else {}
        return super().__new__(cls, file.fileno(), size, access=mmap.ACCESS_WRITE, **options)

    def __init__(self, file, size):
        self.file = file

    def close(self):
        super().close()
        self.file.close()

    def __del__(self):
        # A failed constructor can leave a partially initialized object.
        if hasattr(self, "file"):
            try:
                self.close()
            except (BufferError, OSError):
                pass


def _reserve_backing_file(file, size, directory):
    fd = file.fileno()
    if sys.platform == "linux":
        kind = _linux_filesystem(fd)
        if kind in ("tmpfs", "ramfs", "devtmpfs", "hugetlbfs"):
            raise OSError(f"{directory} is on {kind}")
    if shutil.disk_usage(directory).free < size + _DISK_HEADROOM_BYTES:
        raise OSError(f"Insufficient space in {directory} for {size / 1024**3:.2f} GiB")
    if os.name == "nt":
        _reserve_windows(fd, size)
        file.truncate(size)
    elif hasattr(os, "posix_fallocate"):
        os.posix_fallocate(fd, 0, size)
    else:
        file.truncate(size)


def _map_file(images, size, directory):
    file = tempfile.TemporaryFile(dir=directory)
    try:
        _reserve_backing_file(file, size, directory)
        owner = _MappedStorage(file, size)
    except BaseException:
        file.close()
        raise
    try:
        tensor = torch.frombuffer(owner, dtype=images.dtype)
    except BaseException:
        owner.close()
        raise
    return tensor.view(images.shape)


def _mapped_output(images, size):
    configured = os.environ.get("VIDEO_TEXT_TRACKING_TEMP_DIR") or os.environ.get("ASSETLOCK_TEMP_DIR")
    if configured:
        folders = [os.path.abspath(os.path.expanduser(configured))]
    else:
        folders = [tempfile.gettempdir()]
        if sys.platform == "linux":
            folders.append("/var/tmp")

    failures = []
    for directory in dict.fromkeys(map(os.path.realpath, folders)):
        try:
            result = _map_file(images, size, directory)
        except OSError as exc:
            failures.append(str(exc))
            continue
        return result
    raise OSError(" | ".join(failures))


def _allocate_output(images):
    size = images.numel() * images.element_size()
    if size >= _SPILL_BYTES:
        try:
            return _mapped_output(images, size), "temporary file"
        except OSError as exc:
            log.warning("Video Text Tracking | %s | falling back to RAM", exc)
    try:
        return torch.empty(tuple(images.shape), dtype=images.dtype, device="cpu"), "RAM"
    except (MemoryError, RuntimeError) as exc:
        if isinstance(exc, RuntimeError) and not any(
            msg in str(exc).lower() for msg in ("allocate memory", "out of memory", "not enough memory")
        ):
            raise
        if size >= _SPILL_BYTES:
            raise
    return _mapped_output(images, size), "temporary file"


class SparseEdit(NamedTuple):
    index: int
    x: int
    y: int
    width: int
    indices: np.ndarray
    colors: np.ndarray

    def apply(self, frame):
        rows, cols = np.divmod(self.indices.astype(np.int64), self.width)
        frame[self.y + rows, self.x + cols, :3] = torch.from_numpy(self.colors).to(dtype=frame.dtype)


def _sparse_edit(image, index, patch, strength):
    h, w = patch.alpha.shape
    weight = _blend_weight(patch, strength)
    measured = patch.alpha >= patch.measure_at
    if not measured.any():
        return None, patch.error_before
    chosen = weight > 0
    if not chosen.any():
        return None, patch.error_before
    original = image[patch.y:patch.y+h, patch.x:patch.x+w, :3].detach().to(device="cpu")
    flat = torch.from_numpy(np.flatnonzero(chosen))
    rows, cols = flat // w, flat % w
    before = original[rows, cols]
    colors = torch.lerp(before.float(), torch.from_numpy(np.asarray(patch.pixels()[chosen], dtype=np.float32)),
                        torch.from_numpy(weight[chosen, None])).to(dtype=image.dtype)
    diff = (colors.float() - before.float()).abs().amax(dim=1)
    keep = diff >= (_GlyphGate.MIN_PIXEL_CHANGE if patch.ink_mix is not None else 1e-6)
    if patch.ink_mix is not None:
        # Do not materialize a video for a handful of sub-visible changes.
        minimum = max(_GLYPH_MIN_PIXELS, math.ceil((patch.alpha >= patch.measure_at).sum() * _GlyphGate.MIN_CHANGED_FRACTION))
        if int(keep.sum()) < minimum or float(diff[keep].sum()) < _GlyphGate.MIN_TOTAL_CHANGE:
            return None, patch.error_before
    elif not keep.any():
        return None, patch.error_before
    edit = SparseEdit(index, patch.x, patch.y, w, flat[keep].numpy().astype(np.uint32),
                      colors[keep].float().numpy())
    # The aligned-reference error remains independent of the proposed replacement.
    target = original.float().numpy().copy()
    rr, cc = np.divmod(edit.indices.astype(np.int64), w)
    target[rr, cc] = edit.colors
    error = float(np.abs(target[measured] - patch.rgb[measured]).mean())
    return edit, error


class PatchJournal:
    """Sparse frame edits on a bounded spool, indexed by source frame number."""

    def __init__(self):
        self.file = tempfile.SpooledTemporaryFile(max_size=_PATCH_SPOOL_BYTES, mode="w+b")
        self.offsets = {}
        self.pixels = self.payload = 0

    @property
    def count(self):
        return len(self.offsets)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.file.close()

    def append(self, edit):
        if edit.index < 0 or edit.index in self.offsets:
            raise ValueError(f"Invalid or duplicate edit frame: {edit.index}")
        self.file.seek(0, os.SEEK_END)
        offset = self.file.tell()
        np.save(self.file, np.array(edit[:4], np.int64), allow_pickle=False)
        np.save(self.file, edit.indices, allow_pickle=False)
        np.save(self.file, edit.colors, allow_pickle=False)
        self.offsets[edit.index] = offset
        self.pixels += len(edit.indices)
        self.payload += edit.indices.nbytes + edit.colors.nbytes

    def _read(self, index):
        self.file.seek(self.offsets[index])
        header = np.load(self.file, allow_pickle=False)
        indices = np.load(self.file, allow_pickle=False)
        colors = np.load(self.file, allow_pickle=False)
        if int(header[0]) != index:
            raise RuntimeError("Video Text Tracking patch journal index mismatch")
        return SparseEdit(*map(int, header), indices, colors)

    def render(self, images):
        if not self.offsets:
            return images, "input"
        if max(self.offsets) >= len(images):
            raise ValueError("Patch journal includes a frame outside the input batch")
        output, storage = _allocate_output(images)
        for index in range(len(images)):
            _interrupt()
            output[index].copy_(images[index].detach())
            if index in self.offsets:
                self._read(index).apply(output[index])
        return output, storage


def _reference_preview(ref):
    alpha = ref.alpha
    x, y, w, h = cv2.boundingRect((alpha > .02 * ref.peak_alpha).astype(np.uint8))
    if not w or not h:
        return None
    area = np.s_[y:y+h, x:x+w]
    opacity = alpha[area]
    pixels = np.clip(ref.premultiplied[area] / np.maximum(opacity[..., None], _EPS), 0, 1)
    bgra = np.dstack((pixels[..., ::-1], opacity))
    ratio = min(1.0, _REPORT_PREVIEW_SIDE / max(h, w))
    if ratio < 1:
        bgra = cv2.resize(bgra, (max(1, round(w * ratio)), max(1, round(h * ratio))), interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".png", np.rint(bgra * 255).astype(np.uint8))
    if not ok:
        return None
    return {"data": "data:image/png;base64," + base64.b64encode(encoded).decode("ascii"),
            "width": w, "height": h}


def _progress(total):
    try:
        from comfy.utils import ProgressBar
    except ImportError:
        return None
    return ProgressBar(total)


def _interrupt():
    try:
        import comfy.model_management as mm
    except ImportError:
        return
    check = getattr(mm, "throw_exception_if_processing_interrupted", None)
    if check is not None:
        check()


def _status(
    frames, tracked, processed, reasons,
    confidence, error, output_error, elapsed, mode, recovered,
):
    lines = [
        "Video Text Tracking",
        f"Mode: {mode}",
        f"Frames: {frames}",
        f"Tracked: {tracked}",
        f"Processed: {processed}",
        f"Skipped: {frames - tracked}",
        f"Optical flow: {recovered}",
        f"Mean tracking score: {confidence / tracked:.3f}" if tracked else "Mean tracking score: n/a",
        f"Mean aligned RGB error (input): {error / tracked:.4f}" if tracked
        else "Mean aligned RGB error (input): n/a",
        f"Mean aligned RGB error (output): {output_error / tracked:.4f}" if tracked
        else "Mean aligned RGB error (output): n/a",
        f"Processing time: {elapsed:.2f}s",
    ]
    if reasons:
        lines.append("Skipped reasons: " + ", ".join(f"{key} ({value})"
                     for key, value in reasons.most_common()))
    return "\n".join(lines)



class Candidate(NamedTuple):
    index: int
    segment: int
    match: str
    gray: np.ndarray
    scale: np.ndarray
    pose: geom.Pose
    patch: Patch
    target: np.ndarray
    shape: tuple
    evidence: Optional[np.ndarray]


def _neighbors(sequence):
    # Reverse scan: next item has the lower source frame index.
    items = iter(sequence)
    current = next(items, None)
    later_evidence = None
    for previous_frame in items:
        linked = current is not None and previous_frame is not None and current.segment == previous_frame.segment
        yield current, previous_frame.evidence if linked else None, later_evidence
        later_evidence = current.evidence if linked else None
        current = previous_frame
    yield current, None, later_evidence



def _window(sequence, radius=_TEMPORAL_WINDOW_RADIUS):
    visited = deque(maxlen=radius)
    upcoming = deque()
    items = iter(sequence)
    for _ in range(radius + 1):
        try:
            upcoming.append(next(items))
        except StopIteration:
            break
    while upcoming:
        current = upcoming.popleft()
        # Traverse from current outwards; a missing frame or segment boundary ends support.
        neighbors = []
        if current is not None:
            for side in (reversed(visited), iter(upcoming)):
                for candidate in side:
                    if candidate is None or candidate.segment != current.segment:
                        break
                    neighbors.append(candidate)
        yield current, neighbors
        visited.append(current)
        try:
            upcoming.append(next(items))
        except StopIteration:
            pass


def _sustained_ink(item, neighbors, total, history):
    patch = item.patch
    if patch.ink_mix is None or not patch.mix.any() or total < 3:
        return patch
    if patch.reconstruction:
        confirmed = {n.index for n in neighbors
                     if n.patch.reconstruction and n.patch.artwork == patch.artwork
                     and n.patch.mix is not None and n.patch.mix.any()}
        left, right = item.index, item.index
        while left - 1 in confirmed:
            left -= 1
        while right + 1 in confirmed:
            right += 1
        if right - left + 1 < _PrintGate.MIN_RUN:
            history.rejected["short print run"] += 1
            return patch._replace(mix=np.zeros_like(patch.mix))
        fade = _PrintGate.FADE_FRAMES
        enter = fade if left == 0 else item.index - left + 1
        leave = fade if right == total - 1 else right - item.index + 1
        t = min(1., enter / fade, leave / fade)
        return patch._replace(mix=patch.mix * np.float32(t * t * (3 - 2 * t)))
    h, w = patch.alpha.shape
    count = np.zeros((h, w), np.uint8)
    dark = cv2.cvtColor(np.subtract(patch.pixels(), item.target, dtype=np.float32), cv2.COLOR_RGB2GRAY) < 0
    for neighbor in neighbors:
        if neighbor.evidence is None:
            continue
        evidence = cv2.warpPerspective(neighbor.evidence, patch.transform, (w, h))
        if patch.surface is not None:
            evidence = patch.surface.sample(evidence)
        count += (np.where(dark, evidence[..., 1], evidence[..., 0]) > _GlyphGate.TEMPORAL_EVIDENCE)
    mix = np.where(count >= _GlyphGate.MIN_NEIGHBORS, patch.mix, 0).astype(np.float32, copy=False)
    if np.any(patch.mix > mix):
        history.rejected["short glyph pulse"] += 1
    return patch._replace(mix=mix)


class TrackingSettings(NamedTuple):
    mode: str
    strength: float
    confidence: float
    preserve_color: bool
    relighting: bool
    protect: bool
    reference_mode: str

    @property
    def validate_only(self):
        return self.mode == "Validate Only"


class ReferenceSet(NamedTuple):
    views: list
    regions: list
    detail_notes: list
    unresolved: int
    invalid: int
    supplied: int

    def failure_reason(self):
        if self.unresolved:
            return "no unique label or insufficient features; use Cropped with an isolated reference"
        if self.invalid == self.supplied:
            return "invalid reference"
        return "reference has insufficient features"


def _append_preview(previews, ref, label):
    preview = _reference_preview(ref)
    if preview:
        previews.append(dict(preview, label=label))


def _prepare_views(reference_image, detail_reference, settings, backend, previews):
    views, regions, detail_notes = [], [], []
    unresolved = invalid = 0
    for image in reference_image:
        ref, detector, norm = geom._prepare_reference(image, settings.reference_mode == "Auto Label", regions)
        if norm == -1:
            unresolved += 1
            continue
        if norm is None:
            invalid += 1
            continue
        if ref is None:
            continue
        if previews is not None and not previews:
            _append_preview(previews, ref, "Tracking crop")
        if detail_reference is not None and settings.mode in ("Auto", "Logo + Text", "Validate Only"):
            detailed, note = geom._detail_texture(ref, detail_reference[0])
            detail_notes.append(note)
            if detailed is not None:
                ref = detailed
                if previews is not None and len(previews) == 1:
                    _append_preview(previews, ref, "Registered artwork")
        views.append(geom.View(ref, detector, norm, backend, settings.confidence))
    return ReferenceSet(views, regions, detail_notes, unresolved, invalid, len(reference_image))


def _validate_settings(images, reference_image, detail_reference, settings):
    geom._require_image_batch(images, "images")
    geom._require_image_batch(reference_image, "reference_image")
    if len(reference_image) > _MAX_REFERENCE_VIEWS:
        raise ValueError(f"Connect at most {_MAX_REFERENCE_VIEWS} views of the same asset.")
    if settings.mode not in _MODES:
        raise ValueError(f"Unknown Video Text Tracking mode: {settings.mode!r}.")
    if not 0.0 <= settings.strength <= 1.0:
        raise ValueError("lock_strength must be between 0 and 1.")
    if not _CONFIDENCE_RANGE[0] <= settings.confidence <= _CONFIDENCE_RANGE[1]:
        raise ValueError("tracking_confidence must be between 0.5 and 0.99.")
    if settings.reference_mode not in ("Auto Label", "Cropped"):
        raise ValueError("Unknown reference mode")
    if detail_reference is not None:
        geom._require_image_batch(detail_reference, "detail_reference")
        if len(detail_reference) != 1:
            raise ValueError("detail_reference must contain one flat label image.")


class RunStats:
    def __init__(self):
        self.reasons = Counter()
        self.skipped = []
        self.surface_rejected = Counter()
        self.tracking = Counter()
        self.matches = Counter()
        self.tracked = self.edited = self.flexible = 0
        self.rebuilt = self.artwork_edits = 0
        self.confidence = self.error_before = self.error_after = 0.0
        self.scan_time = self.render_time = 0.0
        self.changed_pixels = self.patch_bytes = 0
        self.storage = "input"

    def record(self, item, patch, edit, error_after):
        self.tracked += 1
        self.matches[item.match] += 1
        self.flexible += int(patch.surface is not None)
        self.edited += int(edit is not None)
        if edit is not None and patch.reconstruction:
            self.rebuilt += 1
            self.artwork_edits += int(patch.artwork)
        self.confidence += item.pose.confidence
        self.error_before += patch.error_before
        self.error_after += error_after

    def skip(self, index, reason):
        self.reasons[reason] += 1
        self.skipped.append(index)


class TrackingRun:
    def __init__(self, images, references, settings, backend):
        self.images = images
        self.references = references
        self.settings = settings
        self.backend = backend
        self.count = len(images)
        self.progress = _progress(self.count * 2)
        self.history = PrintHistory()
        self.audit = MotionAudit()
        self.stats = RunStats()

    def advance(self):
        _interrupt()
        if self.progress is not None:
            self.progress.update(1)

    def _make_candidate(self, index, reason, state):
        cfg = self.settings
        patch, failure = _make_patch(
            state.ref, state.pose, state.rgb, state.scale, cfg.mode, cfg.preserve_color,
            cfg.relighting, cfg.protect, self.backend, state.alpha, state.velocity,
            self.stats.surface_rejected,
        )
        if patch is None:
            return None, failure
        h, w = patch.alpha.shape
        target = state.rgb[patch.y:patch.y + h, patch.x:patch.x + w].copy()
        evidence = None
        if not cfg.validate_only:
            mix = self.history.filter(patch, target, state.pose.confidence, state.ref.peak_alpha, cfg.strength)
            patch = patch._replace(mix=mix)
            if self.count > 1:
                evidence = self.history.evidence(patch, target, state.ref.gray.shape)
        return Candidate(index, state.segment, reason, state.gray, state.scale, state.pose,
                         patch, target, state.ref.gray.shape, evidence), reason

    def _candidates(self, sequence):
        for index, reason, state in sequence:
            item = None
            if state is not None:
                try:
                    item, reason = self._make_candidate(index, reason, state)
                except (cv2.error, np.linalg.LinAlgError) as exc:
                    log.debug("Video Text Tracking frame %d: %s", index, exc)
                    reason = "OpenCV rejected frame"
            if item is None:
                self.stats.skip(index, reason)
            yield item

    def _consensus_pass(self, sequence, *, final=False):
        for item, previous_evidence, later_evidence in _neighbors(sequence):
            if item is not None and self.count > 1 and item.patch.mix is not None:
                patch = self.history.consensus(item.patch, item.target, previous_evidence,
                                               later_evidence, final=final)
                evidence = self.history.evidence(patch, item.target, item.shape, spread=False)
                item = item._replace(patch=patch, evidence=evidence)
            yield item

    def _accept_patch(self, item, nearby):
        patch = item.patch
        if patch.mix is None or patch.ink_mix is None or not patch.mix.any():
            return patch
        patch = _sustained_ink(item, nearby, self.count, self.history)
        if patch.mix.any() and not _glyph_improves(patch, item.target, self.settings.strength):
            self.history.rejected["glyph quality"] += 1
            patch = patch._replace(mix=np.zeros_like(patch.mix))
        return patch

    def _audit_edit(self, item, patch, edit):
        try:
            if patch.mix is not None:
                self.history.observe(item.index, patch, item.target, item.shape, self.settings.strength)
            frame = None
            if edit is not None:
                frame = self.images[item.index].detach().to("cpu").clone()
                edit.apply(frame)
            self.audit.observe(item.gray, item.pose, item.scale, frame)
        except cv2.error:
            self.history.reset()
            self.audit.reset()

    def _record_edits(self, candidates, journal):
        last_segment = None
        for item, nearby in _window(candidates):
            if item is None:
                last_segment = None
                continue
            if item.segment != last_segment:
                self.history.reset()
                self.audit.reset()
            last_segment = item.segment
            patch = self._accept_patch(item, nearby)
            edit, error_after = None, patch.error_before
            if patch.mix is not None and patch.mix.any():
                edit, error_after = _sparse_edit(self.images[item.index], item.index,
                                                 patch, self.settings.strength)
                if edit is None:
                    patch = patch._replace(mix=np.zeros_like(patch.mix))
                else:
                    journal.append(edit)
            self.stats.record(item, patch, edit, error_after)
            self._audit_edit(item, patch, edit)

    def run(self):
        views = self.references.views
        threshold = self.settings.confidence
        stats = self.stats
        start = time.perf_counter()
        plan = geom.scan(self.images, views, threshold, self.advance, stats.tracking)
        geom._recover_panel_gaps(self.images, views, plan, threshold, stats.tracking)
        geom._plan_print_anchors(plan, views)
        stats.scan_time = time.perf_counter() - start

        reverse = geom.backward(self.images, views, plan, threshold, self.advance)
        proposals = self._candidates(reverse)
        supported = self._consensus_pass(proposals)
        confirmed = self._consensus_pass(supported, final=True)

        with PatchJournal() as journal:
            self._record_edits(confirmed, journal)
            start = time.perf_counter()
            output, stats.storage = journal.render(self.images)
            stats.render_time = time.perf_counter() - start
            stats.changed_pixels, stats.patch_bytes = journal.pixels, journal.payload
        return output

    def report(self, elapsed):
        stats, refs = self.stats, self.references
        matches = stats.matches
        backward = matches["backward flow"] + matches["backward panel"]
        recovered = matches["flow"] + matches["panel ROI"] + matches["panel gap"] + backward
        processed = 0 if self.settings.validate_only else stats.tracked
        status = _status(self.count, stats.tracked, processed, stats.reasons,
                         stats.confidence, stats.error_before, stats.error_after,
                         elapsed, self.settings.mode, recovered)
        lines = [
            f"Edited frames: {stats.edited} | Tracked unchanged: {stats.tracked - stats.edited}",
            f"Reconstructed print: {stats.rebuilt} | Detail artwork: {stats.artwork_edits}",
            f"Non-rigid alignment: {stats.flexible}/{stats.tracked}",
        ]
        if stats.surface_rejected:
            lines.append("Alignment / glyph gates: " + ", ".join(
                f"{reason} ({n})" for reason, n in stats.surface_rejected.most_common()
            ))
        lines.append(f"Two-pass tracking | Backward recoveries: {backward}")
        lines.append(self.audit.report().lstrip() if stats.edited else "Added jitter: n/a (no edits)")
        if not self.settings.validate_only:
            lines.append(self.history.report().lstrip())
        engine = str(self.backend.device) if self.backend.device is not None else "CPU"
        if self.backend.fallback:
            engine = "CUDA → CPU (OOM)"
        panels = matches["panel match"] + matches["panel ROI"] + matches["backward panel"] + matches["panel gap"]
        lines.extend([
            f"Backend: {engine} | References: {len(refs.views)}/{refs.supplied}",
            f"Direct matches: {matches['reference match']} | Blur matches: {matches['blur match']} | Panel matches: {panels} | ROI: {matches['panel ROI']} | Gap: {matches['panel gap']}",
            f"Reference: {self.settings.reference_mode} | " + ", ".join(refs.regions),
        ])
        if refs.detail_notes:
            lines.append("Detail reference: " + "; ".join(refs.detail_notes))
        if refs.unresolved:
            lines.append(f"Unresolved labels: {refs.unresolved}")
        if refs.invalid:
            lines.append(f"Invalid references: {refs.invalid}")
        lines.extend([
            f"Feature searches: {stats.tracking['feature searches']} | Global panel searches: {stats.tracking['panel searches']}",
            f"Scan: {stats.scan_time:.2f}s | Output materialization: {stats.render_time:.2f}s",
            f"Changed pixels: {stats.changed_pixels:,} | Patch journal: {stats.patch_bytes / 1024**2:.2f} MiB",
            f"Output storage: {stats.storage}",
        ])
        if stats.skipped:
            skipped = sorted(stats.skipped)
            line = "Skipped frames (zero-based): " + ", ".join(map(str, skipped[:_REPORT_FRAME_LIMIT]))
            if len(skipped) > _REPORT_FRAME_LIMIT:
                line += f" (+{len(skipped) - _REPORT_FRAME_LIMIT} more)"
            lines.append(line)
        log.info("Video Text Tracking | %d/%d tracked | %d processed | %.2fs",
                 stats.tracked, self.count, processed, elapsed)
        return status + "\n" + "\n".join(lines)



class VideoTextTracking:
    DESCRIPTION = "Reference-guided print restoration and surface tracking. Rebuilds damaged lettering on verified labels; preserves unverified regions and sharper native print. No OCR."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "reference_image": ("IMAGE", {"tooltip": "One to eight views of the same artwork. RGB or straight RGBA."}),
                "lock_mode": (list(_MODES), {"default": "Auto"}),
                "lock_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "tracking_confidence": ("FLOAT", {"default": 0.85, "min": 0.5,
                                                  "max": 0.99, "step": 0.01}),
                "brand_color_lock": ("BOOLEAN", {"default": True,
                                                "tooltip": "Share contrast and black level across RGB channels."}),
                "adaptive_relighting": ("BOOLEAN", {"default": True}),
                "occlusion_protection": ("BOOLEAN", {"default": True,
                                                      "tooltip": "Protect regions with inconsistent appearance."}),
                "reference_mode": (["Auto Label", "Cropped"], {"default": "Auto Label",
                                    "tooltip": "Auto Label finds a framed print. Cropped uses the entire supplied image."}),
            },
            "optional": {
                "detail_reference": ("IMAGE", {"tooltip": "Experimental: high-resolution flat label artwork. The original image still drives tracking."}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("IMAGE",)
    FUNCTION = "execute"
    CATEGORY = "SOLRICKS"

    def execute(self, **kwargs):
        previews = []
        result, status = self.process(**kwargs, _preview=previews)
        return {"ui": {"srx_report": [status], "srx_preview": previews}, "result": (result,)}

    @torch.no_grad()
    def process(
        self, images: torch.Tensor, reference_image: torch.Tensor,
        lock_mode: str = "Auto", lock_strength: float = 1.0,
        tracking_confidence: float = 0.85, brand_color_lock: bool = True,
        adaptive_relighting: bool = True, occlusion_protection: bool = True,
        reference_mode: str = "Auto Label",
        _preview=None, detail_reference=None,
    ):
        settings = TrackingSettings(
            lock_mode, float(lock_strength), float(tracking_confidence), brand_color_lock,
            adaptive_relighting, occlusion_protection, reference_mode,
        )
        _validate_settings(images, reference_image, detail_reference, settings)
        start = time.perf_counter()
        count = len(images)
        if settings.strength == 0.0 and not settings.validate_only:
            return images, f"Video Text Tracking\nBypassed (lock_strength=0)\nFrames: {count}"

        backend = geom.CudaSession(_device())
        references = _prepare_views(reference_image, detail_reference, settings, backend, _preview)
        if not references.views:
            reason = references.failure_reason()
            return images, _status(count, 0, 0, Counter({reason: count}), 0., 0., 0.,
                                   time.perf_counter() - start, settings.mode, 0)
        run = TrackingRun(images, references, settings, backend)
        output = run.run()
        return output, run.report(time.perf_counter() - start)


NODE_CLASS_MAPPINGS = {"Video Text Tracking": VideoTextTracking}
NODE_DISPLAY_NAME_MAPPINGS = {"Video Text Tracking": "Video Text Tracking"}
