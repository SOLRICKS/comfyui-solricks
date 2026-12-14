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
from typing import Callable, NamedTuple, Optional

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


if __package__:
    from .VideoTextCore import (
        CudaSession, SurfaceWarp, AlignmentGate as _AlignmentGate, DetailGate as _DetailGate,
        EPS as _EPS, GLYPH_MIN_PIXELS as _GLYPH_MIN_PIXELS, GlyphGate as _GlyphGate,
        MIN_ALIGNMENT_PIXELS as _MIN_ALIGNMENT_PIXELS, MIN_BLEND_SIDE as _MIN_BLEND_SIDE,
        MIN_SURFACE_PIXELS as _MIN_SURFACE_PIXELS, OPAQUE as _OPAQUE, PrintGate as _PrintGate,
        VALID_ALPHA as _VALID_ALPHA, blend_risk as _blend_risk, blend_weight as _blend_weight,
        corners as _corners, detail_weight as _detail_weight, device as _device,
        glyph_improves as _glyph_improves, glyph_proposal as _glyph_proposal, gray as _gray,
        match_softness as _match_softness, pixels as _pixels, project as _project,
        protect_occlusion as _protect_occlusion, reconstruct_print as _reconstruct_print,
        refine_translation as _refine_translation, relight as _relight,
        require_image_batch as _require_image_batch, shifted_print as _shifted_print,
        surface_warp as _surface_warp, warp_surface as _warp_surface,
    )
else:
    from VideoTextCore import (
        CudaSession, SurfaceWarp, AlignmentGate as _AlignmentGate, DetailGate as _DetailGate,
        EPS as _EPS, GLYPH_MIN_PIXELS as _GLYPH_MIN_PIXELS, GlyphGate as _GlyphGate,
        MIN_ALIGNMENT_PIXELS as _MIN_ALIGNMENT_PIXELS, MIN_BLEND_SIDE as _MIN_BLEND_SIDE,
        MIN_SURFACE_PIXELS as _MIN_SURFACE_PIXELS, OPAQUE as _OPAQUE, PrintGate as _PrintGate,
        VALID_ALPHA as _VALID_ALPHA, blend_risk as _blend_risk, blend_weight as _blend_weight,
        corners as _corners, detail_weight as _detail_weight, device as _device,
        glyph_improves as _glyph_improves, glyph_proposal as _glyph_proposal, gray as _gray,
        match_softness as _match_softness, pixels as _pixels, project as _project,
        protect_occlusion as _protect_occlusion, reconstruct_print as _reconstruct_print,
        refine_translation as _refine_translation, relight as _relight,
        require_image_batch as _require_image_batch, shifted_print as _shifted_print,
        surface_warp as _surface_warp, warp_surface as _warp_surface,
    )


log = logging.getLogger("SOLRICKS")

# Node input and reporting limits.
_MAX_REFERENCE_VIEWS = 8
_CONFIDENCE_RANGE = (0.5, 0.99)
_ARTWORK_SCALE_RANGE = (0.9, 1.3)
_TURN_AWAY_RANGE = (0.0, 0.9)
_DEFAULT_TURN_AWAY_CUTOFF = 0.35
_REPORT_FRAME_LIMIT = 20
_TURN_FADE_WIDTH = 0.15
_MODES = ("Auto", "Logo + Text", "Asset Surface", "Validate Only")
_SPILL_BYTES = 512 * 1024**2
_PATCH_SPOOL_BYTES = 16 * 1024**2
_DISK_HEADROOM_BYTES = 256 * 1024**2
_MIN_EDIT_PIXELS = 24
_TEMPORAL_ONE_NEIGHBOR = 0.65
_TEMPORAL_BOTH = 0.45
_TEMPORAL_SLACK = 0.035
_FLICKER_LIMIT = 0.04


_MEASURE_ALPHA = 0.75
_LOCKED_ARTWORK_ALPHA = 0.5
_LOCKED_ARTWORK_MIN_VISIBLE = 0.85
_REPORT_PREVIEW_SIDE = 320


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
    surface: Optional[SurfaceWarp] = None
    repair: Optional[np.ndarray] = None
    ink_mix: Optional[np.ndarray] = None
    artwork: bool = False
    reconstruction: bool = False
    locked: bool = False

    def pixels(self):
        return self.rgb if self.repair is None else self.repair


class _PatchROI(NamedTuple):
    bounds: tuple[int, int, int, int]
    projected: np.ndarray
    offset: np.ndarray
    work_to_roi: np.ndarray
    original_to_roi: np.ndarray
    visible: Optional[np.ndarray]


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
            if patch.locked:
                return patch.ink_mix.copy()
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
            rgb, _ = _pixels(output)
            if rgb is None:
                self.reset()
                return
            result, _ = _gray(rgb, geom.TRACK_SIDE)

        old, mid = self.older, self.middle
        self.older = mid
        points = getattr(pose, "audit_points", None)
        self.middle = gray, result, pose.frame_points if points is None else points
        if old is None:
            return
        if all(frame[0] is frame[1] for frame in (old, mid, self.middle)):
            return

        points = mid[2]
        points = np.ascontiguousarray(points[::max(1, math.ceil(len(points) / _AUDIT_MAX_POINTS))], dtype=np.float32)
        pts = points.reshape(-1, 1, 2)
        valid = np.ones(len(points), dtype=bool)
        extra = np.zeros_like(points)
        for neighbor in (old, self.middle):
            for channel, sign in ((0, -1), (1, 1)):
                q, ok, err = cv2.calcOpticalFlowPyrLK(
                    mid[channel], neighbor[channel], pts, None, winSize=(21, 21), maxLevel=2,
                )
                if q is None or ok is None or err is None:
                    return
                q = q.reshape(-1, 2)
                valid &= (ok.ravel() > 0) & (err.ravel() < _AUDIT_MAX_LK_ERROR) & np.isfinite(q).all(axis=1)
                extra += sign * (q - points)
        if valid.sum() >= max(geom.MIN_MATCHES, len(points) // 2):
            delta = np.linalg.norm(extra[valid] / np.diag(scale)[:2], axis=1)
            self.samples.append(float(np.percentile(delta, 90)))

    def report(self):
        if not self.samples:
            return "\nTemporal consistency score: n/a"
        rms = float(np.sqrt(np.mean(np.square(self.samples))))
        return (f"\nTemporal consistency score: {100 / (1 + rms):.2f}/100"
                f"\nAdded jitter p90 RMS: {rms:.4f} px/frame² ({len(self.samples)} samples)")


def _project_surface(
    ref: geom.Reference, support: np.ndarray, work: np.ndarray, original: np.ndarray,
    shape: tuple[int, int], backend: Optional[CudaSession], sharp: bool = False, locked: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    if not locked:
        return _warp_surface(ref, support, work, original, shape, backend, sharp=sharp)
    levels = ref.print_levels
    if not levels:
        return _warp_surface(ref, support, work, original, shape, backend, sharp=True)
    quad = _project(_corners(ref.alpha.shape), original)
    if quad is None:
        return _warp_surface(ref, support, work, original, shape, backend, sharp=True)
    sides = np.linalg.norm(quad - np.roll(quad, -1, axis=0), axis=1)
    h, w = ref.alpha.shape
    ratio = min(sides[0] / w, sides[2] / w, sides[1] / h, sides[3] / h)
    lod = float(np.clip(-math.log2(max(ratio, _EPS)) - 0.35, 0, len(levels) - 1))
    index = int(lod)
    first = levels[index]
    rel = np.linalg.inv(ref.scale) @ first.scale
    color, opacity = _warp_surface(first, support, work, original @ rel, shape, backend, sharp=lod < 0.15)
    fraction = np.float32(lod - index)
    if fraction < 0.005 or index == len(levels) - 1:
        return color, opacity
    second = levels[index + 1]
    other, other_alpha = _warp_surface(second, support, work, original @ (np.linalg.inv(ref.scale) @ second.scale), shape, backend)
    a = opacity * (1 - fraction)
    b = other_alpha * fraction
    total = a + b
    result = (color * a[..., None] + other * b[..., None]) / np.maximum(total[..., None], _EPS)
    return np.asarray(result, dtype=np.float32), np.asarray(total, dtype=np.float32)


def _patch_roi(
    ref: geom.Reference, pose: geom.Pose, frame_shape: tuple[int, ...], scale: np.ndarray,
    frame_alpha: Optional[np.ndarray], full_surface: bool, artwork_scale: float,
) -> tuple[Optional[_PatchROI], Optional[str]]:
    """Project the reference and establish the clipped frame-space crop."""
    transform = pose.matrix
    if (
        ref.detail
        and not full_surface
        and pose.panel_adjustment is None
        and pose.print_matrix is None
    ):
        return None, "artwork requires a verified panel"
    if pose.print_matrix is not None:
        transform = pose.print_matrix
    elif pose.panel_adjustment is not None:
        transform = transform @ pose.panel_adjustment
    to_frame = np.linalg.inv(scale) @ transform
    projected = _project(_corners(ref.gray.shape), to_frame)
    if projected is None:
        return None, "invalid projection"
    roi_points = projected
    if ref.detail and ref.panel is not None:
        expanded_ref = geom.artwork_expanded_corners(
            ref.artwork_corners if full_surface and ref.artwork_corners is not None else ref.panel.corners,
            artwork_scale,
        )
        expanded_frame = None if expanded_ref is None else _project(expanded_ref, to_frame)
        if expanded_frame is None:
            return None, "invalid artwork overscan projection"
        roi_points = np.vstack((projected, expanded_frame))
    h, w = frame_shape[:2]
    x0 = max(0, math.floor(float(roi_points[:, 0].min())) - 2)
    y0 = max(0, math.floor(float(roi_points[:, 1].min())) - 2)
    x1 = min(w, math.ceil(float(roi_points[:, 0].max())) + 3)
    y1 = min(h, math.ceil(float(roi_points[:, 1].max())) + 3)
    if x1 - x0 < _MIN_BLEND_SIDE or y1 - y0 < _MIN_BLEND_SIDE:
        return None, "surface outside frame"

    offset = np.array(((1, 0, -x0), (0, 1, -y0), (0, 0, 1)), dtype=np.float64)
    work_to_roi = offset @ to_frame
    original_to_roi = work_to_roi @ ref.scale
    shape = (x1 - x0, y1 - y0)
    visible = None if frame_alpha is None else frame_alpha[y0:y1, x0:x1] > 0
    if pose.panel_adjustment is not None or pose.print_matrix is not None:
        points = pose.frame_points
        if ref.detail and ref.panel is not None:
            stabilized_points = _project(expanded_ref, transform)
            if stabilized_points is not None:
                points = stabilized_points
        elif pose.print_matrix is not None and ref.panel is not None:
            stabilized_points = _project(ref.panel.corners, transform)
            if stabilized_points is not None:
                points = stabilized_points
        panel = _project(points, offset @ np.linalg.inv(scale))
        if panel is None:
            return None, "invalid panel"
        inside = np.zeros(shape[::-1], np.uint8)
        cv2.fillConvexPoly(inside, np.rint(panel).astype(np.int32), 1)
        inside = cv2.erode(inside, None, iterations=0 if ref.print_lock else 2).astype(bool)
        visible = inside if visible is None else visible & inside
    return _PatchROI((x0, y0, x1, y1), projected, offset, work_to_roi,
                     original_to_roi, visible), None


def _locked_artwork_patch(
    source: np.ndarray, target: np.ndarray, alpha: np.ndarray,
    x0: int, y0: int, work_to_roi: np.ndarray, protect: bool,
) -> tuple[Optional[Patch], str]:
    """Keep the whole artwork opaque except where occlusion is verified."""
    valid = alpha >= _LOCKED_ARTWORK_ALPHA
    if valid.sum() < _MIN_SURFACE_PIXELS:
        return None, "empty surface"
    opacity = valid.astype(np.float32)
    if protect:
        protected = _protect_occlusion(source, target, opacity, locked=True)
        if (
            protected is not None
            and np.count_nonzero(protected >= _LOCKED_ARTWORK_ALPHA) >= _LOCKED_ARTWORK_MIN_VISIBLE * valid.sum()
        ):
            opacity = (protected >= _LOCKED_ARTWORK_ALPHA).astype(np.float32)
    if opacity.sum() < _MIN_SURFACE_PIXELS:
        return None, "no reliable visible surface"
    error = float(np.mean(np.abs(source[valid] - target[valid])))
    return Patch(x0, y0, np.ascontiguousarray(source), opacity, error, _MEASURE_ALPHA,
                 transform=work_to_roi, ink_mix=np.ones_like(opacity), artwork=True,
                 reconstruction=True, locked=True), "surface accepted"


def _align_patch_translation(
    source: np.ndarray, target: np.ndarray, alpha: np.ndarray, scale: np.ndarray,
    support_work: np.ndarray, original_to_roi: np.ndarray, work_to_roi: np.ndarray,
    warp_asset: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    preserve_color: bool, relighting: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    correction = _refine_translation(source, target, alpha, max(2.0, 4.0 / scale[0, 0]))
    if correction is not None:
        shifted, shifted_alpha = warp_asset(
            correction @ support_work, correction @ original_to_roi,
        )
        interior = (alpha >= _OPAQUE) & (shifted_alpha >= _OPAQUE)
        if int(interior.sum()) < _MIN_ALIGNMENT_PIXELS:
            interior = (alpha >= _VALID_ALPHA) & (shifted_alpha >= _VALID_ALPHA)
        if int(interior.sum()) >= _MIN_ALIGNMENT_PIXELS:
            cmp_src = _relight(source, target, interior, preserve_color) if relighting else source
            cmp_dst = _relight(shifted, target, interior, preserve_color) if relighting else shifted
            before = np.mean(np.abs(cmp_src[interior] - target[interior]))
            after = np.mean(np.abs(cmp_dst[interior] - target[interior]))
            if after < before * _AlignmentGate.TRANSLATION_MAX_LOSS:
                source, alpha = shifted, shifted_alpha
                work_to_roi = correction @ work_to_roi
    return source, alpha, work_to_roi


def _register_patch_surface(
    source: np.ndarray, target: np.ndarray, alpha: np.ndarray,
    ref: geom.Reference, pose: geom.Pose, work_to_roi: np.ndarray,
    offset: np.ndarray, scale: np.ndarray, single_matrix: bool, mode: str,
    visible: Optional[np.ndarray], diagnostics,
) -> tuple[np.ndarray, np.ndarray, Optional[SurfaceWarp]]:
    src_points = _project(pose.reference_points, work_to_roi)
    dst_points = _project(pose.frame_points, offset @ np.linalg.inv(scale))
    matches = None if src_points is None or dst_points is None else (src_points, dst_points)
    allow_dis = not single_matrix and (mode == "Asset Surface" or pose.coarse or ref.panel is None)
    try:
        surface = (_surface_warp(source, target, alpha, matches, diagnostics)
                   if allow_dis else None)
    except cv2.error as exc:
        log.debug("Local registration failed: %s", exc)
        surface = None
    if surface is not None:
        source = surface.sample(source)
        alpha = surface.sample(alpha) * surface.reliable
        if visible is not None:
            alpha *= visible
    return source, alpha, surface


def _make_patch(
    ref: geom.Reference, pose: geom.Pose, frame: np.ndarray, scale: np.ndarray, mode: str,
    preserve_color: bool, relighting: bool, protect: bool, backend: Optional[CudaSession] = None,
    frame_alpha: Optional[np.ndarray] = None, velocity: Optional[np.ndarray] = None, diagnostics=None,
    artwork_scale: float = geom.DEFAULT_ARTWORK_SCALE,
) -> tuple[Optional[Patch], str]:
    full_surface = ref.detail and ref.print_lock and ref.panel is not None and mode == "Logo + Text"
    support = np.ones(ref.gray.shape, np.float32) if full_surface else geom.edit_mask(ref, pose, mode)
    if support is None:
        return None, "insufficient surface coverage"

    roi, failure = _patch_roi(ref, pose, frame.shape, scale, frame_alpha, full_surface, artwork_scale)
    if roi is None:
        return None, failure
    (x0, y0, x1, y1), projected, offset, work_to_roi, original_to_roi, visible = roi
    shape = (x1 - x0, y1 - y0)
    peak_alpha = ref.peak_alpha

    verified_print = ((ref.print_lock or pose.confidence >= _PrintGate.CONFIDENCE) and
                      (pose.print_matrix is not None or (ref.print_lock and pose.panel_adjustment is not None)))
    sharp = verified_print and ref.panel is not None and mode != "Asset Surface"

    support_mask = support
    support_work = work_to_roi
    if ref.detail and ref.panel is not None:
        support_mask = (ref.alpha > 0 if full_surface else ref.alpha >= geom.PanelGate.EDIT_ALPHA * peak_alpha).astype(np.float32)
        support_work = original_to_roi

    def warp_asset(work_matrix, original_matrix):
        matrix_for_support = original_matrix if (ref.detail and ref.panel is not None) else work_matrix
        color, opacity = _project_surface(ref, support_mask, matrix_for_support, original_matrix, shape,
                                          backend, sharp=sharp, locked=ref.print_lock)
        opacity /= peak_alpha
        if visible is not None:
            opacity *= visible
        return color, opacity

    source, alpha = warp_asset(support_work, original_to_roi)
    target = frame[y0:y1, x0:x1]
    if full_surface:
        return _locked_artwork_patch(source, target, alpha, x0, y0, work_to_roi, protect)
    magnification = math.sqrt(
        float(cv2.contourArea(projected)) / max(1, ref.alpha.size)
    )

    single_matrix = (pose.panel_adjustment is not None or pose.print_matrix is not None
                     or (mode == "Logo + Text" and not pose.coarse))
    allow_translation = (
        not single_matrix
        and (mode == "Asset Surface" or pose.coarse or pose.confidence < _PrintGate.CONFIDENCE)
    )
    if allow_translation:
        source, alpha, work_to_roi = _align_patch_translation(
            source, target, alpha, scale, support_work, original_to_roi, work_to_roi,
            warp_asset, preserve_color, relighting,
        )

    source, alpha, surface = _register_patch_surface(
        source, target, alpha, ref, pose, work_to_roi, offset, scale,
        single_matrix, mode, visible, diagnostics,
    )
    if surface is None and pose.coarse:
        return None, "unverified deformation"

    return _finish_patch(source, target, alpha, peak_alpha, x0, y0, work_to_roi,
                         surface, magnification, velocity, preserve_color, relighting, protect,
                         panel=ref.panel is not None and mode != "Asset Surface", diagnostics=diagnostics,
                         trusted=getattr(ref, "detail", False),
                         verified_print=verified_print, locked=ref.print_lock)


def _finish_patch(source, target, alpha, peak_alpha, x0, y0, work_to_roi,
                  surface, magnification, velocity, preserve_color, relighting, protect,
                  panel=False, diagnostics=None, trusted=False, verified_print=False, locked=False):
    source = np.asarray(source, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    alpha = np.asarray(alpha, dtype=np.float32)
    valid = alpha >= _VALID_ALPHA
    if int(valid.sum()) < _MIN_SURFACE_PIXELS:
        return None, "empty surface"

    original_print = source
    if relighting:
        source = _relight(source, target, valid, preserve_color)
    print_source = ((source if trusted else original_print) if locked else source) if verified_print and panel else None
    if not trusted:
        source = _match_softness(source, target, alpha, magnification, velocity)
    if protect:
        protected_alpha = _protect_occlusion(source, target, alpha, locked=locked and print_source is not None)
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
            rebuilt, reason = _reconstruct_print(print_source, target, coverage, magnification, trusted,
                                                 locked=locked)
            if rebuilt is not None:
                replacement, ink_mix = rebuilt
                print_error = float(np.mean(np.abs(print_source[valid] - target[valid])))
                return patch._replace(rgb=np.ascontiguousarray(print_source), error_before=print_error,
                                      repair=replacement, ink_mix=ink_mix, artwork=trusted,
                                      reconstruction=True, locked=locked), "surface accepted"
            if diagnostics is not None and reason:
                diagnostics[reason] += 1
            if locked and trusted:
                return None, reason or "print reconstruction rejected"
        if locked:
            return patch._replace(ink_mix=np.zeros_like(alpha)), "surface accepted"
        replacement, ink_mix, reason = _glyph_proposal(source, target, coverage, magnification)
        if reason and diagnostics is not None:
            diagnostics[reason] += 1
        patch = patch._replace(repair=np.asarray(replacement, dtype=np.float32),
                               ink_mix=np.asarray(ink_mix, dtype=np.float32))
    return patch, "surface accepted"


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
    """Keep the backing mapping alive while tensor views exist."""

    def __new__(cls, file, size):
        options = {"trackfd": False} if os.name == "posix" and sys.version_info >= (3, 13) else {}
        return super().__new__(cls, file.fileno(), size, access=mmap.ACCESS_WRITE, **options)

    def __init__(self, file, size):
        self.file = file

    def close(self):
        super().close()
        self.file.close()

    def __del__(self):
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
    original = image[patch.y:patch.y + h, patch.x:patch.x + w, :3].detach().to(device="cpu")
    flat = torch.from_numpy(np.flatnonzero(chosen))
    rows, cols = flat // w, flat % w
    before = original[rows, cols]
    colors = torch.lerp(before.float(), torch.from_numpy(np.asarray(patch.pixels()[chosen], dtype=np.float32)),
                        torch.from_numpy(weight[chosen, None])).to(dtype=image.dtype)
    diff = (colors.float() - before.float()).abs().amax(dim=1)
    keep = diff >= (_GlyphGate.MIN_PIXEL_CHANGE if patch.ink_mix is not None else 1e-6)
    if patch.ink_mix is not None:
        minimum = max(_GLYPH_MIN_PIXELS, math.ceil((patch.alpha >= patch.measure_at).sum() * _GlyphGate.MIN_CHANGED_FRACTION))
        if int(keep.sum()) < minimum or float(diff[keep].sum()) < _GlyphGate.MIN_TOTAL_CHANGE:
            return None, patch.error_before
    elif not keep.any():
        return None, patch.error_before
    edit = SparseEdit(index, patch.x, patch.y, w, flat[keep].numpy().astype(np.uint32),
                      colors[keep].float().numpy())
    target = original.float().numpy().copy()
    rr, cc = np.divmod(edit.indices.astype(np.int64), w)
    target[rr, cc] = edit.colors
    error = float(np.abs(target[measured] - patch.rgb[measured]).mean())
    return edit, error


class PatchJournal:
    """Store sparse edits by frame index without retaining a second video batch."""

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
    x, y, w, h = cv2.boundingRect((alpha > 0.02 * ref.peak_alpha).astype(np.uint8))
    if not w or not h:
        return None
    area = np.s_[y:y + h, x:x + w]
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


def _view_visibility(pose, ref, cutoff):
    """Fade artwork as the panel turns edge-on."""
    if cutoff <= 0 or ref.panel is None:
        return 1.0
    if pose.print_matrix is not None:
        transform = pose.print_matrix
    elif pose.panel_adjustment is not None:
        transform = pose.matrix @ pose.panel_adjustment
    else:
        transform = pose.matrix
    q = _project(ref.panel.corners, transform)
    if q is None:
        return 1.0

    def aspect(c):
        top, bottom = np.linalg.norm(c[1] - c[0]), np.linalg.norm(c[2] - c[3])
        left, right = np.linalg.norm(c[3] - c[0]), np.linalg.norm(c[2] - c[1])
        return 0.5 * (top + bottom) / max(0.5 * (left + right), _EPS)

    ratio = aspect(q) / max(aspect(ref.panel.corners), _EPS)
    ratio = min(ratio, 1.0 / max(ratio, _EPS))
    t = float(np.clip((ratio - cutoff) / _TURN_FADE_WIDTH, 0.0, 1.0))
    return t * t * (3 - 2 * t)


def _neighbors(sequence):
    items = iter(sequence)
    current = next(items, None)
    later_evidence = None
    for earlier_frame in items:
        linked = (
            current is not None
            and earlier_frame is not None
            and current.segment == earlier_frame.segment
        )
        yield current, earlier_frame.evidence if linked else None, later_evidence
        later_evidence = current.evidence if linked else None
        current = earlier_frame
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
        t = min(1.0, enter / fade, leave / fade)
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
    turn_away_cutoff: float = _DEFAULT_TURN_AWAY_CUTOFF
    artwork_scale: float = geom.DEFAULT_ARTWORK_SCALE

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

    def has_locked_artwork(self):
        return any(view.ref.detail and view.ref.print_lock for view in self.views)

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
    detail_image = None
    if detail_reference is not None and settings.mode in ("Auto", "Logo + Text", "Validate Only"):
        detail_image = detail_reference[0]
    replace_artwork = detail_image is not None and settings.mode == "Logo + Text"
    auto_label = settings.reference_mode == "Auto Label"
    for image in reference_image:
        ref, detector, norm = geom.prepare_reference(
            image, auto_label, regions, full_surface=replace_artwork,
        )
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
        if detail_image is not None:
            detailed, note = geom.detail_texture(ref, detail_image, settings.artwork_scale)
            detail_notes.append(note)
            if detailed is None and replace_artwork:
                invalid += 1
                continue
            if detailed is not None:
                ref = detailed
                if previews is not None and len(previews) == 1:
                    _append_preview(previews, ref, "Registered artwork")
        if settings.mode == "Logo + Text" and ref.panel is not None and ref.detail:
            ref = geom.print_pyramid(ref)
        views.append(geom.View(ref, detector, norm, backend, settings.confidence))
    references = ReferenceSet(views, regions, detail_notes, unresolved, invalid, len(reference_image))
    if replace_artwork and not references.has_locked_artwork():
        reasons = "; ".join(detail_notes) if detail_notes else "no valid label panel found"
        raise ValueError(
            f"Could not register detail_reference to a complete label panel ({reasons}). "
            "Use a reference_image showing the full label boundary with Auto Label or Cropped."
        )
    return references


def _validate_settings(images, reference_image, detail_reference, settings):
    _require_image_batch(images, "images")
    _require_image_batch(reference_image, "reference_image")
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
        _require_image_batch(detail_reference, "detail_reference")
        if len(detail_reference) != 1:
            raise ValueError("detail_reference must contain one flat label image.")
    if not _ARTWORK_SCALE_RANGE[0] <= settings.artwork_scale <= _ARTWORK_SCALE_RANGE[1]:
        raise ValueError("artwork_scale must be between 0.9 and 1.3.")
    if not _TURN_AWAY_RANGE[0] <= settings.turn_away_cutoff <= _TURN_AWAY_RANGE[1]:
        raise ValueError("turn_away_cutoff must be between 0 and 0.9.")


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
            self.stats.surface_rejected, artwork_scale=cfg.artwork_scale,
        )
        if patch is None:
            return None, failure
        h, w = patch.alpha.shape
        target = state.rgb[patch.y:patch.y + h, patch.x:patch.x + w].copy()
        evidence = None
        if not cfg.validate_only:
            visibility = _view_visibility(state.pose, state.ref, cfg.turn_away_cutoff)
            if visibility <= 0.0:
                return None, "turned away"
            mix = self.history.filter(patch, target, state.pose.confidence,
                                      state.ref.peak_alpha, cfg.strength)
            if visibility < 1.0 and mix is not None:
                mix = mix * np.float32(visibility)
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
            if (
                item is not None
                and self.count > 1
                and item.patch.mix is not None
                and not item.patch.locked
            ):
                patch = self.history.consensus(item.patch, item.target, previous_evidence,
                                               later_evidence, final=final)
                evidence = self.history.evidence(patch, item.target, item.shape, spread=False)
                item = item._replace(patch=patch, evidence=evidence)
            yield item

    def _accept_patch(self, item, nearby):
        patch = item.patch
        if patch.locked or patch.mix is None or patch.ink_mix is None or not patch.mix.any():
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
        geom.upgrade_coarse_poses(self.images, views, plan, threshold, stats.tracking)
        geom.recover_panel_gaps(self.images, views, plan, threshold, stats.tracking)
        geom.recover_rim_gaps(self.images, views, plan, threshold, stats.tracking)
        geom.recover_surface_runs(self.images, views, plan, threshold, stats.tracking)
        geom.stabilize_print_rims(self.images, views, plan, threshold, stats.tracking)
        geom.extend_surface_tracks(self.images, views, plan, threshold, stats.tracking)
        geom.interpolate_surface_gaps(self.images, views, plan, stats.tracking)
        geom.plan_print_anchors(plan, views)
        stats.scan_time = time.perf_counter() - start

        reverse = geom.backward(self.images, views, plan, threshold, self.advance)
        proposals = self._candidates(reverse)
        supported = self._consensus_pass(proposals)
        confirmed = self._consensus_pass(supported, final=True)

        with PatchJournal() as journal:
            self._record_edits(confirmed, journal)
            artwork_requested = (
                self.settings.mode == "Logo + Text" and
                self.references.has_locked_artwork()
            )
            if artwork_requested and stats.artwork_edits == 0:
                reasons = ", ".join(
                    f"{name} ({count})" for name, count in stats.reasons.most_common(6)
                ) or "no editable visible panel was confirmed"
                raise RuntimeError(
                    "Artwork was registered, but no frame received the replacement "
                    f"({reasons})."
                )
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
        motion_pairs = stats.tracking["motion pairs"]
        if motion_pairs:
            before = stats.tracking["motion residual before"] / motion_pairs
            after = stats.tracking["motion residual after"] / motion_pairs
            lines.append(f"Motion sync residual: {before:.3f} -> {after:.3f} px ({motion_pairs} pairs)")
        rim_frames = stats.tracking["rim stabilized frames"]
        rim_gaps = stats.tracking["rim gap recoveries"]
        if rim_frames or rim_gaps:
            lines.append(f"Surface lock: {rim_frames} stabilized | Rim gap recoveries: {rim_gaps}")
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
        if refs.views and stats.skipped:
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
                "lock_mode": (list(_MODES), {"default": "Auto", "tooltip": "Auto restores confirmed damage. Logo + Text with detail_reference projects the registered artwork onto the verified label panel."}),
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
                "detail_reference": ("IMAGE", {"tooltip": "Flat replacement label artwork. In Logo + Text mode it is projected over the verified panel; the original reference drives tracking."}),
                "turn_away_cutoff": ("FLOAT", {"default": _DEFAULT_TURN_AWAY_CUTOFF, "min": _TURN_AWAY_RANGE[0], "max": _TURN_AWAY_RANGE[1], "step": 0.01,
                                               "tooltip": "Hide the replacement when the label turns away from the camera. The panel's apparent width/height ratio (relative to the reference) below this value fades the edit out completely. 0 disables."}),
                "artwork_scale": ("FLOAT", {"default": geom.DEFAULT_ARTWORK_SCALE, "min": _ARTWORK_SCALE_RANGE[0], "max": _ARTWORK_SCALE_RANGE[1], "step": 0.01,
                                            "tooltip": "Size of the projected artwork relative to the tracked panel, about its centre. Tracking and stabilisation are unaffected. Raise to hide a thick original border; 1.0 = exact panel size."}),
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
        _preview=None, detail_reference=None, artwork_scale: float = geom.DEFAULT_ARTWORK_SCALE,
        turn_away_cutoff: float = _DEFAULT_TURN_AWAY_CUTOFF,
    ):
        settings = TrackingSettings(
            lock_mode, float(lock_strength), float(tracking_confidence), brand_color_lock,
            adaptive_relighting, occlusion_protection, reference_mode, float(turn_away_cutoff),
            float(artwork_scale),
        )
        _validate_settings(images, reference_image, detail_reference, settings)
        start = time.perf_counter()
        count = len(images)
        if settings.strength == 0.0 and not settings.validate_only:
            return images, f"Video Text Tracking\nBypassed (lock_strength=0)\nFrames: {count}"

        backend = CudaSession(_device())
        references = _prepare_views(reference_image, detail_reference, settings, backend, _preview)
        if not references.views:
            reason = references.failure_reason()
            return images, _status(count, 0, 0, Counter({reason: count}), 0.0, 0.0, 0.0,
                                   time.perf_counter() - start, settings.mode, 0)
        run = TrackingRun(images, references, settings, backend)
        output = run.run()
        return output, run.report(time.perf_counter() - start)


NODE_CLASS_MAPPINGS = {"Video Text Tracking": VideoTextTracking}
NODE_DISPLAY_NAME_MAPPINGS = {"Video Text Tracking": "Video Text Tracking"}
