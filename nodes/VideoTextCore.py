# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# Video Text Tracking

import logging
import math
from typing import NamedTuple, Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F

if __package__:
    from .runtime_utils import cuda_device
else:
    from runtime_utils import cuda_device


log = logging.getLogger("SOLRICKS")
_MIN_SIDE = 32
_MAX_FEATURES = 2400
_RATIO = 0.76
_REVERSE_RATIO = 0.78
_EPS = 1e-6
_ALPHA_TOL = 1e-4
# Dense-flow validation thresholds.
_DIS_SIDE = 640
_DIS_MIN_RELIABLE_FRACTION = 0.60
_DIS_MIN_CORRELATION = 0.72
_DIS_MIN_IMPROVEMENT = 0.18
# Forward/backward cycle, deformation and displacement bounds.
_DIS_CYCLE_PX = 1.8
_DIS_MIN_AREA_RATIO = 0.55
_DIS_MAX_AREA_RATIO = 1.8
_DIS_MIN_STRETCH = 0.55
_DIS_MAX_STRETCH = 1.8
_DIS_MAX_SHIFT = 0.14
# Anchor agreement and reference support.
_DIS_MIN_ANCHORS = 8
_DIS_ANCHOR_AGREEMENT = 0.65
# Minimum hull area of reliable destination anchors relative to valid support.
_DIS_ANCHOR_COVERAGE = 0.10
_DIS_ANCHOR_RADIUS_FRACTION = 0.30
_DIS_MIN_SIDE = 64
_DIS_MIN_PIXELS = 1024
_DIS_ALPHA = 0.85
# Photometric checks use 8-bit luma and damaged-support fractions.
_DIS_DAMAGE_LUMA = 22
_DIS_DAMAGE_FRACTION = 0.02
_DIS_CLIPPED_ERROR = 90
_DIS_ABSOLUTE_IMPROVEMENT = 1.5
_DIS_MIN_LUMA_STD = 6
_DIS_LOCAL_ERROR_LIMIT = 8
_DIS_LOCAL_ERROR_WINDOW = (13, 13)
_DIS_LUMA_PERCENTILES = (15, 85)
_DIS_MIN_LUMA_SPAN = 16
_DIS_LUMA_GAIN_RANGE = (0.5, 1.8)
_DIS_LUMA_MAX_OFFSET = 45.0
# Local anchor tolerances and flow fill confidence.
_DIS_ANCHOR_TOLERANCE = (2.25, 4.0)
_DIS_ANCHOR_TOLERANCE_FRACTION = 0.012
_DIS_ANCHOR_RADIUS = (16, 96)
_DIS_FILL_MIN_MASS = 0.23
_DIS_FILL_MAX_VARIANCE = 8.0
# Limit temporary GPU warp allocations.
_GPU_WARP_TILE_PIXELS = 524288


class Features(NamedTuple):
    points: np.ndarray
    descriptors: Optional[np.ndarray]


def _require_image_batch(images: torch.Tensor, name: str) -> None:
    if (
        not isinstance(images, torch.Tensor)
        or images.ndim != 4
        or images.shape[0] < 1
        or min(images.shape[1:3]) < _MIN_SIDE
        or images.shape[-1] not in (3, 4)
        or not images.is_floating_point()
        or images.layout != torch.strided
    ):
        raise ValueError(
            f"{name} must be a nonempty floating-point RGB or RGBA IMAGE batch "
            f"with both dimensions at least {_MIN_SIDE} pixels."
        )


def _pixels(frame: torch.Tensor) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    pixels = frame.detach().to(device="cpu", dtype=torch.float32).numpy()
    alpha = None
    rgb = pixels[..., :3]
    if pixels.shape[-1] == 4:
        alpha = np.ascontiguousarray(pixels[..., 3])
        low, high = float(alpha.min()), float(alpha.max())
        if not (-_ALPHA_TOL <= low <= high <= 1.0 + _ALPHA_TOL):
            return None, None
        if low < 0.0 or high > 1.0:
            alpha = np.clip(alpha, 0.0, 1.0)
        rgb = np.where(alpha[..., None] > 0, rgb, np.float32(0.5))
    if not np.isfinite(rgb).all() or rgb.min() < -0.01 or rgb.max() > 1.01:
        return None, None
    return np.ascontiguousarray(np.clip(rgb, 0.0, 1.0), dtype=np.float32), alpha


def _gray(rgb: np.ndarray, max_side: int) -> tuple[np.ndarray, np.ndarray]:
    height, width = rgb.shape[:2]
    ratio = min(1.0, max_side / max(height, width))
    w, h = max(1, round(width * ratio)), max(1, round(height * ratio))
    if (w, h) != (width, height):
        rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(np.rint(rgb * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    sx, sy = w / width, h / height
    scale = np.array(
        ((sx, 0.0, (sx - 1) * 0.5), (0.0, sy, (sy - 1) * 0.5), (0.0, 0.0, 1.0)),
        dtype=np.float64,
    )
    return gray, scale


def _detectors():
    if hasattr(cv2, "SIFT_create"):
        try:
            yield cv2.SIFT_create(nfeatures=_MAX_FEATURES), cv2.NORM_L2
        except cv2.error:
            pass
    yield cv2.ORB_create(nfeatures=_MAX_FEATURES, fastThreshold=12), cv2.NORM_HAMMING


def _features(detector, gray: np.ndarray, mask: Optional[np.ndarray] = None) -> Features:
    if min(gray.shape) < _MIN_SIDE:
        return Features(np.empty((0, 2), dtype=np.float32), None)
    keys, descriptors = detector.detectAndCompute(gray, mask)
    points = np.asarray([key.pt for key in keys], dtype=np.float32).reshape(-1, 2)
    if len(points) > _MAX_FEATURES:
        points = points[:_MAX_FEATURES]
        descriptors = descriptors[:_MAX_FEATURES]
    return Features(points, descriptors)


def _corners(shape: tuple[int, int]) -> np.ndarray:
    height, width = shape
    return np.array(
        ((0, 0), (width - 1, 0), (width - 1, height - 1), (0, height - 1)),
        dtype=np.float32,
    )


def _project(points, matrix: np.ndarray) -> Optional[np.ndarray]:
    points = np.asarray(points, dtype=np.float64)
    hom = np.column_stack((points, np.ones(len(points)))) @ matrix.T
    denominator = hom[:, 2]
    if (
        not np.isfinite(hom).all()
        or np.any(np.abs(denominator) < _EPS)
        or np.any(np.sign(denominator) != np.sign(denominator[0]))
    ):
        return None
    result = hom[:, :2] / denominator[:, None]
    if not np.isfinite(result).all() or np.abs(result).max() > 1e6:
        return None
    return result.astype(np.float32)


def _area(points) -> float:
    if len(points) < 3:
        return 0.0
    return float(cv2.contourArea(cv2.convexHull(np.asarray(points, dtype=np.float32))))


def _opencv_pairs(a, b, norm):
    dtype = cv2.CV_32F if norm == cv2.NORM_L2 else cv2.CV_32S
    d, ix = cv2.batchDistance(a, b, dtype, normType=norm, K=2)
    r, rev = cv2.batchDistance(b, a, dtype, normType=norm, K=2)
    mutual = rev[ix[:, 0], 0] == np.arange(len(a))
    src = np.flatnonzero(mutual & (d[:, 0] < _RATIO * d[:, 1]))
    dst = np.flatnonzero(r[:, 0] < _REVERSE_RATIO * r[:, 1])
    return src, ix[src, 0], rev[dst, 0], dst, r[dst, 0]


def _tensor_pairs(a, b, device):
    distances = torch.cdist(
        torch.from_numpy(a).to(device), torch.from_numpy(b).to(device),
        compute_mode="donot_use_mm_for_euclid_dist",
    )
    d, ix = distances.topk(2, dim=1, largest=False)
    r, rev = distances.topk(2, dim=0, largest=False)
    mutual = rev[0, ix[:, 0]] == torch.arange(len(a), device=device)
    forward = ix[:, 0].masked_fill(~(mutual & (d[:, 0] < _RATIO * d[:, 1])), -1)
    reverse = rev[0].masked_fill(r[0] >= _REVERSE_RATIO * r[1], -1)

    packed = torch.cat((forward.float(), reverse.float(), r[0])).cpu().numpy()
    left, right, cost = np.split(packed, (len(a), len(a) + len(b)))
    src, dst = np.flatnonzero(left >= 0), np.flatnonzero(right >= 0)
    return src, left[src].astype(np.intp), right[dst].astype(np.intp), dst, cost[dst]


class SurfaceWarp(NamedTuple):
    to_flat: np.ndarray
    to_print: np.ndarray
    reliable: np.ndarray

    def sample(self, data):
        return cv2.remap(data, self.to_flat, None, cv2.INTER_LINEAR)

    def flatten(self, data):
        return cv2.remap(data, self.to_print, None, cv2.INTER_LINEAR)


# Reject inconsistent flow and excessive local deformation.
def _flow_geometry(back, forward, valid, grid):
    coords = grid + back
    residual = back + cv2.remap(forward, coords, None, cv2.INTER_LINEAR)
    dy, dx = np.gradient(back, axis=(0, 1))
    j00, j01 = 1 + dx[..., 0], dy[..., 0]
    j10, j11 = dx[..., 1], 1 + dy[..., 1]
    det = j00 * j11 - j01 * j10
    energy = j00*j00 + j01*j01 + j10*j10 + j11*j11
    stretch = (energy + np.sqrt(np.maximum(energy*energy - 4*det*det, 0))) * 0.5
    reliable = (np.linalg.norm(residual, axis=2) < _DIS_CYCLE_PX)
    reliable &= (det > _DIS_MIN_AREA_RATIO) & (det < _DIS_MAX_AREA_RATIO)
    reliable &= (stretch < _DIS_MAX_STRETCH**2) & (det*det > stretch * _DIS_MIN_STRETCH**2)
    reliable &= np.linalg.norm(back, axis=2) < min(valid.shape) * _DIS_MAX_SHIFT
    return reliable & (cv2.remap(valid.astype(np.uint8), coords, None, cv2.INTER_NEAREST) > 0)


def _anchor_support(back, forward, valid, reliable, anchors):
    """Limit dense flow to regions supported by consistent sparse matches."""
    if anchors is None:
        return None
    src, dst = anchors
    h, w = valid.shape
    if src.shape != dst.shape or src.ndim != 2 or src.shape[1] != 2:
        return None
    inside = np.isfinite(src).all(axis=1) & np.isfinite(dst).all(axis=1)
    for p in (src, dst):
        inside &= (p[:, 0] >= 0) & (p[:, 0] <= w-1)
        inside &= (p[:, 1] >= 0) & (p[:, 1] <= h-1)
    src, dst = src[inside], dst[inside]
    s, t = np.rint(src).astype(np.intp), np.rint(dst).astype(np.intp)
    visible = valid[s[:, 1], s[:, 0]] & valid[t[:, 1], t[:, 0]]
    src, dst, t = src[visible], dst[visible], t[visible]
    if len(src) < _DIS_MIN_ANCHORS:
        return None

    def displacement(field, p):
        p = np.ascontiguousarray(p.reshape(-1, 1, 2), dtype=np.float32)
        return cv2.remap(field, p, None, cv2.INTER_LINEAR).reshape(-1, 2)

    error = np.maximum(np.linalg.norm(src + displacement(forward, src) - dst, axis=1),
                       np.linalg.norm(dst + displacement(back, dst) - src, axis=1))
    tolerance = np.clip(min(h, w) * _DIS_ANCHOR_TOLERANCE_FRACTION, *_DIS_ANCHOR_TOLERANCE)
    t, clusters = np.unique(t, axis=0, return_inverse=True)
    worst = np.zeros(len(t), dtype=np.float32)
    np.maximum.at(worst, clusters.ravel(), error)
    good = (worst <= tolerance) & reliable[t[:, 1], t[:, 0]]
    if good.sum() < max(_DIS_MIN_ANCHORS, len(good) * _DIS_ANCHOR_AGREEMENT):
        return None
    if _area(t[good]) < valid.sum() * _DIS_ANCHOR_COVERAGE:
        return None

    def nearest(points):
        mask = np.ones((h, w), dtype=np.uint8)
        mask[points[:, 1], points[:, 0]] = 0
        return cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_5)

    distance = nearest(t[good])
    supported = distance <= np.clip(min(h, w) * _DIS_ANCHOR_RADIUS_FRACTION, *_DIS_ANCHOR_RADIUS)
    if not good.all():
        supported &= distance + 2.0 < nearest(t[~good])
    return supported


def _fill_flow_gaps(back, forward, reliable, valid, grid):
    h, w = valid.shape
    reliable &= valid
    span = min(20, max(6, round(min(w, h) * 0.05)))
    kernel = (2 * span + 1,) * 2
    confidence = reliable.astype(np.float32)
    mass = cv2.blur(confidence, kernel)
    denom = np.maximum(mass, _EPS)
    mean = cv2.blur(back * confidence[..., None], kernel) / denom[..., None]
    spread = cv2.blur((back * back).sum(axis=2) * confidence, kernel) / denom
    spread -= (mean * mean).sum(axis=2)
    enclosed = cv2.morphologyEx(confidence, cv2.MORPH_CLOSE,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, kernel))
    fill = valid & ~reliable & (enclosed > 0) & (mass > _DIS_FILL_MIN_MASS) & (spread < _DIS_FILL_MAX_VARIANCE)
    if fill.any():
        back[fill] = mean[fill]
        reliable |= fill
        forward = -back.copy()
        for _ in range(3):
            forward = -cv2.remap(back, grid + forward, None, cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REPLICATE)
        reliable &= _flow_geometry(back, forward, valid, grid)
    return back, forward, reliable


def _dis_match_luma(source: np.ndarray, target: np.ndarray, valid: np.ndarray) -> np.ndarray:
    # Estimate gain only when the valid source has enough contrast.
    va, vb = source[valid].astype(np.float32), target[valid].astype(np.float32)
    lo, hi = np.percentile(va, _DIS_LUMA_PERCENTILES)
    if hi - lo >= _DIS_MIN_LUMA_SPAN:
        low, high = va <= lo, va >= hi
        span = float(np.median(va[high]) - np.median(va[low]))
        if span >= _DIS_MIN_LUMA_SPAN:
            gain = float(np.clip((np.median(vb[high]) - np.median(vb[low])) / span, *_DIS_LUMA_GAIN_RANGE))
            offset = float(np.clip(np.median(vb - gain * va), -_DIS_LUMA_MAX_OFFSET, _DIS_LUMA_MAX_OFFSET))
            return np.rint(np.clip(source.astype(np.float32) * gain + offset, 0.0, 255.0)).astype(np.uint8)
    offset = float(np.clip(np.median(vb - va), -_DIS_LUMA_MAX_OFFSET, _DIS_LUMA_MAX_OFFSET))
    return np.rint(np.clip(source.astype(np.float32) + offset, 0.0, 255.0)).astype(np.uint8)


def _surface_warp(
    source: np.ndarray, target: np.ndarray, alpha: np.ndarray,
    anchors: Optional[tuple[np.ndarray, np.ndarray]], diagnostics=None,
) -> Optional[SurfaceWarp]:
    """Accept local deformation only when flow, appearance and anchors agree."""
    height, width = alpha.shape
    ratio = min(1.0, _DIS_SIDE / max(width, height))
    w, h = round(width * ratio), round(height * ratio)
    if min(w, h) < _DIS_MIN_SIDE or not hasattr(cv2, "DISOpticalFlow_create"):
        return None

    def luma(image):
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        if ratio < 1:
            gray = cv2.resize(gray, (w, h), interpolation=cv2.INTER_AREA)
        return np.rint(gray * 255).astype(np.uint8)

    a, b = luma(source), luma(target)
    valid = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_AREA) > _DIS_ALPHA
    if np.count_nonzero(valid) < _DIS_MIN_PIXELS:
        return None
    a = _dis_match_luma(a, b, valid)
    a[~valid] = b[~valid]
    a = cv2.GaussianBlur(a, (5, 5), 1)
    b = cv2.GaussianBlur(b, (5, 5), 1)
    before = cv2.absdiff(a, b)
    if np.mean(before[valid] > _DIS_DAMAGE_LUMA) < _DIS_DAMAGE_FRACTION:
        return None

    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow.setFinestScale(1)
    sigma = max(3.0, min(h, w) / 42)

    def field(first, second):
        return cv2.GaussianBlur(flow.calc(first, second, None), (0, 0), sigma)

    back = field(b, a)
    forward = field(a, b)
    if not np.isfinite(back).all() or not np.isfinite(forward).all():
        return None
    grid = np.indices((h, w), dtype=np.float32)[::-1].transpose(1, 2, 0)
    reliable = _flow_geometry(back, forward, valid, grid)
    check = valid & reliable
    if check.sum() < valid.sum() * _DIS_MIN_RELIABLE_FRACTION:
        return None

    def photometric_error(field, check):
        warped = cv2.remap(a, grid + field, None, cv2.INTER_LINEAR)
        after = cv2.absdiff(warped, b)
        old = np.minimum(before, _DIS_CLIPPED_ERROR)[check].mean()
        new = np.minimum(after, _DIS_CLIPPED_ERROR)[check].mean()
        if old - new < max(_DIS_ABSOLUTE_IMPROVEMENT, _DIS_MIN_IMPROVEMENT * old):
            return None
        left, right = warped[check], b[check]
        if min(left.std(), right.std()) < _DIS_MIN_LUMA_STD:
            return None
        if np.corrcoef(left, right)[0, 1] < _DIS_MIN_CORRELATION:
            return None
        return after

    after = photometric_error(back, check)
    if after is None:
        return None

    damage = after.astype(np.float32) - before
    reliable &= cv2.blur(damage, _DIS_LOCAL_ERROR_WINDOW) < _DIS_LOCAL_ERROR_LIMIT
    back, forward, reliable = _fill_flow_gaps(back, forward, reliable, valid, grid)
    if anchors is not None:
        factors = np.array((w / width, h / height), np.float32)
        anchors = tuple((p + 0.5) * factors - 0.5 for p in anchors)
    anchored = _anchor_support(back, forward, valid, reliable, anchors)
    if (
        anchored is None
        or np.count_nonzero(reliable & anchored) < valid.sum() * _DIS_MIN_RELIABLE_FRACTION
    ):
        if diagnostics is not None:
            diagnostics["sparse geometry"] += 1
        return None
    reliable &= anchored
    if photometric_error(back, reliable) is None:
        if diagnostics is not None:
            diagnostics["appearance after geometry"] += 1
        return None
    trusted = cv2.erode(reliable.astype(np.uint8), None, iterations=1)
    if ratio < 1:
        factors = np.array((width / w, height / h), np.float32)
        back = cv2.resize(back, (width, height)) * factors
        forward = cv2.resize(forward, (width, height)) * factors
        trusted = cv2.resize(trusted, (width, height), interpolation=cv2.INTER_NEAREST)
        grid = np.indices((height, width), dtype=np.float32)[::-1].transpose(1, 2, 0)
    return SurfaceWarp(grid + back, grid + forward, trusted)


def _grid_sample(texture, inverse, x, y, mode="bilinear"):
    th, tw = texture.shape[-2:]
    a, b, c = inverse.tolist()
    z = c[0] * x + c[1] * y + c[2]
    u = (a[0] * x + a[1] * y + a[2]) / z
    v = (b[0] * x + b[1] * y + b[2]) / z
    grid = torch.stack(((u + 0.5) * (2 / tw) - 1, (v + 0.5) * (2 / th) - 1), -1)
    grid = torch.nan_to_num(grid, nan=2.0, posinf=2.0, neginf=-2.0)
    return F.grid_sample(texture, grid[None], mode=mode, align_corners=False)[0]


class CudaSession:
    def __init__(self, device):
        self.device = device
        self.cached = None
        self.texture = None
        self.fallback = False

    def disable(self):
        self.cached = self.texture = self.device = None
        self.fallback = True
        log.warning("Video Text Tracking | CUDA out of memory, switching to OpenCV")

    def warp(self, ref, support, work, original, shape, sharp=False):
        if self.cached is not ref:
            self.cached = self.texture = None
            rgba = np.dstack((ref.premultiplied, ref.alpha)).astype(np.float32, copy=False)
            self.texture = torch.from_numpy(rgba).permute(2, 0, 1)[None].to(self.device)
            self.cached = ref

        mask = torch.from_numpy(np.asarray(support, dtype=np.float32))[None, None].to(self.device)
        w, h = shape
        result = np.empty((h, w, 4), np.float32)
        x = torch.arange(w, device=self.device, dtype=torch.float32)[None, :]
        inv_rgb = np.linalg.inv(original)
        inv_mask = np.linalg.inv(work)

        rows = max(1, _GPU_WARP_TILE_PIXELS // w)
        for top in range(0, h, rows):
            end = min(h, top + rows)
            y = torch.arange(top, end, device=self.device, dtype=torch.float32)[:, None]
            rgba = _grid_sample(self.texture, inv_rgb, x, y, "bicubic" if sharp else "bilinear")
            rgba[:3].div_(rgba[3:].clamp_min(_EPS))
            if sharp:
                rgba[3:] = _grid_sample(self.texture[:, 3:], inv_rgb, x, y)
            rgba[3:].mul_(_grid_sample(mask, inv_mask, x, y))
            result[top:end] = rgba.clamp_(0, 1).permute(1, 2, 0).cpu().numpy()
        return np.ascontiguousarray(result[..., :3]), np.ascontiguousarray(result[..., 3])


_OPAQUE = 0.98
_SAMPLE_LIMIT = 12_000
_MIN_BLEND_SIDE = 9
_BLEND_BORDER = 4
_TEMPLATE_MIN_STD = 0.03
_GLYPH_CONTRAST = 0.07
_GLYPH_MIN_PIXELS = 4
_GLYPH_MAX_SCALE = 1.6
_LUMA = np.array((0.2126, 0.7152, 0.0722), dtype=np.float32)
_VALID_ALPHA = 0.85
_MIN_SURFACE_PIXELS = 32
_MIN_ALIGNMENT_PIXELS = 128


class _LightingGate:
    # Luma and channel offsets use normalized [0, 1] intensity.
    MIN_LUMA_SPAN = 0.08
    FLAT_OFFSET_LIMIT = 0.15
    GAIN_RANGE = (0.5, 1.6)
    OFFSET_LIMIT = 0.18
    RESIDUAL_FLOOR = 0.012
    MIN_VARIANCE = 0.0005


class _AlignmentGate:
    # ECC operates on a resized crop; shift and blur speed are pixel distances.
    MAX_SIDE = 640
    MIN_ECC = 0.80
    MIN_SHIFT_PX = 0.05
    MIN_BLUR_SCALE = 1.4
    MIN_BLUR_SPEED_PX = 2
    TEXTURE_FLOOR = 0.008
    LOSS_FRACTION = 0.80
    BLUR_SIGMAS = (0.65, 1.2, 2.0, 3.0)
    BLUR_MAX_LOSS = 0.93
    TRANSLATION_MAX_LOSS = 0.92


class _OcclusionGate:
    # Normalized RGB error, robust deviation and blocked-area fractions.
    MEDIAN_ERROR = 0.20
    NOISE_FLOOR = 0.105
    MAD_MULTIPLIER = 3.5
    MIN_REGION_FRACTION = 0.012
    MAX_BLOCKED_FRACTION = 0.65

    # Locked panels: normalized RGB differences and projected region size.
    LOCK_DARK_DELTA = 0.18
    LOCK_THICK_MIN_PX = 2.5
    LOCK_THICK_FRACTION = 0.055
    LOCK_CHROMA_DENOMINATOR = 0.18
    LOCK_LUMA_FLOOR = 0.22
    LOCK_CHROMA_ERROR = 0.085
    LOCK_THICK_CHROMA_ERROR = 0.035
    LOCK_MIN_REGION_PX = 20
    LOCK_MIN_REGION_FRACTION = 0.035
    LOCK_MIN_REGION_SIDE_PX = 4
    LOCK_REGION_SIDE_FRACTION = 0.12
    LOCK_REGION_PAD_FRACTION = 0.015


class _DetailGate:
    # Normalized detail/ink response, local correlation and blend checks.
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
    # Glyph error/weight limits and temporal evidence in normalized intensity.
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
    # Projected crop size (pixels), ink response and layout similarity.
    MIN_SIDE = 16
    CONFIDENCE = 0.90
    INK_FLOOR = 0.035
    STROKE_FLOOR = 0.025
    MIN_LAYOUT = 0.78
    CLEAN_SHAPE = 0.975
    LOCAL_DAMAGE_SHAPE = 0.94
    FALSE_STROKE = 0.06
    MIN_FALSE_FRACTION = 0.01
    MIN_SHAPE_GAIN = 0.015

    # Magnification and native-detail protection.
    UPSCALE = 1.3
    NATIVE_SHARPNESS = 3.6
    NATIVE_SHAPE_MATCH = 0.93
    MAGNIFIED_PAPER_INK = 0.045
    MAGNIFIED_GAIN_LIMIT = 2.4

    # Paper/ink separation uses normalized intensities and sample support.
    CONTRAST_GAIN = (0.85, 1.6)
    PAPER_SAMPLE_INK = 0.018
    PAPER_MIN_SUPPORT = 0.09
    INK_SOFT_RANGE = 0.025

    # Temporal run length and fade length in frames.
    MIN_RUN = 3
    FADE_FRAMES = 3

    # Locked print and artwork use an independent paper estimate.
    LOCK_PAPER_MIN_RADIUS = 3
    LOCK_PAPER_MAX_RADIUS = 22
    LOCK_PAPER_RADIUS_DIVISOR = 6
    LOCK_ARTWORK_DETAIL_PERCENTILE = 58
    LOCK_ARTWORK_MIN_PAPER_FRACTION = 0.04
    LOCK_ARTWORK_ILLUMINATION_RANGE = (0.65, 1.55)
    LOCK_MATTE_INK_FLOOR = 0.12
    LOCK_OLD_INK_DELTA = 0.07
    LOCK_MIN_INK_EDGE_PX = 1.9


# Locked artwork uses full strength; other edits follow the user setting.
def _blend_weight(patch, strength):
    weight = np.multiply(patch.alpha, patch.mix, dtype=np.float32)
    weight *= np.float32(1.0 if patch.locked and patch.artwork else strength)
    return weight


def _fit_light(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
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


def _relight(
    source: np.ndarray, target: np.ndarray, valid: np.ndarray, preserve_color: bool,
) -> np.ndarray:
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


def _refine_translation(
    source: np.ndarray, target: np.ndarray, alpha: np.ndarray, maximum: float,
) -> Optional[np.ndarray]:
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
        mask = (alpha >= _VALID_ALPHA).astype(np.uint8) * 255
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
    if (
        correlation < _AlignmentGate.MIN_ECC
        or not _AlignmentGate.MIN_SHIFT_PX <= distance <= maximum
    ):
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


def _locked_paper_radius(width, height):
    return max(_PrintGate.LOCK_PAPER_MIN_RADIUS,
               min(_PrintGate.LOCK_PAPER_MAX_RADIUS,
                   round(min(width, height) / _PrintGate.LOCK_PAPER_RADIUS_DIVISOR)))


def _protect_occlusion(
    source: np.ndarray, target: np.ndarray, alpha: np.ndarray, locked: bool = False,
) -> Optional[np.ndarray]:
    if locked:
        return _protect_locked_occlusion(target, alpha)
    return _protect_restoration_occlusion(source, target, alpha)


def _protect_locked_occlusion(target, alpha):
    valid = alpha >= _VALID_ALPHA
    _, _, w, h = cv2.boundingRect(valid.astype(np.uint8))
    if min(w, h) < _PrintGate.MIN_SIDE:
        return None
    radius = _locked_paper_radius(w, h)
    paper, mass = _print_paper(target, valid, radius)
    reliable = valid & (mass >= _PrintGate.PAPER_MIN_SUPPORT)
    if reliable.sum() < _MIN_SURFACE_PIXELS:
        return None
    gray = cv2.cvtColor(target, cv2.COLOR_RGB2GRAY)
    background = cv2.cvtColor(paper, cv2.COLOR_RGB2GRAY)
    dark = (background - gray > _OcclusionGate.LOCK_DARK_DELTA) & reliable
    distance = cv2.distanceTransform(dark.astype(np.uint8), cv2.DIST_L2, 5)
    thick = distance > max(_OcclusionGate.LOCK_THICK_MIN_PX,
                           min(w, h) * _OcclusionGate.LOCK_THICK_FRACTION)
    color = target / np.maximum(target.sum(2, keepdims=True), _OcclusionGate.LOCK_CHROMA_DENOMINATOR)
    paper_color = paper / np.maximum(paper.sum(2, keepdims=True), _OcclusionGate.LOCK_CHROMA_DENOMINATOR)
    chroma = np.abs(color - paper_color).max(2) * (gray > _OcclusionGate.LOCK_LUMA_FLOOR)
    color_error = cv2.GaussianBlur(chroma, (0, 0), max(1.5, radius * .35))
    suspect = ((color_error > _OcclusionGate.LOCK_CHROMA_ERROR) |
               (thick & (color_error > _OcclusionGate.LOCK_THICK_CHROMA_ERROR))) & reliable
    count, labels, stats, _ = cv2.connectedComponentsWithStats(suspect.astype(np.uint8), 8)
    rim = valid & ~cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8),
                            borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    near_rim = cv2.dilate(rim.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    blocked = np.zeros_like(valid)
    for i in range(1, count):
        _, _, cw, ch, area = stats[i]
        if (
            area < max(_OcclusionGate.LOCK_MIN_REGION_PX,
                       _OcclusionGate.LOCK_MIN_REGION_FRACTION * valid.sum())
            or min(cw, ch) < max(_OcclusionGate.LOCK_MIN_REGION_SIDE_PX,
                                _OcclusionGate.LOCK_REGION_SIDE_FRACTION * min(w, h))
        ):
            continue
        region = labels == i
        if np.any(region & near_rim):
            blocked |= region
    if not blocked.any():
        return alpha
    pad = max(1, min(3, round(min(w, h) * _OcclusionGate.LOCK_REGION_PAD_FRACTION)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1,) * 2)
    blocked = cv2.dilate(blocked.astype(np.uint8), kernel) > 0
    if np.count_nonzero(blocked & valid) > _OcclusionGate.MAX_BLOCKED_FRACTION * valid.sum():
        return None
    return alpha * ~blocked


def _protect_restoration_occlusion(source, target, alpha):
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


def _print_paper(
    image: np.ndarray, valid: np.ndarray, radius: int,
) -> tuple[np.ndarray, np.ndarray]:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (0, 0), max(2.0, radius * 0.45))
    detail = np.abs(gray - blur)
    floor = max(0.025, float(np.percentile(detail[valid], 55))) if valid.any() else 0.03
    samples = (valid & (detail <= floor)).astype(np.float32)
    sigma = max(2.0, radius * 1.1)
    mass = cv2.GaussianBlur(samples, (0, 0), sigma)
    values = cv2.GaussianBlur(image * samples[..., None], (0, 0), sigma)
    paper = values / np.maximum(mass[..., None], _EPS)
    weak = valid & (mass < _PrintGate.PAPER_MIN_SUPPORT)
    if weak.any() and np.count_nonzero(samples) >= _MIN_SURFACE_PIXELS:
        wide = cv2.GaussianBlur(samples, (0, 0), sigma * 2)
        fill = cv2.GaussianBlur(image * samples[..., None], (0, 0), sigma * 2)
        paper[weak] = (fill / np.maximum(wide[..., None], _EPS))[weak]
        mass[weak] = wide[weak]
    return paper, mass


def _reconstruct_print(
    source: np.ndarray, target: np.ndarray, alpha: np.ndarray,
    magnification: float, artwork: bool, locked: bool = False,
) -> tuple[Optional[tuple[np.ndarray, np.ndarray]], Optional[str]]:
    if locked:
        return _reconstruct_locked_print(source, target, alpha, artwork)
    return _restore_print(source, target, alpha, magnification, artwork)


def _relight_locked_artwork(
    source: np.ndarray, source_luma: np.ndarray, safe: np.ndarray,
    dst_paper: np.ndarray, dst_mass: np.ndarray, radius: int,
    w: int, h: int, mix: np.ndarray,
) -> tuple[tuple[np.ndarray, np.ndarray], None]:
    detail_a = np.abs(source_luma - cv2.GaussianBlur(source_luma, (0, 0), max(1.5, radius * 0.4)))
    art_floor = (max(0.02, float(np.percentile(detail_a[safe], _PrintGate.LOCK_ARTWORK_DETAIL_PERCENTILE)))
                 if safe.any() else 0.03)
    paper_samples = safe & (detail_a <= art_floor) & (dst_mass >= _PrintGate.PAPER_MIN_SUPPORT)
    if int(paper_samples.sum()) < max(_MIN_SURFACE_PIXELS,
                                     int(safe.sum() * _PrintGate.LOCK_ARTWORK_MIN_PAPER_FRACTION)):
        paper_samples = safe & (dst_mass >= _PrintGate.PAPER_MIN_SUPPORT)
    indices = np.flatnonzero(paper_samples)
    if indices.size < _MIN_SURFACE_PIXELS:
        mix *= safe
        return (np.asarray(source, dtype=np.float32).copy(), mix), None
    indices = indices[::max(1, math.ceil(indices.size / _SAMPLE_LIMIT))]

    gains, offsets = [], []
    for channel in range(3):
        gain, offset = _fit_light(source[..., channel].reshape(-1)[indices],
                                  dst_paper[..., channel].reshape(-1)[indices])
        gains.append(gain)
        offsets.append(offset)
    relit = np.clip(source * np.asarray(gains, np.float32) +
                    np.asarray(offsets, np.float32), 0.0, 1.0)

    sigma = max(1.5, min(7.0, min(w, h) / 9.0))
    sample_weight = cv2.GaussianBlur(paper_samples.astype(np.float32), (0, 0), sigma)
    source_paper = cv2.GaussianBlur(relit * paper_samples[..., None], (0, 0), sigma)
    source_paper /= np.maximum(sample_weight[..., None], _EPS)
    illumination = (cv2.cvtColor(dst_paper, cv2.COLOR_RGB2GRAY) + 0.04) / (
        cv2.cvtColor(source_paper, cv2.COLOR_RGB2GRAY) + 0.04
    )
    illumination = np.clip(
        cv2.GaussianBlur(illumination.astype(np.float32), (0, 0), max(1.0, sigma * 0.6)),
        *_PrintGate.LOCK_ARTWORK_ILLUMINATION_RANGE,
    )
    repaired = np.clip(relit * illumination[..., None], 0.0, 1.0)
    mix *= safe
    return (np.asarray(repaired, dtype=np.float32), mix), None


def _reconstruct_locked_print(
    source: np.ndarray, target: np.ndarray, alpha: np.ndarray, artwork: bool,
) -> tuple[Optional[tuple[np.ndarray, np.ndarray]], Optional[str]]:
    valid = (alpha >= _VALID_ALPHA).astype(np.uint8)
    _, _, w, h = cv2.boundingRect(valid)
    if min(w, h) < _PrintGate.MIN_SIDE:
        return None, "print projection too small"
    safe = valid > 0
    radius = _locked_paper_radius(w, h)
    dst_paper, dst_mass = _print_paper(target, safe, min(40, radius * 2))
    a = cv2.cvtColor(source, cv2.COLOR_RGB2GRAY)
    distance = cv2.distanceTransform(
        cv2.copyMakeBorder(valid, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0),
        cv2.DIST_L2, 5,
    )[1:-1, 1:-1]
    edge = max(1., min(2., min(w, h) * .025))
    mix = np.clip((distance - .25) / edge, 0, 1).astype(np.float32)

    if artwork:
        return _relight_locked_artwork(source, a, safe, dst_paper, dst_mass, radius, w, h, mix)

    ref_paper, ref_mass = _print_paper(source, safe, radius)
    paper_luma = cv2.cvtColor(ref_paper, cv2.COLOR_RGB2GRAY)
    safe &= ref_mass >= _PrintGate.PAPER_MIN_SUPPORT
    matte = np.clip((paper_luma - a) / np.maximum(.12, paper_luma * .86), 0, 1)
    eligible = safe & (dst_mass >= _PrintGate.PAPER_MIN_SUPPORT)
    text = (matte > _PrintGate.LOCK_MATTE_INK_FLOOR) & eligible
    if text.sum() < _MIN_SURFACE_PIXELS:
        return None, "insufficient reference ink"
    gray = cv2.cvtColor(target, cv2.COLOR_RGB2GRAY)
    paper_gray = cv2.cvtColor(dst_paper, cv2.COLOR_RGB2GRAY)
    old_ink = (paper_gray - gray > _PrintGate.LOCK_OLD_INK_DELTA) & safe
    mix[old_ink & (distance >= _PrintGate.LOCK_MIN_INK_EDGE_PX)] = 1.0
    mix *= safe
    missing = safe & (dst_mass < _PrintGate.PAPER_MIN_SUPPORT)
    if missing.any():
        known = safe & ~missing
        if not known.any():
            return None, "insufficient paper support"
        dst_paper[missing] = np.median(dst_paper[known], axis=0)
    matte = np.clip((matte - .015) / .985, 0, 1)
    repaired = np.clip(dst_paper * (1 - .94 * matte[..., None]), 0, 1)
    return (repaired, mix), None


def _restore_print(
    source: np.ndarray, target: np.ndarray, alpha: np.ndarray, magnification: float, artwork: bool,
) -> tuple[Optional[tuple[np.ndarray, np.ndarray]], Optional[str]]:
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


def _warp_surface(
    ref, support: np.ndarray, work_matrix: np.ndarray, original_matrix: np.ndarray,
    shape: tuple[int, int], backend: Optional[CudaSession], sharp: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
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


def _device() -> Optional[torch.device]:
    return cuda_device()


# Shared geometry and rendering API. The private spellings remain available.
AlignmentGate = _AlignmentGate
DetailGate = _DetailGate
EPS = _EPS
GLYPH_MIN_PIXELS = _GLYPH_MIN_PIXELS
GlyphGate = _GlyphGate
MIN_ALIGNMENT_PIXELS = _MIN_ALIGNMENT_PIXELS
MIN_BLEND_SIDE = _MIN_BLEND_SIDE
MIN_SIDE = _MIN_SIDE
MIN_SURFACE_PIXELS = _MIN_SURFACE_PIXELS
OPAQUE = _OPAQUE
PrintGate = _PrintGate
VALID_ALPHA = _VALID_ALPHA
area = _area
blend_risk = _blend_risk
blend_weight = _blend_weight
corners = _corners
detail_weight = _detail_weight
detectors = _detectors
device = _device
features = _features
glyph_improves = _glyph_improves
glyph_proposal = _glyph_proposal
gray = _gray
match_softness = _match_softness
opencv_pairs = _opencv_pairs
pixels = _pixels
project = _project
protect_occlusion = _protect_occlusion
reconstruct_print = _reconstruct_print
refine_translation = _refine_translation
relight = _relight
require_image_batch = _require_image_batch
shifted_print = _shifted_print
surface_warp = _surface_warp
tensor_pairs = _tensor_pairs
warp_surface = _warp_surface
