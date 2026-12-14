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


log = logging.getLogger("SOLRICKS")

_TRACK_SIDE = 1280
_REFERENCE_SIDE = 1024
_MIN_SIDE = 32
_MIN_MATCHES = 12
_MIN_COVERAGE = 0.035
_MAX_FLOW_AGE = 3
_PANEL_LOCAL_AGE = 5
_PANEL_FEATURE_INTERVAL = 6
_PANEL_MAX_CANDIDATES = 64
_MAX_FEATURES = 2400
_RATIO = 0.76
_REVERSE_RATIO = 0.78
_EPS = 1e-6
_ALPHA_TOL = 1e-4
_SURFACE_COVERAGE = 0.30
_SURFACE_SPAN = 0.58
_AUTO_COVERAGE = 0.62  # Auto uses full-surface support only above this matched-area fraction.

# DIS working resolution; displacement and cycle tolerances are in that grid.
_DIS_SIDE = 640
_DIS_MIN_RELIABLE_FRACTION = 0.60
_DIS_MIN_CORRELATION = 0.72
_DIS_MIN_IMPROVEMENT = 0.18  # At least 18% improvement over the planar warp.
_DIS_CYCLE_PX = 1.8
_DIS_MIN_AREA_RATIO = 0.55
_DIS_MAX_AREA_RATIO = 1.8
_DIS_MIN_STRETCH = 0.55
_DIS_MAX_STRETCH = 1.8
_DIS_MAX_SHIFT = 0.14
_DIS_MIN_ANCHORS = 8
_DIS_ANCHOR_AGREEMENT = 0.65
_DIS_ANCHOR_COVERAGE = 0.10
_DIS_ANCHOR_RADIUS_FRACTION = 0.30  # Bound extrapolation from measured matches.


# Empirical gates. Pixel distances are measured in the tracking grid unless noted.
# Keep the gate values together; update against both false matches and real recoveries.
class _CropGate:
    MIN_AREA_PX = 1200
    MIN_FRACTION = 0.015
    SMALL_FRACTION = 0.0015
    MAX_FRACTION = 0.985
    RECTANGULARITY = 0.80
    MAX_ASPECT = 8
    INK_DENSITY = (0.012, 0.34)
    MIN_INK_CELLS = 7
    COMPETING_AREA = 0.42
    COMPETING_OVERLAP = 0.80
    CONTEXT_FRACTION = 0.012
    FULL_PANEL_FRACTION = 0.75
    ALPHA_BACKGROUND = 0.05
    LARGE_SIDE = 2048


class _HomographyGate:
    MIN_AREA_PX = 160
    MAX_FRAME_AREA = 1.6
    MIN_EDGE_PX = 9
    MAX_EDGE_RATIO = 20
    MIN_CORNER_SINE = 0.08
    MIN_VISIBLE = 0.65
    RANSAC_PX = (1.5, 3.0)
    RANSAC_FRAME_DIVISOR = 450.0
    COARSE_RANSAC_PX = (5.0, 18.0)
    COARSE_FRAME_FRACTION = 0.022
    RANSAC_ITERATIONS = 2000
    RANSAC_CONFIDENCE = 0.995
    MIN_INLIER_RATIO = 0.48
    COARSE_MIN_MATCHES = 24
    COARSE_MIN_INLIER_RATIO = 0.55
    COARSE_MIN_COVERAGE = 0.14
    P90_ERROR_FACTOR = 1.5
    SCORE_INLIER_RATIO = 0.78
    SCORE_MATCHES = 28
    SCORE_COVERAGE = 0.23
    SCORE_ERROR_FACTOR = 2.5
    COMPETITOR_SEPARATION = 0.12
    COMPETITOR_MIN_PX = 8.0
    COMPETITOR_SCORE = 0.75
    COMPETITOR_SUPPORT = 0.55
    COMPETITOR_MAX_MATCHES = 24
    AGREEMENT_FRACTION = 0.07
    AGREEMENT_MIN_PX = 5.0
    VIEW_OVERLAP = 0.65


class _FlowGate:
    LK_ERROR = 24.0
    CYCLE_PX = 1.5
    MIN_SURVIVING = 0.50
    CONFIDENCE_DECAY = 0.01
    SUPPORT_ALPHA = 0.80
    SUPPORT_PIXELS = 128
    MIN_TEXTURE_VARIANCE = 4
    MIN_CORRELATION = 0.68
    CUT_LUMA = 55                  # uint8 difference
    CUT_CHANGED_FRACTION = 0.55
    STABILIZE_LK_ERROR = 18
    STABILIZE_SURVIVING = 0.60
    STABILIZE_RANSAC_PX = 1.25
    STABILIZE_INLIERS = 0.70
    STABILIZE_CORNER_PX = 6.0
    STABILIZE_PREDICTION_WEIGHT = 0.80
    STABILIZE_MATCH_PX = 2.0


class _PanelGate:
    MIN_AREA_PX = 320
    REFERENCE_AREA_RANGE = (0.035, 20)
    MAX_FRAME_AREA = 0.18
    MIN_SIDE_PX = 16
    ASPECT_RANGE = (0.42, 3.0)
    MAX_OPPOSITE_RATIO = 2.3
    DUPLICATE_CORNER_PX = 2.5
    MIN_INK_STD = 0.008
    INITIAL_CORRELATION = 0.12
    AFFINE_STRETCH = (0.80, 1.28)
    AFFINE_CORNER_FRACTION = 0.22
    STRONG_INK = 0.82
    STRONG_LETTERS = 0.62
    STRONG_ECC = 0.84
    CONTEXT_INK = 0.78
    CONTEXT_LETTERS = 0.45
    CONTEXT_SCORE = 0.55
    BORDER_SCORE = 0.32
    PREDICTED_OVERLAP = 0.55
    MATCH_OVERLAP = 0.75
    AMBIGUITY_MARGIN = 0.06
    ROI_MARGIN_FRACTION = 0.50
    ROI_MIN_MARGIN_PX = 24
    ROI_MIN_POINTS = 8
    ROI_LK_ERROR = 22
    ROI_CYCLE_PX = 1.2
    ROI_SURVIVING = 0.50
    ROI_RANSAC_PX = 1.5
    ROI_INLIERS = 0.70
    ROI_POINT_COVERAGE = 0.18
    ROI_AREA_CHANGE = (0.65, 1.55)
    EDIT_ALPHA = 0.85
    SHORT_GAP = 2
    GAP_AGREEMENT_PX = 3.0
    SMOOTH_MAX_PX = 3.0
    PRINT_AGREEMENT_FRACTION = 0.06
    PRINT_MOTION_FRACTION = 0.35
    PRINT_SMOOTH_WEIGHT = 0.70


class _ArtworkGate:
    MIN_ALPHA = 0.95
    ASPECT_RANGE = (0.70, 1.45)
    MIN_SCALE = 1.3
    AFFINE_STRETCH = (0.82, 1.18)
    MIN_ECC = 0.80
    MIN_INK = 0.76
    MIN_LETTERS = 0.54
    MAX_ZOOM = 8.0
    MAX_TEXTURE_SIDE = 2048


# DIS photometry uses uint8 luma; residual and anchor distances use the DIS grid.
_DIS_MIN_SIDE = 64
_DIS_MIN_PIXELS = 1024
_DIS_ALPHA = 0.85
_DIS_DAMAGE_LUMA = 35
_DIS_DAMAGE_FRACTION = 0.04
_DIS_CLIPPED_ERROR = 90
_DIS_ABSOLUTE_IMPROVEMENT = 1.5
_DIS_MIN_LUMA_STD = 6
_DIS_LOCAL_ERROR_LIMIT = 8
_DIS_ANCHOR_TOLERANCE = (2.25, 4.0)
_DIS_ANCHOR_TOLERANCE_FRACTION = 0.012
_DIS_ANCHOR_RADIUS = (16, 96)
_DIS_FILL_MIN_MASS = 0.23
_DIS_FILL_MAX_VARIANCE = 8.0
_GPU_WARP_TILE_PIXELS = 524288


class Features(NamedTuple):
    points: np.ndarray
    descriptors: Optional[np.ndarray]


class PanelReference(NamedTuple):
    corners: np.ndarray
    crop: tuple
    ink: np.ndarray
    border: np.ndarray
    context: np.ndarray


class Reference(NamedTuple):
    premultiplied: np.ndarray
    alpha: np.ndarray
    gray: np.ndarray
    feature_mask: np.ndarray
    inset: bool
    peak_alpha: float
    scale: np.ndarray
    features: Features
    panel: Optional[PanelReference] = None
    detail: bool = False


class Pose(NamedTuple):
    matrix: np.ndarray
    quad: np.ndarray
    reference_points: np.ndarray
    frame_points: np.ndarray
    confidence: float
    coverage: float
    coarse: bool = False
    panel_adjustment: Optional[np.ndarray] = None
    audit_points: Optional[np.ndarray] = None
    print_matrix: Optional[np.ndarray] = None


class Track(NamedTuple):
    gray: np.ndarray
    pose: Pose
    flow_age: int = 0


def _require_image_batch(images, name):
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


def _pixels(frame):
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


def _gray(rgb, max_side):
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


def _features(detector, gray, mask=None):
    if min(gray.shape) < _MIN_SIDE:
        return Features(np.empty((0, 2), dtype=np.float32), None)
    keys, descriptors = detector.detectAndCompute(gray, mask)
    points = np.asarray([key.pt for key in keys], dtype=np.float32).reshape(-1, 2)
    if len(points) > _MAX_FEATURES:
        points = points[:_MAX_FEATURES]
        descriptors = descriptors[:_MAX_FEATURES]
    return Features(points, descriptors)


def _print_panel(gray, min_fraction=_CropGate.MIN_FRACTION):
    h, w = gray.shape
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blur, 50, 130)
    binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    candidates = []
    for layer in (edges, binary, cv2.bitwise_not(binary)):
        contours, _ = cv2.findContours(layer, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for curve in contours:
            area = cv2.contourArea(curve)
            if area < max(_CropGate.MIN_AREA_PX, gray.size * min_fraction) or area > gray.size * _CropGate.MAX_FRACTION:
                continue
            quad = cv2.approxPolyDP(curve, 0.018 * cv2.arcLength(curve, True), True)
            if len(quad) != 4 or not cv2.isContourConvex(quad):
                continue
            x, y, width, height = cv2.boundingRect(quad)
            if min(width, height) < _MIN_SIDE or x < 0 or y < 0 or x + width > w or y + height > h:
                continue
            rw, rh = cv2.minAreaRect(quad)[1]
            if area < _CropGate.RECTANGULARITY * rw * rh or max(rw, rh) > _CropGate.MAX_ASPECT * min(rw, rh):
                continue
            poly = quad.reshape(4, 2)
            mask = np.zeros((height, width), np.uint8)
            cv2.fillConvexPoly(mask, poly - (x, y), 255)
            inset = max(3, min(width, height) // 20)
            inner = cv2.erode(mask, np.ones((2*inset+1,)*2, np.uint8),
                              borderType=cv2.BORDER_CONSTANT, borderValue=0)
            ink = cv2.bitwise_and(edges[y:y+height, x:x+width], inner)
            density = cv2.countNonZero(ink) / max(1, cv2.countNonZero(inner))
            min_density, max_density = _CropGate.INK_DENSITY
            if not min_density < density < max_density:
                continue
            cells = cv2.resize(ink, (6, 4), interpolation=cv2.INTER_AREA)
            if (cells >= 3).sum() < _CropGate.MIN_INK_CELLS:
                continue
            candidates.append((area, poly))
    if not candidates:
        return None
    candidates.sort(key=lambda pair: pair[0], reverse=True)
    area, panel = candidates[0]
    for other_area, other in candidates[1:]:
        if other_area < _CropGate.COMPETING_AREA * area:
            break
        overlap, _ = cv2.intersectConvexConvex(panel, other)
        if overlap < _CropGate.COMPETING_OVERLAP * other_area:
            return None
    return panel


def _automatic_crop(rgb, alpha):
    h, w = rgb.shape[:2]
    if alpha is not None and np.mean(alpha < _EPS) > _CropGate.ALPHA_BACKGROUND:
        return rgb, alpha, "alpha", False
    gray, scale = _gray(rgb, _REFERENCE_SIDE)
    panel = _print_panel(gray)
    if panel is None:
        gray, scale = _gray(rgb, _CropGate.LARGE_SIDE)
        panel = _print_panel(gray, _CropGate.SMALL_FRACTION)
        if panel is None:
            return None
    if cv2.contourArea(panel) > gray.size * _CropGate.FULL_PANEL_FRACTION:
        return rgb, alpha, "full panel", False
    original = _project(panel, np.linalg.inv(scale))
    if original is None:
        return None
    corners = np.rint(original).astype(np.int32)
    x, y, width, height = cv2.boundingRect(corners)
    if x < 0 or y < 0 or x+width > w or y+height > h:
        return None
    small = width * height < _CropGate.CONTEXT_FRACTION * w * h and alpha is None
    x0, y0, x1, y1 = x, y, x + width, y + height
    if small:
        px = max(8, round(width * 0.16))
        py = max(8, round(height * 0.70))
        x0, y0 = max(0, x - px), max(0, y - py)
        x1, y1 = min(w, x1 + px), min(h, y1 + py)
    mask = np.zeros((y1-y0, x1-x0), np.float32)
    cv2.fillConvexPoly(mask, corners - (x0, y0), 1)
    box = np.s_[y0:y1, x0:x1]
    if alpha is not None:
        mask *= alpha[box]
    location = f"{width}x{height} at ({x}, {y})"
    if small:
        location += " + tracking context"
    return rgb[box], mask, location, small


def _prepare_reference(image, auto=False, regions=None):
    rgb, alpha = _pixels(image)
    if rgb is None:
        return None, None, None
    context = False
    if auto:
        crop = _automatic_crop(rgb, alpha)
        if crop is None:
            return None, None, -1
        rgb, alpha, location, context = crop
    else:
        location = "cropped"
    if alpha is None:
        alpha = np.ones(rgb.shape[:2], dtype=np.float32)
    elif alpha.max() <= _EPS:
        return None, None, 0

    gray, scale = _gray(rgb, _REFERENCE_SIDE)
    mask = cv2.resize(alpha, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_AREA)
    peak = float(alpha.max())
    mask = (mask >= 0.10 * peak).astype(np.uint8) * 255
    if context:
        mask.fill(255)
    core = cv2.erode(mask, np.ones((7, 7), np.uint8))
    inset = cv2.countNonZero(core) > 0.5 * cv2.countNonZero(mask)

    for detector, norm in _detectors():
        try:
            features = _features(detector, gray, mask)
        except cv2.error as exc:
            log.debug("Video Text Tracking reference features: %s", exc)
            continue
        if features.descriptors is not None and len(features.points) >= _MIN_MATCHES:
            panel = _panel_reference(gray, alpha) if context else None
            ref = Reference(rgb * alpha[..., None], alpha, gray, mask, inset, peak, scale, features, panel)
            if regions is not None:
                regions.append(location)
            return ref, detector, norm
    return None, None, 0


def _corners(shape):
    height, width = shape
    return np.array(
        ((0, 0), (width - 1, 0), (width - 1, height - 1), (0, height - 1)),
        dtype=np.float32,
    )


def _project(points, matrix):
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


def _area(points):
    if len(points) < 3:
        return 0.0
    return float(cv2.contourArea(cv2.convexHull(np.asarray(points, dtype=np.float32))))


def _plausible_footprint(quad, frame_shape):
    area = float(cv2.contourArea(quad, oriented=True))
    height, width = frame_shape
    if area < _HomographyGate.MIN_AREA_PX or area > height * width * _HomographyGate.MAX_FRAME_AREA or not cv2.isContourConvex(quad):
        return False

    edges = np.roll(quad, -1, axis=0) - quad
    lengths = np.linalg.norm(edges, axis=1)
    if lengths.min() < _HomographyGate.MIN_EDGE_PX or lengths.max() / lengths.min() > _HomographyGate.MAX_EDGE_RATIO:
        return False
    following = np.roll(edges, -1, axis=0)
    cross = np.abs(edges[:, 0] * following[:, 1] - edges[:, 1] * following[:, 0])
    if np.min(cross / (lengths * np.roll(lengths, -1))) < _HomographyGate.MIN_CORNER_SINE:
        return False

    visible, _ = cv2.intersectConvexConvex(quad, _corners(frame_shape))
    return float(visible) / area >= _HomographyGate.MIN_VISIBLE


def _fit_homography(source, target, ref_shape, frame_shape, coarse=False):
    if len(source) < _MIN_MATCHES or len(source) != len(target):
        return None, None
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        return None, None

    low, high = _HomographyGate.RANSAC_PX
    tolerance = max(low, min(high, max(frame_shape) / _HomographyGate.RANSAC_FRAME_DIVISOR))
    if coarse:
        low, high = _HomographyGate.COARSE_RANSAC_PX
        tolerance = max(low, min(high, min(frame_shape) * _HomographyGate.COARSE_FRAME_FRACTION))
    matrix, status = cv2.findHomography(
        source, target, cv2.RANSAC, tolerance, maxIters=_HomographyGate.RANSAC_ITERATIONS, confidence=_HomographyGate.RANSAC_CONFIDENCE,
    )
    if matrix is None or status is None or not np.isfinite(matrix).all():
        return None, None

    inliers = status.ravel().astype(bool)
    count = int(inliers.sum())
    ratio = count / len(source)
    if count < _MIN_MATCHES or ratio < _HomographyGate.MIN_INLIER_RATIO or abs(matrix[2, 2]) < _EPS:
        return None, inliers

    matrix = matrix / matrix[2, 2]
    quad = _project(_corners(ref_shape), matrix)
    aligned = _project(source[inliers], matrix)
    if quad is None or aligned is None or not _plausible_footprint(quad, frame_shape):
        return None, inliers

    src, dst = source[inliers], target[inliers]
    coverage = _area(src) / (ref_shape[0] * ref_shape[1])
    projected_area = float(cv2.contourArea(quad))
    target_coverage = _area(dst) / max(projected_area, _EPS)
    if coverage < _MIN_COVERAGE or target_coverage < _MIN_COVERAGE:
        return None, inliers

    if coarse and (
        count < _HomographyGate.COARSE_MIN_MATCHES
        or ratio < _HomographyGate.COARSE_MIN_INLIER_RATIO
        or min(coverage, target_coverage) < _HomographyGate.COARSE_MIN_COVERAGE
    ):
        return None, inliers

    errors = np.linalg.norm(aligned - dst, axis=1)
    median = float(np.median(errors))
    p90_limit = tolerance * _HomographyGate.P90_ERROR_FACTOR
    if median > tolerance or np.percentile(errors, 90) > p90_limit:
        return None, inliers

    confidence = (
        0.30 * min(1.0, ratio / _HomographyGate.SCORE_INLIER_RATIO)
        + 0.25 * min(1.0, count / _HomographyGate.SCORE_MATCHES)
        + 0.25 * max(0.0, 1.0 - median / (tolerance * _HomographyGate.SCORE_ERROR_FACTOR))
        + 0.20 * min(1.0, min(coverage, target_coverage) / _HomographyGate.SCORE_COVERAGE)
    )
    return Pose(matrix, quad, src, dst, float(confidence), coverage, coarse), inliers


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


def _direct(ref, current, frame_shape, norm, cuda, threshold=0.85):
    if current.descriptors is None or len(current.points) < _MIN_MATCHES:
        return None, "no features"

    a, b = ref.features.descriptors, current.descriptors
    pairs = None
    if cuda.device is not None and norm == cv2.NORM_L2:
        try:
            pairs = _tensor_pairs(a, b, cuda.device)
        except torch.cuda.OutOfMemoryError:
            cuda.disable()
    if pairs is None:
        pairs = _opencv_pairs(a, b, norm)

    left, right, reverse_refs, reverse_frames, costs = pairs
    if len(left) < _MIN_MATCHES:
        return None, "no match"

    src, dst = ref.features.points[left], current.points[right]
    pose, _ = _fit_homography(src, dst, ref.gray.shape, frame_shape)
    if pose is None or pose.confidence < threshold:
        rough, _ = _fit_homography(src, dst, ref.gray.shape, frame_shape, coarse=True)
        if rough is not None and (pose is None or rough.confidence > pose.confidence):
            pose = rough
    if pose is None:
        return None, "geometry rejected"
    if _competing_pose(ref, current, reverse_refs, reverse_frames, costs, pose, frame_shape):
        return None, "ambiguous match"
    return pose, "matched"


def _competing_pose(ref, current, refs, frames, costs, pose, frame_shape):
    if len(refs) < _MIN_MATCHES:
        return False
    src, dst = ref.features.points[refs], current.points[frames]
    predicted = _project(src, pose.matrix)
    if predicted is None:
        return False

    diagonal = float(np.linalg.norm(pose.quad[0] - pose.quad[2]))
    separate = np.linalg.norm(dst - predicted, axis=1) > max(_HomographyGate.COMPETITOR_MIN_PX, diagonal * _HomographyGate.COMPETITOR_SEPARATION)
    outside = np.flatnonzero(separate)
    if len(outside) < _MIN_MATCHES:
        return False
    ranked = outside[np.argsort(costs[outside], kind="stable")]
    _, first = np.unique(refs[ranked], return_index=True)
    indices = ranked[first]
    if len(indices) < _MIN_MATCHES:
        return False
    other, _ = _fit_homography(src[indices], dst[indices], ref.gray.shape, frame_shape)
    if other is None or other.confidence < _HomographyGate.COMPETITOR_SCORE:
        return False
    required = np.clip(math.ceil(len(pose.frame_points) * _HomographyGate.COMPETITOR_SUPPORT), _MIN_MATCHES, _HomographyGate.COMPETITOR_MAX_MATCHES)
    return len(other.frame_points) >= required and not _same_placement(pose, other)


def _same_placement(first, second):
    diagonal = max(
        float(np.linalg.norm(first.quad[0] - first.quad[2])),
        float(np.linalg.norm(second.quad[0] - second.quad[2])),
    )
    return float(np.linalg.norm(first.quad - second.quad, axis=1).max()) <= max(_HomographyGate.AGREEMENT_MIN_PX, diagonal * _HomographyGate.AGREEMENT_FRACTION)


def _flow(track, gray, ref_shape):
    if track.gray.shape != gray.shape or track.flow_age >= _MAX_FLOW_AGE:
        return None

    previous = track.pose.frame_points.reshape(-1, 1, 2)
    if len(previous) < _MIN_MATCHES:
        return None
    options = dict(winSize=(21, 21), maxLevel=3,
                   criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    moved, status, error = cv2.calcOpticalFlowPyrLK(track.gray, gray, previous, None, **options)
    if moved is None or status is None or error is None:
        return None
    forward = status.ravel().astype(bool) & np.isfinite(moved.reshape(-1, 2)).all(axis=1)
    forward &= np.isfinite(error.ravel()) & (error.ravel() < _FlowGate.LK_ERROR)
    if int(forward.sum()) < _MIN_MATCHES:
        return None

    candidates = moved[forward]
    back, valid, _ = cv2.calcOpticalFlowPyrLK(gray, track.gray, candidates, None, **options)
    if back is None or valid is None:
        return None
    distance = np.linalg.norm(back.reshape(-1, 2) - previous[forward].reshape(-1, 2), axis=1)
    keep = valid.ravel().astype(bool) & np.isfinite(distance) & (distance <= _FlowGate.CYCLE_PX)
    if int(keep.sum()) < max(_MIN_MATCHES, math.ceil(len(previous) * _FlowGate.MIN_SURVIVING)):
        return None

    refs = track.pose.reference_points[forward][keep]
    targets = candidates.reshape(-1, 2)[keep]
    pose, _ = _fit_homography(refs, targets, ref_shape, gray.shape)
    if pose is None:
        return None

    confidence = min(pose.confidence, track.pose.confidence) - _FlowGate.CONFIDENCE_DECAY
    return Pose(pose.matrix, pose.quad, pose.reference_points, pose.frame_points,
                confidence, pose.coverage)


def _ordered_panel(points):
    q = points.reshape(4, 2).astype(np.float32)
    radial = q - q.mean(axis=0)
    q = q[np.argsort(np.arctan2(radial[:, 1], radial[:, 0]))]
    return np.roll(q, -np.argmin(q.sum(axis=1)), axis=0)


def _ink(gray):
    gray = cv2.GaussianBlur(gray, (5, 5), 1.1).astype(np.float32) / 255.0
    strokes = np.maximum(cv2.GaussianBlur(gray, (0, 0), 3) - gray, 0)
    return cv2.GaussianBlur(strokes, (0, 0), 1)


def _panel_reference(gray, alpha):
    mask = cv2.resize(alpha, gray.shape[::-1], interpolation=cv2.INTER_AREA) >= 0.85
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    curve = max(contours, key=cv2.contourArea)
    q = cv2.approxPolyDP(curve, .02 * cv2.arcLength(curve, True), True)
    if len(q) != 4 or not cv2.isContourConvex(q):
        return None
    _, _, width, height = cv2.boundingRect(q)
    margin = max(4, round(min(width, height) * .09))
    interior = cv2.erode(mask.astype(np.uint8), np.ones((2*margin+1,)*2, np.uint8)) > 0
    x, y, w, h = cv2.boundingRect(interior.astype(np.uint8))
    if min(w, h) < 20:
        return None
    crop = np.s_[y:y+h, x:x+w]
    ink = _ink(gray[crop])
    if ink.std() < .012:
        return None
    context = cv2.dilate(mask.astype(np.uint8), np.ones((9,9), np.uint8)) == 0
    return PanelReference(_ordered_panel(q), crop, ink, mask & ~interior, context)


def _panel_candidates(gray, area, frame_area=None):
    frame_area = gray.size if frame_area is None else frame_area
    gray = cv2.GaussianBlur(gray, (3, 3), .6)
    edges = cv2.Canny(gray, 35, 90)
    layers = (edges, cv2.Canny(gray, 65, 150),
              cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY, 31, 5),
              cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3,3), np.uint8)))
    panels = []
    for layer in layers:
        contours, _ = cv2.findContours(layer, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            size = cv2.contourArea(contour)
            min_area = max(_PanelGate.MIN_AREA_PX, area * _PanelGate.REFERENCE_AREA_RANGE[0])
            max_area = min(frame_area * _PanelGate.MAX_FRAME_AREA, area * _PanelGate.REFERENCE_AREA_RANGE[1])
            if not min_area <= size <= max_area:
                continue
            q = cv2.approxPolyDP(contour, .022 * cv2.arcLength(contour, True), True)
            if len(q) != 4 or not cv2.isContourConvex(q):
                continue
            q = _ordered_panel(q)
            sides = np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1)
            if sides.min() < _PanelGate.MIN_SIDE_PX:
                continue
            aspect = (sides[0] + sides[2]) / (sides[1] + sides[3])
            if not _PanelGate.ASPECT_RANGE[0] <= aspect <= _PanelGate.ASPECT_RANGE[1]:
                continue
            if max(sides[0], sides[2]) > _PanelGate.MAX_OPPOSITE_RATIO * min(sides[0], sides[2]):
                continue
            if max(sides[1], sides[3]) > _PanelGate.MAX_OPPOSITE_RATIO * min(sides[1], sides[3]):
                continue
            if not any(np.linalg.norm(q-other, axis=1).max() < _PanelGate.DUPLICATE_CORNER_PX for other in panels):
                panels.append(q)
    return panels if len(panels) <= _PANEL_MAX_CANDIDATES else []


def _correlation(a, b):
    if a.size == 0 or a.shape != b.shape:
        return 0.0
    a, b = a - a.mean(), b - b.mean()
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.sum(a * b) / norm) if norm > _EPS else 0.0


def _panel_alignment(ref, gray, q, threshold):
    panel = ref.panel
    matrix = cv2.getPerspectiveTransform(panel.corners, q)
    quad = _project(_corners(ref.gray.shape), matrix)
    if quad is None or not _plausible_footprint(quad, gray.shape):
        return None
    rectified = cv2.warpPerspective(gray, matrix, ref.gray.shape[::-1],
                                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    observed = _ink(rectified[panel.crop])
    if observed.std() < _PanelGate.MIN_INK_STD or _correlation(panel.ink, observed) < _PanelGate.INITIAL_CORRELATION:
        return None
    options = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 35, 1e-5)
    try:
        cc, affine = cv2.findTransformECC(panel.ink, observed, np.eye(2, 3, dtype=np.float32),
                                          cv2.MOTION_AFFINE, options, None, 3)
    except cv2.error:
        return None
    if not np.isfinite(affine).all() or not np.isfinite(cc):
        return None
    stretch = np.linalg.svd(affine[:, :2], compute_uv=False)
    h, w = observed.shape
    if stretch.min() < _PanelGate.AFFINE_STRETCH[0] or stretch.max() > _PanelGate.AFFINE_STRETCH[1] or np.linalg.det(affine[:, :2]) <= 0:
        return None
    adjusted = cv2.transform(_corners(observed.shape)[None], affine)[0]
    if np.linalg.norm(adjusted - _corners(observed.shape), axis=1).max() > max(5, _PanelGate.AFFINE_CORNER_FRACTION * min(h,w)):
        return None
    aligned = cv2.warpAffine(observed, affine, (w,h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    score = _correlation(panel.ink, aligned)
    # Remove row means so a similar arrangement of lines alone cannot identify a print.
    letters = _correlation(panel.ink - panel.ink.mean(1, keepdims=True),
                           aligned - aligned.mean(1, keepdims=True))
    a = cv2.GaussianBlur(ref.gray, (5,5), 1.1).astype(np.float32)
    b = cv2.GaussianBlur(rectified, (5,5), 1.1).astype(np.float32)
    context = _correlation(a[panel.context], b[panel.context])
    border = _correlation(a[panel.border], b[panel.border])
    strong_match = (score >= _PanelGate.STRONG_INK and letters >= _PanelGate.STRONG_LETTERS
                    and cc >= _PanelGate.STRONG_ECC)
    contextual_match = (score >= _PanelGate.CONTEXT_INK and letters >= _PanelGate.CONTEXT_LETTERS
                        and context >= _PanelGate.CONTEXT_SCORE and border >= _PanelGate.BORDER_SCORE)
    if not (strong_match or contextual_match):
        return None
    confidence = min(.99, .45 + .55 * score)
    if confidence < threshold:
        return None
    adjustment = np.eye(3)
    adjustment[:2] = affine
    x, y = panel.crop[1].start, panel.crop[0].start
    origin = np.array(((1,0,x),(0,1,y),(0,0,1)), dtype=np.float64)
    adjustment = origin @ adjustment @ np.linalg.inv(origin)
    return Pose(matrix, quad, panel.corners, q, confidence,
                _area(panel.corners) / ref.gray.size, panel_adjustment=adjustment)


def _detail_texture(ref, image):
    if ref.panel is None:
        return None, "detail reference requires a framed Auto Label crop"
    rgb, alpha = _pixels(image)
    if rgb is None or (alpha is not None and alpha.min() < _ArtworkGate.MIN_ALPHA):
        return None, "detail reference must be opaque RGB artwork"
    h, w = rgb.shape[:2]
    corners = ref.panel.corners
    sides = np.linalg.norm(corners - np.roll(corners, -1, axis=0), axis=1)
    width, height = (sides[0] + sides[2]) / 2, (sides[1] + sides[3]) / 2
    if not _ArtworkGate.ASPECT_RANGE[0] <= (w / h) / (width / height) <= _ArtworkGate.ASPECT_RANGE[1]:
        return None, "detail reference aspect ratio mismatch"
    if min(w / width, h / height) < _ArtworkGate.MIN_SCALE:
        return None, "detail reference has insufficient resolution"

    panel = ref.panel
    mapping = cv2.getPerspectiveTransform(_corners((h, w)), corners)
    small = cv2.cvtColor(np.rint(rgb * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    rectified = cv2.warpPerspective(small, mapping, ref.gray.shape[::-1], flags=cv2.INTER_AREA)
    ink = _ink(rectified[panel.crop])
    try:
        cc, affine = cv2.findTransformECC(
            panel.ink, ink, np.eye(2, 3, dtype=np.float32), cv2.MOTION_AFFINE,
            (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-5), None, 3,
        )
    except cv2.error:
        return None, "detail artwork registration failed"
    if not np.isfinite(affine).all() or not np.isfinite(cc):
        return None, "detail artwork registration failed"
    stretches = np.linalg.svd(affine[:, :2], compute_uv=False)
    if stretches.min() < _ArtworkGate.AFFINE_STRETCH[0] or stretches.max() > _ArtworkGate.AFFINE_STRETCH[1] or np.linalg.det(affine[:, :2]) <= 0:
        return None, "detail artwork geometry mismatch"
    aligned = cv2.warpAffine(ink, affine, ink.shape[::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    letters = _correlation(panel.ink - panel.ink.mean(1, keepdims=True),
                           aligned - aligned.mean(1, keepdims=True))
    if cc < _ArtworkGate.MIN_ECC or _correlation(panel.ink, aligned) < _ArtworkGate.MIN_INK or letters < _ArtworkGate.MIN_LETTERS:
        return None, "detail artwork appearance mismatch"
    x, y = panel.crop[1].start, panel.crop[0].start
    origin = np.array(((1, 0, x), (0, 1, y), (0, 0, 1)), np.float64)
    correction = np.eye(3)
    correction[:2] = affine
    mapping = origin @ np.linalg.inv(correction) @ np.linalg.inv(origin) @ mapping

    # Keep the original tracking image and descriptors. Only replace its render texture.
    gh, gw = ref.gray.shape
    zoom = min(_ArtworkGate.MAX_ZOOM, _ArtworkGate.MAX_TEXTURE_SIDE / max(gh, gw), max(w / width, h / height))
    tw, th = round(gw * zoom), round(gh * zoom)
    sx, sy = gw / tw, gh / th
    scale = np.array(((sx, 0, (sx - 1) * .5),
                      (0, sy, (sy - 1) * .5), (0, 0, 1)), np.float64)
    to_texture = np.linalg.inv(scale)
    texture = cv2.warpPerspective(rgb, to_texture @ mapping, (tw, th), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REPLICATE)
    # Physical paper outline is still the original reference's panel, not the ECC artwork.
    opacity = cv2.warpPerspective(ref.alpha, to_texture @ ref.scale, (tw, th), flags=cv2.INTER_LINEAR)
    return ref._replace(premultiplied=texture * opacity[..., None], alpha=opacity,
                        scale=scale, detail=True), "detail artwork accepted"


def _panel_points(gray, quad):
    x, y, w, h = cv2.boundingRect(quad)
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(gray.shape[1], x + w), min(gray.shape[0], y + h)
    if min(x1 - x0, y1 - y0) < 12:
        return None
    local = np.zeros((y1 - y0, x1 - x0), np.uint8)
    offset = np.float32([x0, y0])
    cv2.fillConvexPoly(local, np.rint(quad - offset).astype(np.int32), 255)
    points = cv2.goodFeaturesToTrack(gray[y0:y1, x0:x1], 96, .012, 3, mask=local)
    return None if points is None else points.reshape(-1, 2) + offset


def _find_panel(ref, gray, threshold, roi=None, predicted=None):
    area = _area(ref.panel.corners)
    if roi is None:
        quads = _panel_candidates(gray, area)
    else:
        x0, y0, x1, y1 = roi
        if min(x1 - x0, y1 - y0) < 24:
            return None, "no match"
        quads = [q + np.float32([x0, y0]) for q in
                 _panel_candidates(gray[y0:y1, x0:x1], area, gray.size)]

    alternatives = []
    for q in quads:
        if predicted is not None:
            overlap, _ = cv2.intersectConvexConvex(predicted, q)
            if overlap < _PanelGate.PREDICTED_OVERLAP * min(_area(predicted), _area(q)):
                continue
        pose = _panel_alignment(ref, gray, q, threshold)
        if pose is not None:
            alternatives.append(pose)
    if not alternatives:
        return None, "no match"
    alternatives.sort(key=lambda p: p.confidence, reverse=True)
    best = alternatives[0]
    for pose in alternatives[1:]:
        a, b = best.frame_points, pose.frame_points
        overlap, _ = cv2.intersectConvexConvex(a, b)
        if overlap < _PanelGate.MATCH_OVERLAP * min(_area(a), _area(b)) and pose.confidence >= best.confidence - _PanelGate.AMBIGUITY_MARGIN:
            return None, "ambiguous match"
    return best._replace(audit_points=_panel_points(gray, best.frame_points)), "panel match"


def _panel_roi(quad, shape):
    x, y, w, h = cv2.boundingRect(quad)
    margin = max(_PanelGate.ROI_MIN_MARGIN_PX, round(max(w, h) * _PanelGate.ROI_MARGIN_FRACTION))
    return (max(0, x - margin), max(0, y - margin),
            min(shape[1], x + w + margin), min(shape[0], y + h + margin))


def _panel_prediction(track, gray, roi):
    previous = track.pose
    points = previous.audit_points
    if points is None or len(points) < _PanelGate.ROI_MIN_POINTS:
        return None
    x0, y0, x1, y1 = roi
    offset = np.float32([x0, y0])
    a, b = track.gray[y0:y1, x0:x1], gray[y0:y1, x0:x1]
    source = np.ascontiguousarray((points - offset).reshape(-1, 1, 2))
    options = dict(winSize=(21, 21), maxLevel=2,
                   criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 24, .01))
    moved, ok, err = cv2.calcOpticalFlowPyrLK(a, b, source, None, **options)
    if moved is None or ok is None or err is None:
        return None
    valid = (ok.ravel() > 0) & (err.ravel() < _PanelGate.ROI_LK_ERROR) & np.isfinite(moved.reshape(-1, 2)).all(axis=1)
    if valid.sum() < _PanelGate.ROI_MIN_POINTS:
        return None
    src, dst = source[valid], moved[valid]
    back, ok, _ = cv2.calcOpticalFlowPyrLK(b, a, dst, None, **options)
    if back is None or ok is None:
        return None
    cycle = (ok.ravel() > 0) & (np.linalg.norm((back - src).reshape(-1, 2), axis=1) < _PanelGate.ROI_CYCLE_PX)
    if cycle.sum() < max(_PanelGate.ROI_MIN_POINTS, len(points) * _PanelGate.ROI_SURVIVING):
        return None
    src, dst = src[cycle].reshape(-1, 2) + offset, dst[cycle].reshape(-1, 2) + offset
    matrix, inliers = cv2.findHomography(src, dst, cv2.RANSAC, _PanelGate.ROI_RANSAC_PX)
    if matrix is None or inliers is None:
        return None
    keep = inliers.ravel() > 0
    if keep.sum() < _PanelGate.ROI_MIN_POINTS or keep.mean() < _PanelGate.ROI_INLIERS or _area(src[keep]) < _PanelGate.ROI_POINT_COVERAGE * _area(previous.frame_points):
        return None
    q = _project(previous.frame_points, matrix)
    if q is None or not _plausible_footprint(q, gray.shape):
        return None
    if not _PanelGate.ROI_AREA_CHANGE[0] <= _area(q) / _area(previous.frame_points) <= _PanelGate.ROI_AREA_CHANGE[1]:
        return None
    return q


def _panel_flow(ref, track, gray, threshold):
    if track.gray.shape != gray.shape or track.flow_age >= _PANEL_LOCAL_AGE:
        return None
    previous = track.pose.frame_points
    roi = _panel_roi(previous, gray.shape)
    predicted = _panel_prediction(track, gray, roi)
    # A contour and a fresh reference-ink match are required even with valid LK.
    pose, _ = _find_panel(ref, gray, threshold, roi, previous if predicted is None else predicted)
    if pose is None:
        return None
    return Track(gray, pose, track.flow_age + 1)


class View:
    def __init__(self, ref, detector, norm, cuda, threshold):
        self.threshold = threshold
        self.ref = ref
        self.detector = detector
        self.norm = norm
        self.cuda = cuda
        self.blurred = None

    def match(self, gray, cache, soften=False):
        key = self.norm
        if key not in cache:
            cache[key] = _features(self.detector, gray)
        ref = self.ref
        if soften:
            if self.blurred is None:
                soft = cv2.GaussianBlur(ref.gray, (0, 0), 1.8)
                features = _features(self.detector, soft, ref.feature_mask)
                self.blurred = ref._replace(gray=soft, features=features)
            ref = self.blurred
            if len(ref.features.points) < _MIN_MATCHES:
                return None, "no match"
        return _direct(ref, cache[key], gray.shape, self.norm, self.cuda, self.threshold)


def _verified_flow(ref, track, gray, threshold):
    if getattr(track, "pose", None) is not None:
        if track.pose.coarse:
            return None
        if getattr(track.pose, "panel_adjustment", None) is not None:
            return _panel_flow(ref, track, gray, threshold)
    pose = _flow(track, gray, ref.gray.shape)
    if pose is None or pose.confidence < threshold:
        return None
    support = _support_mask(ref, pose)
    if support is None:
        return None
    visible = support > _FlowGate.SUPPORT_ALPHA
    if np.count_nonzero(visible) < _FlowGate.SUPPORT_PIXELS:
        return None

    h, w = ref.gray.shape
    aligned = cv2.warpPerspective(gray, pose.matrix, (w, h),
                                  flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    a = cv2.GaussianBlur(ref.gray, (5, 5), 1.2)[visible].astype(np.float32)
    b = cv2.GaussianBlur(aligned, (5, 5), 1.2)[visible].astype(np.float32)
    a -= a.mean()
    b -= b.mean()
    norm = float(np.linalg.norm(a) * np.linalg.norm(b))
    if norm < _FlowGate.MIN_TEXTURE_VARIANCE * a.size or float(a @ b) < _FlowGate.MIN_CORRELATION * norm:
        return None
    return Track(gray, pose, track.flow_age + 1)


def _scene_cut(previous, current):
    if previous.shape != current.shape:
        return True
    a = cv2.resize(previous, (48, 32), interpolation=cv2.INTER_AREA)
    b = cv2.resize(current, (48, 32), interpolation=cv2.INTER_AREA)
    return np.count_nonzero(cv2.absdiff(a, b) > _FlowGate.CUT_LUMA) > a.size * _FlowGate.CUT_CHANGED_FRACTION


def _match_features(views, gray, order, threshold):
    cache = {}
    reason = "no match"
    for soften in (False, True):
        best = None
        for index in order:
            pose, reason = views[index].match(gray, cache, soften)
            if reason == "ambiguous match":
                return None, reason
            if pose is None:
                continue
            if pose.confidence < threshold:
                reason = "low confidence"
                continue
            if best is not None:
                previous = best[1]
                overlap, _ = cv2.intersectConvexConvex(previous.quad, pose.quad)
                smaller = min(cv2.contourArea(previous.quad), cv2.contourArea(pose.quad))
                if overlap < _HomographyGate.VIEW_OVERLAP * smaller:
                    return None, "conflicting views"
                if pose.confidence * len(pose.frame_points) <= previous.confidence * len(previous.frame_points):
                    continue
            best = index, pose
        if best is not None:
            return best, "blur match" if soften else "reference match"
        if reason == "no features":
            break
    return None, reason


def _match_panels(views, gray, order, threshold, diagnostics):
    best = None
    for i in order:
        ref = views[i].ref
        if ref.panel is None:
            continue
        if diagnostics is not None:
            diagnostics["panel searches"] += 1
        pose, result = _find_panel(ref, gray, threshold)
        if result == "ambiguous match":
            return None, result
        if pose is None:
            continue
        if best is not None:
            previous = best[1]
            overlap, _ = cv2.intersectConvexConvex(previous.frame_points, pose.frame_points)
            if overlap < _PanelGate.MATCH_OVERLAP * min(_area(previous.frame_points), _area(pose.frame_points)):
                return None, "conflicting views"
            if previous.confidence >= pose.confidence:
                continue
        best = i, pose
    return best, "panel match" if best is not None else "no match"


def _locate(views, gray, active, track, threshold, feature_keyframe=True, diagnostics=None):
    if track is not None and not _scene_cut(track.gray, gray):
        moved = _verified_flow(views[active].ref, track, gray, threshold)
        if moved is not None:
            kind = "panel ROI" if moved.pose.panel_adjustment is not None else "flow"
            return active, moved, kind

    order = [active] + [i for i in range(len(views)) if i != active]
    panel_first = all(view.ref.panel is not None for view in views)
    if panel_first:
        best, reason = _match_panels(views, gray, order, threshold, diagnostics)
        if best is not None:
            return best[0], Track(gray, best[1]), reason
        if reason != "no match" or not feature_keyframe:
            return active, None, reason

    if diagnostics is not None:
        diagnostics["feature searches"] += 1
    best, reason = _match_features(views, gray, order, threshold)
    if best is not None:
        return best[0], Track(gray, best[1]), reason
    if reason in ("ambiguous match", "conflicting views") or panel_first:
        return active, None, reason

    best, panel_reason = _match_panels(views, gray, order, threshold, diagnostics)
    if best is not None:
        return best[0], Track(gray, best[1]), panel_reason
    return active, None, panel_reason if panel_reason != "no match" else reason


def _edit_mask(ref, pose, mode):
    if getattr(pose, "panel_adjustment", None) is not None:
        if mode == "Asset Surface":
            return None
        mask = cv2.resize(ref.alpha, ref.gray.shape[::-1], interpolation=cv2.INTER_AREA) >= _PanelGate.EDIT_ALPHA
        distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_5)
        return np.clip((distance - 6) / 3, 0, 1)
    if mode == "Asset Surface" or (mode in ("Auto", "Validate Only") and pose.coverage >= _AUTO_COVERAGE):
        h, w = ref.gray.shape
        dx, dy = np.ptp(pose.reference_points, axis=0)
        broad = pose.coverage >= _SURFACE_COVERAGE and min(dx / w, dy / h) >= _SURFACE_SPAN
        if broad:
            return _support_mask(ref, pose, whole=True)
        if mode == "Asset Surface":
            return None
    return _support_mask(ref, pose)


def _support_mask(ref, pose, *, whole=False):
    h, w = ref.gray.shape
    mask = np.zeros((h, w), dtype=np.uint8)
    if whole:
        mask.fill(255)
    else:
        hull = cv2.convexHull(np.rint(pose.reference_points).astype(np.int32))
        cv2.fillConvexPoly(mask, hull, 255)
        radius = max(2, min(32, round(min(h, w) * 0.045)))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1,) * 2)
        mask = cv2.dilate(mask, kernel)

    if ref.inset:
        mask = cv2.bitwise_and(mask, ref.feature_mask)
    feather = max(2.0, min(10.0, min(h, w) * 0.018))
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, cv2.DIST_MASK_3)[1:-1, 1:-1]
    margin = max(2.0, min(6.0, min(h, w) * 0.012))
    return np.clip((distance - margin) / feather, 0.0, 1.0).astype(np.float32)


def _stabilize(ref, previous, stable, track):
    pose = track.pose
    if previous is None or stable is None or pose.panel_adjustment is not None or previous.pose.panel_adjustment is not None:
        return pose

    # Estimate frame-to-frame motion before smoothing perspective.
    points = previous.pose.frame_points
    points = np.ascontiguousarray(points[::max(1, len(points) // 180)])
    moved, ok, error = cv2.calcOpticalFlowPyrLK(previous.gray, track.gray, points, None,
                                                winSize=(21, 21), maxLevel=3)
    if moved is None or ok is None or error is None:
        return pose
    keep = (ok.ravel() > 0) & (error.ravel() < _FlowGate.STABILIZE_LK_ERROR)
    if keep.sum() < max(_MIN_MATCHES, len(points) * _FlowGate.STABILIZE_SURVIVING):
        return pose
    motion, inliers = cv2.findHomography(points[keep], moved[keep], cv2.RANSAC, _FlowGate.STABILIZE_RANSAC_PX)
    if motion is None or inliers is None or inliers.mean() < _FlowGate.STABILIZE_INLIERS:
        return pose
    predicted = _project(stable.quad, motion)
    if predicted is None:
        return pose
    delta = np.linalg.norm(predicted - pose.quad, axis=1)
    if delta.max() > _FlowGate.STABILIZE_CORNER_PX:
        return pose
    quad = cv2.addWeighted(predicted, _FlowGate.STABILIZE_PREDICTION_WEIGHT, pose.quad, 0.2, 0)
    if not _plausible_footprint(quad, track.gray.shape):
        return pose
    matrix = cv2.getPerspectiveTransform(_corners(ref.gray.shape), quad)
    check = _project(pose.reference_points, matrix)
    if check is None or np.median(np.linalg.norm(check - pose.frame_points, axis=1)) > _FlowGate.STABILIZE_MATCH_PX:
        return pose
    return pose._replace(matrix=matrix, quad=quad)


class SurfaceWarp(NamedTuple):
    to_flat: np.ndarray
    to_print: np.ndarray
    reliable: np.ndarray

    def sample(self, data):
        return cv2.remap(data, self.to_flat, None, cv2.INTER_LINEAR)

    def flatten(self, data):
        return cv2.remap(data, self.to_print, None, cv2.INTER_LINEAR)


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

    # RANSAC/LK correspondences are separate observations from the DIS field.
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
    # Interpolate bounded gaps in the verified flow field.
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


def _surface_warp(source, target, alpha, anchors, diagnostics=None):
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
    reliable &= cv2.blur(damage, (13, 13)) < _DIS_LOCAL_ERROR_LIMIT
    back, forward, reliable = _fill_flow_gaps(back, forward, reliable, valid, grid)
    if anchors is not None:
        factors = np.array((w / width, h / height), np.float32)
        anchors = tuple((p + 0.5) * factors - 0.5 for p in anchors)
    anchored = _anchor_support(back, forward, valid, reliable, anchors)
    if anchored is None or np.count_nonzero(reliable & anchored) < valid.sum() * _DIS_MIN_RELIABLE_FRACTION:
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


class Observation(NamedTuple):
    view: int
    pose: Optional[Pose]
    reason: str


class ReverseFrame(NamedTuple):
    segment: int
    ref: Reference
    rgb: np.ndarray
    alpha: Optional[np.ndarray]
    gray: np.ndarray
    scale: np.ndarray
    pose: Pose
    velocity: Optional[np.ndarray]


def scan(images, views, threshold, advance, diagnostics=None):
    plan = []
    active, track, previous = 0, None, None
    for index, image in enumerate(images):
        advance()
        rgb, alpha = _pixels(image)
        if rgb is None or (alpha is not None and not alpha.any()):
            reason = "invalid frame" if rgb is None else "transparent frame"
            track = previous = None
        else:
            try:
                gray, _ = _gray(rgb, _TRACK_SIDE)
                cut = previous is None or _scene_cut(previous, gray)
                if cut:
                    track = None
                feature_keyframe = cut or index % _PANEL_FEATURE_INTERVAL == 0
                active, track, reason = _locate(
                    views, gray, active, track, threshold, feature_keyframe, diagnostics,
                )
                previous = gray
            except (cv2.error, np.linalg.LinAlgError) as exc:
                log.debug("Forward match %d: %s", len(plan), exc)
                track, previous, reason = None, None, "OpenCV rejected frame"
        # The forward flow age belongs to the forward scan, not the reverse plan.
        plan.append(Observation(active, track.pose if track else None, reason))
    return plan


def _recover_panel_gaps(images, views, plan, threshold, diagnostics):
    anchors = [i for i, obs in enumerate(plan) if obs.pose is not None]
    for left, right in zip(anchors, anchors[1:]):
        count = right - left - 1
        if not 0 < count <= _PanelGate.SHORT_GAP:
            continue
        a, b = plan[left], plan[right]
        if (a.view != b.view or a.pose.panel_adjustment is None
                or b.pose.panel_adjustment is None
                or any(plan[i].reason not in ("no match", "low confidence")
                       for i in range(left + 1, right))):
            continue
        ref = views[a.view].ref
        if ref.panel is None:
            continue
        try:
            pixels_a, _ = _pixels(images[left])
            pixels_b, _ = _pixels(images[right])
            if pixels_a is None or pixels_b is None:
                continue
            ga, _ = _gray(pixels_a, _TRACK_SIDE)
            gb, _ = _gray(pixels_b, _TRACK_SIDE)
            if _scene_cut(ga, gb):
                continue
            first, last = Track(ga, a.pose), Track(gb, b.pose)
            proposals = []
            for i in range(left + 1, right):
                rgb, alpha = _pixels(images[i])
                if rgb is None or (alpha is not None and not alpha.any()):
                    break
                gray, _ = _gray(rgb, _TRACK_SIDE)
                if _scene_cut(ga, gray) or _scene_cut(gb, gray):
                    break
                qa = _panel_prediction(first, gray, _panel_roi(a.pose.frame_points, gray.shape))
                qb = _panel_prediction(last, gray, _panel_roi(b.pose.frame_points, gray.shape))
                if qa is None or qb is None or np.linalg.norm(qa - qb, axis=1).max() > _PanelGate.GAP_AGREEMENT_PX:
                    break
                q = cv2.addWeighted(qa, 0.5, qb, 0.5, 0)
                pose = _panel_alignment(ref, gray, q, threshold)
                if pose is None:
                    break
                points = _panel_points(gray, pose.frame_points)
                if points is None or len(points) < _PanelGate.ROI_MIN_POINTS:
                    break
                proposals.append((i, pose._replace(audit_points=points)))
            if len(proposals) == count:
                for i, pose in proposals:
                    plan[i] = Observation(a.view, pose, "panel gap")
                diagnostics["panel gap recoveries"] += count
        except (cv2.error, np.linalg.LinAlgError):
            continue


def _plan_print_anchors(plan, views):
    run = []
    def flush():
        if not run:
            return
        if len(run) < 3 and len(plan) >= 3:
            run.clear()
            return
        for j, (index, pose, quad, corners) in enumerate(run):
            estimates = []
            for distance in (1, 2):
                if j >= distance and j + distance < len(run):
                    estimates.append((run[j-distance][2] + run[j+distance][2]) * np.float32(0.5))
            if estimates:
                prediction = estimates[0] if len(estimates) == 1 else cv2.addWeighted(estimates[0], .75, estimates[1], .25, 0)
                side = np.linalg.norm(pose.frame_points - np.roll(pose.frame_points, -1, axis=0), axis=1).min()
                tolerance = max(_PanelGate.SMOOTH_MAX_PX, _PanelGate.PRINT_AGREEMENT_FRACTION * side)
                if np.linalg.norm(prediction - quad, axis=1).max() > tolerance:
                    continue
                corrections = [_project(entry[3], entry[1].panel_adjustment)
                               for entry in run[max(0, j-2):j+3]]
                if all(value is not None for value in corrections):
                    local = np.median(np.stack(corrections), axis=0).astype(np.float32)
                    anchored = _project(local, pose.matrix)
                    if anchored is not None and np.linalg.norm(anchored - quad, axis=1).max() <= tolerance:
                        weight = _PanelGate.PRINT_SMOOTH_WEIGHT
                        quad = cv2.addWeighted(anchored, weight, quad, 1.0 - weight, 0)
            matrix = cv2.getPerspectiveTransform(corners, quad)
            if np.isfinite(matrix).all() and abs(np.linalg.det(matrix)) > _EPS:
                plan[index] = plan[index]._replace(pose=pose._replace(print_matrix=matrix))
        run.clear()

    for index, observation in enumerate(plan):
        pose = observation.pose
        if pose is None or pose.panel_adjustment is None:
            flush()
            continue
        ref = views[observation.view].ref
        if ref.panel is None:
            flush()
            continue
        corners = ref.panel.corners
        quad = _project(corners, pose.matrix @ pose.panel_adjustment)
        if quad is None:
            flush()
            continue
        if run:
            previous_index, previous_pose, previous_quad, _ = run[-1]
            side = np.linalg.norm(previous_pose.frame_points - np.roll(previous_pose.frame_points, -1, axis=0), axis=1).min()
            if (plan[previous_index].view != observation.view
                    or np.linalg.norm(quad - previous_quad, axis=1).max() > max(6., side * _PanelGate.PRINT_MOTION_FRACTION)):
                flush()
        run.append((index, pose, quad, corners))
    flush()


def backward(images, views, plan, threshold, advance):
    following = stable = last_view = None
    segment = 0
    for index in reversed(range(len(plan))):
        advance()
        active, pose, reason = plan[index]
        reverse_age = 0
        match = None
        velocity = None
        try:
            retry = reason in ("geometry rejected", "low confidence", "no match")
            if pose is not None or (retry and following is not None and active == last_view):
                rgb, alpha = _pixels(images[index])
                if rgb is None or (alpha is not None and not alpha.any()):
                    following = stable = None
                    yield index, "invalid frame" if rgb is None else "transparent frame", None
                    continue
                gray, scale = _gray(rgb, _TRACK_SIDE)
                ref = views[active].ref
                linked = following is not None and active == last_view and not _scene_cut(following.gray, gray)
                reverse = _verified_flow(ref, following, gray, threshold) if linked else None
                if reverse is not None:
                    if pose is None:
                        pose, reverse_age = reverse.pose, reverse.flow_age
                        reason = "backward panel" if pose.panel_adjustment is not None else "backward flow"
                    elif not _same_placement(pose, reverse.pose):
                        pose, reason = None, "conflicting tracks"
                if pose is not None:
                    match = Track(gray, pose, reverse_age)
                    if not linked:
                        segment += 1
                        stable = pose
                    else:
                        stable = _stabilize(ref, following, stable, match)
                        velocity = (following.pose.quad - pose.quad).mean(axis=0) / np.diag(scale)[:2]
        except (cv2.error, np.linalg.LinAlgError) as exc:
            log.debug("Reverse match %d: %s", index, exc)
            match, reason = None, "OpenCV rejected frame"
        following, last_view = match, active
        if match is None:
            yield index, reason, None
        else:
            yield index, reason, ReverseFrame(segment, ref, rgb, alpha, gray, scale, stable, velocity)
