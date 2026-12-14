# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# Video Text Tracking

import logging
import math
from typing import NamedTuple, Optional

import cv2
import numpy as np
import torch


if __package__:
    from .VideoTextCore import (
        Features, EPS as _EPS, MIN_SIDE as _MIN_SIDE, area as _area, corners as _corners,
        detectors as _detectors, features as _features, gray as _gray,
        opencv_pairs as _opencv_pairs, pixels as _pixels, project as _project,
        tensor_pairs as _tensor_pairs,
    )
else:
    from VideoTextCore import (
        Features, EPS as _EPS, MIN_SIDE as _MIN_SIDE, area as _area, corners as _corners,
        detectors as _detectors, features as _features, gray as _gray,
        opencv_pairs as _opencv_pairs, pixels as _pixels, project as _project,
        tensor_pairs as _tensor_pairs,
    )


log = logging.getLogger("SOLRICKS")

# Tracking resolution and feature matching limits.
_TRACK_SIDE = 1280
_REFERENCE_SIDE = 1024
_MIN_MATCHES = 12
_MIN_COVERAGE = 0.035
_MAX_FLOW_AGE = 6
_PANEL_LOCAL_AGE = 5
_PANEL_FEATURE_INTERVAL = 6
_PANEL_MAX_CANDIDATES = 64
_SURFACE_COVERAGE = 0.30
_SURFACE_SPAN = 0.58
_AUTO_COVERAGE = 0.62
_INTERPOLATE_MAX_GAP = 90


_DEFAULT_ARTWORK_SCALE = 0.95
_ARTWORK_OVERSCAN_SHIFT_Y = 0.0


class _CropGate:
    # Reference crop area (px² or image fraction), shape and ink coverage.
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
    # Projected footprint and visibility in tracking-image coordinates.
    MIN_AREA_PX = 160
    MAX_FRAME_AREA = 4.0
    MIN_EDGE_PX = 9
    MAX_EDGE_RATIO = 20
    MIN_CORNER_SINE = 0.08
    MIN_VISIBLE = 0.20

    # Reprojection error in tracking pixels; support as inlier fractions.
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

    # Pose confidence and competing-hypothesis checks.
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
    # LK residual on 8-bit gray images; cycle error in tracking pixels.
    LK_ERROR = 24.0
    CYCLE_PX = 1.2
    MIN_SURVIVING = 0.50
    CONFIDENCE_DECAY = 0.005
    SUPPORT_ALPHA = 0.80
    SUPPORT_PIXELS = 128
    MIN_TEXTURE_VARIANCE = 4
    MIN_CORRELATION = 0.68
    CUT_LUMA = 55
    CUT_CHANGED_FRACTION = 0.55

    # Temporal stabilization has separate gates from forward propagation.
    STABILIZE_LK_ERROR = 18
    STABILIZE_SURVIVING = 0.60
    STABILIZE_RANSAC_PX = 1.25
    STABILIZE_INLIERS = 0.70
    STABILIZE_CORNER_PX = 6.0
    STABILIZE_PREDICTION_WEIGHT = 0.80
    STABILIZE_MATCH_PX = 2.0


class _PanelGate:
    # Candidate geometry. Distances are in tracking-image pixels.
    MIN_AREA_PX = 320
    REFERENCE_AREA_RANGE = (0.035, 20)
    MAX_FRAME_AREA = 0.45
    MIN_SIDE_PX = 16
    ASPECT_RANGE = (0.42, 3.0)
    MAX_OPPOSITE_RATIO = 2.3
    DUPLICATE_CORNER_PX = 2.5

    # Photometric alignment and panel-match verification.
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

    # Local LK tracking and geometric checks.
    ROI_MARGIN_FRACTION = 0.50
    ROI_MIN_MARGIN_PX = 24
    ROI_MIN_POINTS = 8
    ROI_LK_ERROR = 22
    ROI_CYCLE_PX = 1.0
    ROI_SURVIVING = 0.50
    ROI_RANSAC_PX = 1.5
    ROI_INLIERS = 0.70
    ROI_POINT_COVERAGE = 0.18
    ROI_AREA_CHANGE = (0.65, 1.55)

    # Edit support and temporal agreement.
    EDIT_ALPHA = 0.85
    SHORT_GAP = 2
    GAP_AGREEMENT_PX = 3.0
    SMOOTH_MAX_PX = 3.0
    PRINT_AGREEMENT_FRACTION = 0.06
    PRINT_MOTION_FRACTION = 0.35
    PRINT_SMOOTH_WEIGHT = 0.70

    # Verified print-lock acceptance.
    LOCK_INK = 0.74
    LOCK_LETTERS = 0.54
    LOCK_ECC = 0.76
    LOCK_EDGE_COVERAGE = 0.72
    CONFIRM_MIN_PX = 2.0
    CONFIRM_FRACTION = 0.035


class _ArtworkGate:
    # Opacity, aspect/resolution ratios and a texture-size cap in pixels.
    MIN_ALPHA = 0.95
    ASPECT_RANGE = (0.38, 2.65)
    MIN_SCALE = 0.12
    MAX_ZOOM = 8.0
    MAX_TEXTURE_SIDE = 2048


_SURFACE_EXTEND_MAX = 48
_SURFACE_BRIDGE_MAX = 60
_PRINT_LOCK_SLACK = 0.06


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
    print_lock: bool = False
    print_levels: tuple = ()
    artwork_corners: Optional[np.ndarray] = None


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
            if (
                area < max(_CropGate.MIN_AREA_PX, gray.size * min_fraction)
                or area > gray.size * _CropGate.MAX_FRACTION
            ):
                continue
            quad = cv2.approxPolyDP(curve, 0.018 * cv2.arcLength(curve, True), True)
            if len(quad) != 4 or not cv2.isContourConvex(quad):
                continue
            x, y, width, height = cv2.boundingRect(quad)
            if min(width, height) < _MIN_SIDE or x < 0 or y < 0 or x + width > w or y + height > h:
                continue
            rw, rh = cv2.minAreaRect(quad)[1]
            if (
                area < _CropGate.RECTANGULARITY * rw * rh
                or max(rw, rh) > _CropGate.MAX_ASPECT * min(rw, rh)
            ):
                continue
            poly = quad.reshape(4, 2)
            mask = np.zeros((height, width), np.uint8)
            cv2.fillConvexPoly(mask, poly - (x, y), 255)
            inset = max(3, min(width, height) // 20)
            inner = cv2.erode(mask, np.ones((2 * inset + 1,) * 2, np.uint8),
                              borderType=cv2.BORDER_CONSTANT, borderValue=0)
            ink = cv2.bitwise_and(edges[y:y + height, x:x + width], inner)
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
        return rgb, alpha, "alpha", False, (0, 0)
    gray, scale = _gray(rgb, _REFERENCE_SIDE)
    panel = _print_panel(gray)
    if panel is None:
        gray, scale = _gray(rgb, _CropGate.LARGE_SIDE)
        panel = _print_panel(gray, _CropGate.SMALL_FRACTION)
        if panel is None:
            return None
    if cv2.contourArea(panel) > gray.size * _CropGate.FULL_PANEL_FRACTION:
        return rgb, alpha, "full panel", False, (0, 0)
    original = _project(panel, np.linalg.inv(scale))
    if original is None:
        return None
    corners = np.rint(original).astype(np.int32)
    x, y, width, height = cv2.boundingRect(corners)
    if x < 0 or y < 0 or x + width > w or y + height > h:
        return None
    small = width * height < _CropGate.CONTEXT_FRACTION * w * h and alpha is None
    x0, y0, x1, y1 = x, y, x + width, y + height
    if small:
        px = max(8, round(width * 0.16))
        py = max(8, round(height * 0.70))
        x0, y0 = max(0, x - px), max(0, y - py)
        x1, y1 = min(w, x1 + px), min(h, y1 + py)
    mask = np.zeros((y1 - y0, x1 - x0), np.float32)
    cv2.fillConvexPoly(mask, corners - (x0, y0), 1)
    box = np.s_[y0:y1, x0:x1]
    if alpha is not None:
        mask *= alpha[box]
    location = f"{width}x{height} at ({x}, {y})"
    if small:
        location += " + tracking context"
    return rgb[box], mask, location, small, (x0, y0)


def _prepare_reference(image, auto=False, regions=None, full_surface=False):
    rgb, alpha = _pixels(image)
    if rgb is None:
        return None, None, None
    context = False
    crop_origin = (0, 0)
    original_rgb = rgb
    if auto:
        crop = _automatic_crop(rgb, alpha)
        if full_surface and alpha is None:
            gray, scale = _gray(rgb, _REFERENCE_SIDE)
            panel = _print_panel(gray)
            if panel is not None:
                candidates = _panel_candidates(gray, _area(panel))
                enclosing = [
                    q for q in candidates
                    if _area(q) > 1.15 * _area(panel)
                    and cv2.intersectConvexConvex(q, panel.astype(np.float32))[0] >= 0.97 * _area(panel)
                    and _area(q) <= 5 * _area(panel)
                ]
                if enclosing:
                    q = max(enclosing, key=_area)
                    q = _project(q, np.linalg.inv(scale))
                    x, y, w, h = cv2.boundingRect(np.rint(q).astype(np.int32))
                    if x >= 0 and y >= 0 and x + w <= rgb.shape[1] and y + h <= rgb.shape[0]:
                        mask = np.zeros((h, w), np.float32)
                        cv2.fillConvexPoly(mask, np.rint(q - [x, y]).astype(np.int32), 1)
                        crop = rgb[y:y + h, x:x + w], mask, f"full surface {w}x{h} at ({x}, {y})", False, (x, y)
        if crop is None:
            return None, None, -1
        rgb, alpha, location, context, crop_origin = crop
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
            panel = _panel_reference(gray, alpha)
            if panel is None:
                panel = _panel_reference(gray, np.ones(rgb.shape[:2], dtype=np.float32))
            ref = Reference(rgb * alpha[..., None], alpha, gray, mask, inset, peak, scale, features, panel)
            if full_surface and panel is not None:
                full_gray, full_scale = _gray(original_rgb, _REFERENCE_SIDE)
                if not context:
                    origin = np.float32(crop_origin)
                    local_to_full = full_scale @ np.array(((1, 0, origin[0]), (0, 1, origin[1]), (0, 0, 1))) @ np.linalg.inv(scale)
                    inner = _project(panel.corners, local_to_full)
                    if inner is not None:
                        area = _area(inner)
                        candidates = _panel_candidates(full_gray, area, frame_area=full_gray.size * 2)
                        enclosing = [
                            q for q in candidates
                            if area * 1.08 < _area(q) <= area * 6
                            and cv2.intersectConvexConvex(q, inner)[0] >= 0.97 * area
                        ]
                        if enclosing:
                            outer = max(enclosing, key=_area)
                            ref = ref._replace(artwork_corners=_project(outer, np.linalg.inv(local_to_full)))
            if regions is not None:
                regions.append(location)
            return ref, detector, norm
    return None, None, 0


def _plausible_footprint(quad, frame_shape):
    area = float(cv2.contourArea(quad, oriented=True))
    height, width = frame_shape
    if (
        area < _HomographyGate.MIN_AREA_PX
        or area > height * width * _HomographyGate.MAX_FRAME_AREA
        or not cv2.isContourConvex(quad)
    ):
        return False
    edges = np.roll(quad, -1, axis=0) - quad
    lengths = np.linalg.norm(edges, axis=1)
    if (
        lengths.min() < _HomographyGate.MIN_EDGE_PX
        or lengths.max() / lengths.min() > _HomographyGate.MAX_EDGE_RATIO
    ):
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
    q = cv2.approxPolyDP(curve, 0.02 * cv2.arcLength(curve, True), True)
    if len(q) != 4 or not cv2.isContourConvex(q):
        return None
    _, _, width, height = cv2.boundingRect(q)
    margin = max(4, round(min(width, height) * 0.09))
    interior = cv2.erode(mask.astype(np.uint8), np.ones((2 * margin + 1,) * 2, np.uint8)) > 0
    x, y, w, h = cv2.boundingRect(interior.astype(np.uint8))
    if min(w, h) < 20:
        return None
    crop = np.s_[y:y + h, x:x + w]
    ink = _ink(gray[crop])
    if ink.std() < 0.012:
        return None
    context = cv2.dilate(mask.astype(np.uint8), np.ones((9, 9), np.uint8)) == 0
    return PanelReference(_ordered_panel(q), crop, ink, mask & ~interior, context)


def _panel_candidates(gray, area, frame_area=None):
    frame_area = gray.size if frame_area is None else frame_area
    gray = cv2.GaussianBlur(gray, (3, 3), 0.6)
    edges = cv2.Canny(gray, 35, 90)
    layers = (edges, cv2.Canny(gray, 65, 150),
              cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY, 31, 5),
              cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)))
    panels = []
    for layer in layers:
        contours, _ = cv2.findContours(layer, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            size = cv2.contourArea(contour)
            min_area = max(_PanelGate.MIN_AREA_PX, area * _PanelGate.REFERENCE_AREA_RANGE[0])
            max_area = min(frame_area * _PanelGate.MAX_FRAME_AREA, area * _PanelGate.REFERENCE_AREA_RANGE[1])
            if not min_area <= size <= max_area:
                continue
            q = cv2.approxPolyDP(contour, 0.022 * cv2.arcLength(contour, True), True)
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
            if not any(np.linalg.norm(q - other, axis=1).max() < _PanelGate.DUPLICATE_CORNER_PX for other in panels):
                panels.append(q)
    return panels if len(panels) <= _PANEL_MAX_CANDIDATES else []


def _correlation(a, b):
    if a.size == 0 or a.shape != b.shape:
        return 0.0
    a, b = a - a.mean(), b - b.mean()
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.sum(a * b) / norm) if norm > _EPS else 0.0


def _panel_ink_score(ref, gray, q):
    panel = ref.panel
    matrix = cv2.getPerspectiveTransform(panel.corners, q.astype(np.float32))
    rectified = cv2.warpPerspective(gray, matrix, ref.gray.shape[::-1],
                                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    observed = _ink(rectified[panel.crop])
    letters = _correlation(panel.ink - panel.ink.mean(1, keepdims=True),
                           observed - observed.mean(1, keepdims=True))
    return _correlation(panel.ink, observed), letters


def _panel_edge_support(gray, quad):
    width, height, pad = 96, 68, 8
    corners = np.float32(((pad, pad), (pad + width - 1, pad),
                          (pad + width - 1, pad + height - 1), (pad, pad + height - 1)))
    tile = cv2.warpPerspective(gray, cv2.getPerspectiveTransform(quad, corners),
                               (width + 2 * pad, height + 2 * pad),
                               flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    horizontal = slice(pad + 8, pad + width - 8)
    vertical = slice(pad + 8, pad + height - 8)
    strips = (tile[pad - 5:pad + 6, horizontal], tile[pad + height - 6:pad + height + 5, horizontal],
              tile[vertical, pad - 5:pad + 6].T, tile[vertical, pad + width - 6:pad + width + 5].T)
    coverage = [float(np.mean(np.max(np.abs(np.diff(strip, axis=0)), axis=0) > 12))
                for strip in strips]
    if min(coverage) < _PanelGate.LOCK_EDGE_COVERAGE:
        return 0.0
    paper = tile[vertical, horizontal]
    lo, hi = np.percentile(paper, (15, 80))
    if hi - lo < 10:
        return 0.0
    return float(np.mean(coverage))


def _panel_alignment(ref, gray, q, threshold):
    panel = ref.panel
    matrix = cv2.getPerspectiveTransform(panel.corners, q)
    quad = _project(_corners(ref.gray.shape), matrix)
    if quad is None or not _plausible_footprint(quad, gray.shape):
        return None
    rectified = cv2.warpPerspective(gray, matrix, ref.gray.shape[::-1],
                                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    observed = _ink(rectified[panel.crop])
    if (
        observed.std() < _PanelGate.MIN_INK_STD
        or _correlation(panel.ink, observed) < _PanelGate.INITIAL_CORRELATION
    ):
        return None
    options = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-5)
    try:
        cc, affine = cv2.findTransformECC(panel.ink, observed, np.eye(2, 3, dtype=np.float32),
                                          cv2.MOTION_AFFINE, options, None, 3)
    except cv2.error:
        return None
    if not np.isfinite(affine).all() or not np.isfinite(cc):
        return None
    stretch = np.linalg.svd(affine[:, :2], compute_uv=False)
    h, w = observed.shape
    if (
        stretch.min() < _PanelGate.AFFINE_STRETCH[0]
        or stretch.max() > _PanelGate.AFFINE_STRETCH[1]
        or np.linalg.det(affine[:, :2]) <= 0
    ):
        return None
    adjusted = cv2.transform(_corners(observed.shape)[None], affine)[0]
    if np.linalg.norm(adjusted - _corners(observed.shape), axis=1).max() > max(5, _PanelGate.AFFINE_CORNER_FRACTION * min(h, w)):
        return None
    aligned = cv2.warpAffine(observed, affine, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    score = _correlation(panel.ink, aligned)
    letters = _correlation(panel.ink - panel.ink.mean(1, keepdims=True),
                           aligned - aligned.mean(1, keepdims=True))
    a = cv2.GaussianBlur(ref.gray, (5, 5), 1.1).astype(np.float32)
    b = cv2.GaussianBlur(rectified, (5, 5), 1.1).astype(np.float32)
    context = _correlation(a[panel.context], b[panel.context])
    border = _correlation(a[panel.border], b[panel.border])
    strong_match = (
        score >= _PanelGate.STRONG_INK
        and letters >= _PanelGate.STRONG_LETTERS
        and cc >= _PanelGate.STRONG_ECC
    )
    contextual_match = (
        score >= _PanelGate.CONTEXT_INK
        and letters >= _PanelGate.CONTEXT_LETTERS
        and context >= _PanelGate.CONTEXT_SCORE
        and border >= _PanelGate.BORDER_SCORE
    )
    edge_support = 0.0
    if not (strong_match or contextual_match) and ref.print_lock:
        if (
            score >= _PanelGate.LOCK_INK
            and letters >= _PanelGate.LOCK_LETTERS
            and cc >= _PanelGate.LOCK_ECC
        ):
            edge_support = _panel_edge_support(gray, q)
    if not (strong_match or contextual_match or edge_support):
        return None
    confidence = min(0.99, 0.45 + 0.55 * score)
    if edge_support:
        confidence = min(0.96, 0.35 + 0.35 * score + 0.30 * edge_support)
    if confidence < threshold:
        return None
    adjustment = np.eye(3)
    adjustment[:2] = affine
    x, y = panel.crop[1].start, panel.crop[0].start
    origin = np.array(((1, 0, x), (0, 1, y), (0, 0, 1)), dtype=np.float64)
    adjustment = origin @ adjustment @ np.linalg.inv(origin)
    return Pose(matrix, quad, panel.corners, q, confidence,
                _area(panel.corners) / ref.gray.size, panel_adjustment=adjustment)


def _artwork_expansion_matrix(corners, artwork_scale=_DEFAULT_ARTWORK_SCALE):
    if artwork_scale == 1.0 and _ARTWORK_OVERSCAN_SHIFT_Y == 0.0:
        return np.eye(3, dtype=np.float64)
    q = np.asarray(corners, dtype=np.float64).reshape(4, 2)
    center = q.mean(axis=0)
    horizontal = ((q[1] - q[0]) + (q[2] - q[3])) * 0.5
    vertical = ((q[3] - q[0]) + (q[2] - q[1])) * 0.5
    hn, vn = float(np.linalg.norm(horizontal)), float(np.linalg.norm(vertical))
    if min(hn, vn) < _EPS:
        return np.eye(3, dtype=np.float64)
    u, v = horizontal / hn, vertical / vn
    basis = np.column_stack((u, v))
    try:
        linear = basis @ np.diag((artwork_scale, artwork_scale)) @ np.linalg.inv(basis)
    except np.linalg.LinAlgError:
        return np.eye(3, dtype=np.float64)
    shift = v * (vn * _ARTWORK_OVERSCAN_SHIFT_Y)
    translation = center + shift - linear @ center
    matrix = np.eye(3, dtype=np.float64)
    matrix[:2, :2] = linear
    matrix[:2, 2] = translation
    return matrix


def _artwork_expanded_corners(
    corners: np.ndarray, artwork_scale: float = _DEFAULT_ARTWORK_SCALE,
) -> Optional[np.ndarray]:
    return _project(corners, _artwork_expansion_matrix(corners, artwork_scale))


def _detail_texture(
    ref: Reference, image: torch.Tensor, artwork_scale: float = _DEFAULT_ARTWORK_SCALE,
) -> tuple[Optional[Reference], str]:
    if ref.panel is None:
        panel = _panel_reference(ref.gray, np.ones(ref.gray.shape, dtype=np.float32))
        if panel is None:
            return None, "detail reference needs a textured cropped label or a detected panel"
        ref = ref._replace(panel=panel)
    rgb, alpha = _pixels(image)
    if rgb is None or (alpha is not None and alpha.min() < _ArtworkGate.MIN_ALPHA):
        return None, "detail reference must be opaque RGB artwork"

    h, w = rgb.shape[:2]
    corners = np.asarray(ref.artwork_corners if ref.artwork_corners is not None else ref.panel.corners, dtype=np.float32)
    if corners.shape != (4, 2) or not np.isfinite(corners).all():
        return None, "invalid label panel geometry"
    if not cv2.isContourConvex(corners) or abs(cv2.contourArea(corners)) < 64:
        return None, "invalid or degenerate label panel"

    sides = np.linalg.norm(corners - np.roll(corners, -1, axis=0), axis=1)
    if np.min(sides) < 8:
        return None, "label panel is too small"
    target_aspect = float((sides[0] + sides[2]) / max(sides[1] + sides[3], _EPS))
    aspect_ratio = (w / max(h, 1)) / max(target_aspect, _EPS)
    if not _ArtworkGate.ASPECT_RANGE[0] <= aspect_ratio <= _ArtworkGate.ASPECT_RANGE[1]:
        return None, "detail reference aspect ratio mismatch"
    if min(w / max(sides[0], sides[2]), h / max(sides[1], sides[3])) < _ArtworkGate.MIN_SCALE:
        return None, "detail reference has insufficient resolution"

    overscan = _artwork_expansion_matrix(corners, artwork_scale)
    expanded_corners = _project(corners, overscan)
    if expanded_corners is None:
        return None, "detail artwork overscan geometry is degenerate"
    mapping = cv2.getPerspectiveTransform(_corners((h, w)), expanded_corners)
    if not np.isfinite(mapping).all() or abs(np.linalg.det(mapping)) < _EPS:
        return None, "detail artwork panel transform is degenerate"

    gh, gw = ref.gray.shape
    all_pts = np.vstack((_corners((gh, gw)), expanded_corners))
    bx0 = min(0.0, float(all_pts[:, 0].min()) - 2.0)
    by0 = min(0.0, float(all_pts[:, 1].min()) - 2.0)
    bx1 = max(float(gw), float(all_pts[:, 0].max()) + 2.0)
    by1 = max(float(gh), float(all_pts[:, 1].max()) + 2.0)
    bw, bh = bx1 - bx0, by1 - by0
    zoom = min(_ArtworkGate.MAX_ZOOM,
               _ArtworkGate.MAX_TEXTURE_SIDE / max(bh, bw),
               max(w / max(sides[0], sides[2]), h / max(sides[1], sides[3])))
    zoom = max(1.0, float(zoom))
    tw, th = max(1, round(bw * zoom)), max(1, round(bh * zoom))
    sx, sy = bw / tw, bh / th
    scale = np.array(
        ((sx, 0.0, bx0 + (sx - 1.0) * 0.5),
         (0.0, sy, by0 + (sy - 1.0) * 0.5),
         (0.0, 0.0, 1.0)),
        dtype=np.float64,
    )
    to_texture = np.linalg.inv(scale)
    texture = cv2.warpPerspective(
        rgb, to_texture @ mapping, (tw, th),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    opacity = cv2.warpPerspective(
        np.ones((h, w), np.float32), to_texture @ mapping, (tw, th),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    if not np.isfinite(texture).all() or not np.isfinite(opacity).all():
        return None, "detail artwork projection is not finite"
    if float(np.mean(opacity > 0.5)) < 0.01:
        return None, "detail artwork has no usable opaque area"

    return (
        ref._replace(premultiplied=texture * opacity[..., None],
                     alpha=opacity, scale=scale, detail=True),
        "detail artwork accepted (outer face)" if ref.artwork_corners is not None else "detail artwork accepted (panel only; outer face not detected)",
    )


def _print_pyramid(ref: Reference) -> Reference:
    alpha = ref.alpha
    valid = alpha >= 0.95
    if not valid.any():
        return ref
    base = ref._replace(print_lock=True)
    levels = [base]
    h, w = alpha.shape
    level = base
    while min(level.alpha.shape) >= 24:
        old_h, old_w = level.alpha.shape
        width, height = max(1, old_w // 2), max(1, old_h // 2)
        premultiplied = cv2.resize(level.premultiplied, (width, height), interpolation=cv2.INTER_AREA)
        opacity = cv2.resize(level.alpha, (width, height), interpolation=cv2.INTER_AREA)
        sx, sy = w / width, h / height
        mapping = np.array(((sx, 0, (sx - 1) * 0.5), (0, sy, (sy - 1) * 0.5), (0, 0, 1)), np.float64)
        level = base._replace(premultiplied=premultiplied, alpha=opacity,
                              scale=base.scale @ mapping)
        levels.append(level)
    return base._replace(print_levels=tuple(levels))


def _panel_points(gray, quad):
    x, y, w, h = cv2.boundingRect(quad)
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(gray.shape[1], x + w), min(gray.shape[0], y + h)
    if min(x1 - x0, y1 - y0) < 12:
        return None
    local = np.zeros((y1 - y0, x1 - x0), np.uint8)
    offset = np.float32([x0, y0])
    cv2.fillConvexPoly(local, np.rint(quad - offset).astype(np.int32), 255)
    points = cv2.goodFeaturesToTrack(gray[y0:y1, x0:x1], 96, 0.012, 3, mask=local)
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
        if (
            overlap < _PanelGate.MATCH_OVERLAP * min(_area(a), _area(b))
            and pose.confidence >= best.confidence - _PanelGate.AMBIGUITY_MARGIN
        ):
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
                   criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 24, 0.01))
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
    if (
        keep.sum() < _PanelGate.ROI_MIN_POINTS
        or keep.mean() < _PanelGate.ROI_INLIERS
        or _area(src[keep]) < _PanelGate.ROI_POINT_COVERAGE * _area(previous.frame_points)
    ):
        return None
    q = _project(previous.frame_points, matrix)
    if q is None or not _plausible_footprint(q, gray.shape):
        return None
    if not _PanelGate.ROI_AREA_CHANGE[0] <= _area(q) / _area(previous.frame_points) <= _PanelGate.ROI_AREA_CHANGE[1]:
        return None
    return q


def _ecc_quad(ref, pose):
    if pose is None or pose.panel_adjustment is None:
        return None
    return _project(ref.panel.corners, pose.matrix if ref.print_lock else pose.matrix @ pose.panel_adjustment)


def _quads_agree(first, second):
    tolerance = max(_PanelGate.CONFIRM_MIN_PX, _PanelGate.CONFIRM_FRACTION * math.sqrt(_area(second)))
    return float(np.linalg.norm(first - second, axis=1).max()) <= tolerance


def _panel_flow(ref, track, gray, threshold):
    """Track the panel with LK and verify it with ECC."""
    if track.gray.shape != gray.shape:
        return None
    previous = track.pose.frame_points
    roi = _panel_roi(previous, gray.shape)
    predicted = None
    if track.flow_age < _PANEL_LOCAL_AGE:
        predicted = _panel_prediction(track, gray, roi)

    if predicted is not None:
        check, _ = _find_panel(ref, gray, threshold, roi, predicted)
        refined = _ecc_quad(ref, check)
        if refined is not None and _quads_agree(refined, predicted):
            quad, confidence, age = refined, min(check.confidence, track.pose.confidence), 0
        else:
            quad, confidence, age = predicted, track.pose.confidence - 0.002, track.flow_age + 1
    else:
        check, _ = _find_panel(ref, gray, threshold, roi, previous)
        quad = _ecc_quad(ref, check)
        if quad is None:
            return None
        confidence, age = check.confidence, 0

    if confidence < threshold:
        return None

    matrix = cv2.getPerspectiveTransform(ref.panel.corners, quad)
    if matrix is None or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) <= _EPS:
        return None
    footprint = _project(_corners(ref.gray.shape), matrix)
    if footprint is None or not _plausible_footprint(footprint, gray.shape):
        return None

    new_points = _panel_points(gray, quad)
    if new_points is None or len(new_points) < _PanelGate.ROI_MIN_POINTS:
        return None

    return Track(gray, Pose(matrix, footprint, ref.panel.corners, quad,
                            confidence, _area(ref.panel.corners) / ref.gray.size,
                            panel_adjustment=np.eye(3), audit_points=new_points),
                 age)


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
    h, w = ref.gray.shape
    ones = np.full(gray.shape, 255, dtype=np.uint8)
    in_frame = cv2.warpPerspective(ones, pose.matrix, (w, h),
                                   flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
    visible &= in_frame
    if np.count_nonzero(visible) < _FlowGate.SUPPORT_PIXELS:
        return None
    aligned = cv2.warpPerspective(gray, pose.matrix, (w, h),
                                  flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    a = cv2.GaussianBlur(ref.gray, (5, 5), 1.2)[visible].astype(np.float32)
    b = cv2.GaussianBlur(aligned, (5, 5), 1.2)[visible].astype(np.float32)
    a -= a.mean()
    b -= b.mean()
    norm = float(np.linalg.norm(a) * np.linalg.norm(b))
    if (
        norm < _FlowGate.MIN_TEXTURE_VARIANCE * a.size
        or float(a @ b) < _FlowGate.MIN_CORRELATION * norm
    ):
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
    allow_feature_fallback = feature_keyframe or any(view.ref.print_lock for view in views)
    if panel_first:
        best, reason = _match_panels(views, gray, order, threshold, diagnostics)
        if best is not None:
            return best[0], Track(gray, best[1]), reason
        if reason != "no match" or not allow_feature_fallback:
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


def _edit_mask(ref: Reference, pose: Pose, mode: str) -> Optional[np.ndarray]:
    if getattr(pose, "panel_adjustment", None) is not None or (ref.print_lock and ref.detail):
        if mode == "Asset Surface":
            return None
        mask = cv2.resize(ref.alpha, ref.gray.shape[::-1], interpolation=cv2.INTER_AREA) >= _PanelGate.EDIT_ALPHA
        distance = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_5)
        inset = 0.0 if ref.print_lock else 2.0
        return np.clip((distance - inset) / (1.0 if ref.print_lock else 2.0), 0.0, 1.0)
    if (
        mode == "Asset Surface"
        or (mode in ("Auto", "Validate Only") and pose.coverage >= _AUTO_COVERAGE)
    ):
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
    if ref.alpha is not None and float(ref.alpha.min()) < 0.5:
        alpha_mask = (cv2.resize(ref.alpha, (w, h), interpolation=cv2.INTER_AREA) >= _PanelGate.EDIT_ALPHA).astype(np.uint8) * 255
        mask = cv2.bitwise_and(mask, alpha_mask)
    feather = max(1.5, min(4.0, min(h, w) * 0.015))
    padded = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    distance = cv2.distanceTransform(padded, cv2.DIST_L2, cv2.DIST_MASK_3)[1:-1, 1:-1]
    margin = max(1.5, min(3.5, min(h, w) * 0.010))
    return np.clip((distance - margin) / feather, 0.0, 1.0).astype(np.float32)


def _stabilize(ref, previous, stable, track):
    pose = track.pose
    if (
        previous is None
        or stable is None
        or pose.panel_adjustment is not None
        or previous.pose.panel_adjustment is not None
    ):
        return pose

    quad_pts = stable.quad
    x, y, w, h = cv2.boundingRect(np.rint(quad_pts).astype(np.int32))
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(previous.gray.shape[1], x + w), min(previous.gray.shape[0], y + h)
    dense = None
    if min(x1 - x0, y1 - y0) >= 12:
        mask = np.zeros((y1 - y0, x1 - x0), np.uint8)
        offset = np.float32([x0, y0])
        cv2.fillConvexPoly(mask, np.rint(quad_pts - offset).astype(np.int32), 255)
        corners = cv2.goodFeaturesToTrack(previous.gray[y0:y1, x0:x1], 160, 0.01, 5, mask=mask)
        if corners is not None:
            dense = corners.reshape(-1, 2) + offset

    sparse = np.ascontiguousarray(
        previous.pose.frame_points[::max(1, len(previous.pose.frame_points) // 180)],
        dtype=np.float32,
    ).reshape(-1, 2)
    points = sparse if dense is None else np.vstack((dense, sparse))
    points = np.ascontiguousarray(points, dtype=np.float32).reshape(-1, 1, 2)
    if len(points) < _MIN_MATCHES:
        return pose

    lk_opts = dict(winSize=(21, 21), maxLevel=3,
                   criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    moved, ok, error = cv2.calcOpticalFlowPyrLK(previous.gray, track.gray, points, None, **lk_opts)
    if moved is None or ok is None or error is None:
        return pose
    valid = (ok.ravel() > 0) & (error.ravel() < _FlowGate.STABILIZE_LK_ERROR) & np.isfinite(moved.reshape(-1, 2)).all(axis=1)
    if valid.sum() < max(_MIN_MATCHES, len(points) * _FlowGate.STABILIZE_SURVIVING):
        return pose

    src_valid = points[valid]
    dst_valid = np.ascontiguousarray(moved[valid])
    back, back_ok, _ = cv2.calcOpticalFlowPyrLK(track.gray, previous.gray, dst_valid, None, **lk_opts)
    if back is None or back_ok is None:
        return pose
    cycle = np.linalg.norm((back - src_valid).reshape(-1, 2), axis=1)
    keep = (back_ok.ravel() > 0) & np.isfinite(cycle) & (cycle <= _FlowGate.CYCLE_PX)
    if keep.sum() < max(_MIN_MATCHES, len(points) * _FlowGate.STABILIZE_SURVIVING):
        return pose

    src_pts = src_valid.reshape(-1, 2)[keep]
    dst_pts = dst_valid.reshape(-1, 2)[keep]
    motion, inliers = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, _FlowGate.STABILIZE_RANSAC_PX)
    if motion is None or inliers is None or inliers.mean() < _FlowGate.STABILIZE_INLIERS:
        return pose
    inlier_mask = inliers.ravel() > 0
    if (
        int(inlier_mask.sum()) < _MIN_MATCHES
        or _area(src_pts[inlier_mask]) < 0.50 * max(_area(previous.pose.frame_points), _EPS)
    ):
        return pose

    predicted = _project(stable.quad, motion)
    if predicted is None:
        return pose
    delta = np.linalg.norm(predicted - pose.quad, axis=1)
    if delta.max() > _FlowGate.STABILIZE_CORNER_PX:
        return pose

    ref_corners = _corners(ref.gray.shape)
    for weight in (0.92, 0.80, 0.60, 0.40):
        quad = cv2.addWeighted(predicted, weight, pose.quad, 1.0 - weight, 0)
        if not _plausible_footprint(quad, track.gray.shape):
            continue
        matrix = cv2.getPerspectiveTransform(ref_corners, quad)
        check = _project(pose.reference_points, matrix)
        if (
            check is not None
            and np.median(np.linalg.norm(check - pose.frame_points, axis=1)) <= _FlowGate.STABILIZE_MATCH_PX
        ):
            return pose._replace(matrix=matrix, quad=quad)
    return pose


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


def _pose_corners(pose, ref):
    if pose.panel_adjustment is not None and ref.panel is not None:
        if len(pose.reference_points) >= 4:
            return _project(pose.reference_points[:4], pose.matrix @ pose.panel_adjustment)
        return None
    return pose.quad.copy() if pose.quad is not None else None


def _rebuild_pose(pose, ref, corners, ref_corners):
    if pose.panel_adjustment is not None and ref.panel is not None:
        matrix = cv2.getPerspectiveTransform(pose.reference_points[:4].astype(np.float32),
                                             corners.astype(np.float32))
        if matrix is None or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) <= _EPS:
            return None
        quad = _project(ref_corners, matrix)
        if quad is None:
            return None
        return pose._replace(matrix=matrix, quad=quad, frame_points=corners.astype(np.float32),
                             panel_adjustment=np.eye(3), print_matrix=matrix)
    matrix = cv2.getPerspectiveTransform(ref_corners.astype(np.float32), corners.astype(np.float32))
    if matrix is None or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix)) <= _EPS:
        return None
    frame_points = _project(pose.reference_points, matrix)
    if frame_points is None:
        return None
    return pose._replace(matrix=matrix, quad=corners.copy(),
                         frame_points=frame_points.astype(np.float32))


def _smooth_quads(seq, half_window=3, size_range=(0.80, 1.25)):
    n = len(seq)
    if n < 3:
        return seq.copy()
    raw = seq.reshape(n, 8).astype(np.float64)
    smoothed = raw.copy()
    half = min(half_window, n - 1)
    sigma = max(1.5, half * 0.6)

    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        if hi - lo < 3:
            continue
        t = np.arange(lo, hi, dtype=np.float64) - i
        design = np.column_stack((np.ones_like(t), t, t * t))
        values = raw[lo:hi]
        weights = np.exp(-0.5 * (t / sigma) ** 2)
        coef = None
        for _ in range(3):
            root = np.sqrt(weights)
            try:
                coef, _, _, _ = np.linalg.lstsq(design * root[:, None], values * root[:, None], rcond=None)
            except np.linalg.LinAlgError:
                coef = None
                break
            residuals = np.linalg.norm((design @ coef - values).reshape(-1, 4, 2), axis=2).mean(axis=1)
            scale = max(0.5, float(np.median(residuals)))
            weights = np.exp(-0.5 * (t / sigma) ** 2) * np.minimum(1.0, (scale * 2.5) / np.maximum(residuals, 0.01))
        if coef is None:
            continue

        orig_quad = raw[i].reshape(4, 2)
        orig_area = abs(cv2.contourArea(orig_quad.astype(np.float32)))
        if orig_area < _EPS:
            continue
        delta = coef[0].reshape(4, 2) - orig_quad
        limit = max(1.5, 0.08 * np.sqrt(orig_area))
        mag = float(np.linalg.norm(delta, axis=1).max())
        if mag > limit:
            delta *= limit / mag
        candidate = (orig_quad + delta).astype(np.float32)
        if cv2.isContourConvex(candidate):
            new_area = abs(cv2.contourArea(candidate))
            if size_range[0] <= new_area / orig_area <= size_range[1]:
                smoothed[i] = candidate.reshape(8)

    return smoothed.reshape(n, 4, 2).astype(np.float32)


def _smooth_plan(plan, views, half_window=3):
    if len(plan) < 3:
        return
    runs, current = [], []
    for i, obs in enumerate(plan):
        if obs.pose is None:
            if current:
                runs.append(current)
                current = []
            continue
        if current:
            prev = plan[current[-1]]
            a = _pose_corners(prev.pose, views[prev.view].ref)
            b = _pose_corners(obs.pose, views[obs.view].ref)
            if prev.view != obs.view or a is None or b is None:
                runs.append(current)
                current = [i]
                continue
            side = np.linalg.norm(a - np.roll(a, -1, axis=0), axis=1).min()
            if np.linalg.norm(b - a, axis=1).max() > max(25.0, side * 0.8):
                runs.append(current)
                current = [i]
                continue
        current.append(i)
    if current:
        runs.append(current)

    for run in runs:
        if len(run) < 3:
            continue
        ref = views[plan[run[0]].view].ref
        if ref.print_lock and plan[run[0]].pose.panel_adjustment is not None:
            continue
        ref_corners = _corners(ref.gray.shape)
        corners_seq = [_pose_corners(plan[i].pose, views[plan[i].view].ref) for i in run]
        if any(c is None for c in corners_seq):
            continue
        size_range = (0.96, 1.04) if plan[run[0]].pose.panel_adjustment is not None else (0.80, 1.25)
        smoothed = _smooth_quads(np.array(corners_seq, dtype=np.float32), half_window, size_range)
        for idx, corners in zip(run, smoothed):
            pose = _rebuild_pose(plan[idx].pose, ref, corners, ref_corners)
            if pose is not None:
                plan[idx] = plan[idx]._replace(pose=pose)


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
        plan.append(Observation(active, track.pose if track else None, reason))

    if not any(view.ref.print_lock for view in views):
        _smooth_plan(plan, views)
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
                if (
                    qa is None
                    or qb is None
                    or np.linalg.norm(qa - qb, axis=1).max() > _PanelGate.GAP_AGREEMENT_PX
                ):
                    break
                q = cv2.addWeighted(qa, 0.5, qb, 0.5, 0)
                pose = _panel_alignment(ref, gray, q, threshold)
                if pose is None and getattr(ref, "print_lock", False):
                    if _panel_edge_support(gray, q) >= 0.85:
                        matrix = cv2.getPerspectiveTransform(ref.panel.corners, q)
                        quad = _project(_corners(ref.gray.shape), matrix)
                        confidence = min(a.pose.confidence, b.pose.confidence) - 0.01
                        if (quad is not None and _plausible_footprint(quad, gray.shape)
                                and confidence >= max(threshold, 0.90)):
                            pose = Pose(matrix, quad, ref.panel.corners, q, confidence,
                                        _area(ref.panel.corners) / ref.gray.size,
                                        panel_adjustment=np.eye(3))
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


def _optimize_print_trajectory(quads, confidences):
    points = np.asarray(quads, dtype=np.float64)
    n = len(points)
    if n < 3:
        return points.astype(np.float32)

    flat = points.reshape(n, 8)
    conf = np.clip(np.asarray(confidences, dtype=np.float64), 0.05, 1.0)
    base = 0.65 + 0.70 * conf
    d2 = np.zeros((n - 2, n), dtype=np.float64)
    rows = np.arange(n - 2)
    d2[rows, rows] = 1.0
    d2[rows, rows + 1] = -2.0
    d2[rows, rows + 2] = 1.0
    lam = 3.2
    robust = np.ones(n - 2, dtype=np.float64)
    result = flat.copy()
    for _ in range(4):
        penalty = d2.T @ (robust[:, None] * d2)
        matrix = np.diag(base) + lam * penalty
        try:
            result = np.linalg.solve(matrix, base[:, None] * flat)
        except np.linalg.LinAlgError:
            return points.astype(np.float32)
        acceleration = d2 @ result
        magnitude = np.linalg.norm(acceleration, axis=1)
        scale = max(0.75, float(np.median(magnitude)) * 1.8)
        robust = np.minimum(1.0, scale / np.maximum(magnitude, _EPS))

    output = result.reshape(n, 4, 2).astype(np.float32)
    for i in range(n):
        if not cv2.isContourConvex(output[i]):
            output[i] = points[i]
            continue
        old_area = abs(cv2.contourArea(points[i].astype(np.float32)))
        new_area = abs(cv2.contourArea(output[i]))
        if old_area < _EPS or not 0.82 <= new_area / old_area <= 1.22:
            output[i] = points[i]
    return output


def _plan_print_anchors(plan, views):
    run = []

    def flush():
        if not run:
            return
        if len(run) < 3 and len(plan) >= 3:
            run.clear()
            return

        quads, confidences = [], []
        for j, (index, pose, quad, corners) in enumerate(run):
            candidate = quad.copy()
            estimates = []
            for distance in (1, 2):
                if j >= distance and j + distance < len(run):
                    estimates.append((run[j - distance][2] + run[j + distance][2]) * np.float32(0.5))
            if estimates:
                prediction = estimates[0] if len(estimates) == 1 else cv2.addWeighted(estimates[0], 0.75, estimates[1], 0.25, 0)
                side = np.linalg.norm(quad - np.roll(quad, -1, axis=0), axis=1).min()
                tolerance = max(_PanelGate.SMOOTH_MAX_PX, _PanelGate.PRINT_AGREEMENT_FRACTION * side)
                if np.linalg.norm(prediction - candidate, axis=1).max() <= tolerance:
                    candidate = cv2.addWeighted(candidate, 0.65, prediction, 0.35, 0)
            quads.append(candidate)
            confidences.append(pose.confidence)

        optimized = _optimize_print_trajectory(quads, confidences)
        for (index, pose, _quad, corners), quad in zip(run, optimized):
            matrix = cv2.getPerspectiveTransform(corners, quad)
            if np.isfinite(matrix).all() and abs(np.linalg.det(matrix)) > _EPS:
                plan[index] = plan[index]._replace(pose=pose._replace(print_matrix=matrix))
        run.clear()

    for index, observation in enumerate(plan):
        pose = observation.pose
        ref = views[observation.view].ref
        if pose is None or pose.coarse or ref.panel is None:
            flush()
            continue
        if (
            pose.panel_adjustment is None
            and not (ref.print_lock and pose.confidence >= _PanelGate.LOCK_INK)
        ):
            flush()
            continue
        corners = ref.panel.corners
        effective = pose.print_matrix if pose.print_matrix is not None else (pose.matrix if ref.print_lock or pose.panel_adjustment is None else pose.matrix @ pose.panel_adjustment)
        quad = _project(corners, effective)
        if quad is None:
            flush()
            continue
        if run and plan[run[-1][0]].view != observation.view:
            flush()
        run.append((index, pose, quad, corners))
    flush()


class _RimGate:
    # Rim registration uses a rectified tile; WIDTH/PAD/INSIDE/OUTSIDE are pixels.
    WIDTH = 128
    PAD = 18
    INSIDE = 8
    OUTSIDE = 12

    # Temporal gaps/neighbors in frames; cycle and shift in rim-tile pixels.
    MAX_GAP = 12
    MAX_NEIGHBOR = 2
    MIN_CORRELATION = 0.74
    MAX_CYCLE = 1.25
    MAX_SHIFT = 10.0
    ANCHOR_WEIGHT = 0.45
    ITERATIONS = 18


def _rim_layout(corners):
    lengths = np.linalg.norm(corners - np.roll(corners, -1, axis=0), axis=1)
    w = _RimGate.WIDTH
    h = int(np.clip(round(w * (lengths[1] + lengths[3]) / max(1.0, lengths[0] + lengths[2])), 48, 192))
    p = _RimGate.PAD
    quad = np.float32(((p, p), (p + w - 1, p), (p + w - 1, p + h - 1), (p, p + h - 1)))
    shape = (w + 2 * p, h + 2 * p)
    yy, xx = np.ogrid[:shape[1], :shape[0]]
    distance = np.maximum(np.maximum(p - xx, xx - p - w + 1), np.maximum(p - yy, yy - p - h + 1))
    mask = ((distance >= -_RimGate.INSIDE) & (distance <= _RimGate.OUTSIDE)).astype(np.uint8) * 255
    return quad, shape, mask


def _rim_tile(gray, q, layout):
    corners, shape, mask = layout
    matrix = cv2.getPerspectiveTransform(q.astype(np.float32), corners)
    tile = cv2.warpPerspective(gray, matrix, shape, flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE).astype(np.float32) / 255.0
    return cv2.GaussianBlur(tile, (0, 0), 0.7) - cv2.GaussianBlur(tile, (0, 0), 3.0)


def _rim_registration(a, b, layout):
    corners, _, mask = layout
    if min(float(a[mask > 0].std()), float(b[mask > 0].std())) < 0.012:
        return None
    criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 35, 1e-5)
    window = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), 1.0)
    shift, response = cv2.phaseCorrelate(a * window, b * window)
    shift = np.asarray(shift, np.float32)
    if (not np.isfinite(shift).all() or response < 0.20
            or np.linalg.norm(shift) > _RimGate.MAX_SHIFT):
        shift.fill(0)
    for motion in (cv2.MOTION_HOMOGRAPHY, cv2.MOTION_AFFINE):
        initial = np.eye(3, dtype=np.float32) if motion == cv2.MOTION_HOMOGRAPHY else np.eye(2, 3, dtype=np.float32)
        initial[:2, 2] = shift
        reverse = initial.copy()
        reverse[:2, 2] *= -1
        try:
            score, forward = cv2.findTransformECC(a, b, initial, motion, criteria, mask, 3)
            reverse_score, backward = cv2.findTransformECC(b, a, reverse, motion, criteria, mask, 3)
        except cv2.error:
            continue
        confidence = min(score, reverse_score)
        if not np.isfinite(confidence) or confidence < _RimGate.MIN_CORRELATION:
            continue
        if motion == cv2.MOTION_AFFINE:
            forward = np.vstack((forward, [0, 0, 1]))
            backward = np.vstack((backward, [0, 0, 1]))
        q = _project(corners, forward)
        reverse_q = _project(corners, backward)
        if q is None or reverse_q is None:
            continue
        if max(np.linalg.norm(q - corners, axis=1).max(),
               np.linalg.norm(reverse_q - corners, axis=1).max()) > _RimGate.MAX_SHIFT:
            continue
        cycle = _project(q, backward)
        if cycle is None or np.linalg.norm(cycle - corners, axis=1).max() > _RimGate.MAX_CYCLE:
            continue
        if not cv2.isContourConvex(q) or not 0.80 <= _area(q) / _area(corners) <= 1.25:
            continue
        return forward, backward, float(confidence)
    return None


def _rim_gap_pose(ref, gray, q, confidence):
    matrix = cv2.getPerspectiveTransform(ref.panel.corners, q)
    quad = _project(_corners(ref.gray.shape), matrix)
    if quad is None or not _plausible_footprint(quad, gray.shape):
        return None
    if _panel_edge_support(gray, q) < _PanelGate.LOCK_EDGE_COVERAGE:
        return None
    points = _panel_points(gray, q)
    if points is None or len(points) < _PanelGate.ROI_MIN_POINTS:
        return None
    return Pose(matrix, quad, ref.panel.corners, q, confidence,
                _area(ref.panel.corners) / ref.gray.size,
                panel_adjustment=np.eye(3), audit_points=points)


def _recover_rim_gaps(images, views, plan, threshold, diagnostics):
    anchors = [i for i, item in enumerate(plan) if item.pose is not None]
    for left, right in zip(anchors, anchors[1:]):
        count = right - left - 1
        if not 0 < count <= _RimGate.MAX_GAP:
            continue
        a, b = plan[left], plan[right]
        if a.view != b.view or a.pose.panel_adjustment is None or b.pose.panel_adjustment is None:
            continue
        ref = views[a.view].ref
        if not getattr(ref, "print_lock", False) or ref.panel is None:
            continue
        if any(plan[i].reason not in ("no match", "low confidence") for i in range(left + 1, right)):
            continue
        confidence = min(a.pose.confidence, b.pose.confidence) - 0.008
        if confidence < max(threshold - _PRINT_LOCK_SLACK, 0.80):
            continue
        layout = _rim_layout(ref.panel.corners)
        corners = layout[0]
        qa = _ecc_quad(ref, a.pose)
        if qa is None:
            qa = a.pose.frame_points
        qb = _ecc_quad(ref, b.pose)
        if qb is None:
            qb = b.pose.frame_points
        grays, quads, tiles, edges = [], [], [], []
        for index in range(left, right + 1):
            rgb, alpha = _pixels(images[index])
            if rgb is None or (alpha is not None and not alpha.any()):
                break
            gray, _ = _gray(rgb, _TRACK_SIDE)
            if grays and _scene_cut(gray, grays[-1]):
                break
            t = (index - left) / (right - left)
            predicted = cv2.addWeighted(qa, 1 - t, qb, t, 0)
            if not _plausible_footprint(predicted, gray.shape):
                break
            if _panel_edge_support(gray, predicted) < _PanelGate.LOCK_EDGE_COVERAGE:
                break
            tile = _rim_tile(gray, predicted, layout)
            j = len(tiles)
            for k in range(max(0, j - _RimGate.MAX_NEIGHBOR), j):
                reg = _rim_registration(tiles[k], tile, layout)
                if reg is not None:
                    edges.append((k, j, reg[0], reg[1], reg[2] / (j - k)))
            grays.append(gray)
            quads.append(predicted)
            tiles.append(tile)
        if len(tiles) != count + 2:
            continue
        forward = {0}
        backward = {count + 1}
        for i, j, *_ in edges:
            if i in forward:
                forward.add(j)
        for i, j, *_ in reversed(edges):
            if j in backward:
                backward.add(i)
        if len(forward & backward) != len(tiles):
            continue
        corrected, _ = _rim_solve(corners, edges, len(tiles))
        proposals = []
        for j in range(1, count + 1):
            q = _project(corrected[j], cv2.getPerspectiveTransform(corners, quads[j]))
            if q is None:
                break
            pose = _rim_gap_pose(ref, grays[j], q, confidence)
            if pose is None:
                break
            proposals.append((left + j, pose))
        if len(proposals) == count:
            for index, pose in proposals:
                plan[index] = Observation(a.view, pose, "panel gap")
            diagnostics["rim gap recoveries"] += count


def _rim_solve(corners, edges, count):
    current = np.asarray(corners, dtype=np.float32).copy() if np.ndim(corners) == 3 else np.repeat(corners[None], count, axis=0)
    linked = [[] for _ in range(count)]
    for left, right, forward, backward, quality in edges:
        linked[right].append((left, forward, quality))
        linked[left].append((right, backward, quality))
    for _ in range(_RimGate.ITERATIONS):
        updated = current.copy()
        for i, neighbors in enumerate(linked):
            value = (corners[i] if np.ndim(corners) == 3 else corners) * _RimGate.ANCHOR_WEIGHT
            weight = _RimGate.ANCHOR_WEIGHT
            for j, matrix, quality in neighbors:
                predicted = _project(current[j], matrix)
                if predicted is None:
                    continue
                residual = float(np.linalg.norm(predicted - current[i], axis=1).max())
                w = quality * min(1.0, 3.0 / max(residual, 0.01))
                value += predicted * w
                weight += w
            updated[i] = 0.35 * current[i] + 0.65 * (value / weight)
        current = updated
    displacement = current - corners
    distance = np.linalg.norm(displacement, axis=2).max(axis=1)
    current = corners + displacement * np.minimum(1.0, 6.0 / np.maximum(distance, 0.01))[:, None, None]
    return current, linked


def _snap_panel(gray, quad, layout):
    corners, shape, _ = layout
    matrix = cv2.getPerspectiveTransform(quad.astype(np.float32), corners)
    tile = cv2.warpPerspective(gray, matrix, shape, flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)
    tile = cv2.GaussianBlur(tile.astype(np.float32), (3, 3), 0.65)
    lines = []
    for i in range(4):
        a, b = corners[i], corners[(i + 1) % 4]
        tangent = (b - a) / np.linalg.norm(b - a)
        normal = np.array((-tangent[1], tangent[0]), np.float32)
        centers = a + np.linspace(0.15, 0.85, 32, dtype=np.float32)[:, None] * (b - a)
        offsets = np.arange(-3, 4, dtype=np.float32)
        grid = centers[:, None, :] + offsets[None, :, None] * normal
        values = cv2.remap(tile, grid[..., 0], grid[..., 1], cv2.INTER_LINEAR)
        gradient = values[:, 2:] - values[:, :-2]
        score = gradient - 0.7 * np.abs(offsets[1:-1])
        idx = score.argmax(axis=1)
        good = gradient[np.arange(len(idx)), idx] > 12
        shifts = offsets[1:-1][idx]
        if good.sum() < 20:
            return None
        median = np.median(shifts[good])
        good &= np.abs(shifts - median) <= 1.5
        if good.sum() < 18:
            return None
        points = centers[good] + shifts[good, None] * normal
        vx, vy, x, y = cv2.fitLine(points, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append(np.array((-vy, vx, vy * x - vx * y)))
    q = []
    for i in range(4):
        cross = np.cross(lines[i - 1], lines[i])
        if abs(cross[2]) < 1e-5:
            return None
        q.append(cross[:2] / cross[2])
    q = np.asarray(q, np.float32)
    if np.linalg.norm(q - corners, axis=1).max() > 3.5:
        return None
    return _project(q, np.linalg.inv(matrix))


def _rim_run_anchors(
    run: list[int], plan: list[Observation], images, ref: Reference,
) -> tuple[list[Optional[np.ndarray]], list[Optional[np.ndarray]], list[Optional[np.ndarray]]]:
    # Keep the original seed apart from the snapped anchor for the motion solve.
    layout = _rim_layout(ref.panel.corners)
    grays, seeds, anchors = [], [], []
    for index in run:
        rgb, _ = _pixels(images[index])
        if rgb is None:
            grays.append(None)
            seeds.append(None)
            anchors.append(None)
            continue
        gray, _ = _gray(rgb, _TRACK_SIDE)
        grays.append(gray)
        pose = plan[index].pose
        seed = _ecc_quad(ref, pose)
        if seed is None:
            seed = pose.frame_points.astype(np.float32)
        seeds.append(seed)
        anchor = seed
        q = _snap_panel(gray, seed, layout)
        if q is not None and _plausible_footprint(q, gray.shape):
            seed_ink, seed_letters = _panel_ink_score(ref, gray, seed)
            q_ink, q_letters = _panel_ink_score(ref, gray, q)
            if (_area(q) >= _area(seed) * 0.98
                    and q_ink >= max(_PanelGate.LOCK_INK, seed_ink - 0.015)
                    and q_letters >= max(_PanelGate.LOCK_LETTERS, seed_letters - 0.015)):
                anchor = cv2.addWeighted(seed, 0.7, q, 0.3, 0)
        anchors.append(anchor)
    return grays, seeds, anchors


def _rim_run_tracks(
    run: list[int], grays: list[Optional[np.ndarray]], anchors: list[Optional[np.ndarray]],
) -> list[Optional[np.ndarray]]:
    def propagate(order):
        result = [None] * len(run)
        last = None
        for j in order:
            if grays[j] is None:
                continue
            q = None
            if last is not None and result[last] is not None:
                if not _scene_cut(grays[last], grays[j]):
                    q = _track_panel_border(grays[last], grays[j], result[last])
            anchor = anchors[j]
            if q is None:
                q = anchor
            elif anchor is not None:
                side = np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1).min()
                if np.linalg.norm(q - anchor, axis=1).max() <= max(2.0, side * 0.05):
                    q = cv2.addWeighted(q, 0.30, anchor, 0.70, 0)
                else:
                    q = anchor
            result[j] = q
            last = j
        return result

    # Combine the two directions before optimizing neighboring frames.
    forward = propagate(range(len(run)))
    reverse = propagate(reversed(range(len(run))))
    quads = []
    for j in range(len(run)):
        a, b = forward[j], reverse[j]
        q = a if b is None else b if a is None else None
        if a is not None and b is not None:
            side = np.linalg.norm(a - np.roll(a, -1, axis=0), axis=1).min()
            if np.linalg.norm(a - b, axis=1).max() <= max(2.0, side * 0.06):
                q = cv2.addWeighted(a, 0.5, b, 0.5, 0)
            else:
                q = anchors[j]
        quads.append(q)
    return quads


def _optimize_rim_tracks(
    quads: list[Optional[np.ndarray]], grays: list[Optional[np.ndarray]],
    seeds: list[Optional[np.ndarray]], diagnostics,
) -> None:
    # Solve contiguous valid runs; the original seed bounds the correction.
    start = 0
    while start < len(quads):
        if quads[start] is None or grays[start] is None:
            start += 1
            continue
        end = start + 1
        while end < len(quads) and quads[end] is not None and grays[end] is not None:
            end += 1
        bases = np.asarray(quads[start:end], np.float32)
        edges = []
        for i in range(len(bases) - 1):
            for j in range(i + 1, min(i + 3, len(bases))):
                if _scene_cut(grays[start + i], grays[start + j]):
                    continue
                moved = _track_panel_border(grays[start + i], grays[start + j], bases[i])
                back = _track_panel_border(grays[start + j], grays[start + i], bases[j])
                if moved is None or back is None:
                    continue
                f = cv2.getPerspectiveTransform(bases[i], moved)
                r = cv2.getPerspectiveTransform(bases[j], back)
                cycle = _project(moved, r)
                if cycle is None or np.linalg.norm(cycle - bases[i], axis=1).max() > 1.5:
                    continue
                edges.append((i, j, f, r, 1.0 if j - i == 1 else 0.65))
        if edges:
            solved, _ = _rim_solve(bases, edges, len(bases))
            for i, q in enumerate(solved):
                q = q.astype(np.float32)
                seed = seeds[start + i]
                if _plausible_footprint(q, grays[start + i].shape):
                    if seed is not None:
                        side = np.linalg.norm(seed - np.roll(seed, -1, axis=0), axis=1).min()
                        if np.linalg.norm(q - seed, axis=1).max() > max(3.0, side * 0.06):
                            q = seed
                    quads[start + i] = q
            for i, j, f, r, weight in edges:
                before = _project(bases[i], f)
                after = _project(quads[start + i], f)
                if before is not None and after is not None:
                    diagnostics["motion pairs"] += 1
                    diagnostics["motion residual before"] += float(np.linalg.norm(before - bases[j], axis=1).mean())
                    diagnostics["motion residual after"] += float(np.linalg.norm(after - quads[start + j], axis=1).mean())
        start = end


def _lock_rim_run(run: list[int], plan: list[Observation], images, views, diagnostics) -> None:
    """Stabilize panel rims using reference anchors and bidirectional motion."""
    ref = views[plan[run[0]].view].ref
    grays, seeds, anchors = _rim_run_anchors(run, plan, images, ref)
    quads = _rim_run_tracks(run, grays, anchors)
    _optimize_rim_tracks(quads, grays, seeds, diagnostics)

    for j, index in enumerate(run):
        pose = plan[index].pose
        q = quads[j]
        if q is None or grays[j] is None:
            plan[index] = plan[index]._replace(pose=None, reason="surface not verified")
            continue
        matrix = cv2.getPerspectiveTransform(ref.panel.corners, q)
        footprint = _project(_corners(ref.gray.shape), matrix)
        if footprint is None or not _plausible_footprint(footprint, grays[j].shape):
            plan[index] = plan[index]._replace(pose=None, reason="invalid surface")
            continue
        plan[index] = plan[index]._replace(pose=pose._replace(
            matrix=matrix, quad=footprint, reference_points=ref.panel.corners,
            frame_points=q, panel_adjustment=np.eye(3), print_matrix=matrix, coarse=False))
        diagnostics["rim stabilized frames"] += 1


def _track_panel_border(
    previous: np.ndarray, gray: np.ndarray, quad: np.ndarray,
) -> Optional[np.ndarray]:
    mask = np.zeros(previous.shape, np.uint8)
    cv2.fillConvexPoly(mask, np.rint(quad).astype(np.int32), 255)
    side = np.linalg.norm(quad - np.roll(quad, -1, axis=0), axis=1).min()
    inset = max(2, round(side * 0.08))
    inner = cv2.erode(mask, np.ones((2 * inset + 1,) * 2, np.uint8),
                      borderType=cv2.BORDER_CONSTANT, borderValue=0)
    if cv2.countNonZero(inner) < 32:
        inner = mask
    points = cv2.goodFeaturesToTrack(previous, 120, 0.01, 3, mask=inner)
    if points is None or len(points) < 8:
        return None
    options = dict(winSize=(21, 21), maxLevel=3)
    moved, ok, error = cv2.calcOpticalFlowPyrLK(previous, gray, points, None, **options)
    if moved is None or ok is None or error is None:
        return None
    back, reverse, _ = cv2.calcOpticalFlowPyrLK(gray, previous, moved, None, **options)
    if back is None or reverse is None:
        return None
    keep = (ok.ravel() > 0) & (reverse.ravel() > 0) & (error.ravel() < 22)
    keep &= np.linalg.norm((back - points).reshape(-1, 2), axis=1) < 1.0
    if keep.sum() < 8:
        return None
    src, dst = points[keep].reshape(-1, 2), moved[keep].reshape(-1, 2)
    matrix, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 1.25)
    if matrix is None or inliers is None:
        return None
    good = inliers.ravel() > 0
    if good.sum() < 8 or good.mean() < 0.7 or _area(src[good]) < 0.25 * _area(quad):
        return None
    q = _project(quad, matrix)
    if q is None or not _plausible_footprint(q, gray.shape):
        return None
    if not 0.7 <= _area(q) / _area(quad) <= 1.45:
        return None
    return q


def _stabilize_print_rims(images, views, plan, threshold, diagnostics):
    if not any(getattr(view.ref, "print_lock", False) for view in views):
        return
    run = []
    for i, item in enumerate(plan):
        valid = (item.pose is not None and item.pose.panel_adjustment is not None
                 and getattr(views[item.view].ref, "print_lock", False))
        if run and (not valid or item.view != plan[run[-1]].view):
            _lock_rim_run(run, plan, images, views, diagnostics)
            run.clear()
        if valid:
            run.append(i)
    if run:
        _lock_rim_run(run, plan, images, views, diagnostics)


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
            retry = reason in ("geometry rejected", "low confidence", "no match", "surface not verified")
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
                locked = (pose is not None and ref.print_lock and pose.panel_adjustment is not None
                          and pose.print_matrix is not None)
                if reverse is not None and not locked:
                    if pose is None:
                        pose, reverse_age = reverse.pose, reverse.flow_age
                        reason = "backward panel" if pose.panel_adjustment is not None else "backward flow"
                    elif not _same_placement(pose, reverse.pose):
                        pose, reason = None, "conflicting tracks"
                if ref.print_lock and not locked:
                    if (
                        pose is not None
                        and not pose.coarse
                        and pose.confidence >= max(0.5, threshold - _PRINT_LOCK_SLACK)
                    ):
                        if pose.print_matrix is None:
                            pose = pose._replace(print_matrix=pose.matrix)
                    else:
                        pose = None
                        reason = "surface not verified"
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


def recover_surface_runs(images, views, plan, threshold, diagnostics):
    """Bridge gaps where forward and backward panel tracks agree."""
    anchors = [i for i, item in enumerate(plan) if item.pose is not None]
    for left, right in zip(anchors, anchors[1:]):
        if not 1 < right - left <= _SURFACE_BRIDGE_MAX:
            continue
        a, b = plan[left], plan[right]
        if a.view != b.view or any(plan[i].reason not in (
                "no match", "low confidence", "geometry rejected", "surface not verified")
                for i in range(left + 1, right)):
            continue
        ref = views[a.view].ref
        if not ref.print_lock or ref.panel is None:
            continue
        if (
            a.pose.coarse
            or b.pose.coarse
            or min(a.pose.confidence, b.pose.confidence) < threshold - _PRINT_LOCK_SLACK
        ):
            continue
        if a.pose.panel_adjustment is None or b.pose.panel_adjustment is None:
            continue
        try:
            grays = []
            for i in range(left, right + 1):
                rgb, alpha = _pixels(images[i])
                if rgb is None or (alpha is not None and not alpha.any()):
                    break
                gray, _ = _gray(rgb, _TRACK_SIDE)
                if grays and _scene_cut(grays[-1], gray):
                    break
                grays.append(gray)
            if len(grays) != right - left + 1:
                continue

            def propagate(start, order):
                result = {order[0]: start}
                for i, j in zip(order, order[1:]):
                    q = _track_panel_border(grays[i], grays[j], result[i])
                    if q is None:
                        break
                    result[j] = q
                return result

            n = len(grays)
            qa = _project(ref.panel.corners, a.pose.matrix)
            qb = _project(ref.panel.corners, b.pose.matrix)
            if qa is None or qb is None:
                continue
            f = propagate(qa, list(range(n)))
            r = propagate(qb, list(reversed(range(n))))
            for j in range(1, n - 1):
                if j not in f or j not in r:
                    continue
                side = np.linalg.norm(f[j] - np.roll(f[j], -1, axis=0), axis=1).min()
                if np.linalg.norm(f[j] - r[j], axis=1).max() > max(2.0, side * 0.05):
                    continue
                t = j / (n - 1)
                q = cv2.addWeighted(f[j], 1 - t, r[j], t, 0)
                matrix = cv2.getPerspectiveTransform(ref.panel.corners, q)
                footprint = _project(_corners(ref.gray.shape), matrix)
                if footprint is None or not _plausible_footprint(footprint, grays[j].shape):
                    continue
                if _panel_edge_support(grays[j], q) < 0.65:
                    continue
                pose = Pose(matrix, footprint, ref.panel.corners, q,
                            min(a.pose.confidence, b.pose.confidence),
                            _area(ref.panel.corners) / ref.gray.size,
                            panel_adjustment=np.eye(3), print_matrix=matrix)
                plan[left + j] = Observation(a.view, pose, "panel gap")
                diagnostics["panel gap recoveries"] += 1
        except (cv2.error, np.linalg.LinAlgError):
            continue


def extend_surface_tracks(images, views, plan, threshold, diagnostics):
    """Extend verified panel tracks in both directions."""
    for order in (range(len(plan)), range(len(plan) - 1, -1, -1)):
        previous = None
        age = 0
        for i in order:
            item = plan[i]
            if item.pose is not None:
                ref = views[item.view].ref
                if not ref.detail or not ref.print_lock or ref.panel is None:
                    previous = None
                    continue
                rgb, _ = _pixels(images[i])
                if rgb is None:
                    previous = None
                    continue
                gray, _ = _gray(rgb, _TRACK_SIDE)
                matrix = item.pose.print_matrix if item.pose.print_matrix is not None else item.pose.matrix
                q = _project(ref.panel.corners, matrix)
                previous = (item.view, gray, q, item.pose.confidence) if q is not None else None
                age = 0
                continue
            if (
                previous is None
                or age >= _SURFACE_EXTEND_MAX
                or item.reason not in (
                    "surface not verified", "no match", "low confidence", "geometry rejected"
                )
            ):
                previous = None
                continue
            view, old, q, confidence = previous
            if item.view != view:
                previous = None
                continue
            rgb, alpha = _pixels(images[i])
            if rgb is None or (alpha is not None and not alpha.any()):
                previous = None
                continue
            gray, _ = _gray(rgb, _TRACK_SIDE)
            if _scene_cut(old, gray):
                previous = None
                continue
            moved = _track_panel_border(old, gray, q)
            if moved is None:
                previous = None
                continue
            ref = views[view].ref
            matrix = cv2.getPerspectiveTransform(ref.panel.corners, moved)
            footprint = _project(_corners(ref.gray.shape), matrix)
            if footprint is None or not _plausible_footprint(footprint, gray.shape):
                previous = None
                continue
            pose = Pose(matrix, footprint, ref.panel.corners, moved, confidence,
                        _area(ref.panel.corners) / ref.gray.size,
                        panel_adjustment=np.eye(3), print_matrix=matrix)
            plan[i] = Observation(view, pose, "panel gap")
            diagnostics["panel gap recoveries"] += 1
            previous = (view, gray, moved, confidence)
            age += 1


def interpolate_surface_gaps(images, views, plan, diagnostics):
    """Fill verified panel gaps without crossing scene cuts or reference changes."""
    anchors = [i for i, item in enumerate(plan) if item.pose is not None]
    fillable = ("surface not verified", "no match", "low confidence", "geometry rejected")
    for left, right in zip(anchors, anchors[1:]):
        count = right - left - 1
        if not 0 < count <= _INTERPOLATE_MAX_GAP:
            continue
        a, b = plan[left], plan[right]
        if a.view != b.view or any(plan[i].reason not in fillable for i in range(left + 1, right)):
            continue
        ref = views[a.view].ref
        if not getattr(ref, "print_lock", False) or ref.panel is None:
            continue
        if a.pose.panel_adjustment is None or b.pose.panel_adjustment is None:
            continue
        ma = a.pose.print_matrix if a.pose.print_matrix is not None else a.pose.matrix
        mb = b.pose.print_matrix if b.pose.print_matrix is not None else b.pose.matrix
        qa, qb = _project(ref.panel.corners, ma), _project(ref.panel.corners, mb)
        if qa is None or qb is None:
            continue
        try:
            pa, _ = _pixels(images[left])
            pb, _ = _pixels(images[right])
            if pa is None or pb is None:
                continue
            if _scene_cut(_gray(pa, _TRACK_SIDE)[0], _gray(pb, _TRACK_SIDE)[0]):
                continue
            filled = []
            for i in range(left + 1, right):
                t = (i - left) / (right - left)
                q = (qa * (1 - t) + qb * t).astype(np.float32)
                matrix = cv2.getPerspectiveTransform(ref.panel.corners.astype(np.float32), q)
                footprint = _project(_corners(ref.gray.shape), matrix)
                if (
                    footprint is None
                    or not np.isfinite(matrix).all()
                    or abs(np.linalg.det(matrix)) <= _EPS
                ):
                    filled = None
                    break
                conf = min(a.pose.confidence, b.pose.confidence)
                pose = Pose(matrix, footprint, ref.panel.corners, q, conf,
                            _area(ref.panel.corners) / ref.gray.size,
                            panel_adjustment=np.eye(3), print_matrix=matrix)
                filled.append((i, pose))
            if filled:
                for i, pose in filled:
                    plan[i] = Observation(a.view, pose, "panel gap")
                diagnostics["interpolated frames"] += len(filled)
        except (cv2.error, np.linalg.LinAlgError):
            continue


def upgrade_coarse_poses(images, views, plan, threshold, diagnostics):
    """Verify coarse poses using ECC or panel edges."""
    for index, item in enumerate(plan):
        pose = item.pose
        if pose is None or not pose.coarse or pose.panel_adjustment is not None:
            continue
        ref = views[item.view].ref
        if (
            not getattr(ref, "print_lock", False)
            or ref.panel is None
            or pose.confidence < threshold
        ):
            continue
        try:
            rgb, alpha = _pixels(images[index])
            if rgb is None or (alpha is not None and not alpha.any()):
                continue
            gray, _ = _gray(rgb, _TRACK_SIDE)
            q = _project(ref.panel.corners, pose.matrix)
            if q is None:
                continue
            q = q.astype(np.float32)
            upgraded = _panel_alignment(ref, gray, q, threshold)
            if upgraded is not None:
                upgraded = upgraded._replace(confidence=max(upgraded.confidence, min(pose.confidence, 0.96)))
                diagnostics["coarse upgraded (ECC)"] += 1
            elif _panel_edge_support(gray, q) >= _PanelGate.LOCK_EDGE_COVERAGE:
                quad = _project(_corners(ref.gray.shape), pose.matrix)
                if quad is None or not _plausible_footprint(quad, gray.shape):
                    continue
                upgraded = Pose(pose.matrix, quad, ref.panel.corners, q, pose.confidence,
                                _area(ref.panel.corners) / ref.gray.size,
                                panel_adjustment=np.eye(3))
                diagnostics["coarse upgraded (edges)"] += 1
            else:
                diagnostics["coarse not upgraded"] += 1
                plan[index] = item._replace(pose=None, reason="surface not verified")
                continue
            plan[index] = item._replace(pose=upgraded)
        except (cv2.error, np.linalg.LinAlgError):
            continue


# Tracking pipeline entry points and shared projection limits.
DEFAULT_ARTWORK_SCALE = _DEFAULT_ARTWORK_SCALE
MIN_MATCHES = _MIN_MATCHES
PanelGate = _PanelGate
TRACK_SIDE = _TRACK_SIDE
artwork_expanded_corners = _artwork_expanded_corners
detail_texture = _detail_texture
edit_mask = _edit_mask
plan_print_anchors = _plan_print_anchors
prepare_reference = _prepare_reference
print_pyramid = _print_pyramid
recover_panel_gaps = _recover_panel_gaps
recover_rim_gaps = _recover_rim_gaps
stabilize_print_rims = _stabilize_print_rims
