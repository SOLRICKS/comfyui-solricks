import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nodes"))
import VideoTextCore as core
import VideoTextGeometry as geometry
import VideoTextTracking as tracking


@pytest.mark.parametrize('scale, expected', [(1.0, 1.0), (0.5, 1.0), (0.35, 0.0), (0.1, 0.0), (0.425, 0.5)])
def test_visibility(scale, expected):
    corners = core._corners((101, 101))
    ref = SimpleNamespace(panel=SimpleNamespace(corners=corners))
    pose = SimpleNamespace(print_matrix=None, panel_adjustment=None,
                           matrix=np.diag([scale, 1., 1.]))
    assert tracking._view_visibility(pose, ref, 0.35) == pytest.approx(expected, abs=1e-6)
    assert tracking._view_visibility(pose, ref, 0) == 1.0


def test_projection():
    corners = core._corners((11, 21))
    np.testing.assert_allclose(core._project(corners, np.eye(3)), corners)
    assert core._project(corners, np.zeros((3, 3))) is None
    assert core._area(corners) == pytest.approx(200)


@pytest.mark.parametrize('shift, expected', [(0., True), (5., False)])
def test_flow_gate(shift, expected):
    y, x = np.mgrid[:32, :32].astype(np.float32)
    grid = np.stack((x, y), axis=-1)
    back = np.zeros_like(grid)
    forward = np.zeros_like(grid)
    forward[..., 0] = shift
    valid = np.ones((32, 32), dtype=bool)
    assert bool(core._flow_geometry(back, forward, valid, grid)[16, 16]) is expected


@pytest.mark.parametrize('locked, artwork, expected', [(True, True, 0.5), (False, True, 0.125), (True, False, 0.125)])
def test_blend_strength(locked, artwork, expected):
    patch = SimpleNamespace(alpha=np.array([0.5]), mix=1., locked=locked, artwork=artwork)
    np.testing.assert_allclose(core._blend_weight(patch, 0.25), [expected])


def test_node_contract():
    node = tracking.VideoTextTracking
    assert node.INPUT_TYPES()['optional']['artwork_scale'][1]['default'] == 0.95
    assert node.RETURN_TYPES == ('IMAGE',)
    assert node.FUNCTION == 'execute'
    assert geometry._INTERPOLATE_MAX_GAP == 90
    assert tracking._TURN_FADE_WIDTH == 0.15


def test_bypass():
    images = torch.zeros((2, 64, 64, 3))
    result, status = tracking.VideoTextTracking().process(images, images[:1], lock_strength=0)
    assert result is images
    assert 'Bypassed' in status



@pytest.mark.parametrize("scale", [0.9, 0.95, 1.0, 1.3])
def test_artwork_scale_projection(scale):
    corners = np.array([[11, 9], [91, 17], [82, 73], [5, 65]], dtype=np.float32)
    center = corners.mean(axis=0)
    expected = center + (corners - center) * scale
    actual = geometry._artwork_expanded_corners(corners, scale)
    np.testing.assert_allclose(actual, expected, atol=1e-5)
    np.testing.assert_allclose(actual.mean(axis=0), center, atol=1e-5)


def test_artwork_scale_isolated():
    from concurrent.futures import ThreadPoolExecutor

    corners = core._corners((101, 201))
    baseline = geometry._artwork_expanded_corners(corners)
    scales = [0.9, 1.3, 1.0, 0.95] * 8
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda scale: geometry._artwork_expanded_corners(corners, scale), scales))
    center = corners.mean(axis=0)
    for scale, result in zip(scales, results):
        np.testing.assert_allclose(result, center + (corners - center) * scale, atol=1e-5)
    np.testing.assert_array_equal(geometry._artwork_expanded_corners(corners), baseline)


def test_artwork_scale_node_isolation(monkeypatch):
    seen = []

    def capture_views(reference_image, detail_reference, settings, backend, previews):
        seen.append(settings.artwork_scale)
        return tracking.ReferenceSet([], [], [], 0, 1, 1)

    monkeypatch.setattr(tracking, "_prepare_views", capture_views)
    monkeypatch.setattr(tracking, "_device", lambda: None)
    node = tracking.VideoTextTracking()
    images = torch.zeros((1, 64, 64, 3))
    corners = core._corners((101, 201))
    baseline = geometry._artwork_expanded_corners(corners)
    for scale in (1.3, 0.9, 0.95):
        result, _ = node.process(images, images, artwork_scale=scale)
        assert result is images
        np.testing.assert_array_equal(geometry._artwork_expanded_corners(corners), baseline)
    assert seen == [1.3, 0.9, 0.95]
    with pytest.raises(ValueError, match="artwork_scale"):
        node.process(images, images, artwork_scale=1.4)


@pytest.mark.parametrize("context", [False, True])
def test_crop_origin(monkeypatch, context):
    rgb = np.ones((400, 400, 3), dtype=np.float32)
    gray = np.zeros(rgb.shape[:2], dtype=np.uint8)
    corners = np.array([[70, 50], [109, 50], [109, 89], [70, 89]], dtype=np.float32)
    alpha = None if context else np.ones(gray.shape, dtype=np.float32)
    monkeypatch.setattr(geometry, "_gray", lambda *args: (gray, np.eye(3)))
    monkeypatch.setattr(geometry, "_print_panel", lambda *args: corners)
    image, mask, location, small, origin = geometry._automatic_crop(rgb, alpha)
    assert small is context
    assert location.startswith("40x40 at (70, 50)")
    assert origin == ((62, 22) if context else (70, 50))
    x, y = origin
    np.testing.assert_array_equal(image, rgb[y:y + image.shape[0], x:x + image.shape[1]])
    assert mask[50 - y, 70 - x] == 1


def test_reverse_neighbors():
    a = SimpleNamespace(segment=1, evidence="a")
    b = SimpleNamespace(segment=1, evidence="b")
    c = SimpleNamespace(segment=2, evidence="c")
    assert list(tracking._neighbors([c, b, a])) == [
        (c, None, None), (b, "a", None), (a, None, "b"),
    ]
    assert list(tracking._neighbors([b, None, a])) == [
        (b, None, None), (None, None, None), (a, None, None),
    ]


def test_rim_report(monkeypatch):
    monkeypatch.setattr(tracking, "_progress", lambda *_: None)
    settings = tracking.TrackingSettings("Validate Only", 1.0, 0.85, True, True, True, "Auto Label")
    refs = tracking.ReferenceSet([], [], [], 0, 0, 1)
    backend = SimpleNamespace(device=None, fallback=False)
    run = tracking.TrackingRun([None], refs, settings, backend)
    run.stats.tracking["rim stabilized frames"] = 3
    run.stats.tracking["rim gap recoveries"] = 2
    assert "Surface lock: 3 stabilized | Rim gap recoveries: 2" in run.report(0.0)
    assert "Rim registration residual:" not in run.report(0.0)

def _test_label(text="LABEL 01"):
    image = np.full((144, 204, 3), 220, np.uint8)
    cv2.rectangle(image, (2, 2), (201, 141), (25, 25, 25), 2)
    cv2.rectangle(image, (9, 9), (194, 134), (95, 95, 95), 1)
    cv2.putText(image, "SOLRICKS", (15, 55), cv2.FONT_HERSHEY_SIMPLEX, 1.,
                (15, 15, 15), 2, cv2.LINE_AA)
    cv2.putText(image, text, (18, 100), cv2.FONT_HERSHEY_SIMPLEX, .95,
                (30, 30, 30), 2, cv2.LINE_AA)
    cv2.circle(image, (184, 118), 7, (32, 32, 32), 2)
    cv2.line(image, (16, 115), (164, 115), (60, 60, 60), 1)
    return image.astype(np.float32) / 255


def _print_sample():
    image = np.full((96, 160, 3), 214, np.uint8)
    cv2.putText(image, "SOLRICKS", (9, 37), cv2.FONT_HERSHEY_SIMPLEX, .85,
                (25, 25, 25), 2, cv2.LINE_8)
    cv2.putText(image, "LABEL 01", (12, 68), cv2.FONT_HERSHEY_SIMPLEX, .80,
                (36, 36, 36), 2, cv2.LINE_8)
    return image.astype(np.float32) / 255


def test_shared_module_api():
    # Package callers use the shared names without breaking existing scripts.
    for public, private in [
        (core.project, core._project),
        (core.protect_occlusion, core._protect_occlusion),
        (core.reconstruct_print, core._reconstruct_print),
        (core.warp_surface, core._warp_surface),
        (geometry.artwork_expanded_corners, geometry._artwork_expanded_corners),
        (geometry.prepare_reference, geometry._prepare_reference),
        (geometry.plan_print_anchors, geometry._plan_print_anchors),
    ]:
        assert public is private
    assert tracking._project is core.project
    assert geometry._project is core.project


@pytest.mark.parametrize("cutoff", [0., .35, .9])
def test_turn_away_limits(cutoff):
    images = torch.zeros((1, 64, 64, 3))
    result, _ = tracking.VideoTextTracking().process(
        images, images, lock_strength=0., turn_away_cutoff=cutoff,
    )
    assert result is images


@pytest.mark.parametrize("cutoff", [-.01, .91, float("nan"), float("inf")])
def test_turn_away_invalid(cutoff):
    images = torch.zeros((1, 64, 64, 3))
    with pytest.raises(ValueError, match="turn_away_cutoff"):
        tracking.VideoTextTracking().process(
            images, images, lock_strength=0., turn_away_cutoff=cutoff,
        )


@pytest.mark.parametrize("locked, artwork", [(False, False), (False, True), (True, False), (True, True)])
def test_reconstruct_rejects_small_projection(locked, artwork):
    image = np.ones((8, 8, 3), np.float32)
    alpha = np.ones(image.shape[:2], np.float32)
    result, reason = core.reconstruct_print(image, image, alpha, 1., artwork, locked=locked)
    assert result is None
    assert reason == "print projection too small"


@pytest.mark.parametrize("artwork", [False, True])
def test_print_reconstruction_policies(artwork):
    source = _print_sample()
    target = source.copy()
    alpha = np.ones(source.shape[:2], np.float32)
    restored, reason = core.reconstruct_print(source, target, alpha, 1., artwork)
    assert restored is None
    assert reason == "print intact"

    target[13:40, 9:38] = .84
    restored, reason = core.reconstruct_print(source, target, alpha, 1., artwork)
    assert reason is None
    repair, mix = restored
    assert repair.shape == source.shape
    assert 0 < mix.mean() < .5
    assert np.isfinite(repair).all()

    locked, reason = core.reconstruct_print(source, target, alpha, 1., artwork, locked=True)
    assert reason is None
    replacement, opacity = locked
    assert replacement.shape == source.shape and opacity.shape == alpha.shape
    assert np.isfinite(replacement).all()
    assert opacity.mean() > .9
    assert 0 <= opacity.min() <= opacity.max() <= 1


@pytest.mark.parametrize("locked", [False, True])
def test_occlusion_masks_and_rim(locked):
    source = _print_sample()
    alpha = np.ones(source.shape[:2], np.float32)
    np.testing.assert_array_equal(
        core.protect_occlusion(source, source, alpha, locked=locked), alpha,
    )
    target = source.copy()
    target[:40, :18] = (.9, .12, .12)
    protected = core.protect_occlusion(source, target, alpha, locked=locked)
    assert protected is not None
    assert protected.shape == alpha.shape
    assert np.isfinite(protected).all()
    assert protected[:40, :18].mean() < .75
    assert protected[-10:, -10:].mean() > .95
    assert np.all((protected >= 0) & (protected <= alpha))


def test_occlusion_policy_for_appearance_mismatch():
    source = _print_sample()
    alpha = np.ones(source.shape[:2], np.float32)
    target = np.full_like(source, .1)
    assert core.protect_occlusion(source, target, alpha) is None
    np.testing.assert_array_equal(
        core.protect_occlusion(source, target, alpha, locked=True), alpha,
    )


@pytest.mark.parametrize("locked, mode", [(True, "Logo + Text"), (False, "Auto")])
@pytest.mark.parametrize("frame_masked", [False, True])
def test_patch_projection(locked, mode, frame_masked):
    source = _print_sample()
    alpha = np.ones(source.shape[:2], np.float32)
    gray = cv2.cvtColor(np.rint(source * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    corners = core.corners(gray.shape)
    panel = geometry.PanelReference(corners, (slice(None), slice(None)),
                                    np.zeros_like(alpha), np.zeros_like(gray), gray)
    features = core.Features(np.empty((0, 2), np.float32), None)
    reference = geometry.Reference(source, alpha, gray, np.ones_like(gray), False,
                                   1., np.eye(3), features, panel, locked, locked)
    matrix = np.array(((1., 0., 16.), (0., 1., 20.), (0., 0., 1.)))
    projected = core.project(corners, matrix)
    pose = geometry.Pose(matrix, projected, corners, projected, .98, 1.,
                         panel_adjustment=np.eye(3), print_matrix=matrix)
    frame = np.full((160, 220, 3), .84, np.float32)
    frame[20:116, 16:176] = source
    frame[34:60, 62:70] = .84
    frame_alpha = None
    if frame_masked:
        frame_alpha = np.ones(frame.shape[:2], np.float32)
        frame_alpha[:, 70:80] = 0
    patch, reason = tracking._make_patch(
        reference, pose, frame, np.eye(3), mode, True, False, False,
        frame_alpha=frame_alpha,
    )
    assert reason == "surface accepted"
    assert patch is not None and patch.locked is locked
    assert (patch.x, patch.y, patch.alpha.shape) == (14, 18, (100, 164))
    assert patch.rgb.shape[:2] == patch.alpha.shape
    assert np.isfinite(patch.rgb).all()
    assert patch.alpha[20:-20, 10:25].max() > .9
    if frame_masked:
        assert not patch.alpha[:, 70-patch.x:80-patch.x].any()
    if locked:
        assert patch.artwork and patch.reconstruction
        np.testing.assert_array_equal(patch.ink_mix, np.ones_like(patch.alpha))
    else:
        assert not patch.artwork
        assert patch.ink_mix is not None


@pytest.mark.parametrize("protected_fraction", [1., .9, .5, None])
def test_locked_artwork_visibility_fallback(monkeypatch, protected_fraction):
    source = np.full((40, 40, 3), .75, np.float32)
    target = np.zeros_like(source)
    alpha = np.ones(source.shape[:2], np.float32)
    if protected_fraction is None:
        protected = None
    else:
        protected = np.zeros_like(alpha)
        protected[:int(40 * protected_fraction)] = 1.
    monkeypatch.setattr(tracking, "_protect_occlusion", lambda *args, **kwargs: protected)
    patch, reason = tracking._locked_artwork_patch(source, target, alpha, 0, 0, np.eye(3), True)
    assert reason == "surface accepted"
    # Keep the existing full-projection fallback when the mask rejects too much.
    expected = protected if protected_fraction is not None and protected_fraction >= .85 else alpha
    np.testing.assert_array_equal(patch.alpha, expected)


def _moving_sequence(source, rgba, damaged=False):
    frames = []
    for i in range(6):
        label = source.copy()
        if damaged:
            label[26:58, 49:57] = 220 / 255
        matrix = cv2.getRotationMatrix2D((102, 72), i * .7, 1.)
        matrix[:, 2] += [38 + i * 2, 28 + i]
        frame = cv2.warpAffine(label, matrix, (300, 220), flags=cv2.INTER_LINEAR,
                               borderValue=(.3, .3, .3))
        if rgba:
            opacity = np.ones(frame.shape[:2], np.float32)
            opacity[:, :24] = 0.
            frame = np.dstack((frame, opacity))
        frames.append(frame)
    return torch.from_numpy(np.stack(frames))


@pytest.fixture
def cpu_tracking(monkeypatch):
    monkeypatch.setattr(tracking, "_device", lambda: None)
    threads = cv2.getNumThreads()
    try:
        cv2.setNumThreads(1)
        cv2.setRNGSeed(10)
        yield
    finally:
        cv2.setNumThreads(threads)


@pytest.mark.parametrize("rgba", [False, True])
def test_locked_artwork_moving_sequence(cpu_tracking, rgba):
    source, artwork = _test_label(), _test_label("LABEL 02")
    images = _moving_sequence(source, rgba)
    before = images.clone()
    output, status = tracking.VideoTextTracking().process(
        images, torch.from_numpy(source[None]), lock_mode="Logo + Text",
        detail_reference=torch.from_numpy(artwork[None]),
        reference_mode="Cropped", occlusion_protection=False,
    )
    assert output.shape == images.shape and output.dtype == images.dtype
    assert torch.equal(images, before)
    assert torch.isfinite(output).all()
    assert "Reconstructed print: 6 | Detail artwork: 6" in status
    assert "Skipped: 0" in status
    assert all(torch.count_nonzero(output[i] != images[i]) > 0 for i in range(len(images)))
    assert torch.equal(output[:, :10, :, :3], images[:, :10, :, :3])
    if rgba:
        assert torch.equal(output[..., 3], images[..., 3])
        assert torch.equal(output[:, :, :24], images[:, :, :24])


@pytest.mark.parametrize("mode", ["Auto", "Validate Only"])
@pytest.mark.parametrize("rgba", [False, True])
def test_selective_restoration_moving_sequence(cpu_tracking, mode, rgba):
    source = _test_label()
    images = _moving_sequence(source, rgba, damaged=True)
    before = images.clone()
    output, status = tracking.VideoTextTracking().process(
        images, torch.from_numpy(source[None]), lock_mode=mode,
        reference_mode="Cropped", occlusion_protection=False,
    )
    assert output.shape == images.shape and output.dtype == images.dtype
    assert torch.equal(images, before)
    assert torch.isfinite(output).all()
    assert "Tracked: 6" in status
    assert "Detail artwork: 0" in status
    assert torch.equal(output[:, :10, :, :3], images[:, :10, :, :3])
    if mode == "Auto":
        changed = torch.count_nonzero(output[..., :3] != images[..., :3])
        assert 0 < changed < images[..., :3].numel() * .05
    else:
        assert torch.equal(output, images)
        assert "Edited frames: 0" in status
    if rgba:
        assert torch.equal(output[..., 3], images[..., 3])
        assert torch.equal(output[:, :, :24], images[:, :, :24])


@pytest.mark.parametrize("gain, offset, expected_gain, expected_offset", [
    (1.5, 10, 1.5, 10),
    (2.0, 10, 1.8, 22),
    (0.25, 30, 0.5, 15),
    (1.0, 100, 1.0, 45),
    (1.0, -15, 1.0, -15),
])
def test_dis_luma_gain(gain, offset, expected_gain, expected_offset):
    source = np.tile(np.arange(20, 101, 20, dtype=np.uint8), (4, 1))
    target = np.rint(source.astype(np.float32) * gain + offset).astype(np.uint8)
    valid = np.ones(source.shape, dtype=bool)
    expected = np.rint(np.clip(source.astype(np.float32) * expected_gain + expected_offset,
                               0, 255)).astype(np.uint8)
    np.testing.assert_array_equal(core._dis_match_luma(source, target, valid), expected)


@pytest.mark.parametrize("offset, expected_offset", [(12, 12), (60, 45), (-60, -45)])
def test_dis_luma_low_contrast(offset, expected_offset):
    source = np.tile(np.array([96, 100, 104], dtype=np.uint8), (4, 1))
    target = (source.astype(np.int16) + offset).astype(np.uint8)
    valid = np.ones(source.shape, dtype=bool)
    expected = (source.astype(np.int16) + expected_offset).astype(np.uint8)
    np.testing.assert_array_equal(core._dis_match_luma(source, target, valid), expected)


def test_dis_luma_uses_valid_support():
    source = np.array([[20, 40, 60, 80, 100], [250, 250, 250, 250, 250]], dtype=np.uint8)
    target = np.array([[40, 70, 100, 130, 160], [0, 0, 0, 0, 0]], dtype=np.uint8)
    valid = np.zeros(source.shape, dtype=bool)
    valid[0] = True
    before = source.copy()
    result = core._dis_match_luma(source, target, valid)
    np.testing.assert_array_equal(result[0], target[0])
    np.testing.assert_array_equal(result[1], np.full(5, 255, dtype=np.uint8))
    np.testing.assert_array_equal(source, before)
    assert result.dtype == np.uint8


@pytest.mark.parametrize("artwork", [False, True])
def test_locked_print_without_paper_support(monkeypatch, artwork):
    source = _print_sample()
    target = source.copy()
    alpha = np.ones(source.shape[:2], np.float32)
    monkeypatch.setattr(core, "_print_paper", lambda *args: (
        np.zeros_like(source), np.zeros_like(alpha),
    ))
    result, reason = core.reconstruct_print(source, target, alpha, 1., artwork, locked=True)
    if artwork:
        assert reason is None
        np.testing.assert_array_equal(result[0], source)
        assert not np.shares_memory(result[0], source)
        assert result[1][10:-10, 10:-10].min() == 1.
    else:
        assert result is None and reason == "insufficient reference ink"


@pytest.mark.parametrize("opacity, improve", [(1., True), (0.9, True), (1., False), (0.5, True)])
def test_patch_translation_acceptance(monkeypatch, opacity, improve):
    source = np.full((20, 20, 3), .2, np.float32)
    target = np.full_like(source, .8)
    alpha = np.full(source.shape[:2], opacity, np.float32)
    shifted = target.copy() if improve else np.zeros_like(source)
    correction = np.eye(3)
    correction[0, 2] = 2.
    matrix = np.eye(3)
    monkeypatch.setattr(tracking, "_refine_translation", lambda *args: correction)

    def warp(work, original):
        np.testing.assert_array_equal(work, correction)
        np.testing.assert_array_equal(original, correction)
        return shifted, alpha.copy()

    color, coverage, transform = tracking._align_patch_translation(
        source, target, alpha, matrix, matrix, matrix, matrix, warp, True, False,
    )
    accepted = improve and opacity >= core._VALID_ALPHA
    np.testing.assert_array_equal(color, shifted if accepted else source)
    np.testing.assert_array_equal(coverage, alpha)
    np.testing.assert_array_equal(transform, correction if accepted else matrix)


@pytest.mark.parametrize("outcome", ["accepted", "rejected", "opencv error", "single matrix"])
def test_patch_local_registration(monkeypatch, outcome):
    y, x = np.mgrid[:20, :20].astype(np.float32)
    grid = np.stack((x, y), axis=-1)
    source = np.repeat((x / 20)[..., None], 3, axis=2)
    target = source.copy()
    alpha = np.ones(x.shape, np.float32)
    visible = np.ones(x.shape, dtype=bool)
    visible[:, :4] = False
    reliable = np.ones(x.shape, np.uint8)
    reliable[-4:] = 0
    surface = core.SurfaceWarp(grid, grid, reliable)
    points = core.corners(x.shape)
    pose = SimpleNamespace(reference_points=points, frame_points=points, coarse=False)
    ref = SimpleNamespace(panel=None)
    calls = []

    def warp(a, b, opacity, matches, diagnostics):
        calls.append(matches)
        if outcome == "opencv error":
            raise cv2.error("registration failed")
        return surface if outcome == "accepted" else None

    monkeypatch.setattr(tracking, "_surface_warp", warp)
    result, coverage, deformation = tracking._register_patch_surface(
        source, target, alpha, ref, pose, np.eye(3), np.eye(3), np.eye(3),
        outcome == "single matrix", "Auto", visible, None,
    )
    assert len(calls) == (0 if outcome == "single matrix" else 1)
    np.testing.assert_array_equal(result, source)
    if outcome == "accepted":
        assert deformation is surface
        np.testing.assert_array_equal(coverage, alpha * reliable * visible)
    else:
        assert deformation is None
        np.testing.assert_array_equal(coverage, alpha)


def test_rim_lock_keeps_invalid_frame_gap(cpu_tracking):
    from collections import Counter

    image = _test_label()
    gray = cv2.cvtColor(np.rint(image * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    alpha = np.ones(gray.shape, np.float32)
    panel = geometry._panel_reference(gray, alpha)
    assert panel is not None
    ref = geometry.Reference(
        image, alpha, gray, np.ones_like(gray), False, 1., np.eye(3),
        core.Features(np.empty((0, 2), np.float32), None), panel, False, True,
    )
    frames, plan = [], []
    for i in range(5):
        matrix = np.eye(3)
        matrix[:2, 2] = (32 + 2*i, 28 + i)
        frame = cv2.warpPerspective(image, matrix, (300, 220), borderValue=(.3, .3, .3))
        if i == 2:
            frame[:] = np.nan
        frames.append(torch.from_numpy(frame))
        pose = geometry.Pose(
            matrix, core.project(core.corners(gray.shape), matrix),
            panel.corners, core.project(panel.corners, matrix), .98, 1.,
            panel_adjustment=np.eye(3), print_matrix=matrix,
        )
        plan.append(geometry.Observation(0, pose, "seed"))
    diagnostics = Counter()
    geometry._lock_rim_run(list(range(len(plan))), plan, frames,
                           [SimpleNamespace(ref=ref)], diagnostics)
    assert plan[2].pose is None and plan[2].reason == "surface not verified"
    assert all(plan[i].pose is not None for i in (0, 1, 3, 4))
    assert diagnostics["rim stabilized frames"] == 4
    assert all(np.isfinite(plan[i].pose.matrix).all() for i in (0, 1, 3, 4))
