# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# Shot Repair
"""Shot Repair by SOLRICKS, version 0.1.5.

Inspect and repair frame ranges inside comfyui-solricks.

Face analysis downloads verified OpenCV Zoo YuNet and SFace weights and
licenses to ComfyUI's models/shot_repair directory on first use. Existing
copies shipped with earlier versions of this package also work offline.

Auto Repair interpolates short, confirmed face changes between matching
neighbors. Auto Extract selects a region with optional context for editing.
"""

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from http.client import HTTPException
from inspect import signature
import logging
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from typing import TYPE_CHECKING
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image, ImageDraw, ImageOps
import torch

if TYPE_CHECKING:
    from comfy_execution.graph import ExecutionBlocker


_HASH_CHUNK_BYTES = 32 * 1024 * 1024
_SOURCE_CHECKS = ("sampled", "strict", "shape_only")
_SOURCE_SAMPLE_FRAMES = 9
_SOURCE_SAMPLE_GRID = 16
_SOURCE_SAMPLE_MAX_MEAN_ERROR = 12.0
_MAX_UNCERTAIN_SECONDS = 0.35
_SCAN_PROGRESS_TOTAL = 1000
_SCAN_SAMPLING_PROGRESS = 900
_AUTO_SCAN_PROGRESS = 800
_DETECTION_LONG_SIDES = (960, 1920)
_MIN_DETECTOR_INPUT_SIDE = 32
_MIN_FACE_SIDE = 36
_DETECTION_SCORE_THRESHOLD = 0.82
_DETECTION_NMS_THRESHOLD = 0.3
_DETECTION_TOP_K = 100
_BORDERLINE_MARGIN = 0.06
_BOUNDARY_STATUSES = frozenset(("match", "borderline similarity"))
_CLIP_REFERENCE_SAMPLES = 9
_DEFAULT_SIMILARITY = 0.40
_MAX_AUTO_FRAMES = 4
_FLOW_LONG_SIDE = 960
_FLOW_MIN_SIDE = 16
_WARP_DISAGREEMENT = 0.16
_MATCHER_INIT_LOCK = Lock()
_ZOO_REVISION = "d4938dfc9d4ec5d098bfa33e98b3f3345a236586"
_ZOO_BASE = f"https://huggingface.co/opencv/opencv_zoo/resolve/{_ZOO_REVISION}/models"
_DOWNLOAD_CHUNK_BYTES = 1024 * 1024


@dataclass(frozen=True)
class ModelFile:
    folder: str
    filename: str
    size: int
    sha256: str
    license_filename: str
    license_size: int
    license_sha256: str


_YUNET = ModelFile(
    "face_detection_yunet", "face_detection_yunet_2023mar.onnx", 232589,
    "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
    "LICENSE-YuNet.txt", 1085, "c83b8120c50ccbd4c4f96edf53141bdd566ebb8f8e9227e415326aa1b1aba958",
)
_SFACE = ModelFile(
    "face_recognition_sface", "face_recognition_sface_2021dec.onnx", 38696353,
    "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    "LICENSE-SFace.txt", 11358, "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
)


@dataclass(frozen=True)
class RepairSelection:
    source_shape: tuple[int, ...]
    source_signature: bytes | None
    source_check: str
    fps: float
    start: int
    end: int


@dataclass(frozen=True)
class RepairRange(RepairSelection):
    extract_start: int
    extract_end: int
    tail_padding: int

    @property
    def extract_length(self) -> int:
        return self.extract_end - self.extract_start + self.tail_padding


def check_frames(frames: torch.Tensor, name: str) -> None:
    if (
        frames.ndim != 4
        or min(frames.shape) < 1
        or frames.shape[-1] not in (3, 4)
        or not frames.is_floating_point()
    ):
        raise ValueError(f"{name} must be a nonempty RGB or RGBA ComfyUI IMAGE batch.")


def check_fps(fps: float) -> None:
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("Connect the source frame rate or enter a positive fps.")


def to_rgb(frame: torch.Tensor) -> np.ndarray:
    values = frame[..., :3].detach().to(device="cpu", dtype=torch.float32).numpy()
    return np.rint(np.clip(np.nan_to_num(values, nan=0), 0, 1) * 255).astype(np.uint8)


def source_digest(images: torch.Tensor) -> bytes:
    """Hash the exact source pixels in bounded chunks, independent of device."""
    digest = hashlib.sha256(str(images.dtype).encode("ascii"))
    frame_bytes = images[0].numel() * images.element_size()
    chunk_frames = max(1, _HASH_CHUNK_BYTES // frame_bytes)
    for chunk in images.detach().split(chunk_frames):
        data = chunk.contiguous().cpu().view(torch.uint8).numpy()
        digest.update(memoryview(data).cast("B"))
    return digest.digest()


def sample_positions(length: int, limit: int) -> list[int]:
    count = min(length, limit)
    return [round(index * (length - 1) / max(1, count - 1)) for index in range(count)]


def clip_signature(images: torch.Tensor, start: int, end: int, source_check: str) -> bytes | None:
    """Read a sparse source signature, or hash exact pixels in strict mode."""
    if source_check == "shape_only":
        return None
    if source_check == "strict":
        return source_digest(images)
    if source_check != "sampled":
        raise ValueError(f"Unknown Shot Repair source check {source_check!r}.")

    frame_indices = sorted(set(sample_positions(len(images), _SOURCE_SAMPLE_FRAMES))
                           | {start, (start + end - 1) // 2, end - 1})
    rows = sample_positions(images.shape[1], _SOURCE_SAMPLE_GRID)
    columns = sample_positions(images.shape[2], _SOURCE_SAMPLE_GRID)
    frames = torch.tensor(frame_indices, dtype=torch.long, device=images.device).view(-1, 1, 1)
    y = torch.tensor(rows, dtype=torch.long, device=images.device).view(1, -1, 1)
    x = torch.tensor(columns, dtype=torch.long, device=images.device).view(1, 1, -1)
    return to_rgb(images[frames, y, x, :3]).tobytes()


def validate_source(images: torch.Tensor, selection: RepairSelection) -> None:
    if tuple(images.shape) != selection.source_shape:
        raise ValueError("Use a source clip with the same shape as the one used to select the range.")
    actual = clip_signature(images, selection.start, selection.end, selection.source_check)
    expected = selection.source_signature
    if actual == expected:
        return
    if selection.source_check == "sampled" and expected and actual and len(actual) == len(expected):
        samples_per_frame = min(images.shape[1], _SOURCE_SAMPLE_GRID) * min(
            images.shape[2], _SOURCE_SAMPLE_GRID
        ) * 3
        error = np.abs(
            np.frombuffer(actual, dtype=np.uint8).astype(np.int16)
            - np.frombuffer(expected, dtype=np.uint8)
        ).reshape(-1, samples_per_frame)
        if float(error.mean(axis=1).max()) <= _SOURCE_SAMPLE_MAX_MEAN_ERROR:
            return
    raise ValueError(f"The source clip differs from the selected clip ({selection.source_check} check).")


def check_frame_range(count: int, start: int, end: int) -> None:
    if not 0 <= start < end <= count:
        raise ValueError(f"Choose a range with 0 <= start_frame < end_frame <= {count}.")


def make_range(
    images: torch.Tensor, fps: float, start: int, end: int,
    context_frames: int, target_frames: int, source_check: str = "sampled",
) -> RepairRange:
    count = len(images)
    check_frame_range(count, start, end)
    if context_frames < 0 or target_frames < 0:
        raise ValueError("context_frames and target_frames must be nonnegative.")
    if target_frames and target_frames < end - start:
        raise ValueError("target_frames must cover the full selected interval.")

    if target_frames:
        length_in_source = min(count, target_frames)
        center = (start + end - length_in_source) // 2
        extract_start = max(0, min(center, count - length_in_source))
        extract_end = extract_start + length_in_source
        tail_padding = target_frames - length_in_source
    else:
        extract_start = max(0, start - context_frames)
        extract_end = min(count, end + context_frames)
        tail_padding = 0

    return RepairRange(
        tuple(images.shape), clip_signature(images, start, end, source_check),
        source_check, fps, start, end,
        extract_start, extract_end, tail_padding,
    )


def extract_frames(images: torch.Tensor, plan: RepairRange) -> torch.Tensor:
    clip = images[plan.extract_start:plan.extract_end]
    if plan.tail_padding:
        tail = clip[-1:].expand(plan.tail_padding, -1, -1, -1)
        clip = torch.cat((clip, tail), dim=0)
    return clip


def resample_patch(
    patch: torch.Tensor, offset: int, length: int, fps_ratio: float, method: str,
) -> torch.Tensor:
    """Sample only the target interval using CPU timestamps."""
    if method not in ("linear", "nearest"):
        raise ValueError("Choose linear or nearest FPS interpolation.")
    positions = torch.arange(offset, offset + length, dtype=torch.float64, device="cpu")
    positions.mul_(fps_ratio).clamp_(0, len(patch) - 1)
    if method == "nearest":
        indices = positions.round().to(device=patch.device, dtype=torch.long)
        return patch.index_select(0, indices)

    lower = positions.floor()
    first = patch.index_select(0, lower.to(device=patch.device, dtype=torch.long))
    weights = positions - lower
    if not torch.any(weights):
        return first
    upper = lower.add(1).clamp_(max=len(patch) - 1)
    second = patch.index_select(0, upper.to(device=patch.device, dtype=torch.long))
    weights = weights.to(device=patch.device, dtype=patch.dtype).view(-1, 1, 1, 1)
    return first.lerp_(second, weights)


def apply_frames(
    images: torch.Tensor, patch: torch.Tensor, plan: RepairRange, patch_fps: float,
    fade_frames: int, fps_interpolation: str = "linear",
) -> torch.Tensor:
    if patch.shape[1:3] != images.shape[1:3]:
        raise ValueError("Resize the repaired frames to the source width and height before Apply.")
    length = plan.end - plan.start
    fps_ratio = 1.0
    if patch_fps:
        check_fps(patch_fps)
        fps_ratio = patch_fps / plan.fps
    mapped_length = round(len(patch) / fps_ratio)

    if mapped_length not in (length, plan.extract_length):
        raise ValueError(
            f"Expected {length} repaired frames or {plan.extract_length} frames with context "
            f"at {plan.fps:g} fps. The patch maps to {mapped_length} frames."
        )
    validate_source(images, plan)
    offset = plan.start - plan.extract_start if mapped_length == plan.extract_length else 0
    before = images[plan.start:plan.end, ..., :3]
    if math.isclose(fps_ratio, 1.0):
        replacement = patch[offset:offset + length, ..., :3]
    else:
        replacement = resample_patch(patch[..., :3], offset, length, fps_ratio, fps_interpolation)
    replacement = replacement.to(device=before.device, dtype=before.dtype)
    fade = min(max(0, fade_frames), (length - 1) // 2)
    if fade:
        weights = torch.arange(1, fade + 1, dtype=torch.float32, device=before.device)
        weights = (weights / (fade + 1)).to(before.dtype).view(-1, 1, 1, 1)
        lead = torch.lerp(before[:fade], replacement[:fade], weights)
        tail = torch.lerp(before[-fade:], replacement[-fade:], weights.flip(0))
        replacement = torch.cat((lead, replacement[fade:-fade], tail), dim=0)
    if images.shape[-1] == 4:
        replacement = torch.cat((replacement, images[plan.start:plan.end, ..., 3:]), dim=-1)
    return torch.cat((images[:plan.start], replacement, images[plan.end:]), dim=0)


def _interpolate_range(
    images: torch.Tensor, start: int, end: int, output: torch.Tensor, advance: Callable[[int], None],
) -> str:
    # Interpolate using the original neighboring frames.
    from comfy.model_management import throw_exception_if_processing_interrupted

    length = end - start
    throw_exception_if_processing_interrupted()
    if start == 0 or end == len(images):
        anchor = end if start == 0 else start - 1
        if anchor == len(images):
            raise ValueError("Leave at least one source frame outside the repair interval.")
        output.copy_(images[anchor])
        advance(length)
        return f"Held neighboring frame {anchor} at the clip edge."

    left, right = images[start - 1], images[end]
    if torch.equal(left, right):
        output.copy_(left)
        advance(length)
        return f"Used identical neighboring frames {start - 1} and {end}."
    height, width = left.shape[:2]
    scale = min(1.0, _FLOW_LONG_SIDE / max(height, width))
    flow_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    if min(flow_size) < _FLOW_MIN_SIDE:
        for index in range(length):
            throw_exception_if_processing_interrupted()
            weight = (index + 1) / (length + 1)
            output[index].copy_(torch.lerp(left, right, weight))
            advance(1)
        return "Interpolated the neighboring frames."

    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("Shot Repair Apply needs OpenCV to estimate motion.") from exc

    anchors = tuple(frame.detach().to(device="cpu", dtype=torch.float32) for frame in (left, right))
    gray = [
        cv2.resize(cv2.cvtColor(to_rgb(frame), cv2.COLOR_RGB2GRAY), flow_size, interpolation=cv2.INTER_AREA)
        for frame in anchors
    ]

    def estimate_flow(first: np.ndarray, second: np.ndarray) -> np.ndarray:
        flow = cv2.calcOpticalFlowFarneback(
            first, second, None, pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
        )
        flow = cv2.resize(flow, (width, height), interpolation=cv2.INTER_LINEAR)
        flow[..., 0] *= width / flow_size[0]
        flow[..., 1] *= height / flow_size[1]
        return flow

    forward = estimate_flow(gray[0], gray[1])
    throw_exception_if_processing_interrupted()
    backward = estimate_flow(gray[1], gray[0])
    grid = np.empty((height, width, 2), dtype=np.float32)
    grid[..., 0] = np.arange(width, dtype=np.float32)
    grid[..., 1] = np.arange(height, dtype=np.float32)[:, None]
    coords = np.empty_like(grid)

    def warp(pixels: np.ndarray, flow: np.ndarray, fraction: float) -> np.ndarray:
        np.multiply(flow, -fraction, out=coords)
        np.add(coords, grid, out=coords)
        return cv2.remap(pixels, coords, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    first, second = (frame.numpy() for frame in anchors)
    for index in range(length):
        throw_exception_if_processing_interrupted()
        weight = (index + 1) / (length + 1)
        leading = warp(first, forward, weight)
        trailing = warp(second, backward, 1 - weight)
        # Favor the nearer warped frame in regions where blending would double an edge.
        disagreement = cv2.absdiff(leading, trailing)[..., :3].mean(axis=-1) > _WARP_DISAGREEMENT
        near = leading if weight <= 0.5 else trailing
        far = trailing if weight <= 0.5 else leading
        far[disagreement] = near[disagreement]
        blended = cv2.addWeighted(near, max(weight, 1 - weight), far, min(weight, 1 - weight), 0, dst=near)
        output[index].copy_(torch.from_numpy(blended))
        advance(1)
    return f"Interpolated with motion estimated between frames {start - 1} and {end}."


def repair_intervals(
    images: torch.Tensor, ranges: Sequence[tuple[int, int]], advance: Callable[[int], None],
) -> tuple[torch.Tensor, list[str]]:
    # Use a single output buffer and preserve the source.
    if not ranges:
        return images, []
    output = torch.empty_like(images)
    cursor = 0
    methods = []
    for start, end in ranges:
        check_frame_range(len(images), start, end)
        if start < cursor:
            raise ValueError("Repair intervals must be sorted and disjoint.")
        output[cursor:start].copy_(images[cursor:start])
        methods.append(_interpolate_range(images, start, end, output[start:end], advance))
        cursor = end
    output[cursor:].copy_(images[cursor:])
    return output, methods


def repair_with_neighbors(images: torch.Tensor, start: int, end: int) -> tuple[torch.Tensor, str]:
    from comfy.utils import ProgressBar

    check_frame_range(len(images), start, end)
    progress = ProgressBar(end - start)
    output, methods = repair_intervals(images, [(start, end)], progress.update)
    return output, methods[0]


def timecode(frame: int, fps: float) -> str:
    millis = round(frame / fps * 1000)
    seconds, millis = divmod(millis, 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{millis:03d}"


def comparison(
    left: np.ndarray, right: np.ndarray, left_label: str, right_label: str,
    left_box: tuple[float, float, float, float] | None = None,
    right_box: tuple[float, float, float, float] | None = None,
) -> torch.Tensor:
    """Create a side-by-side preview with optional face crops."""
    panel_width, panel_height = 432, 324
    canvas = Image.new("RGB", (2 * panel_width + 32, panel_height + 55), "#15171b")
    draw = ImageDraw.Draw(canvas)
    for index, (rgb, label, box) in enumerate(
        ((left, left_label, left_box), (right, right_label, right_box))
    ):
        panel = Image.fromarray(rgb)
        if box is not None:
            x, y, width, height = box
            margin = max(width, height) * 0.35
            bounds = (
                max(0, round(x - margin)),
                max(0, round(y - margin)),
                min(panel.width, round(x + width + margin)),
                min(panel.height, round(y + height + margin)),
            )
            if bounds[0] < bounds[2] and bounds[1] < bounds[3]:
                panel = panel.crop(bounds)
        panel = ImageOps.contain(panel, (panel_width, panel_height))
        x = 10 + index * (panel_width + 12)
        canvas.paste(panel, (x + (panel_width - panel.width) // 2, 10))
        draw.text((x, panel_height + 23), label, fill="#f1f3f8")
    values = np.asarray(canvas, dtype=np.float32) / 255.0
    return torch.from_numpy(values).unsqueeze(0)


@dataclass(frozen=True)
class Face:
    embedding: np.ndarray
    box: tuple[float, float, float, float]


@dataclass(frozen=True)
class Sample:
    frame: int
    status: str
    similarity: float | None = None
    reference: int = 0
    face: Face | None = None


@dataclass(frozen=True)
class Drift:
    start: int
    end: int
    weakest: Sample
    review_reason: str = ""


@dataclass(frozen=True)
class ScanResult:
    preview: torch.Tensor
    report: str
    intervals: list[Drift]
    candidate: Drift | None = None


def _verified_file(path: Path, size: int, checksum: str) -> bool:
    if not path.is_file() or path.stat().st_size != size:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(_DOWNLOAD_CHUNK_BYTES), b""):
            digest.update(block)
    return digest.hexdigest() == checksum


def _download_asset(path: Path, remote: str, size: int, checksum: str) -> None:
    # Verify the download before replacing the target file.
    from comfy.model_management import throw_exception_if_processing_interrupted
    from comfy.utils import ProgressBar

    github_host = "raw.githubusercontent.com" if remote.endswith("/LICENSE") else "media.githubusercontent.com/media"
    sources = (f"{_ZOO_BASE}/{remote}", f"https://{github_host}/opencv/opencv_zoo/main/models/{remote}")
    logging.info("[SOLRICKS] Downloading %s to %s", path.name, path.parent)
    errors = []
    for url in sources:
        throw_exception_if_processing_interrupted()
        temporary = None
        try:
            request = Request(url, headers={"User-Agent": "SOLRICKS-ShotRepair/0.1.5"})
            digest = hashlib.sha256()
            progress = ProgressBar(size)
            with urlopen(request, timeout=30) as response, NamedTemporaryFile(
                dir=path.parent, prefix=f".{path.name}.", suffix=".part", delete=False,
            ) as target:
                temporary = Path(target.name)
                for block in iter(lambda: response.read(_DOWNLOAD_CHUNK_BYTES), b""):
                    throw_exception_if_processing_interrupted()
                    if target.tell() + len(block) > size:
                        raise ValueError("unexpected file size")
                    target.write(block)
                    digest.update(block)
                    progress.update(len(block))
                if target.tell() != size or digest.hexdigest() != checksum:
                    raise ValueError("file size or SHA-256 mismatch")
            throw_exception_if_processing_interrupted()
            if not _verified_file(path, size, checksum):
                temporary.replace(path)
            return
        except (OSError, HTTPException, ValueError) as exc:
            errors.append(str(exc))
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    raise RuntimeError(f"Shot Repair could not download {path.name} to {path.parent}. " + " / ".join(errors))


def _model_path(model: ModelFile) -> Path:
    """Prefer the ComfyUI cache and reuse the previous package's bundled files."""
    import folder_paths
    from comfy.cli_args import args

    cache = Path(folder_paths.models_dir) / "shot_repair"
    roots = [cache]
    if "shot_repair" in folder_paths.folder_names_and_paths:
        roots.extend(Path(root) for root in folder_paths.get_folder_paths("shot_repair"))
    roots.append(Path(__file__).resolve().parent / "models" / "shot_repair")
    for root in dict.fromkeys(roots):
        path = root / model.filename
        if _verified_file(path, model.size, model.sha256):
            return path

    if getattr(args, "offline", False):
        raise RuntimeError(
            f"Shot Repair needs {model.filename}. Run face analysis once with ComfyUI online "
            f"to populate {cache}."
        )
    cache.mkdir(parents=True, exist_ok=True)
    license_path = cache / model.license_filename
    if not _verified_file(license_path, model.license_size, model.license_sha256):
        _download_asset(license_path, f"{model.folder}/LICENSE", model.license_size, model.license_sha256)
    path = cache / model.filename
    _download_asset(path, f"{model.folder}/{model.filename}", model.size, model.sha256)
    return path


def _load_face_models(cv2):
    # Load YuNet and SFace on demand.
    detector_path = _model_path(_YUNET)
    recognizer_path = _model_path(_SFACE)

    detector = cv2.FaceDetectorYN.create(
        str(detector_path), "", (320, 320), _DETECTION_SCORE_THRESHOLD,
        _DETECTION_NMS_THRESHOLD, _DETECTION_TOP_K,
    )
    recognizer = cv2.FaceRecognizerSF.create(str(recognizer_path), "")
    return detector, recognizer


class FaceMatcher:
    def __init__(self) -> None:
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError(
                "Shot Repair Scan needs OpenCV in the Python environment that runs ComfyUI."
            ) from exc

        self.cv2 = cv2
        self.detector, self.recognizer = _load_face_models(cv2)
        self._lock = Lock()

    def detect(self, rgb: np.ndarray) -> tuple[Face | None, str]:
        """Find one reliable face, retrying at a larger scale when needed."""
        height, width = rgb.shape[:2]
        longest_side = max(height, width)
        image = self.cv2.cvtColor(rgb, self.cv2.COLOR_RGB2BGR)
        reason = "frame too small"
        for side in sorted({min(longest_side, limit) for limit in _DETECTION_LONG_SIDES}):
            scale = side / longest_side
            size = (max(1, round(width * scale)), max(1, round(height * scale)))
            if min(size) < _MIN_DETECTOR_INPUT_SIDE:
                continue
            resized = image if side == longest_side else self.cv2.resize(
                image, size, interpolation=self.cv2.INTER_AREA
            )
            with self._lock:
                self.detector.setInputSize(size)
                _, faces = self.detector.detect(resized)
                if faces is None or len(faces) == 0:
                    reason = "face hidden or undetected"
                    continue
                if len(faces) != 1:
                    return None, "multiple faces"
                face = faces[0]
                if not np.isfinite(face).all() or min(face[2:4]) < _MIN_FACE_SIDE:
                    reason = "face too small or unclear"
                    continue
                aligned = self.recognizer.alignCrop(resized, face)
                embedding = self.recognizer.feature(aligned).astype(np.float32).reshape(-1)
                x, y, w, h = (float(value) for value in face[:4])
            norm = np.linalg.norm(embedding)
            if not np.isfinite(norm) or norm <= 1e-8:
                reason = "low embedding confidence"
                continue
            box = (x * width / size[0], y * height / size[1],
                   w * width / size[0], h * height / size[1])
            return Face(embedding / norm, box), ""
        return None, reason


@lru_cache(maxsize=1)
def _get_face_matcher() -> FaceMatcher:
    return FaceMatcher()


Reference = tuple[np.ndarray, Face]


def read_references(matcher: FaceMatcher, batches: Sequence[torch.Tensor]) -> list[Reference]:
    references = []
    for batch in batches:
        for frame in batch:
            rgb = to_rgb(frame)
            face, reason = matcher.detect(rgb)
            if face is None:
                raise ValueError(f"Reference {len(references) + 1} needs one clear face ({reason}).")
            references.append((rgb, face))
    return references


def find_clip_reference(
    images: torch.Tensor, matcher: FaceMatcher, frame: int, check_interrupt: Callable[[], None],
    threshold: float = _DEFAULT_SIMILARITY,
    detections: dict[int, tuple[Face | None, str]] | None = None,
) -> tuple[int, Reference] | None:
    """Use a selected frame or choose the face most representative of the clip."""
    candidates = sample_positions(len(images), _CLIP_REFERENCE_SAMPLES) if frame == -1 else (frame,)
    faces = []
    for index in candidates:
        check_interrupt()
        detected = matcher.detect(to_rgb(images[index]))
        if detections is not None:
            detections[index] = detected
        face, _ = detected
        if face is not None:
            faces.append((index, face))
    if not faces:
        return None
    if len(faces) == 1:
        index, face = faces[0]
        return index, (to_rgb(images[index]), face)

    embeddings = np.stack([face.embedding for _, face in faces])
    similarity = embeddings @ embeddings.T
    np.fill_diagonal(similarity, 1.0)
    support = (similarity >= threshold).sum(axis=1)
    medians = np.median(similarity, axis=1)
    center = (len(images) - 1) / 2
    best = max(
        range(len(faces)), key=lambda i: (support[i], medians[i], -abs(faces[i][0] - center)),
    )
    if support[best] * 2 <= len(faces):
        return None
    index, face = faces[best]
    return index, (to_rgb(images[index]), face)


def drift_intervals(
    samples: Sequence[Sample], frame_count: int, fps: float, minimum_seconds: float,
    max_uncertain_seconds: float = _MAX_UNCERTAIN_SECONDS,
    *, minimum_samples: int = 2,
) -> list[Drift]:
    # Allow short gaps in face detection.
    if not math.isfinite(max_uncertain_seconds) or max_uncertain_seconds < 0:
        raise ValueError("The maximum uncertain gap must be nonnegative.")
    intervals = []
    group = []
    observations = [*samples, Sample(frame_count, "end")]
    confirmed_frames = 0
    uncertain_frames = 0
    end = 0
    for index, sample in enumerate(observations):
        if sample.status == "drift":
            group.append(sample)
            end = observations[index + 1].frame
            confirmed_frames += end - sample.frame
            uncertain_frames = 0
            continue
        if sample.status not in _BOUNDARY_STATUSES and sample.status != "end":
            if not group:
                continue
            uncertain_frames += observations[index + 1].frame - sample.frame
            if uncertain_frames / fps <= max_uncertain_seconds:
                continue
        if len(group) >= minimum_samples and confirmed_frames / fps >= minimum_seconds:
            weakest = min(group, key=lambda item: item.similarity)
            intervals.append(Drift(group[0].frame, end, weakest))
        group.clear()
        confirmed_frames = 0
        uncertain_frames = 0
    return intervals


def sample_frame_indices(frame_count: int, fps: float, sample_fps: float) -> range:
    if not math.isfinite(sample_fps) or sample_fps <= 0:
        raise ValueError("samples_per_second must be positive.")
    return range(0, frame_count, max(1, round(fps / sample_fps)))


def refine_boundary(left: Sample, right: Sample, inspect: Callable[[int], Sample]) -> int:
    """Narrow a transition between known statuses while observations are clear."""
    low, high = left.frame, right.frame
    drift_on_left = left.status == "drift"
    while high - low > 1:
        middle = (low + high) // 2
        status = inspect(middle).status
        if status != "drift" and status not in _BOUNDARY_STATUSES:
            return right.frame
        if (status == "drift") == drift_on_left:
            low = middle
        else:
            high = middle
    return high


def refine_intervals(
    intervals: Sequence[Drift], samples: Sequence[Sample], inspect: Callable[[int], Sample],
    progress: Callable[[int, int], None] | None = None,
) -> list[Drift]:
    # Refine frame boundaries and track progress.
    index_by_frame = {sample.frame: index for index, sample in enumerate(samples)}
    planned = []
    for interval in intervals:
        start_edge = end_edge = None
        first = index_by_frame[interval.start]
        if first and samples[first - 1].status in _BOUNDARY_STATUSES:
            start_edge = (samples[first - 1], samples[first])
        stop = index_by_frame.get(interval.end)
        if stop is not None and samples[stop].status in _BOUNDARY_STATUSES:
            end_edge = (samples[stop - 1], samples[stop])
        planned.append((interval, start_edge, end_edge))

    budget = sum(
        (edge[1].frame - edge[0].frame - 1).bit_length()
        for _, start_edge, end_edge in planned
        for edge in (start_edge, end_edge)
        if edge is not None
    )
    completed = 0

    def probe(index: int) -> Sample:
        nonlocal completed
        sample = inspect(index)
        completed += 1
        if progress is not None:
            progress(completed, budget)
        return sample

    result = []
    for interval, start_edge, end_edge in planned:
        start = refine_boundary(*start_edge, probe) if start_edge else interval.start
        end = refine_boundary(*end_edge, probe) if end_edge else interval.end
        result.append(Drift(start, end, interval.weakest))
    return result


def _review_reason(interval: Drift, count: int, inspect: Callable[[int], Sample]) -> str:
    # Auto repair requires short drift and confirmed anchors.
    if interval.end - interval.start > _MAX_AUTO_FRAMES:
        return f"longer than {_MAX_AUTO_FRAMES} frames"
    if interval.start == 0 or interval.end == count:
        return "clip edge"
    if inspect(interval.start - 1).status != "match" or inspect(interval.end).status != "match":
        return "unconfirmed neighboring face"
    if any(inspect(i).status != "drift" for i in range(interval.start, interval.end)):
        return "mixed or uncertain evidence"
    return ""


def scan_frames(
    images: torch.Tensor, matcher: FaceMatcher, references: Sequence[Reference], fps: float,
    indices: range, threshold: float, minimum_seconds: float, update: Callable[[], None],
    check_interrupt: Callable[[], None],
    max_uncertain_seconds: float = _MAX_UNCERTAIN_SECONDS,
    refinement_progress: Callable[[int, int], None] | None = None,
    *, short_intervals: bool = False, detections: dict[int, tuple[Face | None, str]] | None = None,
) -> tuple[list[Sample], list[Drift], float]:
    """Sample for face changes and refine supported boundaries at source FPS."""
    if not 0 <= threshold <= 1 or not math.isfinite(minimum_seconds) or minimum_seconds < 0:
        raise ValueError("Use a similarity threshold from 0 to 1 and a nonnegative drift duration.")

    @lru_cache(maxsize=None)
    def inspect(index: int) -> Sample:
        check_interrupt()
        if detections is not None and index in detections:
            face, reason = detections[index]
        else:
            face, reason = matcher.detect(to_rgb(images[index]))
        if face is None:
            return Sample(index, reason)
        scores = [float(np.dot(face.embedding, ref.embedding)) for _, ref in references]
        best = int(np.argmax(scores))
        score = min(1.0, max(-1.0, scores[best]))
        status = "match"
        if score < threshold:
            status = "drift"
        elif score < threshold + _BORDERLINE_MARGIN:
            status = "borderline similarity"
        return Sample(index, status, score, best, face)

    samples = []
    for index in indices:
        samples.append(inspect(index))
        update()

    intervals = drift_intervals(
        samples, len(images), fps, minimum_seconds, max_uncertain_seconds,
        minimum_samples=1 if short_intervals else 2,
    )
    refined = refine_intervals(intervals, samples, inspect, refinement_progress)
    if short_intervals:
        refined = [
            Drift(item.start, item.end, item.weakest, _review_reason(item, len(images), inspect))
            for item in refined if (item.end - item.start) / fps >= minimum_seconds
        ]
    return samples, refined, fps / indices.step


def scan_report(
    samples: Sequence[Sample], intervals: Sequence[Drift], fps: float, actual_rate: float,
) -> str:
    counts = Counter(sample.status for sample in samples)
    matched = counts.pop("match", 0)
    drifted = counts.pop("drift", 0)
    lines = [
        f"Scanned {len(samples)} samples at {actual_rate:.2f} samples/sec.",
        f"Match {matched} | below threshold {drifted} | needs review {sum(counts.values())}",
    ]
    if counts:
        lines.append("Review: " + ", ".join(f"{reason} ({count})" for reason, count in counts.items()))
    if not intervals:
        lines.append("No sustained drift candidate. Review unclear samples when present.")
    for interval in intervals:
        review = f" | review only ({interval.review_reason})" if interval.review_reason else ""
        lines.append(
            f"{timecode(interval.start, fps)} - {timecode(interval.end, fps)} | "
            f"frames [{interval.start}, {interval.end}) | "
            f"lowest similarity {interval.weakest.similarity:.3f}{review}"
        )
    return "\n".join(lines)


NodeResult = tuple[torch.Tensor, torch.Tensor, str, int, int, RepairSelection | None, bool]


class SolricksShotRepair:
    CATEGORY = "SOLRICKS/Video"
    DESCRIPTION = (
        "Scan a single-character shot for face drift, extract an approved frame range "
        "for repair, or apply repaired frames from a video model."
    )
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE", "IMAGE", "STRING", "INT", "INT", "SOLRICKS_REPAIR_RANGE", "BOOLEAN")
    RETURN_NAMES = ("frames", "preview", "report", "start_frame", "end_frame", "repair_range", "found")

    @classmethod
    def INPUT_TYPES(cls) -> dict:
        return {
            "required": {"images": ("IMAGE",), "mode": (["Scan", "Extract", "Apply"],)},
            "optional": {
                "fps": ("FLOAT", {"default": 24.0, "min": 0.001, "max": 1000.0, "step": 0.001, "tooltip": "Source frame rate for Scan or Extract."}),
                "reference": ("IMAGE", {"tooltip": "Approved character reference for Scan."}),
                "reference_2": ("IMAGE", {"advanced": True, "tooltip": "Optional second approved angle for Scan."}),
                "samples_per_second": ("FLOAT", {"default": 6.0, "min": 0.5, "max": 60.0, "step": 0.5, "advanced": True, "tooltip": "Face samples per second in Scan."}),
                "similarity_threshold": ("FLOAT", {"default": 0.40, "min": 0.0, "max": 1.0, "step": 0.01, "advanced": True, "tooltip": "Face similarity threshold for Scan."}),
                "minimum_drift_seconds": ("FLOAT", {"default": 0.35, "min": 0.05, "max": 30.0, "step": 0.05, "advanced": True, "tooltip": "Shortest confirmed drift that Scan reports."}),
                "start_frame": ("INT", {"default": 0, "min": 0, "max": 1000000, "tooltip": "First frame to replace in Extract, inclusive."}),
                "end_frame": ("INT", {"default": 0, "min": 0, "max": 1000000, "tooltip": "First frame after the Extract interval."}),
                "context_frames": ("INT", {"default": 8, "min": 0, "max": 240, "advanced": True, "tooltip": "Frames to extract on each side."}),
                "target_frames": ("INT", {"default": 0, "min": 0, "max": 3600, "advanced": True, "tooltip": "Exact extraction size if your video model requires one. 0 uses context_frames."}),
                "repair_range": ("SOLRICKS_REPAIR_RANGE", {"tooltip": "Scan suggestion for Extract, or the prepared Extract range for Apply."}),
                "repaired_frames": ("IMAGE", {"tooltip": "Edited frame batch for Apply."}),
                "patch_fps": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1000.0, "step": 0.001, "tooltip": "Patch frame rate for Apply. 0 uses the source rate."}),
                "fade_frames": ("INT", {"default": 0, "min": 0, "max": 60, "advanced": True, "tooltip": "Blend inside each edge of the selected range in Apply."}),
                "fps_interpolation": (["linear", "nearest"], {"default": "linear", "advanced": True, "tooltip": "Frame sampling when Apply converts a patch to the source FPS."}),
                "source_check": (list(_SOURCE_CHECKS), {"default": "sampled", "advanced": True, "tooltip": "Source check for Extract and Apply. Sampled allows small encoding differences. Strict compares all pixels. Shape only checks dimensions and frame count."}),
                "max_uncertain_seconds": ("FLOAT", {"default": _MAX_UNCERTAIN_SECONDS, "min": 0.0, "max": 10.0, "step": 0.05, "advanced": True, "tooltip": "Longest stretch of uncertain face observations to bridge in Scan."}),
            },
        }

    def run(
        self, images: torch.Tensor, mode: str, fps: float = 24.0,
        reference: torch.Tensor | None = None, reference_2: torch.Tensor | None = None,
        samples_per_second: float = 6.0, similarity_threshold: float = 0.40,
        minimum_drift_seconds: float = 0.35, start_frame: int = 0, end_frame: int = 0,
        context_frames: int = 8, target_frames: int = 0, repair_range: RepairSelection | None = None,
        repaired_frames: torch.Tensor | None = None, patch_fps: float = 0.0, fade_frames: int = 0,
        fps_interpolation: str = "linear", source_check: str = "sampled",
        max_uncertain_seconds: float = _MAX_UNCERTAIN_SECONDS,
    ) -> NodeResult:
        check_frames(images, "images")
        if mode == "Scan":
            check_fps(fps)
            return self.scan(
                images, fps, reference, reference_2, samples_per_second,
                similarity_threshold, minimum_drift_seconds, max_uncertain_seconds,
            )
        if mode == "Extract":
            if repair_range is not None:
                if not isinstance(repair_range, RepairSelection):
                    raise ValueError("Link a valid Scan suggestion or enter the frame interval.")
                validate_source(images, repair_range)
                start_frame, end_frame, fps = repair_range.start, repair_range.end, repair_range.fps
            check_fps(fps)
            plan = make_range(
                images, fps, start_frame, end_frame, context_frames, target_frames, source_check
            )
            report = (
                f"Replace [{plan.start}, {plan.end}) | "
                f"{timecode(plan.start, fps)} - {timecode(plan.end, fps)}\n"
                f"Source extraction [{plan.extract_start}, {plan.extract_end})\n"
                f"Send {plan.extract_length} frames to your editor at {fps:g} fps"
            )
            if plan.tail_padding:
                report += f" ({plan.tail_padding} held frames at the tail)"
            preview = comparison(
                to_rgb(images[plan.start]), to_rgb(images[plan.end - 1]),
                f"First selected frame {plan.start}", f"Last selected frame {plan.end - 1}",
            )
            return extract_frames(images, plan), preview, report, plan.start, plan.end, plan, True

        if mode != "Apply":
            raise ValueError(f"Unknown Shot Repair mode: {mode!r}.")
        if not isinstance(repair_range, RepairRange) or repaired_frames is None:
            raise ValueError("Apply needs repair_range from Extract and the repaired_frames batch.")
        check_frames(repaired_frames, "repaired_frames")
        plan = repair_range
        result = apply_frames(images, repaired_frames, plan, patch_fps, fade_frames, fps_interpolation)
        middle = (plan.start + plan.end - 1) // 2
        stamp = timecode(middle, plan.fps)
        preview = comparison(
            to_rgb(images[middle]), to_rgb(result[middle]),
            f"Before {stamp}", f"After {stamp}",
        )
        report = f"Applied frames [{plan.start}, {plan.end}) at {plan.fps:g} fps."
        return result, preview, report, plan.start, plan.end, plan, True

    @staticmethod
    def scan(
        images: torch.Tensor, fps: float, reference: torch.Tensor | None,
        reference_2: torch.Tensor | None, sample_fps: float, threshold: float,
        minimum_seconds: float, max_uncertain_seconds: float = _MAX_UNCERTAIN_SECONDS,
        *, reference_frame: int | None = None,
    ) -> NodeResult:
        from comfy.utils import ProgressBar

        progress = ProgressBar(_SCAN_PROGRESS_TOTAL)
        result = SolricksShotRepair.analyze(
            images, fps, reference, reference_2, sample_fps, threshold, minimum_seconds,
            max_uncertain_seconds, reference_frame=reference_frame, update_progress=progress.update_absolute,
        )
        candidate = result.candidate
        if candidate is None:
            return images, result.preview, result.report, 0, 0, None, False
        proposal = None
        if reference is not None:
            proposal = RepairSelection(
                tuple(images.shape), clip_signature(images, candidate.start, candidate.end, "sampled"),
                "sampled", fps, candidate.start, candidate.end,
            )
        return images, result.preview, result.report, candidate.start, candidate.end, proposal, True

    @staticmethod
    def analyze(
        images: torch.Tensor, fps: float, reference: torch.Tensor | None,
        reference_2: torch.Tensor | None, sample_fps: float, threshold: float,
        minimum_seconds: float, max_uncertain_seconds: float, *, reference_frame: int | None,
        update_progress: Callable[[int], None],
    ) -> ScanResult:
        """Share face analysis between manual, automatic and legacy workflows."""
        from comfy.model_management import throw_exception_if_processing_interrupted

        check_fps(fps)
        if reference is None and reference_frame is None:
            raise ValueError("Connect one approved reference image to Scan.")
        if reference_frame is not None and not -1 <= reference_frame < len(images):
            raise ValueError(f"Use -1 for an automatic reference, or a frame from 0 through {len(images) - 1}.")
        if reference_frame is not None and sample_fps == 0:
            sample_fps = fps
        batches = [batch for batch in (reference, reference_2) if batch is not None]
        for batch in batches:
            check_frames(batch, "reference")

        indices = sample_frame_indices(len(images), fps, sample_fps)
        with _MATCHER_INIT_LOCK:
            matcher = _get_face_matcher()
        detections = {}
        reference_label = "Approved reference"
        reference_note = ""
        if reference is None:
            selected = find_clip_reference(
                images, matcher, reference_frame, throw_exception_if_processing_interrupted,
                threshold=threshold, detections=detections,
            )
            if selected is None:
                if reference_frame == -1:
                    report = "No consistent single face across the sampled references. Choose a clear reference_frame."
                else:
                    report = f"No clear single face in frame {reference_frame}. Choose another reference_frame."
                update_progress(_SCAN_PROGRESS_TOTAL)
                return ScanResult(images[0:1, ..., :3], report, [])
            frame, clip_reference = selected
            references = [clip_reference]
            reference_label = f"Clip reference · frame {frame}"
            reference_note = f"Using frame {frame} as the face reference.\n"
        else:
            references = read_references(matcher, batches)
        sampled = 0

        def advance_sampling() -> None:
            nonlocal sampled
            sampled += 1
            update_progress(sampled * _SCAN_SAMPLING_PROGRESS // len(indices))

        def advance_refinement(completed: int, budget: int) -> None:
            remaining = _SCAN_PROGRESS_TOTAL - _SCAN_SAMPLING_PROGRESS - 1
            update_progress(_SCAN_SAMPLING_PROGRESS + completed * remaining // budget)

        samples, intervals, actual_rate = scan_frames(
            images, matcher, references, fps, indices, threshold, minimum_seconds,
            advance_sampling, throw_exception_if_processing_interrupted,
            max_uncertain_seconds, advance_refinement,
            short_intervals=reference_frame is not None, detections=detections,
        )
        report = reference_note + scan_report(samples, intervals, fps, actual_rate)
        if not intervals:
            observed = [sample for sample in samples if sample.similarity is not None]
            sample = min(observed, key=lambda item: item.similarity) if observed else samples[0]
            preview = SolricksShotRepair.scan_preview(images, references, sample, fps, reference_label=reference_label)
            update_progress(_SCAN_PROGRESS_TOTAL)
            return ScanResult(preview, report, [])

        candidate = max(intervals, key=lambda item: (item.end - item.start, -item.weakest.similarity))
        preview = SolricksShotRepair.scan_preview(
            images, references, candidate.weakest, fps, candidate, reference_label=reference_label,
        )
        if candidate.review_reason:
            report += f"\nLongest interval for review [{candidate.start}, {candidate.end})."
        else:
            report += f"\nSuggested interval [{candidate.start}, {candidate.end})."
        update_progress(_SCAN_PROGRESS_TOTAL)
        return ScanResult(preview, report, intervals, candidate)

    @staticmethod
    def scan_preview(
        images: torch.Tensor, references: Sequence[Reference], sample: Sample, fps: float,
        candidate: Drift | None = None, *, reference_label: str = "Approved reference",
    ) -> torch.Tensor:
        reference_rgb, reference_face = references[sample.reference]
        label = f"Frame {sample.frame}  {timecode(sample.frame, fps)}"
        if sample.similarity is not None:
            label += f"  similarity {sample.similarity:.3f}"
        else:
            label += f"  {sample.status}"
        if candidate is not None:
            action = "Review" if candidate.review_reason else "Suggested"
            label += f"\n{action} frames [{candidate.start}, {candidate.end})"
        return comparison(
            reference_rgb, to_rgb(images[sample.frame]), reference_label, label,
            reference_face.box, sample.face.box if sample.face else None,
        )


_SCAN_FIELDS = (
    "fps", "reference_frame", "samples_per_second", "similarity_threshold",
    "minimum_drift_seconds", "max_uncertain_seconds",
)
_RANGE_FIELDS = ("start_frame", "end_frame")
_EXTRACT_FIELDS = ("context_frames", "target_frames")
_MODE_FIELDS = {
    "Scan": _SCAN_FIELDS,
    "Extract": _RANGE_FIELDS + _EXTRACT_FIELDS,
    "Apply": _RANGE_FIELDS,
    "Auto Repair": _SCAN_FIELDS,
    "Auto Extract": _SCAN_FIELDS + _EXTRACT_FIELDS,
}


def _repair_preview(images: torch.Tensor, repaired: torch.Tensor, index: int) -> torch.Tensor:
    return comparison(
        to_rgb(images[index]), to_rgb(repaired[index]),
        f"Before · frame {index}", f"After · frame {index}",
    )


def _auto_repair(
    images: torch.Tensor, analysis: ScanResult, update_progress: Callable[[int], None],
) -> tuple[torch.Tensor, torch.Tensor, str]:
    """Repair every eligible interval and leave review-only findings in the report."""
    eligible = [item for item in analysis.intervals if not item.review_reason]
    if not eligible:
        update_progress(_SCAN_PROGRESS_TOTAL)
        return images, analysis.preview, analysis.report + "\nAuto Repair found no eligible short interval."

    ranges = [(item.start, item.end) for item in eligible]
    total = sum(end - start for start, end in ranges)
    completed = 0

    def advance(count: int) -> None:
        nonlocal completed
        completed += count
        remaining = _SCAN_PROGRESS_TOTAL - _AUTO_SCAN_PROGRESS
        update_progress(_AUTO_SCAN_PROGRESS + completed * remaining // total)

    repaired, _ = repair_intervals(images, ranges, advance)
    weakest = min(eligible, key=lambda item: item.weakest.similarity).weakest
    preview = _repair_preview(images, repaired, weakest.frame)
    applied = ", ".join(f"[{start}, {end})" for start, end in ranges)
    return repaired, preview, f"{analysis.report}\nAuto Repair replaced {total} frame(s) in {applied}."


class ShotRepair:
    NODE_ID = "SolricksShotRepairV3"
    DISPLAY_NAME = "Shot Repair (Legacy V3)"
    MODES = tuple(_MODE_FIELDS)
    DEPRECATED = True
    CATEGORY = "SOLRICKS/Video"
    DESCRIPTION = (
        "Scan a single-character clip for face changes. Auto Repair interpolates confirmed "
        "1–4 frame gaps. Auto Extract returns the longest detected interval for editing. "
        "Manual Apply and Extract use the selected start (inclusive) and end (exclusive)."
    )
    FUNCTION = "run"
    RETURN_TYPES = ("IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("images", "preview", "report")

    @classmethod
    def INPUT_TYPES(cls) -> dict:
        legacy = SolricksShotRepair.INPUT_TYPES()["optional"]
        inputs = {
            "required": {"images": ("IMAGE",), "mode": (list(cls.MODES),)},
            "optional": {
                "fps": ("FLOAT", {"default": 24.0, "min": 0.001, "max": 1000.0, "step": 0.001,
                                  "tooltip": "Source frame rate for sampling, timing and duration filters."}),
                "reference_frame": ("INT", {"default": -1, "min": -1, "max": 1000000, "advanced": True,
                                            "tooltip": "-1 selects the most representative face from up to nine frames."}),
                "start_frame": ("INT", {"default": 0, "min": 0, "max": 1000000,
                                         "tooltip": "First frame to extract or repair, inclusive."}),
                "end_frame": ("INT", {"default": 0, "min": 0, "max": 1000000,
                                       "tooltip": "First frame after the selected interval."}),
                "samples_per_second": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 1000.0, "step": 0.5, "advanced": True,
                    "tooltip": "0 checks every frame. Lower sample rates can miss brief changes.",
                }),
                "similarity_threshold": legacy["similarity_threshold"],
                "minimum_drift_seconds": ("FLOAT", {
                    "default": 0.0, "min": 0.0, "max": 30.0, "step": 0.01, "advanced": True,
                    "tooltip": "Minimum duration of a face change. 0 includes individual frames.",
                }),
                "max_uncertain_seconds": legacy["max_uncertain_seconds"],
                "context_frames": ("INT", {
                    "default": 0, "min": 0, "max": 240, "advanced": True,
                    "tooltip": "Extra source frames to include on each side of an extraction.",
                }),
                "target_frames": legacy["target_frames"],
            },
        }
        active_fields = {name for mode in cls.MODES for name in _MODE_FIELDS[mode]}
        inputs["optional"] = {
            name: spec for name, spec in inputs["optional"].items() if name in active_fields
        }
        return inputs

    def run(
        self, images: torch.Tensor, mode: str, fps: float = 24.0, reference_frame: int = -1,
        start_frame: int = 0, end_frame: int = 0,
        samples_per_second: float = 0.0, similarity_threshold: float = _DEFAULT_SIMILARITY,
        minimum_drift_seconds: float = 0.0, max_uncertain_seconds: float = _MAX_UNCERTAIN_SECONDS,
        context_frames: int = 0, target_frames: int = 0,
    ) -> tuple["torch.Tensor | ExecutionBlocker", torch.Tensor, str]:
        check_frames(images, "images")
        if mode not in self.MODES:
            raise ValueError(f"Unknown Shot Repair mode: {mode!r}.")
        scan_report_text = ""
        if mode in ("Scan", "Auto Repair", "Auto Extract"):
            from comfy.utils import ProgressBar

            progress = ProgressBar(_SCAN_PROGRESS_TOTAL)
            scan_limit = _AUTO_SCAN_PROGRESS if mode == "Auto Repair" else _SCAN_PROGRESS_TOTAL

            def scan_update(value: int) -> None:
                progress.update_absolute(value * scan_limit // _SCAN_PROGRESS_TOTAL)

            analysis = SolricksShotRepair.analyze(
                images, fps, None, None, samples_per_second, similarity_threshold,
                minimum_drift_seconds, max_uncertain_seconds, reference_frame=reference_frame,
                update_progress=scan_update,
            )
            if mode == "Scan":
                return images, analysis.preview, analysis.report
            if mode == "Auto Repair":
                return _auto_repair(images, analysis, progress.update_absolute)
            if analysis.candidate is None:
                from comfy_execution.graph import ExecutionBlocker

                return ExecutionBlocker(None), analysis.preview, analysis.report + "\nNo interval to extract."
            start_frame, end_frame = analysis.candidate.start, analysis.candidate.end
            scan_report_text = analysis.report + "\n"

        if mode in ("Extract", "Auto Extract"):
            plan = make_range(images, fps, start_frame, end_frame, context_frames, target_frames, "shape_only")
            preview = comparison(
                to_rgb(images[start_frame]), to_rgb(images[end_frame - 1]),
                f"First selected frame {start_frame}", f"Last selected frame {end_frame - 1}",
            )
            report = scan_report_text + f"Extracted frames [{plan.extract_start}, {plan.extract_end})."
            if plan.tail_padding:
                report += f" Added {plan.tail_padding} held frame(s) at the end."
            return extract_frames(images, plan), preview, report

        repaired, method = repair_with_neighbors(images, start_frame, end_frame)
        middle = (start_frame + end_frame - 1) // 2
        preview = _repair_preview(images, repaired, middle)
        if end_frame - start_frame > _MAX_AUTO_FRAMES:
            method += " Long interpolations may blur motion. Review the repaired frames."
        return repaired, preview, f"Repaired frames [{start_frame}, {end_frame}). {method}"


class ShotRepairBasic(ShotRepair):
    NODE_ID = "SolricksShotRepairV4"
    DISPLAY_NAME = "Shot Repair"
    MODES = ("Auto Repair", "Scan")
    DEPRECATED = False
    DESCRIPTION = (
        "Scan a single-character clip for face changes. Auto Repair interpolates confirmed "
        "1–4 frame gaps. Scan reports changes and returns the original frames."
    )


# Older workflow IDs keep their original port layouts.
SolricksShotRepair.DEPRECATED = True
_SHOT_REPAIR_NODES = (ShotRepairBasic, ShotRepair)
NODE_CLASS_MAPPINGS = {node.NODE_ID: node for node in _SHOT_REPAIR_NODES}
NODE_CLASS_MAPPINGS["SolricksShotRepair"] = SolricksShotRepair
NODE_DISPLAY_NAME_MAPPINGS = {node.NODE_ID: node.DISPLAY_NAME for node in _SHOT_REPAIR_NODES}
NODE_DISPLAY_NAME_MAPPINGS["SolricksShotRepair"] = "Shot Repair (Legacy)"

try:
    from comfy_api.latest import io as _io
except ImportError:
    _io = None

if _io is not None and hasattr(_io, "DynamicCombo") and hasattr(_io, "Custom"):
    _RepairRangeIO = _io.Custom("SOLRICKS_REPAIR_RANGE")

    def _mode_field(specs, name, *, optional=False, advanced=False):
        kind, *config = specs[name]
        options = dict(config[0]) if config else {}
        declared_advanced = options.pop("advanced", False)
        if isinstance(kind, list):
            constructor = _io.Combo.Input
            options["options"] = kind
        else:
            types = {
                "IMAGE": _io.Image, "INT": _io.Int, "FLOAT": _io.Float,
                "SOLRICKS_REPAIR_RANGE": _RepairRangeIO,
            }
            constructor = types[kind].Input
        if advanced or declared_advanced:
            try:
                if "advanced" in signature(constructor).parameters:
                    options["advanced"] = True
            except (TypeError, ValueError):
                pass
        return constructor(name, optional=optional, **options)

    class SolricksShotRepairV3(_io.ComfyNode):
        NODE = ShotRepair

        @classmethod
        def define_schema(cls) -> _io.Schema:
            node = cls.NODE
            specs = node.INPUT_TYPES()["optional"]
            option = _io.DynamicCombo.Option
            return _io.Schema(
                node_id=node.NODE_ID,
                display_name=node.DISPLAY_NAME,
                category=node.CATEGORY,
                description=node.DESCRIPTION,
                is_deprecated=node.DEPRECATED,
                inputs=[
                    _io.Image.Input("images", tooltip="Decoded frames from a video workflow."),
                    _io.DynamicCombo.Input("mode", display_name="Mode", options=[
                        option(mode, [
                            _mode_field(specs, name, optional=name not in _RANGE_FIELDS)
                            for name in _MODE_FIELDS[mode]
                        ])
                        for mode in node.MODES
                    ]),
                ],
                outputs=[_io.Image.Output("images"), _io.Image.Output("preview"), _io.String.Output("report")],
            )

        @classmethod
        def execute(cls, images: torch.Tensor, mode: dict) -> _io.NodeOutput:
            options = {name: value for name, value in mode.items() if value is not None}
            operation = options.pop("mode")
            return _io.NodeOutput(*cls.NODE().run(images, operation, **options))

    class SolricksShotRepairV4(SolricksShotRepairV3):
        NODE = ShotRepairBasic

    class SolricksShotRepairV2(_io.ComfyNode):
        @classmethod
        def define_schema(cls) -> _io.Schema:
            specs = SolricksShotRepair.INPUT_TYPES()["optional"]

            def field(name, *, optional=False, advanced=False):
                return _mode_field(specs, name, optional=optional, advanced=advanced)

            option = _io.DynamicCombo.Option
            return _io.Schema(
                node_id="SolricksShotRepairV2",
                display_name="Shot Repair (Legacy V2)",
                category=SolricksShotRepair.CATEGORY,
                description=SolricksShotRepair.DESCRIPTION,
                is_deprecated=True,
                inputs=[
                    _io.Image.Input("images"),
                    _io.DynamicCombo.Input("mode", display_name="Mode", options=[
                        option("Scan", [
                            field("reference"), field("fps"),
                            field("reference_2", optional=True),
                            field("samples_per_second", optional=True),
                            field("similarity_threshold", optional=True),
                            field("minimum_drift_seconds", optional=True),
                            field("max_uncertain_seconds", optional=True),
                        ]),
                        option("Extract", [
                            field("start_frame", optional=True), field("end_frame", optional=True),
                            field("fps", optional=True),
                            field("context_frames", optional=True),
                            field("target_frames", optional=True),
                            field("repair_range", optional=True, advanced=True),
                            field("source_check", optional=True),
                        ]),
                        option("Apply", [
                            field("repair_range"), field("repaired_frames"), field("patch_fps"),
                            field("fade_frames", optional=True),
                            field("fps_interpolation", optional=True),
                        ]),
                    ]),
                ],
                outputs=[
                    _io.Image.Output("frames"),
                    _io.Image.Output("preview"),
                    _io.String.Output("report"),
                    _RepairRangeIO.Output("repair_range", tooltip="A suggested range from Scan or a prepared range from Extract."),
                ],
            )

        @classmethod
        def execute(cls, images: torch.Tensor, mode: dict) -> _io.NodeOutput:
            options = {name: value for name, value in mode.items() if value is not None}
            operation = options.pop("mode")
            frames, preview, report, _, _, repair_range, _ = SolricksShotRepair().run(
                images, operation, **options
            )
            if operation == "Scan" and repair_range is None:
                from comfy_execution.graph import ExecutionBlocker

                repair_range = ExecutionBlocker(None)
            return _io.NodeOutput(frames, preview, report, repair_range)

    for node_class in (SolricksShotRepairV3, SolricksShotRepairV4):
        NODE_CLASS_MAPPINGS[node_class.NODE.NODE_ID] = node_class
    NODE_CLASS_MAPPINGS["SolricksShotRepairV2"] = SolricksShotRepairV2
    NODE_DISPLAY_NAME_MAPPINGS["SolricksShotRepairV2"] = "Shot Repair (Legacy V2)"
