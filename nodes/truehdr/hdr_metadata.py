# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# HDR Metadata

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextvars import ContextVar
from fractions import Fraction
from functools import wraps
import inspect
import json
import logging
import math
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from typing import BinaryIO

import torch

import numpy as np

from .hdr10 import pq_decode, to_hdr10


log = logging.getLogger("SOLRICKS")
_START = re.compile(b'\x00\x00\x00?\x01')


_PEAK = ContextVar("truehdr_peak", default=None)
_TRANSFER = ContextVar("truehdr_transfer", default=None)
_DIRECT = ContextVar("truehdr_direct_rgb", default=None)
_FORMATS = frozenset(("TrueHDR-HDR10", "TrueHDR-PQ-NVENC"))


def is_hdr_format(value: object) -> bool:
    return isinstance(value, str) and value.removeprefix("video/").removesuffix(".json") in _FORMATS


def light_levels(pq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    level = pq_decode(pq.float().amax(-1))
    return level.max(), level.mean()


class LightLevels:
    def __init__(self, device: torch.device, width: int, height: int) -> None:
        self.device = device
        self.width, self.height = width, height
        self.samples = width * height * 3
        self.cll = self.fall = 0.
        self.frames = 0

    def _measure(self, frame: torch.Tensor) -> tuple[float, float]:
        x = frame.to(self.device).to(torch.int32).bitwise_and_(65535)
        maximum = x.view(-1, 3).amax(-1)
        del x
        level = pq_decode(maximum.float().div_(65535.))
        peak, average = level.max(), level.mean()
        return tuple(torch.stack((peak, average)).tolist())

    def _read(self, data: object) -> torch.Tensor:
        try:
            view = memoryview(data)
        except TypeError as e:
            raise ValueError('TrueHDR expects an RGB48LE buffer') from e
        if (sys.byteorder != 'little' or view.nbytes != self.samples * 2 or
                view.format not in ('B', 'b', 'c', 'H', 'h', '<H', '<h', '=H', '=h', '@H', '@h')):
            raise ValueError('TrueHDR expects one RGB48LE frame')
        if view.c_contiguous:
            buffer = view.cast('B') if not view.readonly else bytearray(view.cast('B'))
        else:
            buffer = bytearray(view.tobytes())
        return torch.frombuffer(buffer, dtype=torch.int16)

    def _accumulate(self, peak: float, average: float) -> None:
        self.cll = max(self.cll, peak)
        self.fall = max(self.fall, average)
        self.frames += 1

    def update(self, data: object) -> None:
        frame = self._read(data)
        oom = False
        try:
            peak, average = self._measure(frame)
        except torch.cuda.OutOfMemoryError:
            if self.device.type != 'cuda':
                raise
            oom = True
        if oom:
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()
            self.device = torch.device('cpu')
            log.warning('TrueHDR metadata CUDA OOM; using CPU')
            peak, average = self._measure(frame)
        self._accumulate(peak, average)

    @staticmethod
    def _encode_codes(codes: torch.Tensor, peak: int | None, transfer: str | None) -> tuple[np.ndarray, float, float]:
        if transfer is not None:
            pq = to_hdr10(codes.float().div_(65535.), peak, transfer)
            codes = pq.mul_(65535.).add_(.5).floor_().clamp_(0, 65535)
        level = pq_decode(codes.amax(-1).float().div_(65535.))
        stats = torch.stack((level.max(), level.mean()))
        encoded = codes.to(torch.int32).to(torch.int16).cpu().numpy().view(np.uint16)
        maximum, average = stats.tolist()
        return encoded, maximum, average

    @torch.inference_mode()
    def _convert(self, frame: torch.Tensor, peak: int, transfer: str) -> tuple[bytes, float, float]:
        codes = frame.to(self.device).to(torch.int32).bitwise_and_(65535).view(self.height, self.width, 3)
        encoded, maximum, average = self._encode_codes(codes, peak, transfer)
        return encoded.tobytes(), maximum, average

    @torch.inference_mode()
    def encode_tensor(self, frame: torch.Tensor, peak: int | None, transfer: str | None) -> tuple[np.ndarray, float, float]:
        if frame.shape != (self.height, self.width, 3) or frame.dtype != torch.float32:
            raise ValueError('TrueHDR expects a float32 RGB frame')
        codes = (torch.nan_to_num(frame, nan=0., posinf=1., neginf=0.) * 65535. + .5).clamp_(0, 65535).to(torch.int32)
        return self._encode_codes(codes, peak, transfer)

    def convert(self, data: object, peak: int, transfer: str) -> bytes:
        frame = self._read(data)
        oom = False
        try:
            encoded, maximum, average = self._convert(frame, peak, transfer)
        except torch.cuda.OutOfMemoryError:
            if self.device.type != 'cuda':
                raise
            oom = True
        if oom:
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()
            self.device = torch.device('cpu')
            log.warning('TrueHDR HDR10 export CUDA OOM; using CPU')
            encoded, maximum, average = self._convert(frame, peak, transfer)
        self._accumulate(maximum, average)
        return encoded

    def values(self) -> tuple[int, int]:
        if not self.frames:
            raise ValueError('TrueHDR metadata requires at least one frame')
        return min(10000, math.ceil(self.cll)), min(10000, math.ceil(self.fall))


def _sei(peak: int, cll: int, fall: int) -> bytes:
    display = struct.pack('>8H2I', 8500, 39850, 6550, 2300, 35400, 14600,
                          15635, 16450, peak * 10000, 50)
    rbsp = bytes((137, len(display))) + display + bytes((144, 4)) + struct.pack('>HH', cll, fall) + b'\x80'
    escaped = bytearray()
    zeros = 0
    for value in rbsp:
        if zeros >= 2 and value <= 3:
            escaped.append(3)
            zeros = 0
        escaped.append(value)
        zeros = zeros + 1 if value == 0 else 0
    return b'\x00\x00\x00\x01\x4e\x01' + escaped


def _nals(source: BinaryIO) -> Iterator[bytes]:
    buf = b''
    while True:
        chunk = source.read(1024 * 1024)
        buf += chunk
        starts = [m.start() for m in _START.finditer(buf)]
        for a, b in zip(starts, starts[1:]):
            yield buf[a:b]
        if starts:
            buf = buf[starts[-1]:]
        if not chunk:
            if starts:
                yield buf
            return


def add_metadata(source: Path, target: Path, peak: int, cll: int, fall: int) -> None:
    if not (0 <= fall <= cll <= 10000 and 1 <= peak <= 10000):
        raise ValueError('Invalid HDR light levels')
    sei = _sei(peak, cll, fall)
    inserted = 0
    with source.open('rb') as src, target.open('wb') as dst:
        for nal in _nals(src):
            start = _START.match(nal)
            if start is not None and len(nal) > start.end() + 2:
                pos = start.end()
                kind = (nal[pos] >> 1) & 63
                if 16 <= kind <= 23 and nal[pos + 2] & 128:
                    dst.write(sei)
                    inserted += 1
            dst.write(nal)
    if not inserted:
        raise RuntimeError('No HEVC random-access picture found')


def _run(args: list[str], env: dict | None = None) -> None:
    result = subprocess.run(args, capture_output=True, env=env)
    if result.returncode:
        raise RuntimeError(result.stderr.decode(errors='replace')[-4000:])


def _probe(ffprobe: str, path: Path, frames: bool = False) -> dict:
    args = [ffprobe, '-v', 'error']
    info = json.loads(subprocess.check_output(args + ['-show_streams', '-of', 'json', str(path)]))
    if frames:
        info['frames'] = json.loads(subprocess.check_output(args + [
            '-select_streams', 'v:0', '-show_frames', '-read_intervals', '%+#4',
            '-of', 'json', str(path),
        ])).get('frames', [])
    return info


def _video(info: dict) -> dict:
    for stream in info.get('streams', []):
        if stream.get('codec_type') == 'video':
            return stream
    raise RuntimeError('TrueHDR output contains no video stream')


def _audio(info: dict) -> list[tuple]:
    keys = ('codec_name', 'sample_rate', 'channels', 'channel_layout')
    return [tuple(s.get(k) for k in keys) for s in info.get('streams', []) if s.get('codec_type') == 'audio']


def _color_ok(v: dict) -> bool:
    profile = str(v.get('profile', '')).lower().replace(' ', '')
    matrix = str(v.get('color_space', '')).lower().replace('_', '')
    return (v.get('codec_name') == 'hevc' and profile == 'main10' and
            v.get('pix_fmt') in ('yuv420p10le', 'yuv420p10be', 'yuv420p10') and
            v.get('color_primaries') == 'bt2020' and v.get('color_transfer') == 'smpte2084' and
            matrix == 'bt2020nc' and v.get('color_range') in ('tv', 'mpeg'))


def _verify(ffprobe: str, before: dict, path: Path, cll: int, fall: int, peak: int) -> None:
    after = _probe(ffprobe, path, frames=True)
    old, v = _video(before), _video(after)
    if not _color_ok(v):
        raise RuntimeError('TrueHDR output color verification failed')
    if _audio(before) != _audio(after):
        raise RuntimeError('TrueHDR output audio streams changed')
    for key in ('width', 'height', 'nb_frames'):
        if old.get(key) not in (None, 'N/A') and old[key] != v.get(key):
            raise RuntimeError(f'TrueHDR output changed {key}')
    try:
        same_rate = Fraction(old.get('avg_frame_rate', '0')) == Fraction(v.get('avg_frame_rate', '0'))
    except (ValueError, ZeroDivisionError, TypeError) as e:
        raise RuntimeError('TrueHDR could not verify frame rate') from e
    if not same_rate:
        raise RuntimeError('TrueHDR output frame rate changed')
    side = [s for f in after.get('frames', []) for s in f.get('side_data_list', [])]
    levels = [s for s in side if s.get('side_data_type') == 'Content light level metadata']
    displays = [s for s in side if s.get('side_data_type') == 'Mastering display metadata']
    try:
        valid_levels = levels and all((int(s.get('max_content', -1)), int(s.get('max_average', -1))) == (cll, fall) for s in levels)
        valid_displays = displays and all(Fraction(s.get('max_luminance', '0')) == peak for s in displays)
    except (ValueError, TypeError, ZeroDivisionError) as e:
        raise RuntimeError('TrueHDR malformed HDR metadata') from e
    if not valid_levels or not valid_displays:
        raise RuntimeError('TrueHDR HDR metadata verification failed')


def finalize_metadata(ffmpeg: str, path: Path, fps: str, cll: int, fall: int,
                      env: dict | None = None, *, peak_nits: int | None = None) -> None:
    peak = peak_nits if peak_nits is not None else max(1000, cll)
    if peak_nits is None:
        log.warning('TrueHDR mastering target unavailable; using %d nits', peak)
    if cll > peak:
        log.warning('TrueHDR measured MaxCLL %d exceeds mastering target %d nits', cll, peak)
    ffprobe = shutil.which('ffprobe')
    sibling = Path(ffmpeg).with_name('ffprobe' + Path(ffmpeg).suffix)
    if sibling.is_file():
        ffprobe = str(sibling)
    if not ffprobe:
        raise RuntimeError('TrueHDR metadata verification requires ffprobe')
    before = _probe(ffprobe, path)
    video = _video(before)
    fps = video.get('avg_frame_rate', fps)
    if int(video.get('has_b_frames', 0)) != 0:
        raise RuntimeError('TrueHDR metadata remux requires HEVC without B frames')
    with tempfile.TemporaryDirectory(prefix='truehdr_', dir=path.parent) as temp:
        raw, tagged, output = (Path(temp) / name for name in ('raw.hevc', 'tagged.hevc', 'out.mp4'))
        base = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-y']
        _run(base + ['-i', str(path), '-map', '0:v:0', '-c:v', 'copy', '-bsf:v',
                     'hevc_mp4toannexb', '-f', 'hevc', str(raw)], env)
        add_metadata(raw, tagged, peak, cll, fall)
        _run(base + ['-r', fps, '-i', str(tagged), '-i', str(path), '-map', '0:v:0',
                     '-map', '1:a?', '-map_metadata', '1', '-map_chapters', '1',
                     '-c:v', 'copy', '-c:a', 'copy', '-tag:v', 'hvc1',
                     '-color_range', 'tv', '-color_primaries', 'bt2020', '-color_trc',
                     'smpte2084', '-colorspace', 'bt2020nc', '-movflags',
                     '+faststart+write_colr', str(output)], env)
        _verify(ffprobe, before, output, cll, fall, peak)
        output.replace(path)


def _raw_input(args: list[str]) -> tuple[int, int, str]:
    try:
        raw = args[:args.index('-i')]
        def option(*names: str) -> str:
            for i, value in enumerate(raw):
                if value in names and i + 1 < len(raw):
                    return raw[i + 1]
                for name in names:
                    if value.startswith(name + '='):
                        return value.split('=', 1)[1]
            raise ValueError('Missing ' + '/'.join(names))
        if option('-pix_fmt', '-pixel_format') not in ('rgb48', 'rgb48le'):
            raise ValueError('Expected RGB48LE')
        w, h = map(int, option('-s', '-video_size').split('x'))
        fps = option('-r', '-framerate')
        if min(w, h) <= 0 or Fraction(fps) <= 0:
            raise ValueError('Invalid dimensions or frame rate')
        return w, h, fps
    except (ValueError, ZeroDivisionError, IndexError, TypeError) as e:
        raise RuntimeError(f'TrueHDR incompatible Video Combine input: {e}') from e


def _process_arguments(signature: inspect.Signature, args: tuple, kwargs: dict) -> tuple:
    bound = signature.bind(*args, **kwargs)
    bound.apply_defaults()
    names = ('args', 'video_format', 'video_metadata', 'file_path', 'env')
    if all(name in bound.arguments for name in names):
        return tuple(bound.arguments[name] for name in names)
    positional = [p for p in signature.parameters.values() if p.kind in
                  (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)]
    if len(positional) >= 5 and all(p.name in bound.arguments for p in positional[:5]):
        return tuple(bound.arguments[p.name] for p in positional[:5])
    raise RuntimeError('TrueHDR incompatible VideoHelperSuite ffmpeg_process arguments')


class _DirectFrames:
    def __init__(self) -> None:
        self.levels = None
        self.pending = None
        self.disabled = False
        self.frames = 0

    def take(self, data: object) -> tuple[float, float] | None:
        if self.pending is None:
            return None
        array, peak, average = self.pending
        self.pending = None
        try:
            raw = np.frombuffer(data, dtype=np.uint16)
        except (ValueError, TypeError, BufferError) as e:
            raise RuntimeError('TrueHDR direct RGB48 buffer is incompatible') from e
        if raw.size != array.size or not np.array_equal(raw, array.reshape(-1)):
            raise RuntimeError('TrueHDR direct RGB48 frame order changed')
        self.frames += 1
        return peak, average


def wrap_shorts(original: Callable) -> Callable:
    @wraps(original)
    def shorts(frame):
        direct = _DIRECT.get()
        levels = direct.levels if direct is not None else None
        if (levels is None or direct.disabled or sys.byteorder != 'little' or not isinstance(frame, torch.Tensor) or
                frame.device.type != 'cuda' or frame.device != levels.device or
                frame.dtype != torch.float32 or frame.shape != (levels.height, levels.width, 3)):
            return original(frame)
        if direct.pending is not None:
            raise RuntimeError('TrueHDR direct RGB48 frame was not consumed')
        try:
            array, peak, average = levels.encode_tensor(frame, _PEAK.get(), _TRANSFER.get())
        except torch.cuda.OutOfMemoryError:
            direct.disabled = True
            with torch.cuda.device(levels.device):
                torch.cuda.empty_cache()
            log.warning('TrueHDR direct HDR10 export CUDA OOM; using RGB48 fallback')
            return original(frame)
        direct.pending = (array, peak, average)
        return array
    shorts._solricks_truehdr_metadata = True
    return shorts


def wrap_process(original: Callable, device: Callable[[], torch.device]) -> Callable:
    signature = inspect.signature(original)

    @wraps(original)
    def process(*call_args, **call_kwargs):
        args, video_format, _, file_path, env = _process_arguments(signature, call_args, call_kwargs)
        if not isinstance(video_format, dict) or video_format.get('truehdr_metadata') != '1':
            return (yield from original(*call_args, **call_kwargs))
        w, h, fps = _raw_input(args)
        peak = _PEAK.get()
        transfer = _TRANSFER.get()
        levels = LightLevels(device(), w, h)
        direct = _DIRECT.get()
        started = time.perf_counter()
        inner = original(*call_args, **call_kwargs)
        try:
            try:
                next(inner)
                if direct is not None:
                    direct.levels = levels
                frame = yield
                while frame is not None:
                    measured = direct.take(frame) if direct is not None else None
                    if measured is not None:
                        levels._accumulate(*measured)
                    elif transfer is None:
                        levels.update(frame)
                    else:
                        frame = levels.convert(frame, peak, transfer)
                    inner.send(frame)
                    frame = yield
            except StopIteration as e:
                raise RuntimeError('TrueHDR encoder ended before EOF') from e
            try:
                count = inner.send(None)
            except StopIteration as e:
                count = e.value
            else:
                try:
                    inner.send(None)
                except StopIteration:
                    pass
                else:
                    raise RuntimeError('TrueHDR unexpected encoder EOF protocol')
            if not isinstance(count, int) or count != levels.frames:
                raise RuntimeError('TrueHDR encoder frame count mismatch')
            cll, fall = levels.values()
            metadata_started = time.perf_counter()
            finalize_metadata(args[0], Path(file_path), fps, cll, fall, env, peak_nits=peak)
            finished = time.perf_counter()
            log.info('TrueHDR | MaxCLL %d nits | MaxFALL %d nits | HDR10 export %.2fs | metadata %.2fs',
                     cll, fall, finished - started, finished - metadata_started)
            if direct is not None and direct.frames:
                log.info('TrueHDR | direct GPU HDR10 conversion | %d frame(s)', direct.frames)
            yield count
        finally:
            if direct is not None:
                direct.levels = None
                direct.pending = None
            inner.close()
    process._solricks_truehdr_metadata = True
    return process


def wrap_combine(original: Callable) -> Callable:
    signature = inspect.signature(original)

    @wraps(original)
    def combine(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        images = bound.arguments.get('images')
        if not is_hdr_format(bound.arguments.get('format')):
            if (getattr(images, '_solricks_truehdr_format', None) == 'HDR10' and
                    getattr(images, '_solricks_truehdr_transfer', None) is None):
                raise ValueError('TrueHDR existing PQ source requires an HDR10 Video Combine format')
            return original(*args, **kwargs)
        if getattr(images, '_solricks_truehdr_format', None) != 'HDR10':
            raise ValueError('TrueHDR HDR10 export requires format=HDR10 on the TrueHDR node, directly connected to Video Combine')
        peak = getattr(images, '_solricks_truehdr_peak', None)
        transfer = getattr(images, '_solricks_truehdr_transfer', None)
        if transfer is not None and peak is None:
            raise ValueError('TrueHDR export target peak is missing')
        token = _PEAK.set(peak)
        transfer_token = _TRANSFER.set(transfer)
        direct = (isinstance(images, torch.Tensor) and images.device.type == 'cuda' and
                  bound.arguments.get('meta_batch') is None and bound.arguments.get('vae') is None)
        direct_token = _DIRECT.set(_DirectFrames() if direct else None)
        try:
            return original(*args, **kwargs)
        finally:
            _DIRECT.reset(direct_token)
            _TRANSFER.reset(transfer_token)
            _PEAK.reset(token)
    combine._solricks_truehdr_metadata = True
    return combine


def install_bridge(device: Callable[[], torch.device]) -> bool:
    registry = getattr(sys.modules.get('nodes'), 'NODE_CLASS_MAPPINGS', {})
    cls = registry.get('VHS_VideoCombine')
    if cls is None:
        return False
    module = sys.modules.get(cls.__module__)
    original = getattr(module, 'ffmpeg_process', None)
    method = getattr(cls, 'FUNCTION', 'combine_video')
    combine = getattr(cls, method, None)
    if not callable(original) or not callable(combine):
        raise RuntimeError('TrueHDR requires a compatible VideoHelperSuite')
    if getattr(original, '_solricks_truehdr_metadata', False) and getattr(combine, '_solricks_truehdr_metadata', False):
        return True
    try:
        signature = inspect.signature(original)
        if not inspect.isgeneratorfunction(original):
            raise TypeError('Expected generator')
        signature.bind(None, None, None, None, None)
        if not {'images', 'format'} <= set(inspect.signature(combine).parameters):
            raise TypeError('Expected images and format inputs')
        process = original if getattr(original, '_solricks_truehdr_metadata', False) else wrap_process(original, device)
        wrapped = combine if getattr(combine, '_solricks_truehdr_metadata', False) else wrap_combine(combine)
    except (TypeError, ValueError) as e:
        raise RuntimeError('TrueHDR requires a compatible VideoHelperSuite ffmpeg_process') from e
    shorts = getattr(module, 'tensor_to_shorts', None)
    if callable(shorts) and not getattr(shorts, '_solricks_truehdr_metadata', False):
        try:
            parameters = tuple(inspect.signature(shorts).parameters.values())
            if len(parameters) == 1 and parameters[0].kind in (parameters[0].POSITIONAL_ONLY, parameters[0].POSITIONAL_OR_KEYWORD):
                module.tensor_to_shorts = wrap_shorts(shorts)
        except (TypeError, ValueError):
            pass
    module.ffmpeg_process = process
    setattr(cls, method, wrapped)
    return True
