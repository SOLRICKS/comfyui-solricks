# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# HDR Metadata Tests

import json
from contextlib import nullcontext
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nodes.truehdr.hdr10 import pq_encode
from nodes.truehdr.hdr_metadata import (LightLevels, add_metadata, install_bridge, light_levels,
                                wrap_process, wrap_combine, finalize_metadata, _raw_input, _color_ok, _verify, _PEAK)


def raw_frame(nits: torch.Tensor) -> bytes:
    return (pq_encode(nits).numpy() * 65535 + .5).clip(0, 65535).astype('<u2').tobytes()


class HDRMetadataTests(unittest.TestCase):
    def test_light_levels_maxrgb(self) -> None:
        nits = torch.tensor([[[800., 10., 20.], [100., 200., 300.]]])
        peak, average = light_levels(pq_encode(nits))
        self.assertAlmostEqual(float(peak), 800, delta=.2)
        self.assertAlmostEqual(float(average), 550, delta=.2)

    def test_clip_maxima_are_independent(self) -> None:
        levels = LightLevels(torch.device('cpu'), 2, 1)
        levels.update(raw_frame(torch.tensor([[[800., 10., 20.], [0., 0., 0.]]])))
        levels.update(raw_frame(torch.full((1, 2, 3), 500.)))
        levels.update(raw_frame(torch.full((1, 2, 3), 200.)))
        cll, fall = levels.values()
        self.assertLessEqual(abs(cll - 800), 1)
        self.assertLessEqual(abs(fall - 500), 1)
        self.assertEqual(levels.frames, 3)

    def test_metadata_oom_fallback(self) -> None:
        levels = LightLevels(torch.device('cuda:1'), 1, 1)
        data = raw_frame(torch.full((1, 1, 3), 400.))
        calls = []
        def measure(frame):
            calls.append(levels.device.type)
            if levels.device.type == 'cuda':
                raise torch.cuda.OutOfMemoryError('simulated')
            return 400., 400.
        with patch.object(levels, '_measure', side_effect=measure), \
             patch('torch.cuda.device', return_value=nullcontext()), patch('torch.cuda.empty_cache'):
            levels.update(data)
            levels.update(data)
        self.assertEqual(calls, ['cuda', 'cpu', 'cpu'])
        self.assertEqual(levels.values(), (400, 400))

    def test_deferred_conversion_matches_reference_and_metadata(self) -> None:
        from nodes.truehdr.hdr10 import to_hdr10
        source = torch.rand(8, 12, 3)
        raw = (source.numpy() * 65535 + .5).clip(0, 65535).astype('<u2')
        quantized = torch.from_numpy(raw.astype(np.float32)) / 65535
        for transfer in ('sRGB', 'BT.709 / gamma 2.4'):
            levels = LightLevels(torch.device('cpu'), 12, 8)
            data = levels.convert(raw, 600, transfer)
            reference = (to_hdr10(quantized, 600, transfer).numpy() * 65535 + .5).clip(0, 65535).astype('<u2')
            self.assertEqual(data, reference.tobytes())
            verification = LightLevels(torch.device('cpu'), 12, 8)
            verification.update(data)
            self.assertEqual(levels.values(), verification.values())

    def test_deferred_conversion_oom_fallback(self) -> None:
        levels = LightLevels(torch.device('cuda:1'), 1, 1)
        data = np.full((1, 1, 3), 65535, dtype='<u2').tobytes()
        original = levels._convert
        calls = []
        def convert(*args):
            calls.append(levels.device.type)
            if levels.device.type == 'cuda':
                raise torch.cuda.OutOfMemoryError('simulated')
            return original(*args)
        with patch.object(levels, '_convert', side_effect=convert), \
             patch('torch.cuda.device', return_value=nullcontext()), patch('torch.cuda.empty_cache'):
            a = levels.convert(data, 400, 'sRGB')
            b = levels.convert(data, 400, 'sRGB')
        self.assertEqual(calls, ['cuda', 'cpu', 'cpu'])
        self.assertEqual(a, b)
        self.assertLessEqual(abs(levels.values()[0] - 400), 1)

    def test_direct_tensor_conversion_matches_raw_bridge(self):
        source = torch.rand(8, 12, 3)
        raw = (source.numpy() * 65535 + .5).clip(0, 65535).astype('<u2')
        for transfer in ('sRGB', 'BT.709 / gamma 2.4', None):
            reference = LightLevels(torch.device('cpu'), 12, 8)
            if transfer is None:
                reference.update(raw)
                data = raw.tobytes()
            else:
                data = reference.convert(raw, 600, transfer)
            direct = LightLevels(torch.device('cpu'), 12, 8)
            array, peak, average = direct.encode_tensor(source, 600, transfer)
            self.assertEqual(array.tobytes(), data)
            direct._accumulate(peak, average)
            self.assertEqual(direct.values(), reference.values())

    def test_direct_frame_order_and_consumption(self):
        from nodes.truehdr.hdr_metadata import _DirectFrames
        stage = _DirectFrames()
        array = np.arange(12, dtype=np.uint16).reshape(2, 2, 3)
        stage.pending = (array, 100., 50.)
        self.assertEqual(stage.take(array.tobytes()), (100., 50.))
        self.assertIsNone(stage.take(array.tobytes()))
        stage.pending = (array, 100., 50.)
        with self.assertRaisesRegex(RuntimeError, 'frame order changed'):
            stage.take((array + 1).tobytes())

    def test_preconverted_frame_is_not_converted_twice(self):
        from nodes.truehdr.hdr_metadata import _DIRECT, _DirectFrames, _TRANSFER
        stage = _DirectFrames()
        direct_token = _DIRECT.set(stage)
        peak_token = _PEAK.set(600)
        transfer_token = _TRANSFER.set('sRGB')
        received = []
        def encoder(args, video_format, video_metadata, file_path, env):
            frame = yield
            while frame is not None:
                received.append(frame)
                frame = yield
            return len(received)
        args = ['ffmpeg', '-pix_fmt', 'rgb48le', '-s', '2x1', '-r', '24', '-i', '-']
        gen = wrap_process(encoder, lambda: torch.device('cpu'))(args, {'truehdr_metadata': '1'}, {}, 'a.mp4', None)
        try:
            next(gen)
            array, peak, average = stage.levels.encode_tensor(torch.rand(1, 2, 3), 600, 'sRGB')
            stage.pending = (array, peak, average)
            with patch.object(LightLevels, 'convert', side_effect=AssertionError('duplicate conversion')), \
                 patch('nodes.truehdr.hdr_metadata.finalize_metadata') as finalize:
                gen.send(array.tobytes())
                self.assertEqual(gen.send(None), 1)
                self.assertEqual(received, [array.tobytes()])
                self.assertEqual(finalize.call_args.kwargs['peak_nits'], 600)
        finally:
            gen.close()
            _TRANSFER.reset(transfer_token)
            _PEAK.reset(peak_token)
            _DIRECT.reset(direct_token)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_direct_cuda_tensor_matches_rgb48_roundtrip(self):
        source = torch.rand(8, 12, 3, device='cuda')
        raw = (source.cpu().numpy() * 65535 + .5).clip(0, 65535).astype('<u2')
        levels = LightLevels(source.device, 12, 8)
        expected = levels.convert(raw, 1000, 'sRGB')
        actual, _, _ = levels.encode_tensor(source, 1000, 'sRGB')
        self.assertEqual(actual.tobytes(), expected)

    def test_sei_only_first_irap_slice(self) -> None:
        start = b'\x00\x00\x00\x01'
        def nal(kind, first):
            return start + bytes((kind << 1, 1, 128 if first else 64, 0x80))
        data = b''.join((nal(32, True), nal(19, True), nal(19, False), nal(1, True), nal(21, True)))
        with tempfile.TemporaryDirectory() as temp:
            a, b = Path(temp) / 'a.hevc', Path(temp) / 'b.hevc'
            a.write_bytes(data)
            add_metadata(a, b, 2000, 800, 400)
            self.assertEqual(b.read_bytes().count(start + b'\x4e\x01'), 2)

    def test_bridge_install_and_other_formats_untouched(self) -> None:
        def ffmpeg_process(args, video_format, video_metadata, file_path, env):
            value = yield
            yield value
        module = ModuleType('_truehdr_test_vhs')
        module.ffmpeg_process = ffmpeg_process
        def combine_video(self, images=None, format='image/gif'):
            return images
        cls = type('VideoCombine', (), {'__module__': module.__name__, 'combine_video': combine_video})
        registry = SimpleNamespace(NODE_CLASS_MAPPINGS={'VHS_VideoCombine': cls})
        with patch.dict(sys.modules, {'nodes': registry, module.__name__: module}):
            self.assertTrue(install_bridge(lambda: torch.device('cpu')))
            first = module.ffmpeg_process
            self.assertTrue(install_bridge(lambda: torch.device('cpu')))
            self.assertIs(first, module.ffmpeg_process)
            gen = first([], {}, {}, '', None)
            self.assertIsNone(next(gen))
            self.assertEqual(gen.send(b'original'), b'original')
            gen.close()

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'FFmpeg and FFprobe required')
    def test_automatic_mux_and_exact_decoded_pixels(self) -> None:
        if 'libx265' not in subprocess.check_output(['ffmpeg', '-hide_banner', '-encoders'], text=True):
            self.skipTest('libx265 unavailable')
        root = Path(__file__).resolve().parents[1]
        preset = json.loads((root / 'nodes/truehdr/hdr_formats/TrueHDR-HDR10.json').read_text())
        raw = [raw_frame(torch.full((64, 128, 3), n)) for n in (100., 500., 800., 200.)]
        def checksum(path):
            return subprocess.check_output(['ffmpeg', '-v', 'error', '-i', str(path), '-map', '0:v:0', '-f', 'framemd5', '-'])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'hdr.mp4'
            original_hash = []
            def ffmpeg_process(args, video_format, video_metadata, file_path, env):
                frame = yield
                with tempfile.TemporaryFile() as err:
                    with subprocess.Popen(args + [file_path], stdin=subprocess.PIPE, stderr=err, env=env) as proc:
                        count = 0
                        while frame is not None:
                            proc.stdin.write(frame)
                            count += 1
                            frame = yield
                        proc.stdin.close()
                        self.assertEqual(proc.wait(), 0)
                original_hash.append(checksum(file_path))
                yield count
            args = ['ffmpeg', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb48', '-s', '128x64', '-r', '24000/1001', '-i', '-'] + preset['main_pass']
            gen = wrap_process(ffmpeg_process, lambda: torch.device('cpu'))(args, preset, {}, str(path), None)
            next(gen)
            for frame in raw:
                gen.send(frame)
            self.assertEqual(gen.send(None), 4)
            with self.assertRaises(StopIteration):
                gen.send(None)
            self.assertEqual(checksum(path), original_hash[0])
            data = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-show_streams', '-show_frames', '-of', 'json', str(path)]))
            side = {s['side_data_type']: s for s in data['frames'][0]['side_data_list']}
            content = side['Content light level metadata']
            self.assertLessEqual(abs(content['max_content'] - 800), 1)
            self.assertLessEqual(abs(content['max_average'] - 800), 1)
            self.assertEqual(data['streams'][0]['avg_frame_rate'], '24000/1001')
            self.assertEqual(data['streams'][0]['nb_frames'], '4')
            audio = Path(temp) / 'audio.mp4'
            subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path), '-f', 'lavfi', '-i', 'anullsrc=r=48000:cl=stereo', '-c:v', 'copy', '-c:a', 'aac', '-shortest', str(audio)], check=True)
            data = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_frames', '-read_intervals', '%+#1', '-of', 'json', str(audio)]))
            side = {s['side_data_type']: s for s in data['frames'][0]['side_data_list']}
            self.assertEqual(side['Content light level metadata'], content)

    def test_frame_buffer_types(self) -> None:
        data = raw_frame(torch.full((2, 3, 3), 500.))
        levels = LightLevels(torch.device('cpu'), 3, 2)
        array = np.frombuffer(data, dtype='<u2').reshape(2, 3, 3)
        for value in (data, bytearray(data), memoryview(data), array, memoryview(array)):
            levels.update(value)
        self.assertEqual(levels.frames, 5)
        self.assertLessEqual(abs(levels.values()[0] - 500), 1)
        with self.assertRaises(ValueError):
            levels.update(array.astype(np.float16))
        with self.assertRaises(ValueError):
            levels.update(data[:-1])

    def test_aliases_and_missing_raw_args(self) -> None:
        args = ['ffmpeg', '-pixel_format', 'rgb48le', '-video_size=3x2', '-framerate', '24000/1001', '-i', '-']
        self.assertEqual(_raw_input(args), (3, 2, '24000/1001'))
        with self.assertRaisesRegex(RuntimeError, 'Missing'):
            _raw_input(['ffmpeg', '-i', '-'])

    def test_ffprobe_normalization_and_missing_fields(self) -> None:
        data = dict(codec_name='hevc', profile='Main10', pix_fmt='yuv420p10', color_primaries='bt2020',
                    color_transfer='smpte2084', color_space='bt2020_nc', color_range='tv')
        self.assertTrue(_color_ok(data))
        del data['color_primaries']
        self.assertFalse(_color_ok(data))

    def test_return_count_and_renamed_parameters(self) -> None:
        def encoder(command, preset, metadata, path, environment, extra=None):
            count = 0
            frame = yield
            while frame is not None:
                count += 1
                frame = yield
            return count
        args = ['ffmpeg', '-pix_fmt', 'rgb48le', '-s', '1x1', '-r', '24', '-i', '-']
        with patch('nodes.truehdr.hdr_metadata.finalize_metadata') as finalize:
            gen = wrap_process(encoder, lambda: torch.device('cpu'))(args, {'truehdr_metadata': '1'}, {}, 'a.mp4', None)
            next(gen)
            gen.send(raw_frame(torch.full((1, 1, 3), 100.)))
            self.assertEqual(gen.send(None), 1)
            gen.close()
            self.assertEqual(finalize.call_count, 1)

    def test_early_generator_exit(self) -> None:
        def encoder(args, video_format, video_metadata, file_path, env):
            yield
            return 0
        args = ['ffmpeg', '-pix_fmt', 'rgb48le', '-s', '1x1', '-r', '24', '-i', '-']
        gen = wrap_process(encoder, lambda: torch.device('cpu'))(args, {'truehdr_metadata': '1'}, {}, 'a.mp4', None)
        next(gen)
        with self.assertRaisesRegex(RuntimeError, 'before EOF'):
            gen.send(raw_frame(torch.full((1, 1, 3), 100.)))

    def test_sdr_tensor_rejected_for_hdr_export(self) -> None:
        from nodes.TrueHDR import SolricksTrueHDR
        def combine(self, images=None, format='image/gif'):
            return images
        wrapped = wrap_combine(combine)
        sdr, = SolricksTrueHDR().apply(torch.rand(1, 8, 8, 3), format="SDR")
        with self.assertRaisesRegex(ValueError, 'requires format=HDR10'):
            wrapped(None, images=sdr, format='video/TrueHDR-HDR10.json')
        self.assertIs(wrapped(None, images=sdr, format='video/h264-mp4'), sdr)

    def test_peak_per_output_and_context_reset(self) -> None:
        from nodes.TrueHDR import SolricksTrueHDR
        def encoder(args, video_format, video_metadata, file_path, env):
            frame = yield
            while frame is not None:
                frame = yield
            return 1
        process = wrap_process(encoder, lambda: torch.device('cpu'))
        args = ['ffmpeg', '-pix_fmt', 'rgb48le', '-s', '1x1', '-r', '24', '-i', '-']
        def combine(self, images=None, format='image/gif'):
            if format == 'image/gif':
                return _PEAK.get()
            gen = process(args, {'truehdr_metadata': '1'}, {}, 'a.mp4', None)
            next(gen)
            gen.send(raw_frame(torch.full((1, 1, 3), 100.)))
            gen.send(None)
            gen.close()
        combine = wrap_combine(combine)
        source = torch.full((1, 1, 1, 3), .5)
        a, = SolricksTrueHDR().apply(source, peak_nits=400, format="HDR10")
        b, = SolricksTrueHDR().apply(source, peak_nits=1600, format="HDR10")
        with patch('nodes.truehdr.hdr_metadata.finalize_metadata') as finalize:
            for x in (b, a, b):
                combine(None, images=x, format='video/TrueHDR-HDR10.json')
            self.assertEqual([call.kwargs['peak_nits'] for call in finalize.call_args_list], [1600, 400, 1600])
        self.assertIsNone(_PEAK.get())
        self.assertIsNone(combine(None, images=a))

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'FFmpeg and FFprobe required')
    def test_audio_preserved_and_selected_mastering_peak(self) -> None:
        if 'libx265' not in subprocess.check_output(['ffmpeg', '-hide_banner', '-encoders'], text=True):
            self.skipTest('libx265 unavailable')
        root = Path(__file__).resolve().parents[1]
        preset = json.loads((root / 'nodes/truehdr/hdr_formats/TrueHDR-HDR10.json').read_text())
        data = raw_frame(torch.full((32, 64, 3), 200.)) * 12
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'with_audio.mp4'
            args = ['ffmpeg', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb48le', '-s', '64x32', '-r', '24', '-i', '-',
                    '-f', 'lavfi', '-i', 'sine=frequency=440:sample_rate=48000:duration=0.5',
                    '-f', 'lavfi', '-i', 'sine=frequency=880:sample_rate=48000:duration=0.5',
                    '-map', '0:v:0', '-map', '1:a:0', '-map', '2:a:0']
            subprocess.run(args + preset['main_pass'] + ['-c:a', 'aac', str(path)], input=data, capture_output=True, check=True)
            def checksum(stream):
                return subprocess.check_output(['ffmpeg', '-v', 'error', '-i', str(path), '-map', stream, '-c', 'copy' if stream.startswith('0:a') else 'rawvideo', '-f', 'hash', '-'])
            hashes = [checksum(s) for s in ('0:v:0', '0:a:0', '0:a:1')]
            for peak in (400,):
                finalize_metadata('ffmpeg', path, '24', 201, 201, peak_nits=peak)
                self.assertEqual([checksum(s) for s in ('0:v:0', '0:a:0', '0:a:1')], hashes)
                info = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-show_streams', '-select_streams', 'v:0', '-show_frames', '-read_intervals', '%+#1', '-of', 'json', str(path)]))
                side = {s['side_data_type']: s for s in info['frames'][0]['side_data_list']}
                self.assertEqual(side['Mastering display metadata']['max_luminance'], '4000000/10000')
                self.assertEqual(side['Content light level metadata']['max_content'], 201)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_gpu_light_levels(self) -> None:
        data = raw_frame(torch.rand(16, 24, 3) * 1000)
        a, b = (LightLevels(torch.device(d), 24, 16) for d in ('cpu', 'cuda'))
        a.update(data)
        b.update(data)
        self.assertLessEqual(max(abs(x - y) for x, y in zip(a.values(), b.values())), 1)


if __name__ == '__main__':
    unittest.main()
