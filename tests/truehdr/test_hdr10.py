# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# HDR10 Tests

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from nodes.truehdr.hdr10 import expand_sdr, pq_encode, pq_decode, to_hdr10, SOURCE_FORMATS, resolve_source
from nodes.truehdr.hdr_metadata import LightLevels, finalize_metadata


class HDR10Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(min(4, torch.get_num_threads()))

    def test_source_selection(self) -> None:
        self.assertEqual(SOURCE_FORMATS, ('SDR (sRGB)', 'SDR (BT.709)', 'HDR10 (BT.2020 PQ)'))
        for source in SOURCE_FORMATS:
            with self.subTest(source=source):
                self.assertEqual(resolve_source(source), source)
        for source in ('Auto', 'invalid'):
            with self.subTest(source=source), self.assertRaises(ValueError):
                resolve_source(source)

    def test_peak_is_ceiling_not_normalization(self) -> None:
        x = torch.full((8, 8, 3), .80)
        nits = expand_sdr(x, 1000)
        self.assertLess(float(nits.max()), 1000.)
        self.assertGreater(float(nits.max()), 100.)
        self.assertAlmostEqual(float(expand_sdr(torch.ones_like(x), 1000).max()), 1000., places=2)

    def test_pq_reference(self) -> None:
        nits = torch.tensor([0., 100., 203., 1000., 10000.], dtype=torch.float64)
        codes = torch.tensor([0., .50807842, .58068888, .75182710, 1.], dtype=torch.float64)
        self.assertTrue(torch.allclose(pq_encode(nits), codes, atol=1e-6))
        self.assertTrue(torch.allclose(pq_decode(pq_encode(nits)), nits, atol=1e-7, rtol=1e-9))

    def test_neutral_peak_and_midtones(self) -> None:
        x = torch.tensor([0., .5, .75, 1.]).view(1, 4, 1).expand(1, 4, 3)
        a, b = expand_sdr(x, 400), expand_sdr(x, 1000)
        self.assertTrue(torch.allclose(a[:, :3], b[:, :3], atol=.002))
        self.assertAlmostEqual(float(b[0, 3].max()), 1000., places=2)
        self.assertTrue(torch.allclose(b[..., 0], b[..., 1], atol=.002))
        self.assertTrue(torch.allclose(b[..., 1], b[..., 2], atol=.002))

    def test_709_to_2020(self) -> None:
        rgb = torch.eye(3).unsqueeze(0)
        result = expand_sdr(rgb) / 203
        expected = torch.tensor([[.627404, .069097, .016391], [.329283, .919540, .088013], [.043313, .011362, .895595]])
        self.assertTrue(torch.allclose(result[0, [0, 2]], expected[[0, 2]], atol=2e-6))
        self.assertTrue(torch.allclose(result[0, 1] / result[0, 1].sum(), expected[1] / expected[1].sum(), atol=2e-6))

    def test_finite_and_nonmutation(self) -> None:
        x = torch.tensor([float('nan'), float('inf'), -1.]).view(1, 1, 3)
        y = expand_sdr(x)
        self.assertTrue(torch.isfinite(y).all())
        self.assertTrue(torch.isnan(x[0, 0, 0]))
        self.assertGreaterEqual(float(y.min()), 0.)
        self.assertLessEqual(float(y.max()), 1000.)

    def test_input_transfer(self) -> None:
        x = torch.full((2, 2, 3), .5)
        self.assertGreater(float(expand_sdr(x, transfer='sRGB').mean()), float(expand_sdr(x, transfer='BT.709 / gamma 2.4').mean()))

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'FFmpeg and FFprobe required')
    def test_video_combine_format(self) -> None:
        from nodes.TrueHDR import SolricksTrueHDR
        if 'libx265' not in subprocess.check_output(['ffmpeg', '-hide_banner', '-encoders'], text=True):
            self.skipTest('libx265 unavailable')
        root = Path(__file__).resolve().parents[2]
        preset = json.loads((root / 'nodes/truehdr/hdr_formats/TrueHDR-HDR10.json').read_text())
        self.assertEqual(preset['input_color_depth'], '16bit')
        x = torch.linspace(0, 1, 128).view(1, 1, 128, 1).expand(4, 64, 128, 3).contiguous()
        sdr, = SolricksTrueHDR().apply(x, strength=0, format="HDR10")
        converter = LightLevels(torch.device("cpu"), 128, 64)
        raw = b"".join(converter.convert((f.numpy() * 65535 + .5).clip(0, 65535).astype('<u2').tobytes(), 1000, sdr._solricks_truehdr_transfer) for f in sdr)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'hdr.mp4'
            args = ['ffmpeg', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb48le', '-s', '128x64', '-r', '48', '-i', '-']
            subprocess.run(args + preset['main_pass'] + [str(path)], input=raw, capture_output=True, check=True)
            levels = LightLevels(torch.device('cpu'), 128, 64)
            for i in range(4):
                levels.update(raw[i*128*64*6:(i+1)*128*64*6])
            cll, fall = levels.values()
            self.assertGreater(cll, 900)
            self.assertGreater(fall, 60)
            finalize_metadata('ffmpeg', path, '48', cll, fall, peak_nits=1000)
            data = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-show_streams', '-show_frames', '-read_intervals', '%+0.1', '-of', 'json', str(path)]))
            v = data['streams'][0]
            self.assertEqual((v['codec_name'], v['profile'], v['pix_fmt']), ('hevc', 'Main 10', 'yuv420p10le'))
            self.assertEqual((v['color_primaries'], v['color_transfer'], v['color_space'], v['color_range']), ('bt2020', 'smpte2084', 'bt2020nc', 'tv'))
            self.assertEqual(v['nb_frames'], '4')
            self.assertEqual(v['avg_frame_rate'], '48/1')
            side = {s['side_data_type']: s for s in data['frames'][0]['side_data_list']}
            self.assertEqual(side['Mastering display metadata']['max_luminance'], '10000000/10000')
            self.assertEqual((side['Content light level metadata']['max_content'], side['Content light level metadata']['max_average']), (cll, fall))
            decoded = subprocess.check_output(['ffmpeg', '-v', 'error', '-i', str(path), '-frames:v', '1', '-pix_fmt', 'yuv420p10le', '-f', 'rawvideo', '-'])
            import struct
            y = torch.tensor(struct.unpack('<8192H', decoded[:16384]), dtype=torch.float32)
            self.assertGreater(float(pq_decode(((y.max() - 64) / 876).clamp(0, 1))), 800.)

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'FFmpeg and FFprobe required')
    def test_nvenc_pq_format(self) -> None:
        root = Path(__file__).resolve().parents[2]
        preset = json.loads((root / 'nodes/truehdr/hdr_formats/TrueHDR-PQ-NVENC.json').read_text())
        self.assertIn('hevc_nvenc', preset['main_pass'])
        self.assertEqual(preset['input_color_depth'], '16bit')
        if not torch.cuda.is_available():
            self.skipTest('CUDA unavailable')
        if 'hevc_nvenc' not in subprocess.check_output(['ffmpeg', '-hide_banner', '-encoders'], text=True):
            self.skipTest('NVENC unavailable in FFmpeg')
        width, height = 256, 256
        x = torch.linspace(0, 1, width).view(1, width, 1).expand(height, width, 3).contiguous()
        raw = (to_hdr10(x).numpy() * 65535 + .5).clip(0, 65535).astype('<u2').tobytes()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'pq.mp4'
            args = ['ffmpeg', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb48le', '-s', f'{width}x{height}', '-r', '24', '-i', '-']
            result = subprocess.run(args + preset['main_pass'] + [str(path)], input=raw, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr.decode('utf-8', errors='replace'))
            levels = LightLevels(torch.device('cuda'), width, height)
            levels.update(raw)
            finalize_metadata('ffmpeg', path, '24', *levels.values())
            data = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-show_streams', '-of', 'json', str(path)]))
            v = data['streams'][0]
            self.assertEqual((v['codec_name'], v['profile'], v['pix_fmt']), ('hevc', 'Main 10', 'yuv420p10le'))
            self.assertEqual((v['color_primaries'], v['color_transfer'], v['color_space']), ('bt2020', 'smpte2084', 'bt2020nc'))

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_cuda_parity(self) -> None:
        x = torch.rand(64, 128, 3)
        self.assertTrue(torch.allclose(expand_sdr(x), expand_sdr(x.cuda()).cpu(), atol=.02, rtol=1e-4))

if __name__ == '__main__':
    unittest.main()
