# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# TrueHDR Tests

import sys
from types import SimpleNamespace
import unittest
from pathlib import Path
from unittest.mock import patch
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from nodes.TrueHDR import SolricksTrueHDR, NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS, _register_video_format
from nodes.truehdr.hdr_engine import enhance_frame, enhance_video_frame, stabilize_frame, PROFILES, VERSION


class TrueHDRTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(min(4, torch.get_num_threads()))
        torch.manual_seed(42)

    def test_sdr_matches_original_engine_exactly(self) -> None:
        x = torch.rand(3, 24, 32, 3)
        node = SolricksTrueHDR()
        for mode in PROFILES:
            y, = node.apply(x, mode=mode, format="SDR")
            expected, = node._enhance(x, mode=mode)
            torch.testing.assert_close(y, expected, rtol=0, atol=0)
            self.assertEqual(y.device, x.device)
            self.assertEqual(y.dtype, torch.float32)
        self.assertIs(node.apply(x, strength=0, format="SDR")[0], x)
        with self.assertRaisesRegex(ValueError, 'does not tone-map'):
            node.apply(x, format='SDR', source_format='HDR10 (BT.2020 PQ)')

    def test_adaptive_output_budget(self) -> None:
        from nodes.TrueHDR import _gpu_output_fits, _allocate_output
        x = torch.empty(12, 64, 64, 3)
        device = torch.device('cuda:1')
        with patch('torch.cuda.mem_get_info', return_value=(8 * 1024**3, 16 * 1024**3)):
            self.assertTrue(_gpu_output_fits(x, device))
        with patch('torch.cuda.mem_get_info', return_value=(32 * 1024**2, 16 * 1024**3)):
            self.assertFalse(_gpu_output_fits(x, device))
            self.assertEqual(_allocate_output(x, device, True).device.type, 'cpu')
        with patch('torch.cuda.mem_get_info', side_effect=RuntimeError('unavailable')):
            self.assertFalse(_gpu_output_fits(x, device))
        with patch('torch.cuda.mem_get_info') as mem:
            self.assertEqual(_allocate_output(x, device, False).device.type, 'cpu')
            mem.assert_not_called()

    def test_gpu_budget_accounts_for_reusable_cache(self):
        from nodes.TrueHDR import _gpu_output_fits, _GIB
        x = torch.empty((256, 1080, 1920, 3), device='meta')
        with patch('torch.cuda.mem_get_info', return_value=(4 * _GIB, 24 * _GIB)), \
             patch('torch.cuda.memory_reserved', return_value=12 * _GIB), \
             patch('torch.cuda.memory_allocated', return_value=2 * _GIB):
            self.assertTrue(_gpu_output_fits(x, torch.device('cuda:1')))
        with patch('torch.cuda.mem_get_info', return_value=(4 * _GIB, 24 * _GIB)), \
             patch('torch.cuda.memory_reserved', return_value=2 * _GIB), \
             patch('torch.cuda.memory_allocated', return_value=2 * _GIB):
            self.assertFalse(_gpu_output_fits(x, torch.device('cuda:1')))

    def test_file_backed_budget_selection(self) -> None:
        from nodes.TrueHDR import _should_spill, _GIB
        x = torch.empty((451, 2240, 1254, 3), device="meta")
        self.assertTrue(_should_spill(x, 30 * _GIB))
        self.assertFalse(_should_spill(x, 128 * _GIB))
        self.assertTrue(_should_spill(x, None))
        small = torch.empty((2, 32, 32, 3))
        self.assertFalse(_should_spill(small, 8 * _GIB))

    def test_file_backed_fp32_parity_and_lifetime(self) -> None:
        import gc
        import tempfile
        import weakref
        from nodes.TrueHDR import _mapped_output, _flush_output
        x = torch.rand(3, 32, 64, 3)
        with tempfile.TemporaryDirectory() as directory:
            with patch('nodes.TrueHDR._temp_directories', return_value=[directory]):
                mapped = _mapped_output(x)
            ref = weakref.ref(mapped._solricks_memory_map)
            mapped.copy_(x)
            _flush_output(mapped, len(x), final=True)
            self.assertEqual(mapped.dtype, torch.float32)
            torch.testing.assert_close(mapped, x, rtol=0, atol=0)
            view = mapped[1:]
            del mapped
            gc.collect()
            self.assertIsNotNone(ref())
            torch.testing.assert_close(view, x[1:], rtol=0, atol=0)
            del view
            gc.collect()
            self.assertIsNone(ref())
            self.assertEqual(list(Path(directory).iterdir()), [])

    def test_file_backed_node_parity_all_profiles(self) -> None:
        x = torch.rand(4, 48, 64, 3)
        node = SolricksTrueHDR()
        with patch('nodes.TrueHDR._device', return_value=torch.device('cpu')):
            for mode in PROFILES:
                expected, = node.apply(x, mode=mode, format='HDR10')
                with patch('nodes.TrueHDR._should_spill', return_value=True):
                    result, = node.apply(x, mode=mode, format='HDR10')
                torch.testing.assert_close(result, expected, rtol=0, atol=0)
                self.assertEqual(result._solricks_truehdr_peak, 1000)
                self.assertEqual(result._solricks_truehdr_transfer, 'sRGB')
                self.assertEqual(result._solricks_truehdr_format, 'HDR10')
                self.assertFalse(hasattr(result, '_solricks_memory_map'))
                self.assertTrue(torch.equal(torch.cat((x, result), dim=2)[:, :, 64:], expected))

    def test_file_backed_disk_failure_policy(self) -> None:
        from nodes.TrueHDR import _allocate_host_output, _GIB
        x = torch.rand(2, 16, 16, 3)
        with patch('nodes.TrueHDR._should_spill', return_value=True), \
             patch('nodes.TrueHDR._mapped_output', side_effect=RuntimeError('disk full')):
            with patch('nodes.TrueHDR._available_ram', return_value=8 * _GIB):
                self.assertEqual(_allocate_host_output(x).device.type, 'cpu')
            with patch('nodes.TrueHDR._available_ram', return_value=1024):
                with self.assertRaisesRegex(RuntimeError, 'shorter video batches'):
                    _allocate_host_output(x)

    def test_copy_completed_frames_to_mapped_output(self) -> None:
        from nodes.TrueHDR import _mapped_output, _copy_completed_frames, _flush_output
        x = torch.rand(5, 16, 32, 3)
        host = _mapped_output(x)
        with patch('nodes.TrueHDR._FLUSH_BYTES', 4096):
            _copy_completed_frames(host, x, 3)
            host[3:].copy_(x[3:])
            _flush_output(host, len(x), final=True)
        torch.testing.assert_close(host, x, rtol=0, atol=0)

    def test_hybrid_budget_direct_vs_compare(self) -> None:
        from nodes.TrueHDR import _should_spill, _GIB
        x = torch.empty((451, 2240, 1254, 3), device="meta")
        self.assertFalse(_should_spill(x, 30 * _GIB, reserve_batches=0))
        self.assertTrue(_should_spill(x, 30 * _GIB, reserve_batches=2))
        self.assertTrue(_should_spill(x, 15 * _GIB, reserve_batches=0))
        self.assertFalse(_should_spill(x, 64 * _GIB, reserve_batches=2))
        small = torch.empty((1, 64, 64, 3))
        self.assertTrue(_should_spill(small, 128 * 1024**2))

    def test_writeback_size_tracks_available_ram(self) -> None:
        from nodes.TrueHDR import _writeback_bytes, _GIB
        mib = 1024**2
        self.assertEqual(_writeback_bytes(None), 128 * mib)
        self.assertEqual(_writeback_bytes(2 * _GIB), 128 * mib)
        self.assertEqual(_writeback_bytes(8 * _GIB), 256 * mib)
        self.assertEqual(_writeback_bytes(64 * _GIB), 512 * mib)

    def test_async_writeback_overlap_and_parity(self) -> None:
        import mmap
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event
        from nodes.TrueHDR import _mapped_output, _flush_output, _flush_range
        width = mmap.ALLOCATIONGRANULARITY // 4
        x = torch.rand(3, 1, width, 3)
        y = _mapped_output(x)
        entered, release = Event(), Event()
        calls = []
        def flush(mapping, start, end):
            calls.append((start, end))
            entered.set()
            if not release.wait(5):
                raise RuntimeError("writeback timed out")
            _flush_range(mapping, start, end)
        with patch('nodes.TrueHDR._FLUSH_BYTES', mmap.ALLOCATIONGRANULARITY), \
             patch('nodes.TrueHDR._flush_range', side_effect=flush), \
             ThreadPoolExecutor(max_workers=1) as writer:
            y[0].copy_(x[0])
            _flush_output(y, 1, writer=writer)
            try:
                self.assertTrue(entered.wait(5))
                self.assertFalse(y._solricks_writeback.done())
                y[1:].copy_(x[1:])
            finally:
                release.set()
            _flush_output(y, 2, writer=writer)
            _flush_output(y, 3, final=True, writer=writer)
        self.assertEqual(calls, [(0, x[0].numel() * 4), (x[0].numel() * 4, x[:2].numel() * 4),
                                 (x[:2].numel() * 4, x.numel() * 4)])
        self.assertFalse(hasattr(y, '_solricks_writeback'))
        self.assertFalse(hasattr(y, '_solricks_memory_map'))
        torch.testing.assert_close(y, x, rtol=0, atol=0)

    def test_async_writeback_failure_is_reported(self) -> None:
        import mmap
        from concurrent.futures import ThreadPoolExecutor
        from nodes.TrueHDR import _mapped_output, _flush_output
        x = torch.rand(2, 1, mmap.ALLOCATIONGRANULARITY // 4, 3)
        y = _mapped_output(x)
        y.copy_(x)
        with patch('nodes.TrueHDR._FLUSH_BYTES', mmap.ALLOCATIONGRANULARITY), \
             patch('nodes.TrueHDR._flush_range', side_effect=OSError('disk write failed')), \
             ThreadPoolExecutor(max_workers=1) as writer:
            _flush_output(y, 1, writer=writer)
            with self.assertRaisesRegex(OSError, 'disk write failed'):
                _flush_output(y, 2, final=True, writer=writer)

    def test_interruption_waits_for_writeback(self) -> None:
        import mmap
        from threading import Event
        from nodes.TrueHDR import _flush_range
        x = torch.rand(3, 128, 128, 3)
        flushed = Event()
        def flush(*args):
            _flush_range(*args)
            flushed.set()
        with patch('nodes.TrueHDR._device', return_value=torch.device('cpu')), \
             patch('nodes.TrueHDR._should_spill', return_value=True), \
             patch('nodes.TrueHDR._writeback_bytes', return_value=mmap.ALLOCATIONGRANULARITY), \
             patch('nodes.TrueHDR._available_ram', return_value=2 * 1024**3), \
             patch('nodes.TrueHDR._flush_range', side_effect=flush), \
             patch('nodes.TrueHDR._interrupt', side_effect=[None, RuntimeError('interrupted')]):
            with self.assertRaisesRegex(RuntimeError, 'interrupted'):
                SolricksTrueHDR()._enhance(x)
        self.assertTrue(flushed.is_set())

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA device unavailable')
    def test_hdr_output_cuda_and_cpu_spill(self) -> None:
        from nodes.TrueHDR import _render
        x = torch.rand(3, 32, 32, 3)
        node = SolricksTrueHDR()
        with patch('nodes.TrueHDR._device', return_value=torch.device('cpu')):
            expected, = node.apply(x, format='HDR10')
        with patch('nodes.TrueHDR._gpu_output_fits', return_value=True):
            out, = node.apply(x.cuda(), format='HDR10')
            self.assertEqual(out.device.type, 'cuda')
            torch.testing.assert_close(out.cpu(), expected, atol=5e-4, rtol=5e-4)
            calls = 0
            def simulate(*args, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise torch.cuda.OutOfMemoryError('simulated')
                return _render(*args, **kwargs)
            with patch('nodes.TrueHDR._render', side_effect=simulate):
                spilled, = node.apply(x.cuda(), format='HDR10')
            self.assertEqual(spilled.device.type, 'cpu')
            torch.testing.assert_close(spilled, expected, atol=5e-4, rtol=5e-4)

    def test_direct_video_output_detection(self) -> None:
        from nodes.TrueHDR import _direct_video_output
        graph = {"8": {"class_type": "VHS_VideoCombine", "inputs": {"images": ["7", 0]}}}
        self.assertTrue(_direct_video_output(graph, "7"))
        self.assertFalse(_direct_video_output(graph, "9"))
        self.assertFalse(_direct_video_output(None, "7"))
        graph["9"] = {"class_type": "ImageConcatenate", "inputs": {"image1": ["7", 0]}}
        self.assertFalse(_direct_video_output(graph, "7"))

    def test_direct_video_requests_cuda_from_cpu_input(self) -> None:
        x = torch.rand(2, 16, 16, 3)
        graph = {"8": {"class_type": "VHS_VideoCombine", "inputs": {"images": ["7", 0]}}}
        def allocate(images, device, prefer_cuda, *, reserve_batches):
            self.assertTrue(prefer_cuda)
            self.assertEqual(reserve_batches, 0)
            return torch.empty_like(images)
        with patch('nodes.TrueHDR._device', return_value=torch.device('cpu')), \
             patch('nodes.TrueHDR._allocate_output', side_effect=allocate):
            y, = SolricksTrueHDR().apply(x, prompt=graph, unique_id="7")
        self.assertEqual(y._solricks_truehdr_peak, 1000)
        self.assertEqual(y.dtype, torch.float32)

    def test_downstream_reserve(self):
        from nodes.TrueHDR import _downstream_reserve
        graph = {"2": {"class_type": "PreviewImage", "inputs": {"images": ["1", 0]}}}
        self.assertEqual(_downstream_reserve(graph, "1"), 0)
        graph["3"] = {"class_type": "ImageConcatenateMulti", "inputs": {"image1": ["1", 0]}}
        self.assertEqual(_downstream_reserve(graph, "1"), 2)
        self.assertEqual(_downstream_reserve(None, "1"), 2)

    def test_adaptive_writeback_batches_when_ram_is_available(self):
        import mmap
        from nodes.TrueHDR import _mapped_output, _flush_output, _flush_range
        page = mmap.ALLOCATIONGRANULARITY
        x = torch.rand(3, 1, page // 4, 3)
        out = _mapped_output(x)
        out._solricks_adaptive_writeback = True
        out._solricks_flush_bytes = page
        out.copy_(x)
        with patch('nodes.TrueHDR._GIB', 8 * page), \
             patch('nodes.TrueHDR._available_ram', return_value=32 * page), \
             patch('nodes.TrueHDR._flush_range', wraps=_flush_range) as flush:
            _flush_output(out, 1)
            self.assertEqual(flush.call_count, 0)
            _flush_output(out, 2)
            self.assertEqual(flush.call_count, 1)
            _flush_output(out, 3, final=True)
            self.assertEqual(flush.call_count, 2)
        torch.testing.assert_close(out, x, rtol=0, atol=0)

    def test_transfer_budget_is_bounded(self):
        from nodes.truehdr.transfer import block_frames
        x = torch.empty((451, 2240, 1254, 3), device='meta')
        count = block_frames(x, 32 * 1024**3)
        self.assertGreater(count, 0)
        self.assertLessEqual(count * 2 * x[0].numel() * 4, 128 * 1024**2)
        self.assertEqual(block_frames(x, 512 * 1024**2), 0)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA device unavailable')
    def test_pinned_double_buffer_exact_order_and_partial_block(self):
        from nodes.truehdr.transfer import HostTransfer
        x = torch.rand(7, 64, 64, 3, device='cuda')
        out = torch.empty_like(x, device='cpu')
        completed = []
        transfer = HostTransfer(out, x.device, 2, completed.append)
        try:
            for i, frame in enumerate(x):
                transfer.submit(i, frame)
            transfer.finish()
        finally:
            transfer.close()
        self.assertEqual(completed, [2, 4, 6, 7])
        torch.testing.assert_close(out, x.cpu(), atol=0, rtol=0)

    def test_shadow_protection_all_modes(self) -> None:
        base = torch.linspace(.015, .12, 96).expand(64, 96)
        x = base.unsqueeze(-1).expand(-1, -1, 3).contiguous()
        for mode in PROFILES:
            state = None
            for shift in (0., .002, -.002):
                frame = x + shift
                y, state = enhance_video_frame(frame, mode, 2., state)
                self.assertTrue((y >= frame * .90 - 1e-6).all())

    def test_chroma_preservation_strong(self) -> None:
        x = torch.tensor([.72, .35, .22]).expand(32, 48, 3).contiguous()
        y = enhance_frame(x, 'Strong', 1.)
        before = (x.amax(-1) - x.amin(-1)).mean()
        after = (y.amax(-1) - y.amin(-1)).mean()
        self.assertLess(float(after / before), 1.16)
        self.assertGreater(float(after / before), .85)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA device unavailable')
    def test_cpu_input_direct_video_cuda_output(self) -> None:
        x = torch.rand(2, 16, 16, 3)
        graph = {"8": {"class_type": "VHS_VideoCombine", "inputs": {"images": ["7", 0]}}}
        with patch('nodes.TrueHDR._gpu_output_fits', return_value=True):
            y, = SolricksTrueHDR().apply(x, prompt=graph, unique_id="7")
            self.assertEqual(y.device.type, 'cuda')
            self.assertEqual(y._solricks_truehdr_peak, 1000)
            graph["9"] = {"class_type": "ImageConcatenate", "inputs": {"image1": ["7", 0]}}
            z, = SolricksTrueHDR().apply(x, prompt=graph, unique_id="7")
            self.assertEqual(z.device.type, 'cpu')
            torch.testing.assert_close(y.cpu(), z, atol=5e-4, rtol=5e-4)

    def test_device_cpu_without_cuda(self) -> None:
        from nodes.TrueHDR import _device
        with patch('torch.cuda.is_available', return_value=False):
            self.assertEqual(_device(), torch.device('cpu'))

    def test_active_cuda_device(self) -> None:
        from nodes.TrueHDR import _device
        for selected, expected in (('cuda:1', 'cuda:1'), ('cuda', 'cuda:2'), ('cpu', 'cpu')):
            mm = SimpleNamespace(get_torch_device=lambda: torch.device(selected))
            comfy = SimpleNamespace(model_management=mm)
            with patch.dict(sys.modules, {'comfy': comfy, 'comfy.model_management': mm}), \
                 patch('torch.cuda.is_available', return_value=True), \
                 patch('torch.cuda.current_device', return_value=2):
                self.assertEqual(_device(), torch.device(expected))

    def test_cuda_device_without_comfy(self) -> None:
        from nodes.TrueHDR import _device
        with patch.dict(sys.modules, {'comfy': None}), \
             patch('torch.cuda.is_available', return_value=True), \
             patch('torch.cuda.current_device', return_value=1):
            self.assertEqual(_device(), torch.device('cuda:1'))

    def test_registration(self) -> None:
        self.assertIs(NODE_CLASS_MAPPINGS['SolricksTrueHDR'], SolricksTrueHDR)
        self.assertEqual(NODE_DISPLAY_NAME_MAPPINGS['SolricksTrueHDR'], 'TrueHDR')
        required = SolricksTrueHDR.INPUT_TYPES()['required']
        self.assertEqual(list(required), ['images', 'mode', 'strength', 'peak_nits', 'format'])
        self.assertEqual(required['mode'][1]['default'], 'Natural')
        self.assertEqual(required['format'], (['SDR', 'HDR10'], {'default': 'HDR10'}))
        self.assertEqual(required['peak_nits'][1]['default'], 1000)
        self.assertEqual(SolricksTrueHDR.RETURN_TYPES, ('IMAGE',))
        self.assertEqual(SolricksTrueHDR.INPUT_TYPES()['optional']['source_format'],
                         (['SDR (sRGB)', 'SDR (BT.709)', 'HDR10 (BT.2020 PQ)'], {'default': 'SDR (sRGB)'}))
        self.assertNotIn('source_file', SolricksTrueHDR.INPUT_TYPES()['optional'])

    def test_video_format_registration(self) -> None:
        key = "VHS_video_formats"
        directory = str(ROOT / "nodes/truehdr/hdr_formats")
        for existing in ({}, {key: ((), {".json"})},
                         {key: (["other_formats"], {".json", ".txt"})}):
            previous_paths, previous_exts = existing.get(key, ([], set()))
            registry = SimpleNamespace(folder_names_and_paths=dict(existing),
                                       filename_list_cache={key: object()})
            with patch.dict(sys.modules, {"folder_paths": registry}):
                _register_video_format()
                _register_video_format()
            paths, extensions = registry.folder_names_and_paths[key]
            self.assertEqual(paths, [*previous_paths, directory])
            self.assertEqual(extensions, set(previous_exts) | {".json"})
            self.assertNotIn(key, registry.filename_list_cache)
            self.assertTrue((Path(paths[-1]) / "TrueHDR-HDR10.json").is_file())

    def test_video_format_without_comfyui(self) -> None:
        with patch.dict(sys.modules, {"folder_paths": None}):
            _register_video_format()

    def test_hdr10_dispatch(self) -> None:
        x = torch.rand(2, 32, 48, 3)
        node = SolricksTrueHDR()
        for mode in PROFILES:
            expected, = node.apply(x, mode, .8, 600, format="SDR")
            result, = node.apply(x, mode, .8, 600, format="HDR10")
            torch.testing.assert_close(result, expected, rtol=0, atol=0)
            self.assertEqual(result._solricks_truehdr_transfer, 'sRGB')
            self.assertEqual(result._solricks_truehdr_peak, 600)

    def test_existing_hdr10_is_not_converted_twice(self) -> None:
        from nodes.truehdr.hdr10 import pq_encode
        x = pq_encode(torch.linspace(0, 1000, 48).reshape(1, 1, 48, 1)).expand(2, 16, 48, 3).contiguous()
        for mode in PROFILES:
            y, = SolricksTrueHDR().apply(x, mode=mode, strength=2, format="HDR10", source_format="HDR10 (BT.2020 PQ)")
            torch.testing.assert_close(y, x, atol=0, rtol=0)

    def test_bt709_source_dispatch(self) -> None:
        x = torch.rand(2, 16, 24, 3)
        y, = SolricksTrueHDR().apply(x, strength=0, format='HDR10', source_format='SDR (BT.709)')
        torch.testing.assert_close(y, x, rtol=0, atol=0)
        self.assertEqual(y._solricks_truehdr_transfer, 'BT.709 / gamma 2.4')
        self.assertFalse(hasattr(x, '_solricks_truehdr_transfer'))

    def test_hdr10_invalid_settings(self) -> None:
        node = SolricksTrueHDR()
        for kwargs in ({'format': 'unknown'}, {'peak_nits': 0}, {'mode': 'unknown'}, {'strength': 3}, {'source_format': 'Auto'}, {'source_format': 'unknown'}):
            with self.assertRaises(ValueError):
                node.apply(torch.rand(1, 16, 16, 3), **kwargs)

    def test_zero_strength_still_exports_hdr(self) -> None:
        x = torch.rand(2, 16, 16, 3)
        result, = SolricksTrueHDR().apply(x, strength=0, format="HDR10")
        torch.testing.assert_close(result, x, rtol=0, atol=0)
        self.assertEqual(result.data_ptr(), x.data_ptr())
        self.assertEqual(result._solricks_truehdr_peak, 1000)
        self.assertFalse(hasattr(x, '_solricks_truehdr_peak'))

    def test_zero_identity(self) -> None:
        x = torch.rand(3, 32, 48, 3, dtype=torch.float16)
        self.assertIs(SolricksTrueHDR()._enhance(x, 'Strong', 0)[0], x)

    def test_modes_range_shape_and_nonmutation(self) -> None:
        x = torch.rand(2, 35, 49, 3)
        original = x.clone()
        for mode in PROFILES:
            for strength in (.05, 1, 2):
                y, = SolricksTrueHDR()._enhance(x, mode, strength)
                self.assertEqual(y.shape, x.shape)
                self.assertEqual(y.dtype, torch.float32)
                self.assertTrue(torch.isfinite(y).all())
                self.assertTrue(((y >= 0) & (y <= 1)).all())
        self.assertTrue(torch.equal(x, original))

    def test_strong_visible_difference(self) -> None:
        yy, xx = torch.meshgrid(torch.linspace(0, 1, 96), torch.linspace(0, 1, 128), indexing='ij')
        luma = .20 + .55 * xx + .012 * torch.sin(xx * 155) * torch.sin(yy * 140)
        x = torch.stack((luma + .05, luma, luma - .04), -1)
        natural = enhance_frame(x, 'Natural')
        strong = enhance_frame(x, 'Strong')
        self.assertGreater((strong-x).abs().mean().item(), .012)
        self.assertGreater((strong-x).abs().mean().item(), (natural-x).abs().mean().item())
        self.assertGreater(strong.std().item(), x.std().item())

    def test_flat_grayscale_no_texture_or_tint(self) -> None:
        for v in (0., .2, .5, .8, 1.):
            x = torch.full((23, 31, 3), v)
            y = enhance_frame(x)
            self.assertLess((y-y[0,0]).abs().max().item(), 1e-5)
            self.assertLess((y[...,0]-y[...,2]).abs().max().item(), 1e-5)
            if v in (0., 1.):
                self.assertTrue(torch.allclose(y, x, atol=1e-5))

    def test_temporal_repeat_and_batch_independence(self) -> None:
        a = torch.rand(32, 48, 3) * .2 + .15
        b = torch.rand(32, 48, 3) * .2 + .65
        node = SolricksTrueHDR()
        y, = node._enhance(torch.stack((a,b,a)))
        solo, = node._enhance(a.unsqueeze(0))
        self.assertTrue(torch.equal(y[0], y[2]))
        self.assertTrue(torch.equal(y[0], solo[0]))

    def test_small_perturbation(self) -> None:
        x = torch.rand(64, 64, 3) * .5 + .25
        y = enhance_frame(x)
        z = enhance_frame(x + .001)
        self.assertLess((y-z).abs().mean().item(), .005)

    def test_tiny_and_noncontiguous(self) -> None:
        for shape in ((1,1,3), (1,9,3), (12,1,3)):
            self.assertEqual(enhance_frame(torch.rand(shape)).shape, shape)
        x = torch.rand(2, 14, 16, 3).transpose(1,2)
        self.assertEqual(SolricksTrueHDR()._enhance(x)[0].shape, x.shape)

    def test_invalid_and_nonfinite(self) -> None:
        node = SolricksTrueHDR()
        for strength in (-1, 3, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                node._enhance(torch.rand(1, 4, 4, 3), strength=strength)
        with self.assertRaises(ValueError):
            node._enhance(torch.rand(1, 4, 4, 4))
        with self.assertRaises(ValueError):
            node._enhance(torch.rand(1, 4, 4, 3), mode='unknown')
        x = torch.rand(4, 4, 3)
        x[0,0] = float('nan')
        x[0,1] = float('inf')
        self.assertTrue(torch.isfinite(enhance_frame(x)).all())

    def test_4k_cpu(self) -> None:
        x = torch.full((2160, 3840, 3), .45)
        y = enhance_frame(x)
        self.assertEqual(x.shape, y.shape)
        self.assertTrue(torch.isfinite(y).all())

    def test_engine_zero_strength_contract(self) -> None:
        frame = torch.tensor([[[float('nan'), float('inf'), -float('inf')],
                               [-.5, .25, 1.5]]], dtype=torch.float16)
        expected = torch.tensor([[[0., 1., 0.], [0., .25, 1.]]])
        output = enhance_frame(frame, strength=0)
        self.assertEqual(output.dtype, torch.float32)
        self.assertEqual(output.device, frame.device)
        torch.testing.assert_close(output, expected, atol=0, rtol=0)
        video, state = enhance_video_frame(frame, strength=0)
        torch.testing.assert_close(video, expected, atol=0, rtol=0)
        self.assertIsNone(state)
        self.assertTrue(torch.isnan(frame[0, 0, 0]))

    def test_adaptive_grid_resolution(self) -> None:
        for h, w, side in ((12, 9, 12), (96, 128, 64), (720, 1280, 160),
                           (1088, 1952, 244), (2160, 3840, 256)):
            frame = torch.full((h, w, 3), .4)
            _, state = stabilize_frame(frame, frame)
            self.assertEqual(max(state.rgb.shape[-2:]), side)
            self.assertEqual(state.extrema.shape[-2:], state.rgb.shape[-2:])
            self.assertLessEqual(sum(t.numel() for t in (state.rgb, state.activity,
                                                       state.correction, state.extrema)), 7 * 256 * 256)

    def test_small_object_rejects_history(self) -> None:
        a = torch.full((512, 768, 3), .35)
        b = a.clone()
        a[160:162, 200:202] = .8
        b[280:282, 560:562] = .8
        _, state = stabilize_frame(a, a + .02)
        result, _ = stabilize_frame(b, b, state)
        self.assertLess((result[160:162, 200:202] - b[160:162, 200:202]).abs().max().item(), 1e-6)
        self.assertLess((result[280:282, 560:562] - b[280:282, 560:562]).abs().max().item(), 1e-6)
        self.assertGreater((result[40:80, 40:80] - b[40:80, 40:80]).mean().item(), .01)

    def test_video_version(self) -> None:
        self.assertEqual(VERSION, "0.2.0")
        self.assertEqual(SolricksTrueHDR.VERSION, VERSION)

    def test_temporal_reduces_small_correction_jitter(self) -> None:
        base = torch.linspace(.18, .80, 96).expand(64, 96)
        frames = [torch.stack([base + d] * 3, -1) for d in (0., .004, -.004, .004, -.004, 0.)]
        state = None
        raw, stabilized = [], []
        for frame in frames:
            raw.append(enhance_frame(frame) - frame)
            result, state = enhance_video_frame(frame, state=state)
            stabilized.append(result - frame)
        raw_jitter = torch.diff(torch.stack(raw), dim=0).abs().mean()
        temporal_jitter = torch.diff(torch.stack(stabilized), dim=0).abs().mean()
        self.assertLess(temporal_jitter, raw_jitter * .75)

    def test_scene_cut_and_flash_reset(self) -> None:
        a = torch.full((64, 80, 3), .25)
        b = torch.full_like(a, .80)
        _, state = enhance_video_frame(a)
        result, state = enhance_video_frame(b, state=state)
        self.assertTrue(torch.equal(result, enhance_frame(b)))
        result, _ = enhance_video_frame(a, state=state)
        self.assertTrue(torch.equal(result, enhance_frame(a)))

    def test_motion_rejects_history_at_moving_edge(self) -> None:
        a = torch.full((96, 128, 3), .25)
        a[:, 16:40] = .75
        b = torch.full_like(a, .25)
        b[:, 72:96] = .75
        _, state = enhance_video_frame(a)
        result, _ = enhance_video_frame(b, state=state)
        reference = enhance_frame(b)
        self.assertLess((result[:, 16:40] - reference[:, 16:40]).abs().max().item(), 1e-6)
        self.assertLess((result[:, 72:96] - reference[:, 72:96]).abs().max().item(), 1e-6)

    def test_state_bounded_and_no_full_frame_history(self) -> None:
        frame = torch.rand(144, 256, 3)
        _, state = enhance_video_frame(frame)
        self.assertEqual(state.rgb.shape[-1], 64)
        self.assertLessEqual(sum(t.numel() for t in (state.rgb, state.activity, state.correction, state.extrema)), 7 * 256 * 256)
        out, next_state = enhance_video_frame(frame, state=state)
        torch.testing.assert_close(out, enhance_frame(frame), atol=1e-6, rtol=0)
        self.assertIsNot(state, next_state)

    def test_state_not_shared_between_calls(self) -> None:
        a = torch.rand(32, 48, 3) * .5 + .2
        clip = torch.stack([a, a + .002, a - .002])
        devices = [torch.device('cpu')]
        if torch.cuda.is_available():
            devices.append(torch.device('cuda', torch.cuda.current_device()))
        for device in devices:
            with self.subTest(device=str(device)), patch('nodes.TrueHDR._device', return_value=device):
                node = SolricksTrueHDR()
                one, = node._enhance(clip)
                node._enhance(1 - clip)
                two, = node._enhance(clip)
                self.assertTrue(torch.equal(one, two))
                reference = enhance_frame(a.to(device)).to(one.device)
                self.assertTrue(torch.equal(one[0], reference))
                reference = enhance_frame(clip[1].to(device)).to(one.device)
                self.assertLessEqual((one[1] - reference).abs().max().item(), .02201)

    def test_temporal_resize_resets(self) -> None:
        _, state = enhance_video_frame(torch.rand(24, 32, 3))
        b = torch.rand(30, 40, 3)
        result, state = enhance_video_frame(b, state=state)
        self.assertTrue(torch.equal(result, enhance_frame(b)))
        self.assertEqual(state.shape, (30, 40))

    def test_simulated_oom_preserves_temporal_history(self) -> None:
        from nodes.TrueHDR import _process
        from contextlib import nullcontext
        base = torch.linspace(.18, .8, 48).expand(32, 48)
        x = torch.stack([torch.stack([base + d] * 3, -1) for d in (0., .004, -.004)])
        calls = []
        def simulate(frame, device, mode, strength, state=None, temporal=False):
            calls.append(device.type)
            if device.type == "cuda" and len(calls) == 2:
                raise torch.cuda.OutOfMemoryError("simulated second frame")
            return _process(frame, torch.device("cpu"), mode, strength, state, temporal)
        with patch('nodes.TrueHDR._device', return_value=torch.device('cpu')):
            expected, = SolricksTrueHDR()._enhance(x)
        with patch('nodes.TrueHDR._device', return_value=torch.device('cuda')), \
             patch('nodes.TrueHDR._process', side_effect=simulate), \
             patch('nodes.TrueHDR.HostTransfer.create', return_value=None), \
             patch('torch.cuda.device', return_value=nullcontext()), \
             patch('torch.cuda.empty_cache'):
            actual, = SolricksTrueHDR()._enhance(x)
        self.assertEqual(calls, ['cuda', 'cuda', 'cpu', 'cpu'])
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_existing_bright_range_protected(self) -> None:
        x = torch.linspace(.06, .98, 160).expand(96, 160)
        frame = x.unsqueeze(-1).expand(-1, -1, 3).contiguous()
        for mode in PROFILES:
            for strength in (1., 2.):
                out = enhance_frame(frame, mode, strength)
                self.assertLessEqual((out[frame >= .82] - frame[frame >= .82]).max().item(), 1e-6)
                self.assertLess((out[frame >= .96] - frame[frame >= .96]).abs().max().item(), .003)

    def test_exposure_guard_response(self) -> None:
        from nodes.truehdr.hdr_engine import _exposure_guard
        for a, b, low, high in ((.22, .62, 0., .05), (.06, .98, .8, 1.), (.87, .92, .8, 1.)):
            y = torch.linspace(a, b, 96).expand(64, 96)[None, None]
            guard = _exposure_guard(y).item()
            self.assertTrue(low <= guard <= high, guard)

    def test_temporal_highlights_not_lifted(self) -> None:
        base = torch.linspace(.07, .96, 96).expand(64, 96)
        state = None
        for d in (0., .004, -.004, .008, -.008):
            x = (base + d).unsqueeze(-1).expand(-1, -1, 3).contiguous()
            y, state = enhance_video_frame(x, state=state, strength=2.)
            self.assertLessEqual((y[x >= .82] - x[x >= .82]).max().item(), 1e-6)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA device unavailable')
    def test_cuda_parity_and_node(self) -> None:
        x = torch.rand(2, 128, 160, 3)
        cpu = enhance_frame(x[0])
        gpu = enhance_frame(x[0].cuda()).cpu()
        torch.testing.assert_close(cpu, gpu, atol=5e-4, rtol=5e-4)
        with patch('nodes.TrueHDR._device', return_value=torch.device('cuda')):
            out, = SolricksTrueHDR()._enhance(x)
        torch.testing.assert_close(out[0], gpu, atol=5e-4, rtol=5e-4)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA device unavailable')
    def test_cuda_oom_fallback(self) -> None:
        from nodes.TrueHDR import _process
        def simulate(frame, device, mode, strength, state=None, temporal=False):
            if device.type == 'cuda':
                raise torch.cuda.OutOfMemoryError('simulated')
            return _process(frame, device, mode, strength, state, temporal)
        x = torch.rand(2, 16, 16, 3)
        with patch('nodes.TrueHDR._device', return_value=torch.device('cuda')), patch('nodes.TrueHDR._process', side_effect=simulate):
            out, = SolricksTrueHDR()._enhance(x)
        torch.testing.assert_close(out[0], enhance_frame(x[0]))


if __name__ == '__main__':
    unittest.main()
