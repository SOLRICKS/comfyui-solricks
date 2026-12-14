# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
"""CPU validation of benchmark metrics and reporting helpers."""
import logging
import math
from pathlib import Path
import sys
import tempfile
import types
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "nodes"))
import MiniMaxH3Upscaler as h3
if __package__:
    from . import benchmark_h3 as bench
else:
    import benchmark_h3 as bench


class MetricsTests(unittest.TestCase):
    def test_exact_and_known_psnr(self):
        reference = torch.full((3, 32, 40, 3), 0.5)
        same = bench.compare_frames(reference, reference)
        self.assertTrue(same['identical'])
        self.assertIsNone(same['rgb_psnr_db'])
        self.assertAlmostEqual(same['rgb_ssim'], 1.0, places=5)
        result = bench.compare_frames(reference, reference + 0.125)
        self.assertFalse(result['identical'])
        self.assertAlmostEqual(result['rgb_psnr_db'], -10 * math.log10(0.125 ** 2), places=6)
        self.assertLess(result['rgb_ssim'], 1)
        self.assertEqual(result['temporal_delta_mae'], 0)

    def test_temporal_metric_detects_frame_reordering(self):
        reference = torch.arange(3, dtype=torch.float32).view(3,1,1,1).expand(3,32,32,3) / 4
        reordered = reference.flip(0)
        result = bench.compare_frames(reference, reordered)
        self.assertAlmostEqual(result['temporal_delta_mae'], 0.5)
        self.assertGreater(result['rgb_mse'], 0)

    def test_lpips_shape_range_and_aggregation_with_stub(self):
        reference = torch.zeros((2, 64, 96, 3))
        candidate = torch.ones_like(reference)
        def metric(a, b):
            self.assertEqual(tuple(a.shape), (1, 3, 32, 48))
            self.assertEqual(a.device.type, 'cpu')
            self.assertEqual(a.min().item(), -1)
            self.assertEqual(b.max().item(), 1)
            return torch.tensor(0.25)
        result = bench.compare_frames(reference, candidate, Mock(side_effect=metric), 48)
        self.assertAlmostEqual(result['lpips_alex'], 0.25)

    def test_bad_shape_and_nonfinite_rejected(self):
        ref = torch.zeros(2, 32, 32, 3)
        with self.assertRaises(ValueError):
            bench.compare_frames(ref, ref[:1])
        with self.assertRaises(ValueError):
            bench.compare_frames(ref, torch.full_like(ref, float('nan')))

    def test_actual_budget_and_decode_retry_tracking(self):
        log = bench.TrialLog()
        for message in ('Refinement token budget: 49152 (explicit).',
                        'VRAM limit reached; retrying with token budget 24576.',
                        'VRAM limit reached; retrying VAE decode with 20-token windows.'):
            log.emit(logging.LogRecord('test', logging.INFO, __file__, 1, message, (), None))
        self.assertEqual(log.budgets, [49152, 24576])
        self.assertEqual(log.decode_windows, [20])

    def test_gpu_trial_reporting_with_mocked_cuda_and_node(self):
        args = SimpleNamespace(upscale_model="upscale", megapixels=2.0, lora="refiner", no_source_detail=False)
        images = torch.zeros(2, 32, 32, 3)
        mm = SimpleNamespace(unload_all_models=Mock(), soft_empty_cache=Mock())
        def execute(*args, **kwargs):
            self.assertEqual(args[5], 0.8)
            self.assertEqual(args[7], 49152)
            self.assertEqual(kwargs["redraw_seed"], 42)
            self.assertEqual(kwargs["redraw_start"], 0.6)
            h3.log.info("Refinement token budget: 49152 (explicit).")
            h3.log.warning("VRAM limit reached; retrying with token budget 24576.")
            return images.clone(), None
        cuda = dict(synchronize=Mock(), reset_peak_memory_stats=Mock(),
                    mem_get_info=Mock(return_value=(123, 456)),
                    max_memory_allocated=Mock(return_value=100), max_memory_reserved=Mock(return_value=200))
        with patch.multiple(torch.cuda, **cuda), patch.object(h3, "SolricksMiniMaxH3Upscaler", return_value=SimpleNamespace(_execute=execute)):
            row, frames = bench._measure_trial(args, h3, mm, torch.device("cuda:0"),
                                               None, None, images, 24.0, None, 49152)
        self.assertEqual(row["status"], "ok")
        self.assertEqual(row["effective_budget"], 24576)
        self.assertEqual(row["peak_allocated_bytes"], 100)
        self.assertEqual(row["peak_reserved_bytes"], 200)
        self.assertEqual(row["output_shape"], list(images.shape))
        torch.testing.assert_close(frames, images)
        mm.unload_all_models.assert_called_once()

    def test_benchmark_loads_shared_helpers_without_shadowing_comfy(self):
        comfy = types.ModuleType("comfy")
        comfy.__path__ = []
        options = types.ModuleType("comfy.options")
        options.enable_args_parsing = Mock()
        mm = types.ModuleType("comfy.model_management")
        comfy.options, comfy.model_management = options, mm
        nodes = types.ModuleType("nodes")
        utils = types.ModuleType("utils")
        utils.__path__ = []
        extra_config = types.ModuleType("utils.extra_config")
        extra_config.load_extra_path_config = Mock()
        utils.extra_config = extra_config
        modules = {"comfy": comfy, "comfy.options": options,
                   "comfy.model_management": mm, "nodes": nodes,
                   "utils": utils, "utils.extra_config": extra_config}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "nodes.py").touch()
            args = SimpleNamespace(comfy_dir=root, comfy_arg=[], extra_model_paths=[])
            with patch.dict(sys.modules, modules), patch.object(sys, "path", sys.path[:]), \
                 patch.object(sys, "argv", sys.argv[:]):
                got_mm, got_nodes, loaded = bench._initialize_comfy(args)
                self.assertIs(got_mm, mm)
                self.assertIs(got_nodes, nodes)
                self.assertIs(sys.modules["utils"], utils)
                self.assertTrue(loaded._compatible_call(lambda x: x, 1))
                self.assertTrue(loaded._out_of_memory(RuntimeError("CUDA out of memory.")))

    def test_recognized_oom_chain_only(self):
        error = RuntimeError('terminal OOM')
        error.__cause__ = torch.cuda.OutOfMemoryError('allocation')
        self.assertTrue(bench._is_trial_oom(h3, error))
        self.assertFalse(bench._is_trial_oom(h3, RuntimeError('bad model')))


if __name__ == '__main__':
    unittest.main()
