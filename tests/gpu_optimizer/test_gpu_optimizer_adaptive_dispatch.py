# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'nodes'))
import GPUOptimizer as g
from gpu_optimizer import quantized_gemm as gemm


class AdaptiveDispatchTests(unittest.TestCase):
    def test_candidate_geometry_scales_without_model_names(self):
        for capability in ((7, 5), (8, 0), (8, 6), (8, 9), (9, 0), (10, 0), (12, 0), (13, 0)):
            with self.subTest(capability=capability):
                for rows in (128, 256, 512, 768, 1024, 1536):
                    sizes = gemm._split_sizes(rows, 4096, 4096, 2, capability)
                    self.assertTrue(sizes)
                    self.assertTrue(all(0 < n < rows and rows <= 16 * n for n in sizes))
                self.assertEqual(gemm._split_sizes(128, 8, 8, 2, capability), ())

    def test_fast_gemm_opt_in_and_explicit_disable(self):
        model, tuner = object(), object()
        device = torch.device('cuda:0')
        with patch.object(g.quantized_gemm, 'setup', return_value=(tuner, 'gemm=experimental')) as setup:
            self.assertEqual(g.compute._setup_fast_gemm(model, device, False), (None, 'gemm=off'))
            setup.assert_not_called()
            self.assertEqual(g.compute._setup_fast_gemm(model, device, True), (tuner, 'gemm=experimental'))
            setup.assert_called_once_with(model, device)

    def test_small_partition_matches_native_for_exact_integer_values(self):
        native = torch.nn.functional.linear
        x = torch.ones(256, 16, dtype=torch.float32)
        w = torch.ones(16, 16, dtype=torch.float32)
        self.assertTrue(torch.equal(gemm._split_rows(native, x, w, None, 64), native(x, w)))


if __name__ == '__main__':
    unittest.main()
