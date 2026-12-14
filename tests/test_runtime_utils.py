# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS

import importlib
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F


# Load package-relative imports without initializing the ComfyUI extension.
package = types.ModuleType("_solricks_runtime_test")
package.__path__ = [str(Path(__file__).resolve().parents[1] / "nodes")]
sys.modules[package.__name__] = package


def node(name):
    return importlib.import_module(f"{package.__name__}.{name}")


runtime = node("runtime_utils")
tiling = node("taa_dlaa.tiling")
h3 = node("MiniMaxH3Upscaler")
gb10 = node("GB10_Attn")
taa = node("VideoTAADLAA")
detail = node("VideoDetailRefiner")
hdr = node("TrueHDR")
text = node("VideoTextCore")


class RuntimeTests(unittest.TestCase):
    def test_attention_helpers_are_shared(self):
        self.assertIs(h3._optional_module, gb10._optional_module)
        self.assertIs(h3._compatible_call, gb10._compatible_call)
        module = object()
        with patch("importlib.import_module", return_value=module):
            self.assertIs(runtime.optional_module("example.child"), module)
        for name in ("example", "example.child"):
            with patch("importlib.import_module", side_effect=ModuleNotFoundError(name=name)):
                self.assertIsNone(runtime.optional_module("example.child"))
        error = ModuleNotFoundError(name="broken_dependency")
        with patch("importlib.import_module", side_effect=error):
            with self.assertRaises(ModuleNotFoundError) as raised:
                runtime.optional_module("example.child")
            self.assertIs(raised.exception, error)

    def test_compatible_call_does_not_execute_callable(self):
        def required(a, *, b):
            raise TypeError("inside the callable")

        self.assertTrue(runtime.compatible_call(required, 1, b=2))
        self.assertFalse(runtime.compatible_call(required, 1))
        self.assertFalse(runtime.compatible_call(None))
        with patch("inspect.signature", side_effect=ValueError):
            self.assertTrue(runtime.compatible_call(required, 1))

    def test_missing_pytorch_oom_type(self):
        class LegacyOOM(RuntimeError):
            pass

        legacy = types.SimpleNamespace(cuda=types.SimpleNamespace(OutOfMemoryError=LegacyOOM))
        absent = types.SimpleNamespace(cuda=types.SimpleNamespace())
        for fake in (legacy, absent):
            with patch.object(runtime, "torch", fake):
                self.assertTrue(taa.is_oom(RuntimeError("CUDA out of memory.")))
                self.assertTrue(detail._is_oom(RuntimeError("CUDA out of memory.")))
                self.assertTrue(h3._out_of_memory(RuntimeError("CUDA out of memory.")))
                self.assertFalse(taa.is_oom(RuntimeError("invalid tensor")))
                self.assertFalse(detail._is_oom(RuntimeError("invalid tensor")))
                self.assertFalse(h3._out_of_memory(RuntimeError("invalid tensor")))
        with patch.object(runtime, "torch", legacy):
            self.assertTrue(runtime.is_torch_oom(LegacyOOM("allocation failed")))

    def test_existing_oom_message_policies(self):
        error = ValueError("out of memory")
        self.assertFalse(taa.is_oom(error))
        self.assertTrue(detail._is_oom(error))
        self.assertFalse(h3._out_of_memory(error))
        self.assertTrue(h3._out_of_memory(MemoryError("allocation failed")))
        self.assertFalse(h3._out_of_memory(RuntimeError("unexpected out of memory in a label")))
        for check in (taa.is_oom, detail._is_oom, h3._out_of_memory):
            self.assertTrue(check(torch.cuda.OutOfMemoryError("allocation failed")))

    def test_taa_and_detail_device_policy(self):
        for mod, cls in ((taa, taa.VideoTAADLAA), (detail, detail.VideoDetailRefiner)):
            for available in (False, True):
                with patch.object(mod, "mm", None), patch("torch.cuda.is_available", return_value=available):
                    self.assertEqual(cls()._get_device(), torch.device("cuda" if available else "cpu"))
            manager = types.SimpleNamespace(get_torch_device=lambda: torch.device("mps"))
            with patch.object(mod, "mm", manager):
                self.assertEqual(cls()._get_device(), torch.device("mps"))

    def test_hdr_and_tracking_keep_distinct_fallbacks(self):
        with patch("torch.cuda.is_available", return_value=False):
            self.assertEqual(hdr._device(), torch.device("cpu"))
            self.assertIsNone(text._device())
        manager = types.ModuleType("comfy.model_management")
        parent = types.ModuleType("comfy")
        parent.__path__ = []
        parent.model_management = manager
        with patch.dict(sys.modules, {"comfy": parent, "comfy.model_management": manager}), \
             patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.current_device", return_value=2):
            for requested in ("cpu", "mps", "cuda", "cuda:1"):
                manager.get_torch_device = lambda: requested
                if requested in ("cpu", "mps"):
                    self.assertEqual(hdr._device(), torch.device("cpu"))
                    self.assertIsNone(text._device())
                else:
                    self.assertEqual(text._device(), torch.device(requested))
                    self.assertEqual(hdr._device(), torch.device("cuda:2" if requested == "cuda" else requested))
        with patch.dict(sys.modules, {"comfy": None, "comfy.model_management": None}), \
             patch("torch.cuda.is_available", return_value=True), \
             patch("torch.cuda.current_device", return_value=3):
            self.assertEqual(text._device(), torch.device("cuda:3"))
            self.assertEqual(hdr._device(), torch.device("cuda:3"))


class TilingTests(unittest.TestCase):
    def test_tile_starts_and_positive_weights(self):
        self.assertEqual(tiling.tile_starts(29, 16, 4), [0, 8, 13])
        self.assertEqual(tiling.tile_starts(16, 16, 4), [0])
        self.assertEqual(tiling.tile_starts(7, 16, 4), [0])
        expected = torch.tensor([.2, .4, .6, .8, 1., 1., 1., 1., 1., 1., 1., 1., .8, .6, .4, .2])
        weights = tiling.tile_weight_map(16, 18, 4, torch.device("cpu"), torch.float32)
        torch.testing.assert_close(weights[0, 0, :, 8], expected, rtol=1e-6, atol=1e-7)
        self.assertTrue(bool((weights > 0.).all()))

    def test_tile_order_and_non_pointwise_output(self):
        image = torch.arange(29 * 27, dtype=torch.float32).reshape(1, 1, 29, 27) / (29 * 27)
        # Borders should be shifted back rather than processed as short tiles.
        expected_starts = [(y, x) for y in (0, 8, 13) for x in (0, 8, 11)]
        outputs = []
        for inst in (taa.VideoTAADLAA(), detail.VideoDetailRefiner()):
            calls = []

            def model(tile):
                calls.append(tile.clone())
                return F.avg_pool2d(tile, 3, stride=1, padding=1)

            outputs.append(inst._tiled_forward(model, image, 16, 4))
            self.assertEqual(len(calls), len(expected_starts))
            for tile, (y, x) in zip(calls, expected_starts):
                self.assertTrue(torch.equal(tile, image[:, :, y:y+16, x:x+16]))
        self.assertTrue(torch.equal(outputs[0], outputs[1]))
        self.assertTrue(torch.isfinite(outputs[0]).all())

    def test_distinct_tiling_validation_and_none_model(self):
        a, b = taa.VideoTAADLAA(), detail.VideoDetailRefiner()
        image = torch.ones(1, 3, 5, 7)
        self.assertIs(b._tiled_forward(None, image, 0, -1), image)
        with self.assertRaisesRegex(ValueError, "Invalid tile_size"):
            b._tiled_forward(lambda x: x, image, 0, 0)
        with self.assertRaisesRegex(ValueError, "Invalid overlap"):
            b._tiled_forward(lambda x: x, image, 8, -1)
        with self.assertRaisesRegex(ValueError, "Invalid tiling settings"):
            a._tiled_forward(lambda x: x, image, 8, -1)
        model = Mock(return_value=image)
        self.assertTrue(torch.equal(b._tiled_forward(model, image, 16, 4), image))
        model.assert_called_once_with(image)

    def test_detail_empty_axis_does_not_call_model(self):
        empty = torch.empty(1, 3, 0, 29)
        model = Mock(side_effect=AssertionError("Unexpected model call"))
        out = detail.VideoDetailRefiner()._tiled_forward(model, empty, 16, 4)
        self.assertEqual(out.shape, empty.shape)
        model.assert_not_called()


if __name__ == "__main__":
    unittest.main()
