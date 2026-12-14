"""Regression coverage for Video Detail Refiner and its texture model lifecycle."""

from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import call, patch
import weakref

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nodes"))
import VideoDetailRefiner as fx


def setUpModule():
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(2)
    unittest.addModuleCleanup(torch.set_num_threads, previous_threads)


class FakePatcher:
    def __init__(self, model, load_device, offload_device):
        self.model = model
        self.load_device = load_device
        self.offload_device = offload_device


class DetailRefinerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(19)
            model = fx.DLAANet()
            torch.nn.init.normal_(model.reconstructor.weight, std=0.001)
        cls.weights = model.state_dict()

    def setUp(self):
        self.node = fx.VideoDetailRefiner()
        self.cpu = torch.device("cpu")
        self.images = torch.linspace(0, 1, 2 * 16 * 24 * 4).reshape(2, 16, 24, 4)
        for name in ("mm", "model_patcher", "ProgressBar"):
            ctx = patch.object(fx, name, None)
            ctx.start()
            self.addCleanup(ctx.stop)
        ctx = patch.object(self.node, "_get_device", return_value=self.cpu)
        ctx.start()
        self.addCleanup(ctx.stop)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def _write_legacy(self, weights=None):
        path = self.directory / "DLAATexture.pth"
        torch.save({"state_dict": self.weights if weights is None else weights}, path)
        return path

    def _entry(self):
        with patch.object(self.node, "_texture_model_path", return_value=self._write_legacy()):
            entry = self.node._load_texture_model(self.cpu)
        self.assertIsNotNone(entry)
        return entry

    def test_presets_preserve_output_and_skip_disabled_model(self):
        with patch.object(self.node, "_load_texture_model") as loader:
            for preset in fx.RESTORE_PRESETS:
                for source in (self.images[:1], self.images):
                    with self.subTest(preset=preset, frames=len(source)):
                        source = source.half()
                        result, = self.node.execute(source, preset, texture_strength=0)
                        self.assertEqual(result.shape, source.shape)
                        self.assertEqual(result.dtype, source.dtype)
                        self.assertEqual(result.device.type, "cpu")
                        self.assertTrue(torch.isfinite(result).all())
                        self.assertTrue(((result >= 0) & (result <= 1)).all())
                        self.assertTrue(torch.equal(result[..., 3:], source[..., 3:]))
            loader.assert_not_called()

    def test_missing_checkpoint_falls_back_and_is_retried(self):
        with patch.object(self.node, "_texture_model_path", return_value=None):
            fallback, = self.node.execute(self.images, "Video Balanced")
        expected, = self.node.execute(self.images, "Video Balanced", texture_strength=0)
        torch.testing.assert_close(fallback, expected, rtol=0, atol=0)
        self.assertFalse(self.node.model_cache)
        self.assertIsNotNone(self._entry())

    def test_safetensors_loads_on_cpu_and_caches_valid_weights(self):
        path = self.directory / "DLAATexture.safetensors"
        save_file(self.weights, str(path))
        with patch.object(self.node, "_texture_model_path", return_value=path), patch.object(
            fx, "load_file", wraps=fx.load_file
        ) as loader:
            entry = self.node._load_texture_model(self.cpu)
            self.assertIsNotNone(entry)
            self.assertIs(self.node._load_texture_model(self.cpu), entry)
            loader.assert_called_once_with(str(path), device="cpu")
        self.assertFalse(entry.net.training)
        self.assertTrue(all(p.device.type == "cpu" for p in entry.net.parameters()))
        torch.testing.assert_close(entry.net.reconstructor.weight, self.weights["reconstructor.weight"])

    def test_legacy_weights_accept_old_jitter_buffer(self):
        state = dict(self.weights)
        state["jitter_offsets"] = torch.zeros(4, 2)
        path = self._write_legacy(state)
        with patch.object(self.node, "_texture_model_path", return_value=path):
            entry = self.node._load_texture_model(self.cpu)
        self.assertIsNotNone(entry)
        self.assertEqual(entry.net.jitter_offsets.shape, self.weights["jitter_offsets"].shape)
        torch.testing.assert_close(entry.net.reconstructor.weight, self.weights["reconstructor.weight"])

    def test_invalid_weights_not_cached_and_repaired_file_retried(self):
        state = dict(self.weights)
        del state["reconstructor.weight"]
        path = self._write_legacy(state)
        with patch.object(self.node, "_texture_model_path", return_value=path):
            self.assertIsNone(self.node._load_texture_model(self.cpu))
            self.assertFalse(self.node.model_cache)
            self._write_legacy()
            self.assertIsNotNone(self.node._load_texture_model(self.cpu))

    def test_legacy_loader_never_retries_unrestricted_pickle(self):
        with patch.object(torch, "load", side_effect=TypeError("weights_only unavailable")) as load:
            with self.assertRaises(TypeError):
                fx.load_torch_weights("legacy.pth", "cpu")
        load.assert_called_once_with("legacy.pth", map_location="cpu", weights_only=True)

    def test_unmanaged_model_and_sobel_cache_release_after_success(self):
        entry = self._entry()
        original = self.node._process_frame
        caches = []

        def process(**kwargs):
            result = original(**kwargs)
            caches.append(kwargs["sobel_cache"])
            self.assertTrue(caches[-1])
            return result

        with patch.object(entry.net, "to", wraps=entry.net.to) as move, patch.object(
            self.node, "_process_frame", side_effect=process
        ):
            first, = self.node.execute(self.images, "Video Balanced")
            second, = self.node.execute(self.images, "Video Balanced")
        self.assertEqual(move.call_args_list, [call(self.cpu), call("cpu")] * 2)
        self.assertIs(caches[0], caches[1])
        self.assertIsNot(caches[0], caches[2])
        self.assertTrue(all(not cache for cache in caches))
        torch.testing.assert_close(first, second, rtol=0, atol=0)

    def test_unmanaged_model_released_on_failure_and_interrupt(self):
        entry = self._entry()
        for failure in (RuntimeError("frame failure"), KeyboardInterrupt("cancelled")):
            with self.subTest(failure=type(failure).__name__):
                original = self.node._process_frame
                caches = []

                def fail(**kwargs):
                    original(**kwargs)
                    caches.append(kwargs["sobel_cache"])
                    raise failure

                with patch.object(entry.net, "to", wraps=entry.net.to) as move, patch.object(
                    self.node, "_process_frame", side_effect=fail
                ):
                    with self.assertRaises(type(failure)):
                        self.node.execute(self.images, "Photo")
                self.assertEqual(move.call_args_list, [call(self.cpu), call("cpu")])
                self.assertTrue(caches and not caches[0])

    def test_comfy_manager_owns_model_residency(self):
        calls = []

        def load_models(models, **kwargs):
            calls.append((models, kwargs))

        manager = SimpleNamespace(load_models_gpu=load_models)
        with patch.object(fx, "mm", manager), patch.object(
            fx, "model_patcher", SimpleNamespace(CoreModelPatcher=FakePatcher)
        ), patch.object(self.node, "_texture_model_path", return_value=self._write_legacy()):
            entry = self.node._load_texture_model(self.cpu)
            self.assertIsNotNone(entry.patcher)
            with patch.object(entry.net, "to", wraps=entry.net.to) as move:
                self.node.execute(self.images, "Photo")
                self.node.execute(self.images, "Photo")
                move.assert_not_called()
        self.assertEqual(len(calls), 2)
        self.assertIs(calls[0][0][0], entry.patcher)
        self.assertIs(calls[1][0][0], entry.patcher)
        self.assertEqual(entry.patcher.offload_device.type, "cpu")
        self.assertTrue(calls[0][1]["force_full_load"])
        self.assertGreater(calls[0][1]["memory_required"], 0)

    def test_manager_activation_retries_smaller_memory_budget(self):
        budgets = []

        def load_models(models, **kwargs):
            budgets.append(kwargs["memory_required"])
            if len(budgets) == 1:
                raise torch.OutOfMemoryError("test model activation")

        manager = SimpleNamespace(load_models_gpu=load_models)
        entry = fx._ManagedTexture(self._entry().net, object())
        with patch.object(fx, "mm", manager), patch.object(self.node, "_clear_device_cache") as clear:
            net, tile = self.node._activate_texture_model(entry, self.cpu, 1080, 1920, 1536)
        self.assertIs(net, entry.net)
        self.assertEqual(tile, 1024)
        self.assertGreater(budgets[0], budgets[1])
        clear.assert_called_once()

    def test_forward_oom_releases_failed_tile_before_retry(self):
        image = self.images[:1, ..., :3].permute(0, 3, 1, 2)
        refs, sizes = [], []

        def forward(net, image, tile_size, overlap):
            sizes.append(tile_size)
            if len(sizes) == 1:
                temporary = torch.empty(2, 2)
                refs.append(weakref.ref(temporary))
                raise torch.OutOfMemoryError("test forward")
            return image

        def clear():
            self.assertIsNone(refs[0]())

        with patch.object(self.node, "_tiled_forward", side_effect=forward), patch.object(
            self.node, "_clear_device_cache", side_effect=clear
        ):
            result, tile = self.node._run_model_with_retry(object(), image, 1536)
        self.assertIs(result, image)
        self.assertEqual((sizes, tile), ([1536, 1024], 1024))

    def test_oom_exhaustion_skips_model_but_other_errors_propagate(self):
        with patch.object(
            self.node, "_tiled_forward", side_effect=torch.OutOfMemoryError("test")
        ), patch.object(self.node, "_clear_device_cache"):
            result, tile = self.node._run_model_with_retry(object(), self.images, 512)
        self.assertIsNone(result)
        self.assertEqual(tile, 256)
        with patch.object(self.node, "_tiled_forward", side_effect=RuntimeError("invalid tensor")):
            with self.assertRaisesRegex(RuntimeError, "invalid tensor"):
                self.node._run_model_with_retry(object(), self.images, 512)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA device not available")
    def test_cuda_unmanaged_model_offloads_to_cpu(self):
        with patch.object(self.node, "_texture_model_path", return_value=self._write_legacy()), patch.object(
            self.node, "_get_device", return_value=torch.device("cuda")
        ):
            result, = self.node.execute(self.images, "Video Balanced")
        self.assertEqual(result.device.type, "cpu")
        entry, = self.node.model_cache.values()
        self.assertTrue(all(p.device.type == "cpu" for p in entry.net.parameters()))
        self.assertTrue(all(b.device.type == "cpu" for b in entry.net.buffers()))
