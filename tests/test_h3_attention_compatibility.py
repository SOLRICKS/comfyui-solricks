"""CPU-only regression tests for SOLRICKS H3/GB10 attention dispatch.

Run from the repository root with its usual PyTorch environment:
    python -m unittest discover -s tests -p test_h3_attention_compatibility.py
No ComfyUI installation, model weights or GPU are required.
"""
import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
import weakref
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "nodes"))
import MiniMaxH3Upscaler as h3
import GB10_Attn as gb10


class Model:
    def __init__(self):
        self.model_options = {"transformer_options": {}}
        self.callbacks = {}

    def clone(self):
        # ComfyUI copies list/dict containers, retaining hook objects.
        result = Model()
        result.model_options = copy.deepcopy(self.model_options)
        result.callbacks = copy.deepcopy(self.callbacks)
        return result


def native_patch(model, **kwargs):
    result = model.clone()
    result.model_options["transformer_options"]["optimized_attention_override"] = lambda: None
    result.model_options["transformer_options"]["patches_replace"] = {
        "dit": {("double_block", 0): lambda: None}}
    result.callbacks["prepare"] = {"block_sparse_attention": [lambda: None]}
    return result


def backend_error(message, path="/ComfyUI/comfy_extras/nodes_sparse_attention.py"):
    # Model a genuine backend-originating traceback, not just its message.
    try:
        exec(compile("raise RuntimeError(message)", path, "exec"), {"message": message})
    except RuntimeError as error:
        return error


class AttentionTests(unittest.TestCase):
    def setUp(self):
        self.apply = Mock(side_effect=native_patch)
        self.core = SimpleNamespace(apply_block_sparse_attention=self.apply,
                                    parse_block_list=lambda value: [])
        self.kitchen = SimpleNamespace(sol_attn_is_available=Mock(return_value=True))
        self.modules = {"comfy_extras.nodes_sparse_attention": self.core,
                        "comfy_kitchen": self.kitchen}
        self.nodes = SimpleNamespace(NODE_CLASS_MAPPINGS={})
        self.runtime = SimpleNamespace(check_cancel=Mock(), mm=SimpleNamespace(
            get_torch_device=lambda: "cuda:0"))
        for p in (patch.dict(sys.modules, {"nodes": self.nodes}),
                  patch.object(h3, "_optional_module", side_effect=self.modules.get),
                  patch.object(gb10, "_optional_module", side_effect=self.modules.get),
                  patch.object(gb10, "_device_info", return_value=("cuda:0", (12, 1), "GB10"))):
            p.start()
            self.addCleanup(p.stop)

    def prepare(self, model=None, filename="None", strength=0.8, attention="sparse"):
        return h3._prepare_model(model if model is not None else Model(), filename,
                                 strength, attention, self.runtime)

    def test_public_defaults_and_dispatch(self):
        node = h3.SolricksMiniMaxH3Upscaler()
        with patch.object(node, "_execute", return_value=("images", "audio")) as execute:
            self.assertEqual(node.run("model", "vae", "images", "upscale", 2.0, "lora"),
                             ("images", "audio"))
        args, kwargs = execute.call_args
        self.assertEqual(args[5:9], (0.8, "lora", 0, "euler"))
        self.assertEqual(kwargs["redraw_seed"], 42)
        self.assertEqual(kwargs["redraw_start"], 0.6)
        self.assertEqual(kwargs["redraw_steps"], "2")
        self.assertEqual(kwargs["chunk_join"], "stepped")
        self.assertEqual(kwargs["attention"], "sparse")
        self.assertTrue(kwargs["enable_refinement"])
        self.assertTrue(kwargs["preserve_source_detail"])

    def test_original_input_has_isolated_pre_sparse_baseline(self):
        original = Model()
        result, note, baseline = self.prepare(original)
        self.assertEqual(note, "sparse")
        self.assertFalse(h3._attention_hooks(original))
        self.assertFalse(h3._attention_hooks(baseline))
        self.assertTrue(h3._attention_hooks(result))
        self.assertIsNot(baseline, original)
        args, kwargs = self.apply.call_args
        self.assertIsNot(args[0], baseline)
        self.assertEqual(kwargs, dict(tau=1.3, topk_ratio=0.0, vsa=False,
            start_percent=0.0, end_percent=1.0, min_tokens=8192, dense_blocks=[],
            sink_conditioning="exact_kv_and_rows", extra_tokens=256, verbose=False))

    def test_gb10_profile_preserved_no_second_patch_or_dense_retry(self):
        patched, status = gb10.GB10Attn().patch(Model(), profile="quality", strict=True)
        self.assertIn("profile=quality", status)
        self.assertEqual(self.apply.call_count, 1)
        hooks = h3._attention_hooks(patched)
        low_vram = Mock(return_value=(patched,))
        feed_forward = Mock(side_effect=lambda model, **kwargs: (model.clone(),))
        self.nodes.NODE_CLASS_MAPPINGS.update(
            MiniMaxLowVRAMAttention=SimpleNamespace(execute=low_vram),
            MiniMaxChunkFeedForward=SimpleNamespace(execute=feed_forward))
        with self.assertLogs(h3.log, level="INFO") as logs:
            result, note, baseline = self.prepare(patched)
        self.assertEqual(h3._attention_hooks(result), hooks)
        self.assertEqual(result.model_options["transformer_options"][gb10._MARKER]["tau"], 0.9)
        self.assertEqual(note, "existing")
        self.assertIsNone(baseline)
        self.assertEqual(self.apply.call_count, 1)
        low_vram.assert_not_called()
        feed_forward.assert_called_once()
        self.assertTrue(any("Optional patch applied: MiniMaxChunkFeedForward" in l for l in logs.output))
        self.assertTrue(any("profile=quality" in l for l in logs.output))
        self.assertFalse(h3._can_retry_without_local_sparse(note, baseline,
                         backend_error("Sol-Attn kernel not available")))

    def test_unmarked_native_sparse_is_preserved(self):
        original = native_patch(Model())
        result, note, baseline = self.prepare(original)
        self.assertEqual(h3._attention_hooks(result), h3._attention_hooks(original))
        self.assertEqual(note, "existing")
        self.assertIsNone(baseline)
        self.apply.assert_not_called()

    def test_generic_and_block_hooks_preserved(self):
        for options in ({"chunked_attention_override": lambda: None},
                        {"patches_replace": {"dit": {("double_block", 2): lambda: None}}}):
            with self.subTest(options=options):
                original = Model()
                original.model_options["transformer_options"].update(options)
                result, note, baseline = self.prepare(original)
                self.assertEqual(h3._attention_hooks(result), h3._attention_hooks(original))
                self.assertEqual(note, "existing")
                self.assertIsNone(baseline)
        self.apply.assert_not_called()

    def test_optional_patch_conflict_is_reported(self):
        original = native_patch(Model())
        self.nodes.NODE_CLASS_MAPPINGS["MiniMaxChunkFeedForward"] = SimpleNamespace(
            execute=lambda model, **kw: (native_patch(model),))
        with self.assertRaisesRegex(RuntimeError, "changed existing attention hooks"):
            self.prepare(original)
        self.apply.assert_not_called()

    def test_optional_attention_patch_is_not_overwritten(self):
        self.nodes.NODE_CLASS_MAPPINGS["MiniMaxLowVRAMAttention"] = SimpleNamespace(
            execute=lambda model, head_chunks: (native_patch(model),))
        result, note, baseline = self.prepare()
        self.assertEqual(note, "existing")
        self.assertIsNone(baseline)
        self.assertTrue(h3._attention_hooks(result))
        self.apply.assert_not_called()

    def test_optional_patch_logs_success_and_incompatible_api(self):
        self.nodes.NODE_CLASS_MAPPINGS.update(
            H3AdaLNLoRAFix=SimpleNamespace(execute=lambda model, mode: (model,)),
            MiniMaxChunkFeedForward=SimpleNamespace(execute=lambda different: None))
        with self.assertLogs(h3.log, level="INFO") as logs:
            self.prepare()
        self.assertTrue(any("Optional patch applied: H3AdaLNLoRAFix" in l for l in logs.output))
        self.assertTrue(any("MiniMaxChunkFeedForward (incompatible API)" in l for l in logs.output))
        self.apply.assert_called_once()

    def test_optional_internal_errors_propagate(self):
        for error in (TypeError("internal type bug"), AttributeError("internal attribute bug"),
                      RuntimeError("invalid tensor shape")):
            with self.subTest(error=error):
                self.nodes.NODE_CLASS_MAPPINGS["H3AdaLNLoRAFix"] = SimpleNamespace(
                    execute=Mock(side_effect=error))
                with self.assertRaises(type(error)) as raised:
                    self.prepare()
                self.assertIs(raised.exception, error)
        self.apply.assert_not_called()

    def test_zero_lora_strength_does_not_load_weights(self):
        loader = Mock(side_effect=AssertionError("must not load weights"))
        self.nodes.LoraLoaderModelOnly = loader
        result, note, baseline = self.prepare(filename="example.safetensors", strength=0)
        self.assertEqual(note, "sparse")
        loader.assert_not_called()

    def test_lora_strength_kept(self):
        loader = SimpleNamespace(load_lora_model_only=Mock(side_effect=lambda m, f, s: (m.clone(),)))
        self.nodes.LoraLoaderModelOnly = lambda: loader
        self.prepare(filename="example.safetensors")
        self.assertEqual(loader.load_lora_model_only.call_args.args[1:], ("example.safetensors", 0.8))

    def test_missing_native_api_and_kernel_use_original_path(self):
        self.kitchen.sol_attn_is_available.return_value = False
        result, note, baseline = self.prepare()
        self.assertEqual(note, "baseline")
        self.assertIsNone(baseline)
        self.kitchen.sol_attn_is_available.return_value = True
        self.modules.pop("comfy_extras.nodes_sparse_attention")
        result, note, baseline = self.prepare()
        self.assertEqual(note, "baseline")
        self.assertIsNone(baseline)
        self.apply.assert_not_called()

    def test_only_local_sparse_can_retry_without_patch(self):
        result, note, baseline = self.prepare()
        error = backend_error("Sol-Attn kernel not available")
        self.assertTrue(h3._can_retry_without_local_sparse(note, baseline, error))
        self.assertFalse(h3._can_retry_without_local_sparse("existing", baseline, error))
        self.assertFalse(h3._can_retry_without_local_sparse(note, None, error))
        self.assertFalse(h3._can_retry_without_local_sparse(note, result, error))
        self.assertFalse(h3._can_retry_without_local_sparse(note, baseline,
                         backend_error("unsupported tensor shape for sparse kernel")))
        self.assertFalse(h3._can_retry_without_local_sparse(note, baseline,
                         RuntimeError("Sol-Attn kernel not available")))

    def test_setup_fallback_only_for_recognized_backend_failure(self):
        self.apply.side_effect = backend_error("Sol-Attn kernel not available")
        result, note, baseline = self.prepare()
        self.assertEqual(note, "baseline")
        self.assertIsNone(baseline)
        for error in (RuntimeError("invalid model state"), TypeError("internal API bug"),
                      h3.torch.cuda.OutOfMemoryError("CUDA out of memory")):
            self.apply.side_effect = error
            with self.assertRaises(type(error)) as raised:
                self.prepare()
            self.assertIs(raised.exception, error)

    def test_oom_detection_does_not_swallow_unrelated_exceptions(self):
        self.assertTrue(h3._out_of_memory(h3.torch.cuda.OutOfMemoryError("allocation")))
        self.assertTrue(h3._out_of_memory(RuntimeError("CUDA out of memory. Tried to allocate")))
        self.assertTrue(h3._out_of_memory(RuntimeError("CUDA error: out of memory")))
        self.assertFalse(h3._out_of_memory(ValueError("CUDA out of memory")))
        self.assertFalse(h3._out_of_memory(RuntimeError("input metadata says out of memory")))

    def execute_with_fake_runtime(self, model, strength, enable, outcomes):
        """Exercise the actual orchestration loop with CPU tensors and fake model calls."""
        torch = h3.torch
        runtime = self.runtime
        runtime.mm.InterruptProcessingException = type("Interrupted", (Exception,), {})
        runtime.clock = lambda frames: (1, 1, 1)
        runtime.progress = Mock()
        runtime.audio_latent = Mock(return_value=(torch.zeros(1, 32, 2, 1), "silent"))
        runtime.enlarge = Mock(return_value=(torch.zeros(1, 24, 1, 4, 4), "upscale"))
        runtime.release = Mock()
        runtime.notice = Mock()
        runtime.budget = Mock(return_value=16384)
        vae = SimpleNamespace(encode=lambda frames: torch.zeros(1, 24, 1, 2, 2))
        sampler = SimpleNamespace(sampler_object=Mock(return_value="euler"))
        comfy = SimpleNamespace(samplers=sampler)
        folder_paths = SimpleNamespace(get_full_path_or_raise=Mock())
        models, budgets = [], []
        results = iter(outcomes)

        class Refiner:
            def __init__(self, runtime, model, prompt, sampler, schedule, audio, seed):
                models.append(model)

            def run(self, source, budget, chunking, tiling, join):
                budgets.append(budget)
                outcome = next(results)
                if isinstance(outcome, BaseException):
                    raise outcome
                if callable(outcome):
                    outcome()
                return source, 1, 1

        self.execution_models = models
        self.execution_budgets = budgets
        with patch.dict(sys.modules, {"comfy": comfy, "comfy.samplers": sampler,
                                     "folder_paths": folder_paths}), \
             patch.object(h3, "_Runtime", return_value=runtime), \
             patch.object(h3, "_model_names"), \
             patch.object(h3, "_Refinement", Refiner), \
             patch.object(h3, "_decode_frames", return_value="frames"):
            return h3.SolricksMiniMaxH3Upscaler()._execute(
                model, vae, torch.zeros(1, 32, 32, 3), "upscale", 4096 / 1048576,
                strength, "None", 0, "euler", enable_refinement=enable)

    def test_refinement_flag_is_independent_of_lora_strength(self):
        self.execute_with_fake_runtime(Model(), 0, True, [None])
        self.assertEqual(len(self.execution_models), 1)
        self.runtime.audio_latent.assert_called_once()
        self.execute_with_fake_runtime(Model(), 0.8, False, [])
        self.assertEqual(self.execution_models, [])
        self.runtime.audio_latent.assert_not_called()

    def test_execution_retries_only_the_locally_installed_sparse_patch(self):
        error = backend_error("Sol-Attn kernel not available")
        self.execute_with_fake_runtime(Model(), 0.8, True, [error, None])
        self.assertEqual(len(self.execution_models), 2)
        self.assertTrue(h3._attention_hooks(self.execution_models[0]))
        self.assertFalse(h3._attention_hooks(self.execution_models[1]))
        self.assertEqual(self.execution_budgets, [16384, 16384])
        with self.assertRaises(RuntimeError) as raised:
            self.execute_with_fake_runtime(native_patch(Model()), 0.8, True, [error])
        self.assertIs(raised.exception, error)
        self.assertEqual(len(self.execution_models), 1)

    def test_execution_oom_reduces_budget_without_switching_attention(self):
        error = h3.torch.cuda.OutOfMemoryError("CUDA out of memory")
        self.execute_with_fake_runtime(Model(), 0.8, True, [error, None])
        self.assertEqual(self.execution_budgets, [16384, 8192])
        self.assertEqual(len(self.execution_models), 1)

    def test_refinement_failed_tensor_released_before_retry(self):
        refs = []
        def fail():
            temporary = h3.torch.zeros(1)
            refs.append(weakref.ref(temporary))
            raise h3.torch.cuda.OutOfMemoryError("synthetic allocation")
        def check_retry():
            self.assertIsNone(sys.exc_info()[0])
            self.assertIsNone(refs[0]())
        self.execute_with_fake_runtime(Model(), 0.8, True, [fail, check_retry])
        self.assertEqual(self.execution_budgets, [16384, 8192])

    def test_gb10_unavailable_respects_strict(self):
        self.kitchen.sol_attn_is_available.return_value = False
        original = Model()
        result, status = gb10.GB10Attn().patch(original)
        self.assertIs(result, original)
        self.assertIn("no native", status)
        with self.assertRaisesRegex(RuntimeError, "no native"):
            gb10.GB10Attn().patch(original, strict=True)
        self.apply.assert_not_called()

    def test_gb10_internal_errors_propagate_even_when_not_strict(self):
        for error in (TypeError("internal bug"), ValueError("bad blocks"),
                      h3.torch.cuda.OutOfMemoryError("CUDA out of memory")):
            self.apply.side_effect = error
            with self.assertRaises(type(error)) as raised:
                gb10.GB10Attn().patch(Model(), strict=False)
            self.assertIs(raised.exception, error)


class ImportTests(unittest.TestCase):
    def test_missing_module_vs_missing_internal_dependency(self):
        for module in (h3, gb10):
            with self.subTest(module=module.__name__):
                with patch.object(module.importlib, "import_module", side_effect=ModuleNotFoundError(name="comfy_extras")):
                    self.assertIsNone(module._optional_module("comfy_extras.nodes_sparse_attention"))
                with patch.object(module.importlib, "import_module", side_effect=ModuleNotFoundError(name="unrelated_dependency")):
                    with self.assertRaises(ModuleNotFoundError):
                        module._optional_module("comfy_extras.nodes_sparse_attention")


if __name__ == "__main__":
    unittest.main()
