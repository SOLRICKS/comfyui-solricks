# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# GPU Optimizer

import functools
import inspect
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'nodes'))
import GPUOptimizer as g
from gpu_optimizer import residual_reuse as r
if __package__:
    from .test_gpu_optimizer_legacy import Model, fake_modules
else:
    from test_gpu_optimizer_legacy import Model, fake_modules


class Block(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0
        self.increment = 1
        self.modulation = True

    def forward(self, x, *args, **kwargs):
        self.calls += 1
        return x + self.increment


class Root(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.ModuleList([Block() for _ in range(8)])

    def _forward(self, x, timesteps, context, num_tokens, attention_mask=None, **kwargs):
        out = x.flatten(2).transpose(1, 2)
        for layer in self.layers:
            out = layer(out)
        return out.transpose(1, 2).reshape_as(x)


class Executor:
    def __init__(self, root, policy):
        self.class_obj = root
        self.original = root._forward
        self.wrappers = [policy]

    def __call__(self, *args, **kwargs):
        return self.original(*args, **kwargs)


class ReuseTests(unittest.TestCase):
    def setUp(self):
        self.root = Root()
        self.policy = r.ReusePolicy(self.root, torch.device('cpu'), Root._forward)
        for i, layer in enumerate(self.root.layers):
            layer.forward = r._method(self.policy, i, layer)
        self.executor = Executor(self.root, self.policy)
        self.sigmas = torch.linspace(1., 0., 9)
        self.context = torch.ones(1, 2, 4)
        self.x = torch.zeros(1, 4, 2, 2)
        for target in ('_capturing', '_compiling'):
            mock = patch.object(r, target, return_value=False)
            mock.start()
            self.addCleanup(mock.stop)
        mock = patch.object(r, '_headroom', return_value=True)
        mock.start()
        self.addCleanup(mock.stop)

    def call(self, step, context=None, **extra):
        options = dict(sample_sigmas=self.sigmas, sigmas=self.sigmas[step:step + 1],
                       cond_or_uncond=[0], uuids=['fixed-condition'])
        options.update(extra)
        return self.policy(self.executor, self.x, self.sigmas[step:step + 1],
                           self.context if context is None else context, 2, transformer_options=options)

    @torch.no_grad()
    def test_real_middle_blocks_skipped_and_final_native(self):
        with r.scope(self.policy):
            for i in range(8):
                self.assertTrue(torch.equal(self.call(i), self.x + 8))
            state = r._ACTIVE.get()
            self.assertEqual(state.reused, 2)
            self.assertEqual(state.skipped, 10)
            self.assertEqual(state.forwards, 8)
            self.assertEqual(self.root.layers[0].calls, 8)
            self.assertEqual(self.root.layers[-1].calls, 8)
            self.assertEqual(self.root.layers[2].calls, 6)
        self.assertIsNone(r._ACTIVE.get())
        self.assertIsNone(state.residual)
        self.assertIsNone(state.context)

    @torch.no_grad()
    def test_thirty_block_schedule_skips_54_native_calls(self):
        self.root.layers = torch.nn.ModuleList([Block() for _ in range(30)])
        self.policy.count = len(self.root.layers)
        for i, layer in enumerate(self.root.layers):
            layer.forward = r._method(self.policy, i, layer)
        with r.scope(self.policy):
            for i in range(8):
                self.assertTrue(torch.equal(self.call(i), self.x + 30))
            state = r._ACTIVE.get()
            self.assertEqual(state.reused, 2)
            self.assertEqual(state.skipped, 54)
            self.assertEqual(sum(layer.calls for layer in self.root.layers), 186)

    @torch.no_grad()
    def test_fast_rejects_changed_first_block_signal(self):
        with r.scope(self.policy):
            self.call(0)
            self.call(1)
            self.root.layers[0].increment = 3
            self.assertTrue(torch.equal(self.call(2), self.x + 10))
            state = r._ACTIVE.get()
            self.assertEqual(state.reused, 0)
            self.assertEqual(state.reasons['signal-drift'], 1)

    @torch.no_grad()
    def test_residual_prediction_uses_two_native_anchors(self):
        with r.scope(self.policy):
            self.call(0)
            self.root.layers[2].increment = 1.5
            self.assertTrue(torch.equal(self.call(1), self.x + 8.5))
            self.root.layers[2].increment = 1.75
            self.assertTrue(torch.equal(self.call(2), self.x + 8.75))
            state = r._ACTIVE.get()
            self.assertEqual(state.reused, 1)
            self.assertEqual(state.anchor_step, 1)
            self.assertEqual(state.older_step, 0)
            self.call(3)
            self.assertEqual(state.anchor_step, 3)

    @torch.no_grad()
    def test_residual_drift_rejects_reuse(self):
        with r.scope(self.policy):
            self.call(0)
            self.root.layers[2].increment = 10
            self.call(1)
            self.assertTrue(torch.equal(self.call(2), self.x + 17))
            state = r._ACTIVE.get()
            self.assertEqual(state.skipped, 0)
            self.assertEqual(state.reasons['signal-drift'], 1)

    @torch.no_grad()
    def test_first_two_and_last_three_steps_native(self):
        with r.scope(self.policy):
            for i in range(8):
                before = self.root.layers[2].calls
                self.call(i)
                self.assertEqual(self.root.layers[2].calls - before, int(i not in (2, 4)))
            self.assertEqual(r._ACTIVE.get().reasons['warmup-or-final'], 5)

    @torch.no_grad()
    def test_input_drift_with_constant_first_block_update(self):
        with r.scope(self.policy):
            self.call(0)
            self.call(1)
            self.x.fill_(5)
            self.assertTrue(torch.equal(self.call(2), self.x + 8))
            self.assertEqual(r._ACTIVE.get().reused, 0)
            self.assertEqual(r._ACTIVE.get().reasons['signal-drift'], 1)

    @torch.no_grad()
    def test_five_step_schedule_has_no_reuse(self):
        self.sigmas = torch.linspace(1., 0., 6)
        with r.scope(self.policy):
            for i in range(5):
                self.assertTrue(torch.equal(self.call(i), self.x + 8))
            state = r._ACTIVE.get()
            self.assertEqual(state.reused, 0)
            self.assertEqual(sum(layer.calls for layer in self.root.layers), 40)
            self.assertIsNone(state.residual)

    @torch.no_grad()
    def test_long_schedule_reuse_budget(self):
        self.sigmas = torch.linspace(1., 0., 25)
        with r.scope(self.policy):
            for i in range(24):
                self.assertTrue(torch.equal(self.call(i), self.x + 8))
            self.assertEqual(r._ACTIVE.get().reused, 6)
            self.assertGreater(r._ACTIVE.get().reasons['reuse-budget'], 0)

    @torch.no_grad()
    def test_sigma_spacing_rejects_large_jump(self):
        self.sigmas = torch.tensor([1., .99, .75, .65, .5, .4, .3, .1, 0.])
        with r.scope(self.policy):
            self.call(0)
            self.call(1)
            self.call(2)
            self.assertEqual(r._ACTIVE.get().reasons['sigma-spacing'], 1)
            self.assertEqual(r._ACTIVE.get().reused, 0)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    @torch.no_grad()
    def test_cuda_residual_reuse_dtypes(self):
        self.policy.device = torch.device('cuda:0')
        self.sigmas = self.sigmas.cuda()
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            if dtype is torch.bfloat16 and not torch.cuda.is_bf16_supported():
                continue
            self.x = self.x.to(device='cuda:0', dtype=dtype)
            self.context = self.context.to(device='cuda:0', dtype=dtype)
            with r.scope(self.policy):
                for i in range(8):
                    self.assertTrue(torch.equal(self.call(i), self.x + 8))
                self.assertEqual(r._ACTIVE.get().reused, 2)

    @torch.no_grad()
    def test_scope_and_condition_changes(self):
        with r.scope(self.policy):
            self.call(0)
            self.call(1, context=self.context + 1)
            self.call(2)
            state = r._ACTIVE.get()
            self.assertTrue(state.disabled)
            self.assertEqual(state.skipped, 0)
        with r.scope(self.policy):
            self.call(0)
            self.call(1)
            self.call(2)
            self.assertEqual(r._ACTIVE.get().reused, 1)

    @torch.no_grad()
    def test_non_sequential_schedule_and_cfg_preserve_native(self):
        for bad in ({'cond_or_uncond': [0, 1]}, {'patches': {'double_block': [object()]}}):
            with r.scope(self.policy):
                self.call(0, **bad)
                self.assertTrue(r._ACTIVE.get().disabled)
                self.assertEqual(r._ACTIVE.get().skipped, 0)
        with r.scope(self.policy):
            self.call(0)
            self.call(2)
            self.assertTrue(r._ACTIVE.get().disabled)
            self.assertEqual(r._ACTIVE.get().skipped, 0)

    @torch.no_grad()
    def test_native_fallback_on_nonfinite_residual_and_memory(self):
        with r.scope(self.policy):
            self.root.layers[2].increment = float('inf')
            self.call(0)
            state = r._ACTIVE.get()
            self.assertIsNone(state.residual)
            self.root.layers[2].increment = 1
            self.call(1)
            with patch.object(r, '_headroom', return_value=False):
                self.call(2)
            self.assertEqual(state.skipped, 0)
            self.assertEqual(state.reasons['nonfinite-residual'], 1)
            self.assertEqual(state.reasons['activation-or-memory'], 1)

    @torch.no_grad()
    def test_nonfinite_reconstruction_retains_native(self):
        self.x = self.x.to(torch.float16)
        self.root.layers[2].increment = 40000
        with r.scope(self.policy):
            self.call(0)
            state = r._ACTIVE.get()
            self.assertIsNotNone(state.residual)
            self.call(1)
            self.x.fill_(40000)
            self.root.layers[2].increment = -40000
            with patch.object(r, '_stable', return_value=True):
                result = self.call(2)
            self.assertTrue(bool(torch.isfinite(result).all()))
            self.assertEqual(state.skipped, 0)
            self.assertEqual(state.reasons['nonfinite-reconstruction'], 1)

    @torch.no_grad()
    def test_incomplete_patch_and_external_wrapper(self):
        with r.scope(self.policy):
            self.executor.wrappers.append(object())
            self.call(0)
            self.assertEqual(r._ACTIVE.get().skipped, 0)
            self.assertTrue(r._ACTIVE.get().disabled)
        self.executor.wrappers.pop()
        self.root.layers[3].forward = types.MethodType(Block.forward, self.root.layers[3])
        with r.scope(self.policy):
            self.call(0)
            self.assertTrue(r._ACTIVE.get().disabled)
            self.assertEqual(r._ACTIVE.get().skipped, 0)

    @torch.no_grad()
    def test_no_scope_and_exception_cleanup(self):
        self.call(0)
        self.assertEqual(self.root.layers[3].calls, 1)
        with self.assertRaisesRegex(ValueError, 'native'):
            with r.scope(self.policy):
                with patch.object(self.executor, 'original', side_effect=ValueError('native')):
                    self.call(0)
        self.assertIsNone(r._FRAME.get())
        self.assertIsNone(r._ACTIVE.get())

    @torch.no_grad()
    def test_reuse_allocation_failure_stays_native(self):
        with r.scope(self.policy):
            with patch.object(torch, 'isfinite', side_effect=torch.cuda.OutOfMemoryError('out of memory')):
                self.assertTrue(torch.equal(self.call(0), self.x + 8))
            state = r._ACTIVE.get()
            self.assertEqual(state.skipped, 0)
            self.assertEqual(state.reasons['cache-memory'], 1)
            self.assertIsNone(state.residual)

    @torch.no_grad()
    def test_late_hook_prevents_reuse(self):
        with r.scope(self.policy):
            self.call(0)
            handle = self.root.layers[2].register_forward_hook(lambda module, args, output: output)
            try:
                self.call(1)
                self.assertTrue(r._ACTIVE.get().disabled)
                self.assertEqual(r._ACTIVE.get().skipped, 0)
            finally:
                handle.remove()

    def test_owned_patch_cleanup(self):
        model = Model()
        owned = self.root.layers[0].forward
        model.object_patches = {'owned': owned, 'foreign': object()}
        model.add_wrapper_with_key(r.KIND, r.KEY, self.policy)
        foreign = object()
        model.add_wrapper_with_key(r.KIND, r.KEY, foreign)
        g.compute._clear_owned(model, 'sample', 'apply')
        self.assertNotIn('owned', model.object_patches)
        self.assertIn('foreign', model.object_patches)
        self.assertEqual(model.get_wrappers(r.KIND, r.KEY), [foreign])


class ModeTests(unittest.TestCase):
    def test_fast_default_matches_mode_constant(self):
        modes, settings = g.GPUOptimizer.INPUT_TYPES()['required']['mode']
        self.assertIn(r.MODE, modes)
        self.assertEqual(settings['default'], r.MODE)
        self.assertEqual(inspect.signature(g.GPUOptimizer.patch).parameters['mode'].default, r.MODE)

    def test_explicit_optimize_and_fast_modes(self):
        model = Model()
        device = torch.device('cuda:0')
        with (patch.dict(sys.modules, fake_modules), patch.object(g.runtime, '_device', return_value=device),
              patch.object(g.runtime, '_info', return_value='mock'), patch.object(g.runtime, '_is_hip', return_value=False),
              patch.object(g.compute, '_configure_compute', return_value=(None, 'a', 'c', 'f')),
              patch.object(r, 'setup', return_value=(None, 'reuse=test')) as setup):
            node = g.GPUOptimizer()
            node.patch(model, mode="Optimize", gemm_optimization=False, memory_scheduling=False)
            setup.assert_not_called()
            _, status = node.patch(model, mode=r.MODE, gemm_optimization=False, memory_scheduling=False)
            setup.assert_called_once()
            self.assertIn('reuse=test', status)
            node.patch(model, mode=r.MODE, attention_backend=g.sparse_attention.MODE,
                       gemm_optimization=False, memory_scheduling=False)
            setup.assert_called_once()

    def test_fast_reuse_honors_gemm_setting(self):
        model, device = Model(), torch.device('cuda:0')
        with (patch.dict(sys.modules, fake_modules),
              patch.object(g.runtime, '_device', return_value=device),
              patch.object(g.runtime, '_info', return_value='mock'),
              patch.object(g.runtime, '_is_hip', return_value=False),
              patch.object(g.compute, '_configure_compute', return_value=(None, 'attention=existing', 'compile=off', 'fusion=test')),
              patch.object(r, 'setup', return_value=(object(), 'reuse=test')) as reuse_setup,
              patch.object(g.quantized_gemm, 'setup', return_value=(None, 'gemm=test')) as gemm_setup):
            node = g.GPUOptimizer()
            _, status = node.patch(model, mode=r.MODE, attention_backend='Preserve',
                                   gemm_optimization=False, memory_scheduling=False)
            reuse_setup.assert_called_once()
            gemm_setup.assert_not_called()
            _, status = node.patch(model, mode=r.MODE, attention_backend='Preserve',
                                   gemm_optimization=True, memory_scheduling=False)
            self.assertIn('reuse=test', status)
            self.assertIn('gemm=test', status)
            gemm_setup.assert_called_once()

    def test_setup_and_existing_patch_retained(self):
        model = Model()
        model.model.diffusion_model = Root()
        model.object_patches = {}
        model.add_object_patch = lambda name, value: model.object_patches.__setitem__(name, value)
        core = types.ModuleType('comfy.ldm.lumina.model')
        core.NextDiT, core.JointTransformerBlock = Root, Block
        lumina = types.ModuleType('comfy.ldm.lumina')
        lumina.model = core
        modules = {**fake_modules, 'comfy.ldm.lumina': lumina, 'comfy.ldm.lumina.model': core}
        with (patch.dict(sys.modules, modules),
              patch.object(fake_modules['comfy.patcher_extension'].WrappersMP, 'DIFFUSION_MODEL', r.KIND, create=True),
              patch.object(r, '_loop_matches', return_value=True),
              patch.object(r, '_source_matches', return_value=True)):
            foreign = object()
            name = 'diffusion_model.layers.2.forward'
            model.object_patches[name] = foreign
            policy, _ = r.setup(model, torch.device('cuda:0'))
            self.assertIsNone(policy)
            self.assertIs(model.object_patches[name], foreign)
            del model.object_patches[name]
            policy, status = r.setup(model, torch.device('cuda:0'))
            self.assertIsNotNone(policy)
            self.assertIn('5 blocks', status)
            self.assertEqual(len(model.object_patches), 8)
            self.assertTrue(all(r.owned(p) for p in model.object_patches.values()))
            self.assertEqual(model.get_wrappers(r.KIND, r.KEY), [policy])

    def test_setup_chains_owned_exact_fusion(self):
        model = Model()
        model.model.diffusion_model = Root()
        root = model.model.diffusion_model
        model.object_patches = {}
        model.add_object_patch = lambda name, value: model.object_patches.__setitem__(name, value)
        core = types.ModuleType('comfy.ldm.lumina.model')
        core.NextDiT, core.JointTransformerBlock = Root, Block
        lumina = types.ModuleType('comfy.ldm.lumina')
        lumina.model = core
        modules = {**fake_modules, 'comfy.ldm.lumina': lumina, 'comfy.ldm.lumina.model': core}
        layer = root.layers[2]
        @functools.wraps(Block.forward)
        def exact(block, x, *args, **kwargs):
            return Block.forward(block, x, *args, **kwargs)
        setattr(exact, g.compute._FUSION_MARK, True)
        name = 'diffusion_model.layers.2.forward'
        model.object_patches[name] = types.MethodType(exact, layer)
        with (patch.dict(sys.modules, modules),
              patch.object(fake_modules['comfy.patcher_extension'].WrappersMP, 'DIFFUSION_MODEL', r.KIND, create=True),
              patch.object(r, '_loop_matches', return_value=True),
              patch.object(r, '_source_matches', return_value=True)):
            policy, status = r.setup(model, torch.device('cuda:0'))
        self.assertIsNotNone(policy, status)
        self.assertTrue(r.owned(model.object_patches[name]))
        x = torch.zeros(1, 4, 4)
        self.assertTrue(torch.equal(model.object_patches[name](x), x + 1))
        self.assertEqual(layer.calls, 1)

    def test_installed_lumina_source(self):
        try:
            from comfy.ldm.lumina import model as core
        except (ImportError, OSError):
            self.skipTest('ComfyUI Lumina API unavailable')
        self.assertTrue(r._loop_matches(core.NextDiT._forward, core.__name__))
        self.assertTrue(r._source_matches(core.JointTransformerBlock.forward, r._BLOCK, core.__name__))

    def test_unsupported_family_keeps_native(self):
        model = Model()
        with patch.dict(sys.modules, fake_modules):
            policy, _ = r.setup(model, torch.device('cuda:0'))
        self.assertIsNone(policy)


class H3FastTests(unittest.TestCase):
    def setUp(self):
        from gpu_optimizer import h3_reuse as h3
        self.h3 = h3
        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.calls = 0
            def forward(self, x, *args, **kwargs):
                self.calls += 1
                return x.add_(1)
        self.root = torch.nn.Module()
        self.root.blocks = torch.nn.ModuleList(Block() for _ in range(50))
        self.root.rope_freqs = lambda pos, device: pos
        self.queues = []
        def make_queue(blocks, device, options):
            self.queues.append(tuple(self.root.blocks.index(b) if hasattr(self.root.blocks, 'index') else
                                    next(i for i, block in enumerate(self.root.blocks) if b is block)
                                    for b in blocks))
            return None
        self.prefetch = types.SimpleNamespace(make_prefetch_queue=make_queue,
                        prefetch_queue_pop=lambda *a, **k: None,
                        malloc_graph_recording=lambda: False)
        self.core = types.SimpleNamespace(rope_rotation_table=lambda pos, dtype: pos)
        def native(h, t, segments, layout, options):
            for i, block in enumerate(self.root.blocks):
                options['block_index'] = i
                h = block(h, t, segments, None, transformer_options=options)
            return h
        self.policy = h3.H3Policy(self.root, torch.device('cpu'), self.core, self.prefetch, native)
        self.layout = types.SimpleNamespace(signature=(2, 1, 2, 2, 1),
                            segments=[(0, 2, 'text'), (2, 4, 'audio'), (4, 8, 'video')],
                            position_ids=torch.zeros(8, 3))
        self.segments = [(0, 2, 0), (2, 4, 1), (4, 8, 2)]
        self.sigmas = torch.linspace(1., 0., 7)
        for name, result in (('_capturing', False), ('_compiling', False), ('_room', True)):
            mock = patch.object(h3, name, return_value=result)
            mock.start()
            self.addCleanup(mock.stop)

    def call(self, step, x=None, **extra):
        options = dict(sample_sigmas=self.sigmas, sigmas=self.sigmas[step:step+1],
                       cond_or_uncond=[0], uuids=['fixed-condition'])
        options.update(extra)
        if x is None:
            x = torch.zeros(8, 8)
        return self.policy.run(x, None, self.segments, self.layout, options)

    @torch.no_grad()
    def test_six_step_h3_actually_omits_46_blocks_and_prefetch(self):
        with r.scope(self.policy):
            for i in range(6):
                self.assertTrue(torch.equal(self.call(i), torch.full((8, 8), 50.)))
            state = r._ACTIVE.get()
            self.assertEqual((state.reused, state.skipped, state.forwards), (2, 46, 6))
            self.assertEqual(sum(block.calls for block in self.root.blocks), 254)
            self.assertEqual(len(self.queues), 4)
            self.assertEqual(len(self.queues[0]), 50)
            self.assertEqual(len(self.queues[1]), 50)
            self.assertEqual(len(self.queues[2])+len(self.queues[3]),54)
            self.assertEqual(set(self.queues[2]) | set(self.queues[3]), set(range(50)))
            self.assertEqual(set(self.queues[2]) & set(self.queues[3]), {0,1,48,49})
            self.assertEqual(self.root.blocks[20].calls, 5)
            self.assertEqual(self.root.blocks[0].calls, 6)
            self.assertEqual(self.root.blocks[49].calls, 6)
        self.assertFalse(state.anchors)

    @torch.no_grad()
    def test_direction_change_can_reuse_stable_local_residuals(self):
        with r.scope(self.policy):
            for i in range(6):
                x = torch.full((8,8), 100. if i%2 == 0 else -100.)
                out = self.call(i,x)
                self.assertTrue(torch.isfinite(out).all())
            self.assertGreater(r._ACTIVE.get().skipped,0)


    @torch.no_grad()
    def test_h3_accepts_own_attention_after_module_split(self):
        override = g.compute._Attention.__new__(g.compute._Attention)
        with r.scope(self.policy):
            for i in range(6):
                self.assertTrue(torch.equal(self.call(i, optimized_attention_override=override),
                                            torch.full((8, 8), 50.)))
            self.assertEqual(r._ACTIVE.get().skipped, 46)

    def test_h3_attention_allowlist(self):
        def veda(*args):
            pass
        for module in ('veda_comfy.comfy_patch', 'custom_nodes.veda_comfy.comfy_patch'):
            veda.__module__ = module
            self.assertTrue(self.h3._attention_supported({'optimized_attention_override': veda}))
        for module in ('other_veda_comfy.comfy_patch', 'unknown', None):
            veda.__module__ = module
            self.assertFalse(self.h3._attention_supported({'optimized_attention_override': veda}))
        impostor = type('_Attention', (), {'__module__': 'GPUOptimizer', '__call__': lambda self: None})()
        self.assertFalse(self.h3._attention_supported({'optimized_attention_override': impostor}))

    @torch.no_grad()
    def test_h3_drift_and_foreign_override_remain_native(self):
        with r.scope(self.policy):
            self.call(0)
            self.call(1)
            self.assertTrue(torch.equal(self.call(2, torch.full((8, 8), 100.)), torch.full((8, 8), 150.)))
            self.assertEqual(r._ACTIVE.get().reused, 0)
            self.assertEqual(r._ACTIVE.get().reasons['input-amplitude'], 1)
        with r.scope(self.policy):
            self.call(0, optimized_attention_override=lambda *a: None)
            self.assertTrue(r._ACTIVE.get().disabled)
            self.assertEqual(r._ACTIVE.get().reasons['external-attention-override'], 1)

if __name__ == '__main__':
    unittest.main()
