# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# GPU Optimizer

import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'nodes'))
import GPUOptimizer as g


def model_with(root=None, config=None):
    return types.SimpleNamespace(
        model=types.SimpleNamespace(model_config=config),
        get_model_object=lambda name: root,
    )


class ModelInfoTests(unittest.TestCase):
    def test_supported_model_names(self):
        for cls, label in (
            ('MiniMaxH3', 'MiniMax H3 Video'),
            ('MiniMaxH3Image', 'MiniMax H3 Image'),
            ('Flux', 'FLUX.1'),
            ('Flux2', 'FLUX.2'),
            ('Flux3', 'FLUX 3'),
            ('Krea2', 'Krea 2'),
            ('ZImage', 'Z-Image'),
            ('QwenImage', 'Qwen-Image'),
            ('QwenImage21', 'Qwen-Image 2.1'),
            ('Ideogram4', 'Ideogram 4.0'),
            ('SD15', 'Stable Diffusion 1.5'),
            ('SDXL', 'SDXL'),
        ):
            with self.subTest(model=cls):
                config = type(cls, (), {'__module__': 'comfy.supported_models'})()
                self.assertEqual(g.runtime._model_label(model_with(config=config)), label)

    def test_root_class_fallback(self):
        root = type('MiniMaxH3ImageModel', (), {'__module__': 'comfy.ldm.minimax.model'})()
        self.assertEqual(g.runtime._model_label(model_with(root=root)), 'MiniMax H3 Image')

    def test_unknown_root(self):
        class OtherModel:
            pass
        self.assertEqual(g.runtime._model_label(model_with(root=OtherModel())), 'OtherModel')
        self.assertEqual(g.runtime._model_label(model_with()), 'Unknown')
        self.assertEqual(g.runtime._model_label(object()), 'Unknown')

    def test_ui_does_not_change_outputs(self):
        config = type('Krea2', (), {'__module__': 'comfy.supported_models'})()
        model = model_with(config=config)
        status = 'fusion=Krea 2 SwiGLU (runtime probe pending)'
        node = g.GPUOptimizer()
        with patch.object(node, 'patch', return_value=(model, status)) as run:
            output = getattr(node, node.FUNCTION)(model, mode='Monitor')
        run.assert_called_once_with(model, mode='Monitor')
        self.assertIs(output['result'][0], model)
        self.assertEqual(output['result'][1], status)
        self.assertEqual(output['ui']['gpu_optimizer_model'], ['Krea 2'])
        self.assertEqual(output['ui']['gpu_optimizer_status'], [status])

    def test_dry_run_reports_model_without_cuda(self):
        config = type('Flux2', (), {'__module__': 'comfy.supported_models'})()
        model = model_with(config=config)
        with patch.object(g.runtime, '_device', return_value=None):
            output = g.GPUOptimizer().execute(model, dry_run=True, power_headroom_percent=10)
        self.assertIs(output['result'][0], model)
        self.assertIn('board power unchanged', output['result'][1])
        self.assertEqual(output['ui']['gpu_optimizer_model'], ['FLUX.2'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
