# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# GPU Optimizer

from . import _setup_pointwise
from .zimage import _feed_forward_specs


def setup(model, root, device):
    from comfy.ldm.ideogram4 import model as core
    from comfy.ldm.lumina import model as lumina

    if type(root) not in (getattr(core, "Ideogram4Transformer", None),
                          getattr(core, "Ideogram4Transformer2DModel", None)):
        return None, "fusion=model unsupported"
    return _setup_pointwise(model, root, device, "Ideogram 4 SwiGLU", _feed_forward_specs(lumina))
