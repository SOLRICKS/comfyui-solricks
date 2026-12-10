"""Load one local node package, using its own sibling modules and weights."""

import hashlib
import importlib
import sys
import types
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import torch


def resolve_node_dir(directory):
    root = Path(directory).resolve()
    for path in (root / "nodes", root):
        if (path / "VideoTAADLAA.py").is_file():
            return path
    raise FileNotFoundError(f"Missing VideoTAADLAA.py under {root}")


def load_standalone(directory, tag):
    root = resolve_node_dir(directory)
    # Avoid importing unrelated custom nodes from the package's __init__.py.
    package_name = f"_solricks_validation_{tag}"
    package = types.ModuleType(package_name)
    package.__path__ = [str(root)]
    sys.modules[package_name] = package
    # Use the node's own standalone fallback even in a ComfyUI Python install.
    # Do not initialize the ComfyUI server or select its VRAM policy.
    original_import = __import__

    def standalone_import(name, *args, **kwargs):
        if name == "comfy" or name.startswith("comfy."):
            raise ModuleNotFoundError("No module named 'comfy'", name="comfy")
        return original_import(name, *args, **kwargs)

    with patch("builtins.__import__", new=standalone_import):
        return importlib.import_module(f"{package_name}.VideoTAADLAA")


@contextmanager
def select_device(module, device):
    # Only the device selector is replaced. Kernels, inference, and transfers are real.
    with patch.object(
        module.VideoTAADLAA, "_get_device", return_value=torch.device(device)
    ):
        yield


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
