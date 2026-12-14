# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS

import importlib
import inspect

import torch


def optional_module(name):
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as error:
        # An absent optional module is different from a broken dependency.
        if error.name and (name == error.name or name.startswith(error.name + ".")):
            return None
        raise


def compatible_call(function, *args, **kwargs):
    if not callable(function):
        return False
    try:
        signature = inspect.signature(function)
    except (TypeError, ValueError):
        return True  # Signature unavailable; let the call raise.
    try:
        signature.bind(*args, **kwargs)
    except TypeError:
        return False
    return True


def is_torch_oom(error):
    oom_types = (getattr(torch, "OutOfMemoryError", None),
                 getattr(torch.cuda, "OutOfMemoryError", None))
    return any(cls is not None and isinstance(error, cls) for cls in oom_types)


def is_oom(error: BaseException, *, runtime_only: bool = True) -> bool:
    if is_torch_oom(error):
        return True
    return (not runtime_only or isinstance(error, RuntimeError)) and (
        "out of memory" in str(error).lower()
    )


def execution_device(management):
    if management is not None:
        return management.get_torch_device()
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def cuda_device():
    if not torch.cuda.is_available():
        return None
    try:
        import comfy.model_management as mm
    except ImportError:
        return torch.device("cuda", torch.cuda.current_device())
    device = torch.device(mm.get_torch_device())
    return device if device.type == "cuda" else None
