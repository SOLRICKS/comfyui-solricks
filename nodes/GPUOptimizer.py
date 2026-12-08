# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
# GPU Optimizer

import ast
import atexit
import functools
import inspect
import importlib
import importlib.util
import json
import logging
import math
import os
import sys
import threading
import time
import textwrap
import types
import uuid
import weakref
from contextlib import nullcontext
from pathlib import Path
from typing import NamedTuple

import torch


__version__ = "0.4.1"
log = logging.getLogger("GPUOptimizer")
_TAG = "solricks.gpu_optimizer"
_OVERRIDE = "optimized_attention_override"
_COMPILE = "torch.compile"
_COMPILE_OPTIONS = "torch_compile_kwargs"
_COMPILE_OWNER = _TAG + ".compiler"
_FUSION_MARK = "_solricks_h3_fusion"
_FUSION_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_POWER_LOCK = threading.Lock()
_POWER_BLOCKED = set()
_MIB = 1024 ** 2
_POWER_TEMP_LIMIT = 82
_MIN_POWER_TEMP_LIMIT = 60

# Attention probes: memory budget, cache size and timing threshold.
_MAX_PROBE_BYTES = 96 * _MIB
_MIN_PROBE_FREE = 768 * _MIB
_MAX_ATTENTION_PROBES = 4
_MAX_ATTENTION_CACHE = 128
_PROBE_SPEED_RATIO = 0.90
_OOM_RETRY_SECONDS = 5.0
_MIN_FUSION_ELEMENTS = 16384
_FATAL_CUDA_ERRORS = ("illegal memory access", "device-side assert",
                       "launch failure", "device lost", "misaligned address",
                       "illegal instruction", "context is destroyed", "launch timeout")
_UNSUPPORTED_KERNEL_ERRORS = (
    "no available kernel", "no viable backend", "no suitable kernel",
    "no kernel image is available", "not implemented for", "requires compute capability",
)
_TRITON_SETUP_ERRORS = (
    "active drivers", "cannot find compiler", "c compiler",
    "unsupported gpu", "unsupported architecture", "ptxas error", "`ptxas` failed",
)

_KERNELS = {
    "Adaptive dense": ("pytorch", "flash"),
    "Preserve": (),
    "PyTorch SDPA": ("pytorch",),
    "FlashAttention": ("flash",),
    "SageAttention (INT8)": ("sage",),
}
_ATTENTION = tuple(_KERNELS)
_COMPILERS = ("Off", "Inductor blocks", "Inductor model")
_PREVIEWS = ("Disabled", "Every 4 steps", "Every 2 steps", "Keep")
_DENSE = {"attention_basic", "attention_pytorch", "attention_flash",
          "attention_split", "attention_sub_quad", "attention_xformers"}
_EXPLICIT = _DENSE | {"attention_sage", "attention3_sage"}
_TOLERANCE = {torch.float16: (0.002, 0.005, 0.0015),
              torch.bfloat16: (0.008, 0.02, 0.005)}
_BLOCKS = ("transformer_blocks", "single_transformer_blocks", "double_blocks",
           "single_blocks", "blocks", "layers", "video_blocks", "audio_blocks")


def _installed(name):
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError, AttributeError):
        return False


def _device(model):
    device = torch.device(model.load_device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    return device if device.index is not None else torch.device("cuda", torch.cuda.current_device())


def _is_hip():
    return bool(getattr(torch.version, "hip", None))


def _multi_gpu(model):
    get = getattr(model, "get_additional_models_with_key", None)
    return bool(callable(get) and get("multigpu"))


def _transformer(model):
    return model.model_options.setdefault("transformer_options", {})


def _native_function(fn):
    return getattr(fn, "__wrapped__", fn)


def _same_function(a, b):
    return _native_function(a) is _native_function(b)


def _info(device):
    packages = [label for module, label in (("triton", "Triton"),
                ("flash_attn", "FlashAttention"), ("sageattention", "SageAttention"))
                if _installed(module)]
    if _is_hip():
        props = torch.cuda.get_device_properties(device)
        arch = getattr(props, "gcnArchName", None) or "ROCm"
        runtime = f"HIP {torch.version.hip}"
    else:
        major, minor = torch.cuda.get_device_capability(device)
        arch = f"SM{major}{minor}"
        runtime = f"CUDA {torch.version.cuda}"
    return (f"{torch.cuda.get_device_name(device)} ({arch}), "
            f"{runtime}, Torch {torch.__version__}; "
            f"packages: {', '.join(packages) or 'none'}")


def _nvml_uuid(value):
    if isinstance(value, (bytes, bytearray, memoryview)):
        value = bytes(value)
        if len(value) == 16:
            return "GPU-" + str(uuid.UUID(bytes=value))
        value = value.decode("ascii")
    if value is None:
        return None
    text = str(value).strip()
    if text.startswith("MIG-"):
        return None
    return "GPU-" + str(uuid.UUID(text.removeprefix("GPU-")))


class _Settings(NamedTuple):
    mode: str
    preview: str
    telemetry: bool
    power_headroom: int
    temperature_limit: int
    precise_timing: bool


def _source_tree(source):
    tree = ast.parse(textwrap.dedent(source))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and ast.get_docstring(node) is not None:
            node.body.pop(0)
    return ast.dump(tree, include_attributes=False)


def _source_matches(fn, expected, module):
    if (not inspect.isfunction(fn) or getattr(fn, "__wrapped__", None) is not None
            or fn.__module__ != module):
        return False
    try:
        return _source_tree(inspect.getsource(fn)) == expected
    except (OSError, TypeError, SyntaxError):
        return False


_PREVIEW_SOURCE = _source_tree("""
def callback(step, x0, x, total_steps):
    if x0_output_dict is not None:
        x0_output_dict["x0"] = x0
    preview_bytes = None
    if previewer:
        if x0.is_nested:
            x0 = x0.tensors[0]
        preview_bytes = previewer.decode_latent_to_preview_image(preview_format, x0)
    pbar.update_absolute(step + 1, total_steps, preview_bytes)
""")


def _preview_callback(callback, policy):
    if policy == "Keep" or not callable(callback):
        return callback
    if (getattr(callback, "__module__", None), getattr(callback, "__qualname__", None)) != (
            "latent_preview", "prepare_callback.<locals>.callback"):
        return callback
    if not _source_matches(callback, _PREVIEW_SOURCE, "latent_preview"):
        log.info("[GPU Optimizer] Preview callback changed; retaining native preview")
        return callback
    try:
        from latent_preview import LatentPreviewer
        state = inspect.getclosurevars(callback).nonlocals
    except (ImportError, AttributeError, ValueError, TypeError):
        return callback
    if set(state) != {"pbar", "preview_format", "previewer", "x0_output_dict"}:
        log.info("[GPU Optimizer] Preview callback state changed; retaining native preview")
        return callback
    previewer, store, pbar = state["previewer"], state["x0_output_dict"], state["pbar"]
    if previewer is None:
        return callback
    decode = getattr(LatentPreviewer, "decode_latent_to_preview_image", None)
    if (not callable(getattr(pbar, "update_absolute", None))
            or (store is not None and type(store) is not dict)
            or getattr(decode, "__module__", None) != "latent_preview"
            or getattr(decode, "__qualname__", None) != "LatentPreviewer.decode_latent_to_preview_image"
            or getattr(getattr(previewer, "decode_latent_to_preview_image", None), "__func__", None) is not decode):
        log.info("[GPU Optimizer] Custom preview decoder or state; retaining native preview")
        return callback
    interval = {"Every 4 steps": 4, "Every 2 steps": 2}.get(policy)

    def reduced(step, x0, x, total_steps):
        if (interval and ((step + 1) % interval == 0 or step + 1 == total_steps)
                or getattr(getattr(previewer, "decode_latent_to_preview_image", None), "__func__", None) is not decode
                or getattr(LatentPreviewer, "decode_latent_to_preview_image", None) is not decode):
            return callback(step, x0, x, total_steps)
        if store is not None:
            store["x0"] = x0
        pbar.update_absolute(step + 1, total_steps, None)

    return reduced


def _power_state_dir():
    if os.name == "nt":
        root = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        root = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state")
    return root / "solricks" / "gpu-optimizer"


def _process_scope():
    # A Linux PID is only meaningful within the same boot and PID namespace.
    try:
        if os.name == "nt":
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Cryptography",
                                0, winreg.KEY_READ | winreg.KEY_WOW64_64KEY) as key:
                guid, _ = winreg.QueryValueEx(key, "MachineGuid")
            return "windows:" + str(uuid.UUID(guid))
        if sys.platform.startswith("linux"):
            boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
            ns = os.stat("/proc/self/ns/pid")
            return f"linux:{uuid.UUID(boot)}:{ns.st_dev}:{ns.st_ino}"
    except (OSError, ValueError, ImportError):
        pass
    return None


def _process_dead(pid):
    if type(pid) is not int or not 0 < pid < 2**31 or pid == os.getpid():
        return False
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        open_process = kernel.OpenProcess
        open_process.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        open_process.restype = wintypes.HANDLE
        wait = kernel.WaitForSingleObject
        wait.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        wait.restype = wintypes.DWORD
        close = kernel.CloseHandle
        close.argtypes = (wintypes.HANDLE,)
        close.restype = wintypes.BOOL
        handle = open_process(0x00100000, False, pid)  # SYNCHRONIZE
        if not handle:
            return ctypes.get_last_error() == 87  # ERROR_INVALID_PARAMETER: no such PID
        try:
            return wait(handle, 0) == 0  # WAIT_OBJECT_0
        finally:
            close(handle)
    if sys.platform.startswith("linux"):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        except OSError:
            pass
    return False


def _lock_power_file(path):
    # Leave the lock file on disk. Unlinking it could let another process lock a new inode
    # while the original file is still locked.
    path.parent.mkdir(parents=True, exist_ok=True)
    file = path.open("a+b")
    try:
        if os.name == "nt":
            import msvcrt
            file.seek(0)
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        file.close()
        raise
    return file


class _NVMLSession:
    def __init__(self, device, settings):
        self.device = device
        self.settings = settings
        self.api = None
        self.handle = None
        self.identity = None
        self.initialized = False
        self.closed = False
        self.restore_uncertain = False
        self.original = None
        self.applied = None
        self.locked = False
        self.stop = threading.Event()
        self.worker = None
        self.sample_totals = [0.0] * 4
        self.sample_counts = [0] * 4
        self.file_lock = None
        self.power_mutex = threading.RLock()
        self.recovery_file = None
        self.exit_registered = False
        self.exiting = False

    def _errors(self):
        error = getattr(self.api, "NVMLError", None)
        errors = (OSError,)
        if isinstance(error, type) and issubclass(error, Exception):
            errors += (error,)
        return errors

    def _read(self, name, *args):
        read = getattr(self.api, name, None)
        if not callable(read):
            return None
        try:
            return read(self.handle, *args)
        except self._errors():
            return None

    def _temperature(self):
        sensor = getattr(self.api, "NVML_TEMPERATURE_GPU", None)
        return None if sensor is None else self._read("nvmlDeviceGetTemperature", sensor)

    def _open(self):
        try:
            self.api = importlib.import_module("pynvml")
        except (ImportError, OSError):
            log.info("[GPU Optimizer] NVML unavailable")
            return False
        init = getattr(self.api, "nvmlInit", None)
        shutdown = getattr(self.api, "nvmlShutdown", None)
        get_handle = getattr(self.api, "nvmlDeviceGetHandleByUUID", None)
        if not all(callable(fn) for fn in (init, shutdown, get_handle)):
            log.info("[GPU Optimizer] NVML API incomplete")
            return False
        # CUDA and NVML indices may differ.
        try:
            identity = _nvml_uuid(getattr(torch.cuda.get_device_properties(self.device), "uuid", None))
        except (TypeError, ValueError) as error:
            log.info("[GPU Optimizer] CUDA device UUID: %s", error)
            return False
        if identity is None:
            log.info("[GPU Optimizer] CUDA device UUID unavailable or MIG; NVML skipped")
            return False
        try:
            init()
            self.initialized = True
            self.handle = get_handle(identity.encode("ascii"))
            self.identity = identity
            return True
        except self._errors() as error:
            log.info("[GPU Optimizer] NVML: %s", error)
            return False

    def _journal_path(self):
        return _power_state_dir() / (uuid.uuid5(uuid.NAMESPACE_OID, self.identity).hex + ".json")

    def _recover_pending(self, path, set_limit):
        # The caller holds both locks. Journals from older versions lack a scope
        # field and need manual recovery.
        try:
            with path.open("r", encoding="utf-8") as file:
                raw = file.read(4097)
            if len(raw) > 4096:
                return False
            record = json.loads(raw)
            scope = _process_scope()
            if not isinstance(record, dict) or scope is None or record.get("scope") != scope:
                return False
            if record.get("gpu") != self.identity or not _process_dead(record.get("pid")):
                return False
            original, target = record.get("original_mw"), record.get("target_mw")
            if type(original) is not int or type(target) is not int or not 0 < original < target:
                return False
            limits = self._read("nvmlDeviceGetPowerManagementLimitConstraints")
            default = self._read("nvmlDeviceGetPowerManagementDefaultLimit")
            current = self._read("nvmlDeviceGetPowerManagementLimit")
            if (not isinstance(limits, (tuple, list)) or len(limits) != 2
                    or any(type(v) is not int for v in limits)
                    or type(default) is not int or type(current) is not int):
                return False
            minimum, maximum = limits
            if not (0 < minimum <= default <= original < target <= maximum
                    and target <= default * 110 // 100):
                return False
            if current == target:
                set_limit(self.handle, original)
                if self._read("nvmlDeviceGetPowerManagementLimit") != original:
                    return False
            elif current != original:
                return False
            path.unlink()
            log.info("[GPU Optimizer] Recovered board power to %.0f W; increase skipped for this run", original / 1000)
            return True
        except (ValueError, UnicodeError) + self._errors() as error:
            log.warning("[GPU Optimizer] Power recovery: %s", error)
            return False

    def _arm_restore(self, current, target):
        if self.identity is None:
            return False
        path = None
        created = False
        try:
            root = _power_state_dir()
            root.mkdir(parents=True, exist_ok=True)
            path = self._journal_path()
            with path.open("x", encoding="utf-8") as file:
                created = True
                json.dump({"gpu": self.identity, "original_mw": current,
                           "target_mw": target, "pid": os.getpid(),
                           "scope": _process_scope()}, file)
                file.flush()
                os.fsync(file.fileno())
            if os.name == "posix":
                fd = os.open(root, os.O_RDONLY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
            self.recovery_file = path
        except FileExistsError:
            log.warning("[GPU Optimizer] Pending power recovery: %s. Verify the GPU power limit before removing this file.", path)
            return False
        except OSError as error:
            if created:
                try:
                    path.unlink()
                except OSError:
                    pass
            log.warning("[GPU Optimizer] Power recovery file unavailable: %s", error)
            return False
        try:
            atexit.register(self._exit_restore)
        except Exception as error:
            self._finish_power()
            log.warning("[GPU Optimizer] Power exit hook unavailable: %s", error)
            return False
        self.exit_registered = True
        return True

    def _finish_power(self):
        self.applied = None
        if self.recovery_file is not None:
            try:
                self.recovery_file.unlink(missing_ok=True)
            except OSError as error:
                log.warning("[GPU Optimizer] Cannot remove power recovery file: %s", error)
            self.recovery_file = None
        if self.exit_registered and not self.exiting:
            atexit.unregister(self._exit_restore)
            self.exit_registered = False

    def _exit_restore(self):
        self.stop.set()
        if not self.power_mutex.acquire(timeout=2):
            log.error("[GPU Optimizer] Power restore busy at exit; check driver limit")
            return
        self.exiting = True
        reopened = False
        try:
            if self.applied is None:
                return
            if not self.initialized:
                if self.identity is None:
                    return
                self.api.nvmlInit()
                reopened = True
                self.handle = self.api.nvmlDeviceGetHandleByUUID(self.identity.encode("ascii"))
            for _ in range(2):
                if self.applied is None:
                    break
                self._restore_power()
            if self.applied is not None:
                log.error("[GPU Optimizer] Power restore unresolved at exit; check driver limit")
        except Exception as error:
            log.error("[GPU Optimizer] Exit power restore: %s", error)
        finally:
            try:
                if reopened:
                    self.api.nvmlShutdown()
            except self._errors():
                log.warning("[GPU Optimizer] NVML shutdown failed")
            finally:
                self.power_mutex.release()

    def _raise_power(self):
        with self.power_mutex:
            if not self.stop.is_set():
                self._apply_power()

    def _apply_power(self):
        if not self.settings.power_headroom or self.settings.mode != "Optimize":
            return
        set_limit = getattr(self.api, "nvmlDeviceSetPowerManagementLimit", None)
        if not callable(set_limit):
            log.info("[GPU Optimizer] NVML power control unavailable")
            return
        self.locked = _POWER_LOCK.acquire(blocking=False)
        if not self.locked:
            log.info("[GPU Optimizer] Another power session is active")
            return
        if self.identity is not None and self.identity in _POWER_BLOCKED:
            log.warning("[GPU Optimizer] Power increase blocked after an unverified restore; check the driver power limit and recovery file")
            return
        if self.identity is None:
            return
        path = self._journal_path()
        try:
            self.file_lock = _lock_power_file(path.parent / ".locks" / (path.stem + ".lock"))
        except (OSError, ImportError) as error:
            log.warning("[GPU Optimizer] Power lock unavailable: %s", error)
            return
        if path.exists():
            if not self._recover_pending(path, set_limit):
                log.warning("[GPU Optimizer] Pending power recovery: %s. Verify the GPU power limit before removing this file.", path)
            return
        temperature = self._temperature()
        current = self._read("nvmlDeviceGetPowerManagementLimit")
        default = self._read("nvmlDeviceGetPowerManagementDefaultLimit")
        limits = self._read("nvmlDeviceGetPowerManagementLimitConstraints")
        if (not isinstance(temperature, (int, float)) or not math.isfinite(temperature)
                or temperature < 0 or temperature >= self.settings.temperature_limit
                or type(current) is not int or type(default) is not int
                or not isinstance(limits, (tuple, list)) or len(limits) != 2
                or any(type(value) is not int for value in limits)):
            return
        if current < default:
            log.info("[GPU Optimizer] Existing power cap retained (%.0f W)", current / 1000)
            return
        minimum, maximum = map(int, limits)
        if not (0 < minimum <= current <= maximum and minimum <= default <= maximum):
            return
        target = min(maximum, default * (100 + self.settings.power_headroom) // 100)
        if target <= current:
            return
        if not self._arm_restore(current, target):
            return
        self.original, self.applied = current, target
        try:
            set_limit(self.handle, target)
        except self._errors() as error:
            log.info("[GPU Optimizer] Power setting: %s", error)
            self._restore_power()
            return
        actual = self._read("nvmlDeviceGetPowerManagementLimit")
        if actual is None:
            actual = self._read("nvmlDeviceGetPowerManagementLimit")
        if actual != target:
            log.warning("[GPU Optimizer] Power readback mismatch; cancelling increase")
            if actual is not None:
                self.applied = actual
            self._restore_power()
            return
        log.info("[GPU Optimizer] Board power %.0f -> %.0f W", current / 1000, actual / 1000)

    def _restore_power(self):
        with self.power_mutex:
            self._restore_limit()

    def _restore_limit(self):
        if self.applied is None:
            return
        current = self._read("nvmlDeviceGetPowerManagementLimit")
        if current == self.original:
            self._finish_power()
            return
        if current is not None and current != self.applied:
            log.warning("[GPU Optimizer] Power limit changed externally; retaining it")
            if not self.restore_uncertain:
                self._finish_power()
            return
        set_limit = getattr(self.api, "nvmlDeviceSetPowerManagementLimit", None)
        if not callable(set_limit):
            self.restore_uncertain = True
            log.error("[GPU Optimizer] NVML power control unavailable; check driver power limit")
            return
        try:
            set_limit(self.handle, self.original)
            actual = self._read("nvmlDeviceGetPowerManagementLimit")
            if actual == self.original:
                self._finish_power()
                log.info("[GPU Optimizer] Board power restored to %.0f W", actual / 1000)
            else:
                self.restore_uncertain = True
                log.error("[GPU Optimizer] Power restore not verified; check driver power limit")
        except self._errors() as error:
            self.restore_uncertain = True
            log.error("[GPU Optimizer] Power restore failed: %s. Check the driver power limit.", error)
        except Exception:
            self.restore_uncertain = True
            log.exception("[GPU Optimizer] Unexpected power restore failure; recovery record retained")
            raise

    def _poll(self):
        temperature = self._temperature()
        if self.applied is not None and (not isinstance(temperature, (int, float))
                or not math.isfinite(temperature) or temperature < 0
                or temperature >= self.settings.temperature_limit):
            self._restore_power()
        if self.settings.telemetry:
            utilization = self._read("nvmlDeviceGetUtilizationRates")
            clock_type = getattr(self.api, "NVML_CLOCK_SM", None)
            clock = None if clock_type is None else self._read("nvmlDeviceGetClockInfo", clock_type)
            power = self._read("nvmlDeviceGetPowerUsage")
            values = (temperature, getattr(utilization, "gpu", None), clock,
                      None if power is None else power / 1000)
            for i, value in enumerate(values):
                if isinstance(value, (int, float)) and math.isfinite(value):
                    self.sample_totals[i] += value
                    self.sample_counts[i] += 1

    def _run(self):
        while not self.stop.wait(0.5):
            try:
                self._poll()
            except Exception:
                log.exception("[GPU Optimizer] GPU polling stopped")
                self._restore_power()
                return

    def __enter__(self):
        if _is_hip() or not (self.settings.telemetry or (self.settings.mode == "Optimize" and self.settings.power_headroom)):
            return self
        try:
            if self._open():
                self._raise_power()
                if self.applied is not None or self.settings.telemetry:
                    self._poll()
                    self.worker = threading.Thread(target=self._run, name="solricks-gpu-monitor", daemon=True)
                    self.worker.start()
        except self._errors() as error:
            self.__exit__(type(error), error, error.__traceback__)
            log.warning("[GPU Optimizer] NVML session disabled: %s", error)
        except BaseException as error:
            self.__exit__(type(error), error, error.__traceback__)
            raise
        return self

    def __exit__(self, *exc):
        if self.closed:
            return False
        self.closed = True
        self.stop.set()
        try:
            if self.worker is not None and self.worker.ident is not None:
                self.worker.join()
            if self.handle is not None:
                for _ in range(2):
                    if self.applied is None:
                        break
                    self._restore_power()
            if any(self.sample_counts):
                def average(i):
                    count = self.sample_counts[i]
                    return f"{self.sample_totals[i]/count:.1f}" if count else "n/a"
                log.info("[GPU Optimizer] Avg GPU: %s%% | SM clock: %s MHz | power: %s W | temperature: %s C",
                         average(1), average(2), average(3), average(0))
        finally:
            if self.applied is not None and self.identity is not None:
                _POWER_BLOCKED.add(self.identity)
            try:
                with self.power_mutex:
                    if self.initialized:
                        try:
                            self.api.nvmlShutdown()
                        except self._errors():
                            log.warning("[GPU Optimizer] NVML shutdown failed")
                        finally:
                            self.initialized = False
            finally:
                try:
                    if self.file_lock is not None:
                        self.file_lock.close()
                        self.file_lock = None
                finally:
                    if self.locked:
                        _POWER_LOCK.release()
                        self.locked = False
        return False


class _Sampler:
    def __init__(self, settings, device, fusion=None):
        self.settings = settings
        self.device = device
        self.fusion = fusion

    def __call__(self, executor, *args, **kwargs):
        cfg = self.settings
        guider = args[0] if args else kwargs.get("model_wrap")
        patcher = getattr(guider, "model_patcher", None)
        if patcher is not None and (_device(patcher) != self.device or _multi_gpu(patcher)):
            log.warning("[GPU Optimizer] Sampler device or GPU topology changed; sampler controls skipped")
            return executor(*args, **kwargs)
        if cfg.mode == "Optimize" and cfg.preview != "Keep":
            if len(args) > 3:
                args = (*args[:3], _preview_callback(args[3], cfg.preview), *args[4:])
            elif "callback" in kwargs:
                kwargs["callback"] = _preview_callback(kwargs["callback"], cfg.preview)
        if cfg.precise_timing:
            torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        fusion = self.fusion
        before = fusion.snapshot() if fusion is not None else None
        row_checks = fusion.inference_row_checks if fusion is not None else 0
        indexed = fusion.indexed_calls if fusion is not None else 0
        monitor = cfg.telemetry or (cfg.mode == "Optimize" and cfg.power_headroom)
        session = _NVMLSession(self.device, cfg) if monitor and not _is_hip() else nullcontext()
        try:
            with session:
                result = executor(*args, **kwargs)
                if cfg.precise_timing:
                    torch.cuda.synchronize(self.device)
        except BaseException:
            log.info("[GPU Optimizer] Sampling stopped after %.2f s", time.perf_counter() - start)
            raise
        log.info("[GPU Optimizer] Sampling %.2f s (%s)", time.perf_counter() - start,
                 "synchronized" if cfg.precise_timing else "wall time")
        if fusion is not None:
            calls, elements, skipped = (a - b for a, b in zip(fusion.snapshot(), before))
            log.info("[GPU Optimizer] H3 modulation: %d fused segments, %.1fM elements, %d native segments",
                     calls, elements / 1e6, skipped)
            log.info("[GPU Optimizer] H3 row maps: %d indexed fused segments, %d inference validations",
                     fusion.indexed_calls - indexed, fusion.inference_row_checks - row_checks)
        return result


def _eligible(core, q, k, v, heads, mask, precision, reshape, kwargs, device):
    if not all(isinstance(t, torch.Tensor) for t in (q, k, v)):
        return False
    if q.device != device or q.dtype not in (torch.float16, torch.bfloat16):
        return False
    if any(t.device != q.device or t.dtype != q.dtype for t in (k, v)):
        return False
    if mask is not None or kwargs.get("enable_gqa", False) or not kwargs.get("low_precision_attention", True):
        return False
    if set(kwargs) - {"transformer_options", "_inside_attn_wrapper", "enable_gqa", "low_precision_attention", "scale"}:
        return False
    if precision not in (None, q.dtype):
        return False
    get_precision = getattr(core, "get_attn_precision", None)
    if not callable(get_precision) or get_precision(precision, q.dtype) not in (None, q.dtype):
        return False
    if "scale" in kwargs:
        scale = kwargs["scale"]
        if not isinstance(scale, (int, float)) or not math.isfinite(scale) or scale <= 0:
            return False
    if not isinstance(heads, int) or heads < 1:
        return False
    if any(t.ndim != (4 if reshape else 3) or t.numel() == 0 for t in (q, k, v)):
        return False
    if k.shape != v.shape or q.shape[0] != k.shape[0]:
        return False
    if reshape:
        return q.shape[1] == k.shape[1] == heads and q.shape[-1] == k.shape[-1]
    return q.shape[-1] == k.shape[-1] and q.shape[-1] % heads == 0


def _signature(original, q, k, v, heads, reshape, output_reshape, scale):
    return (original, q.dtype, tuple((tuple(t.shape), tuple(t.stride())) for t in (q, k, v)),
            heads, reshape, output_reshape, scale)


def _fatal_cuda_error(error):
    return any(token in str(error).lower() for token in _FATAL_CUDA_ERRORS)


def _candidate_error(error):
    if _fatal_cuda_error(error):
        return False
    if isinstance(error, (torch.cuda.OutOfMemoryError, NotImplementedError)):
        return True
    # Older backend APIs may report unsupported kernels as RuntimeError.
    return isinstance(error, RuntimeError) and any(
        token in str(error).lower() for token in _UNSUPPORTED_KERNEL_ERRORS)


def _triton_probe_error(error):
    if _fatal_cuda_error(error):
        return False
    if _candidate_error(error) or isinstance(error, (ImportError, OSError)):
        return True
    for module, names in (
        ("triton.compiler.errors", ("CompilationError",)),
        ("triton.runtime.errors", ("OutOfResources", "PTXASError")),
        ("triton", ("CompilationError", "OutOfResources")),
    ):
        loaded = sys.modules.get(module)
        for name in names:
            cls = getattr(loaded, name, None)
            if isinstance(cls, type) and issubclass(cls, Exception) and isinstance(error, cls):
                return True
    return isinstance(error, RuntimeError) and any(
        token in str(error).lower() for token in _TRITON_SETUP_ERRORS)


def _compiling():
    check = getattr(getattr(torch, "compiler", None), "is_compiling", None)
    return bool(callable(check) and check())


def _capturing(device):
    with torch.cuda.device(device):
        return torch.cuda.is_current_stream_capturing()


def _timed(fn, device):
    with torch.cuda.device(device):
        stream = torch.cuda.current_stream(device)
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record(stream)
        result = fn()
        end.record(stream)
        end.synchronize()
        return result, start.elapsed_time(end)


def _equivalent(a, b):
    if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
        return False
    if a.shape != b.shape or a.dtype != b.dtype or a.device != b.device:
        return False
    tolerance = _TOLERANCE.get(a.dtype)
    if tolerance is None or not a.numel():
        return False
    atol, rtol, rms_limit = tolerance
    ref, candidate = a.float(), b.float()
    if not bool(torch.isfinite(ref).all() and torch.isfinite(candidate).all()):
        return False
    if not torch.allclose(candidate, ref, rtol=rtol, atol=atol):
        return False
    error = torch.linalg.vector_norm(candidate - ref)
    norm = torch.linalg.vector_norm(ref).clamp_min(0.01 * math.sqrt(ref.numel()))
    return bool(error <= norm * rms_limit)


class _Attention:
    def __init__(self, core, mode, device, kernels):
        self.core = core
        self.mode = mode
        self.device = device
        self.kernels = kernels
        self.capability = tuple(torch.cuda.get_device_capability(device))
        self.cache = {}
        self.retry_after = {}
        self.lock = threading.Lock()
        self.probes = 0

    def __deepcopy__(self, memo):
        existing = memo.get(id(self))
        if existing is not None:
            return existing
        other = object.__new__(type(self))
        memo[id(self)] = other
        other.__dict__ = {**self.__dict__, "kernels": self.kernels.copy(),
                          "cache": {}, "retry_after": {}, "lock": threading.Lock(), "probes": 0}
        return other

    def _candidates(self, original, q, heads, reshape):
        dim = q.shape[-1] if reshape else q.shape[-1] // heads
        for name in _KERNELS[self.mode]:
            fn = self.kernels.get(name)
            if not callable(fn) or _same_function(fn, original):
                continue
            if name == "flash" and (self.capability < (8, 0) or dim % 8 or not 0 < dim <= 256):
                continue
            if name == "sage" and (self.capability < (8, 0) or dim not in (64, 128)):
                continue
            yield name, fn

    def _probe_allowed(self, q, k, v):
        if _compiling():
            return False
        if _capturing(self.device):
            return False
        size = sum(t.numel() * t.element_size() for t in (q, k, v))
        if size > _MAX_PROBE_BYTES:
            return False
        free, _ = torch.cuda.mem_get_info(self.device)
        return free >= max(_MIN_PROBE_FREE, 8 * size)

    def _remember_native(self, key):
        if key in self.cache or len(self.cache) < _MAX_ATTENTION_CACHE:
            self.cache[key] = None

    def __call__(self, original, q, k, v, heads, mask=None, attn_precision=None,
                 skip_reshape=False, skip_output_reshape=False, **kwargs):
        args = (q, k, v, heads)
        opts = dict(kwargs, mask=mask, attn_precision=attn_precision, skip_reshape=skip_reshape,
                    skip_output_reshape=skip_output_reshape, _inside_attn_wrapper=True)

        def run(fn):
            return fn(*args, **opts)

        allowed = _DENSE if self.mode == "Adaptive dense" else _EXPLICIT
        if (getattr(original, "__module__", None) != self.core.__name__
                or getattr(original, "__name__", None) not in allowed
                or not _eligible(self.core, q, k, v, heads, mask, attn_precision,
                                 skip_reshape, kwargs, self.device)):
            return run(original)

        b, d = q.shape[0], q.shape[-1] if skip_reshape else q.shape[-1] // heads
        length = q.shape[2] if skip_reshape else q.shape[1]
        expected = (b, heads, length, d) if skip_output_reshape else (b, length, heads * d)
        if _compiling():
            if self.mode == "Adaptive dense":
                return run(original)
            candidate = next(self._candidates(original, q, heads, skip_reshape), None)
            return run(candidate[1] if candidate else original)
        key = _signature(original, q, k, v, heads, skip_reshape,
                         skip_output_reshape, kwargs.get("scale"))
        if self.mode != "Adaptive dense":
            retry = self.retry_after.get(key)
            if key in self.cache or (retry is not None and retry > time.monotonic()):
                return run(original)
            candidate = next(self._candidates(original, q, heads, skip_reshape), None)
            if candidate is None:
                return run(original)
            return self._dispatch(run, original, candidate[1], q, expected, key)

        with self.lock:
            cached = key in self.cache
            selected = self.cache.get(key)
            candidates = ()
            if not cached and self.probes < _MAX_ATTENTION_PROBES:
                size = sum(t.numel() * t.element_size() for t in (q, k, v))
                if size > _MAX_PROBE_BYTES:
                    self._remember_native(key)
                    log.debug("[GPU Optimizer] Attention probe skipped: %.1f MiB QKV", size / _MIB)
                else:
                    candidates = tuple(self._candidates(original, q, heads, skip_reshape))
                    if not candidates:
                        self._remember_native(key)
                    elif self._probe_allowed(q, k, v):
                        self.probes += 1
                        self.cache[key] = None
                    else:
                        candidates = ()
        if cached:
            return self._dispatch(run, original, selected, q, expected, key) if selected else run(original)
        if not candidates:
            return run(original)

        reference = run(original)
        try:
            selected, base_ms, best_ms, label = self._benchmark(run, original, reference, candidates)
        except torch.cuda.OutOfMemoryError as error:
            if _fatal_cuda_error(error):
                raise
            log.info("[GPU Optimizer] Attention probe ran out of VRAM")
        else:
            with self.lock:
                self.cache[key] = selected
            log.info("[GPU Optimizer] Attention %s: %.3f -> %.3f ms (%s)",
                     tuple(q.shape), base_ms, best_ms, label)
        return reference

    def _dispatch(self, run, original, candidate, q, expected, key=None):
        if _capturing(self.device):
            return run(original)
        transient = False
        try:
            output = run(candidate)
            if (isinstance(output, torch.Tensor) and output.shape == expected
                    and output.dtype == q.dtype and output.device == q.device):
                return output
            del output
            log.warning("[GPU Optimizer] Attention output mismatch; using existing kernel")
        except (RuntimeError, NotImplementedError) as error:
            if not _candidate_error(error):
                raise
            log.info("[GPU Optimizer] Attention fallback: %s", error)
            transient = isinstance(error, torch.cuda.OutOfMemoryError)
        if key is not None:
            with self.lock:
                if transient and self.mode != "Adaptive dense":
                    if key in self.retry_after or len(self.retry_after) < _MAX_ATTENTION_CACHE:
                        self.retry_after[key] = time.monotonic() + _OOM_RETRY_SECONDS
                else:
                    self._remember_native(key)
        return run(original)

    def _benchmark(self, run, original, reference, candidates):
        def measure(fn):
            return _timed(lambda: run(fn), self.device)

        baseline = []
        for _ in range(2):
            output, elapsed = measure(original)
            del output
            baseline.append(elapsed)
        base_ms = best_ms = min(baseline)
        if any(not math.isfinite(ms) or ms <= 0 for ms in baseline):
            return None, base_ms, base_ms, "existing"
        best, label = None, "existing"
        for name, fn in candidates:
            try:
                timings = self._probe_candidate(run, measure, fn, reference)
            except (RuntimeError, NotImplementedError) as error:
                if not _candidate_error(error):
                    raise
                log.info("[GPU Optimizer] %s probe skipped: %s", name, error)
                continue
            if (timings and all(math.isfinite(ms) and ms > 0 for ms in timings)
                    and max(timings) < best_ms * _PROBE_SPEED_RATIO):
                best, best_ms, label = fn, max(timings), name
        return best, base_ms, best_ms, label

    @staticmethod
    def _probe_candidate(run, measure, fn, reference):
        output = run(fn)
        valid = _equivalent(reference, output)
        del output
        if not valid:
            return None
        timings = []
        for _ in range(2):
            output, elapsed = measure(fn)
            valid = _equivalent(reference, output)
            del output
            if not valid:
                return None
            timings.append(elapsed)
        return timings


@functools.lru_cache(maxsize=1)
def _load_modulation_kernel():
    import triton
    import triton.language as tl

    @triton.jit(do_not_specialize=["N", "ROW", "ROWS_COUNT"])
    def modulation(H, Shift, Scale, Rows, N, ROW, ROWS_COUNT,
                   WIDTH: tl.constexpr, SHIFT_STRIDE: tl.constexpr,
                   SCALE_STRIDE: tl.constexpr, INDEXED: tl.constexpr,
                   TILE: tl.constexpr):
        i = tl.program_id(0) * TILE + tl.arange(0, TILE)
        valid = i < N
        col = i % WIDTH
        if INDEXED:
            row = tl.load(Rows + i // WIDTH, valid, other=0).to(tl.int32)
            row = tl.where(row < 0, row + ROWS_COUNT, row)
            valid = valid & (row >= 0) & (row < ROWS_COUNT)
        else:
            row = ROW
        dtype: tl.constexpr = H.dtype.element_ty
        h = tl.load(H + i, valid, other=0).to(tl.float32)
        scale = tl.load(Scale + row * SCALE_STRIDE + col, valid, other=0)
        shift = tl.load(Shift + row * SHIFT_STRIDE + col, valid, other=0)
        scale = scale.to(dtype).to(tl.float32)
        shift = shift.to(dtype).to(tl.float32)
        # Round after each operation, as in the unfused PyTorch path.
        gain = (1.0 + scale).to(dtype).to(tl.float32)
        product = (h * gain).to(dtype).to(tl.float32)
        tl.store(H + i, (product + shift).to(dtype), valid)

    return modulation


class _H3Fusion:
    def __init__(self, native, kernel, device):
        self.native = native
        self.kernel = kernel
        self.device = device
        self.verified = {}
        self.row_cache = {}
        self.calls = self.elements = self.skipped = 0
        self.indexed_calls = self.inference_row_checks = 0

    def snapshot(self):
        return self.calls, self.elements, self.skipped

    def _valid_rows(self, row, n, table_rows):
        if type(row) is int:
            return -table_rows <= row < table_rows
        if (not isinstance(row, torch.Tensor) or row.dtype != torch.long
                or row.device != self.device or row.ndim != 1
                or row.numel() != n or not row.is_contiguous()):
            return False
        # Inference tensors lack a version counter, so check the indices again.
        if row.is_inference():
            self.inference_row_checks += 1
            lo, hi = torch.aminmax(row)
            return int(lo.item()) >= -table_rows and int(hi.item()) < table_rows
        key = (id(row), row._version, table_rows)
        previous = self.row_cache.get(key)
        if previous is not None and previous[0]() is row:
            return previous[1]
        lo, hi = torch.aminmax(row)
        valid = int(lo.item()) >= -table_rows and int(hi.item()) < table_rows
        if len(self.row_cache) >= 32:
            self.row_cache.clear()
        self.row_cache[key] = (weakref.ref(row), valid)
        return valid

    def _eligible(self, h, shift, scale):
        return (h.ndim == 2 and h.is_contiguous() and h.device == self.device
                and h.dtype in (torch.float16, torch.bfloat16)
                and 0 < h.shape[1] <= 16384 and h.shape[1] % 8 == 0
                and all(t.ndim == 2 and t.device == h.device and t.dtype in _FUSION_DTYPES
                        and t.shape[1] == h.shape[1] and t.stride(1) == 1
                        and t.stride(0) >= t.shape[1] for t in (shift, scale))
                and shift.shape == scale.shape and 0 < shift.shape[0] < 2**20
                and max(shift.stride(0), scale.stride(0)) * shift.shape[0] < 2**31
                and not torch.is_grad_enabled() and not _compiling()
                and not _capturing(self.device))

    def _launch(self, h, shift, scale, row):
        indexed = isinstance(row, torch.Tensor)
        scalar = 0 if indexed else row % scale.shape[0]
        tile = 512
        with torch.cuda.device(self.device):
            self.kernel[((h.numel() + tile - 1) // tile,)](
                h, shift, scale, row if indexed else h, h.numel(), scalar, scale.shape[0],
                h.shape[1], shift.stride(0), scale.stride(0), indexed, tile,
                num_warps=4, enable_fp_fusion=False)

    def _verify(self, h, shift, scale, row):
        key = (h.dtype, shift.dtype, scale.dtype, h.shape[1], shift.stride(0),
               scale.stride(0), isinstance(row, torch.Tensor))
        if key in self.verified:
            return self.verified[key]
        count = min(16, h.shape[0])
        ids = row[:count] if isinstance(row, torch.Tensor) else row
        try:
            probe = h[:count].clone()
            ref = probe.clone()
            self.native(ref, shift, scale, [(0, count, ids)])
        except torch.cuda.OutOfMemoryError as error:
            if _fatal_cuda_error(error):
                raise
            self.verified[key] = False
            log.info("[GPU Optimizer] H3 modulation probe ran out of VRAM")
            return False
        try:
            self._launch(probe, shift, scale, ids)
            valid = bool(torch.equal(probe, ref))
        except Exception as error:
            if not _triton_probe_error(error):
                raise
            log.warning("[GPU Optimizer] H3 fusion probe: %s", error)
            valid = False
        self.verified[key] = valid
        log.info("[GPU Optimizer] H3 modulation %s: %s", h.dtype,
                 "exact probe passed" if valid else "native kernel retained")
        return valid

    def __call__(self, h, shift, scale, segments):
        if not self._eligible(h, shift, scale):
            self.skipped += len(segments)
            return self.native(h, shift, scale, segments)
        # Check that the segments cover the entire packed stream.
        end = 0
        for a, b, row in segments:
            if type(a) is not int or type(b) is not int or a != end or not a <= b <= h.shape[0]:
                self.skipped += len(segments)
                return self.native(h, shift, scale, segments)
            end = b
        if end != h.shape[0]:
            self.skipped += len(segments)
            return self.native(h, shift, scale, segments)
        for a, b, row in segments:
            part = h[a:b]
            if (part.numel() < _MIN_FUSION_ELEMENTS or part.numel() >= 2**31
                    or not self._valid_rows(row, b - a, scale.shape[0])
                    or not self._verify(part, shift, scale, row)):
                self.native(h, shift, scale, [(a, b, row)])
                self.skipped += 1
                continue
            # A failed launch may have already modified part of h.
            self._launch(part, shift, scale, row)
            self.calls += 1
            self.indexed_calls += isinstance(row, torch.Tensor)
            self.elements += part.numel()
        return h


def _owned_fusion(value):
    return getattr(getattr(value, "__func__", None), _FUSION_MARK, False) is True


# ComfyUI H3 adapter reference functions.
_H3_SOURCE = {name: _source_tree(source) for name, source in {
    "forward": """
        def forward(self, x, t_emb, mod_segments, rope_freqs, transformer_options={}, attention=None):
            attention = self.attn if attention is None else attention
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(t_emb)
            h = _mod_scale_shift(self.norm1(x), shift_msa, scale_msa, mod_segments)
            x = _mod_gate(x, gate_msa, attention(h, rope_freqs=rope_freqs, transformer_options=transformer_options), mod_segments)
            h = _mod_scale_shift(self.norm2(x), shift_mlp, scale_mlp, mod_segments)
            return _mod_gate(x, gate_mlp, self.mlp(h), mod_segments)
    """,
    "_mod_scale_shift": """
        def _mod_scale_shift(h, shift, scale, segments):
            for a, b, row in segments:
                h[a:b].mul_(1.0 + _mod_row(scale, row, h.dtype)).add_(_mod_row(shift, row, h.dtype))
            return h
    """,
    "_mod_row": """
        def _mod_row(vecs, row, dtype):
            return vecs[row].to(dtype)
    """,
}.items()}


def _h3_source_matches(fn, name, module):
    return _source_matches(fn, _H3_SOURCE[name], module)


def _fusion_setup(model, device):
    patches = getattr(model, "object_patches", None)
    add = getattr(model, "add_object_patch", None)
    if not isinstance(patches, dict) or not callable(add):
        return None, "fusion=object patch API unavailable"
    if not _installed("triton"):
        return None, "fusion=Triton unavailable"
    try:
        from comfy.ldm.minimax import model as core
    except (ImportError, AttributeError):
        return None, "fusion=H3 API unavailable"
    try:
        root = model.get_model_object("diffusion_model")
    except (AttributeError, KeyError, TypeError):
        return None, "fusion=model unsupported"
    model_type = getattr(core, "MiniMaxH3Model", None)
    block_type = getattr(core, "DiTBlock", None)
    native = getattr(core, "_mod_scale_shift", None)
    if (not isinstance(model_type, type) or not isinstance(root, model_type)
            or not isinstance(block_type, type) or not callable(native)):
        return None, "fusion=model unsupported"
    original = block_type.forward
    gate = getattr(core, "_mod_gate", None)
    if (not callable(gate)
            or not _h3_source_matches(original, "forward", core.__name__)
            or not _h3_source_matches(native, "_mod_scale_shift", core.__name__)
            or not _h3_source_matches(getattr(core, "_mod_row", None), "_mod_row", core.__name__)):
        return None, "fusion=H3 forward changed"
    targets = []
    for i, block in enumerate(getattr(root, "blocks", ())):
        name = f"diffusion_model.blocks.{i}.forward"
        if type(block) is not block_type or name in patches:
            continue
        try:
            current = model.get_model_object(name)
        except (AttributeError, KeyError, TypeError):
            continue
        if getattr(current, "__func__", None) is original and getattr(current, "__self__", None) is block:
            targets.append((name, block))
    if not targets:
        return None, "fusion=no unmodified H3 blocks"
    try:
        kernel = _load_modulation_kernel()
    except Exception as error:
        if not _triton_probe_error(error):
            raise
        log.info("[GPU Optimizer] Triton: %s", error)
        return None, "fusion=Triton unavailable"
    fusion = _H3Fusion(native, kernel, device)
    owner = uuid.uuid4().hex

    @functools.wraps(original)
    def forward(block, *args, **kwargs):
        options = kwargs.get("transformer_options", args[4] if len(args) > 4 else None)
        if not isinstance(options, dict) or options.get(_FUSION_MARK) != owner:
            return original(block, *args, **kwargs)
        return fused_block(block, *args, **kwargs)

    def fused_block(block, x, t_emb, mod_segments, rope_freqs, transformer_options, attention=None):
        attention = block.attn if attention is None else attention
        shift1, scale1, gate1, shift2, scale2, gate2 = block.adaln_proj(t_emb)
        h = fusion(block.norm1(x), shift1, scale1, mod_segments)
        x = gate(x, gate1, attention(h, rope_freqs=rope_freqs,
                                    transformer_options=transformer_options), mod_segments)
        h = fusion(block.norm2(x), shift2, scale2, mod_segments)
        return gate(x, gate2, block.mlp(h), mod_segments)

    setattr(forward, _FUSION_MARK, True)
    for name, block in targets:
        add(name, types.MethodType(forward, block))
    _transformer(model)[_FUSION_MARK] = owner
    return fusion, f"fusion=H3 modulation ({len(targets)} blocks)"


def _attention_setup(model, mode, device):
    if mode == "Preserve":
        return "attention=existing"
    options = _transformer(model)
    if _OVERRIDE in options:
        return "attention=existing model override"
    try:
        from comfy.ldm.modules import attention as core
    except (ImportError, OSError):
        return "attention=API unavailable"
    get = getattr(core, "get_attention_function", None)
    if not callable(get):
        return "attention=API unavailable"
    layer_type = getattr(core, "ComfyAttention", None)
    modules = getattr(model.model, "modules", None)
    if isinstance(layer_type, type) and callable(modules):
        if any(isinstance(m, layer_type) and getattr(m, "function", None) is not None for m in modules()):
            return "attention=existing layer configuration"
    kernels = {name: get(name, None) for name in ("pytorch", "flash", "sage")}
    requested = None if mode == "Adaptive dense" else _KERNELS[mode][0]
    if requested and not callable(kernels[requested]):
        return f"attention={mode} unavailable"
    if requested in ("flash", "sage") and torch.cuda.get_device_capability(device) < (8, 0):
        return f"attention={mode} unavailable on this GPU"
    if not any(callable(fn) for fn in kernels.values()):
        return "attention=no registered kernel"
    options[_OVERRIDE] = _Attention(core, mode, device, kernels)
    return f"attention={mode}"


def _compile_targets(model, mode):
    if mode == "Inductor model":
        return ["diffusion_model"]
    root = model.get_model_object("diffusion_model")
    keys, seen = [], set()
    for name in _BLOCKS:
        group = getattr(root, name, None)
        if not isinstance(group, torch.nn.ModuleList):
            continue
        for index, block in enumerate(group):
            if id(block) not in seen:
                keys.append(f"diffusion_model.{name}.{index}")
                seen.add(id(block))
    return keys


def _compile_setup(model, mode, apply_kind):
    if mode == "Off":
        return "compile=off"
    dynamic = getattr(model, "is_dynamic", None)
    if not callable(dynamic) or dynamic():
        return "compile=skipped; dynamic VRAM retained"
    if model.get_wrappers(apply_kind, _COMPILE) or _COMPILE_OPTIONS in model.model_options:
        return "compile=existing"
    if not callable(getattr(torch, "compile", None)) or not _installed("triton"):
        return "compile=Torch/Triton unavailable"
    try:
        from comfy_api.torch_helpers import set_torch_compile_wrapper
        from torch._inductor import list_options
    except (ImportError, OSError):
        return "compile=API unavailable"
    try:
        if "triton.cudagraphs" not in list_options():
            return "compile=unsupported Inductor options"
        keys = _compile_targets(model, mode)
    except (ImportError, OSError, RuntimeError, TypeError, AttributeError, ValueError) as error:
        log.info("[GPU Optimizer] Compiler discovery: %s", error)
        return "compile=unavailable"
    if not keys:
        return "compile=no recognized blocks"
    try:
        set_torch_compile_wrapper(model=model, backend="inductor", keys=keys, fullgraph=False,
                                  dynamic=None, options={"triton.cudagraphs": False})
        wrappers = model.get_wrappers(apply_kind, _COMPILE)
        if len(wrappers) != 1:
            raise RuntimeError("unexpected compiler wrapper layout")
    except (ImportError, OSError, RuntimeError, TypeError, AttributeError, ValueError) as error:
        model.remove_wrappers_with_key(apply_kind, _COMPILE)
        model.model_options.pop(_COMPILE_OPTIONS, None)
        log.warning("[GPU Optimizer] Compiler setup: %s", error)
        return "compile=setup failed"
    native = wrappers[0]

    def compiled(executor, *args, **kwargs):
        try:
            return native(executor, *args, **kwargs)
        except Exception as error:
            if type(error).__module__.startswith(("torch._dynamo", "torch._inductor", "triton")):
                log.error("[GPU Optimizer] Compiler failed at runtime; set compile_mode=Off: %s", error)
            raise

    model.remove_wrappers_with_key(apply_kind, _COMPILE)
    model.add_wrapper_with_key(apply_kind, _COMPILE, compiled)
    model.model_options[_COMPILE_OWNER] = compiled
    return f"compile={mode}, {len(keys)} target(s)"


def _clear_owned(model, sampler_kind, apply_kind):
    model.remove_wrappers_with_key(sampler_kind, _TAG)
    patches = getattr(model, "object_patches", {})
    for name, value in list(patches.items()):
        if _owned_fusion(value):
            del patches[name]
    options = _transformer(model)
    options.pop(_FUSION_MARK, None)
    if isinstance(options.get(_OVERRIDE), _Attention):
        options.pop(_OVERRIDE)
    owner = model.model_options.pop(_COMPILE_OWNER, None)
    wrappers = model.get_wrappers(apply_kind, _COMPILE)
    if owner is not None and any(wrapper is owner for wrapper in wrappers):
        remaining = [wrapper for wrapper in wrappers if wrapper is not owner]
        model.remove_wrappers_with_key(apply_kind, _COMPILE)
        for wrapper in remaining:
            model.add_wrapper_with_key(apply_kind, _COMPILE, wrapper)
        if not remaining:
            model.model_options.pop(_COMPILE_OPTIONS, None)


class GPUOptimizer:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "mode": (["Optimize", "Monitor"], {"default": "Optimize"}),
            "preview": (list(_PREVIEWS), {"default": "Disabled", "tooltip": "Live preview frequency."}),
        }, "optional": {
            "power_headroom_percent": ("INT", {"default": 0, "min": 0, "max": 10,
                "tooltip": "Extra board power. A hard crash can leave the limit raised."}),
            "precise_timing": ("BOOLEAN", {"default": False,
                "tooltip": "Synchronize GPU work at sampler boundaries."}),
            "attention_backend": (list(_ATTENTION), {"default": "Adaptive dense",
                "tooltip": "Dense kernel benchmark with FP16/BF16 tolerances; Sage quantizes attention."}),
            "compile_mode": (list(_COMPILERS), {"default": "Off",
                "tooltip": "Compile static model patchers with Inductor."}),
            "collect_telemetry": ("BOOLEAN", {"default": False,
                "tooltip": "Collect GPU telemetry in Optimize; always enabled in Monitor."}),
            "power_temperature_limit_c": ("INT", {"default": _POWER_TEMP_LIMIT,
                "min": _MIN_POWER_TEMP_LIMIT, "max": _POWER_TEMP_LIMIT,
                "tooltip": "Restore raised power at this GPU temperature; does not stop sampling."}),
            "dry_run": ("BOOLEAN", {"default": False,
                "tooltip": "Report device and requested settings without patching the model."}),
        }}

    RETURN_TYPES = ("MODEL", "STRING")
    RETURN_NAMES = ("model", "status")
    FUNCTION = "patch"
    CATEGORY = "SOLRICKS/Optimization"
    DESCRIPTION = "Automatic model-specific kernel fusion, GPU kernel selection and sampler monitoring."

    def patch(self, model, mode="Optimize", preview="Disabled",
              power_headroom_percent=0, precise_timing=False,
              attention_backend="Adaptive dense", compile_mode="Off",
              collect_telemetry=False, power_temperature_limit_c=_POWER_TEMP_LIMIT,
              dry_run=False):
        if mode not in ("Optimize", "Monitor") or preview not in _PREVIEWS:
            raise ValueError("Invalid GPU Optimizer mode or preview policy")
        if attention_backend not in _ATTENTION or compile_mode not in _COMPILERS:
            raise ValueError("Invalid GPU Optimizer compute mode")
        if type(power_headroom_percent) is not int or not 0 <= power_headroom_percent <= 10:
            raise ValueError("Invalid GPU Optimizer power settings")
        if (type(power_temperature_limit_c) is not int
                or not _MIN_POWER_TEMP_LIMIT <= power_temperature_limit_c <= _POWER_TEMP_LIMIT):
            raise ValueError("Invalid GPU Optimizer temperature limit")

        if dry_run:
            device = _device(model)
            hardware = _info(device) if device is not None else "no CUDA/HIP device"
            status = (f"Dry run | {hardware} | mode={mode}; attention={attention_backend}; "
                      f"compile={compile_mode}; preview={preview}; multi-GPU={_multi_gpu(model)}; "
                      f"telemetry={mode == 'Monitor' or bool(collect_telemetry)}; "
                      f"requested power={power_headroom_percent}%; temperature={power_temperature_limit_c} C; "
                      "model unchanged; kernels not tested")
            log.info("[GPU Optimizer %s] %s", __version__, status)
            return model, f"GPU Optimizer {__version__} | {status}"

        try:
            from comfy.patcher_extension import WrappersMP
            sampler_kind, apply_kind = WrappersMP.SAMPLER_SAMPLE, WrappersMP.APPLY_MODEL
        except (ImportError, AttributeError):
            return model, "GPU Optimizer: ComfyUI wrapper API unavailable"

        if not all(callable(getattr(model, name, None)) for name in (
                "clone", "get_wrappers", "add_wrapper_with_key", "remove_wrappers_with_key")):
            return model, "GPU Optimizer: unsupported model patcher"

        device = _device(model)
        if device is None or _multi_gpu(model):
            reason = "no CUDA/HIP device" if device is None else "multi-GPU model retained"
            owned = (model.get_wrappers(sampler_kind, _TAG)
                     or isinstance(model.model_options.get("transformer_options", {}).get(_OVERRIDE), _Attention)
                     or _COMPILE_OWNER in model.model_options
                     or any(_owned_fusion(v) for v in getattr(model, "object_patches", {}).values()))
            if owned:
                model = model.clone()
                _clear_owned(model, sampler_kind, apply_kind)
            return model, f"GPU Optimizer: {reason}"

        cloned = model.clone()
        _clear_owned(cloned, sampler_kind, apply_kind)

        cfg = _Settings(mode, preview, mode == "Monitor" or bool(collect_telemetry),
                        power_headroom_percent, power_temperature_limit_c, bool(precise_timing))

        fusion, fusion_status = None, "fusion=off"
        attention_status, compile_status = "attention=existing", "compile=off"

        if _is_hip():
            if mode == "Optimize":
                fusion_status = "fusion=skipped; ROCm"
            attention_status = "attention=existing; ROCm"
            if compile_mode != "Off":
                compile_status = "compile=skipped; ROCm"
            if cfg.telemetry or (mode == "Optimize" and power_headroom_percent):
                log.info("[GPU Optimizer] NVML settings ignored on ROCm")

        elif mode == "Optimize":
            compile_status = _compile_setup(cloned, compile_mode, apply_kind) if compile_mode != "Off" else "compile=off"
            compiled = (_COMPILE_OPTIONS in cloned.model_options
                        or bool(cloned.get_wrappers(apply_kind, _COMPILE)))

            if compiled and attention_backend == "Adaptive dense":
                attention_status = "attention=existing; adaptive probing disabled during compilation"
            else:
                attention_status = _attention_setup(cloned, attention_backend, device)

            if compiled:
                fusion_status = "fusion=skipped; compile active"
            else:
                fusion, fusion_status = _fusion_setup(cloned, device)

        cloned.add_wrapper_with_key(sampler_kind, _TAG, _Sampler(cfg, device, fusion))
        status = f"{mode} | {_info(device)} | {attention_status}; {compile_status}; {fusion_status}"
        log.info("[GPU Optimizer %s] %s", __version__, status)
        return cloned, f"GPU Optimizer {__version__} | {status}"


NODE_CLASS_MAPPINGS = {"GPUOptimizer": GPUOptimizer}
NODE_DISPLAY_NAME_MAPPINGS = {"GPUOptimizer": "GPU Optimizer"}
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
