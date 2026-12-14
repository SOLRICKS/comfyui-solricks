# SPDX-License-Identifier: MIT
# Copyright (c) 2026 SOLRICKS
"""Run native H3 upscaling across token budgets in a separate ComfyUI process.

The first successful trial is the comparison reference, not ground truth.
Allocator VRAM peaks exclude memory outside PyTorch. Metric work is CPU-only.
"""
import argparse
import gc
import importlib.util
import json
import logging
import math
from pathlib import Path
import re
import sys
import types
import time

import numpy as np
import torch
import torch.nn.functional as F


DEFAULT_BUDGETS = (65536, 49152, 32768, 16384, 8192, 4096)


def _rgb_frame(frame):
    return frame.detach().to(device="cpu", dtype=torch.float32).numpy()


def _ssim_rgb(left, right):
    """Mean RGB SSIM, Gaussian 11x11/sigma 1.5, valid pixels, data range 1."""
    import cv2

    def blur(x):
        return cv2.GaussianBlur(x, (11, 11), 1.5)[5:-5, 5:-5]

    mu_x, mu_y = blur(left), blur(right)
    var_x = np.maximum(blur(left * left) - mu_x * mu_x, 0)
    var_y = np.maximum(blur(right * right) - mu_y * mu_y, 0)
    cov = blur(left * right) - mu_x * mu_y
    value = ((2 * mu_x * mu_y + 0.01 ** 2) * (2 * cov + 0.03 ** 2)
             / ((mu_x ** 2 + mu_y ** 2 + 0.01 ** 2)
                * (var_x + var_y + 0.03 ** 2)))
    return float(np.mean(value, dtype=np.float64))


def _lpips_input(frame, max_side):
    x = torch.from_numpy(np.ascontiguousarray(frame)).permute(2, 0, 1).unsqueeze(0)
    h, w = x.shape[-2:]
    scale = min(1.0, max_side / max(h, w)) if max_side else 1.0
    size = (max(32, round(h * scale)), max(32, round(w * scale)))
    if size != (h, w):
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=False, antialias=True)
    return x.clamp(0, 1).mul(2).sub(1)


@torch.inference_mode()
def compare_frames(reference, candidate, perceptual=None, lpips_max_side=512):
    """Aligned RGB comparison and error of consecutive-frame differences."""
    if reference.shape != candidate.shape or reference.ndim != 4 or reference.shape[-1] != 3:
        raise ValueError("Compare equal [frames,height,width,3] RGB batches.")
    n, h, w, _ = reference.shape
    if n < 1 or min(h, w) < 11:
        raise ValueError("Metrics require non-empty frames at least 11x11.")
    squared, ssim, lpips_sum, temporal = 0.0, 0.0, 0.0, 0.0
    previous_error = None
    for a, b in zip(reference, candidate):
        a, b = _rgb_frame(a), _rgb_frame(b)
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise ValueError("Non-finite RGB values in benchmark output.")
        error = b - a
        squared += float(np.sum(error * error, dtype=np.float64))
        ssim += _ssim_rgb(a, b)
        if previous_error is not None:
            temporal += float(np.mean(np.abs(error - previous_error), dtype=np.float64))
        previous_error = error
        if perceptual is not None:
            lpips_sum += float(perceptual(_lpips_input(a, lpips_max_side),
                                          _lpips_input(b, lpips_max_side)).mean())
    mse = squared / (n * h * w * 3)
    return {
        "rgb_mse": mse,
        "rgb_psnr_db": -10 * math.log10(mse) if mse else None,
        "identical": mse == 0,
        "rgb_ssim": ssim / n,
        "lpips_alex": lpips_sum / n if perceptual is not None else None,
        "temporal_delta_mae": temporal / (n - 1) if n > 1 else None,
    }


class TrialLog(logging.Handler):
    """Record actual refinement retries rather than assuming budget == requested."""
    def __init__(self):
        super().__init__(logging.INFO)
        self.events = []
        self.budgets = []
        self.decode_windows = []

    def emit(self, record):
        message = record.getMessage()
        self.events.append(message)
        match = re.search(r"(?:Refinement token budget: |retrying with token budget )(\d+)", message)
        if match:
            self.budgets.append(int(match.group(1)))
        match = re.search(r"retrying VAE decode with (\d+)-token windows", message)
        if match:
            self.decode_windows.append(int(match.group(1)))


def _read_video(path, limit):
    import cv2
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frames = []
        while not limit or len(frames) < limit:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(torch.from_numpy(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).float().div_(255))
        if not frames:
            raise ValueError("No decoded video frames.")
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Video FPS unavailable; export a constant-FPS video.")
        return torch.stack(frames), fps
    finally:
        cap.release()


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comfy-dir", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--model", required=True, help="Installed H3 FL2VA diffusion-model filename")
    parser.add_argument("--vae", required=True, help="Installed H3 video VAE filename")
    parser.add_argument("--upscale-model", default="minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors")
    parser.add_argument("--lora", default="h3_upscale_refiner_bf16.safetensors")
    parser.add_argument("--megapixels", type=float, default=2.0)
    parser.add_argument("--frames", type=int, default=120, help="Frame limit; 0 reads the whole video")
    parser.add_argument("--budgets", nargs="+", type=int, default=list(DEFAULT_BUDGETS), help="0 = adaptive")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--text-encoder", help="Optional installed H3 text encoder")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--weight-dtype", default="default", choices=("default", "fp8_e4m3fn", "fp8_e4m3fn_fast", "fp8_e5m2"))
    parser.add_argument("--no-source-detail", action="store_true")
    parser.add_argument("--skip-lpips", action="store_true", help="Disable optional LPIPS dependency")
    parser.add_argument("--lpips-max-side", type=int, default=512, help="0 = full resolution")
    parser.add_argument("--extra-model-paths", type=Path, action="append", default=[])
    parser.add_argument("--comfy-arg", action="append", default=[], help="Pass e.g. --comfy-arg=--normalvram")
    parser.add_argument("--output", type=Path, default=Path("h3_benchmark.json"))
    args = parser.parse_args(argv)
    if (args.frames < 0 or args.repeats < 1 or (args.lpips_max_side != 0 and args.lpips_max_side < 32) or
            any(b != 0 and b < 4096 for b in args.budgets) or
            not math.isfinite(args.megapixels) or args.megapixels <= 0):
        parser.error("Require nonnegative frame limit, LPIPS max side 0 or >=32, positive repeats/megapixels, budgets 0 or >=4096.")
    if args.prompt and not args.text_encoder:
        parser.error("--prompt requires --text-encoder.")
    return args


def _initialize_comfy(args):
    comfy_dir = args.comfy_dir.resolve()
    if not (comfy_dir / "nodes.py").is_file():
        raise ValueError("--comfy-dir must be the ComfyUI root containing nodes.py.")
    sys.path.insert(0, str(comfy_dir))
    # ComfyUI parses its own flags during import, not this script's arguments.
    sys.argv[:] = [sys.argv[0], *args.comfy_arg]
    import comfy.options
    comfy.options.enable_args_parsing()
    import comfy.model_management as mm
    import nodes
    from utils.extra_config import load_extra_path_config
    config = comfy_dir / "extra_model_paths.yaml"
    if config.is_file():
        load_extra_path_config(str(config))
    for path in args.extra_model_paths:
        load_extra_path_config(str(path.resolve()))
    # Load this specific node without shadowing ComfyUI's utils namespace
    # with the custom-node package's utils.py.
    node_dir = Path(__file__).resolve().parents[2] / "nodes"
    package = types.ModuleType("solricks_h3_benchmark_node")
    package.__path__ = [str(node_dir)]
    sys.modules[package.__name__] = package
    spec = importlib.util.spec_from_file_location(
        f"{package.__name__}.MiniMaxH3Upscaler", node_dir / "MiniMaxH3Upscaler.py"
    )
    h3 = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = h3
    spec.loader.exec_module(h3)
    return mm, nodes, h3


def _is_trial_oom(h3, error):
    seen = set()
    while error is not None and id(error) not in seen:
        if h3._out_of_memory(error):
            return True
        seen.add(id(error))
        error = error.__cause__
    return False


def _measure_trial(args, h3, mm, device, model, vae, images, fps, conditioning, budget):
    # Each trial begins with ComfyUI's model cache unloaded; OS/disk caches
    # may remain warm. Model file deserialization and metrics are not timed.
    mm.unload_all_models()
    gc.collect()
    mm.soft_empty_cache()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    free_before, total = torch.cuda.mem_get_info(device)
    trace = TrialLog()
    level = h3.log.level
    h3.log.setLevel(logging.INFO)
    h3.log.addHandler(trace)
    started = time.perf_counter()
    try:
        node = h3.SolricksMiniMaxH3Upscaler()
        with torch.inference_mode():
            frames, _ = node._execute(
                model, vae, images, args.upscale_model, args.megapixels,
                h3._LORA_STRENGTH, args.lora, budget, h3._SAMPLER,
                redraw_seed=h3._SEED, attention=h3._ATTENTION,
                chunk_join=h3._CHUNK_JOIN, chunking=True, tiling=True,
                redraw_start=h3._REDRAW_START, redraw_steps=str(h3._REDRAW_STEPS),
                conditioning=conditioning, fps=fps, preserve_source_detail=not args.no_source_detail,
                enable_refinement=h3._ENABLE_REFINEMENT)
        torch.cuda.synchronize(device)
        status = {"status": "ok"}
    except Exception as error:
        if not _is_trial_oom(h3, error):
            raise
        status = {"status": "oom", "error": str(error)}
        h3._discard_failed_frames(error)
        frames = None
    finally:
        h3.log.removeHandler(trace)
        h3.log.setLevel(level)
    elapsed = time.perf_counter() - started
    free_after, _ = torch.cuda.mem_get_info(device)
    row = {**status, "requested_budget": budget, "attempted_budgets": trace.budgets,
           "effective_budget": trace.budgets[-1] if trace.budgets else None,
           "decode_retry_windows": trace.decode_windows,
           "seconds": elapsed, "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
           "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
           "device_free_before_bytes": free_before, "device_free_after_bytes": free_after,
           "device_total_bytes": total, "events": trace.events}
    if frames is not None:
        row.update(output_shape=list(frames.shape), frames_per_second=len(frames) / elapsed)
    return row, frames


def main(argv=None):
    args = _parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("A CUDA-capable PyTorch/ComfyUI environment is required for this GPU benchmark.")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    # Load optional metric before costly inference. LPIPS stays on CPU.
    perceptual = None
    if not args.skip_lpips:
        try:
            import lpips
        except ImportError as error:
            raise SystemExit("Install lpips in the ComfyUI Python environment or use --skip-lpips.") from error
        perceptual = lpips.LPIPS(net="alex").cpu().eval()
    images, fps = _read_video(args.video, args.frames)
    mm, nodes, h3 = _initialize_comfy(args)
    device = mm.get_torch_device()
    if device.type != "cuda":
        raise SystemExit("ComfyUI selected a non-CUDA device.")
    canvas, target = h3._canvas(images.shape[2], images.shape[1], args.megapixels)
    if not args.no_source_detail and target == (images.shape[2], images.shape[1]):
        raise SystemExit("Target matches input; source-detail protection would bypass H3. Increase megapixels.")
    model = nodes.UNETLoader().load_unet(args.model, args.weight_dtype)[0]
    vae = nodes.VAELoader().load_vae(args.vae)[0]
    conditioning = None
    if args.text_encoder:
        clip = nodes.CLIPLoader().load_clip(args.text_encoder, "minimax")[0]
        conditioning = nodes.CLIPTextEncode().encode(clip, args.prompt)[0]
        del clip
    report = {"device": torch.cuda.get_device_name(device), "torch": str(torch.__version__),
              "cuda": torch.version.cuda, "h3_node_version": h3.__version__,
              "model": args.model, "vae": args.vae, "lora": args.lora,
              "upscale_model": args.upscale_model, "weight_dtype": args.weight_dtype,
              "video": str(args.video), "fps": fps, "source_shape": list(images.shape),
              "target_width_height": list(target), "megapixels": args.megapixels,
              "seed": h3._SEED, "sigmas": h3._refine_schedule(h3._REDRAW_START, h3._REDRAW_STEPS).tolist(),
              "lora_strength": h3._LORA_STRENGTH, "sampler": h3._SAMPLER,
              "preserve_source_detail": not args.no_source_detail,
              "text_encoder": args.text_encoder, "prompt": args.prompt,
              "comfy_args": args.comfy_arg, "lpips_max_side": args.lpips_max_side if perceptual is not None else None,
              "lpips_enabled": perceptual is not None,
              "notes": ["Native ComfyUI path; no external custom nodes loaded; silent audio conditioning.",
                        "First successful trial is reference, not ground truth; retries may reduce budgets.",
                        "Peak allocated/reserved are PyTorch CUDA allocator stats, not total device/system memory.",
                        "Reference RGB batch retained in CPU RAM; decode and refinement windows may change output."],
              "reference_trial": None, "trials": []}
    reference = None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for budget in args.budgets:
        for repeat in range(1, args.repeats + 1):
            row, frames = _measure_trial(args, h3, mm, device, model, vae, images, fps, conditioning, budget)
            row["repeat"] = repeat
            if frames is not None:
                if reference is None:
                    reference = frames
                    report["reference_trial"] = len(report["trials"])
                row["metrics_vs_reference"] = compare_frames(reference, frames, perceptual, args.lpips_max_side)
                del frames
            report["trials"].append(row)
            args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            logging.info("Budget %d, repeat %d: %s in %.2fs; report %s", budget, repeat, row["status"], row["seconds"], args.output)
    if reference is None:
        raise SystemExit("All benchmark trials failed; see report.")


if __name__ == "__main__":
    main()
