# SOLRICKS — ComfyUI Video & Optimization Tools
<p align="center">
  <img src="https://img.shields.io/badge/ComfyUI--Manager-Verified-green?style=flat-square&logo=github" alt="ComfyUI Manager Verified">
  <img src="https://img.shields.io/badge/release-Optimization%20Pack%200.2.5-orange?style=flat-square&logo=github" alt="Optimization Pack 0.2.5">
  <img src="https://img.shields.io/badge/python-3.10%2B-blue?style=flat-square&logo=python" alt="Python 3.10+">
  <a href="https://github.com/SOLRICKS/comfyui-solricks/actions/workflows/regression.yml">
    <img src="https://github.com/SOLRICKS/comfyui-solricks/actions/workflows/regression.yml/badge.svg?branch=main" alt="Regression Tests">
  </a>
  <a href="https://github.com/SOLRICKS/comfyui-solricks/stargazers">
    <img src="https://img.shields.io/github/stars/SOLRICKS/comfyui-solricks?style=flat-square&logo=github&color=24292f&label=stars" alt="GitHub stars">
  </a>
</p>

A collection of ComfyUI nodes for AI video production, post-processing, and performance optimization.

## ComfyUI App

A standalone web interface for local ComfyUI, with workflow discovery, dynamic model and LoRA selection, and batch generation.

![ComfyUI App](comfyui-solricks-app/assets/comfyui-solricks-app.png)

[Download application (ZIP)](https://huggingface.co/SOLRICKS/comfyui-solricks/resolve/main/comfyui-solricks-app/comfyui-solricks-app.zip?download=true) · [Setup](comfyui-solricks-app/)

With ComfyUI running, extract the ZIP and run `npm run dev` from the app folder (Node.js 20+).

---

## Installation

Search for **SOLRICKS** in ComfyUI Manager, or clone this repository into `ComfyUI/custom_nodes/`. For a manual install, install the dependencies in `requirements.txt` using ComfyUI’s Python environment. Restart ComfyUI after installation or updates.

---

## GPU Optimizer

`Load Diffusion Model → LoRA → GPU Optimizer → Sampler`

Model-aware GPU optimization with adaptive computation, Triton kernels, and VRAM-aware memory management.

**Modes:** Fast (default), Optimize, Monitor.\
**Performance:** Up to 32.6% lower sampling wall time in MiniMax H3 warm-run testing.\
**Version:** v0.6.0

Supports NVIDIA CUDA and limited AMD ROCm functionality. Performance and output quality may vary by hardware, workload, and optimization mode.

---

## GB10-Attn

![NVIDIA GB10](https://img.shields.io/badge/NVIDIA_GB10-SM121-76B900)
![Status](https://img.shields.io/badge/Status-Beta-blue)

`Load Diffusion Model → GB10-Attn → LoRA / Sampler`

Use ComfyUI’s native Sol-Attn backend on compatible NVIDIA GB10 systems. Start with **Balanced** and `strict` disabled. Check `status` to confirm activation. Unsupported setups pass the original model through when `strict` is disabled.

Use one attention replacement per model. GB10 performance and visual quality benchmarks are pending.

---

## MiniMax H3 Upscaler

Latent-space video upscaling with H3 LoRA refinement, temporal chunking, spatial tiling, and audio support.

<table>
  <thead>
    <tr><th>Before — 1376×768</th><th>After — 1952×1088</th></tr>
  </thead>
  <tbody>
    <tr>
      <td width="50%"><video controls playsinline preload="metadata" width="100%" src="https://github.com/user-attachments/assets/5177d194-77af-4bbd-99d4-5f116a9997e7"></video></td>
      <td width="50%"><video controls playsinline preload="metadata" width="100%" src="https://github.com/user-attachments/assets/2f3b9e7f-cfec-4792-b04e-f4725c955e39"></video></td>
    </tr>
    <tr>
      <td align="center"><a href="https://huggingface.co/SOLRICKS/MiniMax-H3-Upscaler/resolve/main/Minimax_H3_I2V.mp4">Original video</a></td>
      <td align="center"><a href="https://huggingface.co/SOLRICKS/MiniMax-H3-Upscaler/resolve/main/Minimax_H3_I2V_Upscaler.mp4">Upscaled video</a></td>
    </tr>
  </tbody>
</table>

*243 frames · 24 FPS*

[Example workflow](workflows/MiniMax_H3_Upscaler.json) · [Models & Downloads](https://huggingface.co/SOLRICKS/MiniMax-H3-Upscaler)

<details>
<summary>Setup and model requirements</summary>

| Model | Directory |
|---|---|
| [INT8 Refiner LoRA](https://huggingface.co/SOLRICKS/MiniMax-H3-Upscaler/resolve/main/h3_upscale_refiner_int8.safetensors?download=true) | `models/loras/` |
| [FP16 Latent Upscaler](https://huggingface.co/SOLRICKS/MiniMax-H3-Upscaler/resolve/main/minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors?download=true) | `models/latent_upscale_models/` |

Requires a current ComfyUI build with H3 latent upscaling support, a compatible H3 FL2VA base model, and video VAE.

- Connect `model`, `vae`, and `images`; match `fps` to the source video.
- Set the target resolution at or above the source resolution.
- Use temporal chunking and spatial tiling to reduce peak VRAM usage. Video batches still require system RAM.
- Connect `audio` for passthrough and `audio_vae` for refinement conditioning.
- The example workflow uses VideoHelperSuite for MP4 export.

</details>

---

## Video Anti-Aliasing (TAA + DLAA)

Temporal and spatial anti-aliasing to reduce flicker, shimmer, and jagged edges at the original resolution.

**Modes:** Auto (recommended), Performance, Balanced, High Detail.

<p align="center">
  <strong>Before / After</strong>
</p>

https://github.com/user-attachments/assets/9772e56f-6c9f-4dc0-a8c9-03701fb25102

<details>
<summary>Models and controls</summary>

Included models: `DLAANet.safetensors` and `DLAATexture.safetensors` in `nodes/taa_dlaa/`.

| Control | Effect |
|---|---|
| `dlaa_intensity` | Anti-aliasing strength (0 disables processing) |
| `texture_intensity` | Texture refinement (0 disables refinement) |
| `motion_stability` | Temporal stability |

For consecutive video chunks, connect `state` to `previous_state` while maintaining the same resolution and settings. Leave `previous_state` empty for the first chunk.

</details>

> Independent PyTorch implementation. No NVIDIA proprietary DLAA or DLSS SDK dependencies.

---

## TrueHDR

GPU-accelerated HDR10 video enhancement.

Adaptive contrast, detail enhancement, temporal stabilization and hybrid memory management.

Supports SDR and HDR10 export (BT.2020, ST.2084 PQ, HEVC Main 10, MaxCLL and MaxFALL).

https://github.com/user-attachments/assets/5852ae0f-64df-43cb-82b7-2277df85f563

*SDR preview of TrueHDR enhancement.*

---

## Video Text Tracking

Reference-guided restoration of text, logos, and product labels in AI-generated videos.
Adaptive surface tracking, print reconstruction, and occlusion protection.

![Video Text Lock — Surface Tracking](assets/video-text-lock-tracking.gif)

---

## Shot Repair

`VAE Decode → Shot Repair → Video Combine`

Automatic detection and repair of facial identity drift in AI-generated videos.

- **Auto Repair** — Optical flow repair of confirmed 1–4 frame defects.
- **Scan** — Identity analysis without modifying frames.

YuNet and SFace models are downloaded automatically on first use.

---

## Safety Checker

`Text / Prompt → Safety Checker → CLIP Text Encode`

Checks prompts against rules in 15 languages and stops restricted prompts before generation. It runs on the CPU and covers prompt text only.

---

## License

SOLRICKS node code is licensed under the [MIT License](LICENSE). Separately downloaded model weights keep their own licenses. The H3 refiner follows the [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/6818f6c32d12b210915e44ad56a4228c2608f160/LICENSE).
