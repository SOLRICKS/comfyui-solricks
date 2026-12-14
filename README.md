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

[Download application (ZIP)](https://github.com/SOLRICKS/comfyui-solricks/releases/download/app-v2.1.5/comfyui-solricks-app.zip) · [Setup](comfyui-solricks-app/)

With ComfyUI running, extract the ZIP and run `npm run dev` from the app folder (Node.js 20+).

## Installation

Search for **SOLRICKS** in ComfyUI Manager, or clone this repository into `ComfyUI/custom_nodes/`. For a manual install, install the dependencies in `requirements.txt` using ComfyUI’s Python environment. Restart ComfyUI after installation or updates.

## Featured Nodes

<table width="100%">
  <tr>
    <th width="190">Node</th>
    <th width="820">Description</th>
  </tr>
  <tr>
    <td>GPU Optimizer</td>
    <td>Model-aware inference optimization and VRAM management.</td>
  </tr>
  <tr>
    <td>GB10-Attn (Beta)</td>
    <td>Native Sol-Attn integration for compatible NVIDIA GB10 systems.</td>
  </tr>
  <tr>
    <td>MiniMax H3 Upscaler</td>
    <td>Latent-space video upscaling with H3 LoRA refinement.</td>
  </tr>
  <tr>
    <td>Video Cinematic FX</td>
    <td>Cinematic color, glow, grain, contrast, and vignette controls.</td>
  </tr>
  <tr>
    <td>TrueHDR</td>
    <td>GPU-accelerated SDR and HDR10 video enhancement.</td>
  </tr>
  <tr>
    <td>Safety Checker</td>
    <td>CPU-based multilingual prompt filtering.</td>
  </tr>
</table>

## Documentation & Examples

[Node documentation & comparisons](https://github.com/SOLRICKS/comfyui-solricks/blob/app-v2.1.5/README.md#gpu-optimizer) · [Example workflows](workflows/) · [Releases](https://github.com/SOLRICKS/comfyui-solricks/releases)

## License

SOLRICKS node code is licensed under the [MIT License](LICENSE). Separately downloaded model weights keep their own licenses. The H3 refiner follows the [MiniMax H3 Community License](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/6818f6c32d12b210915e44ad56a4228c2608f160/LICENSE).
