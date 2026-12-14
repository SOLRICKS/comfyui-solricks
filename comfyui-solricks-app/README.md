# ComfyUI App

A standalone interface for ComfyUI with workflow controls, model selection, batch generation and media libraries.

<details>
<summary>Preview</summary>

![ComfyUI App](assets/comfyui-solricks-app.png)

</details>

## Getting started

Requires Node.js 20+, ComfyUI and the models and custom nodes used by your workflows. No npm dependencies.

1. Start ComfyUI.
2. Open a terminal in the `comfyui-solricks-app` directory.
3. Run `npm start`, or use `start.bat` on Windows / `sh start.sh` on Linux or macOS.
4. Open [http://127.0.0.1:3000](http://127.0.0.1:3000).

ComfyUI defaults to `http://127.0.0.1:8188`. To use another local port in PowerShell:

```powershell
$env:COMFYUI_URL = 'http://127.0.0.1:8189'
$env:PORT = '3001'
npm start
```

On Linux/macOS: `COMFYUI_URL=http://127.0.0.1:8189 PORT=3001 npm start`.

## Workflows

| Family | Modes |
| --- | --- |
| MiniMax H3 | Text to video, image to video, reference to video, motion transfer, upscale |
| LTX-2.5 | Text to video, image to video, first/last frame |
| Z-Image Turbo | Text to image, ControlNet, SOLRICKS Visual AI |
| Krea 2 Turbo | Text to image, image style reference |
| Utilities | Video comparison |

Includes 19 workflows (10 ComfyUI templates and 9 SOLRICKS workflows). ComfyUI, model weights and custom nodes are installed separately.

Other models, including Wan, FLUX and SDXL, can be used with compatible workflow JSON files.

## Import and configure

- Import a workflow or place its JSON in `workflows/`. ComfyUI API-format prompts are also supported.
- Use **Tools → Workflow Manager** to set the name, category, inputs and output nodes. Imported workflows are kept in `studio-data/workflows/`. Keep final output nodes at the top level where possible.
- Select weights under **Models & encoders** and **LoRA & style**. Loader choices come from ComfyUI; an unavailable weight is not replaced automatically.
- **Tools → Models** lists the local model inventory, including models registered through ComfyUI's `extra_model_paths.yaml`.

GUI workflows are compiled through the local ComfyUI frontend. API prompts can use the direct path. Test new workflows in ComfyUI before importing them.

## Production tools

Prompt library, presets, LoRA stacks, batch generation, seed variations, jobs, output gallery, projects/scenes, asset library and GPU monitoring. **TR/EN** switches languages.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `COMFYUI_URL` | `http://127.0.0.1:8188` | Local ComfyUI HTTP address |
| `PORT` | `3000` | App port |
| `STUDIO_HOST` | `127.0.0.1` | Local bind address; private IPv4 for LAN use |
| `STUDIO_BRIDGE_PORT` | Automatic | LAN compiler port |
| `STUDIO_MAX_UPLOAD_BYTES` | `4294967296` | Maximum upload size, in bytes (up to 4 GiB, including multipart overhead) |
| `STUDIO_PROXY_TIMEOUT_MS` | `120000` | Compiler HTTP inactivity and WebSocket handshake timeout |
| `STUDIO_MODELS_DIR` | — | Additional absolute model directories, separated by semicolons |
| `STUDIO_WORKFLOWS_DIR` | — | Additional workflow directories |

Workflow JSON requests have an 18 MiB limit. ComfyUI may impose its own, lower upload limit.

Keep the app on localhost or a trusted private network. Client Mode is a simplified workspace, not user isolation. Do not publish the app or compiler port directly on the internet. Only import workflows and custom nodes you trust.

Windows users can enable shutdown after the queue completes; it is disabled by default and unavailable in LAN mode.

## Local data

Keep `studio-data/`, `output/` and `server/.archive-jobs/` when upgrading or migrating from SOLRICKS Studio. Stop the app before copying these directories. They are excluded from Git.

Gallery deletion removes the archived app copy, not the original ComfyUI output.

## Development

```sh
node scripts/build-preview.mjs
npm test
```

The automated tests exercise workflows, model and seed validation, UI helpers, archive operations and HTTP security. GPU renders and third-party nodes still need testing on the target installation.

`preview.html` is generated from the UI, sample workflow data and embedded modules. It runs offline without ComfyUI. Edit the source in `public/`, then rebuild the preview.

## License

The application is part of the [SOLRICKS MIT-licensed repository](https://github.com/SOLRICKS/comfyui-solricks). ComfyUI templates are from [Comfy-Org/workflow_templates](https://github.com/Comfy-Org/workflow_templates); see the [MIT notice](licenses/COMFY-ORG-WORKFLOW-TEMPLATES.txt). Model weights and external custom nodes have their own licenses.
