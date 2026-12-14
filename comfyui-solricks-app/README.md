# ComfyUI App

An optional standalone web interface for ComfyUI, with dynamic workflow controls, model selection, batch generation and media organization.

<details>
<summary>Preview</summary>

![ComfyUI App](assets/comfyui-solricks-app.png)

</details>

## Quick start

**Requirements:** Node.js 20 or newer, a working ComfyUI installation, and the nodes and model weights required by the workflows you use. The app has no npm package dependencies.

1. Start ComfyUI normally, then extract the `comfyui-solricks-app` folder anywhere.
2. Open a terminal in the application folder.
3. Run `npm run dev` (or use `start.bat` on Windows / `sh start.sh` on Linux/macOS).
4. Open [http://127.0.0.1:3000](http://127.0.0.1:3000) if the browser does not open automatically.

The default ComfyUI connection is `http://127.0.0.1:8188`. No machine-specific model paths, external accounts, or API keys are required.

For an alternative local ComfyUI port, use PowerShell:

```powershell
$env:COMFYUI_URL = 'http://127.0.0.1:8189'
$env:PORT = '3001'
npm run dev
```

On Linux/macOS: `COMFYUI_URL=http://127.0.0.1:8189 PORT=3001 npm run dev`.

## Included workflows

| Family | Included generation modes |
| --- | --- |
| MiniMax H3 | Text to video, image to video, reference to video, motion transfer and upscale |
| LTX-2.5 | Text to video, image to video, first/last frame |
| Z-Image Turbo | Text to image, ControlNet-guided image generation and SOLRICKS Visual AI |
| Krea 2 Turbo | Text to image and image style reference |
| Utilities | Video comparison |

19 example workflows are included: 10 native ComfyUI templates and 9 original SOLRICKS workflows. Start with the native templates where suitable. Some original workflows require additional custom nodes, LoRAs, or model variants. Model weights and ComfyUI itself are not bundled.

All other families (for example Wan, FLUX, SDXL, Hunyuan, Cosmos and custom models) can be added through compatible workflow JSON files, not through a universal graph. A model file on disk does not by itself provide a compatible workflow or add a generation mode.

## Model discovery and workflow import

- Loaders obtain available choices from the running ComfyUI's node definitions. Diffusion models, checkpoints, text/vision encoders, VAEs, LoRAs, ControlNet and other recognized weight inputs are exposed according to the workflow.
- Exact filenames are retained; a unique matching filename in a subfolder can be resolved automatically. Missing or ambiguous weights are not silently replaced.
- Open **Models & encoders** and **LoRA & style** to select installed weights. Open **Tools → Models** for the local model inventory.
- Use **Import workflow**, or copy trusted ComfyUI workflow JSONs into `workflows/`. The app discovers them automatically and groups them by model family and inferred task. Exported API/prompt JSON is also accepted. Imported workflows are stored separately under `studio-data/workflows/`.
- In **Tools → Workflow Manager**, adjust the name, category, exposed input roles and final output nodes when automatic discovery is incomplete. Keep output nodes at the top level where possible. For advanced subgraphs and custom widgets, expose the necessary controls in ComfyUI itself.
- The app does not download or install model weights or custom nodes. Install those through your usual ComfyUI workflow and reconnect.

ComfyUI serves the authoritative loader choices for custom model directories, including paths configured by `extra_model_paths.yaml`. The optional `STUDIO_MODELS_DIR` environment variable (semicolon-separated absolute directories) adds local file metadata and cover discovery. `STUDIO_WORKFLOWS_DIR` can similarly include extra workflow directories.

## Production tools

The interface includes a prompt library, reusable presets, LoRA browser and stack controls, batch generation, seed variations, jobs, gallery, projects/scenes, model inventory and local GPU monitoring. **TR/EN** switches the UI language. Hardware monitoring depends on the backend and platform.

The local workflow compiler forwards GUI workflow graphs through ComfyUI's own frontend; exported API prompts can use the direct path. Different ComfyUI versions, third-party nodes and model architectures are not interchangeable. Confirm a workflow renders correctly in ComfyUI before relying on it in this app.

## Local operation

The app binds to loopback by default. Keep it private; do not expose it to the internet. The inherited optional LAN and client-mode controls are intended for trusted local use, not multi-tenant hosting or a production security boundary. Import only trusted workflows and custom nodes. On Windows the app offers an optional, explicitly armed shutdown-after-queue action; it is off by default.

Local settings, imported workflows and outputs are excluded from Git. To migrate from SOLRICKS Studio, stop the old app and copy its `studio-data`, `output` and `server/.archive-jobs` directories to the same relative paths if you need them. Never include your private data in a public commit.

## Validation

```sh
npm test
```

The included tests cover workflow discovery and preparation, model input mapping, exact model validation, mode detection, API prompt import and source graph immutability. The offline demo is generated with `node scripts/build-preview.mjs`. It uses the actual UI with sample loader choices, blocks rendering and local file operations, and makes no external requests.

GPU generation and all custom-node combinations have not been validated end-to-end for this package. Test your own workflows and model versions before publishing the app as stable.

## Attribution

SOLRICKS application code is intended to be distributed within the parent [comfyui-solricks MIT-licensed repository](https://github.com/SOLRICKS/comfyui-solricks). The native workflow templates are from [Comfy-Org/workflow_templates](https://github.com/Comfy-Org/workflow_templates) under the included [MIT notice](licenses/COMFY-ORG-WORKFLOW-TEMPLATES.txt). Model weights and external custom nodes retain their own licenses; follow their respective terms.
