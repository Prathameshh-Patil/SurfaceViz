# SurfaceViz: see a new floor in a room photo

**[▶ Try the live demo](https://huggingface.co/spaces/pri-shh/SurfaceViz)**. It runs entirely in your browser, and your photo is never uploaded.

SurfaceViz takes a room photo and a product swatch (an oak plank, a tile, a marble slab) and shows
the room with that floor installed. The real product is placed with geometry, so its colour and
pattern stay faithful. The room's own lighting is carried over, and furniture stays in front. An
optional diffusion pass in ComfyUI makes the result look more photographic.

![Live demo running in the browser](docs/web_demo.jpg)

## Highlights

- **Two models, each for what it's good at.** COCO-trained YOLOv8 has no "floor" class, so
  **SegFormer (ADE20K)** segments the floor and **YOLOv8-seg** finds the furniture to keep in front.
  Class ids are read from the model configs, never hard-coded.
- **Geometry first, generation second.** A homography estimated from the floor mask tiles the
  *actual* swatch in perspective (2× supersampled), and a LAB lightness map transfers the room's
  shadows and sunlight. Colour drift of the product: **ΔE00 0.29** (≈2 is just noticeable).
- **ComfyUI driven headless from Python.** REST upload, `/prompt` queue, WebSocket completion,
  `/history` and `/view`, with retry/backoff and nodes found by title. The workflow (SD 1.5
  inpainting + depth ControlNet, denoise 0.35) includes a **custom ComfyUI node** I wrote.
- **Serverless live demo.** Both models are exported to ONNX (SegFormer's per-pixel labels are
  identical to PyTorch on the test photos) and the fast pipeline is ported to JavaScript on ONNX
  Runtime Web. End to end it matches the Python output with **floor-mask IoU 0.90–0.999**,
  measured, not assumed ([docs/WEB_DEMO.md](docs/WEB_DEMO.md)).
- **Honest about model failures.** ADE20K models label countertops as "floor" with high confidence,
  so a threshold can't catch it. The demo lets the user click the surface to replace instead
  ([details](docs/WEB_DEMO.md)).
- **Measured and tested.** Per-stage timings, CIEDE2000 colour fidelity, and 23 pytest tests,
  including a mocked ComfyUI HTTP + WebSocket server.

## How it works

```mermaid
flowchart LR
    A[Room photo] --> S1[SegFormer-b0 ADE20K<br/>floor pixels]
    A --> S2[YOLOv8n-seg<br/>furniture masks]
    S1 --> M[mask clean-up]
    S2 -->|subtract| M
    M --> G[homography +<br/>perspective tiling]
    W[Swatch] --> G
    G --> B[lighting transfer<br/>LAB L + feathered blend]
    B --> F[fast result]
    F -->|optional| C[ComfyUI headless:<br/>SD1.5 inpaint + depth ControlNet<br/>denoise 0.35]
    C --> H[harmonised result]
```

| Mode | What happens | Runs on | Measured time |
|---|---|---|---|
| `fast` | segment → place the real swatch → relight → composite | CPU / Apple GPU / **browser** | 0.27 s (Python, Apple M5) · 2–5 s (browser, WASM) |
| `harmonise` | `fast` + low-denoise inpaint inside the floor mask (ComfyUI, depth ControlNet) | GPU + ComfyUI | 35–40 s (Apple M5, idle machine) |
| `generative` | text-prompted inpaint of the floor, no swatch | GPU + ComfyUI | ~43 s (Apple M5) |

Measured on 5 rooms × 4 swatches ([outputs/eval.md](outputs/eval.md)). Product colour drift
(CIEDE2000 with lightness fixed): **0.29** for fast and **1.15** for harmonise.

![ComfyUI workflow](docs/comfyui_workflow.png)

## Run it locally

Python 3.12 (tested on macOS / Apple M5).

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
python scripts/make_swatches.py          # 4 tileable sample swatches
python app.py                            # Gradio UI on http://127.0.0.1:7860
```

The first run downloads SegFormer-b0 (~15 MB) and YOLOv8n-seg (~7 MB). After that the app works
offline (verified with all outbound network blocked).

```bash
python -m surfaceviz.cli --room samples/rooms/empty_cord.jpg \
    --swatch samples/swatches/oak_planks.png --mode fast --rotation 90
```

<details>
<summary><b>ComfyUI setup for harmonise / generative (~2.9 GB of models)</b></summary>

ComfyUI gets its own venv so its dependencies can't clash with the app's.
```bash
git clone https://github.com/comfyanonymous/ComfyUI.git
cd ComfyUI && uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
git clone https://github.com/Fannovel16/comfyui_controlnet_aux custom_nodes/comfyui_controlnet_aux
uv pip install -r custom_nodes/comfyui_controlnet_aux/requirements.txt
ln -s ../../custom_nodes/msi_nodes custom_nodes/msi_nodes        # the custom node from this repo
# models:
#  models/checkpoints/sd-v1-5-inpainting.fp16.safetensors   (HF genai-archive/stable-diffusion-v1-5-inpainting)
#  models/controlnet/control_v11f1p_sd15_depth_fp16.safetensors (HF comfyanonymous/ControlNet-v1-1_fp16_safetensors)
# that mirror's tensor names carry a bogus "state_dict." prefix; fix once with:
python ../scripts/fix_checkpoint_keys.py models/checkpoints/sd-v1-5-inpainting.fp16.safetensors /tmp/fixed.safetensors \
  && mv /tmp/fixed.safetensors models/checkpoints/sd-v1-5-inpainting.fp16.safetensors
cd .. && scripts/start_comfyui.sh        # 127.0.0.1:8188; extra flags via COMFY_ARGS="--highvram"
```
Depth Anything V2-Small (Apache-2.0) downloads on the first harmonise run. To view the graph, open
http://127.0.0.1:8188 → Workflows → `surfaceviz_harmonise_ui.json`.
</details>

## Project layout

| Path | What |
|---|---|
| `surfaceviz/` | `segment.py`, `geometry.py`, `blend.py`, `comfy_client.py`, `pipeline.py`, `cli.py` |
| `app.py` | Gradio UI |
| `workflows/` | ComfyUI workflow in API format (what the client sends) and UI format (for the canvas) |
| `custom_nodes/msi_nodes/` | "Grow & Feather Mask" custom ComfyUI node |
| `deploy_assets/web/` | browser port (`surfaceviz.js`), ONNX models, ONNX Runtime Web |
| `scripts/` | swatch generator, demo builder, evaluation, ONNX export, site builder, workflow converter |
| `tests/` | pytest suite; `tests/web/webcheck.html` compares the browser port with Python |
| `docs/` | [TECHNICAL.md](docs/TECHNICAL.md) (design, trade-offs, concepts, limitations) and [WEB_DEMO.md](docs/WEB_DEMO.md) |

| Command | Output |
|---|---|
| `pytest` | 23 tests, no models or GPU needed |
| `python scripts/evaluate.py` | timings + CIEDE2000 + coverage → `outputs/eval.md` |
| `python scripts/build_demo.py [--mode harmonise]` | before/after for every room × swatch → `outputs/demo/` |
| `python scripts/export_onnx.py` | ONNX models for the browser, checked against PyTorch |
| `python scripts/make_static_showcase.py` | static site (live demo + gallery) → `deploy/hf_static/` |

## Limitations

- One flat floor plane, so patterns don't follow the walls in corner shots.
- Thin objects such as cables get covered. Glossy floors are sometimes missed.
- Tile size is in pixels, not centimetres.
- Countertops are often labelled "floor" by the ADE20K model. The live demo's *Pick surface* works around it, and the Python countertop mode is experimental.
- **Licences:** the SegFormer weights are NVIDIA's non-commercial licence, and YOLOv8 is AGPL-3.0.
  Both need replacing or licensing before any commercial use. The diffusion side (SD 1.5
  OpenRAIL-M, ControlNet, Depth Anything V2-Small Apache-2.0) was chosen to be commercial-friendly.

More detail: [docs/TECHNICAL.md](docs/TECHNICAL.md) §7.

Sample photos are from Wikimedia Commons (CC BY / CC BY-SA), see [samples/rooms/CREDITS.md](samples/rooms/CREDITS.md).
Swatches are generated procedurally.
