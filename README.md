# SurfaceViz: room floor visualiser

Upload a room photo and a product swatch, and see the room with that floor.

**Live gallery:** https://huggingface.co/spaces/pri-shh/SurfaceViz: interactive before/after of
40 real renders (5 rooms × 4 swatches × fast/harmonise). It's a static page with precomputed outputs,
because Hugging Face now requires a paid plan to host Gradio apps. The live app runs locally (`python app.py`).
Detailed explanation: [`docs/EXPLANATION.md`](docs/EXPLANATION.md).

![before/after](outputs/demo/kitchen_wood__floor__oak_planks__fast_compare.jpg)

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

| Mode | What happens | Needs | Measured time (Apple M5, MPS) |
|---|---|---|---|
| `fast` | segment → geometric placement of the real swatch → relight → composite | CPU or MPS | 0.27 s median (warm) |
| `harmonise` | `fast` + low-denoise inpaint inside the floor mask in ComfyUI, depth ControlNet | ComfyUI running | 35–40 s warm when alone; 68 s median in a batch while sharing memory |
| `generative` | text-prompted inpaint of the floor (no swatch) | ComfyUI running | ~43 s |

Measured results ([`outputs/eval.md`](outputs/eval.md), 20 renders): product colour drift
(CIEDE2000, lightness fixed) **0.29** for fast and **1.15** for harmonise (≈2 is just noticeable).
Fast mode verified offline with all outbound network blocked.

## Setup

Tested on macOS 26 / Apple M5 / Python 3.12. (macOS's default `python3` 3.15 is too new for PyTorch.)

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
python scripts/make_swatches.py          # 4 tileable sample swatches
python app.py                            # http://127.0.0.1:7860
```
The first run downloads SegFormer-b0 (~15 MB) and YOLOv8n-seg (~7 MB). After that `app.py`
runs offline (it sets `HF_HUB_OFFLINE=1` when the models are cached).

CLI:
```bash
python -m surfaceviz.cli --room samples/rooms/empty_cord.jpg \
    --swatch samples/swatches/oak_planks.png --mode fast --target floor --rotation 90
```

### ComfyUI (harmonise / generative)

ComfyUI has its own venv in `ComfyUI/` so its dependencies can't clash with the app's.
```bash
git clone https://github.com/comfyanonymous/ComfyUI.git
cd ComfyUI && uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
git clone https://github.com/Fannovel16/comfyui_controlnet_aux custom_nodes/comfyui_controlnet_aux
uv pip install -r custom_nodes/comfyui_controlnet_aux/requirements.txt
ln -s ../../custom_nodes/msi_nodes custom_nodes/msi_nodes        # my custom node
# models (~2.9 GB):
#  models/checkpoints/sd-v1-5-inpainting.fp16.safetensors  (HF genai-archive/stable-diffusion-v1-5-inpainting)
#  models/controlnet/control_v11f1p_sd15_depth_fp16.safetensors (HF comfyanonymous/ControlNet-v1-1_fp16_safetensors)
# that mirror's keys carry a bogus "state_dict." prefix; fix once with:
python ../scripts/fix_checkpoint_keys.py models/checkpoints/sd-v1-5-inpainting.fp16.safetensors /tmp/fixed.safetensors \
  && mv /tmp/fixed.safetensors models/checkpoints/sd-v1-5-inpainting.fp16.safetensors
cd .. && scripts/start_comfyui.sh        # 127.0.0.1:8188; extra flags via COMFY_ARGS="--highvram"
```
Depth Anything V2-Small (~100 MB) downloads automatically on the first harmonise run.
To show the graph: open http://127.0.0.1:8188 → Workflows → `surfaceviz_harmonise_ui.json`
(or drag `workflows/surfaceviz_harmonise_ui.json` onto the canvas).

![ComfyUI workflow](docs/comfyui_workflow.png)

## Scripts

| Command | Output |
|---|---|
| `python scripts/build_demo.py [--mode harmonise]` | before/after for every room × swatch in `outputs/demo/` |
| `python scripts/evaluate.py` | timings, CIEDE2000 colour difference, coverage → `outputs/eval.md` |
| `python scripts/api_to_ui.py IN_api.json OUT_ui.json` | API-format → canvas-format workflow |
| `python scripts/make_static_showcase.py` | static before/after gallery → `deploy/hf_static/` (published as the HF Space) |
| `scripts/make_hf_space.sh` | Gradio Space bundle (fast mode, CPU), needs HF PRO to host |
| `pytest` | 23 tests (no models or GPU needed; ComfyUI is mocked) |

## Limitations (short version)

Single flat floor plane, so tiles don't follow walls in corner shots. Countertop mode is
**experimental** (SegFormer labels countertops poorly). Thin objects like cables get painted over.
Tile size is in pixels, not centimetres. **Licences:** the SegFormer weights are
non-commercial (research/evaluation only) and YOLOv8 is AGPL-3.0, so both need replacing or
licensing for commercial use. Full list in `docs/EXPLANATION.md` §7.

Sample photos: Wikimedia Commons, see `samples/rooms/CREDITS.md`.
