# Demo day checklist (Wed 2 Dec, 12:30)

## The night before / morning
1. Charge the laptop. Close Chrome tabs and other heavy apps: ComfyUI and the app share 16 GB.
2. Quick rehearsal (5 min): run steps A–C below once with Wi-Fi **off**.

## Start the demo (two terminals)

**Terminal 1: ComfyUI** (only needed for harmonise/generative; start it first, it takes ~20 s)
```bash
cd ~/SURFACEVIZ
scripts/start_comfyui.sh
# wait for: "Starting server" / "To see the GUI go to: http://127.0.0.1:8188"
```

**Terminal 2: the app**
```bash
cd ~/SURFACEVIZ
source .venv/bin/activate
python app.py
# open http://127.0.0.1:7860
```

### A. Fast mode (the main demo, works without ComfyUI)
- Click a room in Examples (start with `kitchen_wood` or `duncan`), swatch `oak_planks`, mode `fast`, Visualise.
- Show the mask overlay: cyan = floor, magenta = furniture kept in front.
- Change swatch → `grey_tiles`, rotation 45 → Visualise again (~0.3 s, first click ~3 s).
- Point at the timings JSON.

### B. Harmonise (if ComfyUI is up)
- Same room, mode `harmonise`, denoise 0.35 → ~40–60 s (measured 56 s from the UI). While it runs, open
  http://127.0.0.1:8188 → Workflows → `surfaceviz_harmonise_ui.json` and walk through the
  graph (CHECKPOINT → DEPTH → CONTROLNET_APPLY → GROW_FEATHER (my node) → INPAINT_COND → SAMPLER).

### C. Code walk-through
`surfaceviz/pipeline.py` (`Pipeline.run`) → `segment.py` → `geometry.py` → `blend.py` →
`comfy_client.py` (`run_workflow`) → `custom_nodes/msi_nodes/__init__.py`.

## If something fails
| Problem | Do this |
|---|---|
| ComfyUI won't start / harmonise errors / too slow | Say "the GPU stage is optional", switch mode to `fast`. Show the precomputed `outputs/demo/*__harmonise_compare.jpg` |
| App won't start | `open outputs/demo/` and show the `*_compare.jpg` before/after images. Then show the code |
| Fast mode suddenly takes ~10 s | A harmonise job is still running and sharing the GPU memory. Wait for it, or stop ComfyUI |
| Out of memory / laptop slow | Stop ComfyUI (Ctrl-C in terminal 1); fast mode needs ~1–2 GB |
| Port in use | `PORT=7861 python app.py` |
| Everything dead | `docs/EXPLANATION.md` + the images in `outputs/demo/`, and talk through the architecture |

Don't demo countertops live (experimental; see EXPLANATION §7).
