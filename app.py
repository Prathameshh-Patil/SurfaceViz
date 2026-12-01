"""Gradio UI for SurfaceViz.  Run:  python app.py   then open http://127.0.0.1:7860"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# Work offline when the models are already cached (interview Wi-Fi may be bad).
_hf_cache = Path.home() / ".cache/huggingface/hub/models--nvidia--segformer-b0-finetuned-ade-512-512"
if _hf_cache.exists() and (ROOT / "models" / "yolov8n-seg.pt").exists():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr  # noqa: E402

from surfaceviz.pipeline import Pipeline, load_rgb  # noqa: E402

SWATCHES = {p.stem: p for p in sorted((ROOT / "samples" / "swatches").glob("*.png"))}
ROOMS = [str(p) for p in sorted((ROOT / "samples" / "rooms").glob("*.jpg"))]
pipe = Pipeline(comfy_url=os.environ.get("COMFY_URL", "http://127.0.0.1:8188"))


def run(room, swatch_name, swatch_upload, target, tile_px, rotation, mode, denoise, prompt,
        shading):
    if room is None:
        raise gr.Error("Upload a room photo first.")
    swatch = swatch_upload if swatch_upload is not None else (
        load_rgb(SWATCHES[swatch_name]) if swatch_name else None)
    try:
        res = pipe.run(room, swatch, target=target.split(" ")[0], mode=mode, tile_px=tile_px,
                       rotation=rotation, denoise=denoise, prompt=prompt or None,
                       shading_strength=shading)
    except ConnectionError as e:
        raise gr.Error(f"ComfyUI not reachable ({e}). Use mode = fast.")
    except ValueError as e:
        raise gr.Error(str(e))
    info = {"timings_s": res.timings, "mask_coverage_%": round(100 * res.coverage, 1),
            "objects_subtracted": res.detections}
    before = res.overlay  # shown next to the result
    return before, res.output, info


with gr.Blocks(title="SurfaceViz") as demo:
    gr.Markdown("## SurfaceViz: see a new floor in your room\n"
                "Cyan = surface that will be replaced, magenta = furniture kept in front.")
    with gr.Row():
        with gr.Column(scale=1):
            room = gr.Image(label="Room photo", type="numpy")
            gr.Examples(ROOMS, inputs=room)
            swatch_name = gr.Dropdown(list(SWATCHES), value="oak_planks", label="Sample swatch")
            swatch_up = gr.Image(label="...or upload your own swatch", type="numpy")
            target = gr.Radio(["floor", "countertop (experimental)"], value="floor",
                              label="Surface")
            tile = gr.Slider(60, 600, value=220, step=10, label="Tile size (px at front of room)")
            rot = gr.Slider(-90, 90, value=0, step=5, label="Pattern rotation (deg)")
            shading = gr.Slider(0, 1.5, value=1.0, step=0.1, label="Keep room lighting (strength)")
            mode = gr.Radio(["fast", "harmonise", "generative"], value="fast",
                            label="Mode (harmonise/generative need ComfyUI running)")
            denoise = gr.Slider(0.1, 1.0, value=0.35, step=0.05, label="Denoise (harmonise)")
            prompt = gr.Textbox(label="Prompt (generative / harmonise)",
                                placeholder="light oak herringbone wooden floor")
            btn = gr.Button("Visualise", variant="primary")
        with gr.Column(scale=2):
            with gr.Row():
                out_before = gr.Image(label="Mask overlay")
                out_after = gr.Image(label="Result")
            out_info = gr.JSON(label="Timings & detections")
    btn.click(run, [room, swatch_name, swatch_up, target, tile, rot, mode, denoise, prompt,
                    shading], [out_before, out_after, out_info])

if __name__ == "__main__":
    demo.launch(server_name=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
                server_port=int(os.environ.get("GRADIO_SERVER_PORT", os.environ.get("PORT", 7860))))
