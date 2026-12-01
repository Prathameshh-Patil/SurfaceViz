"""Measure the pipeline and write outputs/eval.md.

Metrics
  * timings: per stage, median of N warm runs (fast mode, measured live here);
    harmonise timings are read from outputs/demo/demo_log_harmonise.json if present
    (produced by: python scripts/build_demo.py --mode harmonise).
  * colour fidelity: CIEDE2000 (skimage) between the swatch's mean colour and the mean
    colour of the result inside the (eroded) floor mask. ΔE00 < ~2 is barely visible to
    people; 2-10 noticeable at a glance. We report two numbers:
      ΔE00 (full)    includes lightness, which relighting changes ON PURPOSE (shadows)
      ΔE00 (chroma)  lightness set equal: did the product's *colour* (hue/saturation) survive?
  * mask coverage: % of the image that is replaced.

python scripts/evaluate.py [--runs 3]
"""
import argparse
import json
import platform
import statistics
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from skimage.color import deltaE_ciede2000, rgb2lab

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from surfaceviz.pipeline import Pipeline, load_rgb  # noqa: E402

DEMO = ROOT / "outputs" / "demo"


def mean_lab(rgb, mask=None):
    lab = rgb2lab(rgb.astype(np.float64) / 255.0)
    return lab[mask > 0].mean(0) if mask is not None else lab.reshape(-1, 3).mean(0)


def delta_e(swatch, result, mask):
    m = cv2.erode(mask, np.ones((9, 9), np.uint8))  # ignore feathered edge pixels
    a, b = mean_lab(swatch), mean_lab(result, m)
    full = float(deltaE_ciede2000(a[None], b[None])[0])
    b2 = b.copy(); b2[0] = a[0]
    chroma = float(deltaE_ciede2000(a[None], b2[None])[0])
    return full, chroma


def hardware():
    chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                          text=True).stdout.strip() if platform.system() == "Darwin" else platform.processor()
    import torch
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    return f"{chip}, {platform.system()} {platform.mac_ver()[0] or platform.release()}, torch {torch.__version__}, device={dev}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    a = ap.parse_args()
    pipe = Pipeline()
    rooms = sorted((ROOT / "samples" / "rooms").glob("*.jpg"))
    swatches = sorted((ROOT / "samples" / "swatches").glob("*.png"))
    pipe.run(load_rgb(rooms[0]), load_rgb(swatches[0]))  # warm-up (model load, MPS kernels)

    stage_times = {}
    rows = []
    for rp in rooms:
        room = load_rgb(rp)
        for sp in swatches:
            sw = load_rgb(sp)
            runs = [pipe.run(room, sw, tile_px=220) for _ in range(a.runs)]
            res = runs[-1]
            for r in runs:
                for k, v in r.timings.items():
                    stage_times.setdefault(k, []).append(v)
            de_f, de_c = delta_e(sw, res.output, res.mask)
            row = {"room": rp.stem, "swatch": sp.stem, "coverage": res.coverage,
                   "fast_de": de_f, "fast_de_chroma": de_c}
            hp = DEMO / f"{rp.stem}__floor__{sp.stem}__harmonise.png"
            if hp.exists():
                h = load_rgb(hp)
                if h.shape[:2] == res.mask.shape:
                    row["harm_de"], row["harm_de_chroma"] = delta_e(sw, h, res.mask)
            rows.append(row)
            print(row)

    harm_log = DEMO / "demo_log_harmonise.json"
    harm_times = {}
    if harm_log.exists():
        for e in json.loads(harm_log.read_text()):
            for k, v in e["timings_s"].items():
                harm_times.setdefault(k, []).append(v)

    L = ["# SurfaceViz evaluation (measured)", "",
         f"Hardware: {hardware()}", "",
         f"Images: {len(rooms)} rooms x {len(swatches)} swatches = {len(rows)} floor renders, "
         "1280x960 max side 1280.", "",
         "## Timings (seconds, median [min-max])", "",
         "| stage | fast mode (warm, live) | harmonise mode (from demo build) |", "|---|---|---|"]
    stages = ["segment", "geometry", "blend", "comfyui", "total"]
    for s in stages:
        f = stage_times.get(s); h = harm_times.get(s)
        fmt = lambda v: f"{statistics.median(v):.3f} [{min(v):.3f}-{max(v):.3f}]" if v else "n/a"
        L.append(f"| {s} | {fmt(f)} | {fmt(h)} |")
    n_fast = len(stage_times.get("total", []))
    L += ["", f"fast: {n_fast} runs after one warm-up run. harmonise: {len(harm_times.get('total', []))} "
          "runs (first includes model loading). ComfyUI on MPS, SD1.5-inpainting fp16, "
          "768px long side, 20 steps, denoise 0.35.", "",
          "## Colour fidelity: CIEDE2000 between swatch mean colour and result floor mean colour", "",
          "| room | swatch | coverage % | fast ΔE00 full | fast ΔE00 chroma | harmonise ΔE00 full | harmonise ΔE00 chroma |",
          "|---|---|---|---|---|---|---|"]
    g = lambda r, k: f"{r[k]:.2f}" if k in r else "n/a"
    for r in rows:
        L.append(f"| {r['room']} | {r['swatch']} | {100 * r['coverage']:.1f} | {g(r, 'fast_de')} | "
                 f"{g(r, 'fast_de_chroma')} | {g(r, 'harm_de')} | {g(r, 'harm_de_chroma')} |")
    for k, name in [("fast_de", "fast full"), ("fast_de_chroma", "fast chroma"),
                    ("harm_de", "harmonise full"), ("harm_de_chroma", "harmonise chroma")]:
        v = [r[k] for r in rows if k in r]
        if v:
            L.append(f"\n**Mean ΔE00 {name}: {statistics.mean(v):.2f}** (n={len(v)})")
    L += ["", "Notes: 'full' includes lightness, which the relighting changes on purpose "
          "(shadows, sunlight), so it is expected to be larger. 'chroma' fixes lightness and "
          "measures whether the product's hue/saturation survived. Mean colour does not "
          "measure pattern fidelity; that is checked visually."]
    out = ROOT / "outputs" / "eval.md"
    out.write_text("\n".join(L) + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
