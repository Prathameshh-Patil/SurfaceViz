"""Command line entry point.

python -m surfaceviz.cli --room samples/rooms/empty_cord.jpg \
    --swatch samples/swatches/oak_planks.png --mode fast --target floor
"""
import argparse
import json
from pathlib import Path

import numpy as np

from .pipeline import Pipeline, load_rgb, save_rgb


def main(argv=None):
    p = argparse.ArgumentParser(description="SurfaceViz: floor / countertop visualiser")
    p.add_argument("--room", required=True)
    p.add_argument("--swatch", help="product swatch image (not needed for generative)")
    p.add_argument("--mode", choices=["fast", "harmonise", "generative"], default="fast")
    p.add_argument("--target", choices=["floor", "countertop"], default="floor")
    p.add_argument("--tile-px", type=float, default=200)
    p.add_argument("--rotation", type=float, default=0)
    p.add_argument("--denoise", type=float, default=0.35)
    p.add_argument("--prompt", default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--comfy-url", default="http://127.0.0.1:8188")
    p.add_argument("--out", default="outputs/cli")
    a = p.parse_args(argv)

    pipe = Pipeline(comfy_url=a.comfy_url)
    swatch = load_rgb(a.swatch) if a.swatch else None
    res = pipe.run(load_rgb(a.room), swatch, target=a.target, mode=a.mode,
                   tile_px=a.tile_px, rotation=a.rotation, denoise=a.denoise,
                   prompt=a.prompt, seed=a.seed)

    stem = f"{Path(a.room).stem}__{Path(a.swatch).stem if a.swatch else 'prompt'}__{a.mode}"
    out = Path(a.out)
    save_rgb(out / f"{stem}.png", res.output)
    save_rgb(out / f"{stem}_overlay.png", res.overlay)
    save_rgb(out / f"{stem}_mask.png", np.dstack([res.mask] * 3))
    info = {"timings_s": res.timings, "coverage": round(res.coverage, 4),
            "detections": res.detections}
    print(json.dumps(info, indent=2))
    print("saved:", out / f"{stem}.png")


if __name__ == "__main__":
    main()
