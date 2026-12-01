"""Precompute before/after images for every sample room x swatch -> outputs/demo/.

These are the BACKUP for the interview: if the live demo fails, show these.
Kitchens get the countertop target too.

python scripts/build_demo.py [--mode fast]
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from surfaceviz.pipeline import Pipeline, load_rgb, save_rgb  # noqa: E402

TARGETS = {}  # e.g. {"kitchen": ["floor", "countertop"]}; countertop is experimental, off by default
SKIP = {("countertop", "checker")}             # combos not worth showing


def side_by_side(before, after, label):
    h = 480
    b = cv2.resize(before, (int(before.shape[1] * h / before.shape[0]), h))
    a = cv2.resize(after, (b.shape[1], h))
    img = np.hstack([b, np.full((h, 8, 3), 255, np.uint8), a])
    cv2.putText(img, "BEFORE", (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(img, f"AFTER: {label}", (b.shape[1] + 20, 32), cv2.FONT_HERSHEY_SIMPLEX, 1,
                (255, 255, 255), 2)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="fast")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "demo"))
    a = ap.parse_args()
    out = Path(a.out)
    pipe = Pipeline()
    rooms = sorted((ROOT / "samples" / "rooms").glob("*.jpg"))
    swatches = sorted((ROOT / "samples" / "swatches").glob("*.png"))
    log = []
    for room_p in rooms:
        room = load_rgb(room_p)
        targets = next((t for k, t in TARGETS.items() if room_p.stem.startswith(k)), ["floor"])
        for target in targets:
            for sw_p in swatches:
                if (target, sw_p.stem) in SKIP:
                    continue
                tile = 220 if target == "floor" else 160
                try:
                    res = pipe.run(room, load_rgb(sw_p), target=target, mode=a.mode, tile_px=tile)
                except ValueError as e:
                    print(f"skip {room_p.stem}/{target}/{sw_p.stem}: {e}")
                    continue
                stem = f"{room_p.stem}__{target}__{sw_p.stem}__{a.mode}"
                save_rgb(out / f"{stem}.png", res.output)
                save_rgb(out / f"{stem}_overlay.png", res.overlay)
                before = cv2.resize(room, res.output.shape[1::-1])
                save_rgb(out / f"{stem}_compare.jpg",
                         side_by_side(before, res.output, f"{sw_p.stem} ({target})"))
                log.append({"room": room_p.stem, "target": target, "swatch": sw_p.stem,
                            "timings_s": res.timings, "coverage": round(res.coverage, 4),
                            "detections": res.detections})
                print(f"{stem}: {res.timings}")
    (out / f"demo_log_{a.mode}.json").write_text(json.dumps(log, indent=2))
    print(f"wrote {len(log)} results to {out}")


if __name__ == "__main__":
    main()
