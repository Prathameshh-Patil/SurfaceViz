"""Build a free static showcase (HF static Space / any static host) from precomputed renders.

Input : samples/rooms/*.jpg, outputs/demo/*__{fast,harmonise}.png, demo logs, outputs/eval.md data
Output: deploy/hf_static/  (index.html + img/*.jpg + data.json + README.md with Space metadata)

These are REAL outputs of the pipeline, rendered on an Apple M5; the page does no inference.
python scripts/make_static_showcase.py
"""
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DEMO = ROOT / "outputs" / "demo"
OUT = ROOT / "deploy" / "hf_static"
W = 1280  # max width of published images


def save_jpg(src: Path, dst: Path, q=84):
    img = cv2.imread(str(src))
    h, w = img.shape[:2]
    if w > W:
        img = cv2.resize(img, (W, int(h * W / w)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(dst), img, [cv2.IMWRITE_JPEG_QUALITY, q, cv2.IMWRITE_JPEG_PROGRESSIVE, 1])


def delta_e_table():
    """Re-read per-render ΔE values from outputs/eval.md (written by scripts/evaluate.py)."""
    rows = {}
    for line in (ROOT / "outputs" / "eval.md").read_text().splitlines():
        p = [c.strip() for c in line.strip("|").split("|")]
        if len(p) == 7 and p[0] not in ("room", "---") and not p[0].startswith("-"):
            try:
                rows[f"{p[0]}|{p[1]}"] = {"coverage": float(p[2]), "fast_de_chroma": float(p[4]),
                                         "harm_de_chroma": float(p[6])}
            except ValueError:
                pass
    return rows


def main():
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "img").mkdir(parents=True)
    rooms = sorted(p.stem for p in (ROOT / "samples" / "rooms").glob("*.jpg"))
    swatches = sorted(p.stem for p in (ROOT / "samples" / "swatches").glob("*.png"))
    for r in rooms:
        # "before" at the same size as the renders (pipeline caps the long side at 1280)
        save_jpg(ROOT / "samples" / "rooms" / f"{r}.jpg", OUT / "img" / f"{r}__before.jpg")
        save_jpg(DEMO / f"{r}__floor__oak_planks__fast_overlay.png", OUT / "img" / f"{r}__mask.jpg")
        for s in swatches:
            for mode in ("fast", "harmonise"):
                src = DEMO / f"{r}__floor__{s}__{mode}.png"
                if src.exists():
                    save_jpg(src, OUT / "img" / f"{r}__{s}__{mode}.jpg")
    for s in swatches:
        sw = cv2.imread(str(ROOT / "samples" / "swatches" / f"{s}.png"))
        cv2.imwrite(str(OUT / "img" / f"swatch__{s}.jpg"), cv2.resize(sw, (128, 128)),
                    [cv2.IMWRITE_JPEG_QUALITY, 88])

    timings = {}
    for mode in ("fast", "harmonise"):
        for e in json.loads((DEMO / f"demo_log_{mode}.json").read_text()):
            timings[f"{e['room']}|{e['swatch']}|{mode}"] = e["timings_s"]
    data = {"rooms": rooms, "swatches": swatches, "timings": timings, "de": delta_e_table()}
    (OUT / "data.json").write_text(json.dumps(data))
    # live in-browser demo: JS pipeline, ONNX models (scripts/export_onnx.py), onnxruntime-web, swatches
    shutil.copytree(ROOT / "deploy_assets" / "web", OUT / "web")
    (OUT / "web" / "swatches").mkdir()
    for s in swatches:
        shutil.copy(ROOT / "samples" / "swatches" / f"{s}.png", OUT / "web" / "swatches" / f"{s}.png")
    shutil.copy(ROOT / "samples" / "rooms" / "CREDITS.md", OUT / "CREDITS.md")
    shutil.copy(ROOT / "deploy_assets" / "index.html", OUT / "index.html")
    shutil.copy(ROOT / "deploy_assets" / "README_space.md", OUT / "README.md")
    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
    print(f"built {OUT}: {len(list((OUT / 'img').iterdir()))} images, {size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
