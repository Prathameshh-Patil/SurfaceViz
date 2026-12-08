#!/usr/bin/env bash
# Build the Hugging Face Space bundle (fast mode, CPU) into deploy/hf_space/.
# Upload with:  hf upload <user>/SurfaceViz deploy/hf_space . --repo-type space
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
D="$ROOT/deploy/hf_space"
rm -rf "$D" && mkdir -p "$D/samples"
cp "$ROOT/app.py" "$D/"
cp -R "$ROOT/surfaceviz" "$D/"
cp -R "$ROOT/samples/rooms" "$ROOT/samples/swatches" "$D/samples/"
find "$D" -name __pycache__ -prune -exec rm -rf {} +

cat > "$D/requirements.txt" <<'EOF'
--extra-index-url https://download.pytorch.org/whl/cpu
torch==2.15.0+cpu
torchvision==0.29.1+cpu
transformers==5.24.1
ultralytics==8.4.224
opencv-python-headless==5.1.0.95
numpy==2.5.5
pillow==13.0.0
requests==2.34.2
websocket-client==1.9.2
EOF
printf 'libgl1\nlibglib2.0-0\n' > "$D/packages.txt"

cat > "$D/README.md" <<'EOF'
---
title: SurfaceViz
emoji: 🪵
colorFrom: yellow
colorTo: gray
sdk: gradio
sdk_version: 6.32.0
python_version: "3.12"
app_file: app.py
pinned: false
short_description: See a new floor in your room photo (fast mode, CPU)
---

# SurfaceViz: room floor visualiser (fast mode demo)

Upload a room photo, pick a swatch, and see the new floor. SegFormer (ADE20K) finds the
floor, YOLOv8-seg subtracts furniture, a homography tiles the real swatch in perspective,
and the room's lighting is transferred in LAB space.

**This Space runs `fast` mode only (free CPU).** The `harmonise` / `generative` modes need a
local ComfyUI server with a GPU and show an error here.

Code, docs and measured results: https://github.com/Prathameshh-Patil/SurfaceViz

Model licences: SegFormer weights are NVIDIA's non-commercial licence (research/evaluation),
YOLOv8 is AGPL-3.0. This is a non-commercial demo. Sample photos: see `samples/rooms/CREDITS.md`.
EOF
echo "built $D"; du -sh "$D"
