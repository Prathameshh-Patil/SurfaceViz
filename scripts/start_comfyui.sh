#!/usr/bin/env bash
# Start ComfyUI headless-capable server on 127.0.0.1:8188.
# On NVIDIA with < 8 GB VRAM add --lowvram (or --novram as last resort).
# On Apple Silicon (MPS) there is no separate VRAM; memory is shared with the CPU.
cd "$(dirname "$0")/../ComfyUI"
source .venv/bin/activate
EXTRA_ARGS="${COMFY_ARGS:-}"
exec python main.py --listen 127.0.0.1 --port 8188 --disable-auto-launch $EXTRA_ARGS
