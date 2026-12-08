---
title: SurfaceViz
emoji: 🪵
colorFrom: yellow
colorTo: gray
sdk: static
app_file: index.html
pinned: false
short_description: See a new floor in a room photo, running in your browser
---

# SurfaceViz

See a new floor in a room photo. This runs **entirely in your browser**: SegFormer-b0 and
YOLOv8n-seg as ONNX models on ONNX Runtime Web (WASM), plus a JavaScript port of the
geometry and lighting code. Photos are never uploaded.

The page also has a gallery of pre-rendered results, including the GPU "harmonise" pass
(ComfyUI, SD 1.5 inpainting + depth ControlNet).

Code and write-up: https://github.com/Prathameshh-Patil/SurfaceViz

Licences: SegFormer weights are NVIDIA's non-commercial licence; YOLOv8 is AGPL-3.0;
ONNX Runtime Web is MIT. Non-commercial demo. Sample photos: see `CREDITS.md`.
