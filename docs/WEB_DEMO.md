# The in-browser demo

Live: https://huggingface.co/spaces/pri-shh/SurfaceViz

The fast mode runs entirely in the visitor's browser. Nothing is uploaded and no server does
inference, so the demo is free to host as a static page.

## How it is built

| Piece | Python version | Browser version |
|---|---|---|
| Floor segmentation | SegFormer-b0 (PyTorch) | same weights exported to ONNX (`scripts/export_onnx.py`), ONNX Runtime Web (WASM) |
| Furniture | YOLOv8n-seg (ultralytics) | same weights exported to ONNX; letterbox, best-class-per-anchor, class-aware NMS (IoU 0.7) and mask decoding re-implemented in JS |
| Mask clean-up | OpenCV open/close, connected components | JS binary morphology using OpenCV's elliptical kernel shapes; 8-connected components |
| Geometry | `geometry.py` (homography, `cv2.remap`, 2× supersampling) | same maths in JS, computed only where the mask is visible |
| Lighting | `blend.py` (LAB L masked blur) | same, with OpenCV's 8-bit LAB conventions and Gaussian kernel sizes |

Code: `deploy_assets/web/surfaceviz.js`. Site build: `python scripts/make_static_showcase.py`
→ `deploy/hf_static/` (live tool + pre-rendered gallery, including the GPU harmonise pass).
Images are processed at 1024 px on the long side (the Python default is 1280).

## Checked against the Python pipeline

**ONNX export vs PyTorch** (SegFormer, 3 photos): max logit difference ≤ 6e-5, per-pixel class
labels **100% identical**.

**Full browser pipeline vs Python pipeline** (5 rooms, 1024 px, oak planks, tile 220,
rotation 0; `tests/web/webcheck.html` serving the repo root):

| room | floor-mask IoU | mean abs RGB difference inside the floor (0–255) |
|---|---|---|
| empty_corner | 0.999 | 1.43 |
| empty_cord | 0.999 | 1.47 |
| kitchen_wood | 0.988 | 3.88 |
| kitchen_sustainable | 0.957 | 4.41 |
| duncan | 0.903 | 4.74 |

Where they differ, and why:
- The browser canvas resizes images differently from PIL/OpenCV, so the models see slightly
  different inputs.
- The floor decision upsamples "floor logit minus best other logit" instead of all 150 logits.
- YOLO mask edges are decoded in one interpolation step instead of ultralytics' two.

The room with the most furniture (`duncan`) differs most, because those object edges are where
the approximations add up.

**Speed** (Chrome, same Apple M5 laptop, WASM, single thread): 2–5 s per image after the
models are loaded (~43 MB download on first use). The Python version takes 0.27 s on the
laptop's GPU (MPS).

## "Pick surface": when the automatic floor is wrong

A user tried a kitchen close-up with no floor in it, and the demo painted a random patch of the
countertop. SegFormer-b0 (ADE20K) labels large pale horizontal surfaces as **"floor"** and puts
its "counter" labels on cabinet fronts. On a test countertop photo it marked 11.7% of the image
as floor with a mean probability of 0.78, which is *higher* than the real floor in `duncan`
(0.63). The model is confidently wrong, so a confidence threshold can't catch it.

The fix is to let the user point:
- **Pick surface**, then click: the class under the click is used (floor and countertop classes
  are grouped), and only the connected region containing the click is kept.
- Clicks add up, because the model can split one counter into two labels ("floor" + "table").
  **Reset** returns to the automatic floor.
- In pick mode, objects that stand on counters are subtracted too. "Dining table" is *not*
  subtracted, because YOLO detected the counter itself as a dining table.
- Clicking an object gives a clear message, and a rejected click is dropped so it can't break
  later runs.
- Model outputs are cached per photo, so a pick takes ~0.7 s instead of re-running both models.

## Two deployment bugs found while testing the live site

1. `ort.env.wasm.wasmPaths` was a relative path. `fetch()` accepts that, but the runtime
   loads its glue code with `import()`, which needs an absolute URL. Fix: resolve it against
   `location.href`.
2. Hugging Face serves larger files through a cross-origin CDN redirect. The sample photos
   loaded fine in `<img>`, but drawing them on a canvas "tainted" it, so `getImageData`
   failed. Fix: load images with `crossOrigin = "anonymous"` (the CDN sends
   `Access-Control-Allow-Origin: *`).

Neither showed up on a local server, where everything is same-origin; both appeared only on
the deployed site.
