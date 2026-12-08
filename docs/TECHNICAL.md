# SurfaceViz: technical write-up

How the system works, why it's built this way, what was measured, and where it falls short.
Everything describes the code in this repository; numbers come from `outputs/eval.md`
(`scripts/evaluate.py`) and `docs/WEB_DEMO.md` (browser port checks).

---

## 1. Overview

SurfaceViz takes a photo of a room and a product swatch (an oak plank, a tile) and shows the
room with that floor installed.

1. **Find the floor.** SegFormer-b0, trained on the ADE20K scene dataset, labels every pixel;
   the "floor" pixels form the surface mask. YOLOv8-seg then finds furniture (chairs, sofas,
   tables) and those masks are subtracted, so the new floor goes *behind* the furniture. OpenCV
   morphology cleans up the result.
2. **Place the real product.** The floor plane is estimated from the mask's shape, giving a
   homography, and the actual swatch is tiled across the floor in perspective. The room's
   lighting (sunlight patches, shadows) is copied from the old floor onto the new texture in
   LAB colour space. This **fast** mode is deterministic and takes ~0.27 s on an Apple M5.
   Because the real swatch pixels are used, colour and pattern stay faithful.
3. **Harmonise (optional).** The composite is sent to **ComfyUI running headless**. A Python
   client uploads the images, queues an API-format workflow, waits on the WebSocket and
   downloads the result. The workflow inpaints inside the floor mask at low denoise (0.35)
   with SD 1.5 inpainting, a **depth ControlNet** to keep the room's geometry, and a **custom
   ComfyUI node** that grows and feathers the mask. A text-only **generative** mode exists for
   when there is no swatch.
4. **In the browser.** The fast mode is also ported to JavaScript with the two models exported
   to ONNX and run on ONNX Runtime Web, so the live demo needs no server and photos never leave
   the visitor's device (`docs/WEB_DEMO.md`).

Hardware used throughout: Apple M5 MacBook, 16 GB unified memory (no discrete GPU / VRAM).

---

## 2. Architecture

```mermaid
flowchart LR
    A[Room photo] --> S1[segment.py<br/>SegFormer-b0 ADE20K<br/>floor / countertop pixels]
    A --> S2[segment.py<br/>YOLOv8n-seg COCO<br/>furniture masks]
    S1 --> M[clean_mask<br/>open/close, drop blobs, grow]
    S2 -->|subtract| M
    M --> G[geometry.py<br/>estimate_floor_quad -> homography<br/>render_floor_texture]
    W[Swatch] --> G
    G --> B[blend.py<br/>shading_map -> relight -> composite]
    A --> B
    M --> B
    B --> F[FAST result]
    F -->|mode=harmonise| C[comfy_client.py]
    M --> C
    C -->|POST /upload/image<br/>POST /prompt<br/>WS /ws<br/>GET /history, /view| Q[ComfyUI server]
    Q --> H[HARMONISED result<br/>pasted back inside mask]
```

ComfyUI workflow (`workflows/surfaceviz_harmonise_api.json`, screenshot in
`docs/comfyui_workflow.png`):

```mermaid
flowchart LR
    CK[CHECKPOINT<br/>sd-v1-5-inpainting fp16] --> P[POSITIVE] & N[NEGATIVE]
    RI[ROOM_IMAGE] --> D[DEPTH<br/>DepthAnything V2 Small]
    MI[FLOOR_MASK_IMAGE] --> FM[FLOOR_MASK<br/>ImageToMask] --> GF[GROW_FEATHER<br/>my custom node]
    CN[CONTROLNET<br/>sd15 depth] --> CA[CONTROLNET_APPLY]
    P --> CA
    N --> CA
    D --> CA
    CA --> IC[INPAINT_COND<br/>InpaintModelConditioning]
    RI --> IC
    GF --> IC
    IC --> KS[SAMPLER<br/>KSampler, denoise 0.35] --> DE[DECODE] --> O[OUTPUT]
```

### Life of one request (fast mode, then harmonise)

1. `app.py:run` (or `cli.py:main`) loads the room and swatch as RGB numpy arrays and calls
   `Pipeline.run(...)` in `surfaceviz/pipeline.py`.
2. `limit_size` shrinks the photo so its long side is at most 1280 px.
3. **Segment** (`Segmenter.segment` in `segment.py`):
   - `surface_mask`: the SegFormer processor resizes to 512×512, the model outputs logits
     `[1, 150, 128, 128]`, I upsample them to the photo size, take `argmax`, and keep the
     class IDs for "floor". The IDs are looked up by name in `config.id2label` via
     `label_ids()`, never hard-coded.
   - `occluder_mask`: YOLOv8n-seg with `retina_masks=True` (full-resolution masks). I keep
     only the classes in `OCCLUDERS["floor"]` (chair, couch, bed, dining table, person,
     ...) and take the union of their masks.
   - The object masks are dilated 5×5 (YOLO edges are coarse) and subtracted. Then
     `clean_mask` runs morphological open (removes specks), close (fills holes), removes
     connected blobs under 0.2% of the image, and grows by 2 px. The objects are subtracted
     again so the growing can't re-cover them.
4. **Geometry** (`geometry.py`):
   - `estimate_floor_quad`: finds the mask's width in a thin band near its bottom and near
     its top, and builds a trapezoid. The perspective ratio (top width / bottom width) is
     clamped to 0.30–0.95.
   - `floor_homography`: `cv2.getPerspectiveTransform` maps the trapezoid to a rectangle
     in "floor coordinates". Width = bottom edge in pixels. Depth = estimated with
     `Hq·ln(1/r)/(1−r)`, from the assumption that image scale shrinks linearly with
     distance up the image.
   - `render_floor_texture`: for every pixel (at 2× supersampling), multiply by H to get
     floor coordinates (u, v), rotate by the user's angle, take `mod tile size`, and
     sample the swatch with `cv2.remap(..., BORDER_WRAP)`. That gives infinite seamless
     tiling. Then downscale 2× with `INTER_AREA` to reduce moiré.
5. **Blend** (`blend.py`):
   - `shading_map`: L channel (LAB) of the original photo, blurred **only inside the mask**
     (`masked_blur`, normalised convolution, σ ≈ 1.2% of the image size), divided by the
     mean floor L, then clipped to 0.35–1.35.
   - `relight`: multiplies the texture's L by that map. A/B (colour) are untouched.
   - `composite`: alpha blend with `feather(mask, 4)`.
6. Timings for each stage come from the `timed()` context manager. The `Result` holds the
   output, mask, overlay, timings and detections.
7. **Harmonise** (only if `mode="harmonise"`): `ComfyClient.run_inpaint`
   - `_fit` resizes to a long side of 768, rounded to multiples of 8 (the VAE downsamples by 8).
   - `upload_image` ×2 (composite + mask) → `POST /upload/image`.
   - It loads the workflow JSON, then `set_input(wf, "SAMPLER", "denoise", 0.35)` etc.
     Nodes are found by `_meta.title` via `find_node`.
   - `run_workflow`: **opens the WebSocket first**, then `queue_prompt` → `POST /prompt`
     with our `client_id`, then `wait()` until `{"type":"executing","data":{"node":null,
     "prompt_id":ours}}`, then `get_history` → filenames of the OUTPUT node → `get_image`
     (`GET /view`).
   - Back in `Pipeline.run`, the result is resized to the photo size and **composited back
     inside the feathered mask only**, so walls and furniture stay pixel-identical to the
     original.

---

## 3. Every file and why it exists

| File | What it does | Why |
|---|---|---|
| `surfaceviz/segment.py` | SegFormer surface mask, YOLO occluders, `clean_mask`, `feather`, `overlay` | Finding the right pixels is 80% of the quality |
| `surfaceviz/geometry.py` | Floor quad → homography → perspective tiling; flat tiling for countertops | Places the *real* product, pixel-faithful |
| `surfaceviz/blend.py` | Lighting transfer in LAB + alpha composite | Without it the texture looks pasted on |
| `surfaceviz/comfy_client.py` | Headless ComfyUI client with retry/backoff | Production-style use of ComfyUI (no browser) |
| `surfaceviz/pipeline.py` | Runs the stages, picks the mode, times everything | One entry point for CLI, app, scripts |
| `surfaceviz/cli.py` | Command-line interface | Scriptable, batch-friendly |
| `app.py` | Gradio UI; switches to offline mode if models are cached | The demo |
| `workflows/surfaceviz_harmonise_api.json` | API-format workflow (what `/prompt` accepts) | Driven by the client |
| `workflows/surfaceviz_harmonise_ui.json` | Same workflow in canvas format | To open and show it in ComfyUI |
| `custom_nodes/msi_nodes/__init__.py` | "Grow & Feather Mask (MSI)" custom node | Avoids a visible seam at the mask edge |
| `scripts/make_swatches.py` | Generates 4 tileable swatches with FFT-filtered noise | No licensing issues; tileable by construction |
| `scripts/build_demo.py` | Pre-renders every room × swatch | Backup if the live demo fails |
| `scripts/evaluate.py` | Timings, CIEDE2000 colour difference, coverage → `outputs/eval.md` | Real numbers instead of claims |
| `scripts/api_to_ui.py` | Rebuilds the UI JSON from the API JSON using `/object_info` | No server endpoint does this conversion |
| `scripts/fix_checkpoint_keys.py` | Strips a bad `state_dict.` key prefix from a checkpoint | The fix for the hardest bug (Q25) |
| `scripts/start_comfyui.sh` | Starts ComfyUI on 127.0.0.1:8188 (`COMFY_ARGS` for extra flags) | Repeatable launch |
| `deploy_assets/web/surfaceviz.js` | JavaScript port of fast mode (ONNX Runtime Web) | Serverless live demo; photos stay on the device |
| `scripts/export_onnx.py` | Exports SegFormer + YOLOv8 to ONNX and checks them against PyTorch | The browser models must match the Python ones |
| `scripts/make_static_showcase.py` | Builds the static site (live demo + gallery) | Free hosting as a static Hugging Face Space |
| `tests/web/webcheck.html` | Runs the browser port and compares it with Python outputs | Measured agreement, not assumed |
| `tests/` | 23 pytest tests: mask, geometry, blend, custom node, client (mocked HTTP + WS) | Run without models or a GPU |
| `samples/rooms/CREDITS.md` | Licence + author for each sample photo | Wikimedia Commons CC images need attribution |

---

## 4. Tool choices and the alternatives I rejected

**SegFormer vs YOLOv8 vs SAM for the floor.**
- YOLOv8 (COCO): 80 "thing" classes, no floor/wall/countertop. It can't do this job alone.
  I use it for what it's good at: furniture instances.
- SegFormer-b0 (ADE20K): 150 classes including floor, countertop, kitchen island. Small
  (3.7M params, ~15 MB) and fast. This is the right tool for "stuff" classes.
- SAM: excellent edges, but it has **no class labels**. It needs a prompt (a click or a
  box) and doesn't know what a floor is. Best use: refine SegFormer's mask edges, or let
  the user click the floor. I left it out for size and time.
- I tried SegFormer-b2 on the kitchens. It didn't fix the countertop problem (it called
  the island "cabinet"/"table"), so I kept b0.

**Geometry first vs pure generation.** A retailer must show *their* product, the right
colour and pattern. Pure generation (my generative mode) invents its own wood. In my test
it even moved the sunlight patch. Geometry-first gives exact product pixels and
deterministic output, and it runs on a CPU. Diffusion is then used only to harmonise.

**Depth ControlNet vs Canny/MLSD.** Depth encodes the 3D layout (floor plane, where
furniture stands), which is what must not change. Canny would also lock in the *edges of
the new texture* (and the old one), fighting the harmonisation. MLSD (straight lines) is
good for walls and room boundaries but carries no depth. Depth fits "keep the room, fix
the lighting".

**Denoise 0.35.** Denoise = how much noise is added before sampling = how far the model
may move from the input. At 0.35 the plank layout and colour survive, and lighting and
contact edges get smoothed. Around 0.6+ the model starts redrawing the planks. 1.0 = full
generation (used in generative mode).

**IP-Adapter / LoRA / Qwen-Image-Edit as alternatives.**
- IP-Adapter: conditions generation on a reference *image* (the swatch), so you get a
  "similar" floor, but not pixel-exact, and the scale/perspective isn't controlled.
- LoRA per product line: fine-tune small adapter weights on photos of one product range
  so generation knows it. Good at scale (section 8), but it needs training data per product.
- Qwen-Image-Edit-2511 (instruction-based image editing, "replace the floor with this"):
  powerful, but a ~20B-parameter model. That's too heavy for a 16 GB laptop, slower, and
  still not guaranteed exact. A good candidate for the quality-check step or a premium tier.

**Why local models.** Customer room photos are private (they show the inside of homes).
Local inference means no third-party API sees them, cost is fixed hardware rather than
per-image fees, and we control versions. Licences (checked during the build):
**SegFormer weights: NVIDIA Source Code License, "non-commercially… research or
evaluation purposes only"**. Fine for this demo, *not* for commercial production; it would need
a permissively licensed segmentation model (verify the licence) or our own model trained on
in-house room photos. YOLOv8 (**AGPL-3.0**: commercial use needs an Ultralytics licence or
open-sourcing the service). SD 1.5 inpainting (CreativeML
OpenRAIL-M, commercial use allowed with use restrictions), ControlNet v1.1 (OpenRAIL),
Depth Anything **V2 Small** (Apache-2.0, unlike V2-Base/Large which are CC-BY-NC). I chose
Small deliberately.

---

## 5. Concepts in plain English (and where they are in my code)

**Diffusion and latent space.** The model learns to remove noise from an image step by
step. It doesn't work on pixels but in a compressed *latent* (for SD 1.5, a 512×512×3
image becomes 64×64×4). That's much cheaper. My 768×576 inputs become 96×72×4 latents.

**VAE.** The encoder/decoder between pixels and latents. `InpaintModelConditioning`
encodes my image with the VAE. `VAEDecode` (node "DECODE") turns the result back into
pixels. VAE encoding is lossy, which is one reason I paste back only inside the mask.

**Text encoder.** CLIP ViT-L turns the prompt into vectors the UNet attends to. Nodes
"POSITIVE" / "NEGATIVE" (`CLIPTextEncode`).

**CFG (classifier-free guidance).** Each step, the model predicts with the prompt and
with the negative prompt, and pushes the result away from the negative:
`out = neg + cfg·(pos − neg)`. I use `cfg=6.0`. Higher = follows the prompt more but
looks over-cooked.

**Sampler / scheduler / steps / seed.** The sampler is the algorithm that takes the
denoising steps (`dpmpp_2m`). The scheduler decides the noise level at each step
(`karras` spends more steps at low noise). Steps = how many (20). Seed = the starting
random noise, so the same seed gives the same image (`seed` is a client parameter, default 42).

**Denoise.** The fraction of the noise schedule actually run. 0.35 = start from my image
plus a little noise and run only the last 35% of the schedule. See section 4.

**Inpainting vs img2img.** img2img changes the whole image. Inpainting changes only the
masked area. An *inpainting checkpoint* has a UNet with **9 input channels** (4 latent +
4 masked-image latent + 1 mask) instead of 4. I verified this: `input_blocks.0.0.weight`
has shape `[320, 9, 3, 3]`. `InpaintModelConditioning` feeds those extra channels, and
`noise_mask=true` stops changes leaking outside the mask.

**ControlNet.** A trainable copy of the UNet's encoder that takes an extra image
(here a depth map) and adds its features to the UNet. That way generation follows the
structure. Node "CONTROLNET_APPLY": `strength=0.8`, active for the whole schedule.

**ComfyUI UI-JSON vs API-JSON.** API format = `{id: {class_type, inputs, _meta}}`, the
minimum needed to run, and what `POST /prompt` takes. UI format = nodes with positions,
a links table and ordered `widgets_values`, which is what the canvas saves. I keep both.
`scripts/api_to_ui.py` converts using `/object_info`, and I verified the round trip:
loading the UI file and calling `app.graphToPrompt()` gave back the identical API graph.

**ComfyUI REST + WebSocket flow.** See section 2, step 7. Key detail: connect the
WebSocket *before* queueing. Messages carry `prompt_id`, so I ignore other clients' jobs.
Binary frames are preview images and get skipped.

**Custom node structure** (`custom_nodes/msi_nodes/__init__.py`):
`INPUT_TYPES()` (a classmethod returning `{"required": {"mask": ("MASK",), "grow_px":
("INT", {...})}}`), `RETURN_TYPES = ("MASK",)`, `FUNCTION = "run"` (the method name
ComfyUI calls), the method returns a **tuple**, and `NODE_CLASS_MAPPINGS` /
`NODE_DISPLAY_NAME_MAPPINGS` register it. Tensors: IMAGE = `[B, H, W, C]` float 0–1
(channels last!), MASK = `[B, H, W]` float 0–1. My node grows with `max_pool2d`
(dilation), shrinks with `-max_pool2d(-x)`, and feathers with a separable Gaussian.

**VRAM maths.** Memory for weights = parameters × bytes per parameter (fp32 = 4,
fp16/bf16 = 2, fp8 = 1).
- SD 1.5 UNet ≈ 860M params × 2 B ≈ **1.7 GB**; CLIP text encoder ≈ 123M × 2 ≈ 0.25 GB;
  VAE ≈ 84M × 2 ≈ 0.17 GB; depth ControlNet ≈ 361M × 2 ≈ **0.72 GB** (matches the file
  size). Total ≈ 2.9 GB of weights, plus activations, which grow with resolution
  (attention cost grows with the square of the number of latent tokens). That's why I cap
  at 768 px.
- SDXL UNet ≈ 2.6B × 2 ≈ 5.1 GB + text encoders ≈ 1.6 GB, which is why I chose SD 1.5
  for a 16 GB shared-memory laptop.
- Flags (checked against this ComfyUI version's `--help`): `--highvram` / `--gpu-only`
  keep models on the GPU. `--novram` is the last resort. `--reserve-vram N` leaves N GB
  for other apps. `--fp8_e4m3fn-unet` stores the UNet in 1 byte/param. `--cpu-vae` runs
  the VAE on the CPU. **Important nuance:** recent ComfyUI uses *dynamic VRAM* by default
  (it offloads weights automatically), and `--lowvram` now only moves the text encoders
  to the CPU. Old tutorials describe `--lowvram` as splitting the UNet; that's outdated.
- On my Mac, ComfyUI reports "vram state: SHARED": Apple Silicon has one unified memory
  pool. The log shows it partially unloading models to fit (`Unloaded partially: 541 MB
  freed`).

---

## 6. Measured results

Hardware: **Apple M5 MacBook, 16 GB unified memory, macOS 26.6, PyTorch 2.15 on MPS.**
Data: 5 Wikimedia room photos × 4 procedural swatches = 20 floor renders.
Full table: `outputs/eval.md` (`python scripts/evaluate.py`).

| Stage | fast mode (60 warm runs, median [min–max]) | harmonise mode (20-image batch, median [min–max]) |
|---|---|---|
| segment (SegFormer + YOLO + clean-up) | 0.071 s [0.065–0.153] | 3.0 s* |
| geometry | 0.141 s | 0.157 s |
| blend | 0.060 s | 0.065 s |
| ComfyUI (SD1.5 inpaint + depth CN, 768 px, 20 steps) | n/a | 68 s [45–103]* |
| **total** | **0.27 s** | **71 s*** |

\* The harmonise batch ran while I was also using the app and Chrome on the same
16 GB shared memory, so it's slower than it would be alone. An isolated warm harmonise
run measured **35 s** (ComfyUI) / 40 s total. The first-ever run took 74 s (model loading
+ downloading Depth Anything). Cold first call in the app: 2–4 s (model load).

**Colour fidelity (CIEDE2000, swatch mean colour vs result floor mean colour, n=20):**

| | ΔE00 full (incl. lightness) | ΔE00 chroma (lightness fixed) |
|---|---|---|
| fast | 5.43 | **0.29** |
| harmonise | 6.17 | **1.15** |

How to read it: ΔE00 ≈ 1–2 is about where people start noticing a difference. "Chroma"
is the product's hue/saturation. Fast mode keeps it almost exactly (0.29), and harmonise
drifts slightly (1.15) but stays below the noticeable threshold. "Full" is larger because
the relighting deliberately darkens/brightens the floor (shadows, sunlight). Marble and
checker score worst on "full" because their mean lightness is far from the room's lighting.
Caveat: mean colour says nothing about pattern fidelity; I checked that visually.

**Test suite:** 23 pytest tests pass in ~0.6 s, no models or GPU needed.
**Offline:** fast mode verified with all outbound network blocked (macOS `sandbox-exec`).

---

## 7. Known limitations (honest)

1. **One flat floor plane.** The quad heuristic assumes one plane seen roughly
   front-on. Rooms viewed from a corner (`empty_corner.jpg`) get a pattern that doesn't
   line up with the walls. Fix: estimate vanishing points from wall/floor lines, or use
   monocular depth plus normals to fit the plane.
2. **Depth/scale is a heuristic.** Tile size is in "pixels at the front of the room",
   not centimetres. Real-world scale needs camera intrinsics or a reference object.
3. **Countertops are experimental.** SegFormer-b0 labelled the front of a kitchen island
   as "counter" in one photo and missed a wooden counter in the other. b2 didn't help. I
   excluded countertops from the demo images. Fix: depth normals to keep only horizontal
   surfaces, or SAM with a user click.
4. **Small/thin objects get painted over.** An extension cord on the floor isn't a COCO
   class, and the hole-filling step covers it. Rugs survive only because ADE20K has a
   separate "rug" class.
5. **Occlusion edges.** YOLO masks are coarse. I dilate them, so a thin line of old floor
   can remain around chair legs.
6. **Mask misses.** Glossy or reflective floor areas are sometimes not labelled floor, so
   patches of the old floor remain (e.g. near the hearth in `duncan.jpg`).
7. **Harmonise changes texture slightly.** Low denoise still alters fine grain. ΔE
   (section 6) quantifies the colour drift; pattern fidelity is checked by eye only.
8. **Licences.** The SegFormer weights are non-commercial (research/evaluation only) and YOLOv8
   is AGPL-3.0. Both are fine for a demo, but both must be replaced or licensed before
   commercial use. The diffusion side (SD 1.5 OpenRAIL-M, ControlNet, Depth Anything V2-Small
   Apache-2.0) was chosen to be commercial-friendly. The SD 1.5 inpainting file came from a
   community mirror (`genai-archive`) of the official RunwayML release.
9. **Speed on a Mac.** Harmonise takes 35–40 s per image on the M5 (MPS) when alone, and up to ~100 s when the shared memory is busy. On a CUDA GPU this
   would be a few seconds, but I haven't measured that.

---

## 8. Scaling to a product catalogue (thousands of product × room renders on one 32 GB GPU)

1. **Split the work.** Fast mode is CPU-cheap: segment each room **once** and cache the
   mask, quad and shading map (keyed by image hash). Then each product is just geometry +
   blend, ~0.2 s. 1,000 products × 100 rooms = 100k renders without touching the GPU.
2. **Headless queue.** Workers push jobs to ComfyUI via `POST /prompt` (the server has its
   own queue). Several clients each use their own `client_id`, and results are tracked by
   `prompt_id` over the WebSocket, exactly like `comfy_client.py`. Use `GET /queue` for
   back-pressure.
3. **Keep models resident.** 32 GB holds SD 1.5 (or SDXL) + ControlNet + depth easily, so
   run with `--highvram` and avoid reloading. **Group jobs by model/workflow** so the
   loaded weights are reused, and batch several images per sampler call.
4. **Speed knobs.** Fewer steps (LCM/turbo-style distilled samplers), fp8 weights,
   TensorRT/compile, and lower resolution for thumbnails.
5. **Automatic QC.** A vision-LLM (or cheaper: CLIP similarity + my ΔE check + mask
   coverage sanity checks) rejects bad renders: wrong surface, missed furniture, colour
   drift above a threshold.
6. **LoRA per product line** for generative or high-denoise cases, so the model knows each
   collection's look. Load LoRAs per job group.
7. **Ops.** Pin model files by hash, log every render's seed/params (reproducible), and
   monitor queue length and GPU memory.

---

## 9. Design Q&A

1. **Why not use YOLOv8 to find the floor?** COCO has no floor class. Floors are "stuff",
   not "things". I use SegFormer (ADE20K) for the floor and YOLO to remove furniture.
2. **Why SegFormer-b0 and not a bigger one?** Tiny (3.75M params) and fast (~0.07 s warm on MPS). I tested
   b2 on kitchens and it didn't fix the countertop errors, so the size bought nothing there.
3. **How do you get class IDs?** From `model.config.id2label`, by name, in `label_ids()`.
   Never hard-coded, so a different checkpoint doesn't silently break.
4. **Why subtract YOLO masks if SegFormer already labels chairs?** SegFormer's edges are
   soft and it often bleeds floor into thin legs. YOLO instance masks with
   `retina_masks=True` catch those. I dilate them so I never paint over furniture.
5. **What do open and close do?** Open (erode→dilate) removes specks. Close
   (dilate→erode) fills small holes. Then I drop blobs under 0.2% of the image.
6. **What is a homography?** A 3×3 matrix mapping one plane to another in perspective. I
   map a floor trapezoid to a rectangle with `cv2.getPerspectiveTransform`.
7. **How do you tile without seams?** Inverse mapping: for each pixel compute floor
   (u, v), then `mod` the tile size, and `cv2.remap` with `BORDER_WRAP`. The swatches are
   tileable because FFT-filtered noise is periodic.
8. **How do you stop moiré far away?** Render at 2× and downscale with `INTER_AREA`.
9. **How do you keep the room's lighting?** LAB L of the old floor, blurred only inside
   the mask, divided by its mean, gives a shading map that multiplies the new texture's L.
   Colour channels are untouched.
10. **Why blur, and why not L/blur(L)?** L/blur(L) is the *detail* layer, the old floor's
    grain. I want the opposite: only the slow lighting. The blur size is a trade-off between
    sharp contact shadows and ghosting of the old pattern.
11. **Why clip the shading at 1.35?** White marble on a sunny floor blew out to pure
    white at 1.8. I found it in the demo images and lowered the cap.
12. **What does harmonise add?** Photographic grain and natural edges/shadows, via
    low-denoise inpainting with depth ControlNet. The product layout stays.
13. **Why depth ControlNet?** It locks the 3D layout. Canny would lock in texture edges and
    fight the harmonisation.
14. **Why denoise 0.35?** Enough to blend, not enough to redraw the planks. 1.0 is used
    for generative mode.
15. **What's special about an inpainting checkpoint?** 9-channel UNet input (latent +
    masked-image latent + mask). I checked the tensor shape `[320, 9, 3, 3]`.
16. **How does your client know when the job is done?** A WebSocket message
    `executing` with `node: null` and our `prompt_id`. I open the socket before queueing
    to avoid a race.
17. **Why find nodes by title?** Node IDs change when you edit the graph in the canvas.
    Titles like "SAMPLER" are stable, so the workflow can evolve without code changes.
18. **What if ComfyUI is down?** `retry()` does exponential backoff (0.5, 1, 2 s), then
    raises `ConnectionError`. The app shows "use fast mode". Errors from inside ComfyUI
    (`execution_error`) are raised with the node type and message.
19. **How did you test the client without a GPU?** pytest with monkeypatched
    `requests` and a fake WebSocket that replays real message types, including a binary
    preview frame and another client's message.
20. **Walk me through your custom node.** `INPUT_TYPES`, `RETURN_TYPES=("MASK",)`,
    `FUNCTION="run"`, returns a tuple, registered in `NODE_CLASS_MAPPINGS`. Grow =
    max-pool, feather = separable Gaussian. MASK is `[B,H,W]`, IMAGE is `[B,H,W,C]` 0–1.
21. **How much VRAM does your workflow need?** ≈2.9 GB of fp16 weights plus activations.
    Params × bytes: UNet 860M×2 ≈ 1.7 GB, ControlNet ≈ 0.72 GB.
22. **What does `--lowvram` do?** In the current ComfyUI, with dynamic VRAM on by default,
    almost nothing: it moves text encoders to the CPU. Offloading is automatic. `--novram`
    and `--reserve-vram` still exist. On my Mac the memory is shared.
23. **How do you measure quality?** CIEDE2000 between the swatch's mean colour and the
    result floor's mean colour (full, and with lightness fixed), mask coverage, timings.
    Pattern fidelity is checked visually; I'm honest that ΔE on means doesn't measure pattern.
24. **Biggest limitation?** One-plane quad heuristic and weak countertop segmentation.
    Next steps: vanishing-point estimation and depth-normal filtering or SAM with a click.
25. **Hardest bug?** ComfyUI refused the SD 1.5 inpainting checkpoint: "Could not detect
    model type". The file loaded fine as safetensors, so I read its header. All 1,145 keys
    started with `state_dict.`, because whoever converted the community mirror flattened the
    original pickle `{"state_dict": {...}}` into the key names. ComfyUI identifies models by
    key names like `model.diffusion_model.input_blocks...`, so detection failed. I wrote
    `scripts/fix_checkpoint_keys.py` to strip the prefix (weights unchanged) and confirmed the
    9-channel inpainting UNet. Lesson: when a model "won't load", inspect the keys and
    shapes before blaming the framework.
    (Smaller real ones: macOS's default Python 3.15 was too new for PyTorch, so I used a 3.12
    venv. Bare `pytest` collected ComfyUI's own 138 tests and errored, fixed with `pytest.ini`.)
