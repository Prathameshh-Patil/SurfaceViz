# SurfaceViz evaluation (measured)

Hardware: Apple M5, Darwin 26.6.2, torch 2.15.0, device=mps

Images: 5 rooms x 4 swatches = 20 floor renders, 1280x960 max side 1280.

## Timings (seconds, median [min-max])

| stage | fast mode (warm, live) | harmonise mode (from demo build) |
|---|---|---|
| segment | 0.071 [0.065-0.153] | 3.017 [0.353-4.128] |
| geometry | 0.141 [0.119-0.179] | 0.157 [0.130-0.295] |
| blend | 0.060 [0.051-0.086] | 0.065 [0.048-0.132] |
| comfyui | n/a | 68.052 [45.274-103.436] |
| total | 0.272 [0.239-0.348] | 70.947 [49.366-105.444] |

fast: 60 runs after one warm-up run. harmonise: 20 runs (first includes model loading). ComfyUI on MPS, SD1.5-inpainting fp16, 768px long side, 20 steps, denoise 0.35.

## Colour fidelity: CIEDE2000 between swatch mean colour and result floor mean colour

| room | swatch | coverage % | fast ΔE00 full | fast ΔE00 chroma | harmonise ΔE00 full | harmonise ΔE00 chroma |
|---|---|---|---|---|---|---|
| duncan | checker | 12.9 | 3.74 | 0.36 | 3.48 | 0.46 |
| duncan | grey_tiles | 12.9 | 2.15 | 0.02 | 2.96 | 1.49 |
| duncan | marble | 12.9 | 5.17 | 0.52 | 5.78 | 1.01 |
| duncan | oak_planks | 12.9 | 2.05 | 0.09 | 2.62 | 1.05 |
| empty_cord | checker | 21.3 | 7.24 | 0.33 | 6.94 | 0.67 |
| empty_cord | grey_tiles | 21.3 | 4.42 | 0.02 | 4.96 | 1.25 |
| empty_cord | marble | 21.3 | 10.10 | 0.78 | 10.47 | 0.96 |
| empty_cord | oak_planks | 21.3 | 3.81 | 0.27 | 4.35 | 0.94 |
| empty_corner | checker | 25.6 | 6.84 | 0.26 | 7.25 | 1.16 |
| empty_corner | grey_tiles | 25.6 | 4.25 | 0.02 | 4.76 | 0.92 |
| empty_corner | marble | 25.6 | 9.70 | 0.72 | 10.08 | 0.98 |
| empty_corner | oak_planks | 25.6 | 3.44 | 0.02 | 3.96 | 0.56 |
| kitchen_sustainable | checker | 9.8 | 7.77 | 0.16 | 9.58 | 0.95 |
| kitchen_sustainable | grey_tiles | 9.8 | 6.18 | 0.01 | 9.05 | 2.49 |
| kitchen_sustainable | marble | 9.8 | 10.85 | 0.53 | 12.23 | 1.24 |
| kitchen_sustainable | oak_planks | 9.8 | 5.30 | 0.17 | 7.94 | 2.09 |
| kitchen_wood | checker | 10.5 | 5.05 | 0.40 | 5.09 | 1.19 |
| kitchen_wood | grey_tiles | 10.5 | 2.15 | 0.02 | 2.60 | 1.25 |
| kitchen_wood | marble | 10.5 | 7.25 | 0.78 | 7.36 | 1.05 |
| kitchen_wood | oak_planks | 10.5 | 1.23 | 0.31 | 2.02 | 1.32 |

**Mean ΔE00 fast full: 5.43** (n=20)

**Mean ΔE00 fast chroma: 0.29** (n=20)

**Mean ΔE00 harmonise full: 6.17** (n=20)

**Mean ΔE00 harmonise chroma: 1.15** (n=20)

Notes: 'full' includes lightness, which the relighting changes on purpose (shadows, sunlight), so it is expected to be larger. 'chroma' fixes lightness and measures whether the product's hue/saturation survived. Mean colour does not measure pattern fidelity; that is checked visually.
