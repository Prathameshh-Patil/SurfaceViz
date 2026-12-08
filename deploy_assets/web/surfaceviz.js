/* SurfaceViz fast mode, running fully in the browser.
 *
 * A port of surfaceviz/segment.py + geometry.py + blend.py. Models run with
 * onnxruntime-web (WASM); everything else is plain JS on typed arrays.
 * The photo never leaves the visitor's device.
 *
 * Differences from the Python pipeline (measured in docs/WEB_DEMO.md):
 *  - resizing uses the browser canvas instead of PIL/OpenCV, so model inputs differ slightly;
 *  - the floor decision upsamples (floor logit - best other logit) instead of all 150 logits;
 *  - YOLO mask edges are thresholded on interpolated logits instead of interpolated sigmoids.
 */
(function () {
  "use strict";
  const SV = {};
  let segSess = null, yoloSess = null, labels = null;

  // ---------------------------------------------------------------- loading
  SV.load = async function (base = "web/", onStatus = () => {}) {
    if (segSess) return;
    base = new URL(base, location.href).href;   // import() needs an absolute URL, fetch() doesn't
    ort.env.wasm.wasmPaths = base + "vendor/ort/";
    ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
    labels = await (await fetch(base + "models/labels.json")).json();
    onStatus("Loading SegFormer (15 MB)…");
    segSess = await ort.InferenceSession.create(base + "models/segformer_b0_ade.onnx", { executionProviders: ["wasm"] });
    onStatus("Loading YOLOv8n-seg (14 MB)…");
    yoloSess = await ort.InferenceSession.create(base + "models/yolov8n_seg.onnx", { executionProviders: ["wasm"] });
    onStatus("Models ready");
  };

  // ---------------------------------------------------------------- image helpers
  function canvas(w, h) { const c = document.createElement("canvas"); c.width = w; c.height = h; return c; }
  function toImageData(src, w, h) {
    const c = canvas(w, h), g = c.getContext("2d", { willReadFrequently: true });
    g.imageSmoothingEnabled = true; g.imageSmoothingQuality = "high";
    g.drawImage(src, 0, 0, w, h);
    return g.getImageData(0, 0, w, h);
  }
  SV.limitSize = function (img, maxSide) {
    const w0 = img.naturalWidth || img.width, h0 = img.naturalHeight || img.height;
    const s = Math.min(1, maxSide / Math.max(w0, h0));
    return toImageData(img, s < 1 ? Math.floor(w0 * s) : w0, s < 1 ? Math.floor(h0 * s) : h0);
  };

  // ---------------------------------------------------------------- step 1: SegFormer surface mask
  async function segLogits(rgba, w, h) {
    const S = labels.segformer.size, mean = labels.segformer.mean, std = labels.segformer.std;
    const small = toImageData(rgbaToCanvas(rgba, w, h), S, S).data;
    const x = new Float32Array(3 * S * S);
    for (let i = 0; i < S * S; i++)
      for (let c = 0; c < 3; c++) x[c * S * S + i] = (small[i * 4 + c] / 255 - mean[c]) / std[c];
    const out = await segSess.run({ pixel_values: new ort.Tensor("float32", x, [1, 3, S, S]) });
    const [, C, lh, lw] = out.logits.dims;
    return { L: out.logits.data, C, lh, lw };
  }
  // pixels whose best class is in `ids`: upsample (best in-set logit - best other logit)
  function classMask(seg, ids, w, h) {
    const { L, C, lh, lw } = seg, n = lh * lw, set = new Set(ids), margin = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      let bi = -Infinity, bo = -Infinity;
      for (let c = 0; c < C; c++) { const v = L[c * n + i]; if (set.has(c)) { if (v > bi) bi = v; } else if (v > bo) bo = v; }
      margin[i] = bi - bo;
    }
    const up = resizeBilinear(margin, lw, lh, w, h); // align_corners=False, like F.interpolate
    const m = new Uint8Array(w * h);
    for (let i = 0; i < w * h; i++) m[i] = up[i] > 0 ? 1 : 0;
    return m;
  }
  function labelAt(seg, fx, fy) {                   // argmax class at a point (fractions 0..1)
    const { L, C, lh, lw } = seg, n = lh * lw;
    const i = Math.min(lh - 1, Math.floor(fy * lh)) * lw + Math.min(lw - 1, Math.floor(fx * lw));
    let best = 0; for (let c = 1; c < C; c++) if (L[c * n + i] > L[best * n + i]) best = c;
    return best;
  }

  function rgbaToCanvas(rgba, w, h) {
    const c = canvas(w, h); c.getContext("2d").putImageData(new ImageData(new Uint8ClampedArray(rgba), w, h), 0, 0); return c;
  }

  function resizeBilinear(src, sw, sh, dw, dh) {
    const out = new Float32Array(dw * dh), sx = sw / dw, sy = sh / dh;
    for (let y = 0; y < dh; y++) {
      let fy = (y + 0.5) * sy - 0.5; if (fy < 0) fy = 0;
      const y0 = Math.min(Math.floor(fy), sh - 1), y1 = Math.min(y0 + 1, sh - 1), ty = fy - y0;
      for (let x = 0; x < dw; x++) {
        let fx = (x + 0.5) * sx - 0.5; if (fx < 0) fx = 0;
        const x0 = Math.min(Math.floor(fx), sw - 1), x1 = Math.min(x0 + 1, sw - 1), tx = fx - x0;
        const a = src[y0 * sw + x0], b = src[y0 * sw + x1], c = src[y1 * sw + x0], d = src[y1 * sw + x1];
        out[y * dw + x] = (a * (1 - tx) + b * tx) * (1 - ty) + (c * (1 - tx) + d * tx) * ty;
      }
    }
    return out;
  }

  // ---------------------------------------------------------------- step 2: YOLOv8-seg occluders
  async function yoloRaw(rgba, w, h) {
    const Y = labels.yolo, S = Y.imgsz;
    // letterbox exactly like ultralytics: keep aspect, pad with grey 114, centre
    const r = Math.min(S / h, S / w), nw = Math.round(w * r), nh = Math.round(h * r);
    const left = Math.round((S - nw) / 2 - 0.1), top = Math.round((S - nh) / 2 - 0.1);
    const c = canvas(S, S), g = c.getContext("2d", { willReadFrequently: true });
    g.fillStyle = "rgb(114,114,114)"; g.fillRect(0, 0, S, S);
    g.imageSmoothingEnabled = true; g.imageSmoothingQuality = "high";
    g.drawImage(rgbaToCanvas(rgba, w, h), left, top, nw, nh);
    const px = g.getImageData(0, 0, S, S).data, x = new Float32Array(3 * S * S);
    for (let i = 0; i < S * S; i++) for (let k = 0; k < 3; k++) x[k * S * S + i] = px[i * 4 + k] / 255;
    const out = await yoloSess.run({ images: new ort.Tensor("float32", x, [1, 3, S, S]) });
    return { o0: out.output0.data, A: out.output0.dims[2], protos: out.output1.data, pdims: out.output1.dims, r, left, top };
  }
  function occluderMask(raw, w, h, wantedIds) {
    const Y = labels.yolo, S = Y.imgsz, NC = Y.num_classes;
    const { o0, A, protos, r, left, top } = raw, [, NM, ph, pw] = raw.pdims;
    const wanted = new Set(wantedIds);

    // candidates: best class per anchor (multi_label=False), conf > 0.25, then class-aware NMS
    const cands = [];
    for (let a = 0; a < A; a++) {
      let best = -1, conf = 0;
      for (let k = 0; k < NC; k++) { const v = o0[(4 + k) * A + a]; if (v > conf) { conf = v; best = k; } }
      if (conf <= Y.conf || !wanted.has(best)) continue;
      const cx = o0[a], cy = o0[A + a], bw = o0[2 * A + a], bh = o0[3 * A + a];
      cands.push({ a, cls: best, conf, x1: cx - bw / 2, y1: cy - bh / 2, x2: cx + bw / 2, y2: cy + bh / 2 });
    }
    cands.sort((p, q) => q.conf - p.conf);
    const keep = [];
    for (const d of cands) {
      if (keep.length >= 300) break;
      if (keep.every(k => k.cls !== d.cls || iou(k, d) <= Y.iou)) keep.push(d);
    }

    const union = new Uint8Array(w * h), dets = [];
    for (const d of keep) {
      const coef = new Float32Array(NM);
      for (let m = 0; m < NM; m++) coef[m] = o0[(4 + NC + m) * A + d.a];
      // box back to original image coordinates
      const bx1 = Math.max(0, (d.x1 - left) / r), by1 = Math.max(0, (d.y1 - top) / r);
      const bx2 = Math.min(w, (d.x2 - left) / r), by2 = Math.min(h, (d.y2 - top) / r);
      // mask logits on the 160x160 proto grid, sampled bilinearly at each pixel in the box
      const ml = new Float32Array(ph * pw);
      for (let i = 0; i < ph * pw; i++) { let s = 0; for (let m = 0; m < NM; m++) s += coef[m] * protos[m * ph * pw + i]; ml[i] = s; }
      const sc = pw / S;
      for (let y = Math.floor(by1); y < Math.ceil(by2); y++) {
        for (let xx = Math.floor(bx1); xx < Math.ceil(bx2); xx++) {
          const lx = ((xx + 0.5) * r + left) * sc - 0.5, ly = ((y + 0.5) * r + top) * sc - 0.5;
          if (sampleBilinear(ml, pw, ph, lx, ly) > 0) union[y * w + xx] = 1;
        }
      }
      dets.push([Y.names[d.cls], Math.round(d.conf * 1000) / 1000]);
    }
    return { mask: union, dets };
  }
  function iou(a, b) {
    const ix = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1)), iy = Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
    const inter = ix * iy, u = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
    return u > 0 ? inter / u : 0;
  }
  function sampleBilinear(src, sw, sh, fx, fy) {
    fx = Math.max(0, Math.min(sw - 1, fx)); fy = Math.max(0, Math.min(sh - 1, fy));
    const x0 = Math.floor(fx), y0 = Math.floor(fy), x1 = Math.min(x0 + 1, sw - 1), y1 = Math.min(y0 + 1, sh - 1);
    const tx = fx - x0, ty = fy - y0;
    return (src[y0 * sw + x0] * (1 - tx) + src[y0 * sw + x1] * tx) * (1 - ty) + (src[y1 * sw + x0] * (1 - tx) + src[y1 * sw + x1] * tx) * ty;
  }

  // ---------------------------------------------------------------- binary morphology (OpenCV-compatible kernels)
  function ellipseHalfWidths(k) {          // cv2.getStructuringElement(MORPH_ELLIPSE, (k, k))
    const r = Math.floor(k / 2), hw = [];
    for (let dy = -r; dy <= r; dy++) hw.push(Math.round(Math.sqrt(r * r - dy * dy)));
    return { r, hw };
  }
  function dilate(m, w, h, kernel) {       // kernel: {r, hw[]}; outside the image counts as 0
    const { r, hw } = kernel, out = new Uint8Array(w * h);
    const widths = [...new Set(hw)], H = {};
    const pre = new Int32Array(w + 1);
    for (const hwid of widths) {
      const Hm = new Uint8Array(w * h);
      for (let y = 0; y < h; y++) {
        const row = y * w; pre[0] = 0;
        for (let x = 0; x < w; x++) pre[x + 1] = pre[x] + m[row + x];
        for (let x = 0; x < w; x++) {
          const a = Math.max(0, x - hwid), b = Math.min(w, x + hwid + 1);
          Hm[row + x] = pre[b] - pre[a] > 0 ? 1 : 0;
        }
      }
      H[hwid] = Hm;
    }
    for (let i = 0; i < hw.length; i++) {
      const dy = i - r, Hm = H[hw[i]];
      for (let y = Math.max(0, -dy); y < Math.min(h, h - dy); y++) {
        const dst = y * w, src = (y + dy) * w;
        for (let x = 0; x < w; x++) if (Hm[src + x]) out[dst + x] = 1;
      }
    }
    return out;
  }
  function invert(m) { const o = new Uint8Array(m.length); for (let i = 0; i < m.length; i++) o[i] = m[i] ? 0 : 1; return o; }
  function erode(m, w, h, k) { return invert(dilate(invert(m), w, h, k)); } // outside counts as 1, like OpenCV
  function squareKernel(k) { const r = Math.floor(k / 2); return { r, hw: Array(2 * r + 1).fill(r) }; }

  function removeSmall(m, w, h, minArea) {  // 8-connected components
    const lab = new Int32Array(w * h), keep = new Uint8Array(w * h), stack = new Int32Array(w * h);
    let id = 0;
    for (let s = 0; s < w * h; s++) {
      if (!m[s] || lab[s]) continue;
      id++; let sp = 0, n = 0; stack[sp++] = s; lab[s] = id; const pix = [];
      while (sp) {
        const p = stack[--sp]; pix.push(p); n++;
        const py = (p / w) | 0, pxx = p - py * w;
        for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
          const yy = py + dy, xx = pxx + dx;
          if (yy < 0 || yy >= h || xx < 0 || xx >= w) continue;
          const q = yy * w + xx; if (m[q] && !lab[q]) { lab[q] = id; stack[sp++] = q; }
        }
      }
      if (n >= minArea) for (const p of pix) keep[p] = 1;
    }
    return keep;
  }

  // the 8-connected region containing pixel `idx` (or the nearest mask pixel if idx is outside)
  function componentAt(m, w, h, idx) {
    if (!m[idx]) {
      const cx = idx % w, cy = (idx / w) | 0; let best = -1, bd = Infinity;
      for (let i = 0; i < w * h; i++) if (m[i]) { const d = (i % w - cx) ** 2 + (((i / w) | 0) - cy) ** 2; if (d < bd) { bd = d; best = i; } }
      if (best < 0) return new Uint8Array(w * h);
      idx = best;
    }
    const out = new Uint8Array(w * h), stack = new Int32Array(w * h); let sp = 0;
    stack[sp++] = idx; out[idx] = 1;
    while (sp) {
      const p = stack[--sp], py = (p / w) | 0, px = p - py * w;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const yy = py + dy, xx = px + dx; if (yy < 0 || yy >= h || xx < 0 || xx >= w) continue;
        const q = yy * w + xx; if (m[q] && !out[q]) { out[q] = 1; stack[sp++] = q; }
      }
    }
    return out;
  }

  // clean_mask(open 5, close 15, min_area 0.2 %, grow 2) from segment.py
  function cleanMask(m, w, h, grow = 2) {
    const k5 = ellipseHalfWidths(5), k15 = ellipseHalfWidths(15);
    let x = dilate(erode(m, w, h, k5), w, h, k5);            // open
    x = erode(dilate(x, w, h, k15), w, h, k15);              // close
    x = removeSmall(x, w, h, 0.002 * w * h);
    if (grow > 0) x = dilate(x, w, h, ellipseHalfWidths(2 * grow + 1));
    return x;
  }

  // ---------------------------------------------------------------- Gaussian blur (OpenCV kernel sizes, reflect-101 border)
  function gaussKernel(sigma, ksize) {
    if (!ksize) ksize = (Math.round(sigma * 4 * 2 + 1)) | 1;
    const r = (ksize - 1) / 2, k = new Float32Array(ksize); let s = 0;
    for (let i = 0; i < ksize; i++) { k[i] = Math.exp(-((i - r) ** 2) / (2 * sigma * sigma)); s += k[i]; }
    for (let i = 0; i < ksize; i++) k[i] /= s;
    return k;
  }
  function reflect101(i, n) { if (n === 1) return 0; while (i < 0 || i >= n) { if (i < 0) i = -i; if (i >= n) i = 2 * n - 2 - i; } return i; }
  function blur(src, w, h, k) {
    const r = (k.length - 1) / 2, tmp = new Float32Array(w * h), out = new Float32Array(w * h);
    for (let y = 0; y < h; y++) {
      const row = y * w;
      for (let x = 0; x < w; x++) {
        let s = 0;
        if (x >= r && x < w - r) for (let i = -r; i <= r; i++) s += k[i + r] * src[row + x + i];
        else for (let i = -r; i <= r; i++) s += k[i + r] * src[row + reflect101(x + i, w)];
        tmp[row + x] = s;
      }
    }
    for (let y = 0; y < h; y++) {
      const inner = y >= r && y < h - r;
      for (let x = 0; x < w; x++) {
        let s = 0;
        if (inner) for (let i = -r; i <= r; i++) s += k[i + r] * tmp[(y + i) * w + x];
        else for (let i = -r; i <= r; i++) s += k[i + r] * tmp[reflect101(y + i, h) * w + x];
        out[y * w + x] = s;
      }
    }
    return out;
  }
  function feather(m, w, h, px = 4) {      // segment.feather: GaussianBlur((2px+1)^2, sigma px/2)
    const a = new Float32Array(w * h); for (let i = 0; i < w * h; i++) a[i] = m[i];
    return blur(a, w, h, gaussKernel(px / 2, 2 * px + 1));
  }

  // ---------------------------------------------------------------- geometry.py
  function percentile(sorted, p) {         // numpy 'linear'
    const pos = (sorted.length - 1) * p / 100, lo = Math.floor(pos), hi = Math.ceil(pos);
    return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
  }
  function estimateFloorQuad(m, w, h, bandFrac = 0.04, minRatio = 0.30, maxRatio = 0.95) {
    const ys = [], xs = [];
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (m[y * w + x]) { ys.push(y); xs.push(x); }
    if (!ys.length) throw new Error("No floor found in this photo.");
    const sy = Float64Array.from(ys).sort();
    let yTop = percentile(sy, 2); const yBot = percentile(sy, 99.5);
    if (yBot - yTop < 10) yTop = Math.max(0, yBot - 10);
    const band = Math.max(3, Math.floor(bandFrac * (yBot - yTop)));
    const extent = (y0, y1) => {
      let sel = []; for (let i = 0; i < ys.length; i++) if (ys[i] >= y0 && ys[i] <= y1) sel.push(xs[i]);
      if (!sel.length) sel = xs.slice();
      const s = Float64Array.from(sel).sort(); return [percentile(s, 2), percentile(s, 98)];
    };
    const [blx, brx] = extent(yBot - band, yBot), [tlx, trx] = extent(yTop, yTop + band);
    const wb = Math.max(brx - blx, 1), wt = Math.max(trx - tlx, 1);
    const ratio = Math.min(maxRatio, Math.max(minRatio, wt / wb));
    const cx = (tlx + trx) / 2, half = wb * ratio / 2;
    return [[blx, yBot], [brx, yBot], [cx + half, yTop], [cx - half, yTop]];
  }
  function perspectiveTransform(src, dst) { // cv2.getPerspectiveTransform: solve 8x8
    const A = [], b = [];
    for (let i = 0; i < 4; i++) {
      const [x, y] = src[i], [u, v] = dst[i];
      A.push([x, y, 1, 0, 0, 0, -x * u, -y * u]); b.push(u);
      A.push([0, 0, 0, x, y, 1, -x * v, -y * v]); b.push(v);
    }
    const n = 8;
    for (let c = 0; c < n; c++) {
      let p = c; for (let r = c + 1; r < n; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
      [A[c], A[p]] = [A[p], A[c]]; [b[c], b[p]] = [b[p], b[c]];
      for (let r = 0; r < n; r++) if (r !== c) {
        const f = A[r][c] / A[c][c]; for (let k = c; k < n; k++) A[r][k] -= f * A[c][k]; b[r] -= f * b[c];
      }
    }
    const hv = b.map((v, i) => v / A[i][i]);
    return [hv[0], hv[1], hv[2], hv[3], hv[4], hv[5], hv[6], hv[7], 1];
  }
  function floorHomography(quad, depthScale = 1) {
    const [bl, br, tr, tl] = quad;
    const wb = Math.hypot(br[0] - bl[0], br[1] - bl[1]), wt = Math.hypot(tr[0] - tl[0], tr[1] - tl[1]);
    const hq = Math.abs(bl[1] - tl[1]);
    const r = Math.min(0.999, Math.max(1e-3, wt / Math.max(wb, 1e-6)));
    const depth = hq * Math.log(1 / r) / (1 - r) * depthScale;
    return perspectiveTransform(quad, [[0, depth], [wb, depth], [wb, 0], [0, 0]]);
  }
  // render_floor_texture, but only where alpha > 0 (other pixels are never shown)
  function renderFloorTexture(sw, swW, swH, quad, w, h, alpha, tilePx, rotDeg, ss = 2) {
    const H = floorHomography(quad.map(([x, y]) => [x * ss, y * ss]));
    const t = rotDeg * Math.PI / 180, ct = Math.cos(t), st = Math.sin(t), scale = swW / tilePx;
    const out = new Float32Array(w * h * 3);
    const mod = (a, n) => ((a % n) + n) % n;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      const o = y * w + x; if (alpha[o] <= 0) continue;
      let R = 0, G = 0, B = 0;
      for (let j = 0; j < ss; j++) for (let i = 0; i < ss; i++) {
        const X = x * ss + i, Yy = y * ss + j;
        let d = H[6] * X + H[7] * Yy + H[8]; if (Math.abs(d) < 1e-6) d = 1e-6;
        const u = (H[0] * X + H[1] * Yy + H[2]) / d / ss, v = (H[3] * X + H[4] * Yy + H[5]) / d / ss;
        const ur = ct * u + st * v, vr = -st * u + ct * v;
        const mx = mod(ur * scale, swW), my = mod(vr * scale, swH);
        const x0 = Math.floor(mx), y0 = Math.floor(my), x1 = (x0 + 1) % swW, y1 = (y0 + 1) % swH;
        const tx = mx - x0, ty = my - y0;
        const p00 = (y0 * swW + x0) * 4, p10 = (y0 * swW + x1) * 4, p01 = (y1 * swW + x0) * 4, p11 = (y1 * swW + x1) * 4;
        R += (sw[p00] * (1 - tx) + sw[p10] * tx) * (1 - ty) + (sw[p01] * (1 - tx) + sw[p11] * tx) * ty;
        G += (sw[p00 + 1] * (1 - tx) + sw[p10 + 1] * tx) * (1 - ty) + (sw[p01 + 1] * (1 - tx) + sw[p11 + 1] * tx) * ty;
        B += (sw[p00 + 2] * (1 - tx) + sw[p10 + 2] * tx) * (1 - ty) + (sw[p01 + 2] * (1 - tx) + sw[p11 + 2] * tx) * ty;
      }
      const n = ss * ss; out[o * 3] = R / n; out[o * 3 + 1] = G / n; out[o * 3 + 2] = B / n;
    }
    return out;
  }

  // ---------------------------------------------------------------- blend.py (OpenCV 8-bit LAB conventions)
  const lin = new Float32Array(256);
  for (let i = 0; i < 256; i++) { const c = i / 255; lin[i] = c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; }
  const f = t => t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116;
  function rgbToLab(r, g, b) {             // returns L in 0..255 (OpenCV 8-bit scale), a/b offset by 128
    const R = lin[r], G = lin[g], B = lin[b];
    const X = (0.412453 * R + 0.357580 * G + 0.180423 * B) / 0.950456;
    const Y = 0.212671 * R + 0.715160 * G + 0.072169 * B;
    const Z = (0.019334 * R + 0.119193 * G + 0.950227 * B) / 1.088754;
    const fx = f(X), fy = f(Y), fz = f(Z);
    const L = Y > 0.008856 ? 116 * fy - 16 : 903.3 * Y;
    return [L * 255 / 100, 500 * (fx - fy) + 128, 200 * (fy - fz) + 128];
  }
  function labToRgb(L8, a8, b8) {
    const L = L8 * 100 / 255, a = a8 - 128, b = b8 - 128;
    const fy = (L + 16) / 116, fx = fy + a / 500, fz = fy - b / 200;
    const inv = t => t ** 3 > 0.008856 ? t ** 3 : (t - 16 / 116) / 7.787;
    const X = inv(fx) * 0.950456, Y = L > 7.9996 ? fy ** 3 : L / 903.3, Z = inv(fz) * 1.088754;
    let R = 3.240479 * X - 1.53715 * Y - 0.498535 * Z, G = -0.969256 * X + 1.875991 * Y + 0.041556 * Z, B = 0.055648 * X - 0.204043 * Y + 1.057311 * Z;
    const g = c => { c = Math.max(0, Math.min(1, c)); return Math.round(255 * (c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055)); };
    return [g(R), g(G), g(B)];
  }

  // ---------------------------------------------------------------- full fast pipeline
  // model outputs for the last image, so picking a surface or changing the swatch doesn't re-run the models
  const cache = { key: null, seg: null, yolo: null };

  /* opts.picks = [{fx, fy}, …]: replace the surfaces under these points (fractions of width/height)
     instead of the automatic floor; several clicks add up (a surface the model split into two labels). SegFormer sometimes labels a countertop "floor" (or the
     other way round); the user's click decides which region is meant. */
  SV.run = async function (roomImg, swatchImg, opts = {}) {
    const o = Object.assign({ tilePx: 220, rotation: 0, strength: 1.0, featherPx: 4, maxSide: 1024, useYolo: true,
                              picks: null, cacheKey: null }, opts);
    const picks = o.picks && o.picks.length ? o.picks : null;
    const T = {}, t0 = () => performance.now();
    let t = t0();
    const room = SV.limitSize(roomImg, o.maxSide), w = room.width, h = room.height, px = room.data;
    const sw = toImageData(swatchImg, swatchImg.naturalWidth || swatchImg.width, swatchImg.naturalHeight || swatchImg.height);

    const key = o.cacheKey ? `${o.cacheKey}|${w}x${h}` : null;
    if (!key || key !== cache.key) {
      cache.seg = await segLogits(px, w, h);
      cache.yolo = o.useYolo ? await yoloRaw(px, w, h) : null;
      cache.key = key;
    }
    let occIds = labels.yolo.occluder_ids, surfaces = ["floor"];
    if (picks) {
      // a picked counter is often detected as "dining table"; don't subtract the surface itself
      occIds = labels.yolo.any_surface_occluder_ids.filter(i => labels.yolo.names[i] !== "dining table");
    }
    const occ = cache.yolo ? occluderMask(cache.yolo, w, h, occIds) : { mask: new Uint8Array(w * h), dets: [] };
    const occD = occ.mask.some(v => v) ? dilate(occ.mask, w, h, squareKernel(5)) : occ.mask;
    const surfaceFor = ids => {
      const raw = classMask(cache.seg, ids, w, h);
      let m = new Uint8Array(w * h); for (let i = 0; i < w * h; i++) m[i] = raw[i] && !occD[i] ? 1 : 0;
      m = cleanMask(m, w, h, 2);
      for (let i = 0; i < w * h; i++) if (occD[i]) m[i] = 0;
      return m;
    };
    let mask;
    if (!picks) mask = surfaceFor(labels.segformer.floor_ids);
    else {
      mask = new Uint8Array(w * h); surfaces = [];
      const groups = [labels.segformer.floor_ids, labels.segformer.countertop_ids];
      for (const pk of picks) {
        const c = labelAt(cache.seg, pk.fx, pk.fy), ids = groups.find(g => g.includes(c)) || [c];
        const pxi = Math.min(w - 1, Math.floor(pk.fx * w)), pyi = Math.min(h - 1, Math.floor(pk.fy * h));
        if (occD[pyi * w + pxi]) throw new Error("That spot is an object, not a surface. Click the floor or counter itself.");
        const comp = componentAt(surfaceFor(ids), w, h, pyi * w + pxi);
        for (let i = 0; i < w * h; i++) if (comp[i]) mask[i] = 1;
        const nm = labels.segformer.names[c]; if (!surfaces.includes(nm)) surfaces.push(nm);
      }
    }
    T.segment = (t0() - t) / 1000; t = t0();

    let coverage = 0; for (let i = 0; i < w * h; i++) coverage += mask[i]; coverage /= w * h;
    if (!coverage) throw new Error(picks ? "No surface found at that spot." : "No floor found. Use \"Pick surface\" and click the surface to replace.");
    const alpha = feather(mask, w, h, o.featherPx);
    const quad = estimateFloorQuad(mask, w, h);
    const tex = renderFloorTexture(sw.data, sw.width, sw.height, quad, w, h, alpha, o.tilePx, o.rotation);
    T.geometry = (t0() - t) / 1000; t = t0();

    // shading map: masked blur of the room's L channel / mean L inside the mask
    const Lroom = new Float32Array(w * h), mf = new Float32Array(w * h);
    let sumL = 0, nIn = 0;
    for (let i = 0; i < w * h; i++) if (mask[i]) {
      const L = rgbToLab(px[i * 4], px[i * 4 + 1], px[i * 4 + 2])[0];
      Lroom[i] = L; mf[i] = 1; sumL += L; nIn++;
    }
    const meanL = sumL / nIn, k = gaussKernel(0.012 * Math.max(w, h));
    const num = blur(Lroom, w, h, k), den = blur(mf, w, h, k);
    const out = new Uint8ClampedArray(px);
    for (let i = 0; i < w * h; i++) {
      const a = alpha[i]; if (a <= 0) continue;
      const shade = Math.min(1.35, Math.max(0.35, (num[i] / Math.max(den[i], 1e-4)) / Math.max(meanL, 1e-3)));
      const [L, A, B] = rgbToLab(Math.round(tex[i * 3]), Math.round(tex[i * 3 + 1]), Math.round(tex[i * 3 + 2]));
      const L2 = Math.floor(Math.min(255, Math.max(0, Math.round(L) * Math.pow(shade, o.strength))));
      const [r, g, b] = labToRgb(L2, Math.round(A), Math.round(B));
      out[i * 4] = Math.floor(r * a + px[i * 4] * (1 - a));
      out[i * 4 + 1] = Math.floor(g * a + px[i * 4 + 1] * (1 - a));
      out[i * 4 + 2] = Math.floor(b * a + px[i * 4 + 2] * (1 - a));
    }
    T.blend = (t0() - t) / 1000;
    T.total = T.segment + T.geometry + T.blend;

    // overlay: cyan = floor, magenta = subtracted furniture (segment.overlay)
    const ov = new Uint8ClampedArray(px);
    for (let i = 0; i < w * h; i++) {
      if (mask[i]) { ov[i * 4] = px[i * 4] * 0.55; ov[i * 4 + 1] = px[i * 4 + 1] * 0.55 + 200 * 0.45; ov[i * 4 + 2] = px[i * 4 + 2] * 0.55 + 255 * 0.45; }
      if (occ.mask[i]) { ov[i * 4] = ov[i * 4] * 0.55 + 255 * 0.45; ov[i * 4 + 1] = ov[i * 4 + 1] * 0.55; ov[i * 4 + 2] = ov[i * 4 + 2] * 0.55 + 200 * 0.45; }
    }
    for (const k2 of Object.keys(T)) T[k2] = Math.round(T[k2] * 1000) / 1000;
    return { width: w, height: h, output: new ImageData(out, w, h), overlay: new ImageData(ov, w, h),
             mask, occluders: occ.mask, detections: occ.dets, coverage, quad, timings: T, surface: surfaces.join(" + "), picked: !!picks };
  };

  self.SurfaceVizWeb = SV;
})();
