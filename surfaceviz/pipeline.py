"""Orchestrates one request: room photo + swatch -> visualised room. Times every stage.

Modes
  fast       : segment -> geometric placement -> relight + composite        (CPU/MPS, seconds)
  harmonise  : fast result -> low-denoise inpaint in ComfyUI w/ depth ControlNet (GPU, slower)
  generative : text-prompted inpaint of the floor in ComfyUI (no swatch needed)
"""
from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import blend, geometry
from .segment import Segmenter, feather, overlay


@dataclass
class Result:
    output: np.ndarray                 # final RGB image
    fast: np.ndarray                   # the geometric composite (== output in fast mode)
    mask: np.ndarray                   # binary surface mask used
    overlay: np.ndarray                # visualisation of the mask
    timings: dict = field(default_factory=dict)  # stage -> seconds
    detections: list = field(default_factory=list)
    coverage: float = 0.0
    quad: np.ndarray | None = None


def load_rgb(path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def save_rgb(path, rgb: np.ndarray):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def limit_size(rgb: np.ndarray, max_side: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    s = max_side / max(h, w)
    if s >= 1:
        return rgb
    return cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)


class Pipeline:
    def __init__(self, device: str | None = None, comfy_url: str = "http://127.0.0.1:8188"):
        self.segmenter = Segmenter(device)
        self.comfy_url = comfy_url
        self._comfy = None

    @property
    def comfy(self):
        if self._comfy is None:
            from .comfy_client import ComfyClient
            self._comfy = ComfyClient(self.comfy_url)
        return self._comfy

    def run(self, room: np.ndarray, swatch: np.ndarray | None, target: str = "floor",
            mode: str = "fast", tile_px: float = 200, rotation: float = 0,
            shading_strength: float = 1.0, feather_px: int = 4, max_side: int = 1280,
            denoise: float = 0.35, prompt: str | None = None, seed: int = 42) -> Result:
        timings: dict[str, float] = {}

        @contextmanager
        def timed(name):
            t0 = time.perf_counter()
            yield
            timings[name] = round(time.perf_counter() - t0, 3)

        room = limit_size(room, max_side)
        h, w = room.shape[:2]

        with timed("segment"):
            seg = self.segmenter.segment(room, target)
        if not seg.mask.any():
            raise ValueError(f"No {target} found in this photo.")

        quad = None
        if mode == "generative":
            fast = room.copy()
        else:
            if swatch is None:
                raise ValueError("fast/harmonise modes need a swatch image")
            with timed("geometry"):
                if target == "floor":
                    quad = geometry.estimate_floor_quad(seg.mask)
                    tex = geometry.render_floor_texture(swatch, quad, (h, w), tile_px, rotation)
                else:
                    tex = geometry.render_flat_texture(swatch, (h, w), tile_px, rotation)
            with timed("blend"):
                shade = blend.shading_map(room, seg.mask)
                lit = blend.relight(tex, shade, shading_strength)
                fast = blend.composite(room, lit, feather(seg.mask, feather_px))

        output = fast
        if mode in ("harmonise", "generative"):
            with timed("comfyui"):
                output = self.comfy.run_inpaint(
                    image=fast, mask=seg.mask, mode=mode, denoise=denoise,
                    prompt=prompt, seed=seed)
            if output.shape[:2] != (h, w):
                output = cv2.resize(output, (w, h), interpolation=cv2.INTER_LANCZOS4)
            # paste back only inside the (feathered) mask so walls/furniture stay pixel-exact
            output = blend.composite(room if mode == "generative" else fast, output,
                                     feather(seg.mask, feather_px))

        timings["total"] = round(sum(timings.values()), 3)
        return Result(output=output, fast=fast, mask=seg.mask,
                      overlay=overlay(room, seg.mask, seg.occluders), timings=timings,
                      detections=seg.detections, coverage=seg.coverage, quad=quad)
