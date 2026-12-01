"""Find the surface to replace (floor or countertop) and remove things standing on it.

Two models, two jobs:
  * SegFormer-b0 fine-tuned on ADE20K = *semantic* segmentation: gives every pixel one of
    150 classes, including "floor", "countertop", "kitchen island". This finds the surface.
  * YOLOv8n-seg trained on COCO = *instance* segmentation of 80 object classes. COCO has
    NO floor class, so YOLO can't find the floor. We use it to find furniture/objects
    and subtract them, so the new floor goes *behind* chairs, sofas, table legs etc.
Then classic OpenCV morphology cleans the mask.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEGFORMER_ID = "nvidia/segformer-b0-finetuned-ade-512-512"
YOLO_WEIGHTS = ROOT / "models" / "yolov8n-seg.pt"

# Names (not IDs) of ADE20K classes that make up each target surface.
# IDs are looked up from the model's config.id2label at load time.
TARGET_LABELS = {
    "floor": ["floor"],
    "countertop": ["countertop", "counter", "kitchen island"],
}

# COCO classes that can stand on / occlude each surface.
OCCLUDERS = {
    "floor": ["person", "chair", "couch", "potted plant", "bed", "dining table", "dog",
              "cat", "tv", "bench", "suitcase", "backpack", "handbag", "refrigerator",
              "oven", "toilet", "vase", "sports ball", "teddy bear", "book"],
    "countertop": ["bottle", "wine glass", "cup", "bowl", "vase", "potted plant", "sink",
                   "microwave", "toaster", "oven", "laptop", "book", "knife", "spoon",
                   "fork", "banana", "apple", "orange", "cell phone", "person"],
}


def get_device() -> str:
    dev = os.environ.get("SURFACEVIZ_DEVICE")
    if dev:
        return dev
    import torch
    return "mps" if torch.backends.mps.is_available() else (
        "cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class SegmentResult:
    mask: np.ndarray            # final cleaned binary mask, uint8 {0,255}, HxW
    raw_surface: np.ndarray     # SegFormer surface mask before clean-up
    occluders: np.ndarray       # union of YOLO object masks that were subtracted
    detections: list = field(default_factory=list)  # [(class_name, confidence)]

    @property
    def coverage(self) -> float:
        return float((self.mask > 0).mean())


class Segmenter:
    """Loads both models once (lazily) and keeps them in memory between requests."""

    def __init__(self, device: str | None = None):
        self.device = device or get_device()
        self._seg_model = None
        self._seg_proc = None
        self._yolo = None

    # ---------- model loading ----------
    def _load_segformer(self):
        if self._seg_model is None:
            from transformers import SegformerForSemanticSegmentation, SegformerImageProcessor
            self._seg_proc = SegformerImageProcessor.from_pretrained(SEGFORMER_ID)
            self._seg_model = SegformerForSemanticSegmentation.from_pretrained(SEGFORMER_ID)
            self._seg_model.to(self.device).eval()
        return self._seg_model, self._seg_proc

    def _load_yolo(self):
        if self._yolo is None:
            from ultralytics import YOLO, settings
            settings.update({"sync": False})  # no usage analytics: customer photos stay local
            YOLO_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
            # ultralytics downloads to the given path the first time, then reuses it
            self._yolo = YOLO(str(YOLO_WEIGHTS))
        return self._yolo

    def label_ids(self, target: str) -> list[int]:
        model, _ = self._load_segformer()
        name_to_id = {v: int(k) for k, v in model.config.id2label.items()}
        missing = [n for n in TARGET_LABELS[target] if n not in name_to_id]
        if missing:
            raise KeyError(f"labels {missing} not in SegFormer id2label")
        return [name_to_id[n] for n in TARGET_LABELS[target]]

    # ---------- step 1: semantic surface mask ----------
    def surface_mask(self, rgb: np.ndarray, target: str) -> np.ndarray:
        import torch
        model, proc = self._load_segformer()
        inputs = proc(images=rgb, return_tensors="pt").to(self.device)
        with torch.no_grad():
            logits = model(**inputs).logits            # [1, 150, H/4, W/4] at 512x512 input
        logits = torch.nn.functional.interpolate(
            logits, size=rgb.shape[:2], mode="bilinear", align_corners=False)
        labels = logits.argmax(1)[0].cpu().numpy()
        return np.isin(labels, self.label_ids(target)).astype(np.uint8) * 255

    # ---------- step 2: objects to subtract ----------
    def occluder_mask(self, rgb: np.ndarray, target: str, conf: float = 0.25):
        yolo = self._load_yolo()
        h, w = rgb.shape[:2]
        wanted = set(OCCLUDERS[target])
        # ultralytics expects BGR numpy arrays (OpenCV convention)
        res = yolo.predict(rgb[..., ::-1], conf=conf, device=self.device,
                           retina_masks=True, verbose=False)[0]
        union = np.zeros((h, w), np.uint8)
        dets = []
        if res.masks is None:
            return union, dets
        masks = res.masks.data.cpu().numpy()             # [N, H, W] in {0,1}
        for m, cls, c in zip(masks, res.boxes.cls.tolist(), res.boxes.conf.tolist()):
            name = res.names[int(cls)]
            if name not in wanted:
                continue
            if m.shape != (h, w):
                m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
            union |= (m > 0.5).astype(np.uint8) * 255
            dets.append((name, round(float(c), 3)))
        return union, dets

    # ---------- full step ----------
    def segment(self, rgb: np.ndarray, target: str = "floor", grow_px: int = 2,
                use_yolo: bool = True) -> SegmentResult:
        raw = self.surface_mask(rgb, target)
        occ, dets = (self.occluder_mask(rgb, target) if use_yolo
                     else (np.zeros_like(raw), []))
        # dilate object masks a little: YOLO masks are coarse at the edges and it is
        # better to leave a sliver of old floor than to paint over a chair leg
        occ_d = cv2.dilate(occ, np.ones((5, 5), np.uint8)) if occ.any() else occ
        mask = clean_mask(cv2.bitwise_and(raw, cv2.bitwise_not(occ_d)), grow_px=grow_px)
        mask = cv2.bitwise_and(mask, cv2.bitwise_not(occ_d))  # growing must not re-cover objects
        return SegmentResult(mask=mask, raw_surface=raw, occluders=occ, detections=dets)


# ---------- mask clean-up (pure OpenCV, unit-tested) ----------
def clean_mask(mask: np.ndarray, open_px: int = 5, close_px: int = 15,
               min_area_frac: float = 0.002, grow_px: int = 0) -> np.ndarray:
    """open = erode then dilate -> removes speckle noise.
    close = dilate then erode -> fills small holes (e.g. a sock on the floor).
    Then drop connected blobs smaller than min_area_frac of the image, then grow."""
    m = (mask > 0).astype(np.uint8) * 255
    if open_px > 0:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_px, open_px)))
    if close_px > 0:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_px, close_px)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    min_area = min_area_frac * m.size
    keep = np.zeros_like(m)
    for i in range(1, n):  # 0 = background
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            keep[lab == i] = 255
    if grow_px > 0:
        k = 2 * grow_px + 1
        keep = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return keep


def feather(mask: np.ndarray, px: int = 4) -> np.ndarray:
    """Binary mask -> soft alpha in [0,1] with a blurred edge of ~px pixels."""
    a = (mask > 0).astype(np.float32)
    if px <= 0:
        return a
    k = 2 * px + 1
    return cv2.GaussianBlur(a, (k, k), px / 2)


def overlay(rgb: np.ndarray, mask: np.ndarray, occluders: np.ndarray | None = None,
            color=(0, 200, 255), alpha: float = 0.45) -> np.ndarray:
    """Visualise: cyan = surface we will replace, magenta = objects subtracted."""
    out = rgb.astype(np.float32).copy()
    m = mask > 0
    out[m] = out[m] * (1 - alpha) + np.array(color, np.float32) * alpha
    if occluders is not None:
        o = occluders > 0
        out[o] = out[o] * (1 - alpha) + np.array([255, 0, 200], np.float32) * alpha
    return out.clip(0, 255).astype(np.uint8)
