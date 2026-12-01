"""Make the pasted texture look like it belongs in the room's light.

A flat texture pasted on a photo looks fake because it ignores the room's lighting:
window light pools, shadows under furniture, darker corners. We copy that lighting
from the ORIGINAL floor onto the NEW texture.

Working in LAB colour space: L = lightness, A/B = colour. Lighting mostly lives in L.

shading map = (blurred original L inside the mask) / (mean original L inside the mask)
  -> ~1.0 where the floor has average light, >1 in sunlight, <1 in shadow.
new L = texture L * shading ** strength

Why blurred? The original L also contains the OLD floor's pattern (wood grain, tile
grout). Blurring keeps only the slow-changing light and throws away the old pattern.
(The raw ratio L / blur(L) would be the opposite: ONLY the old pattern. That's the
detail layer, which we deliberately do not transfer.)
Small blur sigma = sharper contact shadows but more old-floor ghosting; big sigma =
cleaner texture but softer shadows. sigma is a parameter for that reason.
"""
from __future__ import annotations

import cv2
import numpy as np


def masked_blur(img: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur that only averages pixels inside the mask ('normalised convolution'),
    so bright walls next to the floor don't bleed into the floor's lighting."""
    m = (mask > 0).astype(np.float32)
    num = cv2.GaussianBlur(img * m, (0, 0), sigma)
    den = cv2.GaussianBlur(m, (0, 0), sigma)
    return num / np.maximum(den, 1e-4)


def shading_map(room_rgb: np.ndarray, mask: np.ndarray, sigma: float | None = None,
                clip=(0.35, 1.35)) -> np.ndarray:
    """Relative lighting of the original surface, HxW float32 around 1.0."""
    lab = cv2.cvtColor(room_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[..., 0]
    if sigma is None:
        sigma = 0.012 * max(room_rgb.shape[:2])  # ~15 px on a 1280 px photo
    inside = mask > 0
    if not inside.any():
        return np.ones(L.shape, np.float32)
    Lb = masked_blur(L, mask, sigma)
    mean = float(L[inside].mean())
    return np.clip(Lb / max(mean, 1e-3), *clip).astype(np.float32)


def relight(texture_rgb: np.ndarray, shading: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """Multiply the texture's L channel by the shading map. Colour (A, B) is untouched,
    so the product's colour stays faithful."""
    lab = cv2.cvtColor(texture_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] = np.clip(lab[..., 0] * np.power(shading, strength), 0, 255)
    return cv2.cvtColor(lab.astype(np.uint8), cv2.COLOR_LAB2RGB)


def composite(room_rgb: np.ndarray, new_rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Standard alpha blend: out = alpha*new + (1-alpha)*room, alpha in [0,1]."""
    a = alpha.astype(np.float32)[..., None]
    out = new_rgb.astype(np.float32) * a + room_rgb.astype(np.float32) * (1 - a)
    return out.clip(0, 255).astype(np.uint8)
