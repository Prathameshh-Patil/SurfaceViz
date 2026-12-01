"""Place the real swatch onto the floor with perspective (no AI involved).

Idea: a floor is (roughly) one flat plane. A flat plane seen by a camera is related to a
flat "top-down" view of itself by a 3x3 *homography*. If we know 4 image points that
correspond to the 4 corners of a rectangle on the floor, cv2.getPerspectiveTransform
gives us that homography.

1. estimate_floor_quad(mask): guess a trapezoid on the floor from the mask shape
   (wide at the bottom of the photo = near, narrower at the top = far).
2. Map that trapezoid to a rectangle in "floor coordinates" (u, v), measured in
   swatch pixels.
3. For every image pixel, find its (u, v) with the homography and read the swatch at
   (u mod tile, v mod tile) -> infinite seamless tiling, rotated by the user's angle.
   This is the same maths as cv2.warpPerspective, done with cv2.remap so the
   pattern repeats forever instead of stopping at the swatch border.
"""
from __future__ import annotations

import cv2
import numpy as np


def estimate_floor_quad(mask: np.ndarray, band_frac: float = 0.04,
                        min_ratio: float = 0.30, max_ratio: float = 0.95) -> np.ndarray:
    """Return 4 points [bl, br, tr, tl] (float32, image coords) of a trapezoid on the floor.

    Heuristic: measure how wide the mask is in a thin band near its bottom and near its
    top. On a flat floor the visible width shrinks linearly with distance, so the ratio
    top_width / bottom_width approximates the perspective. The ratio is clamped because
    a floor that narrows to a sliver (corner of a room) would otherwise give an extreme,
    unusable homography.
    """
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        raise ValueError("empty mask: no surface found")
    h, w = mask.shape[:2]
    y_top, y_bot = np.percentile(ys, 2), np.percentile(ys, 99.5)
    if y_bot - y_top < 10:
        y_top = max(0, y_bot - 10)
    band = max(3, int(band_frac * (y_bot - y_top)))

    def extent(y0, y1):
        sel = (ys >= y0) & (ys <= y1)
        xx = xs[sel] if sel.any() else xs
        return np.percentile(xx, 2), np.percentile(xx, 98)

    bl_x, br_x = extent(y_bot - band, y_bot)
    tl_x, tr_x = extent(y_top, y_top + band)
    wb = max(br_x - bl_x, 1.0)
    wt = max(tr_x - tl_x, 1.0)
    ratio = float(np.clip(wt / wb, min_ratio, max_ratio))
    # centre the far edge on the far band's centre, with the clamped width
    cx_t = (tl_x + tr_x) / 2
    half_t = wb * ratio / 2
    quad = np.float32([[bl_x, y_bot], [br_x, y_bot],
                       [cx_t + half_t, y_top], [cx_t - half_t, y_top]])
    return quad


def floor_homography(quad: np.ndarray, depth_scale: float = 1.0):
    """Homography from image -> floor coords (u, v) in 'near-pixel' units.

    Width of the rectangle = bottom edge length, so 1 unit = 1 image pixel at the
    bottom (nearest) edge. Depth is not known from one photo; we estimate it from the
    perspective ratio r: if the image scale shrinks linearly from 1 (near) to r (far)
    over Hq rows, the floor depth in near-pixel units is Hq * ln(1/r) / (1 - r).
    depth_scale lets you correct it if tiles look stretched.
    """
    bl, br, tr, tl = quad
    wb = float(np.linalg.norm(br - bl))
    wt = float(np.linalg.norm(tr - tl))
    hq = float(abs(bl[1] - tl[1]))
    r = np.clip(wt / max(wb, 1e-6), 1e-3, 0.999)
    depth = hq * np.log(1 / r) / (1 - r) * depth_scale
    dst = np.float32([[0, depth], [wb, depth], [wb, 0], [0, 0]])  # same order as quad
    return cv2.getPerspectiveTransform(quad.astype(np.float32), dst), (wb, depth)


def render_floor_texture(swatch: np.ndarray, quad: np.ndarray, out_hw: tuple[int, int],
                         tile_px: float = 200.0, rotation_deg: float = 0.0,
                         depth_scale: float = 1.0, supersample: int = 2) -> np.ndarray:
    """Return an HxWx3 image of the swatch tiled across the floor plane in perspective.

    tile_px     = how many image pixels one swatch repeat spans at the near (bottom) edge
    rotation_deg = rotate the pattern on the floor (e.g. 90 = planks run sideways)
    supersample  = render at 2x then shrink, reduces moire in the far distance
    """
    h, w = out_hw
    ss = max(1, int(supersample))
    H, _ = floor_homography(quad * ss, depth_scale)
    sh, sw = swatch.shape[:2]

    # pixel grid at supersampled resolution, in homogeneous coords
    yy, xx = np.mgrid[0:h * ss, 0:w * ss].astype(np.float32)
    pts = np.stack([xx, yy, np.ones_like(xx)], -1) @ H.T.astype(np.float32)
    denom = pts[..., 2]
    denom = np.where(np.abs(denom) < 1e-6, 1e-6, denom)  # pixels at/above horizon
    u = pts[..., 0] / denom / ss   # back to near-pixel units at 1x
    v = pts[..., 1] / denom / ss

    # rotate the pattern on the floor plane, then convert to swatch pixels
    t = np.deg2rad(rotation_deg)
    ur = np.cos(t) * u + np.sin(t) * v
    vr = -np.sin(t) * u + np.cos(t) * v
    scale = sw / float(tile_px)
    map_x = np.mod(ur * scale, sw).astype(np.float32)
    map_y = np.mod(vr * scale, sh).astype(np.float32)  # same scale both axes: no stretching
    tex = cv2.remap(swatch, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_WRAP)
    if ss > 1:
        tex = cv2.resize(tex, (w, h), interpolation=cv2.INTER_AREA)
    return tex


def render_flat_texture(swatch: np.ndarray, out_hw, tile_px: float = 200.0,
                        rotation_deg: float = 0.0) -> np.ndarray:
    """No perspective: used for countertops, which are often seen nearly edge-on and are
    too thin for a stable quad estimate."""
    h, w = out_hw
    sh, sw = swatch.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = np.deg2rad(rotation_deg)
    ur = np.cos(t) * xx + np.sin(t) * yy
    vr = -np.sin(t) * xx + np.cos(t) * yy
    s = sw / float(tile_px)
    return cv2.remap(swatch, np.mod(ur * s, sw).astype(np.float32),
                     np.mod(vr * s, sh).astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_WRAP)
