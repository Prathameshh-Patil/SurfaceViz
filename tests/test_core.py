"""Unit tests for the pure image-processing parts (no models needed)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from surfaceviz import blend, geometry  # noqa: E402
from surfaceviz.segment import clean_mask, feather  # noqa: E402

sys.path.insert(0, str(ROOT / "custom_nodes"))
from msi_nodes import NODE_CLASS_MAPPINGS, GrowFeatherMaskMSI, grow_and_feather  # noqa: E402


def floor_like_mask(h=240, w=320):
    """Trapezoid in the bottom half: wide at the bottom, narrower at the top."""
    m = np.zeros((h, w), np.uint8)
    for y in range(120, h):
        t = (y - 120) / (h - 120)
        half = int(60 + t * 100)
        m[y, w // 2 - half: w // 2 + half] = 255
    return m


# ---------------- mask clean-up ----------------
def test_clean_mask_removes_speckles_and_fills_holes():
    m = floor_like_mask()
    m[200, 160] = 0                 # 1-px hole inside
    m[10, 10] = 255                 # isolated speck far away
    out = clean_mask(m)
    assert out[200, 160] == 255     # hole closed
    assert out[10, 10] == 0         # speck removed
    assert set(np.unique(out)) <= {0, 255}


def test_clean_mask_drops_small_blobs():
    m = floor_like_mask()
    m[20:26, 20:26] = 255           # 36-px blob, < 0.2 % of 76800
    assert clean_mask(m)[22, 22] == 0


def test_clean_mask_grow():
    m = floor_like_mask()
    assert (clean_mask(m, grow_px=5) > 0).sum() > (clean_mask(m) > 0).sum()


def test_feather_range():
    a = feather(floor_like_mask(), px=4)
    assert a.dtype == np.float32 and a.min() >= 0 and a.max() <= 1
    assert 0 < a[119:122, 160].mean() < 1   # soft at the edge


# ---------------- geometry ----------------
def test_quad_is_trapezoid_wider_at_bottom():
    q = geometry.estimate_floor_quad(floor_like_mask())
    bl, br, tr, tl = q
    assert bl[1] > tl[1]                                  # bottom below top
    assert (br[0] - bl[0]) > (tr[0] - tl[0])              # perspective: narrower far away


def test_quad_empty_mask_raises():
    with pytest.raises(ValueError):
        geometry.estimate_floor_quad(np.zeros((10, 10), np.uint8))


def test_homography_maps_quad_corners_to_rectangle():
    q = geometry.estimate_floor_quad(floor_like_mask())
    H, (wb, depth) = geometry.floor_homography(q)
    pts = np.c_[q, np.ones(4)] @ H.T
    pts = pts[:, :2] / pts[:, 2:]
    np.testing.assert_allclose(pts, [[0, depth], [wb, depth], [wb, 0], [0, 0]], atol=1e-3)


def test_render_floor_texture_shape_and_tiling():
    sw = np.random.default_rng(0).integers(0, 255, (64, 64, 3), dtype=np.uint8)
    q = geometry.estimate_floor_quad(floor_like_mask())
    tex = geometry.render_floor_texture(sw, q, (240, 320), tile_px=50, rotation_deg=30)
    assert tex.shape == (240, 320, 3) and tex.dtype == np.uint8
    flat = geometry.render_flat_texture(sw, (100, 130), tile_px=64)
    np.testing.assert_array_equal(flat[:64, :64], sw)      # tile_px == swatch size -> exact copy
    np.testing.assert_array_equal(flat[64:100, :64], sw[:36])  # repeats


# ---------------- blend ----------------
def test_shading_map_range_and_flat_light():
    room = np.full((120, 160, 3), 128, np.uint8)
    m = floor_like_mask(120, 160)
    s = blend.shading_map(room, m)
    assert s.shape == (120, 160) and s.dtype == np.float32
    np.testing.assert_allclose(s[m > 0], 1.0, atol=1e-3)   # uniform light -> ratio 1


def test_shading_map_detects_shadow():
    room = np.full((120, 160, 3), 160, np.uint8)
    room[:, :80] = 80                                       # left half in shadow
    s = blend.shading_map(room, np.full((120, 160), 255, np.uint8))
    assert s[60, 10] < 1 < s[60, 150]
    assert s.min() >= 0.35 and s.max() <= 1.35              # clipped


def test_relight_keeps_colour_changes_lightness():
    tex = np.zeros((10, 10, 3), np.uint8); tex[:] = (180, 120, 60)
    dark = blend.relight(tex, np.full((10, 10), 0.5, np.float32))
    assert dark.mean() < tex.mean()
    # hue order R > G > B preserved
    assert dark[0, 0, 0] > dark[0, 0, 1] > dark[0, 0, 2]


def test_composite_extremes():
    a = np.zeros((4, 4, 3), np.uint8); b = np.full((4, 4, 3), 200, np.uint8)
    np.testing.assert_array_equal(blend.composite(a, b, np.zeros((4, 4))), a)
    np.testing.assert_array_equal(blend.composite(a, b, np.ones((4, 4))), b)


# ---------------- custom ComfyUI node ----------------
def test_custom_node_registration():
    assert NODE_CLASS_MAPPINGS["GrowFeatherMaskMSI"] is GrowFeatherMaskMSI
    spec = GrowFeatherMaskMSI.INPUT_TYPES()["required"]
    assert spec["mask"] == ("MASK",) and GrowFeatherMaskMSI.RETURN_TYPES == ("MASK",)


def test_grow_and_feather_tensor():
    m = torch.zeros(1, 32, 32); m[0, 12:20, 12:20] = 1
    grown = grow_and_feather(m, 3, 0)
    assert grown.shape == (1, 32, 32) and grown.sum() > m.sum()
    assert grown[0, 9, 16] == 1 and grown[0, 8, 16] == 0     # exactly +3 px
    shrunk = grow_and_feather(m, -2, 0)
    assert shrunk.sum() == 4 * 4
    soft = GrowFeatherMaskMSI().run(m, 0, 4)[0]
    assert 0 < soft[0, 12, 16] < 1 and soft.min() >= 0 and soft.max() <= 1
