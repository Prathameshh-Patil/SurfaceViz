"""Procedurally generate seamless (tileable) sample swatches with numpy.

Why tileable? geometry.py repeats the swatch across the whole floor. If the left edge
didn't match the right edge you'd see a visible seam every repeat.

Trick used: noise made by filtering white noise in the Fourier domain is *periodic*
by construction (the FFT treats the image as wrapping around), so it tiles perfectly.

Run:  python scripts/make_swatches.py   -> samples/swatches/*.png
"""
from pathlib import Path

import cv2
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "samples" / "swatches"
S = 512  # swatch size in pixels
rng = np.random.default_rng(7)


def periodic_noise(h, w, scale_y, scale_x):
    """Smooth, tileable noise in [0, 1]. scale_* = feature size in pixels per axis
    (use a large scale_y and small scale_x for long wood-grain streaks)."""
    white = rng.standard_normal((h, w))
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    gauss = np.exp(-((fy * scale_y) ** 2 + (fx * scale_x) ** 2))
    n = np.real(np.fft.ifft2(np.fft.fft2(white) * gauss))
    return (n - n.min()) / (n.max() - n.min() + 1e-8)


def oak_planks():
    planks_across, plank_w = 4, S // 4
    img = np.zeros((S, S, 3), np.float32)
    grain = periodic_noise(S, S, scale_y=60, scale_x=2.5)  # long streaks along y
    fine = periodic_noise(S, S, scale_y=8, scale_x=1.0)
    base = np.array([150, 105, 62], np.float32)  # warm oak (RGB)
    for i in range(planks_across):
        x0 = i * plank_w
        # each plank: two boards, end joint at a staggered height (wraps -> tileable)
        joint = int((i * 0.37 % 1.0) * S)
        for seg in range(2):
            tint = 1.0 + rng.uniform(-0.12, 0.12)
            rows = (np.arange(S // 2) + joint + seg * S // 2) % S
            g = grain[rows][:, x0:x0 + plank_w]
            f = fine[rows][:, x0:x0 + plank_w]
            shade = 0.75 + 0.35 * g + 0.10 * f
            img[rows, x0:x0 + plank_w] = base * tint * shade[..., None]
        img[joint, x0:x0 + plank_w] *= 0.55            # end-joint line
        img[:, x0:x0 + 2] *= 0.55                       # long seam between planks
    return np.clip(img, 0, 255).astype(np.uint8)


def grey_tiles():
    tile, grout = S // 2, 6
    img = np.zeros((S, S, 3), np.float32)
    n = periodic_noise(S, S, 20, 20)
    for ty in range(2):
        for tx in range(2):
            v = 150 + rng.uniform(-10, 10)
            img[ty * tile:(ty + 1) * tile, tx * tile:(tx + 1) * tile] = v
    img *= (0.92 + 0.16 * n)[..., None]
    for k in range(2):  # grout lines on the tile boundaries (incl. edge 0 -> wraps)
        a = k * tile
        img[max(a - grout // 2, 0):a + grout // 2, :] = 95
        img[:, max(a - grout // 2, 0):a + grout // 2] = 95
        img[S - grout // 2:, :] = 95
        img[:, S - grout // 2:] = 95
    return np.clip(img, 0, 255).astype(np.uint8)


def marble():
    yy, xx = np.mgrid[0:S, 0:S] / S
    turb = periodic_noise(S, S, 120, 120) * 2.5 + periodic_noise(S, S, 25, 25) * 0.6
    # integer frequencies (1, 1) keep the sine periodic over the tile
    veins = np.abs(np.sin(np.pi * (1 * xx + 1 * yy) * 2 + turb))
    veins = np.clip(veins * 4, 0, 1) ** 0.6  # thin dark veins, mostly white
    base = np.array([236, 233, 228], np.float32)
    vein_col = np.array([120, 120, 128], np.float32)
    img = vein_col + (base - vein_col) * veins[..., None]
    return np.clip(img, 0, 255).astype(np.uint8)


def checker():
    n = 8
    yy, xx = np.mgrid[0:S, 0:S] // (S // n)
    c = ((yy + xx) % 2).astype(np.float32)
    img = (40 + 180 * c)[..., None].repeat(3, axis=2)
    img[..., 0] += 30 * (1 - c)  # tint the dark squares red so rotation is visible
    return np.clip(img, 0, 255).astype(np.uint8)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, fn in [("oak_planks", oak_planks), ("grey_tiles", grey_tiles),
                     ("marble", marble), ("checker", checker)]:
        path = OUT / f"{name}.png"
        cv2.imwrite(str(path), cv2.cvtColor(fn(), cv2.COLOR_RGB2BGR))
        print("wrote", path)


if __name__ == "__main__":
    main()
