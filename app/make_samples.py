"""Generate synthetic, handwriting-like signature images for the demo.

Each "identity" is a fixed random seed that defines a base stroke path.
Genuine samples add small natural jitter to that same path; forgeries use a
different identity. This gives controllable genuine-vs-forgery pairs with no
external data, so the demo runs anywhere and tells a clear story.
"""

import os

import cv2
import numpy as np

W, H = 640, 240
MARGIN = 60
SAMPLES_DIR = os.path.join(os.path.dirname(__file__), "samples")


def _signature_path(seed: int, jitter: float, rng: np.random.Generator):
    """Build a cursive-like (x, y) point path for an identity.

    x drifts forward but oscillates so the pen loops back on itself (creating
    crossings), while y carries several harmonics plus sharp loops — the way
    real handwriting overlaps rather than tracing one smooth wave.
    """
    ident = np.random.default_rng(seed)
    n_waves = ident.integers(4, 7)
    freqs = ident.uniform(2.0, 6.0, n_waves)
    amps = ident.uniform(12, 40, n_waves)
    phases = ident.uniform(0, 2 * np.pi, n_waves)
    slant = ident.uniform(-30, 30)
    x_wig_f = ident.uniform(3.0, 7.0)       # how often the pen loops back
    x_wig_a = ident.uniform(20, 45)
    loop_at = ident.uniform(0.15, 0.85, ident.integers(2, 4))

    t = np.linspace(0, 1, 700)
    # Forward drift + backward oscillation => loops and crossings
    x = MARGIN + t * (W - 2 * MARGIN) + x_wig_a * np.sin(2 * np.pi * x_wig_f * t)
    y = H / 2 + slant * (t - 0.5)
    for f, a, p in zip(freqs, amps, phases):
        y = y + a * np.sin(2 * np.pi * f * t + p)
    # Tight loops at a few spots
    for lx in loop_at:
        d = np.exp(-((t - lx) ** 2) / (2 * 0.004))
        y = y + 28 * d * np.sin(20 * np.pi * t)
        x = x + 14 * d * np.cos(20 * np.pi * t)

    if jitter:   # natural variation for genuine re-signings (low-frequency, not tremor)
        win = 60
        k = np.ones(win) / win
        x = x + np.convolve(rng.normal(0, jitter * 40, x.shape), k, mode="same")
        y = y + np.convolve(rng.normal(0, jitter * 40, y.shape), k, mode="same")
        # small global affine: a bit of rotation, scale and shift
        cx, cy = x.mean(), y.mean()
        ang = np.deg2rad(rng.uniform(-4, 4) * jitter)
        sc = 1 + rng.uniform(-0.04, 0.04) * jitter
        ca, sa = np.cos(ang) * sc, np.sin(ang) * sc
        xr = cx + ca * (x - cx) - sa * (y - cy) + rng.uniform(-8, 8) * jitter
        yr = cy + sa * (x - cx) + ca * (y - cy) + rng.uniform(-8, 8) * jitter
        x, y = xr, yr
    return np.stack([x, y], axis=1)


def _draw_stroke(canvas, pts, base_thick, rng):
    """Draw a path segment-by-segment with smoothly varying thickness (pen pressure)."""
    # Smooth random pressure profile
    pressure = rng.normal(0, 1, len(pts))
    kernel = np.ones(25) / 25
    pressure = np.convolve(pressure, kernel, mode="same")
    pressure = (pressure - pressure.min()) / (pressure.ptp() + 1e-8)
    for i in range(len(pts) - 1):
        thick = int(round(base_thick + 2 * pressure[i]))
        p0 = tuple(np.round(pts[i]).astype(int))
        p1 = tuple(np.round(pts[i + 1]).astype(int))
        cv2.line(canvas, p0, p1, 0, max(1, thick), cv2.LINE_AA)


def render_signature(seed: int, jitter: float = 0.0, sample_seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(sample_seed if sample_seed else seed)
    ident = np.random.default_rng(seed)
    canvas = np.full((H, W), 255, np.uint8)

    pts = _signature_path(seed, jitter, rng)
    _draw_stroke(canvas, pts, base_thick=2, rng=rng)

    # Underline flourish for some identities
    if ident.random() < 0.7:
        fy = H - 55 + ident.uniform(-10, 10)
        ft = np.linspace(0, 1, 200)
        fx = MARGIN + ft * (W - 2 * MARGIN)
        fyy = fy + 12 * np.sin(2 * np.pi * ident.uniform(1, 2) * ft) - 20 * ft
        if jitter:
            fyy = fyy + rng.normal(0, jitter * 3, fyy.shape)
        _draw_stroke(canvas, np.stack([fx, fyy], axis=1), base_thick=2, rng=rng)
    return canvas


def main():
    os.makedirs(SAMPLES_DIR, exist_ok=True)
    # (filename, identity_seed, jitter, sample_seed)
    specs = [
        ("alice_reference.png", 7, 0.0, 0),
        ("alice_genuine.png",   7, 1.0, 42),   # same identity, natural variation
        ("alice_forgery.png",  31, 0.0, 0),    # different identity
        ("robert_reference.png", 15, 0.0, 0),
        ("robert_genuine.png",   15, 1.0, 99),
        ("robert_forgery.png",   52, 0.0, 0),
    ]
    for name, seed, jitter, sseed in specs:
        img = render_signature(seed, jitter, sseed)
        cv2.imwrite(os.path.join(SAMPLES_DIR, name), img)
        print("wrote", name)

    # An unsigned field — demonstrates missing-signature detection
    blank = np.full((H, W), 255, np.uint8)
    cv2.imwrite(os.path.join(SAMPLES_DIR, "unsigned.png"), blank)
    print("wrote unsigned.png")

    # A crude scrawl (spiral) unrelated to any signature — a strong fraud flag.
    # Chosen because it scores robustly low against every reference signature.
    mismatch = np.full((H, W), 255, np.uint8)
    th = np.linspace(0, 6 * np.pi, 400)
    rr = np.linspace(8, 80, 400)
    sx = (W / 2 + rr * np.cos(th)).astype(np.int32)
    sy = (H / 2 + rr * np.sin(th)).astype(np.int32)
    cv2.polylines(mismatch, [np.stack([sx, sy], 1)], False, 0, 4, cv2.LINE_AA)
    cv2.imwrite(os.path.join(SAMPLES_DIR, "mismatch.png"), mismatch)
    print("wrote mismatch.png")


if __name__ == "__main__":
    main()
