"""Backgrounds, foreground and blobs of one frame."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..camera import Calibration, backproject


# ---------------------------------------------------------------- background

def median_background(frames: list[np.ndarray], exclude: list[np.ndarray] | None = None,
                      chunk_rows: int = 64) -> np.ndarray:
    """Per-pixel median over frames, ignoring pixels flagged in the matching exclude masks."""
    H, W = frames[0].shape[:2]
    C = 1 if frames[0].ndim == 2 else frames[0].shape[2]
    n = len(frames)
    out = np.zeros((H, W, C), np.uint8)
    for r0 in range(0, H, chunk_rows):
        r1 = min(H, r0 + chunk_rows)
        # each pixel's values side by side, sorted as 8-bit (a radix sort): the same medians as
        # np.median / np.nanmedian in floats, several times faster
        stack = np.stack([f[r0:r1].reshape(r1 - r0, W, C) for f in frames], -1)
        plain = np.sort(stack, axis=-1, kind="stable")
        med = (plain[..., (n - 1) // 2].astype(np.float32) + plain[..., n // 2]) / 2
        if exclude is not None:
            m = np.stack([e[r0:r1] for e in exclude], -1)[:, :, None, :]
            # an excluded value is put at 255, so it sorts after every kept value (a kept 255 ties with
            # it, the same number): the k kept values come first and their median sits in the middle
            s = np.sort(np.where(m, np.uint8(255), stack), axis=-1, kind="stable")
            k = np.broadcast_to((~m).sum(-1), s.shape[:-1])[..., None]
            lo = np.take_along_axis(s, np.maximum(k - 1, 0) // 2, -1)[..., 0]
            hi = np.take_along_axis(s, k // 2, -1)[..., 0]
            # pixels excluded in every frame keep the plain median
            med = np.where(k[..., 0] > 0, (lo.astype(np.float32) + hi) / 2, med)
        out[r0:r1] = np.clip(med + 0.5, 0, 255).astype(np.uint8)
    return out if C > 1 else out[..., 0]


def floor_mask(calib: Calibration, shape: tuple[int, int], inset_m: float = 0.02) -> np.ndarray:
    """Boolean mask of the floor polygon at the image size `shape` (H, W)."""
    return calib.floor_mask(shape[0], shape[1], inset_m)


# ---------------------------------------------------------------- detection

@dataclass
class Blob:
    cx: float
    cy: float
    area: float
    bbox: tuple[int, int, int, int]
    pixels: np.ndarray          # (n, 2) x, y (subsampled)
    label: int


def foreground(frame: np.ndarray, bg: np.ndarray, mask: np.ndarray | None, k_sigma: float = 5.0,
               min_thresh: float = 18.0, blur_sigma: float = 0.0, tol_px: int = 0) -> tuple[np.ndarray, float]:
    """tol_px: a pixel only counts as changed if it differs from every background pixel within that
    reach (a knocked camera turned back into its reference view is only aligned to a pixel or two)."""
    if blur_sigma > 0:
        frame = cv2.GaussianBlur(frame, (0, 0), blur_sigma)
        bg = _blurred(bg, blur_sigma)
    if tol_px > 0:
        k = np.ones((2 * tol_px + 1, 2 * tol_px + 1), np.uint8)
        d = cv2.max(cv2.subtract(frame, cv2.dilate(bg, k)), cv2.subtract(cv2.erode(bg, k), frame))
    else:
        d = cv2.absdiff(frame, bg)
    if d.ndim == 3:            # the largest channel difference (as d.max(axis=2), about 15 times faster)
        d = np.maximum(np.maximum(d[..., 0], d[..., 1]), d[..., 2]) if d.shape[2] == 3 else d.max(axis=2)
    if mask is not None:
        idx, m8, whole = _floor_sample(mask)
    if mask is not None and whole and d.dtype == np.uint8:
        # every floor pixel is read: OpenCV counts them under the mask without copying them out first
        med, mad = _median_mad_hist(cv2.calcHist([d], [0], m8, [256], [0, 256]).ravel().astype(np.int64))
    else:
        vals = d.ravel()[idx] if mask is not None else d.ravel()
        if mask is None and vals.size > 200000:
            vals = vals[:: vals.size // 200000]
        med, mad = _median_mad_u8(vals) if vals.dtype == np.uint8 else (np.median(vals), None)
        if mad is None:
            mad = np.median(np.abs(vals - med))
    mad = mad * 1.4826 + 1e-6
    thr = max(min_thresh, float(med + k_sigma * mad))
    fg = (d > thr).astype(np.uint8)
    if mask is not None:
        fg &= m8
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    return fg.astype(bool), thr

_BLURRED: dict = {}


def _blurred(bg: np.ndarray, sigma: float) -> np.ndarray:
    """bg blurred, worked out once per background (a 4K hit window blurs the same one every frame).
    Kept with the background, so its id cannot be reused while kept."""
    hit = _BLURRED.get((id(bg), sigma))
    if hit is None or hit[0] is not bg:
        if len(_BLURRED) >= 4:
            _BLURRED.clear()
        hit = _BLURRED[(id(bg), sigma)] = (bg, cv2.GaussianBlur(bg, (0, 0), sigma))
    return hit[1]


_FLOOR_SAMPLES: dict = {}


def _floor_sample(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    """Flat indices of the mask's pixels, thinned evenly to about 200,000: the pixels foreground() reads
    its threshold from; the mask as 8-bit; and whether the indices are the whole mask. Kept per mask
    (with the mask, so its id cannot be reused while kept)."""
    hit = _FLOOR_SAMPLES.get(id(mask))
    if hit is None or hit[0] is not mask:
        idx = np.flatnonzero(mask)
        whole = idx.size <= 200000
        if not whole:
            idx = idx[:: idx.size // 200000]
        if len(_FLOOR_SAMPLES) >= 32:
            _FLOOR_SAMPLES.clear()
        hit = _FLOOR_SAMPLES[id(mask)] = (mask, idx, mask.astype(np.uint8), whole)
    return hit[1:]


def _median_mad_u8(v: np.ndarray) -> tuple[float, float]:
    """np.median(v) and np.median(|v - median|) of 8-bit values, exactly, from a 256-bin histogram."""
    return _median_mad_hist(np.bincount(v, minlength=256).astype(np.int64))


def _median_mad_hist(h: np.ndarray) -> tuple[float, float]:
    """The same from the histogram h (256 counts) itself."""
    n = int(h.sum())
    if n == 0:
        return float("nan"), float("nan")

    def wmedian(x, w):
        c = np.cumsum(w)
        return 0.5 * (x[np.searchsorted(c, (n - 1) // 2 + 1)] + x[np.searchsorted(c, n // 2 + 1)])

    x = np.arange(256, dtype=float)
    med = wmedian(x, h)
    dev = np.abs(x - med)
    o = np.argsort(dev, kind="stable")
    return float(med), float(wmedian(dev[o], h[o]))


def blobs(fg: np.ndarray, min_area: float, max_pixels: int = 1500, offset=(0, 0)) -> list[Blob]:
    """Connected regions of the mask fg (H, W) of at least min_area pixels. Each keeps at most max_pixels
    of its pixels, evenly picked; offset (x, y) is added to every position."""
    n, lab, st, cen = cv2.connectedComponentsWithStats(fg.astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        a = st[i, cv2.CC_STAT_AREA]
        if a < min_area:
            continue
        x, y, w, h = st[i, 0], st[i, 1], st[i, 2], st[i, 3]
        ys, xs = np.nonzero(lab[y:y + h, x:x + w] == i)
        pix = np.stack([xs + x, ys + y], 1).astype(np.float32)
        if len(pix) > max_pixels:
            pix = pix[np.linspace(0, len(pix) - 1, max_pixels).astype(int)]
        pix += np.array(offset, np.float32)
        out.append(Blob(float(cen[i, 0] + offset[0]), float(cen[i, 1] + offset[1]), float(a),
                        (int(x + offset[0]), int(y + offset[1]), int(w), int(h)), pix, i))
    return out


def split_blob(b: Blob, seeds: np.ndarray, iters: int = 8) -> list[np.ndarray]:
    """Split a merged blob into two pixel sets by k-means seeded at the predicted centres."""
    P = b.pixels.astype(float)
    c = np.asarray(seeds, float).copy()
    for _ in range(iters):
        d = ((P[:, None, :] - c[None]) ** 2).sum(-1)
        lab = d.argmin(1)
        for k in range(2):
            if (lab == k).any():
                c[k] = P[lab == k].mean(0)
    return [P[lab == k] for k in range(2)]


# orange-yellow, saturated, bright (OpenCV H is 0-180). Flames sit at hue 7 to 15 (ARES v Synthesis 30,
# median 11); deep red (a red robot, the 3 lb house bot's red button) at 0 to 5
FIRE_HSV_LO = np.array([7, 90, 200], np.uint8)
FIRE_HSV_HI = np.array([28, 255, 255], np.uint8)


_AREA_GRIDS: dict = {}     # floor area per pixel on a 2 px grid, per calibration and image size


def _floor_px_area(cal: Calibration, uv: np.ndarray) -> np.ndarray:
    """Floor area (m2) covered by one pixel at each image point."""
    P0 = backproject(cal.theta, uv, 0.0, cal.cx, cal.cy)
    P1 = backproject(cal.theta, uv + [1.0, 0.0], 0.0, cal.cx, cal.cy)
    P2 = backproject(cal.theta, uv + [0.0, 1.0], 0.0, cal.cx, cal.cy)
    a, b = (P1 - P0)[:, :2], (P2 - P0)[:, :2]
    return np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])


def _activity(g1: np.ndarray, g0: np.ndarray, c1: np.ndarray, c0: np.ndarray, half: int) -> float:
    half = max(half, 4)
    H, W = g1.shape
    x1, y1 = int(round(c1[0])), int(round(c1[1]))
    x0, y0 = int(round(c0[0])), int(round(c0[1]))
    if min(x1, y1, x0, y0) - half < 0 or max(x1, x0) + half >= W or max(y1, y0) + half >= H:
        return float("nan")
    a = g1[y1 - half:y1 + half, x1 - half:x1 + half].astype(np.int16)
    b = g0[y0 - half:y0 + half, x0 - half:x0 + half].astype(np.int16)
    return float(np.mean(np.abs(a - b)))


REPEAT_LEVELS = 75     # a copy differs from its frame by encoder noise only: no pixel by more than 25 grey levels
