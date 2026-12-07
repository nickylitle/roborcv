"""Background model, robot detection and two-robot tracking for one fixed camera.

Classical pipeline (no learned detector in v0.1): per-pixel median background with
track-aware exclusion, foreground by colour difference, connected components, a
constant-velocity Kalman filter per robot slot, k-means splitting of merged blobs.

Per frame and per robot it records the pixel centroid, blob area, a merged flag,
floor-plane orientation and footprint, plus simple per-frame signals used by the
event detectors (weapon-region activity, fire-coloured and smoke-coloured pixel counts).
"""
from __future__ import annotations

import json

from dataclasses import dataclass, field
from typing import Iterable

import cv2
import numpy as np
from scipy.ndimage import map_coordinates

from .camera import Calibration, backproject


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


# ---------------------------------------------------------------- tracking

def assign(ok: np.ndarray, cost: np.ndarray) -> list[tuple[int, int]]:
    """(track, blob) pairs by least total cost. A pair not allowed, or with no finite cost (a blob already
    given to the other robot in a merge costs inf), is never made; with no finite pairing left the
    solver would otherwise refuse the whole frame and the camera's tracking fails."""
    from scipy.optimize import linear_sum_assignment
    ok = ok & np.isfinite(cost)
    ri, ci = linear_sum_assignment(np.where(ok, cost, 1e6))
    return [(int(s), int(j)) for s, j in zip(ri, ci) if ok[s, j]]


@dataclass
class _KF:
    x: np.ndarray                 # [u, v, du, dv] per frame
    P: np.ndarray
    missing: int = 0

    def predict(self, dt: float, q: float) -> None:
        F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], float)
        G = np.array([[dt ** 2 / 2, 0], [0, dt ** 2 / 2], [dt, 0], [0, dt]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + G @ G.T * q

    def update(self, z: np.ndarray, r: float) -> None:
        Hm = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
        S = Hm @ self.P @ Hm.T + np.eye(2) * r
        K = self.P @ Hm.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - Hm @ self.x)
        self.P = (np.eye(4) - K @ Hm) @ self.P

    def mahal(self, z: np.ndarray, r: float) -> float:
        Hm = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
        S = Hm @ self.P @ Hm.T + np.eye(2) * r
        d = z - Hm @ self.x
        return float(d @ np.linalg.solve(S, d))


@dataclass
class TrackResult:
    """Per-frame arrays for one camera. Slot axis is size 2 (slot 0, slot 1)."""
    camera: str
    t: np.ndarray                 # (F,) frame timestamps, seconds in the file's own clock
    uv: np.ndarray                # (F, 2, 2) pixel centroid at the tracking resolution
    area: np.ndarray              # (F, 2) blob area in pixels
    merged: np.ndarray            # (F, 2) bool
    missing: np.ndarray           # (F, 2) bool
    theta: np.ndarray             # (F, 2) floor-plane heading (rad, full circle, unwrapped; zero is arbitrary
                                  # per robot and camera; NaN where not confident), see headings()
    elong: np.ndarray             # (F, 2) principal-axis ratio (1 = round)
    footprint: np.ndarray         # (F, 2, 2) L, W estimate in metres (floor plane)
    activity: np.ndarray          # (F, 2) weapon/blob temporal activity
    fire_px: np.ndarray           # (F,) fire-coloured foreground pixels
    smoke_px: np.ndarray          # (F,) smoke-coloured foreground pixels
    fire_xy: np.ndarray           # (F, 2) centroid of fire pixels (pixels), nan if none
    n_other: np.ndarray           # (F,) unassigned blobs (debris, house robot, ...)
    width: int = 0
    height: int = 0
    app: np.ndarray | None = None  # (F, 2, 108) colour signature per robot (color_signature), 0 when merged
    house_uv: np.ndarray | None = None  # (F, 2) house-bot blob centroid when it is moving, nan otherwise
    motion: np.ndarray | None = None    # (F,) share of the floor changing since the last frame (camera sync)
    theta_conf: np.ndarray | None = None  # (F, 2) heading confidence from headings(), 0 where there was no view
    held: np.ndarray | None = None        # (F, 2) lost, but nothing has moved where it vanished: still there
    look: np.ndarray | None = None        # (F, 2) which of a robot's two heading templates fitted (0, 1; -1 no view):
                                          # each has its own zero, so each gets its own turn to the front
    meta: dict = field(default_factory=dict)

    def save(self, path) -> None:
        np.savez_compressed(path, camera=self.camera, t=self.t, uv=self.uv, area=self.area, merged=self.merged,
                            missing=self.missing, theta=self.theta, elong=self.elong, footprint=self.footprint,
                            activity=self.activity, fire_px=self.fire_px, smoke_px=self.smoke_px,
                            fire_xy=self.fire_xy, n_other=self.n_other, width=self.width, height=self.height,
                            app=(self.app if self.app is not None else np.zeros((len(self.t), 2, SIG_BINS))).astype(np.float16),
                            house_uv=(self.house_uv if self.house_uv is not None else np.full((len(self.t), 2), np.nan)),
                            motion=(self.motion if self.motion is not None else np.full(len(self.t), np.nan)).astype(np.float32),
                            theta_conf=(self.theta_conf if self.theta_conf is not None else np.zeros((len(self.t), 2))).astype(np.float32),
                            held=(self.held if self.held is not None else np.zeros((len(self.t), 2), bool)),
                            look=(self.look if self.look is not None else np.zeros((len(self.t), 2))).astype(np.int8),
                            # t is on the anchor camera's clock: how far this camera's own video runs behind it
                            video_lag_s=float(self.meta.get("video_lag_s", np.nan)),
                            # the turn that put each robot's heading on its front, per frame (nan: relative only)
                            heading_front=np.broadcast_to(np.asarray(self.meta.get("heading_front_rad", np.nan), np.float32),
                                                          (len(self.t), 2)),
                            # how each robot's front was decided (forward_heading: ok, n, peak, front, front_from)
                            heading_front_info=json.dumps(self.meta.get("heading_front_info", []), default=float))

    @classmethod
    def load(cls, path) -> "TrackResult":
        z = np.load(path, allow_pickle=False)
        tr = cls(str(z["camera"]), z["t"], z["uv"], z["area"], z["merged"], z["missing"], z["theta"], z["elong"],
                 z["footprint"], z["activity"], z["fire_px"], z["smoke_px"], z["fire_xy"], z["n_other"],
                 int(z["width"]), int(z["height"]), z["app"].astype(np.float32) if "app" in z else None,
                 z["house_uv"] if "house_uv" in z else None,
                 z["motion"].astype(float) if "motion" in z else None,
                 z["theta_conf"].astype(float) if "theta_conf" in z else None,
                 z["held"] if "held" in z else None, z["look"].astype(int) if "look" in z else None)
        if "video_lag_s" in z and np.isfinite(float(z["video_lag_s"])):
            tr.meta["video_lag_s"] = float(z["video_lag_s"])
        tr.meta["heading_front_rad"] = (np.broadcast_to(z["heading_front"].astype(float), (len(tr.t), 2)).copy()
                                        if "heading_front" in z else np.full((len(tr.t), 2), np.nan))
        tr.meta["heading_front_info"] = json.loads(str(z["heading_front_info"])) if "heading_front_info" in z else []
        return tr

    def swap_slots(self, mask: np.ndarray) -> None:
        """Exchange slot 0 and slot 1 data on the frames in mask (identity correction)."""
        for name in ("uv", "area", "merged", "missing", "theta", "theta_conf", "elong", "footprint", "activity", "app",
                     "held", "look"):
            a = getattr(self, name)
            if a is None:
                continue
            tmp = a[mask, 0].copy()
            a[mask, 0] = a[mask, 1]
            a[mask, 1] = tmp


def _orientation_floor(pix: np.ndarray, calib: Calibration, z: float) -> tuple[float, float, float, float]:
    """Orientation, elongation and footprint (L, W) of a pixel set, measured on the floor plane."""
    if len(pix) < 12:
        return np.nan, np.nan, np.nan, np.nan
    P = backproject(calib.theta, pix, z, calib.cx, calib.cy)[:, :2]
    P = P[np.isfinite(P).all(1)]
    if len(P) < 12:
        return np.nan, np.nan, np.nan, np.nan
    c = np.cov((P - P.mean(0)).T)
    ev, evec = np.linalg.eigh(c)
    ev = np.clip(ev, 1e-12, None)
    ang = float(np.arctan2(evec[1, 1], evec[0, 1]))
    return ang, float(np.sqrt(ev[1] / ev[0])), float(np.sqrt(12 * ev[1])), float(np.sqrt(12 * ev[0]))


def _topdown(img: np.ndarray, calib: Calibration, xy: np.ndarray, z: float, half_m: float, n: int) -> np.ndarray:
    """Top-down view of the square of floor-parallel plane (height z) within half_m of xy, n x n pixels;
    row = +y, column = +x, so angles in the patch are floor-plane angles."""
    g = (np.arange(n) + 0.5) * (2 * half_m / n) - half_m
    X = np.stack([xy[0] + np.tile(g, n), xy[1] + np.repeat(g, n), np.full(n * n, z)], 1)
    uv = calib.to_image(X).astype(np.float32).reshape(n, n, 2)
    return cv2.remap(img, uv[..., 0] - 0.5, uv[..., 1] - 0.5, cv2.INTER_LINEAR)


def headings(patch: np.ndarray, n_ang: int = 72, max_shift: int = 5, min_conf: float = 0.1, looks: int = 1):
    """Full-circle heading of one robot in every frame, from its top-down look.

    patch (F, n, n) uint8: top-down views centred on the robot, 0 outside its blob and where there is
    no clean view. A template of the robot's top is learned from the fight itself, then every frame is
    compared with the template turned to n_ang angles and slid up to max_shift pixels (the blob centre
    is not the same body point in every frame); the best turn is the heading, relative to the template's
    arbitrary zero. Patches are mean-free and unit-norm, so brightness and gain changes drop out.
    Returns theta (rad, 0..2 pi) and conf = best score minus the best score more than 30 degrees away:
    low for a blurred, flipped, half-hidden or wrong robot and for a look with no direction in it.
    theta is NaN where conf < min_conf."""
    F, n = patch.shape[:2]
    theta, conf = np.full(F, np.nan), np.zeros(F)
    idx = np.nonzero(patch.reshape(F, -1).any(1))[0]
    if len(idx) < 12:
        return (theta, conf, np.full(F, -1)) if looks > 1 else (theta, conf)
    m = patch[idx] > 0
    G = patch[idx].astype(np.float32)
    G = (G - (G * m).sum((1, 2), keepdims=True) / m.sum((1, 2), keepdims=True)) * m
    G /= np.linalg.norm(G, axis=(1, 2), keepdims=True) + 1e-9
    c = (n - 1) / 2
    win = np.r_[0:max_shift + 1, n - max_shift:n]            # correlation lags within +-max_shift
    lag = np.r_[0:max_shift + 1, -max_shift:0]
    rival = np.abs((np.arange(n_ang)[None] - np.arange(n_ang)[:, None] + n_ang // 2) % n_ang - n_ang // 2) > n_ang // 12
    # the inverse transform only at the lags kept (11 x 11 of n x n), as two small matrix products: the
    # same numbers as irfft2 at those lags, about 3 times faster
    L = n // 2 + 1
    Er = (np.exp(2j * np.pi * np.outer(win, np.arange(n)) / n) / n).astype(np.complex64)
    half = np.where((np.arange(L) == 0) | ((np.arange(L) == n // 2) & (n % 2 == 0)), 1.0, 2.0)
    Wc = half * np.exp(2j * np.pi * np.outer(win, np.arange(L)) / n) / n
    Wr, Wi = Wc.real.astype(np.float32), Wc.imag.astype(np.float32)

    def turn(g, deg, shift=(0.0, 0.0)):
        M = cv2.getRotationMatrix2D((c, c), deg, 1.0)
        M[:, 2] += shift
        return cv2.warpAffine(g, M, (n, n))

    def match(g, T, chunk=64):
        import os
        import scipy.fft as sfft
        nw = int(os.environ.get("ROBORCV_THREADS", "-1"))      # 2 inside a camera process of a fight
        B = np.stack([turn(T, -360.0 * a / n_ang) for a in range(n_ang)])
        B = np.conj(sfft.rfft2((B / (np.linalg.norm(B, axis=(1, 2), keepdims=True) + 1e-9)).astype(np.float32),
                               workers=nw))
        Bl = np.ascontiguousarray(B.transpose(2, 1, 0)).astype(np.complex64)     # (column freq, row freq, angle)
        Gf = sfft.rfft2(np.asarray(g, np.float32), workers=nw)
        th, cf, sc, sh = np.zeros(len(g)), np.zeros(len(g)), np.zeros(len(g)), np.zeros((len(g), 2))
        for i0 in range(0, len(g), chunk):
            G_ = Gf[i0:i0 + chunk]
            Y = np.matmul(np.einsum("pk,gkl->lgpk", Er, G_).reshape(L, -1, n), Bl).reshape(L, -1)   # rows done
            cc = (Wr @ Y.real - Wi @ Y.imag).reshape(len(win), len(G_), len(win), n_ang)           # columns done
            cc = cc.transpose(1, 3, 2, 0).reshape(len(G_), n_ang, -1).astype(float)
            s = cc.max(2)
            j = s.argmax(1)
            r = np.arange(len(s))
            a0, a1, a2 = s[r, j - 1], s[r, j], s[r, (j + 1) % n_ang]
            sl = slice(i0, i0 + len(s))
            th[sl] = (j + 0.5 * (a0 - a2) / (a0 - 2 * a1 + a2 - 1e-12)) * 2 * np.pi / n_ang
            sc[sl] = a1
            cf[sl] = a1 - np.where(rival[j], s, -np.inf).max(1)
            k = cc[r, j].argmax(1)
            sh[sl] = np.c_[lag[k % len(win)], lag[k // len(win)]]
        return th % (2 * np.pi), cf, sc, sh

    def learn(sub):
        # template: start from the frame that the others resemble most, then average the better half of a
        # sample of frames, turned and slid into register, every heading counting the same
        few = sub[:: max(1, len(sub) // 150)]
        T = max((sub[k] for k in np.linspace(0, len(sub) - 1, 6).astype(int)), key=lambda g: np.median(match(few, g)[2]))
        for _ in range(3):
            th, _, sc, sh = match(sub, T)
            b = (th / (2 * np.pi) * 24).astype(int) % 24
            w = (sc >= np.median(sc)) / np.bincount(b, minlength=24)[b]
            T = sum(w[i] * turn(turn(sub[i], 0.0, -sh[i]), np.degrees(th[i])) for i in np.nonzero(w)[0])
        return T

    sub = G[:: max(1, len(G) // 1000)]
    T = learn(sub)
    th, cf, sc, _ = match(G, T)
    side = np.zeros(len(G), int)
    if looks > 1 and len(sub) >= 24:
        # a robot that drives upside down shows its underside, which the top's template does not fit: a
        # second template from the half of the frames the first fits worst, each frame taking the better
        s1 = match(sub, T)[2]
        T2 = learn(sub[s1 < np.median(s1)])
        # kept only when it is a different look: if it fits the first template better than a typical frame
        # does, it is the same top seen blurred or lit differently, and on Larg v Supernova's labels using it
        # anyway added more wrong headings than right ones
        if match(T2[None] / (np.linalg.norm(T2) + 1e-9), T)[2][0] < np.median(sc):
            th2, cf2, sc2, _ = match(G, T2)
            side = (sc2 > sc).astype(int)
            th, cf = np.where(side == 1, th2, th), np.where(side == 1, cf2, cf)
    conf[idx] = cf
    theta[idx] = np.where(cf >= min_conf, th, np.nan)
    if looks > 1:
        look = np.full(F, -1)
        look[idx] = side
        return theta, conf, look
    return theta, conf


PATCH_N = 48      # heading patch size (pixels); it spans 3 robot radii, so about 1 cm per pixel at 12 lb


# orange-yellow, saturated, bright (OpenCV H is 0-180). Flames sit at hue 7 to 15 (ARES v Synthesis 30,
# median 11); deep red (a red robot, the 3 lb house bot's red button) at 0 to 5
FIRE_HSV_LO = np.array([7, 90, 200], np.uint8)
FIRE_HSV_HI = np.array([28, 255, 255], np.uint8)


class PixelLab:
    """A BGR image's Lab colours, read like cv2.cvtColor(image, COLOR_BGR2LAB)[ys, xs] but converted only
    at the pixels asked for (a few robot blobs, not the whole frame). OpenCV's 8-bit Lab is a function of
    each pixel's value alone (checked on all 16.7 million colours, at every place in a row), so the
    numbers are the same. image: anything read as image[ys, xs] -> (n, 3) BGR, with a shape."""

    def __init__(self, image):
        self.image, self.shape = image, image.shape

    def __getitem__(self, idx) -> np.ndarray:
        ys, xs = (np.asarray(i) for i in idx)
        bgr = np.ascontiguousarray(self.image[ys, xs], np.uint8).reshape(-1, 1, 3)
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB) if len(bgr) else bgr
        return lab.reshape(np.broadcast(ys, xs).shape + (3,))


def lab_hist(lab: np.ndarray, pix: np.ndarray, bins: int = 8) -> np.ndarray:
    """Normalised Lab colour histogram of the pixels at (x, y) positions `pix`."""
    xy = np.round(pix).astype(int)
    H, W = lab.shape[:2]
    xy[:, 0] = np.clip(xy[:, 0], 0, W - 1)
    xy[:, 1] = np.clip(xy[:, 1], 0, H - 1)
    v = lab[xy[:, 1], xy[:, 0]].astype(int) * bins // 256
    idx = (v[:, 0] * bins + v[:, 1]) * bins + v[:, 2]
    h = np.bincount(idx, minlength=bins ** 3).astype(float) + 1e-3
    return h / h.sum()


_AB_EDGES = np.array([0, 108, 120, 128, 136, 148, 256])     # fine bins near neutral grey, where most robot colours sit
_L_EDGES = np.array([0, 85, 170, 256])
SIG_BINS = (len(_L_EDGES) - 1) * (len(_AB_EDGES) - 1) ** 2   # 108


def color_signature(lab: np.ndarray, pix: np.ndarray) -> np.ndarray:
    """108-bin Lab colour signature of a robot's pixels (3 lightness x 6 x 6 chroma bins)."""
    xy = np.round(pix).astype(int)
    H, W = lab.shape[:2]
    v = lab[np.clip(xy[:, 1], 0, H - 1), np.clip(xy[:, 0], 0, W - 1)].astype(int)
    li = np.clip(np.searchsorted(_L_EDGES, v[:, 0], side="right") - 1, 0, len(_L_EDGES) - 2)
    ai = np.clip(np.searchsorted(_AB_EDGES, v[:, 1], side="right") - 1, 0, len(_AB_EDGES) - 2)
    bi = np.clip(np.searchsorted(_AB_EDGES, v[:, 2], side="right") - 1, 0, len(_AB_EDGES) - 2)
    n = len(_AB_EDGES) - 1
    idx = (li * n + ai) * n + bi
    h = np.bincount(idx, minlength=SIG_BINS).astype(float) + 1e-3
    return h / h.sum()


def hist_dist(h1: np.ndarray | None, h2: np.ndarray | None) -> float:
    """Bhattacharyya distance in [0, 1]; 0.5 when either histogram is unknown."""
    if h1 is None or h2 is None:
        return 0.5
    return float(np.sqrt(max(0.0, 1.0 - np.sum(np.sqrt(h1 * h2)))))


class RobotTracker:
    """Track the two robots of one fight in one camera's frames.

    Identity comes from the starting corners. After the robots touch (merged blob), the
    motion model is unreliable by construction (a hit just changed both velocities), so
    re-association leans on colour appearance learned in clean frames.
    """

    def __init__(self, calib: Calibration, bg: np.ndarray, start_xy: np.ndarray,
                 robot_area_m2: float, centroid_z: float = 0.03, q_px: float = 4000.0,
                 meas_px: float = 1.0, gate: float = 25.0, blur_sigma: float = 0.0, v_max_mps: float = 8.0,
                 house_area_m2: float | None = None):
        self.v_max = v_max_mps
        self.house_area_m2 = house_area_m2
        self.robot_area_m2 = robot_area_m2
        # the largest blob that can be one robot; learn_looks raises it for a robot far bigger than usual
        self.max_area_m2 = 2.5 * robot_area_m2
        self.last_xy = np.asarray(start_xy, float).copy()     # last confirmed floor position per slot
        self.start_xy = np.asarray(start_xy, float).copy()
        self.t_since = np.zeros(2)
        self.cal = calib
        self.bg = bg
        # 10 cm past the floor edge, so a robot up on the wall rail stays inside the tracked area
        self.mask = floor_mask(calib, bg.shape[:2], inset_m=-0.10)
        self.z = centroid_z
        self.q = q_px
        self.r = meas_px ** 2
        self.gate = gate
        self.blur = blur_sigma
        # pixel area of a typical robot near the floor centre, for blob size limits
        c = calib.to_image(np.array([[0, 0, 0.0], [0.1, 0, 0.0], [0, 0.1, 0.0]]))
        a, b = c[1] - c[0], c[2] - c[0]
        px_per_m2 = abs(a[0] * b[1] - a[1] * b[0]) / 0.01
        self.min_area = max(30.0, 0.12 * robot_area_m2 * px_per_m2)
        uv0 = calib.to_image(np.c_[start_xy, np.full(2, centroid_z)])
        self.kf = [_KF(np.r_[uv0[k], 0, 0], np.diag([400.0, 400.0, 1e4, 1e4])) for k in range(2)]
        self.prev_gray: np.ndarray | None = None
        self.prev_uv = uv0.copy()
        self.hist: list[np.ndarray | None] = [None, None]
        # each robot's reference look, learned from its first clean frames (robots start in opposite
        # corners, so these are certainly the right robots). The running look may only drift within
        # reach of it: a track that slid onto the house bot or debris cannot re-teach itself.
        self.ref_hist: list[np.ndarray | None] = [None, None]
        self.ref_n = [0, 0]
        # the whole-fight colour pass (learn_looks): the two robots' looks from separated frames anywhere
        # in the fight, and their colour signatures. They become the reference looks when the robots
        # meet before the first clean frames have taught both; the clean frames until then vote on
        # which look is which robot
        self.looks: list[np.ndarray] | None = None
        self.look_sigs: list[np.ndarray] | None = None
        self.ref_sigs: list[np.ndarray] | None = None      # the signatures by robot, once named
        self._name_votes = [0.0, 0]
        self.bg_global: np.ndarray | None = None     # whole-fight background (set by the caller)
        # colours of the empty floor: a "blob" that is mostly floor-coloured in the current frame is a
        # ghost (the background still shows something that has left, such as the parked house bot)
        self.floor_bins = self._floor_bins(bg)
        self.area_ref: list[float | None] = [None, None]   # each robot's floor area (m2) when seen alone
        self.since_merge = 999
        self.parked: np.ndarray | None = None        # where something stood still this block (set by the caller)
        # object permanence: a robot that vanishes stays where it was last seen until something moves
        # there (seen in an event-camera style change mask), because robots do not teleport
        self.pin: list[np.ndarray | None] = [None, None]
        self.pin_motion = np.zeros(2)                # decayed count of changing pixels at the pin
        self.t_moved = np.full(2, np.nan)            # seconds since that spot first changed (nan: not yet)
        self.t_unseen = np.zeros(2)                  # seconds since measured at all, merged or not
        self.light_changed = False                   # this frame's light differs from the background's
        # unexplained robot-sized blobs followed over time: with one robot tracked, one that keeps moving
        # is the other robot (process of elimination; parked house bots and debris do not drive about)
        self.cands: list[dict] = []
        self.clock = 0.0
        self.prev_raw: np.ndarray | None = None
        self.house_seen: tuple | None = None         # (image position, radius px, clock) of the house bot
        # static clutter: seconds of evidence, per 4 px cell, that foreground there is not a robot (the
        # blinking lights and edges of a parked house bot, debris). See _learn_clutter.
        self.clutter = np.zeros((bg.shape[0] // 4 + 1, bg.shape[1] // 4 + 1), np.float32)
        # floor position where a lost track picked up a blob away from where it vanished, until the
        # track has travelled from there: a robot drives, a look-alike piece of the scenery does not
        self.unproven: list[np.ndarray | None] = [None, None]
        self.fg_tol = 0                              # alignment slack in px (a knocked, turned-back camera)
        self.one_size_s = 0.0                        # how long both tracks have shared one robot-sized blob
        self.pre_merge_uv: np.ndarray | None = None
        self.prefight_s = 0.0                        # seconds of video before the fight starts (set by the caller)

    def _split_merged(self, b: Blob, lab: np.ndarray, pred: np.ndarray) -> list[np.ndarray]:
        h0, h1 = self.hist
        if h0 is not None and h1 is not None and hist_dist(h0, h1) > 0.3 and not self.light_changed:
            xy = np.round(b.pixels).astype(int)
            v = lab[np.clip(xy[:, 1], 0, lab.shape[0] - 1), np.clip(xy[:, 0], 0, lab.shape[1] - 1)].astype(int) * 8 // 256
            idx = (v[:, 0] * 8 + v[:, 1]) * 8 + v[:, 2]
            p0, p1 = h0[idx], h1[idx]
            lab_ = np.where(p0 >= p1, 0, 1)
            ambiguous = np.abs(np.log(p0) - np.log(p1)) < 0.7
            if ambiguous.any():
                d = ((b.pixels[ambiguous][:, None, :] - pred[None]) ** 2).sum(-1)
                lab_[ambiguous] = d.argmin(1)
            parts = [b.pixels[lab_ == k] for k in range(2)]
            if min(len(parts[0]), len(parts[1])) >= 6:
                return parts
        return split_blob(b, pred)

    def step(self, frame: np.ndarray, dt: float, full: np.ndarray | None = None) -> dict:
        """full: the same frame at a higher resolution, if there is one, for the heading patches."""
        full = frame if full is None else full
        self.clock += dt
        for k in self.kf:
            k.predict(dt, self.q)
        # share of the floor that changed since the last frame, before any light correction: robots
        # moving and the arena lights switching, which every camera sees at the same instant (sync)
        raw = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        if getattr(self, "_n_floor", (None, 0))[0] is not self.mask:
            self._n_floor = (self.mask, int(self.mask.sum()))
        # counted under the mask rather than copied out of it: the same share, without a copy of the floor
        sync = float(np.count_nonzero((cv2.absdiff(raw, self.prev_raw) > 12) & self.mask) / self._n_floor[1]) \
            if self.prev_raw is not None and self.prev_raw.shape == raw.shape and self._n_floor[1] else np.nan
        self.prev_raw = raw
        lit = frame                     # as the arena lights left it: a flame makes its own light
        frame = self._match_lighting(frame)
        # the light needed no correction (most frames): the frame is the one already turned grey above
        gray = raw if frame is lit else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        mo = self._motion(gray)
        self._hold_pins(mo, dt)
        fg, thr = foreground(frame, self.bg, self.mask, blur_sigma=self.blur, tol_px=self.fg_tol)
        fg_block = fg
        # a robot that stops for long enough sinks into the rolling background and vanishes (exactly the
        # dead or stuck robots that matter). Where something stood still this block, and around a robot
        # that has gone missing, compare against the whole-fight background as well, in which a robot
        # parked for less than half the fight is absent.
        if self.bg_global is not None:
            lost = [s_ for s_ in range(2) if self.kf[s_].missing > 0 and np.isfinite(self.kf[s_].x[:2]).all()]
            near = self.parked.copy() if self.parked is not None else np.zeros_like(fg)
            r = int(max(12, 2.5 * np.sqrt(self.min_area / 0.12 / np.pi)))
            for s_ in lost:
                cx, cy = (int(round(v)) for v in self.kf[s_].x[:2])
                cv2.circle(near.view(np.uint8), (cx, cy), r, 1, -1)
            if near.any():
                fg_g, _ = foreground(frame, self.bg_global, self.mask, blur_sigma=self.blur, tol_px=self.fg_tol)
                fg = fg | (fg_g & near)
        bl = blobs(fg, self.min_area)
        # the house bot (Fluffy / Flo, about 0.32 m2) is far larger than any robot of the class: it is
        # recorded separately and never assigned to a robot track
        pred = np.array([k.x[:2] for k in self.kf])
        house, house_boxes = None, []
        if bl and self.house_area_m2:
            areas = np.array([b.area for b in bl]) * self._m2_per_px2(np.array([[b.cx, b.cy] for b in bl]))
            r_px = np.sqrt(self.robot_area_m2 / np.pi / self._m2_per_px2(pred))
            keep = np.ones(len(bl), bool)
            for i in np.argsort(-areas):
                if areas[i] <= self.house_area_m2:
                    break
                b = bl[i]
                d = np.sqrt(((b.pixels[:, None, :] - pred[None]) ** 2).sum(-1)).min(0)
                if (d < r_px).any():
                    # holds a predicted robot: two robots in contact, a robot against the house bot, or a
                    # track that already slid onto the house bot. Only the last looks like neither robot.
                    lab0 = PixelLab(frame) if frame.ndim == 3 else np.dstack([frame] * 3)
                    hb = lab_hist(lab0, b.pixels)
                    looks = [hist_dist(r, hb) for r in self.ref_hist if r is not None]
                    if len(looks) < 2 or min(looks) < 0.45 or areas[i] < 2.0 * self.house_area_m2:
                        continue
                x, y, w, h = b.bbox
                if b.area / max(w * h, 1) < 0.4:
                    continue        # diffuse (smoke, a lighting change), not a solid machine
                if house is None:
                    house = np.array([b.cx, b.cy])
                    self.house_seen = (house, float(np.sqrt(b.area / np.pi)), self.clock)
                house_boxes.append(b.bbox)
                keep[i] = False
            bl = [b for i, b in enumerate(bl) if keep[i]]
        lab = PixelLab(frame) if frame.ndim == 3 else np.dstack([frame] * 3)      # read at blob pixels only
        if bl and self.floor_bins is not None:
            ff = [self._floor_frac(lab, b.pixels) for b in bl]
            ghost = [f > 0.85 or (f > 0.75 and not (self._llr_ready() and abs(self._llr(lab, b.pixels)) > self.SURE))
                     for b, f in zip(bl, ff)]
            # floor colours alone do not make a ghost: a bare aluminium robot on a grey floor has them too.
            # A ghost shows the usual floor of that spot; a robot differs from the whole fight's background
            if self.bg_global is not None:
                ghost = [g and not self._unusual(frame, b.pixels, thr) for b, g in zip(bl, ghost)]
            bl = [b for b, g in zip(bl, ghost) if not g]
        meas: list[np.ndarray | None] = [None, None]
        pixsets: list[np.ndarray | None] = [None, None]
        merged = [False, False]
        used = set()
        jumped = [False, False]
        if bl:
            bxy = backproject(self.cal.theta, np.array([[b.cx, b.cy] for b in bl]), self.z,
                              self.cal.cx, self.cal.cy)[:, :2]
            # what a track that has lost its robot may never take (this is how a track ends up parked on
            # the house bot): a blob on static clutter, and, away from the pin, a blob that shows only
            # against the whole-fight background. Such a thing has stood there long enough to be part
            # of this block's background, and the one robot that may have done that unseen is the one
            # that stopped at the pin.
            clut = np.array([self._on_clutter(b.pixels) for b in bl])
            old = np.array([fg_block[b.pixels[:, 1].astype(int), b.pixels[:, 0].astype(int)].mean() < 0.5 for b in bl])
            # nor may a track that is still following its robot step onto it: in a scrum beside a parked
            # house bot or a blinking hazard box, the track would stay on the scenery when the robots leave
            veto = np.tile(clut, (2, 1))
            for s_ in range(2):
                if self.pin[s_] is not None:
                    pin_xy = backproject(self.cal.theta, self.pin[s_][None], self.z, self.cal.cx, self.cal.cy)[0, :2]
                    veto[s_] = clut | (old & (np.linalg.norm(bxy - pin_xy, axis=1) > 0.45))
            pos = np.array([[self.kf[s].mahal(np.array([b.cx, b.cy]), self.r + b.area / 4) for b in bl]
                            for s in range(2)])
            pos[veto] = np.inf
            bh = [lab_hist(lab, b.pixels) for b in bl]
            if self._llr_ready() and not self.light_changed:
                # e > 0: the blob's colours are more likely under robot 0's colour model than robot 1's.
                # Colours both robots share (dark bodies, shadows, floor fringe) cancel out; distinctive
                # ones (a teal arm, a purple accent) decide.
                e = np.array([self._llr(lab, b.pixels) for b in bl])
                app = np.vstack([np.clip(-e, 0, None), np.clip(e, 0, None)]) / 4.0     # 0 = looks like it
                distinct = True
                look = self.ref_hist
            else:
                e = np.zeros(len(bl))
                look = [self.ref_hist[s] if self.ref_n[s] >= 60 else self.hist[s] for s in range(2)]
                app = np.array([[hist_dist(look[s], h) for h in bh] for s in range(2)])
                distinct = (look[0] is not None and look[1] is not None and hist_dist(*look) > 0.3
                            and not self.light_changed)
            # merged blob: the same blob is best for both robots
            best = pos.argmin(1)
            if best[0] == best[1]:
                # a track unseen for a while does not join a merged blob unless it was last seen right
                # there: a robot that vanished elsewhere (stopped and faded, hidden) is not this one
                b = bl[best[0]]
                for s in range(2):
                    if self.t_unseen[s] > 0.5 and np.hypot(*(self.prev_uv[s] - [b.cx, b.cy])) > \
                            2.5 * self._radius_px(self.prev_uv[s], s):
                        pos[s, best[0]] = np.inf
                best = pos.argmin(1)
            one = best[0] == best[1] and self._one_size(bl[best[0]], 1.15)
            self.one_size_s = self.one_size_s + dt if one else 0.0
            if best[0] == best[1] and (self._one_robot(bl[best[0]], e[best[0]], app[:, best[0]], look)
                                       or self.one_size_s > 2.0):
                # the shared blob is the size of one robot: it is one robot, and the other track has lost
                # its robot (stopped and faded into the background, hidden, or the track wandered off).
                # Give the blob to the robot it looks like; the other goes missing and gets searched for.
                # Colours that cannot say which robot it is do not keep two tracks on a blob no bigger than
                # one robot for long: after two seconds, the colours' lean decides, and the other track is
                # put back where it was before the contact (a robot killed in a scrum stays where it died)
                s_own = (0 if e[best[0]] > 0 else 1) if self._llr_ready() else int(np.argmin(app[:, best[0]]))
                pos[1 - s_own, best[0]] = np.inf
                best = pos.argmin(1)
                if self.one_size_s > 2.0 and self.pre_merge_uv is not None:
                    self.prev_uv[1 - s_own] = self.pre_merge_uv[1 - s_own]
            if best[0] == best[1] and pos[0, best[0]] < self.gate * 4 and pos[1, best[1]] < self.gate * 4:
                others = [j for j in range(len(bl)) if j != best[0]]
                alt = [min(others, key=lambda j: pos[s, j]) if others else None for s in range(2)]
                use_split = True
                for s in range(2):
                    j = alt[s]
                    if j is not None and pos[s, j] < self.gate and pos[s, j] < pos[1 - s, j]:
                        use_split = False
                if use_split:
                    parts = self._split_merged(bl[best[0]], lab, pred)
                    for s in range(2):
                        if len(parts[s]) >= 6:
                            meas[s] = parts[s].mean(0)
                            pixsets[s] = parts[s]
                            merged[s] = True
                    used.add(best[0])
            if not any(merged):
                recent = self.since_merge < 20
                if distinct:
                    w_pos = 0.15 if recent else 1.0
                    # with colour models, compare blobs against each other: of two blobs that both look
                    # like robot 0, robot 0 takes the one that looks more like it
                    # (saturating, so a far blob that only looks a little more alike cannot win on looks)
                    look_cost = -0.66 * np.tanh(np.vstack([e, -e]) / 2.0) if self._llr_ready() and not self.light_changed else app
                    cost = w_pos * np.minimum(pos / self.gate, 6.0) + (3.0 if recent else 1.0) * look_cost / 0.3
                    ok = (pos < self.gate * (16 if recent else 1)) | (app < 0.25)
                else:
                    cost = pos / self.gate
                    ok = pos < self.gate * (4 if recent else 1)
                # a lost track is not gated by its prediction, which has coasted on for as long as it has
                # been lost: where it may pick its robot back up is judged from where it vanished (below)
                ok[[self.pin[s_] is not None for s_ in range(2)]] = True
                # a blob far bigger than a robot is not one robot (house bot, robot + house bot, debris pile)
                barea = np.array([b.area for b in bl]) * self._m2_per_px2(np.array([[b.cx, b.cy] for b in bl]))
                ok &= (barea <= self.max_area_m2)[None, :]
                # robots do not teleport. A track is in one of three states: seen last frame (alone or
                # in contact), so within a frame's travel of where it was seen; vanished with nothing moving
                # at that spot since, so still there (a stopped robot that sank into the background), give
                # or take a slow creep; vanished and the spot has changed since, so within driving range
                # of it since the change
                away = np.zeros((2, len(bl)), bool)
                driving = None
                for s_ in range(2):
                    held = self.pin[s_] is not None and np.isnan(self.t_moved[s_])
                    ref = self.pin[s_] if self.pin[s_] is not None else self.prev_uv[s_]
                    d = np.linalg.norm(bxy - backproject(self.cal.theta, ref[None], self.z, self.cal.cx,
                                                         self.cal.cy)[0, :2], axis=1)
                    if self.pin[s_] is None:
                        near_ok = d <= self.v_max * dt + 0.35 + (0.3 if self.since_merge < 2 else 0.0)
                    elif held:
                        near_ok = d <= 0.45 + 0.5 * self.t_unseen[s_]
                    else:
                        near_ok = d <= self.v_max * self.t_moved[s_] + 0.45
                    if self._llr_ready() and not self.light_changed:
                        sure = (e > self.SURE) if s_ == 0 else (e < -self.SURE)
                        other = (e < -self.SURE) if s_ == 0 else (e > self.SURE)
                        ok[s_] &= ~other            # never take a blob that surely is the other robot
                        if self.t_since[s_] > 0.5:
                            # out of clean sight for a while (lost, or in contact): only a blob whose colours
                            # clearly say "this robot" may continue the track, unless it sits right where
                            # a stopped robot vanished
                            ok[s_] &= sure | (held & (d <= 0.45))
                    else:
                        sure = distinct & (app[s_] < 0.2) & (app[1 - s_] > 0.45)
                        if self.light_changed and (self.pin[s_] is not None or self.t_since[s_] > 0.5):
                            # in light one gain cannot undo, colours say nothing, and light streaks on the
                            # rails show as blobs (a 3 lb robot's track sat on one for the last 5 s of a
                            # fight). What a robot does that a streak cannot is drive about: lost, or out of
                            # clean sight for a while, a track continues only onto a blob that has been
                            # driving about for the last second, or one right where it was last seen; and
                            # never onto one overlapping the other robot (a robot can show as two blobs)
                            if driving is None:
                                driving = self._driving(bxy)
                            ok[s_] &= driving | (d <= 0.45)
                            if self.pin[1 - s_] is None and np.isfinite(self.prev_uv[1 - s_]).all():
                                o_xy = backproject(self.cal.theta, self.prev_uv[1 - s_][None], self.z, self.cal.cx,
                                                   self.cal.cy)[0, :2]
                                ok[s_] &= np.linalg.norm(bxy - o_xy, axis=1) > 1.5 * np.sqrt(self.robot_area_m2 / np.pi)
                    # fragments (a wheel, a shadow edge, a piece of debris) are not a whole robot
                    if self.area_ref[s_] is not None:
                        ok[s_] &= barea >= 0.3 * self.area_ref[s_]
                    # a clear look match may override the travel limit only once a track has been lost for
                    # a while (recovery from a track that slid onto the wrong robot or debris); for a robot
                    # held where it stopped, only an overwhelming one
                    far_ok = sure & ((np.abs(e) > 2 * self.SURE) if held else (self.t_unseen[s_] > 0.5))
                    ok[s_] &= near_ok | far_ok
                    ok[s_] &= ~veto[s_]
                    away[s_] = (d > 0.45) & (self.pin[s_] is not None)
                for s, j in assign(ok, cost):
                    meas[s] = np.array([bl[j].cx, bl[j].cy])
                    pixsets[s] = bl[j].pixels
                    used.add(j)
                    jumped[s] = bool(away[s, j])
            self._eliminate(bl, used, meas, pixsets, merged, e, lab, clut | old, jumped)
            self._learn_clutter(bl, used, meas, dt)
            # learn appearance only from clean, well-separated frames in the usual light
            if not any(merged) and not self.light_changed:
                for s in range(2):
                    if pixsets[s] is not None and len(pixsets[s]) > 20:
                        h = lab_hist(lab, pixsets[s])
                        k = min(1.0, float(self.cal.floor_m[0]) / 4.8768)   # an 8 ft cage is half the size
                        away = np.linalg.norm(self.last_xy[s] - self.start_xy[s]) > 0.5 * k
                        apart = np.linalg.norm(self.last_xy[0] - self.last_xy[1]) > 1.0 * k
                        sure = self.since_merge >= 999 and self.unproven[s] is None     # no contact yet
                        if self.looks is not None and away and sure:
                            # still its own robot for certain, and off its coloured corner zone (on it,
                            # Grim Ripper's blob read as Grandeur's look): its blob votes for which of
                            # the whole-fight looks is this robot's
                            self._name_votes[0] += (1 if s == 0 else -1) * self._llr(lab, pixsets[s], ref=self.looks)
                            self._name_votes[1] += 1
                        if self.ref_n[s] < 60 and away and apart and sure:
                            # still sure which robot is which (no contact yet), and off the coloured
                            # corner zone, whose tint would otherwise end up in the robot's colour model
                            self.ref_hist[s] = h if self.ref_hist[s] is None else \
                                (self.ref_hist[s] * self.ref_n[s] + h) / (self.ref_n[s] + 1)
                            self.ref_n[s] += 1
                        elif self._llr_ready():
                            ev = self._llr(lab, pixsets[s])
                            if (ev < 0) if s == 0 else (ev > 0):
                                continue        # does not look like this robot: do not learn from it
                        self.hist[s] = h if self.hist[s] is None else 0.9 * self.hist[s] + 0.1 * h
                        # floor area of this robot seen alone (the blob's full pixel count, not the subsample)
                        bmatch = [b for b in bl if np.allclose([b.cx, b.cy], meas[s])]
                        if bmatch:
                            am = bmatch[0].area * float(self._m2_per_px2(meas[s][None])[0])
                            self.area_ref[s] = am if self.area_ref[s] is None else 0.95 * self.area_ref[s] + 0.05 * am
        if any(merged):
            if self.since_merge >= 999 and self.looks is not None and not self._llr_ready() and self._name_votes[1] >= 10:
                # first contact, before the first clean frames were enough to learn both looks from: the
                # whole-fight looks become the reference looks, each given to the robot the votes name
                o = slice(None) if self._name_votes[0] >= 0 else slice(None, None, -1)
                self.ref_hist, self.ref_sigs, self.ref_n = list(self.looks[o]), list(self.look_sigs[o]), [60, 60]
            if self.since_merge > 0:
                self.pre_merge_uv = self.prev_uv.copy()     # where each was last seen apart
            self.since_merge = 0
            for k in self.kf:      # a hit may have changed the velocity: forget the old one
                k.P[2:, 2:] = np.maximum(k.P[2:, 2:], np.eye(2) * 1e5)
        else:
            self.since_merge += 1
        out = {"uv": np.full((2, 2), np.nan), "area": np.zeros(2), "merged": np.array(merged),
               "missing": np.zeros(2, bool), "elong": np.full(2, np.nan),
               "patch": np.zeros((2, PATCH_N, PATCH_N), np.uint8),
               "footprint": np.full((2, 2), np.nan), "activity": np.full(2, np.nan),
               "app": np.zeros((2, SIG_BINS), np.float32)}

        for s_ in range(2):
            if pixsets[s_] is not None and not merged[s_] and len(pixsets[s_]) > 20:
                out["app"][s_] = color_signature(lab, pixsets[s_])
        for s in range(2):
            if meas[s] is None:
                self.kf[s].missing += 1
                self.t_since[s] += dt
                self.t_unseen[s] += dt
                out["missing"][s] = True
                if self.pin[s] is None and np.isfinite(self.prev_uv[s]).all():
                    self.pin[s] = self.prev_uv[s].copy()
                    self.pin_motion[s], self.t_moved[s] = 0.0, np.nan
                continue
            self.kf[s].missing = 0
            self.t_unseen[s] = 0.0
            self.pin[s] = None
            if not merged[s]:
                xy = backproject(self.cal.theta, meas[s][None], self.z, self.cal.cx, self.cal.cy)[0, :2]
                if np.isfinite(xy).all():
                    self.last_xy[s] = xy
                    if jumped[s]:
                        self.unproven[s] = xy
                    elif self.unproven[s] is not None and np.linalg.norm(xy - self.unproven[s]) > self.PROVE_M:
                        self.unproven[s] = None       # it drove away from there: a robot
                self.t_since[s] = 0.0
            else:
                self.t_since[s] += dt
            r = self.r * (16.0 if merged[s] else 1.0)
            self.kf[s].update(meas[s], r)
            out["uv"][s] = meas[s]
            out["area"][s] = len(pixsets[s]) if merged[s] else next(b.area for b in bl if np.allclose([b.cx, b.cy], meas[s]))
            if not merged[s]:
                _, out["elong"][s], Lm, Wm = _orientation_floor(pixsets[s], self.cal, self.z)
                out["footprint"][s] = [Lm, Wm]
                out["patch"][s] = self._patch(full, fg, xy)
        # weapon / blob activity: temporal difference inside each robot box, motion compensated
        if self.prev_gray is not None:
            for s in range(2):
                if np.isfinite(out["uv"][s]).all() and np.isfinite(self.prev_uv[s]).all():
                    out["activity"][s] = _activity(gray, self.prev_gray, out["uv"][s], self.prev_uv[s],
                                                   int(np.sqrt(max(out["area"][s], 50)) * 0.6))
        self.prev_gray = gray
        self.prev_uv = np.where(np.isfinite(out["uv"]), out["uv"], self.prev_uv)
        # fire and smoke colour signals inside the floor
        if frame.ndim == 3:
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            # fire from the frame as lit, not light-matched: a gain that undoes purple stage light turns
            # bright white floor lettering orange (a 3 lb "fire" for 3 s while the lights were purple)
            fire = cv2.inRange(hsv if frame is lit else cv2.cvtColor(lit, cv2.COLOR_BGR2HSV), FIRE_HSV_LO,
                               FIRE_HSV_HI).astype(bool) & fg
            for x, y, w, h in house_boxes:      # the 3 lb house bot's big red button is not a fire
                fire[max(y - 4, 0):y + h + 4, max(x - 4, 0):x + w + 4] = False
            ys, xs = np.nonzero(fire) if fire.any() else (np.empty(0, int), np.empty(0, int))   # mostly no fire
            out["fire_px"] = int(len(xs))
            out["fire_xy"] = np.array([xs.mean(), ys.mean()]) if len(xs) else np.full(2, np.nan)
            sat, val = hsv[..., 1], hsv[..., 2]
            if getattr(self, "_bgv_of", None) is not self.bg:       # the background changes per block only
                self._bgv = cv2.cvtColor(self.bg, cv2.COLOR_BGR2HSV)[..., 2] if self.bg.ndim == 3 else self.bg
                self._bgv_of = self.bg
            bgv = self._bgv
            # val > bgv + 25, as an 8-bit difference that stops at zero (no copy of either in wider integers)
            smoke = (sat < 40) & (cv2.subtract(val, bgv) > 25) & self.mask
            out["smoke_px"] = int(np.count_nonzero(smoke))
        else:
            out["fire_px"], out["fire_xy"], out["smoke_px"] = 0, np.full(2, np.nan), 0
        out["n_other"] = int(len(bl) - len(used))
        out["held"] = np.array([out["missing"][s] and self.pin[s] is not None and np.isnan(self.t_moved[s])
                                for s in range(2)])
        out["motion"] = sync
        out["house_uv"] = house if house is not None else np.full(2, np.nan)
        out["fg"] = fg
        return out

    SURE = 1.0       # mean log-likelihood ratio per pixel beyond which a blob is surely one robot
    CLUTTER_S = 2.0  # seconds of evidence that make a spot static clutter (kept up to twice that)
    PROVE_M = 0.6    # travel that proves a re-acquired blob is a robot (more than a house bot is wide)
    _LOG = np.log1p(np.arange(256, dtype=np.float32))

    def _match_lighting(self, frame: np.ndarray) -> np.ndarray:
        """Undo a light change of any colour or pattern (stage colours, flashes, dimming, one side lit):
        a gain per colour channel that varies smoothly over the cage, from robust medians on a coarse
        grid, so the floor matches the background before any colour or brightness comparison.
        Sets light_changed when one global gain cannot explain the change: colours are then not
        trusted for identity until the light is back."""
        self.light_changed = False
        if frame.ndim != 3 or self.bg.ndim != 3 or frame.shape != self.bg.shape:
            return frame
        m = self.mask
        idx, tiles = self._light_samples(m)
        fr, bg = frame.reshape(-1, 3), self.bg.reshape(-1, 3)
        lb = getattr(self, "_lit_bg", None)        # the background's samples change per block only
        if lb is None or lb[0] is not self.bg or lb[1] is not idx:
            lb = self._lit_bg = (self.bg, idx, bg[idx].astype(np.float32) + 1.0)
        fs, bs = fr[idx].astype(np.float32) + 1.0, lb[2]
        glob = np.median(bs / fs, axis=0)
        resid = float(np.median(np.abs(fs * glob - bs)))
        if resid < 2.5 and np.all(np.abs(glob - 1.0) < 0.06):
            return frame
        self.light_changed = resid > 3.0 or bool(np.any(np.abs(glob - 1.0) > 0.15))
        H, W = m.shape
        G = np.empty((3, 4, 3), np.float32)
        for (i, j), (ti, n) in tiles.items():
            r = (bg[ti].astype(np.float32) + 1.0) / (fr[ti].astype(np.float32) + 1.0)
            G[i, j] = np.clip(np.median(r, axis=0), glob / 1.25, glob * 1.25) if n > 300 else glob
        G = cv2.resize(G, (W, H), interpolation=cv2.INTER_LINEAR)
        return np.clip((frame.astype(np.float32) + 1.0) * G - 1.0, 0, 255).astype(np.uint8)

    def _light_samples(self, m: np.ndarray) -> tuple[np.ndarray, dict]:
        """The floor pixels _match_lighting reads, as flat indices: every 16th floor pixel, and every 4th
        of each of 3 x 4 tiles with the tile's floor pixel count. Worked out once per mask: picking them
        out of every full frame cost more than the medians."""
        if getattr(self, "_lit_mask", None) is not m:
            H, W = m.shape
            tiles = {}
            for i in range(3):
                for j in range(4):
                    y0, y1, x0, x1 = i * H // 3, (i + 1) * H // 3, j * W // 4, (j + 1) * W // 4
                    ty, tx = np.nonzero(m[y0:y1, x0:x1])
                    tiles[(i, j)] = (((y0 + ty) * W + x0 + tx)[::4], ty.size)
            self._lit_mask, self._lit = m, (np.flatnonzero(m)[::16], tiles)
        return self._lit

    def _motion(self, gray: np.ndarray) -> np.ndarray | None:
        """Event-camera style change mask: pixels whose log brightness changed since the last frame by
        more than the frame-wide change (lighting flicker, the arena strobe)."""
        if self.prev_gray is None or self.prev_gray.shape != gray.shape:
            return None
        # log brightness by table lookup; the previous frame's was worked out on the last call
        prev = getattr(self, "_log_prev", (None, None))
        L0 = prev[1] if prev[0] is self.prev_gray else cv2.LUT(self.prev_gray, self._LOG)
        L1 = cv2.LUT(gray, self._LOG)
        self._log_prev = (gray, L1)
        d = L1 - L0
        idx = self._light_samples(self.mask)[0]
        d -= float(np.median(d.ravel()[idx]))
        np.abs(d, out=d)
        mo = (d > 0.12) & self.mask
        # a large share of the floor changing at once is the light switching, not motion: unknown
        if getattr(self, "_n_floor", (None, 0))[0] is not self.mask:
            self._n_floor = (self.mask, int(self.mask.sum()))
        return None if mo.sum() > 0.05 * self._n_floor[1] else mo

    def _hold_pins(self, motion: np.ndarray | None, dt: float) -> None:
        """Keep each vanished robot's prediction where it was last seen until that spot changes."""
        for s in range(2):
            p = self.pin[s]
            if p is None:
                continue
            if not np.isnan(self.t_moved[s]):
                self.t_moved[s] += dt
                continue
            if motion is not None:
                r = self._radius_px(p, s)
                x0, y0 = max(int(p[0] - 1.3 * r), 0), max(int(p[1] - 1.3 * r), 0)
                n = int(motion[y0:int(p[1] + 1.3 * r) + 1, x0:int(p[0] + 1.3 * r) + 1].sum())
                self.pin_motion[s] = 0.7 * self.pin_motion[s] + n
                if self.pin_motion[s] > 0.3 * np.pi * r * r:      # something is moving there
                    self.t_moved[s] = 0.0
                    continue
            self.kf[s].x[:2] = p
            self.kf[s].x[2:] = 0.0

    def _on_clutter(self, pix: np.ndarray) -> bool:
        """Does most of a blob lie where static clutter has been seen?"""
        c = (pix / 4).astype(int)
        return bool((self.clutter[c[:, 1], c[:, 0]] >= self.CLUTTER_S).mean() > 0.5)

    def _learn_clutter(self, bl, used, meas, dt: float) -> None:
        """Remember where blobs that no track took keep showing up. A robot that is lost but in view is
        taken within half a second (by its colours) or drives (and so does not dwell on one spot), so
        foreground that stays unclaimed on one spot for seconds is scenery: a parked house bot's lights
        and edges, debris. Nothing is learned within a robot's length of where a robot is or was last
        seen (its own shadow, wheels and fragments), nor in odd light. Evidence fades 20 times slower
        than it builds, so a spot the house bot has left is free again within a minute or so."""
        if self.light_changed:
            return
        at = np.array([meas[s] if meas[s] is not None else self.pin[s] if self.pin[s] is not None
                       else self.prev_uv[s] for s in range(2)])
        at = backproject(self.cal.theta, at, self.z, self.cal.cx, self.cal.cy)[:, :2]
        seen = np.zeros(self.clutter.shape, bool)
        for j, b in enumerate(bl):
            if j in used:
                continue
            xy = backproject(self.cal.theta, np.array([[b.cx, b.cy]]), self.z, self.cal.cx, self.cal.cy)[0, :2]
            if np.nanmin(np.linalg.norm(at - xy, axis=1)) > 0.45:
                c = (b.pixels / 4).astype(int)
                seen[c[:, 1], c[:, 0]] = True
        # before the fight starts the robots sit on their start squares: anything else that shows is scenery
        gain = 2 * self.CLUTTER_S if self.clock < self.prefight_s else dt
        self.clutter = np.clip(self.clutter + np.where(seen, gain, -0.05 * dt), 0.0, 2 * self.CLUTTER_S)

    def _eliminate(self, bl, used, meas, pixsets, merged, e, lab, clut, jumped) -> None:
        """Follow the blobs no robot track took. If one robot is tracked and the other has been lost for
        a while, a robot-sized blob that has been driving about for the last second is the lost robot,
        whatever its colours say (unless they surely say it is the tracked one). A track that sits on
        a blob it jumped to and has not travelled since counts as lost here: if it is on a look-alike
        piece of scenery, the robot driving about takes the track back and the spot becomes clutter."""
        free = [j for j in range(len(bl)) if j not in used]
        xy = backproject(self.cal.theta, np.array([[bl[j].cx, bl[j].cy] for j in free]).reshape(-1, 2), self.z,
                         self.cal.cx, self.cal.cy)[:, :2] if free else np.zeros((0, 2))
        area = np.array([bl[j].area for j in free]) * self._m2_per_px2(
            np.array([[bl[j].cx, bl[j].cy] for j in free]).reshape(-1, 2)) if free else np.zeros(0)
        seen = []
        for k, j in enumerate(free):
            if not 0.3 * self.robot_area_m2 <= area[k] <= 1.2 * self.max_area_m2:
                continue
            d = [np.linalg.norm(c["xy"][-1][1] - xy[k]) for c in self.cands]
            if d and min(d) < 0.5 and int(np.argmin(d)) not in seen:
                c = self.cands[int(np.argmin(d))]
                seen.append(int(np.argmin(d)))
            else:
                c = dict(xy=[])
                self.cands.append(c)
                seen.append(len(self.cands) - 1)
            c["xy"].append((self.clock, xy[k]))
            c["xy"] = [q for q in c["xy"] if self.clock - q[0] <= 1.5]
            c["blob"], c["area"], c["e"] = j, area[k], float(e[j]) if len(e) else 0.0
        self.cands = [c for i, c in enumerate(self.cands) if i in seen]
        lost = [s for s in range(2) if (meas[s] is None and self.t_unseen[s] > 0.5)
                or (self.unproven[s] is not None and not jumped[s])]
        if any(merged) or self.light_changed:
            return                           # in odd light the foreground itself is not to be trusted
        if len(lost) == 2 and meas[0] is None and meas[1] is None:
            self._eliminate_both(bl, used, meas, pixsets, clut)
            return
        if len(lost) != 1 or meas[1 - lost[0]] is None:
            return
        s = lost[0]
        movers = self._movers(bl, clut, s)
        if len(movers) == 1:
            if self.unproven[s] is not None:
                # the spot the track jumped to and never left was not the robot
                u, r = self.prev_uv[s] / 4, self._radius_px(self.prev_uv[s], s) / 4
                yy, xx = np.ogrid[:self.clutter.shape[0], :self.clutter.shape[1]]
                self.clutter[(xx - u[0]) ** 2 + (yy - u[1]) ** 2 <= r * r] = 2 * self.CLUTTER_S
                used.difference_update(j for j in list(used) if meas[s] is not None
                                       and np.allclose([bl[j].cx, bl[j].cy], meas[s]))
                self.unproven[s] = None
            b = bl[movers[0]["blob"]]
            meas[s] = np.array([b.cx, b.cy])
            pixsets[s] = b.pixels
            used.add(movers[0]["blob"])
            self.cands = [c for c in self.cands if c is not movers[0]]     # by identity: they hold arrays

    def _movers(self, bl, clut, s: int) -> list[dict]:
        """Unclaimed robot-sized blobs that have been driving about for the last second and could be
        robot s (not jitter in place, the house bot, static clutter, the wrong size, or surely the other)."""
        out = []
        for c in self.cands:
            if not _drives(c):
                continue
            if self.house_seen is not None and self.clock - self.house_seen[2] < 2.0 and \
                    np.linalg.norm(np.array([bl[c["blob"]].cx, bl[c["blob"]].cy]) - self.house_seen[0]) < 1.5 * self.house_seen[1]:
                continue                     # part of the house bot
            if self.area_ref[s] is not None and not 0.4 <= c["area"] / self.area_ref[s] <= 2.5:
                continue
            if clut[c["blob"]]:
                continue                     # static clutter, or long parked: not a robot driving about
            if self._llr_ready() and not self.light_changed and ((c["e"] > self.SURE) if s == 1 else (c["e"] < -self.SURE)):
                continue                     # surely the other robot
            out.append(c)
        return out

    def _driving(self, xy: np.ndarray) -> np.ndarray:
        """Which of these floor positions carry on an unclaimed blob that has been driving about."""
        out = np.zeros(len(xy), bool)
        for c in self.cands:
            if _drives(c):
                out |= np.linalg.norm(xy - c["xy"][-1][1], axis=1) < 0.5
        return out

    def _eliminate_both(self, bl, used, meas, pixsets, clut) -> None:
        """Both tracks lost while exactly two robot-sized blobs drive about: those are the two robots.
        Robots that look alike never give a lost track the sure colour match it waits for, and would stay
        lost for the rest of the fight. The pairing follows the colours if they lean either way, else the
        pins; the whole-fight relabelling and the other cameras settle it afterwards."""
        m = [self._movers(bl, clut, s_) for s_ in range(2)]
        both = [c for c in m[0] if any(c is c2 for c2 in m[1])]
        if len(both) != 2 or len(m[0]) != 2 or len(m[1]) != 2:
            return
        a, b = both
        if self._llr_ready() and a["e"] != b["e"]:
            first = a if a["e"] > b["e"] else b      # the one that looks more like robot 0
        else:
            pins = [self.pin[s_] if self.pin[s_] is not None else self.prev_uv[s_] for s_ in range(2)]
            pa, pb = (np.array([bl[c["blob"]].cx, bl[c["blob"]].cy]) for c in (a, b))
            keep = np.linalg.norm(pa - pins[0]) + np.linalg.norm(pb - pins[1])
            swap = np.linalg.norm(pb - pins[0]) + np.linalg.norm(pa - pins[1])
            first = a if keep <= swap else b
        for s_, c in ((0, first), (1, b if first is a else a)):
            bb = bl[c["blob"]]
            meas[s_] = np.array([bb.cx, bb.cy])
            pixsets[s_] = bb.pixels
            used.add(c["blob"])
        self.cands = [c for c in self.cands if c is not a and c is not b]

    def _patch(self, full: np.ndarray, fg: np.ndarray, xy: np.ndarray) -> np.ndarray:
        """Top-down grey view of the robot at floor position xy for headings(): its own blob only, 0
        elsewhere. All 0 where the camera looks down at the robot from less than 30 degrees above the
        floor: its sides and height then smear over the top view and a turn no longer looks like one."""
        out = np.zeros((PATCH_N, PATCH_N), np.uint8)
        d = self.cal.center - [xy[0], xy[1], self.z]
        if not np.isfinite(xy).all() or d[2] < 0.5 * np.linalg.norm(d):
            return out
        half = 1.5 * np.sqrt(self.robot_area_m2 / np.pi)
        n, lab = cv2.connectedComponents(_topdown(fg.astype(np.uint8), self.cal, xy, self.z, half, PATCH_N))
        q = PATCH_N // 3
        mid = np.bincount(lab[q:-q, q:-q].ravel(), minlength=2)[1:]
        if n < 2 or mid.max() == 0:
            return out
        cal = self.cal if full.shape[1] == self.cal.width else self.cal.scaled(full.shape[1], full.shape[0])
        img = _topdown(full, cal, xy, self.z, half, PATCH_N)
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        return np.where(lab == mid.argmax() + 1, np.maximum(g, 1), 0).astype(np.uint8)

    def _radius_px(self, uv: np.ndarray, s: int) -> float:
        a = self.area_ref[s] or self.robot_area_m2
        return float(np.sqrt(a / np.pi / max(float(self._m2_per_px2(np.asarray(uv, float)[None])[0]), 1e-9)))

    def _floor_bins(self, bg: np.ndarray, bins: int = 8, cover: float = 0.9) -> np.ndarray | None:
        if bg is None or bg.ndim != 3:
            return None
        lab = cv2.cvtColor(bg, cv2.COLOR_BGR2LAB)
        px = lab[self.mask].astype(int) * bins // 256
        if len(px) < 500:
            return None
        idx = (px[:, 0] * bins + px[:, 1]) * bins + px[:, 2]
        h = np.bincount(idx, minlength=bins ** 3).astype(float)
        order = np.argsort(-h)
        keep = order[: int(np.searchsorted(np.cumsum(h[order]) / h.sum(), cover)) + 1]
        m = np.zeros(bins ** 3, bool)
        m[keep] = True
        return m

    def _unusual(self, frame: np.ndarray, pix: np.ndarray, thr: float) -> bool:
        """Do most of these pixels differ from the whole fight's background (not the usual floor there)?"""
        xy = np.round(pix).astype(int)
        H, W = frame.shape[:2]
        y, x = np.clip(xy[:, 1], 0, H - 1), np.clip(xy[:, 0], 0, W - 1)
        d = np.abs(frame[y, x].astype(np.int16) - self.bg_global[y, x].astype(np.int16))
        return bool(((d.max(-1) if d.ndim > 1 else d) > thr).mean() > 0.5)

    def _floor_frac(self, lab: np.ndarray, pix: np.ndarray, bins: int = 8) -> float:
        if self.floor_bins is None or not len(pix):
            return 0.0
        xy = np.round(pix).astype(int)
        H, W = lab.shape[:2]
        v = lab[np.clip(xy[:, 1], 0, H - 1), np.clip(xy[:, 0], 0, W - 1)].astype(int) * bins // 256
        idx = (v[:, 0] * bins + v[:, 1]) * bins + v[:, 2]
        return float(self.floor_bins[idx].mean())

    def _llr_ready(self) -> bool:
        return self.ref_n[0] >= 30 and self.ref_n[1] >= 30

    def _llr(self, lab: np.ndarray, pix: np.ndarray, bins: int = 8, ref: list | None = None) -> float:
        """Mean log(p_robot0 / p_robot1) of the pixels' colours under the two reference colour models."""
        ref = self.ref_hist if ref is None else ref
        xy = np.round(pix).astype(int)
        H, W = lab.shape[:2]
        v = lab[np.clip(xy[:, 1], 0, H - 1), np.clip(xy[:, 0], 0, W - 1)].astype(int) * bins // 256
        idx = (v[:, 0] * bins + v[:, 1]) * bins + v[:, 2]
        l0 = np.log(ref[0] + 2e-4)
        l1 = np.log(ref[1] + 2e-4)
        return float(np.mean(l0[idx] - l1[idx])) if len(idx) else 0.0

    def learn_looks(self, views: Iterable[tuple[np.ndarray, np.ndarray]], min_views: int = 8) -> int:
        """Whole-fight colour pass, run before tracking. The video is recorded, so the robots' reference
        looks need not come from the first seconds: robots that meet at once are not seen apart then,
        but they are for much of the rest of the fight. views: (frame, its background) pairs from
        anywhere in the fight. Every view with exactly two robot-sized blobs well apart gives one pair
        of looks; the pairs are sorted into two robots (_pair_looks). step() takes these looks when the
        robots touch before the first clean frames have taught it both. Returns how many views were
        used (0: too few, no looks)."""
        k = min(1.0, float(self.cal.floor_m[0]) / 4.8768)
        bg0, seen = self.bg, []          # per view, its blobs: (floor area, floor position, look, signature)
        for frame, bg in views:
            if frame.ndim != 3:
                continue
            self.bg = bg
            fr = self._match_lighting(frame)
            if self.light_changed:
                continue
            fg, thr = foreground(fr, bg, self.mask, blur_sigma=self.blur)
            lab = PixelLab(fr)
            row = []
            for b in blobs(fg, self.min_area):
                c = np.array([[b.cx, b.cy]])
                a = b.area * float(self._m2_per_px2(c)[0])
                # not a fragment, and not the ghost of something that has left
                if a >= 0.3 * self.robot_area_m2 and not (
                        self._floor_frac(lab, b.pixels) > 0.75
                        and (self.bg_global is None or not self._unusual(fr, b.pixels, thr))):
                    row.append((a, backproject(self.cal.theta, c, self.z, self.cal.cx, self.cal.cy)[0, :2],
                                lab_hist(lab, b.pixels), color_signature(lab, b.pixels)))
            seen.append(row)
        self.bg, self.light_changed = bg0, False
        # robots of the class's usual size first (anything bigger is the house bot). If those are seen
        # apart too rarely, one robot is far bigger than usual (an open frame, long forks): then blobs of
        # any size (and twice the views, since a house bot can now pass for a robot), and the size limits
        # of the tracking follow the bigger robot's size
        for cap, need in ((self.max_area_m2, min_views), (np.inf, 2 * min_views)):
            pairs = [[b for b in row if b[0] <= cap] for row in seen]
            pairs = [p for p in pairs if len(p) == 2 and np.linalg.norm(p[0][1] - p[1][1]) > 1.0 * k]
            if len(pairs) < need:
                continue
            swap, ok = _pair_looks(np.array([[b[2] for b in p] for p in pairs]))
            if ok.sum() < need:
                continue
            by_robot = [[np.array([p[int(w) ^ s][i] for p, w, o in zip(pairs, swap, ok) if o]) for s in range(2)]
                        for i in (0, 2, 3)]
            self.looks, self.look_sigs = ([a.mean(0) for a in A] for A in by_robot[1:])
            big = 1.5 * max(float(np.median(a)) for a in by_robot[0])
            if cap == np.inf and big > self.max_area_m2:
                self.max_area_m2 = big
                self.house_area_m2 = self.house_area_m2 and max(self.house_area_m2, big)
            return int(ok.sum())
        return 0

    def _one_size(self, b: Blob, of_larger: float | None = None) -> bool:
        """Is a blob's floor area well under the two robots' areas together (or, given of_larger, no more
        than that multiple of the larger robot's)?"""
        if any(a is None for a in self.area_ref):
            return False
        a = b.area * float(self._m2_per_px2(np.array([[b.cx, b.cy]]))[0])
        if of_larger is not None:
            return a <= of_larger * max(self.area_ref)
        return a <= 0.65 * (self.area_ref[0] + self.area_ref[1])

    def _one_robot(self, b: Blob, e_b: float, app_b: np.ndarray, look: list) -> bool:
        """Is a blob claimed by both tracks really just one robot? Its floor area is well under the two
        robots' areas together, and its colours clearly say which robot it is."""
        if not self._one_size(b):
            return False
        if self._llr_ready():
            return abs(e_b) > self.SURE
        if any(l is None for l in look):
            return False
        return hist_dist(*look) > 0.3 and float(app_b.min()) < 0.3 and float(app_b.max()) > 0.45

    def _m2_per_px2(self, uv: np.ndarray) -> np.ndarray:
        """Floor area (m2) per pixel at each image point: exact on a 2 px grid (computed once per
        calibration), bilinear in between; it changes smoothly, so the difference is negligible."""
        H, W = self.bg.shape[:2]
        key = (self.cal.theta.tobytes(), self.cal.width, self.cal.height, H, W)
        if key not in _AREA_GRIDS:           # shared by every tracker on this calibration (each 4K window)
            gy, gx = np.mgrid[0:H + 2:2, 0:W + 2:2]
            if len(_AREA_GRIDS) >= 16:
                _AREA_GRIDS.clear()
            _AREA_GRIDS[key] = _floor_px_area(self.cal, np.c_[gx.ravel(), gy.ravel()].astype(float)).reshape(gy.shape)
        uv = np.asarray(uv, float).reshape(-1, 2)
        return map_coordinates(_AREA_GRIDS[key], [uv[:, 1] / 2.0, uv[:, 0] / 2.0], order=1, mode="nearest")


def _drives(c: dict) -> bool:
    """Has this followed blob been driving about for the last second, rather than jittering in place
    (a blinking light, a flickering shadow, a light streak)?"""
    pts = np.array([q[1] for q in c["xy"]])
    if len(pts) < 10 or c["xy"][-1][0] - c["xy"][0][0] < 0.8:
        return False
    path = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
    disp = float(np.linalg.norm(pts[-1] - pts[0]))
    return disp >= 0.3 and path <= 3.0 * disp + 0.3


def _pair_looks(H: np.ndarray, rounds: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Sort pairs of looks (N, 2, bins: the two blobs of N views) into two robots. The two blobs of a
    view are never the same robot, so each view is either in order or swapped against the two mean
    looks; assigned and averaged in turn, from a few starting views, keeping the tightest result.
    Views far from both orders (a house bot, debris, two robots in one blob) are left out.
    Returns per view: swapped, used."""
    def d(a, r):
        return np.sqrt(np.clip(1.0 - np.sqrt(a * r).sum(-1), 0.0, 1.0))

    best = None
    for i0 in np.unique(np.linspace(0, len(H) - 1, 5).astype(int)):
        r = H[i0]
        for _ in range(rounds):
            keep = d(H[:, 0], r[0]) + d(H[:, 1], r[1])
            swapped = d(H[:, 0], r[1]) + d(H[:, 1], r[0])
            swap, cost = swapped < keep, np.minimum(keep, swapped)
            med = np.median(cost)
            ok = cost <= med + max(3 * 1.4826 * np.median(np.abs(cost - med)), 0.15)
            r = np.where(swap[:, None, None], H[:, ::-1], H)[ok].mean(0)
        if best is None or med < best[0]:
            best = (med, swap, ok)
    return best[1], best[2]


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


def run_tracker(frames: Iterable[tuple[float, np.ndarray]], tracker: RobotTracker, camera: str,
                on_frame=None) -> TrackResult:
    """Run a tracker over (timestamp, frame) pairs and collect the per-frame arrays. on_frame(t, out,
    frame), if given, sees each step's output (foreground mask included) before the pixels are dropped.

    A frame that only repeats the one before is skipped. BrettZone's overhead recordings do this for
    long stretches (the camera falls to 30 frames a second and the recording fills every other slot with
    a copy): a copy shows nothing new, and its time stamp is a frame later than what it shows, which
    puts steps into every track and its velocities."""
    rows = []
    t_prev = None
    W = H = 0
    last = None
    for t, fr in frames:
        H, W = fr.shape[:2]
        look = fr[::4, ::4].astype(np.int16).sum(2) if fr.ndim == 3 else fr[::4, ::4].astype(np.int16) * 3
        if last is not None and look.shape == last.shape and not (np.abs(look - last) > REPEAT_LEVELS).any():
            continue
        last = look
        dt = (t - t_prev) if t_prev is not None else 1 / 60
        t_prev = t
        o = tracker.step(fr, max(dt, 1e-4))
        if on_frame is not None:
            on_frame(t, o, fr)
        o.pop("fg", None)
        rows.append((t, o))
    F = len(rows)

    def col(key, shape, dtype=float, fill=np.nan):
        a = np.full((F,) + shape, fill, dtype)
        for i, (_, o) in enumerate(rows):
            a[i] = o[key]
        return a

    theta, conf, look = heading_tracks(rows)
    return TrackResult(
        camera=camera, t=np.array([r[0] for r in rows], float),
        uv=col("uv", (2, 2)), area=col("area", (2,), float, 0.0), merged=col("merged", (2,), bool, False),
        missing=col("missing", (2,), bool, False), theta=theta, theta_conf=conf,
        elong=col("elong", (2,)), footprint=col("footprint", (2, 2)), activity=col("activity", (2,)),
        fire_px=col("fire_px", (), float, 0.0), smoke_px=col("smoke_px", (), float, 0.0),
        fire_xy=col("fire_xy", (2,)), n_other=col("n_other", (), float, 0.0), width=W, height=H,
        motion=col("motion", (), float, np.nan),
        app=col("app", (2, SIG_BINS), np.float32, 0.0), house_uv=col("house_uv", (2,)),
        held=col("held", (2,), bool, False), look=look)


def heading_tracks(rows: list) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Both robots' headings (F, 2), unwrapped through the frames without one, their confidence, and
    which of the two looks fitted (headings(looks=2)), from the patches in the tracker's per-frame
    outputs (which are dropped: no pixels are kept)."""
    P = np.stack([o.pop("patch") for _, o in rows]) if rows else np.zeros((0, 2, PATCH_N, PATCH_N), np.uint8)
    if not len(P):
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((0, 2), int)
    th, cf, lk = zip(*(headings(P[:, s], looks=2) for s in range(2)))
    th = np.stack(th, 1)
    for s in range(2):
        ok = np.isfinite(th[:, s])
        th[ok, s] = np.unwrap(th[ok, s])
    return th, np.stack(cf, 1), np.stack(lk, 1)
