"""Orientation and full-circle heading of a robot seen from above."""
from __future__ import annotations

import cv2
import numpy as np

from ..camera import Calibration, backproject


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
        T2 = learn(sub[np.sort(np.argsort(s1, kind="stable")[: len(sub) // 2])])     # by rank: scores can tie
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
