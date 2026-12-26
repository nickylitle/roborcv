"""Colour signatures that tell the two robots apart."""
from __future__ import annotations

import cv2
import numpy as np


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
