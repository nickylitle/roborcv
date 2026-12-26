"""Calibrate from the floor print, through a camera of the same cage already calibrated."""
from __future__ import annotations

import numpy as np

from .auto import _ransac_lines
from .fit import calibrate, plausible_camera
from .model import (Calibration, FOCAL_FAMILY, LENS_IPHONE_15_PRO_ULTRAWIDE, floor_edges, height_prior, rodrigues,
                    rotate_world, rotation_to_rvec)


# ---------------------------------------------------------------- calibration from the floor print

def floor_image(cal: Calibration, img: np.ndarray, n: int = 800) -> tuple[np.ndarray, np.ndarray]:
    """The floor seen straight from above through cal: an n x n image of the floor (column 0 at x = -L/2,
    row 0 at y = +W/2) and the mask of the part the camera sees."""
    import cv2
    X = floor_grid(cal.floor_m, n)
    zc = X @ rodrigues(cal.theta[3:6])[2] + cal.theta[8]
    uv = cal.scaled(img.shape[1], img.shape[0]).to_image(X)
    ok = (zc > 0.05) & (uv[:, 0] >= 0) & (uv[:, 0] <= img.shape[1] - 1) & (uv[:, 1] >= 0) & (uv[:, 1] <= img.shape[0] - 1)
    uv[~ok] = -1
    uv = uv.reshape(n, n, 2).astype(np.float32)
    return cv2.remap(img, uv[..., 0], uv[..., 1], cv2.INTER_LINEAR, borderValue=0), ok.reshape(n, n)


def floor_grid(floor_m: tuple[float, float], n: int) -> np.ndarray:
    """World points (n*n, 3) of the floor_image pixels, row by row."""
    L, W = floor_m
    jj, ii = np.meshgrid(np.arange(n), np.arange(n))
    return np.c_[-L / 2 + (jj.ravel() + 0.5) * L / n, W / 2 - (ii.ravel() + 0.5) * W / n, np.zeros(n * n)]


def print_agreement(cal: Calibration, img: np.ndarray, ref_top: np.ndarray, ref_seen: np.ndarray) -> float:
    """How well a camera's view of the floor print matches a reference view of it: correlation of the
    two top-down images (blurred, per Lab channel) where both see the floor. About 0.8 when the
    camera is right; a camera turned to the wrong corner of the same print scores about 0.2."""
    import cv2
    top, seen = floor_image(cal, img, len(ref_top))
    both = seen & ref_seen
    if both.sum() < 0.05 * both.size:
        return -1.0
    a, b = (cv2.cvtColor(cv2.GaussianBlur(x, (0, 0), 3), cv2.COLOR_BGR2LAB).astype(float)[both] for x in (top, ref_top))
    a -= a.mean(0)
    b -= b.mean(0)
    return float(np.mean((a * b).sum(0) / np.sqrt((a * a).sum(0) * (b * b).sum(0) + 1e-9)))


def _sift_pairs(a, b, mask_a=None, mask_b=None, ratio=0.8):
    import cv2
    sift = cv2.SIFT_create(6000)
    ka, da = sift.detectAndCompute(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), None if mask_a is None else mask_a.astype(np.uint8))
    kb, db = sift.detectAndCompute(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY), None if mask_b is None else mask_b.astype(np.uint8))
    if da is None or db is None or len(da) < 2 or len(db) < 2:
        return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32)
    good = [m[0] for m in cv2.BFMatcher().knnMatch(da, db, k=2) if len(m) == 2 and m[0].distance < ratio * m[1].distance]
    return np.float32([ka[g.queryIdx].pt for g in good]), np.float32([kb[g.trainIdx].pt for g in good])


def _inner_edge_points(img: np.ndarray, cal: Calibration, search_px: int = 12, n_per_edge: int = 28) -> list:
    """Points of each floor edge where it meets the skirt, near where cal puts the edge. Going out from
    the floor, the first strong edge is taken (at least half the strongest one in reach): further out
    a low camera sees the skirt's top and outer face, which make edges as strong as the real one."""
    import cv2
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (0, 0), 1.2).astype(np.float32)
    H, W = g.shape
    L, Wf = cal.floor_m
    out = []
    for a, b in floor_edges(L, Wf):
        mid = 0.5 * (a + b)
        o = mid / np.linalg.norm(mid)                       # outward, horizontal
        pts = []
        for s in np.linspace(0.04, 0.96, n_per_edge):
            X = a + s * (b - a)
            q, q2 = cal.to_image(np.array([X, X + 0.01 * o]))
            if not (np.isfinite(q).all() and np.isfinite(q2).all()) or np.linalg.norm(q2 - q) < 1e-6:
                continue
            if not (search_px + 1 < q[0] < W - search_px - 2 and search_px + 1 < q[1] < H - search_px - 2):
                continue
            n_ = (q2 - q) / np.linalg.norm(q2 - q)
            t = np.arange(-search_px, search_px + 1, dtype=float)
            P = q[None] + t[:, None] * n_[None]
            prof = cv2.remap(g, P[:, 0:1].astype(np.float32), P[:, 1:2].astype(np.float32), cv2.INTER_LINEAR).ravel()
            d = np.abs(np.gradient(prof))
            if d.max() < 4.0:
                continue
            k = next((i for i in range(1, len(d) - 1) if d[i] >= 0.5 * d.max() and d[i] >= d[i - 1] and d[i] >= d[i + 1]), None)
            if k is None:
                continue
            den = d[k - 1] - 2 * d[k] + d[k + 1]
            pts.append(P[k] + (0.5 * (d[k - 1] - d[k + 1]) / den if den != 0 else 0.0) * n_)
        pts = np.array(pts).reshape(-1, 2)
        if len(pts) >= 6:
            # the points that line up: a logo edge inside, or the skirt's top where the inner edge was
            # weak, falls off the line
            lines = _ransac_lines(pts, n_lines=1, thr=3.0, min_inl=4, iters=200, min_len=0)
            if lines:
                l = lines[0]
                pts = pts[np.abs((pts - l["c"]) @ np.array([-l["d"][1], l["d"][0]])) < 3.0]
        out.append(pts)
    return out


def calibrate_from_print(img: np.ndarray, camera: str, ref: Calibration, ref_img: np.ndarray,
                         min_agreement: float = 0.5, min_points: int = 40) -> tuple[Calibration | None, dict]:
    """Calibrate a camera from the floor print (logos, corner colours), through a calibrated camera of
    the same cage that sees it too: for a low camera, whose floor edges are hard to tell from the
    skirt's, through the same fight's Overhead.

    The reference's view is turned into a top-down image of the floor. The camera's image is matched to
    it (SIFT); the print repeats its corner logos, so the four quarter turns of that first pose are
    scored by how well the whole print agrees and the best kept. Then the camera's view, turned
    top-down through the current pose, is matched to the reference again (now nearly the same picture,
    so matches spread over the floor) and the pose refitted, three times. A camera too low to match
    directly is started from each corner instead, and the start whose print agrees best kept. Last, the
    floor edges where they meet the skirt are added to the fit: the reference may not see the floor near
    this camera. Accepted when the print agrees (print_agreement >= min_agreement) on enough matched points."""
    import cv2
    H, W = img.shape[:2]
    L, Wf = ref.floor_m
    n = 800
    ref_top, ref_seen = floor_image(ref, ref_img, n)
    to_world = lambda p: np.c_[-L / 2 + (p[:, 0] + 0.5) * L / n, Wf / 2 - (p[:, 1] + 0.5) * Wf / n, np.zeros(len(p))]
    hp = height_prior(camera, (L, Wf))
    info: dict = {}
    th_now = None

    def fit(uv, X, edge_pts=()):
        cal = calibrate(camera, ref.cage, W, H, (L, Wf), np.full((4, 2), np.nan), edge_pts,
                        extra_points=list(zip(uv, X)), height_prior_m=hp, click_sd_px=1.0, init_theta=th_now,
                        focal_prior=(FOCAL_FAMILY * W, 0.15), lens_prior=LENS_IPHONE_15_PRO_ULTRAWIDE)
        return cal, np.linalg.norm(cal.to_image(X) - uv, axis=1)

    def refine(th, iters=3):
        """the camera's view turned top-down through th, matched to the reference's, the pose refitted"""
        nonlocal th_now
        th_now, cal, uv, X = th, None, None, None
        for _ in range(iters):
            c = Calibration(camera, ref.cage, W, H, th_now, np.eye(9), (L, Wf), 0.0, 0)
            top, seen = floor_image(c, img, n)
            pr, pref = _sift_pairs(top, ref_top, seen, ref_seen, ratio=0.85)
            if len(pr) < min_points:
                break
            Hr, inl = cv2.findHomography(pr, pref, cv2.RANSAC, 6.0)
            if Hr is None:
                break
            inl = inl.ravel() > 0
            u, x = c.to_image(to_world(pr[inl])), to_world(pref[inl])
            try:
                c, e = fit(u, x)
                keep = e < 4.0
                c, e = fit(u[keep], x[keep])
            except Exception:  # noqa: BLE001
                break
            cal, uv, X, th_now = c, u[keep], x[keep], c.theta
        if cal is None or len(uv) < min_points:
            return None
        return cal, uv, X, print_agreement(cal, img, ref_top, ref_seen)

    f0 = FOCAL_FAMILY * W
    lens0 = [LENS_IPHONE_15_PRO_ULTRAWIDE[0][0], LENS_IPHONE_15_PRO_ULTRAWIDE[1][0]]
    starts, turns = [], []
    po, pi = _sift_pairs(ref_top, img, ref_seen)
    Hm, inl = cv2.findHomography(po, pi, cv2.RANSAC, 8.0) if len(po) >= 8 else (None, None)
    if Hm is not None and inl.sum() >= 8:
        inl = inl.ravel() > 0
        K = np.array([[f0, 0, (W - 1) / 2], [0, f0, (H - 1) / 2], [0, 0, 1.0]])
        ok, rv, tv = cv2.solvePnP(to_world(po[inl]), pi[inl].astype(np.float64), K, None, flags=cv2.SOLVEPNP_IPPE)
        if ok and rv is not None:
            c = Calibration(camera, ref.cage, W, H, np.r_[f0, lens0, rv.ravel(), tv.ravel()], np.eye(9), (L, Wf), 0.0, 0)
            turns = [print_agreement(rotate_world(c, k), img, ref_top, ref_seen) for k in range(4)]
            starts.append(rotate_world(c, int(np.argmax(turns))).theta)
    best = refine(starts[0]) if starts else None
    if best is None or best[3] < min_agreement:
        # a camera at floor level sees the print too obliquely to match it directly: start it at each
        # corner, a little outside the floor, at a low and a middle height, looking at the floor's centre
        for cx_, cy_ in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            for h in (0.3 * hp[0], hp[0] + hp[1]):
                C = np.array([cx_ * (L / 2 + 0.05 * L), cy_ * (Wf / 2 + 0.05 * Wf), h])
                fwd = -C / np.linalg.norm(C)
                right = np.cross(fwd, [0.0, 0.0, 1.0])
                right /= np.linalg.norm(right)
                R = np.array([right, np.cross(fwd, right), fwd])
                r = refine(np.r_[f0, lens0, rotation_to_rvec(R), -R @ C])
                if r is not None and (best is None or r[3] > best[3]):
                    best = r
    if best is None:
        return None, dict(reason="too few print points", turns=turns)
    cal, uv, X, _ = best
    th_now = cal.theta
    for reach in (45, 45, 45, 10):  # catch edges the print fit misses by a lot, follow them, then settle
        edge_pts = _inner_edge_points(img, cal, search_px=reach)
        try:
            cal, e = fit(uv, X, edge_pts)
        except Exception as ex:  # noqa: BLE001
            return None, dict(reason=f"print and edge fit failed ({ex})")
        th_now = cal.theta
    agree = print_agreement(cal, img, ref_top, ref_seen)
    info.update(print_points=int(len(uv)), print_px=float(np.median(e)), edge_points=[len(p) for p in edge_pts],
                agreement=agree, turns=[round(t, 3) for t in turns], rms_px=cal.rms_px, center=cal.center.round(3).tolist())
    cal.notes = (cal.notes + f" | from the floor print through {ref.camera}").strip(" |")
    if not plausible_camera(cal, (L, Wf)):
        return None, dict(info, reason=f"implausible camera position {cal.center.round(2).tolist()}")
    if agree < min_agreement:
        return None, dict(info, reason=f"floor print disagrees with {ref.camera} (agreement {agree:.2f})")
    return cal, info
