"""Fit a camera to known floor corners and edges, with its covariance."""
from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.optimize import least_squares

from .model import (Calibration, FOCAL_FAMILY, LENS_IPHONE_15_PRO_ULTRAWIDE, N_THETA, backproject, camera_center,
                    floor_corners, floor_edges, project)


def _fit_line(pts: np.ndarray) -> np.ndarray:
    """Homogeneous image line through points (total least squares)."""
    c = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - c)
    d = vt[0]
    n = np.array([-d[1], d[0]])
    return np.array([n[0], n[1], -n @ c])


def _complete_corners(corners: np.ndarray, edge_points) -> np.ndarray:
    """Fill in corners that are out of view by intersecting the adjacent edge lines (ignores
    distortion; only used to initialise the fit)."""
    out = corners.copy()
    if np.isfinite(out).all():
        return out
    lines = []
    for i in range(4):
        pts = [np.asarray(p, float) for p in (edge_points[i] if i < len(edge_points) else [])]
        for c in (i, (i + 1) % 4):
            if np.isfinite(corners[c]).all():
                pts.append(corners[c])
        lines.append(_fit_line(np.array(pts)) if len(pts) >= 2 else None)
    for c in range(4):
        if np.isfinite(out[c]).all():
            continue
        l1, l2 = lines[(c - 1) % 4], lines[c]          # edge ending at c, edge starting at c
        if l1 is None or l2 is None:
            raise ValueError(f"corner c{c} is not visible and its two edges are not both marked")
        p = np.cross(l1, l2)
        out[c] = p[:2] / p[2]
    return out

_GRAD: list = [None, None, None, None]     # the last image snap_edge_points read, its blur and gradient


def snap_edge_points(img: np.ndarray, p0, p1, n: int = 8, search_px: int = 14, margin: float = 0.08) -> np.ndarray:
    """Refine points along a roughly marked straight floor edge to the strongest intensity edge.

    p0, p1: approximate endpoints of a visible stretch of the floor boundary. Returns up to n
    sub-pixel edge points between them (endpoints excluded, so corners are not double counted).
    """
    import cv2
    if _GRAD[0] is not img:          # callers snap one point at a time on the same image: blur it once
        g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img, (0, 0), 1.2).astype(np.float32)
        _GRAD[:] = [img, g, *np.gradient(g)]
    gy, gx = _GRAD[2:]
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = (p1 - p0) / np.linalg.norm(p1 - p0)
    nrm = np.array([-d[1], d[0]])
    out = []
    for s in np.linspace(margin, 1 - margin, n):
        c = p0 + s * (p1 - p0)
        offs = np.arange(-search_px, search_px + 1)
        x, y = (c[None] + offs[:, None] * nrm[None]).astype(np.float32).T
        # read between the pixels: at the nearest pixel the edge found would move with the mark's fraction
        sx, sy = (cv2.remap(q, x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).ravel() for q in (gx, gy))
        mag = np.abs(sx * nrm[0] + sy * nrm[1])
        k = int(np.argmax(mag))
        if 0 < k < len(mag) - 1:
            a, b, cc = mag[k - 1], mag[k], mag[k + 1]
            den = a - 2 * b + cc
            frac = 0.5 * (a - cc) / den if den != 0 else 0.0
        else:
            frac = 0.0
        if mag[k] < 4.0:
            continue
        out.append(c + (offs[k] + frac) * nrm)
    return np.array(out)


def _initial_pose(img_pts: np.ndarray, world_pts: np.ndarray, f: float, cx: float, cy: float):
    import cv2
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], float)
    planar = np.allclose(world_pts[:, 2], 0)
    flag = cv2.SOLVEPNP_IPPE if (planar and len(world_pts) >= 4) else cv2.SOLVEPNP_ITERATIVE
    ok, rvec, tvec = cv2.solvePnP(world_pts.astype(np.float64), img_pts.astype(np.float64), K, None, flags=flag)
    if not ok:
        raise RuntimeError("solvePnP failed")
    return rvec.ravel(), tvec.ravel()


def _focal_from_homography(H: np.ndarray) -> float | None:
    """Single-view focal length from a plane homography (principal point at origin)."""
    h = H / H[2, 2]
    h11, h12, h21, h22, h31, h32 = h[0, 0], h[0, 1], h[1, 0], h[1, 1], h[2, 0], h[2, 1]
    cands = []
    den1 = h31 * h32
    if abs(den1) > 1e-12:
        v = -(h11 * h12 + h21 * h22) / den1
        if v > 0:
            cands.append(np.sqrt(v))
    den2 = h32 ** 2 - h31 ** 2
    if abs(den2) > 1e-12:
        v = (h11 ** 2 + h21 ** 2 - h12 ** 2 - h22 ** 2) / den2
        if v > 0:
            cands.append(np.sqrt(v))
    return float(np.median(cands)) if cands else None


def calibrate(camera: str, cage: str, width: int, height: int, floor_m: tuple[float, float],
              corners_px: np.ndarray, edge_points: Sequence[Sequence[np.ndarray]] = (),
              extra_points: Sequence[tuple[np.ndarray, np.ndarray]] = (),
              height_prior_m: tuple[float, float] | None = None,
              click_sd_px: float = 1.5, reference_frame: str | None = None,
              init_corners: np.ndarray | None = None,
              focal_prior: tuple[float, float] | None = None,
              lens_prior: tuple[tuple[float, float], tuple[float, float]] | None = None,
              init_theta: np.ndarray | None = None) -> Calibration:
    """Fit camera parameters and their covariance from clicked floor features.

    corners_px: (4, 2) pixel positions of floor corners c0..c3 (c0 = red corner, CCW from above).
    edge_points: for edge i (c_i -> c_i+1), any number of clicked pixels lying on that floor edge.
    extra_points: optional (pixel, world_xyz) pairs, e.g. wall-top corners at a known height.
    height_prior_m: (mean, sd) of the camera height above the floor. Needed for near-overhead
        views, where focal length and height are otherwise degenerate.
    focal_prior: (focal length in px at this width, log sd). Needed when only three floor edges are
        visible: the depth of the unseen edge trades against focal length.
    lens_prior: ((k1 mean, sd), (k2 mean, sd)), e.g. LENS_IPHONE_15_PRO_ULTRAWIDE. A camera that sees
        the floor obliquely or only in part cannot tell lens distortion from pose; one that sees
        the whole floor is barely moved by it. None leaves distortion all but free.
    init_theta: start from this camera instead of from the corners (init_corners are then not used).
    """
    import cv2
    L, W = floor_m
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    corners_all = np.asarray(corners_px, float).reshape(4, 2)
    vis = np.isfinite(corners_all).all(1)
    corners_init = (np.asarray(init_corners, float).reshape(4, 2) if init_corners is not None
                    else None if init_theta is not None else _complete_corners(corners_all, edge_points))
    known_uv = [corners_all[vis]]
    known_X = [floor_corners(L, W)[vis]]
    for uv, X in extra_points:
        known_uv.append(np.asarray(uv, float).reshape(1, 2))
        known_X.append(np.asarray(X, float).reshape(1, 3))
    known_uv = np.vstack(known_uv)
    known_X = np.vstack(known_X)
    edges = floor_edges(L, W)
    line_uv, line_idx = [], []
    for i, pts in enumerate(edge_points):
        for p in pts:
            line_uv.append(np.asarray(p, float))
            line_idx.append(i)
    line_uv = np.array(line_uv, float).reshape(-1, 2)
    line_idx = np.array(line_idx, int)
    nl = len(line_idx)

    # initial guesses: homography focal (oblique views) and pixel-scale x height prior (overhead views)
    f_cands = []
    if init_theta is None:
        Hm, _ = cv2.findHomography(floor_corners(L, W)[:, :2], corners_init - [cx, cy])
        f_h = _focal_from_homography(Hm)
        if f_h is not None and 0.2 * width < f_h < 5 * width:
            f_cands.append(f_h)
        side_px = np.mean([np.linalg.norm(corners_init[i] - corners_init[(i + 1) % 4]) for i in range(4)])
        scale = side_px / np.mean([L, W])
        z0 = height_prior_m[0] if height_prior_m else 2.0
        f_cands.append(scale * z0)
        f_cands.append(0.9 * width)
        f_cands.append(0.6 * width)
        if focal_prior is not None:
            f_cands.append(focal_prior[0])

    (k1_m, k1_sd), (k2_m, k2_sd) = lens_prior if lens_prior is not None else ((0.0, 1.0), (0.0, 1.0))

    def unpack(p):
        return p[:N_THETA], p[N_THETA:]

    def residuals(p, sigma):
        th, s = unpack(p)
        r = [(project(th, known_X, cx, cy) - known_uv).ravel() / sigma]
        if nl:
            a = np.array([edges[i][0] for i in line_idx])
            b = np.array([edges[i][1] for i in line_idx])
            X = a + s[:, None] * (b - a)
            r.append((project(th, X, cx, cy) - line_uv).ravel() / sigma)
        if height_prior_m is not None:
            r.append(np.array([(camera_center(th)[2] - height_prior_m[0]) / height_prior_m[1]]))
        if focal_prior is not None:
            r.append(np.array([np.log(abs(th[0]) / focal_prior[0]) / focal_prior[1]]))
        # weak regularisers keep distortion and focal sane when barely constrained
        r.append(np.array([(th[1] - k1_m) / k1_sd, (th[2] - k2_m) / k2_sd, np.log(abs(th[0]) / width + 1e-9) / 3.0]))
        return np.concatenate(r)

    best = None
    for th0 in ([np.asarray(init_theta, float)] if init_theta is not None else f_cands):
        if init_theta is None:
            try:
                rvec, tvec = _initial_pose(corners_init, floor_corners(L, W), th0, cx, cy)
            except Exception:
                continue
            th0 = np.r_[th0, k1_m, k2_m, rvec, tvec]
        s0 = np.zeros(nl)
        if nl:
            P = backproject(th0, line_uv, 0.0, cx, cy)
            a = np.array([edges[i][0] for i in line_idx])
            b = np.array([edges[i][1] for i in line_idx])
            ab = b - a
            s0 = np.clip(np.einsum("ij,ij->i", P - a, ab) / np.einsum("ij,ij->i", ab, ab), -0.2, 1.2)
        p0 = np.r_[th0, s0]
        sol = least_squares(residuals, p0, args=(click_sd_px,), method="trf", x_scale="jac", max_nfev=4000)
        if best is None or sol.cost < best.cost:
            best = sol
    if best is None:
        raise RuntimeError("calibration failed for every initial guess")

    # re-estimate click noise from pixel residuals, then refit once
    n_px = 2 * (len(known_uv) + nl)
    px_res = best.fun[:n_px] * click_sd_px
    dof = max(n_px - (N_THETA + nl), 1)
    sigma_hat = float(np.sqrt(np.sum(px_res ** 2) / dof))
    sigma = max(sigma_hat, 0.5)
    sol = least_squares(residuals, best.x, args=(sigma,), method="trf", x_scale="jac", max_nfev=4000)
    J = sol.jac
    cov_full = np.linalg.pinv(J.T @ J)
    th, _ = unpack(sol.x)
    rms = float(np.sqrt(np.mean((sol.fun[:n_px] * sigma) ** 2)))
    return Calibration(camera, str(cage), int(width), int(height), th, cov_full[:N_THETA, :N_THETA],
                       (float(L), float(W)), rms, int(len(known_uv) + nl), reference_frame)


def plausible_camera(cal: "Calibration", floor_m: tuple[float, float], margin_m: float = 2.5) -> bool:
    """A fitted camera must sit near the cage, above the floor: rejects fits that converged to nonsense
    (a camera 7 m outside the cage still reprojects four lines well)."""
    c = cal.center
    half = max(floor_m) / 2
    return bool(np.isfinite(c).all() and abs(c[0]) <= half + margin_m and abs(c[1]) <= half + margin_m
                and 0.15 <= c[2] <= 6.0)


def _point_line_dist(p: np.ndarray, l: dict) -> float:
    d = l["d"] / np.linalg.norm(l["d"])
    v = np.asarray(p, float) - l["c"]
    return float(abs(v[0] * d[1] - v[1] * d[0]))


EDGE_POINTS = 10       # snapped points that make a floor edge count as found


def resnap_fit(img: np.ndarray, cal: "Calibration", search_px: int = 10, n_per_edge: int = 28,
               focal_sd: float = 0.12, iters: int = 3,
               height_prior_m: tuple[float, float] | None = None,
               lens_prior=LENS_IPHONE_15_PRO_ULTRAWIDE, focal_px: float | None = None) -> tuple["Calibration", dict]:
    """Refine a calibration against the image: project each floor edge (with lens distortion), snap
    points along it to the real edge, and re-fit everything (focal length, distortion, pose). Makes
    rough marks good enough: the curve of each edge comes from the model, not from the marks.
    Of the passes, the one that found the most edges is returned (the lowest rms among equals: fewer edges
    are easier to fit), and info["kept"] is its entry in info["iterations"].
    focal_px: centre of the focal length prior (default: the camera family's)."""
    H, W = img.shape[:2]
    best, info = cal, dict(iterations=[])
    keep, keep_key = cal, None
    L, Wf = cal.floor_m
    for _ in range(iters):
        edge_pts = []
        for a, b in floor_edges(L, Wf):
            s_ = np.linspace(0.04, 0.96, n_per_edge)
            X = a + s_[:, None] * (b - a)
            uv = best.to_image(X)
            d_uv = best.to_image(X + (b - a) / np.linalg.norm(b - a) * 0.01) - uv
            pts = []
            for k in range(len(s_)):
                q, d = uv[k], d_uv[k]
                if not (np.isfinite(q).all() and np.isfinite(d).all()) or np.linalg.norm(d) < 1e-9:
                    continue
                if not (search_px < q[0] < W - search_px and search_px < q[1] < H - search_px):
                    continue
                dn = d / np.linalg.norm(d)
                sp = snap_edge_points(img, q - dn * 3, q + dn * 3, n=1, search_px=search_px, margin=0.5)
                if len(sp):
                    pts.append(sp[0])
            edge_pts.append(np.array(pts).reshape(-1, 2))
        n_vis = sum(len(e) >= 4 for e in edge_pts)
        if n_vis < 2:
            break
        init = best.to_image(floor_corners(L, Wf))
        try:
            new = calibrate(best.camera, best.cage, W, H, (L, Wf), np.full((4, 2), np.nan), edge_pts,
                            height_prior_m=None if n_vis >= 3 else height_prior_m, click_sd_px=1.0, init_corners=init,
                            focal_prior=(focal_px or FOCAL_FAMILY * W, focal_sd), lens_prior=lens_prior)
        except Exception as e:  # noqa: BLE001
            info["error"] = str(e)
            break
        info["iterations"].append(dict(points=[len(e) for e in edge_pts], rms=new.rms_px))
        if not plausible_camera(new, (L, Wf)):
            break
        moved = float(np.nanmax(np.abs(new.to_image(floor_corners(L, Wf)) - init)))
        best = new
        key = (-sum(len(e) >= EDGE_POINTS for e in edge_pts), new.rms_px)
        if keep_key is None or key < keep_key:
            keep, keep_key, info["kept"] = new, key, info["iterations"][-1]
        if moved < 0.5:
            break
    return keep, info
