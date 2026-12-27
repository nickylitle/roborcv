"""Find and correct a camera that was turned or knocked since its calibration."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .fit import snap_edge_points
from .model import (Calibration, _rodrigues, camera_center, floor_edges, project, rodrigues, rotation_to_rvec,
                    undistort_normalized)


def view_map(ref: Calibration, cur: Calibration) -> tuple[np.ndarray, np.ndarray]:
    """For every pixel of the reference view, where the same ray lands in the current view of the same
    camera (same centre and lens, turned): cv2.remap(current_frame, mx, my, ...) shows the current
    frame as the reference camera would. Both calibrations must have the same image size."""
    H, W = ref.height, ref.width
    ys, xs = np.mgrid[0:H, 0:W]
    uv = np.c_[xs.ravel(), ys.ravel()].astype(float)
    xu, yu = undistort_normalized(ref.theta, uv, ref.cx, ref.cy)
    d = np.stack([xu, yu, np.ones_like(xu)], 1) @ rodrigues(ref.theta[3:6])    # each pixel's ray, world frame
    q = project(cur.theta, ref.center + d, cur.cx, cur.cy).reshape(H, W, 2)
    q = np.where(np.isfinite(q), q, -1.0).astype(np.float32)
    return q[..., 0], q[..., 1]


def _poly_terms(x: np.ndarray, y: np.ndarray, deg: int = 3) -> np.ndarray:
    return np.stack([x ** i * y ** j for i in range(deg + 1) for j in range(deg + 1 - i)], -1)


def residual_flow(ref_img: np.ndarray, cur_img: np.ndarray, mask: np.ndarray, cell: int = 16,
                  max_px: float = 8.0) -> tuple[np.ndarray | None, dict]:
    """What a turn about the camera's centre leaves misaligned (the mount pivots off the lens, so near
    floor shifts more than far floor; small lens-model errors): optical flow from ref_img to cur_img
    (already turned into ref_img's view), checked forwards against backwards, robust medians in
    textured cells (a robot parked in one median and not the other gives no consistent flow), fitted
    with a smooth surface. Returns (coefficients in fractions of the image size, or None, diagnostics)."""
    import cv2
    g0 = cv2.cvtColor(ref_img, cv2.COLOR_BGR2GRAY) if ref_img.ndim == 3 else ref_img
    g1 = cv2.cvtColor(cur_img, cv2.COLOR_BGR2GRAY) if cur_img.ndim == 3 else cur_img
    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    fw, bw = dis.calc(g0, g1, None), dis.calc(g1, g0, None)
    H, W = g0.shape
    gy, gx = np.mgrid[0:H, 0:W].astype(np.float32)
    back = cv2.remap(bw, gx + fw[..., 0], gy + fw[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                     borderValue=(1e3, 1e3))
    ok = mask & (np.hypot(*(fw + back).transpose(2, 0, 1)) < 1.0)
    tex = np.hypot(cv2.Sobel(g0, cv2.CV_32F, 1, 0), cv2.Sobel(g0, cv2.CV_32F, 0, 1))
    rows = []
    for y0 in range(0, H - cell + 1, cell):
        for x0 in range(0, W - cell + 1, cell):
            mm = ok[y0:y0 + cell, x0:x0 + cell]
            if mm.mean() < 0.4:
                continue
            t = float(np.percentile(tex[y0:y0 + cell, x0:x0 + cell][mm], 75))
            f = np.median(fw[y0:y0 + cell, x0:x0 + cell][mm], 0)
            if t < 20.0 or np.hypot(*f) > max_px:
                continue        # too plain to measure a shift, or not a small leftover shift
            rows.append((x0 + cell / 2, y0 + cell / 2, f[0], f[1], min(t, 200.0)))
    if len(rows) < 30:
        return None, dict(cells=len(rows))
    r = np.array(rows)
    ys, xs = np.nonzero(mask[::8, ::8])
    span = np.c_[xs * 8 / W, ys * 8 / H]
    for deg in (3, 2, 1):
        A = _poly_terms(r[:, 0] / W, r[:, 1] / H, deg)
        b = r[:, 2:4] / np.array([W, H])
        w = r[:, 4] / 200.0
        for _ in range(6):             # Huber-style reweighting
            sw = np.sqrt(w)[:, None]
            coef = np.linalg.lstsq(A * sw, b * sw, rcond=None)[0]
            res = np.hypot(*((A @ coef - b) * np.array([W, H])).T)
            w = (r[:, 4] / 200.0) * np.minimum(1.0, 1.0 / np.maximum(res, 1e-6))
        reach = np.hypot(*(_poly_terms(span[:, 0], span[:, 1], deg) @ coef * np.array([W, H])).T).max()
        if reach <= 1.25 * max_px:     # no wild swings where there were no cells to measure
            fit = A @ coef * np.array([W, H])
            return (deg, coef), dict(cells=len(rows), degree=deg, shift_px_p50=float(np.median(np.hypot(*r[:, 2:4].T))),
                                     shift_px_max=float(reach), left_px_p50=float(np.median(np.hypot(*(fit - r[:, 2:4]).T))))
    return None, dict(cells=len(rows))


def apply_flow(mx: np.ndarray, my: np.ndarray, fix: tuple) -> tuple[np.ndarray, np.ndarray]:
    """Compose a remap with a residual_flow correction (any resolution)."""
    import cv2
    deg, coef = fix
    H, W = mx.shape
    gy, gx = np.mgrid[0:H, 0:W].astype(np.float32)
    f = _poly_terms(gx.ravel() / W, gy.ravel() / H, deg) @ coef * np.array([W, H])
    fx = (gx + f[:, 0].reshape(H, W)).astype(np.float32)
    fy = (gy + f[:, 1].reshape(H, W)).astype(np.float32)
    return (cv2.remap(mx, fx, fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-1),
            cv2.remap(my, fx, fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-1))


def search_rotation(calib: Calibration, img: np.ndarray, yaw_deg: float = 24.0, pitch_deg: float = 14.0,
                    roll_deg: float = 8.0, n_per_edge: int = 60) -> tuple[Calibration | None, dict]:
    """Find a camera that was re-aimed since its calibration: turn it about its own centre (lens and
    position kept) over a wide range and keep the turn that puts the most of the floor boundary on
    image edges. The local re-fit (refine_from_edges) only reaches a few pixels and degrees, and near a
    wrong boundary it can lock onto other edges (rails, graphics) and report a good fit.
    Returns (turned calibration, or None if no turn beats the current pose clearly, diagnostics)."""
    import cv2
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    v = float(np.median(g))
    edges = cv2.Canny(cv2.GaussianBlur(g, (5, 5), 0), int(max(10, 0.5 * v)), int(min(255, 1.2 * v + 30)))
    dt = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 3)
    L, W = calib.floor_m
    X = np.concatenate([a + np.linspace(0.02, 0.98, n_per_edge)[:, None] * (b - a) for a, b in floor_edges(L, W)])
    th0 = calib.theta.copy()
    C0 = camera_center(th0)
    R0 = rodrigues(th0[3:6])
    H, Wd = g.shape

    def support(dr: np.ndarray) -> np.ndarray:
        """Soft count of boundary samples lying on an edge, for each turn (n, 3)."""
        out = np.zeros(len(dr))
        for i, d in enumerate(dr):
            R = _rodrigues(d) @ R0
            th = th0.copy()
            th[3:6] = rotation_to_rvec(R)
            th[6:9] = -R @ C0
            uv = project(th, X, calib.cx, calib.cy)
            ok = np.isfinite(uv).all(1) & ((X - C0) @ R[2] > 0.05)
            ok &= (uv[:, 0] >= 0) & (uv[:, 0] < Wd - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < H - 1)
            q = np.round(uv[ok]).astype(int)
            out[i] = float(np.exp(-dt[q[:, 1], q[:, 0]] ** 2 / 18.0).sum())
        return out

    def grid(c, span, step):
        a = [np.arange(-sp, sp + 1e-9, st) for sp, st in zip(span, step)]
        P, Y, Rr = np.meshgrid(*a, indexing="ij")
        return c + np.radians(np.stack([P.ravel(), Y.ravel(), Rr.ravel()], 1))

    base = float(support(np.zeros((1, 3)))[0])
    cand = grid(np.zeros(3), (pitch_deg, yaw_deg, roll_deg), (2.0, 2.0, 2.0))
    sc = support(cand)
    best = cand[int(np.argmax(sc))]
    for span, step in (((2.0, 2.0, 2.0), (0.5, 0.5, 0.5)), ((0.5, 0.5, 0.5), (0.125, 0.125, 0.125))):
        cand = grid(best, span, step)
        sc = support(cand)
        best = cand[int(np.argmax(sc))]
    top = float(sc.max())
    info = dict(support_before=base, support_after=top, turn_deg=float(np.degrees(np.linalg.norm(best))))
    if top < 1.6 * base + 10.0 or np.degrees(np.linalg.norm(best)) < 0.5:
        return None, info               # only a pose that plainly misses the cage (a few-pixel misfit is check_bump's)
    R = _rodrigues(best) @ R0
    th = th0.copy()
    th[3:6] = rotation_to_rvec(R)
    th[6:9] = -R @ C0
    return Calibration(calib.camera, calib.cage, calib.width, calib.height, th, calib.cov.copy(), calib.floor_m,
                       calib.rms_px, calib.n_points, calib.reference_frame, calib.created,
                       (calib.notes + f" | re-aimed {info['turn_deg']:.1f}deg").strip(" |")), info


def refine_from_edges(calib: Calibration, img: np.ndarray, n_per_edge: int = 14, search_px: int = 12,
                      max_rot_deg: float = 3.0, inset_m: float = 0.0) -> tuple[Calibration | None, dict]:
    """Re-fit a camera's orientation so the predicted floor boundary sits on the image's floor edges.

    Bumped cameras shift a little but keep their lens, so focal length and distortion stay fixed and
    only the rotation is re-estimated (plus its uncertainty). The snapped boundary points come from the
    floor-to-skirt edge, which, unlike floor graphics, does not get covered or cut up during an event.
    Returns (updated calibration or None if the check fails, diagnostics).
    """
    if (img.shape[1], img.shape[0]) != (calib.width, calib.height):
        raise ValueError("image size must match the calibration")
    L, W = calib.floor_m
    pts_img, pts_world, along = [], [], []
    rz = rodrigues(calib.theta[3:6])[2]
    for a, b in floor_edges(L - 2 * inset_m, W - 2 * inset_m):
        s = np.linspace(0.06, 0.94, n_per_edge)
        X = a + s[:, None] * (b - a)
        uv = calib.to_image(X)
        uv_n = calib.to_image(X + (b - a) / np.linalg.norm(b - a) * 1e-3)
        in_front = X @ rz + calib.theta[8] > 0.05         # a low corner camera has floor behind it
        for k in range(len(s)):
            if not in_front[k]:
                continue
            p = uv[k]
            if not (search_px < p[0] < calib.width - search_px and search_px < p[1] < calib.height - search_px):
                continue
            d = uv_n[k] - p
            if not np.isfinite(d).all() or np.linalg.norm(d) < 1e-9:
                continue
            q = snap_edge_points(img, p - d / np.linalg.norm(d) * 3, p + d / np.linalg.norm(d) * 3, n=1,
                                 search_px=search_px, margin=0.5)
            if len(q):
                pts_img.append(q[0])
                pts_world.append(X[k])
                along.append((b - a) / np.linalg.norm(b - a) * 0.01)
    info = dict(n_points=len(pts_img))
    if len(pts_img) < 12:
        info["reason"] = "too few boundary points visible"
        return None, info
    P = np.array(pts_img)
    A = np.array(pts_world)
    B = A + np.array(along)
    th0 = calib.theta.copy()
    C0 = camera_center(th0)
    R0 = rodrigues(th0[3:6])

    def resid(dr):
        R = rodrigues(dr) @ R0
        th = th0.copy()
        th[3:6] = rotation_to_rvec(R)
        th[6:9] = -R @ C0
        # distance (px) from each snapped point to the projected edge, across the edge's direction right there:
        # the lens bends the edge, so a straight line between its corners would miss it
        a = project(th, A, calib.cx, calib.cy)
        d = project(th, B, calib.cx, calib.cy) - a
        n = np.c_[-d[:, 1], d[:, 0]] / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-12)
        return ((P - a) * n).sum(1)

    def trimmed_rms(r):
        # the best-fitting 80% of points: a robot, debris or the house bot against the skirt snaps a few
        # points to the wrong edge, which says nothing about where the camera points
        r2 = np.sort(np.asarray(r) ** 2)
        return float(np.sqrt(np.mean(r2[: max(int(0.8 * len(r2)), 1)])))

    r0 = resid(np.zeros(3))
    sol = least_squares(resid, np.zeros(3), loss="soft_l1", f_scale=1.5)
    rot = float(np.degrees(np.linalg.norm(sol.x)))
    rms0 = trimmed_rms(r0)
    rms = trimmed_rms(sol.fun)
    info.update(rotation_deg=rot, rms_before_px=rms0, rms_after_px=rms)
    if rot > max_rot_deg or rms > 3.0:
        info["reason"] = "shift too large or boundary does not fit: recalibrate this camera"
        return None, info
    R = rodrigues(sol.x) @ R0
    th = th0.copy()
    th[3:6] = rotation_to_rvec(R)
    th[6:9] = -R @ C0
    J = sol.jac
    s2 = max(rms, 0.5) ** 2
    cov_rot = np.linalg.pinv(J.T @ J) * s2
    cov = calib.cov.copy()
    cov[3:6, 3:6] += cov_rot
    new = Calibration(calib.camera, calib.cage, calib.width, calib.height, th, cov, calib.floor_m, calib.rms_px,
                      calib.n_points, calib.reference_frame, calib.created,
                      (calib.notes + f" | boundary check rot={rot:.3f}deg rms={rms:.2f}px").strip(" |"))
    return new, info


# ---------------------------------------------------------------- per-fight re-registration

@dataclass
class Registration:
    ok: bool
    rotation_deg: float
    inliers: int
    residual_px: float
    calibration: Calibration | None
    reason: str = ""


def reregister(calib: Calibration, ref_img: np.ndarray, cur_img: np.ndarray,
               max_rot_deg: float = 8.0, max_resid_px: float = 2.0, min_inliers: int = 40) -> Registration:
    """Update a calibration for a camera that may have been bumped since the reference frame.

    Models the bump as a pure rotation about the camera centre (a mount knocked askew).
    If the rotation-only model does not explain the image change, the camera is rejected.
    Both images must be at the calibration's resolution.
    """
    import cv2
    g1 = cv2.cvtColor(ref_img, cv2.COLOR_BGR2GRAY) if ref_img.ndim == 3 else ref_img
    g2 = cv2.cvtColor(cur_img, cv2.COLOR_BGR2GRAY) if cur_img.ndim == 3 else cur_img
    orb = cv2.ORB_create(4000)
    k1, d1 = orb.detectAndCompute(g1, None)
    k2, d2 = orb.detectAndCompute(g2, None)
    if d1 is None or d2 is None or len(k1) < min_inliers or len(k2) < min_inliers:
        return Registration(False, float("nan"), 0, float("nan"), None, "too few features")
    m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d1, d2)
    if len(m) < min_inliers:
        return Registration(False, float("nan"), len(m), float("nan"), None, "too few matches")
    p1 = np.array([k1[x.queryIdx].pt for x in m])
    p2 = np.array([k2[x.trainIdx].pt for x in m])

    def rays(p):
        xu, yu = undistort_normalized(calib.theta, p, calib.cx, calib.cy)
        d = np.stack([xu, yu, np.ones_like(xu)], axis=1)
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    r1, r2 = rays(p1), rays(p2)
    rng = np.random.default_rng(0)
    best_in, best_R = None, None
    thr = 3.0 * max_resid_px / calib.theta[0]          # angular threshold (rad) for a few pixels
    for _ in range(300):
        idx = rng.choice(len(r1), 3, replace=False)
        Rk = _kabsch(r1[idx], r2[idx])
        err = np.linalg.norm(r1 @ Rk.T - r2, axis=1)
        inl = err < thr
        if best_in is None or inl.sum() > best_in.sum():
            best_in, best_R = inl, Rk
    if best_in is None or best_in.sum() < min_inliers:
        return Registration(False, float("nan"), int(0 if best_in is None else best_in.sum()), float("nan"), None,
                            "rotation-only model does not fit")
    Rd = _kabsch(r1[best_in], r2[best_in])
    resid = float(np.median(np.linalg.norm(r1[best_in] @ Rd.T - r2[best_in], axis=1)) * calib.theta[0])
    ang = float(np.degrees(np.arccos(np.clip((np.trace(Rd) - 1) / 2, -1, 1))))
    if ang > max_rot_deg or resid > max_resid_px:
        return Registration(False, ang, int(best_in.sum()), resid, None, "camera moved too much or not a pure rotation")
    R0 = rodrigues(calib.theta[3:6])
    Rn = Rd @ R0
    th = calib.theta.copy()
    th[3:6] = rotation_to_rvec(Rn)
    th[6:9] = Rd @ calib.theta[6:9]
    cov = calib.cov.copy()
    # registration adds its own small rotational uncertainty
    rot_sd = resid / calib.theta[0] / np.sqrt(max(best_in.sum(), 1))
    cov[3:6, 3:6] += np.eye(3) * rot_sd ** 2
    new = Calibration(calib.camera, calib.cage, calib.width, calib.height, th, cov, calib.floor_m,
                      calib.rms_px, calib.n_points, calib.reference_frame, calib.created,
                      (calib.notes + f" | reregistered rot={ang:.3f}deg").strip(" |"))
    return Registration(True, ang, int(best_in.sum()), resid, new)


def _kabsch(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rotation R minimising |R a_i - b_i|."""
    H = a.T @ b
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    D = np.diag([1, 1, d])
    return Vt.T @ D @ U.T
