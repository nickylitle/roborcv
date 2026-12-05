"""Camera model, floor calibration with covariance, back-projection, and per-fight re-registration.

World frame: metres, origin at the floor centre, z up. Floor corners are numbered
counter-clockwise as seen from above, starting at the RED corner:
    c0 = (-L/2, -W/2, 0), c1 = (+L/2, -W/2, 0), c2 = (+L/2, +W/2, 0), c3 = (-L/2, +W/2, 0)
Every camera of a cage is calibrated in this same frame, so their measurements are comparable.

Camera parameters: theta = [f, k1, k2, rx, ry, rz, tx, ty, tz]. The principal point is fixed
at the image centre. Distortion is radial (k1, k2), OpenCV convention.
"""
from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml
from scipy.optimize import least_squares

N_THETA = 9


# ---------------------------------------------------------------- geometry kernels (batched)

def rodrigues(r: np.ndarray) -> np.ndarray:
    """Rotation vectors (..., 3) to matrices (..., 3, 3)."""
    r = np.asarray(r, dtype=float)
    th = np.linalg.norm(r, axis=-1, keepdims=True)
    small = th < 1e-12
    k = np.where(small, 0.0, r / np.where(small, 1.0, th))
    kx, ky, kz = k[..., 0], k[..., 1], k[..., 2]
    zero = np.zeros_like(kx)
    K = np.stack([np.stack([zero, -kz, ky], -1),
                  np.stack([kz, zero, -kx], -1),
                  np.stack([-ky, kx, zero], -1)], -2)
    th = th[..., None]
    eye = np.broadcast_to(np.eye(3), K.shape)
    return eye + np.sin(th) * K + (1 - np.cos(th)) * (K @ K)


def rotation_to_rvec(R: np.ndarray) -> np.ndarray:
    import cv2
    rv, _ = cv2.Rodrigues(np.asarray(R, dtype=float))
    return rv.ravel()


def project(theta: np.ndarray, X: np.ndarray, cx: float, cy: float) -> np.ndarray:
    """World points X (n,3) -> pixels (n,2) for one parameter vector."""
    f, k1, k2 = theta[0], theta[1], theta[2]
    R = rodrigues(theta[3:6])
    Xc = X @ R.T + theta[6:9]
    z = Xc[:, 2]
    x, y = Xc[:, 0] / z, Xc[:, 1] / z
    r2 = x * x + y * y
    d = 1 + k1 * r2 + k2 * r2 * r2
    return np.stack([f * x * d + cx, f * y * d + cy], axis=1)


def backproject(theta: np.ndarray, uv: np.ndarray, z_plane: np.ndarray | float,
                cx: float, cy: float, iters: int = 10) -> np.ndarray:
    """Pixels -> world points on the horizontal plane z = z_plane.

    Batched: theta may be (9,) or (D, 9); uv may be (n, 2) or (D, n, 2); z_plane broadcasts
    against (D, n) or (n,). Returns (n, 3) or (D, n, 3).
    """
    theta = np.asarray(theta, dtype=float)
    uv = np.asarray(uv, dtype=float)
    single = theta.ndim == 1
    th = theta[None] if single else theta                      # (D, 9)
    D = th.shape[0]
    if uv.ndim == 2:
        uv = np.broadcast_to(uv, (D,) + uv.shape)
    f = th[:, 0][:, None]
    k1 = th[:, 1][:, None]
    k2 = th[:, 2][:, None]
    xd = (uv[..., 0] - cx) / f
    yd = (uv[..., 1] - cy) / f
    xu, yu = xd.copy(), yd.copy()
    for _ in range(iters):
        r2 = xu * xu + yu * yu
        d = 1 + k1 * r2 + k2 * r2 * r2
        xu, yu = xd / d, yd / d
    R = rodrigues(th[:, 3:6])                                  # (D,3,3)
    t = th[:, 6:9]                                             # (D,3)
    C = -np.einsum("dji,dj->di", R, t)                         # camera centre, (D,3)
    rays = np.stack([xu, yu, np.ones_like(xu)], axis=-1)       # (D,n,3) camera frame
    dw = np.einsum("dji,dnj->dni", R, rays)                    # world frame (R^T d)
    zp = np.broadcast_to(np.asarray(z_plane, dtype=float), xu.shape)
    lam = (zp - C[:, None, 2]) / dw[..., 2]
    P = C[:, None, :] + lam[..., None] * dw
    return P[0] if single else P


def undistort_normalized(theta: np.ndarray, uv: np.ndarray, cx: float, cy: float, iters: int = 10):
    """Pixels -> undistorted normalised camera coordinates (x_u, y_u) for one parameter vector."""
    uv = np.asarray(uv, float)
    f, k1, k2 = theta[0], theta[1], theta[2]
    xd, yd = (uv[:, 0] - cx) / f, (uv[:, 1] - cy) / f
    xu, yu = xd.copy(), yd.copy()
    for _ in range(iters):
        r2 = xu * xu + yu * yu
        d = 1 + k1 * r2 + k2 * r2 * r2
        xu, yu = xd / d, yd / d
    return xu, yu


def camera_center(theta: np.ndarray) -> np.ndarray:
    theta = np.asarray(theta, dtype=float)
    R = rodrigues(theta[..., 3:6])
    return -np.einsum("...ji,...j->...i", R, theta[..., 6:9])


# ---------------------------------------------------------------- floor geometry

def floor_corners(L: float, W: float) -> np.ndarray:
    return np.array([[-L / 2, -W / 2, 0], [L / 2, -W / 2, 0], [L / 2, W / 2, 0], [-L / 2, W / 2, 0]], float)


def floor_edges(L: float, W: float) -> list[tuple[np.ndarray, np.ndarray]]:
    c = floor_corners(L, W)
    return [(c[i], c[(i + 1) % 4]) for i in range(4)]


# ---------------------------------------------------------------- calibration

@dataclass
class Calibration:
    camera: str
    cage: str
    width: int
    height: int
    theta: np.ndarray
    cov: np.ndarray
    floor_m: tuple[float, float]
    rms_px: float
    n_points: int
    reference_frame: str | None = None
    created: str = field(default_factory=lambda: _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"))
    notes: str = ""

    @property
    def cx(self) -> float:
        return (self.width - 1) / 2.0

    @property
    def cy(self) -> float:
        return (self.height - 1) / 2.0

    def scaled(self, width: int, height: int) -> "Calibration":
        """Same camera at another resolution (e.g. 4K original vs 720p proxy)."""
        s = width / self.width
        if abs(height / self.height - s) > 1e-3:
            raise ValueError("aspect ratio changed")
        th = self.theta.copy()
        th[0] *= s
        cov = self.cov.copy()
        cov[0, :] *= s
        cov[:, 0] *= s
        return Calibration(self.camera, self.cage, width, height, th, cov, self.floor_m,
                           self.rms_px * s, self.n_points, self.reference_frame, self.created, self.notes)

    def sample_theta(self, n: int, rng: np.random.Generator) -> np.ndarray:
        return rng.multivariate_normal(self.theta, self.cov, size=n, method="eigh")

    def to_floor(self, uv: np.ndarray, z: float = 0.0) -> np.ndarray:
        return backproject(self.theta, uv, z, self.cx, self.cy)

    def to_image(self, X: np.ndarray) -> np.ndarray:
        return project(self.theta, np.asarray(X, float), self.cx, self.cy)

    @property
    def center(self) -> np.ndarray:
        return camera_center(self.theta)

    def floor_polygon_px(self, inset_m: float = 0.0, n_per_edge: int = 24) -> np.ndarray:
        L, W = self.floor_m
        pts = []
        for a, b in floor_edges(L - 2 * inset_m, W - 2 * inset_m):
            for s in np.linspace(0, 1, n_per_edge, endpoint=False):
                pts.append(a + s * (b - a))
        return self.to_image(np.array(pts))

    # -- persistence
    def save(self, path: str | Path) -> None:
        d = dict(camera=self.camera, cage=self.cage, width=self.width, height=self.height,
                 theta=[float(x) for x in self.theta], cov=[[float(x) for x in r] for r in self.cov],
                 floor_m=[float(x) for x in self.floor_m], rms_px=float(self.rms_px), n_points=int(self.n_points),
                 reference_frame=self.reference_frame, created=self.created, notes=self.notes)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(yaml.safe_dump(d, sort_keys=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Calibration":
        d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls(d["camera"], str(d["cage"]), int(d["width"]), int(d["height"]),
                   np.array(d["theta"], float), np.array(d["cov"], float), tuple(d["floor_m"]),
                   float(d["rms_px"]), int(d["n_points"]), d.get("reference_frame"), d.get("created", ""),
                   d.get("notes", ""))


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


def snap_edge_points(img: np.ndarray, p0, p1, n: int = 8, search_px: int = 14, margin: float = 0.08) -> np.ndarray:
    """Refine points along a roughly marked straight floor edge to the strongest intensity edge.

    p0, p1: approximate endpoints of a visible stretch of the floor boundary. Returns up to n
    sub-pixel edge points between them (endpoints excluded, so corners are not double counted).
    """
    import cv2
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img, (0, 0), 1.2).astype(float)
    gy, gx = np.gradient(g)
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = (p1 - p0) / np.linalg.norm(p1 - p0)
    nrm = np.array([-d[1], d[0]])
    out = []
    for s in np.linspace(margin, 1 - margin, n):
        c = p0 + s * (p1 - p0)
        offs = np.arange(-search_px, search_px + 1)
        pts = c[None] + offs[:, None] * nrm[None]
        xi = np.clip(np.round(pts[:, 0]).astype(int), 0, g.shape[1] - 1)
        yi = np.clip(np.round(pts[:, 1]).astype(int), 0, g.shape[0] - 1)
        mag = np.abs(gx[yi, xi] * nrm[0] + gy[yi, xi] * nrm[1])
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
              click_sd_px: float = 1.5, reference_frame: str | None = None) -> Calibration:
    """Fit camera parameters and their covariance from clicked floor features.

    corners_px: (4, 2) pixel positions of floor corners c0..c3 (c0 = red corner, CCW from above).
    edge_points: for edge i (c_i -> c_i+1), any number of clicked pixels lying on that floor edge.
    extra_points: optional (pixel, world_xyz) pairs, e.g. wall-top corners at a known height.
    height_prior_m: (mean, sd) of the camera height above the floor. Needed for near-overhead
        views, where focal length and height are otherwise degenerate.
    """
    import cv2
    L, W = floor_m
    cx, cy = (width - 1) / 2.0, (height - 1) / 2.0
    corners_all = np.asarray(corners_px, float).reshape(4, 2)
    vis = np.isfinite(corners_all).all(1)
    corners_init = _complete_corners(corners_all, edge_points)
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
    Hm, _ = cv2.findHomography(floor_corners(L, W)[:, :2], corners_init - [cx, cy])
    f_cands = []
    f_h = _focal_from_homography(Hm)
    if f_h is not None and 0.2 * width < f_h < 5 * width:
        f_cands.append(f_h)
    side_px = np.mean([np.linalg.norm(corners_init[i] - corners_init[(i + 1) % 4]) for i in range(4)])
    scale = side_px / np.mean([L, W])
    z0 = height_prior_m[0] if height_prior_m else 2.0
    f_cands.append(scale * z0)
    f_cands.append(0.9 * width)
    f_cands.append(0.6 * width)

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
        # weak regularisers keep distortion and focal sane when barely constrained
        r.append(np.array([th[1] / 1.0, th[2] / 1.0, np.log(abs(th[0]) / width + 1e-9) / 3.0]))
        return np.concatenate(r)

    best = None
    for f0 in f_cands:
        try:
            rvec, tvec = _initial_pose(corners_init, floor_corners(L, W), f0, cx, cy)
        except Exception:
            continue
        th0 = np.r_[f0, 0.0, 0.0, rvec, tvec]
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


# ---------------------------------------------------------------- check against the cage boundary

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
    pts_img, pts_world_a, pts_world_b = [], [], []
    for a, b in floor_edges(L - 2 * inset_m, W - 2 * inset_m):
        s = np.linspace(0.06, 0.94, n_per_edge)
        X = a + s[:, None] * (b - a)
        uv = calib.to_image(X)
        uv_n = calib.to_image(X + np.array([1e-3, 0, 0]) * 0 + (b - a) / np.linalg.norm(b - a) * 1e-3)
        for k in range(len(s)):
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
                pts_world_a.append(a)
                pts_world_b.append(b)
    info = dict(n_points=len(pts_img))
    if len(pts_img) < 12:
        info["reason"] = "too few boundary points visible"
        return None, info
    P = np.array(pts_img)
    A = np.array(pts_world_a)
    B = np.array(pts_world_b)
    th0 = calib.theta.copy()
    C0 = camera_center(th0)
    R0 = rodrigues(th0[3:6])

    def resid(dr):
        R = rodrigues(dr) @ R0
        th = th0.copy()
        th[3:6] = rotation_to_rvec(R)
        th[6:9] = -R @ C0
        # distance (px) from each snapped point to the projected world edge
        out = []
        for i in range(len(P)):
            seg = project(th, np.array([A[i], B[i]]), calib.cx, calib.cy)
            d = seg[1] - seg[0]
            n = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-12)
            out.append((P[i] - seg[0]) @ n)
        return np.array(out)

    r0 = resid(np.zeros(3))
    sol = least_squares(resid, np.zeros(3), loss="soft_l1", f_scale=1.5)
    rot = float(np.degrees(np.linalg.norm(sol.x)))
    rms0 = float(np.sqrt(np.mean(r0 ** 2)))
    rms = float(np.sqrt(np.mean(sol.fun ** 2)))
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


# ---------------------------------------------------------------- interactive clicking (desktop only)

def click_calibration_points(img: np.ndarray, n_edge: int = 4) -> dict[str, Any]:
    """OpenCV window: click 4 corners (red corner first, CCW from above), then points on each edge.

    Keys: left click = add point, u = undo, n = next step, q = quit. Returns pixel lists.
    """
    import cv2
    steps = [f"corner c{i}" for i in range(4)] + [f"edge c{i}->c{(i + 1) % 4} ({n_edge} pts, n=next)" for i in range(4)]
    pts: dict[str, list] = {"corners": [], "edges": [[] for _ in range(4)]}
    state = {"step": 0}
    win = "roborcv calibration"
    disp_scale = min(1.0, 1600 / img.shape[1])

    def on_mouse(ev, x, y, *_):
        if ev != cv2.EVENT_LBUTTONDOWN:
            return
        p = (x / disp_scale, y / disp_scale)
        s = state["step"]
        if s < 4:
            pts["corners"].append(p)
            state["step"] += 1
        elif s < 8:
            pts["edges"][s - 4].append(p)

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        vis = cv2.resize(img, None, fx=disp_scale, fy=disp_scale)
        for i, p in enumerate(pts["corners"]):
            q = (int(p[0] * disp_scale), int(p[1] * disp_scale))
            cv2.circle(vis, q, 6, (0, 0, 255) if i == 0 else (0, 255, 255), 2)
            cv2.putText(vis, f"c{i}", (q[0] + 8, q[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        for e in pts["edges"]:
            for p in e:
                cv2.circle(vis, (int(p[0] * disp_scale), int(p[1] * disp_scale)), 4, (255, 200, 0), -1)
        s = state["step"]
        msg = steps[s] if s < len(steps) else "done: press q"
        cv2.putText(vis, f"click {msg} | u=undo n=next q=finish", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (255, 255, 255), 2)
        cv2.imshow(win, vis)
        k = cv2.waitKey(30) & 0xFF
        if k == ord("q") and len(pts["corners"]) == 4:
            break
        if k == ord("n") and s >= 4:
            state["step"] = min(s + 1, 8)
        if k == ord("u"):
            if s >= 4 and s < 8 and pts["edges"][s - 4]:
                pts["edges"][s - 4].pop()
            elif s <= 4 and pts["corners"]:
                pts["corners"].pop()
                state["step"] = len(pts["corners"])
    cv2.destroyWindow(win)
    return pts
