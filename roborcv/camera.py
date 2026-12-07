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

_ROT_CACHE: dict = {}


def rodrigues(r: np.ndarray) -> np.ndarray:
    """Rotation vectors (..., 3) to matrices (..., 3, 3). A single rotation (one camera's, asked for
    every frame) is cached; the returned matrix is then read-only."""
    r = np.asarray(r, dtype=float)
    if r.size == 3:
        key = (r.shape, r.tobytes())
        R = _ROT_CACHE.get(key)
        if R is None:
            if len(_ROT_CACHE) > 512:
                _ROT_CACHE.clear()
            R = _rodrigues(r)
            R.flags.writeable = False
            _ROT_CACHE[key] = R
        return R
    return _rodrigues(r)


def _rodrigues(r: np.ndarray) -> np.ndarray:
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

_MASKS: dict = {}       # Calibration.floor_mask results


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

    def floor_outline_px(self, inset_m: float = 0.0, n_per_edge: int = 80) -> list[np.ndarray]:
        """The floor's outline as the runs of it that are in front of the camera and near the image (a low
        corner camera has its own corner behind or below it), for drawing."""
        L, W = self.floor_m
        X = np.concatenate([a + np.linspace(0, 1, n_per_edge, endpoint=False)[:, None] * (b - a)
                            for a, b in floor_edges(L - 2 * inset_m, W - 2 * inset_m)])
        X = np.vstack([X, X[:1]])
        zc = X @ rodrigues(self.theta[3:6])[2] + self.theta[8]
        uv = self.to_image(X)
        ok = (zc > 0.05) & (np.abs(uv[:, 0] - self.width / 2) < self.width) & (np.abs(uv[:, 1] - self.height / 2) < self.height)
        runs, cur = [], []
        for k in range(len(X)):
            if ok[k]:
                cur.append(uv[k])
            elif cur:
                runs.append(np.array(cur)); cur = []
        if cur:
            runs.append(np.array(cur))
        return [r for r in runs if len(r) > 1]

    def floor_mask(self, H: int, W: int, inset_m: float = 0.0) -> np.ndarray:
        """Pixels whose ray meets the floor in front of the camera, inside the floor (shrunk by inset_m;
        negative grows it). Built by back-projecting every pixel, so it stays right for low corner cameras
        whose view of the floor runs behind them. Kept per calibration and size (every hit window of a
        camera asks again), read-only."""
        cal = self if (self.width, self.height) == (W, H) else self.scaled(W, H)
        key = (cal.theta.tobytes(), tuple(cal.floor_m), H, W, float(inset_m))
        if key not in _MASKS:
            ys, xs = np.mgrid[0:H, 0:W]
            P = backproject(cal.theta, np.stack([xs.ravel() + 0.5, ys.ravel() + 0.5], 1), 0.0, cal.cx, cal.cy)
            zc = P @ rodrigues(cal.theta[3:6])[2] + cal.theta[8]
            L, Wf = cal.floor_m
            ok = (zc > 0) & (np.abs(P[:, 0]) <= L / 2 - inset_m) & (np.abs(P[:, 1]) <= Wf / 2 - inset_m)
            if len(_MASKS) >= 16:
                _MASKS.clear()
            _MASKS[key] = ok.reshape(H, W)
            _MASKS[key].flags.writeable = False
        return _MASKS[key]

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


_GRAD: list = [None, None, None, None]     # the last image snap_edge_points read, its blur and gradient


def snap_edge_points(img: np.ndarray, p0, p1, n: int = 8, search_px: int = 14, margin: float = 0.08) -> np.ndarray:
    """Refine points along a roughly marked straight floor edge to the strongest intensity edge.

    p0, p1: approximate endpoints of a visible stretch of the floor boundary. Returns up to n
    sub-pixel edge points between them (endpoints excluded, so corners are not double counted).
    """
    import cv2
    if _GRAD[0] is not img:          # callers snap one point at a time on the same image: blur it once
        g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img, (0, 0), 1.2).astype(float)
        _GRAD[:] = [img, g, *np.gradient(g)]
    _, g, gy, gx = _GRAD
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


# ---------------------------------------------------------------- automatic floor detection

def floor_region(img: np.ndarray, seed: tuple[int, int] | None = None, tol: float = 22.0,
                 uneven_light: bool = False) -> np.ndarray:
    """Floor-coloured region connected to a seed point: painted grey floor plus the pink and cyan
    corner zones and white logos, bounded by the dark skirt. Holes (robots, debris) are filled.

    The floor's colour is read from a small patch at the seed. uneven_light is for a view where that
    fails: the patch sits on a logo, or the light falls off across the floor so that one colour covers
    only part of it. The colour is then the usual colour of a wide box round the seed, fitted as a
    smooth function of position to the floor found so far, and the floor found again from that. For
    high cameras, where the floor fills the picture: on a low camera's view it takes in the skirt."""
    import cv2
    H, W = img.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (0, 0), 2), cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    if seed is None:
        seed = (W // 2, int(H * 0.6))
    r = (W // 4, H // 4) if uneven_light else (30, 30)
    y0, y1 = max(seed[1] - r[1], 0), min(seed[1] + r[1], H)
    x0, x1 = max(seed[0] - r[0], 0), min(seed[0] + r[0], W)
    ref = np.median(lab[y0:y1, x0:x1].reshape(-1, 3), axis=0)
    gray_floor = np.linalg.norm(lab - ref, axis=2) < tol
    if uneven_light:
        y, x = np.mgrid[0:H, 0:W].astype(np.float32)
        x, y = x / W - 0.5, y / H - 0.5
        A = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1)
        for _ in range(3):
            m = gray_floor[::4, ::4]
            if m.sum() < 100:
                break
            coef = np.linalg.lstsq(A[::4, ::4][m], lab[::4, ::4][m], rcond=None)[0]
            gray_floor = np.linalg.norm(lab - A @ coef, axis=2) < tol
    pink = (hsv[..., 0] > 140) & (hsv[..., 1] > 70) & (hsv[..., 2] > 100)
    cyan = (hsv[..., 0] > 75) & (hsv[..., 0] < 105) & (hsv[..., 1] > 70) & (hsv[..., 2] > 100)
    white = (hsv[..., 1] < 40) & (hsv[..., 2] > 170)
    k5 = np.ones((5, 5), np.uint8)
    zones = cv2.dilate((pink | cyan | white).astype(np.uint8), k5).astype(bool)
    m = (gray_floor | zones).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k5)
    n, lab_, st, _ = cv2.connectedComponentsWithStats(m)
    k = lab_[seed[1], seed[0]]
    if k == 0:
        k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    comp = (lab_ == k).astype(np.uint8)
    ff = comp.copy()
    mask = np.zeros((H + 2, W + 2), np.uint8)
    cv2.floodFill(ff, mask, (0, 0), 1)
    comp[ff == 0] = 1
    return comp.astype(bool), pink & comp.astype(bool), cyan & comp.astype(bool)


def _ransac_lines(P: np.ndarray, n_lines: int = 6, thr: float = 2.0, min_inl: int = 60, iters: int = 600,
                  seed: int = 0, min_len: float = 40) -> list[dict]:
    rng = np.random.default_rng(seed)
    P = P.astype(float)
    out = []
    for _ in range(n_lines):
        if len(P) < min_inl:
            break
        best = None
        for _ in range(iters):
            i, j = rng.choice(len(P), 2, replace=False)
            d = P[j] - P[i]
            Ln = np.linalg.norm(d)
            if Ln < max(min_len, 1e-6):
                continue
            nrm = np.array([-d[1], d[0]]) / Ln
            inl = np.abs((P - P[i]) @ nrm) < thr
            if best is None or inl.sum() > best.sum():
                best = inl
        if best is None or best.sum() < min_inl:
            break
        Q = P[best]
        c = Q.mean(0)
        _, _, vt = np.linalg.svd(Q - c)
        dv = vt[0]
        pr = (Q - c) @ dv
        out.append(dict(c=c, d=dv, n=int(best.sum()), p0=c + pr.min() * dv, p1=c + pr.max() * dv))
        P = P[~best]
    return out


def auto_floor_edges(img: np.ndarray, seed: tuple[int, int] | None = None, uneven_light: bool = False) -> dict:
    """Propose floor edges e0..e3 (c_i -> c_i+1) from one frame, using the pink (red, c0) and cyan
    (blue, c2) corner zones to name the corners. Returns edge segments (p0, p1) or None per edge,
    plus diagnostics. A proposal, not a calibration: check the overlay before trusting it."""
    import cv2
    H, W = img.shape[:2]
    floor, pink, cyan = floor_region(img, seed, uneven_light=uneven_light)
    cnts, _ = cv2.findContours(floor.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return dict(edges=[None] * 4, reason="no floor region")
    c = max(cnts, key=cv2.contourArea)[:, 0, :]
    inner = (c[:, 0] > 3) & (c[:, 0] < W - 4) & (c[:, 1] > 3) & (c[:, 1] < H - 4)
    lines = [l for l in _ransac_lines(c[inner]) if np.linalg.norm(l["p1"] - l["p0"]) > 0.12 * min(W, H)]
    # a true floor edge has (almost) all floor on one side of its infinite line; an edge of an object
    # standing on the floor (house bot, logo boundary) has floor on both sides
    fy, fx = np.nonzero(floor[::4, ::4])
    fpts = np.stack([fx * 4, fy * 4], 1).astype(float)
    valid = []
    for l in lines:
        side = (fpts - l["c"]) @ np.array([-l["d"][1], l["d"][0]])
        minority = min((side > 3).mean(), (side < -3).mean())
        l["minority"] = float(minority)
        if minority < 0.03:
            valid.append(l)
    lines = valid
    # drop near-duplicate lines (inner and outer edge of the same skirt)
    keep: list[dict] = []
    for l in sorted(lines, key=lambda x: -x["n"]):
        dup = False
        for k in keep:
            ang = abs(np.dot(l["d"], k["d"]))
            dist = abs((l["c"] - k["c"]) @ np.array([-k["d"][1], k["d"][0]]))
            if ang > 0.985 and dist < 0.06 * min(W, H):
                dup = True
        if not dup:
            keep.append(l)
    # a real floor edge is a crisp straight intensity edge along its whole visible length; a boundary
    # of the colour segmentation (shadow, logo, image border) is not
    for l in keep:
        l["snap_frac"] = len(snap_edge_points(img, l["p0"], l["p1"], n=14, search_px=6)) / 14.0
    # floor edges meet only at corners, at their ends: a line that meets a better supported edge in the
    # middle of its visible stretch is something standing against the skirt (the house bot). Only with
    # uneven_light, so for high cameras: a low camera's far edges meet at a shallow angle and overshoot
    # their corner by a long way.
    def cuts(a, b):
        A_ = np.array([a["p1"] - a["p0"], b["p0"] - b["p1"]]).T
        if abs(np.linalg.det(A_)) < 1e-6:
            return False
        return 0.25 < np.linalg.solve(A_, b["p0"] - a["p0"])[0] < 0.75

    kept = []
    for l in (l for l in keep if l["snap_frac"] >= 0.5):
        if not (uneven_light and any(cuts(k, l) for k in kept)):
            kept.append(l)
    keep = kept[:4]
    if len(keep) < 2:
        return dict(edges=[None] * 4, reason="fewer than 2 floor edges found")
    fc = np.argwhere(floor)[:, ::-1].mean(0)
    keep.sort(key=lambda l: np.arctan2(l["c"][1] - fc[1], l["c"][0] - fc[0]))   # around the floor, screen order
    if len(keep) == 3:
        # the missing edge sits in the widest angular gap: rotate it to between keep[2] and keep[0]
        ang = np.array([np.arctan2(l["c"][1] - fc[1], l["c"][0] - fc[0]) for l in keep])
        gaps = (np.roll(ang, -1) - ang) % (2 * np.pi)
        j = int(np.argmax(gaps))
        keep = keep[j + 1:] + keep[:j + 1]

    def inter(a, b):
        A = np.array([a["d"], -b["d"]]).T
        if abs(np.linalg.det(A)) < 1e-6:
            return None
        s = np.linalg.solve(A, b["c"] - a["c"])
        return a["c"] + s[0] * a["d"]

    # corners between consecutive lines (screen order is clockwise in image coordinates, i.e. y down)
    n = len(keep)
    corners = []
    for i in range(n):
        p = inter(keep[i], keep[(i + 1) % n]) if (n == 4 or i < n - 1) else None
        corners.append(p)
    zones = {}
    dist_to_edge = cv2.distanceTransform(floor.astype(np.uint8), cv2.DIST_L2, 5)
    diag = float(np.hypot(W, H))
    for key, zm in (("c0", pink), ("c2", cyan)):
        z = _corner_zone(zm, dist_to_edge)
        # a corner zone sits in a corner, against two floor edges; pink or cyan graphics elsewhere on
        # the floor (logos, lettering) touch at most one
        if z is not None and sum(_point_line_dist(z, l) < 0.12 * diag for l in keep) >= 2:
            zones[key] = z
    return dict(lines=keep, corner_candidates=corners, zones=zones, floor_centroid=fc, n_lines=n, floor=floor)


def _corner_zone(mask: np.ndarray, dist_to_edge: np.ndarray, min_area: int = 300) -> np.ndarray | None:
    """Centroid of the coloured corner zone: a solid patch touching the floor boundary. Logo lettering
    in the same colour is thin (removed by an opening) and sits away from the edges."""
    import cv2
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    best, score = None, 0.0
    for i in range(1, n):
        a = st[i, cv2.CC_STAT_AREA]
        if a < min_area:
            continue
        near_edge = float(np.mean(dist_to_edge[lab == i] < 12))
        sc = a * (0.1 + near_edge)
        if sc > score:
            best, score = cen[i], sc
    return None if best is None else np.asarray(best, float)


def plausible_camera(cal: "Calibration", floor_m: tuple[float, float], margin_m: float = 2.5) -> bool:
    """A fitted camera must sit near the cage, above the floor: rejects fits that converged to nonsense
    (a camera 7 m outside the cage still reprojects four lines well)."""
    c = cal.center
    half = max(floor_m) / 2
    return bool(np.isfinite(c).all() and abs(c[0]) <= half + margin_m and abs(c[1]) <= half + margin_m
                and 0.15 <= c[2] <= 6.0)


# BrettZone fixed cage cameras: focal length / image width, from four-edge calibrations at four events
# (0.37 to 0.45). Used as a prior (sd 12%) for fits from marks: a low corner camera sees its own two
# edges only briefly, and focal length then trades off against distance.
FOCAL_FAMILY = 0.414

# Every NHRL cage camera is an iPhone 15 Pro on its ultra-wide lens (13 mm equivalent; fits give 91 to
# 107 degrees across, depending on zoom and stabilisation crop, so focal length stays free). iOS lens
# correction removes most of the distortion, and what is left is the same on every camera. ((k1 mean,
# sd), (k2 mean, sd)) from the five large-cage overhead fits without this prior, which see the whole
# floor: k1 -0.023 to -0.061, k2 0.00 to 0.03, each known to about 0.015. The sds cover that scatter
# and the fit error. Pass lens_prior=None to fit a camera that is not one of these.
LENS_IPHONE_15_PRO_ULTRAWIDE = ((-0.045, 0.03), (0.015, 0.02))


def rotate_world(cal: "Calibration", quarter_turns: int) -> "Calibration":
    """The same camera with the cage's corner names turned by quarter_turns x 90 degrees about the
    vertical: the fix when a camera's corners were named starting from the wrong corner."""
    import cv2
    th = cal.theta.copy()
    R, _ = cv2.Rodrigues(th[3:6])
    a = quarter_turns * np.pi / 2
    Rz = np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
    th[3:6] = cv2.Rodrigues(R @ Rz)[0].ravel()
    return Calibration(cal.camera, cal.cage, cal.width, cal.height, th, cal.cov.copy(), cal.floor_m, cal.rms_px,
                       cal.n_points, cal.reference_frame, cal.created,
                       (cal.notes + f" | corner names turned {quarter_turns * 90} deg").strip(" |"))


def _point_line_dist(p: np.ndarray, l: dict) -> float:
    d = l["d"] / np.linalg.norm(l["d"])
    v = np.asarray(p, float) - l["c"]
    return float(abs(v[0] * d[1] - v[1] * d[0]))


def _name_corners(K: list, lines: list, zones: dict, diag: float) -> int | None:
    """Index a of the corner candidate that is c0 (K[i] = L[i] x L[i+1], clockwise on screen; None if
    unknown). Each visible corner zone votes by its distance to the corner it implies; a zone whose
    corner is off the detected chain is scored by its distance to the known edge through it, plus a
    penalty, so known corners are preferred."""
    best = None
    for a in range(4):
        score, n = 0.0, 0
        for key, off in (("c0", 0), ("c2", 2)):
            if key not in zones:
                continue
            z = zones[key]
            i = (a - off) % 4
            if K[i] is not None:
                d = float(np.linalg.norm(z - K[i]))
            else:
                ds = [_point_line_dist(z, l) for l in (lines[i], lines[(i + 1) % 4]) if l is not None]
                d = (min(ds) if ds else diag) + 0.25 * diag
            score += d
            n += 1
        if n and (best is None or score < best[0]):
            best = (score, a)
    return None if best is None else best[1]


def auto_calibrate(img: np.ndarray, camera: str, cage: str, floor_m: tuple[float, float],
                   height_prior_m: tuple[float, float] | None = None, max_rms_px: float = 3.0,
                   min_iou: float = 0.6, lens_prior=LENS_IPHONE_15_PRO_ULTRAWIDE,
                   uneven_light: bool = False) -> tuple[Calibration | None, dict]:
    """Calibrate a camera from one image with no clicks.

    Needs three or four floor edges (corners may be off-screen) and at least one corner zone (pink =
    red corner c0, cyan = blue corner c2) to name the corners. With three edges the fourth edge is out
    of view; the fit is started from several guesses of where it lies and the best plausible one kept.
    Accepted only if the fit is tight, the camera sits somewhere sensible, and the fitted floor covers
    the floor region found in the image. uneven_light: see floor_region; try it when the plain fit fails."""
    import cv2
    det = auto_floor_edges(img, uneven_light=uneven_light)
    n = det.get("n_lines", 0)
    info = {"n_lines": n, "reason": det.get("reason")}
    if n not in (3, 4):
        info["reason"] = info.get("reason") or f"need 3 or 4 floor edges, found {n}"
        return None, info
    zones = det["zones"]
    if not zones:
        info["reason"] = "no corner zone (pink or cyan) visible to name the corners"
        return None, info
    H, W = img.shape[:2]
    diag = float(np.hypot(W, H))
    lines = list(det["lines"]) + [None] * (4 - n)
    K = [None if k is None else np.asarray(k, float) for k in list(det["corner_candidates"])[:4]]
    K += [None] * (4 - len(K))
    if n == 3:
        K[2] = K[3] = None
    if n == 4 and any(k is None for k in K):
        info["reason"] = "parallel edges in the image"
        return None, info
    a = _name_corners(K, lines, zones, diag)
    if a is None:
        info["reason"] = "could not name the corners"
        return None, info
    # world edge i (c_i -> c_i+1) is screen line L[a - i]
    edge_pts = []
    for i in range(4):
        l = lines[(a - i) % 4]
        edge_pts.append(snap_edge_points(img, l["p0"], l["p1"], n=14, search_px=6) if l is not None
                        else np.zeros((0, 2)))
    if sum(len(e) >= 3 for e in edge_pts) < n:
        info["reason"] = "too few snapped points on an edge"
        return None, info
    if height_prior_m is None:
        height_prior_m = height_prior(camera, floor_m)
    # initial corner guesses in world order c0..c3
    inits = []
    named = [K[(a - i) % 4] for i in range(4)]
    if n == 4:
        inits.append(np.array(named))
    else:
        # the two known corners share the middle edge; the unknown ones lie along the side edges, on
        # the far side from that edge. Try several distances.
        fc = det["floor_centroid"]
        k_known = [i for i in range(4) if named[i] is not None]
        span = float(np.linalg.norm(named[k_known[0]] - named[k_known[1]]))
        for t in (0.7, 1.2, 2.0, 3.5, 6.0):
            guess = [None if x is None else x.copy() for x in named]
            for i in range(4):
                if guess[i] is not None:
                    continue
                # neighbour of i that is known, and the screen line joining them
                for j in ((i - 1) % 4, (i + 1) % 4):
                    if named[j] is not None:
                        e = i if j == (i + 1) % 4 else j            # world edge index between i and j
                        l = lines[(a - e) % 4]
                        d = l["d"] / np.linalg.norm(l["d"])
                        if np.dot(fc - named[j], d) < 0:
                            d = -d
                        guess[i] = named[j] + t * span * d
                        break
            if all(g is not None for g in guess):
                inits.append(np.array(guess))
    corners = np.array([np.full(2, np.nan) if x is None else x for x in named])
    if n == 4:
        corners[:] = np.nan          # edges carry the four-edge fit, as before
    best, last_err = None, None
    for ci in inits:
        try:
            cal = calibrate(camera, cage, W, H, floor_m, corners, edge_pts, height_prior_m=height_prior_m,
                            init_corners=ci, focal_prior=None if n == 4 else (FOCAL_FAMILY * W, 0.15),
                            lens_prior=lens_prior)
        except Exception as e:  # noqa: BLE001
            last_err = e
            continue
        if not plausible_camera(cal, floor_m) or not np.isfinite(cal.rms_px):
            continue
        if best is None or cal.rms_px < best.rms_px:
            best = cal
    if best is None:
        info["reason"] = f"fit failed ({last_err})" if last_err else "no plausible fit"
        return None, info
    info.update(rms_px=best.rms_px, center=best.center.tolist(), corner_named_from=sorted(zones))
    poly = best.floor_mask(H, W)
    fl = det["floor"].astype(bool)
    iou = float((fl & poly).sum() / max((fl | poly).sum(), 1))
    info["floor_iou"] = iou
    if best.rms_px > max_rms_px or iou < min_iou:
        info["reason"] = f"fit rejected (rms {best.rms_px:.2f} px, floor overlap {iou:.2f})"
        return None, info
    return best, info


def calibrate_from_marks(img: np.ndarray, camera: str, cage: str, floor_m: tuple[float, float],
                         marks: dict, height_prior_m: tuple[float, float] | None = None,
                         focal_sd: float = 0.12, refine: bool = True,
                         lens_prior=LENS_IPHONE_15_PRO_ULTRAWIDE) -> tuple["Calibration | None", dict]:
    """Calibrate from rough marks made by looking at the image (by an AI or a person).

    marks = {"edges": [[p0, p1] or None, x4], "corners": [p or None, x4]}: edge i runs from corner c_i
    to c_i+1 (c0 = red/pink corner, counter-clockwise seen from above); p0, p1 bound the visible stretch
    of that floor edge. Corners may be rough guesses, even off-screen. Marks only need to be within
    about 10 px: edge points are snapped to the real intensity edge, corners are used only where an
    adjacent edge is out of view, and to start the fit."""
    H, W = img.shape[:2]
    if marks.get("edges") in (None, "auto"):
        marks = marks_from_corners(marks["corners"], W, H, marks.get("visible"))
    edge_pts, n_vis = [], 0
    for i in range(4):
        e = marks["edges"][i] if i < len(marks.get("edges", [])) else None
        pts = np.zeros((0, 2))
        if e is not None:
            p0, p1 = np.asarray(e[0], float), np.asarray(e[1], float)
            for search in (8, 14):
                pts = snap_edge_points(img, p0, p1, n=16, search_px=search, margin=0.03)
                if len(pts) >= 6:
                    break
        edge_pts.append(pts)
        n_vis += len(pts) >= 3
    info = dict(edge_points=[int(len(e)) for e in edge_pts])
    if n_vis < 2:
        info["reason"] = "fewer than two floor edges could be snapped"
        return None, info
    rough = [None if c is None else np.asarray(c, float) for c in marks.get("corners", [None] * 4)]
    corners = np.full((4, 2), np.nan)
    for i in range(4):
        both = len(edge_pts[(i - 1) % 4]) >= 3 and len(edge_pts[i]) >= 3
        if not both and rough[i] is not None and 0 <= rough[i][0] < W and 0 <= rough[i][1] < H:
            corners[i] = rough[i]           # visible corner whose edges are not both seen
    init = None
    if all(r is not None for r in rough):
        init = np.array(rough)
    if height_prior_m is None:
        height_prior_m = height_prior(camera, floor_m)
    try:
        cal = calibrate(camera, cage, W, H, floor_m, corners, edge_pts, height_prior_m=height_prior_m,
                        click_sd_px=1.0, init_corners=init,
                        focal_prior=(FOCAL_FAMILY * W, focal_sd), lens_prior=lens_prior)
    except Exception as e:  # noqa: BLE001
        info["reason"] = f"fit failed: {e}"
        return None, info
    if refine:
        loose = sum(len(e) >= 6 for e in edge_pts) < n_vis or n_vis < 4
        new, rinfo = resnap_fit(img, cal, height_prior_m=height_prior_m, lens_prior=lens_prior)
        info["resnap"] = rinfo["iterations"]
        if new is not cal and (loose or new.rms_px <= 1.5 * cal.rms_px):
            cal = new
    cal.notes = (cal.notes + " | from marked edges, snapped").strip(" |")
    info.update(rms_px=cal.rms_px, center=cal.center.round(3).tolist(), f=float(cal.theta[0]))
    if not plausible_camera(cal, floor_m):
        info["reason"] = f"implausible camera position {cal.center.round(2).tolist()}"
        return None, info
    return cal, info


def _clip_segment(p0: np.ndarray, p1: np.ndarray, W: int, H: int, margin: float = 6.0):
    """The part of segment p0-p1 inside the image (shrunk by margin), or None."""
    t = np.linspace(0.0, 1.0, 400)
    P = p0[None] + t[:, None] * (p1 - p0)[None]
    inside = (P[:, 0] > margin) & (P[:, 0] < W - margin) & (P[:, 1] > margin) & (P[:, 1] < H - margin)
    if inside.sum() < 20:
        return None
    i = np.flatnonzero(inside)
    return P[i[0]], P[i[-1]]


def marks_from_corners(corners: list, W: int, H: int, visible: list | None = None, inset: float = 0.06) -> dict:
    """Rough edges from rough corners: each edge runs between its two corners (corners may lie
    off-screen, even far off for the corner under a low camera), clipped to the image, and pulled in a
    little at the ends that are real corners in view (where the snap could catch the other edge)."""
    edges = []
    for i in range(4):
        a, b = corners[i], corners[(i + 1) % 4]
        if a is None or b is None or (visible is not None and not visible[i]):
            edges.append(None)
            continue
        a, b = np.asarray(a, float), np.asarray(b, float)
        seg = _clip_segment(a, b, W, H)
        if seg is None:
            edges.append(None)
            continue
        p0, p1 = seg
        d = p1 - p0
        pull = min(inset * float(np.linalg.norm(d)), 25.0) * d / max(float(np.linalg.norm(d)), 1e-9)
        if np.allclose(p0, a, atol=8):
            p0 = p0 + pull
        if np.allclose(p1, b, atol=8):
            p1 = p1 - pull
        edges.append([p0.tolist(), p1.tolist()])
    return dict(edges=edges, corners=corners)


def is_high_camera(camera: str) -> bool:
    from .config import short_camera_name
    return short_camera_name(camera) in ("Ceiling-High", "Overhead-High", "Overhead")


def height_prior(camera: str, floor_m: tuple[float, float]) -> tuple[float, float]:
    """(mean, sd) camera height by role, scaled with the cage: large-cage overheads sit near 2.5 m,
    small-cage (8 ft) overheads near 1.1 m."""
    k = float(floor_m[0]) / 4.8768
    return (2.5 * k, 1.0 * k) if is_high_camera(camera) else (0.8 * k, 0.6 * k)


def resnap_fit(img: np.ndarray, cal: "Calibration", search_px: int = 10, n_per_edge: int = 28,
               focal_sd: float = 0.12, iters: int = 3,
               height_prior_m: tuple[float, float] | None = None,
               lens_prior=LENS_IPHONE_15_PRO_ULTRAWIDE, focal_px: float | None = None) -> tuple["Calibration", dict]:
    """Refine a calibration against the image: project each floor edge (with lens distortion), snap
    points along it to the real edge, and re-fit everything (focal length, distortion, pose). Makes
    rough marks good enough: the curve of each edge comes from the model, not from the marks.
    focal_px: centre of the focal length prior (default: the camera family's)."""
    H, W = img.shape[:2]
    best, info = cal, dict(iterations=[])
    keep = cal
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
        if keep is cal or new.rms_px < keep.rms_px:
            keep = new
        if moved < 0.5:
            break
    return keep, info


def calibrate_from_mount(img: np.ndarray, camera: str, starts: list, max_rms_px: float = 1.5,
                         min_edges: int = 3) -> tuple[Calibration | None, dict]:
    """Calibrate a camera from checked fits of the same mount at other events (or of the same camera in
    a cage of the same build): each is turned to put the most floor boundary on image edges
    (search_rotation), then re-fitted to the edges it lands on (resnap_fit: focal length, lens and
    position free). For a view whose floor colour runs into the glass beside it, so that the floor
    region finds too few edges. starts: [(name, Calibration)]. Kept: the fit with the lowest rms that
    snaps at least min_edges edges. Good fits come to about 1 px; at nhrl_dec26pro Cage 2 a fit with
    rms 2.3 px had its far edge 45 px inside the floor."""
    best, info = None, dict(starts=len(starts))
    for name, s in starts:
        c = Calibration(camera, s.cage, s.width, s.height, s.theta.copy(), s.cov.copy(), s.floor_m, s.rms_px, s.n_points)
        if (img.shape[1], img.shape[0]) != (c.width, c.height):
            c = c.scaled(img.shape[1], img.shape[0])
        turned, _ = search_rotation(c, img)
        new, r = resnap_fit(img, turned if turned is not None else c,
                            height_prior_m=height_prior(camera, c.floor_m), focal_px=c.theta[0], focal_sd=0.05)
        its = r["iterations"]
        if new is c or new is turned or not its:
            continue
        edges = sum(n >= 10 for n in its[-1]["points"])
        if edges < min_edges or new.rms_px > max_rms_px or not plausible_camera(new, new.floor_m):
            continue
        if best is None or new.rms_px < best.rms_px:
            best = new
            info.update(rms_px=new.rms_px, edge_points=its[-1]["points"], center=new.center.round(3).tolist(),
                        start=name)
    if best is None:
        return None, dict(info, reason="no start from the usual mount fits this view's floor edges")
    best.notes = (best.notes + " | from the usual mount, re-fitted to this view's floor edges").strip(" |")
    return best, info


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
    pts_img, pts_world_a, pts_world_b = [], [], []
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


# ---------------------------------------------------------------- interactive clicking (desktop only)

def click_calibration_points(img: np.ndarray, n_edge: int = 4) -> dict[str, Any]:
    """OpenCV window: click 4 corners (red corner first, CCW from above), then points on each edge.

    Keys: left click = add point, n = corner not visible / next edge, u = undo, q = finish.
    Returns pixel lists; a skipped corner is None.
    """
    import cv2
    names = ["c0 (pink/red corner)", "c1 (next corner counterclockwise)", "c2 (cyan/blue corner)", "c3 (last corner)"]
    steps = [f"corner {names[i]}, n = not visible" for i in range(4)] + \
            [f"edge c{i}->c{(i + 1) % 4} ({n_edge} pts, n=next)" for i in range(4)]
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
            if p is None:
                continue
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
        if k == ord("n") and s < 4:            # corner outside the picture or hidden
            pts["corners"].append(None)
            state["step"] += 1
        elif k == ord("n") and s >= 4:
            state["step"] = min(s + 1, 8)
        if k == ord("u"):
            if s >= 4 and s < 8 and pts["edges"][s - 4]:
                pts["edges"][s - 4].pop()
            elif s <= 4 and pts["corners"]:
                pts["corners"].pop()
                state["step"] = len(pts["corners"])
    cv2.destroyWindow(win)
    return pts
