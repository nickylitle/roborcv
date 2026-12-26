"""Projection, lens distortion and the Calibration of one camera."""
from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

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
    """Rotation matrix (3, 3) to rotation vector (3,) in radians."""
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
    """Where the camera is (..., 3), metres in the cage frame, from its parameters theta (..., 9)."""
    theta = np.asarray(theta, dtype=float)
    R = rodrigues(theta[..., 3:6])
    return -np.einsum("...ji,...j->...i", R, theta[..., 6:9])


# ---------------------------------------------------------------- floor geometry

def floor_corners(L: float, W: float) -> np.ndarray:
    """The four floor corners (4, 3) in metres of an L x W floor centred on the origin, counter-clockwise
    from (-, -)."""
    return np.array([[-L / 2, -W / 2, 0], [L / 2, -W / 2, 0], [L / 2, W / 2, 0], [-L / 2, W / 2, 0]], float)


def floor_edges(L: float, W: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """The four floor edges as (corner, next corner), in the order of floor_corners."""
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
        """Image centre, x (pixels)."""
        return (self.width - 1) / 2.0

    @property
    def cy(self) -> float:
        """Image centre, y (pixels)."""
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
        """n draws (n, 9) of the camera parameters from their uncertainty."""
        return rng.multivariate_normal(self.theta, self.cov, size=n, method="eigh")

    def to_floor(self, uv: np.ndarray, z: float = 0.0) -> np.ndarray:
        """Pixels (N, 2) to cage points (N, 3) in metres, on the plane at height z. A pixel looking above the
        horizon gives a point behind the camera, not NaN."""
        return backproject(self.theta, uv, z, self.cx, self.cy)

    def to_image(self, X: np.ndarray) -> np.ndarray:
        """Cage points (N, 3) in metres to pixels (N, 2)."""
        return project(self.theta, np.asarray(X, float), self.cx, self.cy)

    @property
    def center(self) -> np.ndarray:
        """Where the camera is (3,), metres in the cage frame."""
        return camera_center(self.theta)

    def floor_polygon_px(self, inset_m: float = 0.0, n_per_edge: int = 24) -> np.ndarray:
        """The floor's outline in pixels (4 * n_per_edge, 2), pulled in by inset_m metres. Many points
        per edge, because the lens bends straight lines."""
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
        """Write it as YAML."""
        d = dict(camera=self.camera, cage=self.cage, width=self.width, height=self.height,
                 theta=[float(x) for x in self.theta], cov=[[float(x) for x in r] for r in self.cov],
                 floor_m=[float(x) for x in self.floor_m], rms_px=float(self.rms_px), n_points=int(self.n_points),
                 reference_frame=self.reference_frame, created=self.created, notes=self.notes)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(yaml.safe_dump(d, sort_keys=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Calibration":
        """Read what save wrote."""
        d = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls(d["camera"], str(d["cage"]), int(d["width"]), int(d["height"]),
                   np.array(d["theta"], float), np.array(d["cov"], float), tuple(d["floor_m"]),
                   float(d["rms_px"]), int(d["n_points"]), d.get("reference_frame"), d.get("created", ""),
                   d.get("notes", ""))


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


def is_high_camera(camera: str) -> bool:
    """Is this one of the cameras looking down on the floor (overhead or ceiling), which measure
    velocities?"""
    from ..config import short_camera_name
    return short_camera_name(camera) in ("Ceiling-High", "Overhead-High", "Overhead")


def height_prior(camera: str, floor_m: tuple[float, float]) -> tuple[float, float]:
    """(mean, sd) camera height by role, scaled with the cage: large-cage overheads sit near 2.5 m,
    small-cage (8 ft) overheads near 1.1 m."""
    k = float(floor_m[0]) / 4.8768
    return (2.5 * k, 1.0 * k) if is_high_camera(camera) else (0.8 * k, 0.6 * k)
