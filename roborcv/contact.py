"""Both robots' floor positions through a contact, from every calibrated view at once.

When two robots touch, each camera sees one merged blob, and a split of that blob by colour or
k-means has heavy tails. Here each robot is an oriented box (L, W, h) standing on the floor at
(x, y, yaw). Both boxes are drawn into every camera, the nearer one hiding the farther, and their
poses are fitted to the observed foreground masks (and, where given, to a per-pixel colour map
that says which robot a pixel belongs to). Cameras look at the pair from different directions,
which is what separates them; one camera alone still gives an answer, with a wider uncertainty.

Every time step is fitted on its own masks only. The neighbouring step is used to start the search
and to keep the two robots' names, never as a prior: nothing here smooths a path, so an abrupt
velocity change at an impact survives, and velocities are left to hits.fit_hit.

Cameras are not synchronised. Frames of different cameras within 1/120 s of each other are fitted
together as one group, each frame used once, and the group's time is the mean of its frame times
weighted by how much each view tells about position. What is left of the time skew (a view that
leads or lags the group time sees the robot a little ahead or behind) goes into the covariance.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .camera import Calibration, backproject

TOL_S = 1 / 120       # frames this close in time are fitted together
N_PX = 64             # the fit window is shrunk to about this many pixels a side
CELL = 8              # residuals are summed over cells of this many reduced pixels for the covariance
EDGE_PX = 0.4         # a mask edge is only this good, in full-image pixels, however many pixels agree
OK_SD = 0.03          # a position worse than this (m, 1 sd, everything included) is not called ok
SIZE_SD = 0.2         # box sizes are known to about 20%


@dataclass
class ViewWindow:
    """One camera's foreground masks through the contact."""
    calib: Calibration                    # at the resolution of the mask image
    t: np.ndarray                         # (n,) frame times on the fight clock (s)
    masks: list                           # n bool ROI masks (foreground)
    offsets: list                         # n ROI top-left (x0, y0) in full-image pixels
    llr: list | None = None               # n float maps, log p(robot 0) / p(robot 1), shaped like the masks


@dataclass
class RobotPrior:
    L: float
    W: float
    h: float                              # box size (m), good to about 20%
    xy0: np.ndarray                       # floor position (m) in a clean frame of the window, before contact
    yaw0: float | None = None
    t0: float | None = None               # when the robot was at xy0, if known


@dataclass
class _Obs:
    """One frame of one view, cut to a window around the robots and shrunk."""
    cal: Calibration
    x0: float
    y0: float
    s: int
    M: np.ndarray                         # (h, w) share of each reduced pixel that is foreground
    Q: np.ndarray | None                  # (h, w) M * tanh(llr / 2): +1 surely robot 0, -1 surely robot 1
    cell: np.ndarray                      # (h * w,) covariance cell of each pixel
    t: float


_SX = np.array([1, 1, -1, -1, 1, 1, -1, -1]) / 2
_SY = np.array([1, -1, -1, 1, 1, -1, -1, 1]) / 2
_SZ = np.array([0, 0, 0, 0, 1, 1, 1, 1.0])


def _box(pose, size) -> np.ndarray:
    """The 8 corners (8, 3) of a box of size (L, W, h) standing at pose (x, y, yaw)."""
    c, s = np.cos(pose[2]), np.sin(pose[2])
    lx, ly = _SX * size[0], _SY * size[1]
    X = np.empty((8, 3))
    X[:, 0] = pose[0] + c * lx - s * ly
    X[:, 1] = pose[1] + s * lx + c * ly
    X[:, 2] = _SZ * size[2]
    return X


def _outline(ob: _Obs, pose, size) -> np.ndarray | None:
    """The box's silhouette (convex hull of its corners) in reduced window pixels."""
    uv = (ob.cal.to_image(_box(pose, size)) - (ob.x0, ob.y0) + 0.5) / ob.s - 0.5
    if not np.isfinite(uv).all() or np.abs(uv).max() > 1e5:
        return None
    return cv2.convexHull(uv.astype(np.float32))[:, 0]


def _render(ob: _Obs, pose, size) -> np.ndarray:
    """Share of each reduced pixel covered by the box, drawn 4 times finer and averaged so that it
    changes smoothly as the box moves (the fit differentiates it numerically)."""
    h, w = ob.M.shape
    img = np.zeros((4 * h, 4 * w), np.uint8)
    hull = _outline(ob, pose, size)
    if hull is not None:
        cv2.fillConvexPoly(img, np.round((hull * 4 + 1.5) * 16).astype(np.int32), 255, cv2.LINE_AA, 4)
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def _observe(view: ViewWindow, i: int, poses: list, sizes) -> _Obs | None:
    """Cut frame i of a view to a window around where the robots may be (the given poses), shrunk by a
    whole factor. Foreground far from the robots (the house bot, debris) is left out this way."""
    x0, y0 = view.offsets[i]
    m = view.masks[i]
    uv = np.concatenate([view.calib.to_image(_box(p[k], sizes[k])) for p in poses for k in range(2)])
    if not np.isfinite(uv).all():
        return None
    lo, hi = uv.min(0), uv.max(0)
    pad = max(6.0, 0.35 * float((hi - lo).max()))
    a = np.maximum(np.floor(lo - pad).astype(int) - (x0, y0), 0)
    b = np.minimum(np.ceil(hi + pad).astype(int) - (x0, y0), (m.shape[1], m.shape[0]))
    if max(m.shape) <= 2 * N_PX:          # a small ROI is taken whole: a robot lost from its box can be found again
        a, b = np.zeros(2, int), np.array([m.shape[1], m.shape[0]])
    if (b - a).min() < 8:
        return None
    s = int(np.ceil((b - a).max() / N_PX))
    w, h = (b - a) // s
    if min(w, h) < 4:
        return None
    cut = lambda im: im[a[1]:a[1] + h * s, a[0]:a[0] + w * s].astype(np.float32).reshape(h, s, w, s).mean((1, 3))
    M = cut(m)
    Q = None
    if view.llr is not None:
        Q = cut(np.where(m, np.tanh(np.asarray(view.llr[i], np.float32) / 2), 0))
    jj, ii = np.meshgrid(np.arange(w) // CELL, np.arange(h) // CELL)
    return _Obs(view.calib, x0 + a[0], y0 + a[1], s, M, Q, (ii * (w // CELL + 1) + jj).ravel(), float(view.t[i]))


def _residuals(obs: list, x: np.ndarray, sizes, cache: dict) -> np.ndarray:
    """Model minus observation for every pixel of every view, then one term that keeps the two boxes
    from standing inside each other.

    Shape: the union of the two silhouettes against the mask. Colour, where given: the nearer robot's
    visible part is its whole silhouette, the farther one's is what the nearer leaves uncovered, and
    their difference is compared with the colour map, weighted by how sure the colour is."""
    out = []
    for k, ob in enumerate(obs):
        S = []
        for i in range(2):
            key = (k, i, x[3 * i:3 * i + 3].tobytes(), np.asarray(sizes[i]).tobytes())
            if key not in cache:
                cache[key] = _render(ob, x[3 * i:3 * i + 3], sizes[i])
            S.append(cache[key])
        out.append((S[0] + S[1] - S[0] * S[1] - ob.M).ravel())
        if ob.Q is not None:
            C = ob.cal.center
            d = [np.linalg.norm(C - np.r_[x[3 * i:3 * i + 2], sizes[i][2] / 2]) for i in range(2)]
            V = [S[0] * (1 - S[1]), S[1]] if d[1] < d[0] else [S[0], S[1] * (1 - S[0])]
            out.append((np.abs(ob.Q) * (V[0] - V[1]) - ob.Q).ravel())
    d_min = 0.4 * (min(sizes[0][:2]) + min(sizes[1][:2]))
    d = np.linalg.norm(x[0:2] - x[3:5])
    area = sum(float(ob.M.sum()) for ob in obs)
    out.append([np.sqrt(area) * max(0.0, 1 - d / d_min)])
    return np.concatenate(out)


def _jac(fun, x: np.ndarray, h: np.ndarray) -> np.ndarray:
    J = []
    for k in range(len(x)):
        e = np.zeros(len(x))
        e[k] = h[k]
        J.append((fun(x + e) - fun(x - e)) / (2 * h[k]))
    return np.stack(J, 1)


def _lm(fun, x: np.ndarray, h: np.ndarray, maxit: int = 12):
    """Levenberg-Marquardt with central differences of step h (about half a reduced pixel: the drawn
    silhouettes are only smooth at that scale). Returns the solution and its residuals."""
    r = fun(x)
    lam = 1e-2
    for _ in range(maxit):
        J = _jac(fun, x, h)
        A, g = J.T @ J, J.T @ r
        for _ in range(5):
            dx = np.linalg.solve(A + np.diag(lam * np.diag(A) + 1e-9 / h ** 2), -g)
            r2 = fun(x + dx)
            if r2 @ r2 < r @ r:
                break
            lam *= 6
        else:
            break
        x, r, lam = x + dx, r2, max(lam / 4, 1e-5)
        if (np.abs(dx) < 0.1 * h).all():
            break
    return x, r


def _steps(obs: list, x: np.ndarray, sizes) -> np.ndarray:
    """Finite-difference steps (half a reduced pixel on the floor, in the median view), and each
    view's metres per reduced pixel."""
    mpp = []
    for ob in obs:
        p = np.r_[x[0:2] + x[3:5], 0.0] / 2
        uv = ob.cal.to_image(np.stack([p, p + (0.01, 0, 0), p + (0, 0.01, 0)]))
        mpp.append(0.01 * ob.s / max(1e-6, float(np.sqrt(abs(np.linalg.det(uv[1:] - uv[0]))))))
    hxy = float(np.clip(0.5 * np.median(mpp), 5e-4, 0.03))
    return np.array([hxy, hxy, 4 * hxy / sum(sizes[0][:2]), hxy, hxy, 4 * hxy / sum(sizes[1][:2])]), mpp


def _cells(obs: list) -> np.ndarray:
    """Covariance cell of every residual of a group: pixels in blocks per view, then the overlap term."""
    out, c0 = [], 0
    for ob in obs:
        out.append(np.tile(ob.cell, 2 if ob.Q is not None else 1) + c0)
        c0 = out[-1].max() + 1
    return np.r_[np.concatenate(out), c0]


def _sandwich(J: np.ndarray, r: np.ndarray, cells: np.ndarray, ridge: np.ndarray):
    """Covariance of a least-squares fit whose residuals err together within cells, and (J'J)^-1.

    Mask errors are not independent from pixel to pixel (a shadow, a blurred edge, a box that is not
    quite the robot's shape), so the usual s^2 (J'J)^-1 would be far too small. The sandwich form
    H^-1 (sum over cells of g g') H^-1 with g = J'r per cell lets neighbouring pixels err together.
    ridge: a very weak prior that keeps a parameter no view can see from blowing up the inverse."""
    Hi = np.linalg.inv(J.T @ J + np.diag(ridge) * 1e-2 * max(1.0, float(r @ r)))
    G = np.stack([np.bincount(cells, J[:, k] * r) for k in range(J.shape[1])], 1)
    n = int((np.abs(G).sum(1) > 0).sum())
    return Hi @ (G.T @ G) @ Hi * n / max(1, n - J.shape[1]), Hi


def _calibration_shift(ob: _Obs, x: np.ndarray, sizes) -> tuple[np.ndarray, np.ndarray]:
    """How far each robot's floor position moves per standard deviation of each camera parameter
    ((6, 9), yaw rows zero), and the parameters' correlation matrix."""
    cal = ob.cal
    sd = np.sqrt(np.clip(np.diag(cal.cov), 0, None))
    A = np.zeros((6, 9))
    for k in range(2):
        X = np.r_[x[3 * k:3 * k + 2], sizes[k][2] / 2][None]
        # a small step: a wide spread in focal length and height that cancel on the floor must cancel here
        P = backproject(np.r_[cal.theta + 0.01 * np.diag(sd), cal.theta - 0.01 * np.diag(sd)], cal.to_image(X), X[0, 2],
                        cal.cx, cal.cy)
        A[3 * k:3 * k + 2] = ((P[:9, 0, :2] - P[9:, 0, :2]) / 0.02).T
    return A, cal.cov / np.maximum(np.outer(sd, sd), 1e-300)


def _on_floor(ob: _Obs, ij: np.ndarray, z: float) -> np.ndarray:
    """Floor position (at height z) under a point (x, y) of the reduced window."""
    return ob.cal.to_floor(((np.asarray(ij, float) + 0.5) * ob.s - 0.5 + (ob.x0, ob.y0))[None], z)[0, :2]


def _centroid(w: np.ndarray) -> np.ndarray:
    ii, jj = np.indices(w.shape)
    return np.array([(w * jj).sum(), (w * ii).sum()]) / w.sum()


def _fresh_starts(obs: list, prev: np.ndarray, sizes) -> list:
    """Starts for the fit that do not depend on the last step, from the highest camera: where the colour
    map puts each robot, and where two separate blobs lie (each given to the robot it is nearer to)."""
    ob = max(obs, key=lambda o: o.cal.center[2])
    out = []
    if ob.Q is not None:
        w = [np.clip(ob.Q, 0, None), np.clip(-ob.Q, 0, None)]
        if min(float(v.sum()) for v in w) > 4:
            P = [_on_floor(ob, _centroid(w[k]), sizes[k][2] / 2) for k in range(2)]
            out.append(np.r_[P[0], prev[2], P[1], prev[5]])
    n, _, st, cen = cv2.connectedComponentsWithStats((ob.M > 0.5).astype(np.uint8), connectivity=8)
    if n >= 3:
        big = np.argsort(st[1:, cv2.CC_STAT_AREA])[::-1][:2] + 1
        if st[big[1], cv2.CC_STAT_AREA] >= 0.25 * st[big[0], cv2.CC_STAT_AREA]:
            P = np.array([_on_floor(ob, c, 0.25 * (sizes[0][2] + sizes[1][2])) for c in cen[big]])
            was = np.stack([prev[0:2], prev[3:5]])
            if np.linalg.norm(P - was, axis=1).sum() > np.linalg.norm(P[::-1] - was, axis=1).sum():
                P = P[::-1]
            out.append(np.r_[P[0], prev[2], P[1], prev[5]])
    return [x for x in out if np.isfinite(x).all()]


def _support(obs: list, x: np.ndarray, sizes):
    """Share of each robot's silhouette that lies on foreground (0 if no view shows the box), how far
    the colour map sides with each robot over the foreground in its box (1 surely its own, -1 surely
    the other's, nan without a colour map), and the foreground neither box explains in the view with
    most of it."""
    on, area, col, lit, left = np.zeros(2), np.zeros(2), np.zeros(2), np.zeros(2), (0.0, None, None)
    for ob in obs:
        S = [_render(ob, x[3 * k:3 * k + 3], sizes[k]) for k in range(2)]
        for k in range(2):
            on[k] += float((S[k] * ob.M).sum())
            area[k] += float(S[k].sum())
            if ob.Q is not None:
                col[k] += (1 - 2 * k) * float((S[k] * (1 - S[1 - k]) * ob.Q).sum())
                lit[k] += float((S[k] * (1 - S[1 - k]) * ob.M).sum())
        un = ob.M * (1 - S[0]) * (1 - S[1])
        if un.sum() > left[0]:
            left = (float(un.sum()), un, ob)
    return on / np.maximum(area, 1.0), np.where(lit > 0, col / np.maximum(lit, 1e-9), np.nan), left[1], left[2]


def _groups(views: list, t_out) -> list:
    """Frames fitted together: lists of (view, frame). Without t_out every frame is used once: the
    earliest unused frame opens a group and takes each other view's next frame, if that lies within
    TOL_S of the middle of the group (so a group spans less than one 60 fps frame).
    With t_out, each requested time takes every view's nearest frame within TOL_S."""
    out = []
    if t_out is not None:
        for t in np.atleast_1d(t_out):
            g = [(v, int(np.argmin(np.abs(vw.t - t)))) for v, vw in enumerate(views) if len(vw.t)]
            g = [(v, i) for v, i in g if abs(views[v].t[i] - t) <= TOL_S]
            if g:
                out.append(g)
        return out
    free = [np.ones(len(vw.t), bool) for vw in views]
    while any(f.any() for f in free):
        t, v0, i0 = min((vw.t[i], v, i) for v, vw in enumerate(views) for i in np.nonzero(free[v])[0][:1])
        g = [(v0, int(i0))]
        for v, vw in enumerate(views):
            if v != v0 and free[v].any():
                i = int(np.nonzero(free[v])[0][0])
                if vw.t[i] - t < 2 * TOL_S - 1e-3:
                    g.append((v, i))
        mid = np.mean([views[v].t[i] for v, i in g])
        g = [(v, i) for v, i in g if (v, i) == g[0] or abs(views[v].t[i] - mid) <= TOL_S]
        for v, i in g:
            free[v][i] = False
        out.append(g)
    return out


def _fit_group(views, group, starts: list, sizes, size_cov=None):
    """Fit one group from the best of the given starts. In the final pass (size_cov given) the
    runner-up start is fitted too: two different answers that explain the masks about equally well
    mean the group is ambiguous. Then the covariance, and what shifts all times alike."""
    obs = [o for o in (_observe(views[v], i, [s.reshape(2, 3) for s in starts], sizes) for v, i in group)
           if o is not None and o.M.sum() > 0]
    if not obs:
        return None
    cache: dict = {}
    fun = lambda x: _residuals(obs, x, sizes, cache)
    starts = starts + _fresh_starts(obs, starts[0], sizes)
    order = np.argsort([float((lambda r: r @ r)(fun(s))) for s in starts])
    h, mpp = _steps(obs, starts[order[0]], sizes)
    x, r = _lm(fun, starts[order[0]], h)
    # a box standing on bare floor while foreground lies unexplained has lost its robot: move it there
    for k in range(2):
        seen, _, left, ob = _support(obs, x, sizes)
        if seen[k] < 0.35 and left is not None and left.sum() > 0.3 * ob.M.sum() * min(1.0, sizes[k][0] * sizes[k][1] / (sizes[1 - k][0] * sizes[1 - k][1])) / 2:
            x2 = x.copy()
            x2[3 * k:3 * k + 2] = _on_floor(ob, _centroid(left), sizes[k][2] / 2)
            if np.isfinite(x2).all():
                x2, r2 = _lm(fun, x2, h)
                if r2 @ r2 < r @ r:
                    x, r = x2, r2
    ts = np.array([o.t for o in obs])
    # two boxes standing half inside each other explain one robot's blob twice (or one robot is on top
    # of the other, which a box on the floor cannot describe)
    apart = np.linalg.norm(x[0:2] - x[3:5]) > 0.45 * (min(sizes[0][:2]) + min(sizes[1][:2]))
    fit = dict(x=x, obs=obs, t=float(ts.mean()), ok=bool(apart))
    if size_cov is None:
        return fit
    for k in order[1:]:
        if np.abs(starts[k] - starts[order[0]])[[0, 1, 3, 4]].max() > 0.03:
            x2, r2 = _lm(fun, starts[k], h)
            if np.abs(x2 - x)[[0, 1, 3, 4]].max() > 0.03 and r2 @ r2 < 1.15 * (r @ r):
                fit["ok"] = False
            if r2 @ r2 < r @ r:
                x, r = x2, r2
            break
    J = _jac(fun, x, h)
    cov, Hi = _sandwich(J, r, _cells(obs), 1 / np.array([1.0, 1.0, np.pi] * 2) ** 2)
    # the sandwich is blind to a pose no pixel depends on (a box outside every window): there the plain
    # s^2 (J'J)^-1, negligible otherwise, is what says so
    cov += Hi * float(r @ r) / len(r)
    n = np.cumsum([0] + [o.M.size * (2 if o.Q is not None else 1) for o in obs])
    per_view = [J[a:b].T @ J[a:b] for a, b in zip(n[:-1], n[1:])]
    # the group's time: frame times weighted by what each view tells about position, and how far each
    # pose is carried off per metre a second of speed by the views that lead or lag that time
    w = np.array([np.trace(P[np.ix_([0, 1, 3, 4], [0, 1, 3, 4])]) for P in per_view]) + 1e-12
    t = float(w @ ts / w.sum())
    lag = sum(Hi @ P * (tv - t) for P, tv in zip(per_view, ts))
    # shared by all times: where a mask's edge lies is only good to a fraction of a pixel (blur, the
    # threshold, a box that is not quite the robot), the box sizes are a little off, and so is each
    # camera's calibration
    edge = EDGE_PX * min(m / o.s for m, o in zip(mpp, obs))
    sys = np.diag([edge, edge, 0.0] * 2) ** 2
    Js = _jac(lambda ls: _residuals(obs, x, np.exp(ls).reshape(2, 3), cache), np.log(sizes).ravel(), np.full(6, 0.03))
    D = Hi @ J.T @ Js
    sys += D @ size_cov @ D.T
    cal = np.zeros((6, 6))
    for ob, P in zip(obs, per_view):
        A, R = _calibration_shift(ob, x, sizes)
        cal += Hi @ P @ A @ R @ A.T @ P.T @ Hi.T
    area = sum(float(o.M.sum()) for o in obs)
    fit.update(x=x, t=t, lag=lag, cov=cov, sys=sys, cal=cal, seen=_support(obs, x, sizes)[0], colour=_support(obs, x, sizes)[1], miss=float(r @ r) / max(area, 1.0))
    return fit


def _refine_sizes(fits: list, sizes: np.ndarray, rounds: int = 2):
    """Box sizes from the frames where the robots stand farthest apart, poses and sizes in turn, and
    the covariance of the log sizes. The prior sizes pull weakly, so a size the views cannot see
    (height from straight above, length along the line of sight) stays put and stays uncertain."""
    prior = np.eye(6) * SIZE_SD ** 2
    use = sorted((f for f in fits if f is not None), key=lambda f: -np.linalg.norm(f["x"][0:2] - f["x"][3:5]))
    use = use[:: max(1, len(use) // 12)][:6]
    if not use:
        return sizes, prior
    s0 = np.log(sizes).ravel()
    area = sum(float(o.M.sum()) for f in use for o in f["obs"])
    caches = [dict() for _ in use]
    data = lambda ls: np.concatenate([_residuals(f["obs"], f["x"], np.exp(ls).reshape(2, 3), c) for f, c in zip(use, caches)])
    for _ in range(rounds):
        ls, _ = _lm(lambda ls: np.r_[data(ls), 0.1 * np.sqrt(area) * (ls - s0) / SIZE_SD], np.log(sizes).ravel(),
                    np.full(6, 0.03), 6)
        sizes = np.exp(np.clip(ls, s0 - 2 * SIZE_SD, s0 + 2 * SIZE_SD)).reshape(2, 3)
        for f, c in zip(use, caches):
            c.clear()
            f["x"], _ = _lm(lambda x: _residuals(f["obs"], x, sizes, c), f["x"], _steps(f["obs"], f["x"], sizes)[0], 6)
    # what the masks say about the sizes once the poses are free to move with them (a taller box
    # standing a little nearer looks the same to one camera), combined with the prior: a size the views
    # do not show keeps the prior's spread, and none is better than the mask edges allow
    ls = np.log(sizes).ravel()
    J, cells, edge = [], [], np.inf
    for f, c in zip(use, caches):
        h, mpp = _steps(f["obs"], f["x"], sizes)
        Js = _jac(lambda l: _residuals(f["obs"], f["x"], np.exp(l).reshape(2, 3), c), ls, np.full(6, 0.03))
        Jx = _jac(lambda x: _residuals(f["obs"], x, sizes, c), f["x"], h)
        J.append(Js - Jx @ np.linalg.lstsq(Jx, Js, rcond=None)[0])
        cells.append(_cells(f["obs"]) + (cells[-1].max() + 1 if cells else 0))
        edge = min(edge, EDGE_PX * min(m / o.s for m, o in zip(mpp, f["obs"])))
    cov, _ = _sandwich(np.concatenate(J), data(ls), np.concatenate(cells), np.full(6, 1e-4))
    cov = np.linalg.inv(np.linalg.inv(cov + np.diag((edge / sizes.ravel()) ** 2)) + np.linalg.inv(prior))
    return sizes, cov


def _sweep(views, groups, start_at: int, starts0: list, sizes, size_cov=None, seed: list | None = None) -> list:
    """Fit every group, working outwards from one of them. Each fit starts from its neighbour's answer
    (and from that answer carried on by the last step, whichever fits the masks better)."""
    fits: list = [None] * len(groups)
    for order in (range(start_at, len(groups)), range(start_at - 1, -1, -1)):
        prev = [fits[start_at]["x"]] if order.start != start_at and fits[start_at] else []
        for g in order:
            if seed is not None and seed[g] is not None:
                starts = [seed[g]["x"]] + prev[:1]
            elif not prev:
                starts = starts0
            else:
                starts = prev[:1] + ([2 * prev[0] - prev[1]] if len(prev) > 1 else [])
            fits[g] = _fit_group(views, groups[g], list(starts), sizes, size_cov)
            if fits[g] is not None:
                prev = [fits[g]["x"]] + prev[:1]
    return fits


def _result(fits: list, sizes: np.ndarray) -> dict:
    get = lambda key, shape: np.array([f[key] for f in fits]).reshape((len(fits),) + shape)
    t, X, cov, sys, miss = get("t", ()), get("x", (6,)), get("cov", (6, 6)), get("sys", (6, 6)), get("miss", ())
    cal, seen, colour = get("cal", (6, 6)), get("seen", (2,)), get("colour", (2,))
    # rough speeds, only to size the time-skew term of the covariance: the faster of the two one-sided
    # differences, so that a step next to the impact is not averaged away
    V = np.zeros_like(X)
    if len(t) > 1:
        d = np.diff(X, axis=0)
        d[:, [2, 5]] = (d[:, [2, 5]] + np.pi / 2) % np.pi - np.pi / 2
        d /= np.maximum(np.diff(t), 1e-3)[:, None]
        V = np.where(np.abs(np.r_[d[:1], d]) > np.abs(np.r_[d, d[-1:]]), np.r_[d[:1], d], np.r_[d, d[-1:]])
    b = np.einsum("nij,nj->ni", get("lag", (6, 6)), V)
    cov = cov + b[:, :, None] * b[:, None, :]
    # a fit far worse than this window's usual does not explain its masks
    good = get("ok", ()).astype(bool) & (miss < max(0.15, 3 * float(np.median(miss)) if len(miss) else 0))
    out = dict(t=t, n_views=np.array([len(f["obs"]) for f in fits], int), sizes=sizes, miss=miss, robots=[])
    for k in range(2):
        i = slice(3 * k, 3 * k + 2)
        sd = np.sqrt(np.linalg.eigvalsh(cov[:, i, i] + sys[:, i, i])[:, -1])
        out["robots"].append(dict(xy=X[:, i], xy_cov=cov[:, i, i], xy_sys=sys[:, i, i], xy_cal=cal[:, i, i],
                                  yaw=np.unwrap(2 * X[:, 3 * k + 2]) / 2,      # a box's heading is known up to half a turn
                                  yaw_sd=np.sqrt(cov[:, 3 * k + 2, 3 * k + 2]), ok=good & (sd < OK_SD) & (seen[:, k] > 0.5) & ~(colour[:, k] < 0.05)))
    return out


def resolve_contact(views: list, robots: tuple, t_out: np.ndarray | None = None,
                    refine_sizes: bool = True) -> dict:
    """Both robots' floor positions and headings at each observation time through a contact.

    views: one ViewWindow per camera (1 to 6). robots: the two RobotPrior; robot 0 is the one the
    colour maps count as positive. t_out: fit at these times instead of at every frame time.

    Returns {"t": (n,) times, "n_views": (n,) views used, "sizes": (2, 3) box sizes used, "miss": (n,)
    squared misfit per foreground pixel, "robots": [per robot dict(xy (n, 2), xy_cov (n, 2, 2),
    xy_sys (n, 2, 2), xy_cal (n, 2, 2), yaw (n,), yaw_sd (n,), ok (n,))]}.
    xy_cov is the error of each time on its own: the estimates at different times share nothing but
    their starting guess, so a velocity can be fitted through them on each side of an impact, weighted
    by xy_cov. xy_sys (box size, mask edges) and xy_cal (the cameras' calibration covariance) shift
    all times of the window much alike: they hardly touch a velocity change, but belong in the error
    of a position. hits.fit_hit draws calibrations itself, so xy_cal is kept apart.
    yaw is the box's long axis, known up to half a turn (a quarter turn for a near-square robot).
    ok is false where two different answers explain the masks about equally well, where the fit does
    not explain them, where less than half of the box lies on foreground (a robot in the air, out of
    the ROI or hidden), where the colour map does not side with the robot over its box, where the two boxes stand inside each other, or where the position (xy_cov +
    xy_sys) is worse than OK_SD; xy is still given there."""
    sizes = np.array([[r.L, r.W, r.h] for r in robots], float)
    groups = _groups(views, t_out)
    if not groups:
        return _result([], sizes)
    tg = np.array([np.mean([views[v].t[i] for v, i in g]) for g in groups])
    xy0 = np.r_[robots[0].xy0, robots[1].xy0].astype(float)
    yaws = [[r.yaw0] if r.yaw0 is not None else list(np.arange(4) * np.pi / 4) for r in robots]
    starts0 = [np.r_[xy0[0:2], a, xy0[2:4], b] for a in yaws[0] for b in yaws[1]]
    # start where the robots are known to be: at the stated time, or in the group whose masks best fit
    # the boxes standing at xy0
    t0 = [r.t0 for r in robots if r.t0 is not None]
    if t0:
        a = int(np.argmin(np.abs(tg - t0[0])))
    else:
        cost = np.full(len(groups), np.inf)
        for g, grp in enumerate(groups):
            obs = [o for o in (_observe(views[v], i, [starts0[0].reshape(2, 3)], sizes) for v, i in grp) if o is not None]
            if obs:
                cost[g] = min(float((lambda r: r @ r)(_residuals(obs, s, sizes, {}))) for s in starts0) \
                    / max(1.0, sum(o.M.size for o in obs))
        a = int(np.argmin(cost))
    fits = _sweep(views, groups, a, starts0, sizes)
    sizes, size_cov = _refine_sizes(fits, sizes) if refine_sizes else (sizes, np.eye(6) * SIZE_SD ** 2)
    fits = _sweep(views, groups, a, starts0, sizes, size_cov, seed=fits)

    return _result([f for f in fits if f is not None], sizes)
