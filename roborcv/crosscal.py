"""Cross-camera checks and refinement against an anchor camera, using the robots themselves.

Cameras that see the floor at a grazing angle (or only part of it) calibrate poorly from floor
edges alone. During a fight, though, the anchor camera provides thousands of robot floor positions;
matching them to another camera's detections at the same instants pins that camera's pose far
better than a few edge clicks. The same matches give an agreement score used to gate cameras out
of physics and identity voting when they disagree.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from .camera import Calibration, backproject, project
from .track import TrackResult


def _clean(tr: TrackResult, i: int) -> bool:
    return bool((~tr.missing[i] & ~tr.merged[i] & np.isfinite(tr.uv[i]).all(1)).all())


def matched_points(anchor: TrackResult, cal_a: Calibration, other: TrackResult, z: float,
                   max_dt: float = 0.009, stride: int = 2):
    """(uv in other, floor xy from anchor) pairs at matching instants, labels matched by proximity."""
    uv, xy = [], []
    for i in range(0, len(anchor.t), stride):
        if not _clean(anchor, i):
            continue
        j = int(np.argmin(np.abs(other.t - anchor.t[i])))
        if abs(other.t[j] - anchor.t[i]) > max_dt or not _clean(other, j):
            continue
        pa = backproject(cal_a.theta, anchor.uv[i], z, cal_a.cx, cal_a.cy)[:, :2]
        if np.linalg.norm(pa[0] - pa[1]) < 0.5:      # too close to tell which is which
            continue
        uv.append(other.uv[j])
        xy.append(pa)
    if not uv:
        return np.zeros((0, 2, 2)), np.zeros((0, 2, 2))
    return np.array(uv), np.array(xy)


def agreement(anchor: TrackResult, cal_a: Calibration, other: TrackResult, cal_o: Calibration,
              z: float) -> dict:
    """How well another camera's robot positions agree with the anchor's (labels matched by proximity)."""
    uv, xy = matched_points(anchor, cal_a, other, z)
    if len(uv) < 20:
        return dict(n=len(uv), median_m=np.nan, p90_m=np.nan)
    d = []
    for k in range(len(uv)):
        pb = backproject(cal_o.theta, uv[k], z, cal_o.cx, cal_o.cy)[:, :2]
        d.append(min(np.linalg.norm(pb - xy[k], axis=1).sum(), np.linalg.norm(pb[::-1] - xy[k], axis=1).sum()) / 2)
    d = np.array(d)
    return dict(n=len(d), median_m=float(np.median(d)), p90_m=float(np.percentile(d, 90)))


def refine_against_anchor(anchor: TrackResult, cal_a: Calibration, other: TrackResult, cal_o: Calibration,
                          z: float, fit_intrinsics: bool = False) -> tuple[Calibration, dict]:
    """Re-fit another camera's pose (and optionally focal length and distortion) so it reproduces the
    anchor's robot positions. Robust loss rejects mismatched detections. The anchor's own calibration
    uncertainty is not reduced by this: the refined camera inherits it through the shared floor frame."""
    uv, xy = matched_points(anchor, cal_a, other, z)
    info = dict(n_pairs=int(len(uv)))
    if len(uv) < 40:
        info["reason"] = "too few simultaneous clean detections"
        return cal_o, info
    # proximity labelling in the other camera, using its current calibration
    pairs_uv, pairs_X = [], []
    for k in range(len(uv)):
        pb = backproject(cal_o.theta, uv[k], z, cal_o.cx, cal_o.cy)[:, :2]
        swap = np.linalg.norm(pb[::-1] - xy[k], axis=1).sum() < np.linalg.norm(pb - xy[k], axis=1).sum()
        u = uv[k][::-1] if swap else uv[k]
        for s in range(2):
            pairs_uv.append(u[s])
            pairs_X.append([xy[k][s][0], xy[k][s][1], z])
    U = np.array(pairs_uv)
    X = np.array(pairs_X)
    free = [0, 1, 2, 3, 4, 5, 6, 7, 8] if fit_intrinsics else [3, 4, 5, 6, 7, 8]
    th0 = cal_o.theta.copy()

    def resid(p):
        th = th0.copy()
        th[free] = p
        return (project(th, X, cal_o.cx, cal_o.cy) - U).ravel()

    sol = least_squares(resid, th0[free], loss="soft_l1", f_scale=3.0, x_scale="jac", max_nfev=200)
    th = th0.copy()
    th[free] = sol.x
    r = sol.fun.reshape(-1, 2)
    rn = np.linalg.norm(r, axis=1)
    inl = rn < 3 * np.median(rn) + 1e-9
    sigma = float(np.sqrt(np.mean(rn[inl] ** 2) / 2))
    J = sol.jac[np.repeat(inl, 2)]
    cov = cal_o.cov.copy()
    cfree = np.linalg.pinv(J.T @ J) * sigma ** 2
    for a, ia in enumerate(free):
        for b, ib in enumerate(free):
            cov[ia, ib] = cfree[a, b]
    new = Calibration(cal_o.camera, cal_o.cage, cal_o.width, cal_o.height, th, cov, cal_o.floor_m, sigma,
                      int(inl.sum()), cal_o.reference_frame, cal_o.created,
                      (cal_o.notes + " | refined against anchor robot tracks").strip(" |"))
    info.update(inlier_frac=float(inl.mean()), rms_px=sigma, center=new.center.tolist())
    return new, info
