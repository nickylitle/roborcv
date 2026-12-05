"""Check every camera against an anchor camera, using the robots themselves.

The anchor (the high camera) gives thousands of robot floor positions per fight. Projected into
another camera, they say where that camera should see each robot. Comparing in that camera's own
pixels (not floor metres, which exaggerate far-field error for low, grazing views) gives:
  * a refined pose for the other camera (a camera bump or a slightly wrong auto-calibration),
  * which of its detections are false targets (wall rails, the house bot, debris), to be dropped,
  * how its robot labels map onto the anchor's, so every camera uses the anchor's identities.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from .camera import Calibration, backproject, project
from .track import TrackResult


def _clean(tr: TrackResult) -> np.ndarray:
    return ~tr.missing & ~tr.merged & np.isfinite(tr.uv).all(2)


def anchor_floor_at(anchor: TrackResult, cal_a: Calibration, z: float, t: np.ndarray,
                    allow_merged: bool = False, max_gap_s: float = 0.04) -> np.ndarray:
    """The anchor's robot floor positions (F, 2, 2) at arbitrary times, linearly interpolated between
    anchor frames no more than max_gap_s apart; nan elsewhere. Merged-blob positions (split
    estimates, good to about a robot radius) are used only when allow_merged."""
    ok = (~anchor.missing & np.isfinite(anchor.uv).all(2)) if allow_merged else _clean(anchor)
    X = np.full(anchor.uv.shape[:2] + (2,), np.nan)
    for s in range(2):
        X[ok[:, s], s] = backproject(cal_a.theta, anchor.uv[ok[:, s], s], z, cal_a.cx, cal_a.cy)[:, :2]
    i = np.clip(np.searchsorted(anchor.t, t), 1, len(anchor.t) - 1)
    t0, t1 = anchor.t[i - 1], anchor.t[i]
    w = np.clip((t - t0) / np.maximum(t1 - t0, 1e-9), 0.0, 1.0)[:, None, None]
    out = X[i - 1] * (1 - w) + X[i] * w
    out[(t1 - t0 > max_gap_s) | (t < anchor.t[0]) | (t > anchor.t[-1])] = np.nan
    return out


def _project(cal: Calibration, X2: np.ndarray, z: float) -> np.ndarray:
    """Floor positions (..., 2) at height z -> pixels (..., 2) in cal."""
    sh = X2.shape[:-1]
    X3 = np.concatenate([X2.reshape(-1, 2), np.full((X2.size // 2, 1), z)], axis=1)
    return project(cal.theta, X3, cal.cx, cal.cy).reshape(sh + (2,))


def _refine(cal_o: Calibration, U: np.ndarray, X2: np.ndarray, z: float, thr: float, scale: float) -> Calibration:
    """Pose-only refit of cal_o so the anchor points X2 (n, 2) land on the detections U (n, 2)."""
    X3 = np.c_[X2, np.full(len(X2), z)]
    free = [3, 4, 5, 6, 7, 8]
    th0 = cal_o.theta.copy()

    def resid(p):
        th = th0.copy()
        th[free] = p
        return (project(th, X3, cal_o.cx, cal_o.cy) - U).ravel()

    sol = least_squares(resid, th0[free], loss="soft_l1", f_scale=3.0 * scale, x_scale="jac", max_nfev=200)
    th = th0.copy()
    th[free] = sol.x
    r = np.linalg.norm(sol.fun.reshape(-1, 2), axis=1)
    inl = r < thr
    sigma = float(np.sqrt(np.mean(r[inl] ** 2) / 2)) if inl.any() else float("nan")
    cov = cal_o.cov.copy()
    J = sol.jac[np.repeat(inl, 2)]
    if np.isfinite(sigma) and len(J) > 12:
        cf = np.linalg.pinv(J.T @ J) * sigma ** 2
        for a, ia in enumerate(free):
            for b, ib in enumerate(free):
                cov[ia, ib] = cf[a, b]
    return Calibration(cal_o.camera, cal_o.cage, cal_o.width, cal_o.height, th, cov, cal_o.floor_m, sigma,
                       int(inl.sum()), cal_o.reference_frame, cal_o.created,
                       (cal_o.notes + " | refined against anchor robot tracks").strip(" |"))


def cross_check(anchor: TrackResult, cal_a: Calibration, other: TrackResult, cal_o: Calibration, z: float,
                inlier_px: float = 12.0, refine: bool = True, min_sep_m: float = 0.5) -> tuple:
    """Compare another camera's robot detections with the anchor's positions projected into it.

    Returns (calibration, info, outliers, checked, swapped, paired):
      calibration  refined pose (or the input one if refining did not help)
      outliers     (F, 2) checked detections that match neither anchor robot: false targets
      checked      (F, 2) detections the anchor could check (it had positions for both robots)
      swapped      (F,) frames where this camera's labels are the anchor's swapped (on paired frames)
      paired       (F,) frames clean enough to say which robot is which (both cameras, robots apart)
    Inlier threshold: inlier_px at 640 px width, doubled when the anchor's robots were merged."""
    scale = other.width / 640.0
    thr = inlier_px * scale
    F = len(other.t)
    Xc = anchor_floor_at(anchor, cal_a, z, other.t)                       # clean anchor frames
    Xm = anchor_floor_at(anchor, cal_a, z, other.t, allow_merged=True)    # plus merged-blob estimates
    ok_o = _clean(other)
    sep = np.linalg.norm(Xc[:, 0] - Xc[:, 1], axis=1)
    paired = np.isfinite(Xc).all((1, 2)) & ok_o.all(1) & (sep > min_sep_m)
    has_a = np.isfinite(Xm).all((1, 2))
    checked = ok_o & has_a[:, None]
    loose = has_a & ~np.isfinite(Xc).all((1, 2))
    lim = np.where(loose, 2 * thr, thr)[:, None]
    info = dict(n=int(paired.sum()), checked=int(checked.sum()))
    if paired.sum() < 40:
        info["reason"] = "too few frames where both cameras see both robots apart"
        return cal_o, info, np.zeros((F, 2), bool), checked, np.zeros(F, bool), paired

    def errors(cal):
        pred = _project(cal, np.where(np.isfinite(Xm), Xm, 0.0), z)              # (F, anchor s, 2)
        e = np.linalg.norm(other.uv[:, :, None, :] - pred[:, None, :, :], axis=3)  # (F, other k, anchor s)
        e[~has_a] = np.nan
        best = np.nanmin(np.where(np.isfinite(e), e, np.inf), axis=2)
        swp = e[:, 0, 1] + e[:, 1, 0] < e[:, 0, 0] + e[:, 1, 1]
        return best, swp

    def cost(err):                                   # error capped at the threshold: false targets cannot dominate
        return float(np.minimum(err, lim)[checked].mean())

    e, swp = errors(cal_o)
    cal = cal_o
    if refine:
        sel = paired & (e < 2 * thr).all(1)
        if sel.sum() >= 30:
            Xs = np.where(swp[sel, None, None], Xc[sel][:, ::-1], Xc[sel])           # in this camera's label order
            cand = _refine(cal_o, other.uv[sel].reshape(-1, 2), Xs.reshape(-1, 2), z, thr, scale)
            e2, swp2 = errors(cand)
            if cost(e2) < cost(e):
                cal, e, swp = cand, e2, swp2
    inl = checked & (e < lim)
    outliers = checked & ~inl
    tight = paired[:, None] & inl
    info.update(inlier_frac=float(inl.sum() / max(checked.sum(), 1)),
                median_px_640=float(np.median(e[tight]) / scale) if tight.any() else float("nan"),
                swapped_frac=float(swp[paired].mean()), refined=cal is not cal_o, center=cal.center.round(2).tolist())
    return cal, info, outliers, checked, paired & swp, paired
