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
from scipy.ndimage import uniform_filter1d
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
    lens = cal_o.theta[:3]                           # focal length and distortion, kept
    how = dict(loss="soft_l1", f_scale=3.0 * scale, x_scale="jac")

    def resid(th):
        return (project(th, X3, cal_o.cx, cal_o.cy) - U).ravel()

    sol = least_squares(lambda p: resid(np.r_[lens, p]), cal_o.theta[3:], max_nfev=200, **how)
    th = np.r_[lens, sol.x]
    r = np.linalg.norm(sol.fun.reshape(-1, 2), axis=1)
    inl = r < thr
    sigma = float(np.sqrt(np.mean(r[inl] ** 2) / 2)) if inl.any() else float("nan")
    cov = cal_o.cov.copy()
    J = least_squares(resid, th, max_nfev=1, **how).jac[np.repeat(inl, 2)]      # all nine parameters, at the answer
    if np.isfinite(sigma) and len(J) > 12:
        # the lens is as uncertain as before, and with another lens the pose would have come out elsewhere:
        # G is how far it moves to keep the points in place
        Hi = np.linalg.pinv(J[:, 3:].T @ J[:, 3:])
        G = -Hi @ J[:, 3:].T @ J[:, :3]
        S = cov[:3, :3]
        cov = np.block([[S, S @ G.T], [G @ S, Hi * sigma ** 2 + G @ S @ G.T]])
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


# ---------------------------------------------------------------- symmetric consensus over cameras

def floor_with_sigma(tr: TrackResult, cal: Calibration, z: float, px_sd_640: float = 2.0,
                     dz_m: float = 0.04, body_m: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Each detection's floor position (F, 2, 2) and a 1-sigma position error (F, 2) in metres: pixel
    noise through the local scale, the robot's unknown centroid height (which slides the floor point
    along the viewing ray: far worse for low, grazing views), and the part of the robot each camera
    happens to see."""
    from .hits import _metres_per_px
    ok = ~tr.missing & np.isfinite(tr.uv).all(2)
    X = np.full(tr.uv.shape[:2] + (2,), np.nan)
    S = np.full(tr.uv.shape[:2], np.nan)
    C = cal.center
    for s in range(2):
        m = ok[:, s]
        if not m.any():
            continue
        P = backproject(cal.theta, tr.uv[m, s], z, cal.cx, cal.cy)[:, :2]
        mpp = _metres_per_px(cal, tr.uv[m, s], z)
        dh = np.linalg.norm(P - C[:2], axis=1)
        H = max(C[2] - z, 0.05)
        px = px_sd_640 * tr.width / 640.0
        X[m, s] = P
        S[m, s] = np.sqrt((px * mpp) ** 2 + (dz_m * dh / H) ** 2 + body_m ** 2)
    return X, S


def _at_times(t_src: np.ndarray, X: np.ndarray, S: np.ndarray, t: np.ndarray, max_gap_s: float = 0.04):
    """Positions and sigmas of another camera at times t, linearly interpolated (nan across gaps)."""
    i = np.clip(np.searchsorted(t_src, t), 1, len(t_src) - 1)
    t0, t1 = t_src[i - 1], t_src[i]
    w = np.clip((t - t0) / np.maximum(t1 - t0, 1e-9), 0.0, 1.0)
    Xo = X[i - 1] * (1 - w)[:, None, None] + X[i] * w[:, None, None]
    So = np.maximum(S[i - 1], S[i])
    bad = (t1 - t0 > max_gap_s) | (t < t_src[0]) | (t > t_src[-1])
    Xo[bad] = np.nan
    So[bad] = np.nan
    return Xo, So


CONFIRMED, UNCHECKED, DISPUTED = 1, 0, -1


def consensus(tracks: dict, calibs: dict, z: float, k_sigma: float = 3.0, floor_m: float = 0.15) -> dict:
    """For every camera's detections: confirmed (another camera sees a robot there), disputed (other
    cameras saw both robots at that moment and none there) or unchecked. Every camera is checked the
    same way; none is taken as truth. Returns {camera: (F, 2) int8 status}."""
    fl = {c: floor_with_sigma(tracks[c], calibs[c], z) for c in tracks}
    out = {}
    for c, tr in tracks.items():
        Xc, Sc = fl[c]
        clean = ~tr.missing & np.isfinite(Xc).all(2)
        conf = np.zeros(clean.shape, bool)
        disp = np.zeros(clean.shape, bool)
        for d, tr_d in tracks.items():
            if d == c:
                continue
            Xd, Sd = _at_times(tr_d.t, *fl[d], tr.t)
            both = np.isfinite(Xd).all((1, 2))
            for k in range(2):
                dist = np.linalg.norm(Xc[:, k, None, :] - Xd, axis=2)          # (F, 2 slots of d)
                tol = np.maximum(k_sigma * np.sqrt(Sc[:, k, None] ** 2 + Sd ** 2), floor_m)
                hit = (dist < tol) & np.isfinite(dist)
                conf[:, k] |= clean[:, k] & hit.any(1)
                disp[:, k] |= clean[:, k] & both & ~hit.any(1)
        st = np.zeros(clean.shape, np.int8)
        st[disp] = DISPUTED
        st[conf] = CONFIRMED                     # any confirming camera outweighs disputes
        out[c] = st
    return out


def keep_mask(tr: TrackResult, status: np.ndarray, reach_s: float = 0.5) -> np.ndarray:
    """(F, 2) detections to keep: confirmed ones, plus unchecked ones bracketed on both sides (within
    reach_s) by confirmed ones of the same robot. Disputed detections are dropped."""
    keep = status == CONFIRMED
    t = tr.t
    for s in range(2):
        cf = np.flatnonzero(status[:, s] == CONFIRMED)
        un = np.flatnonzero(status[:, s] == UNCHECKED)
        if not len(cf) or not len(un):
            continue
        j = np.searchsorted(cf, un)
        ok = (j > 0) & (j < len(cf))
        jj = np.clip(j, 1, len(cf) - 1)
        ok &= (t[un] - t[cf[jj - 1]] <= reach_s) & (t[cf[jj]] - t[un] <= reach_s)
        keep[un[ok], s] = True
    return keep


MAX_LAG_S = 4.0       # camera videos of one fight run up to 3.6 s apart (3 lb Cage 2, NE against Overhead)


def video_lag(ref: TrackResult, other: TrackResult, max_lag_s: float = MAX_LAG_S, fps: float = 60.0) -> tuple[float, float]:
    """How many seconds later than `ref` the `other` camera's video shows the same moment, from the share
    of the floor that changes in each frame (both cameras see the robots move and the arena lights
    switch). Camera videos of one fight can be offset by seconds, and neither the audio nor
    the file times say by how much. Changes slower than half a second are filtered out first: the
    lights flash in a rhythm, and on their own they line up at every flash. Returns (lag, how many
    times the best match beats the best match more than 0.1 s away); lag is nan if none stands out or
    the best is at the end of the search (the real one may lie beyond it)."""
    if ref.motion is None or other.motion is None:
        return float("nan"), 0.0
    t0, t1 = max(ref.t[0], other.t[0]) + 2.5, min(ref.t[-1], other.t[-1]) - 2.5
    if t1 - t0 < 15.0:
        return float("nan"), 0.0
    grid = np.arange(t0, t1, 1.0 / fps)
    n = int(max_lag_s * fps)

    def norm(tr):
        m = np.interp(grid, tr.t, np.nan_to_num(tr.motion, nan=float(np.nanmedian(tr.motion))))
        m = np.clip(m, None, np.percentile(m, 99.5))
        m = m - uniform_filter1d(m, int(0.5 * fps))
        return (m - m.mean()) / (m.std() + 1e-12)

    a, b = norm(ref), norm(other)
    c = np.array([np.mean(a[max(0, k):len(a) + min(0, k)] * b[max(0, -k):len(b) - max(0, k)])
                  for k in range(-n, n + 1)])
    k = int(np.argmax(c))
    ratio = float(c[k] / max(float(c[np.abs(np.arange(-n, n + 1) - (k - n)) > 0.1 * fps].max()), 1e-9))
    if c[k] < 4.0 / np.sqrt(len(a)) or ratio < 1.5 or k in (0, len(c) - 1):
        return float("nan"), ratio
    den = c[k - 1] - 2 * c[k] + c[k + 1]
    sub = 0.5 * (c[k - 1] - c[k + 1]) / den if den < 0 else 0.0
    # c at shift k-n compares a(t + (k-n)/fps) with b(t): a positive shift means `other` runs ahead
    return -(k - n + sub) / fps, ratio


def window_lag(t_a: np.ndarray, P_a: np.ndarray, ok_a: np.ndarray, t_b: np.ndarray, P_b: np.ndarray,
               ok_b: np.ndarray, max_lag_s: float = 0.1, step_s: float = 0.002, min_frames: int = 20,
               max_sd_s: float = 0.012, far_s: float = 0.025, min_chi2: float = 25.0) -> tuple[float, float] | None:
    """How far to move camera b's hit-window times to put them on camera a's clock, from both robots'
    floor positions in the two windows (P (n, 2, 2), ok (n, 2) the clean frames).

    The whole-fight sync (sync_offsets) is measured on the 720p proxies, whose frame times wander from
    the originals' by up to 40 ms through a fight (Larg v Supernova). The 4K windows are cut from the
    originals, so two cameras' windows of one hit can be a frame or two apart, and a frame still in
    contact then falls into the other camera's after-hit segment. A robot changing speed at the hit shows
    the offset: b's positions are compared with a's at the same moment for every trial lag, each robot's
    constant offset between the two cameras (calibration) taken out. Returns (lag, its sd) or None when
    the lag is not clear: too few frames, a best lag at the edge of the search, or an sd over max_sd_s."""
    lags = np.arange(-max_lag_s, max_lag_s + step_s / 2, step_s)
    use, A, K = [], [], []
    for s in range(2):
        ia = np.flatnonzero(ok_a[:, s] & np.isfinite(P_a[:, s]).all(1))
        ib = np.flatnonzero(ok_b[:, s] & np.isfinite(P_b[:, s]).all(1))
        if len(ia) < 2 or not len(ib):
            use.append(np.zeros(0, int)), A.append(np.zeros((len(lags), 0, 2))), K.append(np.zeros((len(lags), 0)))
            continue
        ta = t_a[ia]
        tq = t_b[ib][None, :] + lags[:, None]
        j = np.clip(np.searchsorted(ta, tq), 1, len(ta) - 1)
        w = np.clip((tq - ta[j - 1]) / np.maximum(ta[j] - ta[j - 1], 1e-9), 0.0, 1.0)
        X = P_a[ia, s][j - 1] * (1 - w[..., None]) + P_a[ia, s][j] * w[..., None]
        # never across a hole in a's frames (a contact): only frames that every trial lag can place
        ok = ((ta[j] - ta[j - 1] <= 0.04) & (tq >= ta[0]) & (tq <= ta[-1])).all(0)
        # a point interpolated between two of a's frames is less noisy than either: without this weight the
        # best lag is the one that puts b's frames between a's
        k = 2.0 / (1.0 + w ** 2 + (1 - w) ** 2)
        use.append(ib[ok]), A.append(X[:, ok]), K.append(k[:, ok])
    n = sum(len(u) for u in use)
    if n < min_frames:
        return None
    cost = np.zeros(len(lags))
    for s in range(2):
        if not len(use[s]):
            continue
        r = P_b[use[s], s][None] - A[s]
        r = r - np.median(r, axis=1, keepdims=True)
        # a wrong position (a swap, a stray blob) must not decide it: each frame counts at most 10 cm
        cost += np.minimum((r ** 2).sum(2) * K[s], 0.01).sum(1)
    k = int(np.argmin(cost))
    if k == 0 or k == len(lags) - 1:
        return None
    c0, c1, c2 = cost[k - 1:k + 2]
    curv = (c0 - 2 * c1 + c2) / step_s ** 2           # d2 cost / d lag2
    if curv <= 0:
        return None
    lag = float(lags[k] + 0.5 * (c0 - c2) / (c0 - 2 * c1 + c2) * step_s)
    # each coordinate's scatter about the best match; no centroid is better than about 5 mm
    var = max(c1 / max(2 * n - 2, 1), 0.005 ** 2)
    # positions err together over neighbouring frames (correlation about 0.5): twice the plain sd
    sd = 2.0 * float(np.sqrt(2 * var / curv))
    # the noise alone ripples the cost (robots driving straight say nothing about the lag, yet their cost
    # has dips a few ms wide): the best lag must also beat every lag a frame and a half away, clearly
    far = np.abs(lags - lags[k]) >= far_s
    if (cost[far].min() - c1) / var < min_chi2:
        return None
    return (lag, sd) if sd <= max_sd_s else None


def track_lag(ref: TrackResult, other: TrackResult, z: float, max_lag_s: float = MAX_LAG_S,
              fps: float = 60.0) -> tuple[float, float]:
    """The same lag as video_lag, from where the two cameras put the robots on the floor: a second off,
    they place a driving robot a metre apart. For cameras whose floor motion does not line up. Returns
    (lag, how many times worse the best lag a quarter second away fits); nan if no lag fits clearly
    (robots that hardly moved, or too few frames with both robots in both cameras) or the best is at the
    end of the search."""
    cal_r = getattr(ref, "meta", {}).get("calib")
    cal_o = getattr(other, "meta", {}).get("calib")
    if cal_r is None or cal_o is None or getattr(ref, "uv", None) is None or getattr(other, "uv", None) is None:
        return float("nan"), 0.0

    def floor(T, cal):
        X = np.full(T.uv.shape, np.nan)
        for s in range(2):
            ok = _clean(T)[:, s]
            if ok.any():
                X[ok, s] = backproject(cal.theta, T.uv[ok, s], z, cal.cx, cal.cy)[:, :2]
        return X

    XA, XB = floor(ref, cal_r), floor(other, cal_o)
    lags = np.arange(-int(max_lag_s * fps), int(max_lag_s * fps) + 1) / fps
    d = np.full(len(lags), np.nan)
    for k, L in enumerate(lags):
        tq = ref.t + L
        i = np.clip(np.searchsorted(other.t, tq), 1, len(other.t) - 1)
        i = np.where(np.abs(other.t[i - 1] - tq) < np.abs(other.t[i] - tq), i - 1, i)
        Y = np.where((np.abs(other.t[i] - tq) < 0.6 / fps)[:, None, None], XB[i], np.nan)
        e = np.fmin(np.linalg.norm(XA - Y, axis=2).mean(1), np.linalg.norm(XA - Y[:, ::-1], axis=2).mean(1))
        if np.isfinite(e).sum() >= 5 * fps:          # labels may still differ between cameras: either way round
            d[k] = np.nanmedian(e)
    if not np.isfinite(d).any():
        return float("nan"), 0.0
    k = int(np.nanargmin(d))
    far = np.abs(lags - lags[k]) >= 0.25
    q = float(np.nanmin(d[far]) / max(d[k], 1e-6)) if np.isfinite(d[far]).any() else 0.0
    if d[k] > 0.25 or q < 1.5 or k in (0, len(d) - 1):
        return float("nan"), q
    sub = 0.0
    if np.isfinite(d[k - 1:k + 2]).all():
        den = d[k - 1] - 2 * d[k] + d[k + 1]
        sub = 0.5 * (d[k - 1] - d[k + 1]) / den if den > 0 else 0.0
    return float(lags[k] + sub / fps), q


def sync_offsets(tracks: dict[str, TrackResult], anchor: str, fps: float = 60.0,
                 z: float | None = None) -> tuple[dict[str, float], list[str]]:
    """Every camera's video lag against the anchor, solved from all camera pairs at once (least squares
    weighted by match strength). A pair more than two frames off the solution is dropped and the rest
    solved again, so one bad match cannot shift a camera, and a camera whose own match with the anchor
    is weak is tied in through the others. A pair whose floor motion does not line up is matched by
    the robots' paths instead (track_lag), given the robots' centroid height z. nan where no pair ties
    a camera to the anchor."""
    cams = [anchor] + [c for c in tracks if c != anchor]
    pairs, notes = [], []
    for i in range(len(cams)):
        for j in range(i + 1, len(cams)):
            lag, q = video_lag(tracks[cams[i]], tracks[cams[j]], fps=fps)
            if not np.isfinite(lag) and z is not None:
                lag, q = track_lag(tracks[cams[i]], tracks[cams[j]], z, fps=fps)
                if np.isfinite(lag):
                    notes.append(f"{cams[j]} vs {cams[i]}: floor motion does not line up; synced from the robots' "
                                 f"paths instead ({lag:+.2f} s)")
            if np.isfinite(lag):
                pairs.append((i, j, lag, q))
    x = np.full(len(cams), np.nan)
    for _ in range(2):
        tied, grew = {0}, True
        while grew:
            grew = False
            for i, j, *_ in pairs:
                if (i in tied) != (j in tied):
                    tied |= {i, j}
                    grew = True
        cols = sorted(tied - {0})
        x[:] = np.nan
        x[0] = 0.0
        use = [p for p in pairs if p[0] in tied]
        if cols and use:
            A = np.zeros((len(use), len(cams)))
            for r, (i, j, _, q) in enumerate(use):
                A[r, i], A[r, j] = -np.sqrt(q), np.sqrt(q)
            y = np.array([lag * np.sqrt(q) for _, _, lag, q in use])
            x[cols] = np.linalg.lstsq(A[:, cols], y, rcond=None)[0]
        bad = [p for p in use if abs(x[p[1]] - x[p[0]] - p[2]) > 2.0 / fps]
        if not bad:
            break
        notes += [f"{cams[i]} vs {cams[j]}: sync match {lag:+.2f} s disagrees with the other cameras, not used"
                  for i, j, lag, _ in bad]
        pairs = [p for p in pairs if p not in bad]
    return {c: float(x[k]) for k, c in enumerate(cams)}, notes
