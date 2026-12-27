"""Find hits in the tracks, bound each contact, fix swapped labels."""
from __future__ import annotations

from typing import Sequence

import numpy as np

from ..camera import backproject
from .model import ViewTrack


# ---------------------------------------------------------------- cross-camera identity check

def harmonize_identities(views: Sequence[list[ViewTrack]], split_times: Sequence[float], z: float = 0.04,
                         margin_m: float = 0.05, keep: str | None = None) -> list[tuple[str, int]]:
    """Fix robot identity swaps that happen in some cameras but not others.

    views[slot][i] must be camera i for both slots. Time is cut into segments at split_times
    (contacts). In each segment every camera votes on whether its slot labels agree with each
    other camera's (positions compared on the floor). The swap pattern that minimises
    disagreement (ties: fewest swaps) is applied in place; when as many cameras would flip as stay, camera
    keep (the anchor) stays. Returns (camera, segment) swaps.
    """
    n = len(views[0])
    if n < 2:
        return []
    cams = [views[0][i].camera for i in range(n)]
    pos = []
    for i in range(n):
        v0, v1 = views[0][i], views[1][i]
        P0 = backproject(v0.calib.theta, v0.uv, z, v0.calib.cx, v0.calib.cy)[:, :2]
        P1 = backproject(v1.calib.theta, v1.uv, z, v1.calib.cx, v1.calib.cy)[:, :2]
        pos.append((v0.t, P0, P1, v0.good & v1.good))
    edges = [-np.inf] + sorted(split_times) + [np.inf]
    swaps = []
    for k in range(len(edges) - 1):
        a, b = edges[k], edges[k + 1]
        A = np.zeros((n, n))
        for i in range(n):
            ti, P0i, P1i, gi = pos[i]
            si = gi & (ti > a) & (ti < b)
            if si.sum() < 2:
                continue
            for j in range(n):
                if j == i:
                    continue
                tj, P0j, P1j, gj = pos[j]
                sj = gj & (tj > a) & (tj < b)
                if sj.sum() < 2:
                    continue
                Q0 = np.stack([np.interp(ti[si], tj[sj], P0j[sj, c]) for c in range(2)], 1)
                Q1 = np.stack([np.interp(ti[si], tj[sj], P1j[sj, c]) for c in range(2)], 1)
                d_same = np.linalg.norm(P0i[si] - Q0, axis=1) + np.linalg.norm(P1i[si] - Q1, axis=1)
                d_swap = np.linalg.norm(P0i[si] - Q1, axis=1) + np.linalg.norm(P1i[si] - Q0, axis=1)
                A[i, j] = np.sum(d_swap > d_same + margin_m) - np.sum(d_same > d_swap + margin_m)
        if not A.any():
            continue
        best, best_score = None, None
        for mask in range(1 << n):
            x = np.array([(mask >> i) & 1 for i in range(n)])
            agree = np.where(x[:, None] == x[None, :], 1.0, -1.0)
            score = float((A * agree).sum())
            key = (score, -x.sum())
            if best_score is None or key > best_score:
                best, best_score = x, key
        if best.sum() * 2 > n:            # keep the majority labelling, flip the minority
            best = 1 - best
        elif best.sum() * 2 == n and keep in cams and best[cams.index(keep)]:
            best = 1 - best               # no majority (two cameras disagreeing): the anchor's labels stand
        for i in np.nonzero(best)[0]:
            v0, v1 = views[0][i], views[1][i]
            seg = (v0.t > a) & (v0.t < b)
            for attr in ("uv", "good", "theta"):
                x0, x1 = getattr(v0, attr), getattr(v1, attr)
                if x0 is None or x1 is None:
                    continue
                tmp = x0[seg].copy()
                x0[seg] = x1[seg]
                x1[seg] = tmp
            swaps.append((cams[i], k))
    return swaps


# ---------------------------------------------------------------- coarse hit candidates

def hit_candidates(t: np.ndarray, xy: np.ndarray, good: np.ndarray, robot_radius_m: float,
                   dv_thresh: float = 1.0, win: float = 0.12, min_sep: float = 0.35,
                   contact_margin_m: float = 0.10) -> list[dict]:
    """Find likely hits from floor-plane tracks of both robots (one camera or fused).

    xy: (F, 2, 2) positions; good: (F, 2). A candidate needs the robots within contact range
    and a velocity change above dv_thresh (m/s) for at least one robot across the gap.
    """
    F = len(t)
    if F < 10:
        return []
    sep = np.linalg.norm(xy[:, 0] - xy[:, 1], axis=1)
    near = sep < (2 * robot_radius_m + contact_margin_m)
    cands = []
    for i in np.nonzero(near)[0]:
        ti = t[i]
        best = 0.0
        for s in range(2):
            pre = good[:, s] & (t < ti) & (t >= ti - win)
            post = good[:, s] & (t > ti) & (t <= ti + win)
            if pre.sum() < 3 or post.sum() < 3:
                continue
            vp = np.polyfit(t[pre] - ti, xy[pre, s], 1)[0]
            vq = np.polyfit(t[post] - ti, xy[post, s], 1)[0]
            best = max(best, float(np.linalg.norm(vq - vp)))
        if best >= dv_thresh:
            cands.append(dict(t=float(ti), dv=best, idx=int(i)))
    # non-maximum suppression in time
    cands.sort(key=lambda c: -c["dv"])
    kept: list[dict] = []
    for c in cands:
        if all(abs(c["t"] - k["t"]) >= min_sep for k in kept):
            kept.append(c)
    return sorted(kept, key=lambda c: c["t"])


def contact_gap(views: Sequence[Sequence[ViewTrack]], t_center: float, search: float = 0.3,
                prefer: str | None = None) -> tuple[float, float]:
    """(last frame with both robots seen separately before the contact, first such frame after it).

    Taken from one camera: the preferred one (the anchor) if present, else the one with the most clean
    frames near the hit. Side views see the robots overlap far more often than the overhead view does,
    so mixing cameras would stretch or scramble the contact. The contact is the run of not-clean frames
    nearest the hit."""
    cams = [v.camera for v in views[0]]
    if not cams:
        return (t_center - 1 / 120, t_center + 1 / 120)

    def pair(cam):
        v0 = next(v for v in views[0] if v.camera == cam)
        v1 = next(v for v in views[1] if v.camera == cam)
        return v0.t, v0.good & v1.good

    def n_clean(cam):
        t, g = pair(cam)
        return int((g & (np.abs(t - t_center) <= search)).sum())

    cam = prefer if prefer in cams else max(cams, key=n_clean)
    t, good = pair(cam)
    bad = np.flatnonzero(~good & (np.abs(t - t_center) <= search))
    if bad.size:
        runs = np.split(bad, np.flatnonzero(np.diff(bad) > 1) + 1)
        run = min(runs, key=lambda r: float(np.min(np.abs(t[r] - t_center))))
        a, b = t[run[0]], t[run[-1]]
    else:
        a = b = t_center
    before = good & (t < a)
    after = good & (t > b)
    lo = float(t[before].max()) if before.any() else float(a)
    hi = float(t[after].min()) if after.any() else float(b)
    # one robot seen alone again, at its usual size, ends the contact even while the other is still out of
    # sight (thrown out of view, hidden): only the robot that stayed down is measured then (fit_hit). "Again":
    # a robot not yet out of sight itself is still on its way in
    for q in range(2):
        v = next(v for v in views[q] if v.camera == cam)
        hidden = t[(t >= a) & (t <= b) & ~v.good]
        alone = v.good & (t > (hidden[0] if hidden.size else b))
        if v.area is not None:
            usual = np.nanmedian(v.area[v.good]) if v.good.any() else np.nan
            alone &= ~(v.area > 1.3 * usual)
        if alone.any():
            hi = min(hi, float(t[alone].min()))
    if not hi > lo:
        return (t_center - 1 / 120, t_center + 1 / 120)
    return (lo, hi)
