"""Offline identity correction: which robot is which, for the whole fight.

The online tracker can swap the two robots while they touch (their blobs merge and a hit has
just changed both velocities). Identity can only change across contacts, so each track is cut
into clean segments between contacts, and every segment is labelled by comparing its colour
signature with references taken in the first seconds, when the starting corners make identity
certain. Confidently labelled segments are added to the references, because robots change
appearance during a fight (damage, flips, fire). A cross-camera vote then fixes cameras that
still disagree with the majority.
"""
from __future__ import annotations

import numpy as np

from .camera import Calibration, backproject
from .track import TrackResult, hist_dist


def contact_segments(tr: TrackResult, min_len: int = 5) -> list[tuple[int, int]]:
    """Index ranges [i0, i1) of runs where both robots are seen separately (no merge, none missing)."""
    clean = ~tr.merged.any(1) & ~tr.missing.any(1)
    segs = []
    i, F = 0, len(clean)
    while i < F:
        if clean[i]:
            j = i
            while j + 1 < F and clean[j + 1]:
                j += 1
            if j + 1 - i >= min_len:
                segs.append((i, j + 1))
            i = j + 1
        else:
            i += 1
    return segs


def _mean_sig(app: np.ndarray) -> np.ndarray | None:
    ok = app.sum(1) > 0.5
    if ok.sum() < 3:
        return None
    h = app[ok].mean(0) + 1e-4
    return h / h.sum()


def _bhat(H: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Bhattacharyya distance of each row of H to r."""
    return np.sqrt(np.clip(1.0 - np.sqrt(np.clip(H, 0, None) * r[None]).sum(-1), 0.0, 1.0))


def _frame_d(app: np.ndarray, refs: list[list[np.ndarray]]) -> np.ndarray:
    """Per frame: (distance if swapped) - (distance if kept); positive favours the current labels."""
    def D(H, s):
        return np.min(np.stack([_bhat(H, r) for r in refs[s]]), axis=0)
    h0, h1 = app[:, 0], app[:, 1]
    return (D(h0, 1) + D(h1, 0)) - (D(h0, 0) + D(h1, 1))


def reidentify(tr: TrackResult, ref_window: tuple[float, float] = (0.3, 3.0), p_switch_short: float = 0.02,
               p_switch_long: float = 0.25, long_contact_s: float = 0.4, max_refs: int = 6,
               apply: bool = True, min_separation: float = 0.15) -> dict:
    """Relabel one camera's track for the whole fight.

    Hidden state per clean segment: 0 = online labels right, 1 = swapped. Emission: colour-signature
    evidence with its measured noise (longer segments count more). Transition: the online tracker
    can only swap during a contact, more likely during a long one. Viterbi picks the most consistent
    labelling, so one noisy short segment cannot flip identities on its own. Two passes: the second
    adds references from confidently labelled segments (robots change appearance during a fight).
    """
    if tr.app is None:
        return dict(ok=False, reason="no colour signatures recorded")
    segs = contact_segments(tr)
    if not segs:
        return dict(ok=False, reason="no clean segments")
    valid = tr.app.sum(-1) > 0.5                                     # (F, 2) frames with a signature
    win = (tr.t >= ref_window[0]) & (tr.t <= ref_window[1]) & valid.all(1)
    if win.sum() < 3:
        return dict(ok=False, reason="no clean frames in the reference window")
    refs = [[_mean_sig(tr.app[win, s])] for s in range(2)]
    separation = hist_dist(refs[0][0], refs[1][0])

    def run(refs):
        d = _frame_d(tr.app, refs)
        stats = []
        for i0, i1 in segs:
            m = valid[i0:i1].all(1)
            dv = d[i0:i1][m]
            stats.append((float(dv.mean()) if dv.size else 0.0, float(dv.std()) if dv.size > 2 else np.nan, int(dv.size)))
        sig_frame = np.nanmedian([s_[1] for s_ in stats if s_[2] >= 5]) if any(s_[2] >= 5 for s_ in stats) else 0.1
        sig_frame = max(float(sig_frame), 0.02)
        E = np.zeros((len(segs), 2))
        conf = np.zeros(len(segs))
        for k, (mu, _, n) in enumerate(stats):
            if n == 0:
                continue
            z = mu / (sig_frame / np.sqrt(n))
            z = float(np.clip(z, -30, 30))
            E[k, 0] = np.logaddexp(0, -z)          # -log sigmoid(z): cost of "labels right"
            E[k, 1] = np.logaddexp(0, z)           # cost of "swapped"
            conf[k] = abs(z)
        # transitions from the contact before each segment
        T = np.zeros(len(segs))
        for k in range(1, len(segs)):
            gap = tr.t[segs[k][0]] - tr.t[segs[k - 1][1] - 1]
            T[k] = p_switch_long if gap > long_contact_s else p_switch_short
        cost = np.array([E[0, 0], E[0, 1] + 20.0])  # the fight starts correctly labelled (corners)
        back = np.zeros((len(segs), 2), int)
        for k in range(1, len(segs)):
            stay, sw = -np.log(1 - T[k]), -np.log(T[k])
            new = np.empty(2)
            for st in range(2):
                a = cost[st] + stay
                b = cost[1 - st] + sw
                back[k, st] = st if a <= b else 1 - st
                new[st] = min(a, b) + E[k, st]
            cost = new
        states = np.zeros(len(segs), int)
        states[-1] = int(np.argmin(cost))
        for k in range(len(segs) - 1, 0, -1):
            states[k - 1] = back[k, states[k]]
        return states, conf, sig_frame

    if separation < min_separation:
        # the robots look alike: colour cannot tell them apart, so keep the online tracker's labels
        # (motion continuity); the synthetic stress test shows re-labelling would only add errors here
        return dict(ok=True, appearance_separation=separation, segments=len(segs), swapped_segments=0,
                    label_changes=0, frame_noise=float("nan"), decisions=[], weak=True,
                    note="colour separation too low; kept online labels")
    states, conf, sig = run(refs)
    for k, (i0, i1) in enumerate(segs):                # second pass: learn how the robots look later on
        if conf[k] > 4:
            for s in range(2):
                h = _mean_sig(tr.app[i0:i1, s if states[k] == 0 else 1 - s])
                if h is not None and len(refs[s]) < max_refs:
                    refs[s].append(h)
    states, conf, sig = run(refs)
    if apply:
        m = np.zeros(len(tr.t), bool)
        prev_end = 0
        for k, (i0, i1) in enumerate(segs):
            if states[k] == 1:
                m[prev_end:i1] = True                  # the contact before this segment, and the segment
            prev_end = i1
        if states[-1] == 1:
            m[prev_end:] = True
        tr.swap_slots(m)
    decisions = [dict(t0=float(tr.t[i0]), t1=float(tr.t[i1 - 1]), swapped=bool(st), confidence=float(c))
                 for (i0, i1), st, c in zip(segs, states, conf)]
    changes = int(np.sum(np.abs(np.diff(np.r_[0, states]))))
    return dict(ok=True, appearance_separation=separation, segments=len(segs), swapped_segments=int(states.sum()),
                label_changes=changes, frame_noise=sig, decisions=decisions, weak=separation < 0.25)


def vote_across_cameras(tracks: dict[str, TrackResult], calibs: dict[str, Calibration], z: float,
                        step: float = 0.1, margin_m: float = 0.15, apply: bool = True) -> dict:
    """Align robot labels across cameras: in every time block, cameras that disagree with the
    position-consistent majority get their labels swapped for that block."""
    cams = [c for c in tracks if c in calibs]
    if len(cams) < 2:
        return dict(ok=False, reason="fewer than 2 calibrated cameras")
    t_lo = max(tracks[c].t.min() for c in cams)
    t_hi = min(tracks[c].t.max() for c in cams)
    grid = np.arange(t_lo, t_hi, step)
    pos = {}
    for c in cams:
        tr, cal = tracks[c], calibs[c]
        P = np.full((len(grid), 2, 2), np.nan)
        for s in range(2):
            ok = ~tr.missing[:, s] & ~tr.merged[:, s] & np.isfinite(tr.uv[:, s]).all(1)
            if ok.sum() < 5:
                continue
            xy = backproject(cal.theta, tr.uv[ok, s], z, cal.cx, cal.cy)[:, :2]
            for k in range(2):
                P[:, s, k] = np.interp(grid, tr.t[ok], xy[:, k], left=np.nan, right=np.nan)
            # do not interpolate across gaps longer than 0.3 s
            idx = np.searchsorted(tr.t[ok], grid)
            idx = np.clip(idx, 1, ok.sum() - 1)
            gap = tr.t[ok][idx] - tr.t[ok][idx - 1]
            P[gap > 0.3, s] = np.nan
        pos[c] = P
    n = len(cams)
    flips = {c: np.zeros(len(grid), bool) for c in cams}
    block = max(1, int(round(1.0 / step)))
    for b0 in range(0, len(grid), block):
        sl = slice(b0, b0 + block)
        A = np.zeros((n, n))
        for i, ci in enumerate(cams):
            for j, cj in enumerate(cams):
                if i >= j:
                    continue
                Pi, Pj = pos[ci][sl], pos[cj][sl]
                ok = np.isfinite(Pi).all((1, 2)) & np.isfinite(Pj).all((1, 2))
                if ok.sum() < 3:
                    continue
                same = np.linalg.norm(Pi[ok, 0] - Pj[ok, 0], axis=1) + np.linalg.norm(Pi[ok, 1] - Pj[ok, 1], axis=1)
                swp = np.linalg.norm(Pi[ok, 0] - Pj[ok, 1], axis=1) + np.linalg.norm(Pi[ok, 1] - Pj[ok, 0], axis=1)
                A[i, j] = A[j, i] = np.sum(swp > same + margin_m) - np.sum(same > swp + margin_m)
        if not A.any():
            continue
        best, best_key = None, None
        for mask in range(1 << n):
            x = np.array([(mask >> i) & 1 for i in range(n)])
            agree = np.where(x[:, None] == x[None, :], 1.0, -1.0)
            key = (float((A * agree).sum()), -int(x.sum()))
            if best_key is None or key > best_key:
                best, best_key = x, key
        if best.sum() * 2 > n:
            best = 1 - best
        for i, c in enumerate(cams):
            if best[i]:
                flips[c][sl] = True
    report = {}
    for c in cams:
        f = flips[c]
        report[c] = float(f.mean())
        if apply and f.any():
            tr = tracks[c]
            fm = np.interp(tr.t, grid, f.astype(float)) > 0.5
            tr.swap_slots(fm)
    return dict(ok=True, flipped_fraction=report)
