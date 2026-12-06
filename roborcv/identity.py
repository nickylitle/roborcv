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


def label_runs(tr: TrackResult, min_len: int = 5, max_gap_s: float = 0.25) -> list[tuple[int, int, int]]:
    """Index ranges [i0, i1) over which a track's labels are either all right or all wrong: (i0, i1, -1)
    for runs where both robots are seen apart, and (i0, i1, k) for unbroken stretches where robot k is
    seen apart from the other, whatever the other does meanwhile (a track takes the wrong robot only
    when it is lost or in contact)."""
    def runs(ok):
        out, i = [], 0
        while i < len(ok):
            if ok[i]:
                j = i
                while j + 1 < len(ok) and ok[j + 1]:
                    j += 1
                if j + 1 - i >= min_len:
                    out.append((i, j + 1))
                i = j
            i += 1
        return out
    alone = ~tr.missing & ~tr.merged
    out = [(a, b, -1) for a, b in runs(alone.all(1))]
    # a robot's own stretch bridges short losses where it reappears where it was (as the tracker
    # does); a contact always ends it
    jump = 0.04 * (tr.width or 640)
    for k in range(2):
        st = runs(alone[:, k])
        while st:
            a, b = st.pop(0)
            while st and tr.t[st[0][0]] - tr.t[b - 1] <= max_gap_s and not tr.merged[b:st[0][0]].any() \
                    and np.linalg.norm(tr.uv[st[0][0], k] - tr.uv[b - 1, k]) <= jump:
                b = st.pop(0)[1]
            out.append((a, b, k))
    return out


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
