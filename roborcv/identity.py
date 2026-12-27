"""Offline identity correction: which robot is which, for the whole fight.

The online tracker can swap the two robots while they touch (their blobs merge and a hit has
just changed both velocities). Identity can only change across contacts, so each track is cut
into clean segments between contacts, and every segment is labelled by comparing its colour
signature with references taken in the first seconds, when the starting corners make identity
certain (or, where the tracker had to take its reference looks from the whole fight because the
robots met at once, with those: RobotTracker.learn_looks). Confidently labelled segments are
added to the references, because robots change appearance during a fight (damage, flips, fire).
A cross-camera vote then fixes cameras that still disagree with the majority.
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


def _atoms(tr: TrackResult, min_len: int = 5) -> list[tuple[int, int, int]]:
    """Index ranges [i0, i1) with a constant view: (i0, i1, 2) both robots seen apart, (i0, i1, k) only
    robot k seen (alone) while the other is lost. In a small cage one robot is often out of sight, and
    those stretches carry identity evidence too."""
    alone = ~tr.missing & ~tr.merged
    kind = np.where(alone.all(1), 2, np.where(alone[:, 0], 0, np.where(alone[:, 1], 1, -1)))
    out, i, F = [], 0, len(kind)
    while i < F:
        if kind[i] < 0:
            i += 1
            continue
        j = i
        while j + 1 < F and kind[j + 1] == kind[i]:
            j += 1
        if j + 1 - i >= min_len:
            out.append((i, j + 1, int(kind[i])))
        i = j + 1
    return out


def _kept_through(tr: TrackResult, a: int, b: int, k: int, max_gap_s: float = 0.25) -> bool:
    """Was robot k's track on the same robot from frame a to frame b? Never merged in between, and any
    loss short and ending where it began (the tracker's own rule for picking a robot back up)."""
    if tr.merged[a:b + 1, k].any():
        return False
    lost = tr.missing[a:b + 1, k]
    if not lost.any():
        return True
    seen = np.nonzero(~lost)[0] + a
    gaps = np.diff(seen)
    if len(seen) < 2 or seen[0] != a or seen[-1] != b:
        return False
    for g0, g in zip(seen[:-1], gaps):
        if g > 1 and (tr.t[g0 + g] - tr.t[g0] > max_gap_s or
                      np.linalg.norm(tr.uv[g0 + g, k] - tr.uv[g0, k]) > 0.04 * (tr.width or 640)):
            return False
    return True


def _mean_sig(app: np.ndarray) -> np.ndarray | None:
    ok = app.sum(1) > 0.5
    if ok.sum() < 3:
        return None
    h = app[ok].mean(0) + 1e-4
    return h / h.sum()


def _bhat(H: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Bhattacharyya distance of each row of H to r."""
    return np.sqrt(np.clip(1.0 - np.sqrt(np.clip(H, 0, None) * r[None]).sum(-1), 0.0, 1.0))


def _slot_d(h: np.ndarray, refs: list[list[np.ndarray]], k: int) -> np.ndarray:
    """Per frame, for robot k's track alone: (distance to the other robot's looks) - (to its own)."""
    D = [np.min(np.stack([_bhat(h, r) for r in refs[s]]), axis=0) for s in range(2)]
    return D[1 - k] - D[k]


def _frame_d(app: np.ndarray, refs: list[list[np.ndarray]]) -> np.ndarray:
    """Per frame: (distance if swapped) - (distance if kept); positive favours the current labels."""
    def D(H, s):
        return np.min(np.stack([_bhat(H, r) for r in refs[s]]), axis=0)
    h0, h1 = app[:, 0], app[:, 1]
    return (D(h0, 1) + D(h1, 0)) - (D(h0, 0) + D(h1, 1))


def _label_posterior(E: np.ndarray, T: np.ndarray, start_cost: float = 20.0) -> np.ndarray:
    """P(swapped) for every segment of the relabelling chain (forward-backward on the chain Viterbi
    decodes): E[k] the costs (-log likelihood) of "labels right" and "swapped", T[k] the chance of a
    swap in the gap before segment k. The fight starts correctly labelled (start_cost nats against)."""
    n = len(E)
    la, lb = np.zeros((n, 2)), np.zeros((n, 2))
    la[0] = -(E[0] + [0.0, start_cost])
    for k in range(1, n):
        la[k] = np.logaddexp(la[k - 1] + np.log1p(-T[k]), la[k - 1][::-1] + np.log(T[k])) - E[k]
    for k in range(n - 2, -1, -1):
        nb = lb[k + 1] - E[k + 1]
        lb[k] = np.logaddexp(nb + np.log1p(-T[k + 1]), nb[::-1] + np.log(T[k + 1]))
    lp = la + lb
    return np.exp(lp[:, 1] - np.logaddexp(lp[:, 0], lp[:, 1]))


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
    atoms = _atoms(tr)
    if not any(k == 2 for _, _, k in atoms):
        return dict(ok=False, reason="no clean segments")
    segs = [(i0, i1) for i0, i1, _ in atoms]
    kinds = [k for _, _, k in atoms]
    valid = tr.app.sum(-1) > 0.5                                     # (F, 2) frames with a signature
    if tr.meta.get("look_sigs") is not None:
        # the robots met at once: the whole-fight reference looks the live tracking used
        refs = [[np.asarray(h, float)] for h in tr.meta["look_sigs"]]
    else:
        win = (tr.t >= ref_window[0]) & (tr.t <= ref_window[1]) & valid.all(1)
        # only up to the first contact, after which the labels may be swapped (if that leaves enough frames)
        before = win & ~np.logical_or.accumulate(tr.merged.any(1))
        win = before if before.sum() >= 15 else win
        if win.sum() < 3:
            return dict(ok=False, reason="no clean frames in the reference window")
        refs = [[_mean_sig(tr.app[win, s])] for s in range(2)]
    separation = hist_dist(refs[0][0], refs[1][0])

    def run(refs):
        d2 = _frame_d(tr.app, refs)
        d1 = [_slot_d(tr.app[:, k], refs, k) for k in range(2)]
        stats = []
        for (i0, i1), kd in zip(segs, kinds):
            m = valid[i0:i1].all(1) if kd == 2 else valid[i0:i1, kd]
            dv = (d2 if kd == 2 else d1[kd])[i0:i1][m]
            stats.append((float(dv.mean()) if dv.size else 0.0, float(dv.std()) if dv.size > 2 else np.nan, int(dv.size)))
        sig = {}
        for two in (True, False):
            v = [s_[1] for s_, kd in zip(stats, kinds) if s_[2] >= 5 and (kd == 2) == two]
            sig[two] = max(float(np.nanmedian(v)) if v else 0.1, 0.02)
        sig_frame = sig[True]
        E = np.zeros((len(segs), 2))
        conf = np.zeros(len(segs))
        for k, (mu, _, n) in enumerate(stats):
            if n == 0:
                continue
            z = mu / (sig[kinds[k] == 2] / np.sqrt(n))
            z = float(np.clip(z, -30, 30))
            E[k, 0] = np.logaddexp(0, -z)          # -log sigmoid(z): cost of "labels right"
            E[k, 1] = np.logaddexp(0, z)           # cost of "swapped"
            conf[k] = abs(z)
        # transitions from the contact or loss before each segment; none while a robot seen on both
        # sides was followed throughout (its track cannot have changed robots, so neither can the other's)
        T = np.zeros(len(segs))
        for k in range(1, len(segs)):
            a, b = segs[k - 1][1] - 1, segs[k][0]
            both = [q for q in range(2) if kinds[k - 1] in (2, q) and kinds[k] in (2, q)]
            if any(_kept_through(tr, a, b, q) for q in both):
                T[k] = 1e-4
                continue
            gap = tr.t[b] - tr.t[a]
            T[k] = p_switch_long if gap > long_contact_s else p_switch_short
        p_swap = _label_posterior(E, T)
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
        return states, conf, sig_frame, np.where(states == 1, 1 - p_swap, p_swap)

    if separation < min_separation:
        # the robots look alike: colour cannot tell them apart, so keep the online tracker's labels
        # (motion continuity); the synthetic stress test shows re-labelling would only add errors here
        return dict(ok=True, appearance_separation=separation, segments=len(segs), swapped_segments=0,
                    label_changes=0, frame_noise=float("nan"), decisions=[], weak=True,
                    note="colour separation too low; kept online labels")
    states, conf, sig, _ = run(refs)
    for k, (i0, i1) in enumerate(segs):                # second pass: learn how the robots look later on
        if conf[k] > 4 and kinds[k] == 2:
            for s in range(2):
                h = _mean_sig(tr.app[i0:i1, s if states[k] == 0 else 1 - s])
                if h is not None and len(refs[s]) < max_refs:
                    refs[s].append(h)
    states, conf, sig, p_wrong = run(refs)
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
    decisions = [dict(t0=float(tr.t[i0]), t1=float(tr.t[i1 - 1]), swapped=bool(st), confidence=float(c),
                      p_wrong=float(pw)) for (i0, i1), st, c, pw in zip(segs, states, conf, p_wrong)]
    changes = int(np.sum(np.abs(np.diff(np.r_[0, states]))))
    return dict(ok=True, appearance_separation=separation, segments=len(segs), swapped_segments=int(states.sum()),
                label_changes=changes, frame_noise=sig, decisions=decisions, weak=separation < 0.25)
