"""Cameras checked against each other: labels, clocks, detections."""
from __future__ import annotations

import numpy as np

from .. import config
from ..identity import contact_segments, label_runs
from ..track import TrackResult
from .model import ANCHOR_PREFERENCE, FightResult, floor_track, floor_xy


def label_flips(t: np.ndarray, P: np.ndarray, seen: np.ndarray, refs: list, min_sep_m: float,
                margin_m: float = 0.1) -> np.ndarray:
    """The frames of a hit window whose two robots must be swapped to sit on the reference tracks' robots.

    seen: (n, 2) which robots the window has in each frame ((n,) for both or neither). Each frame votes
    once per reference (floor_track) that sees both robots apart: a frame with both robots by both
    positions, a frame with one robot by whether it sits on that robot or the other. The window is cut
    into stretches at every frame where a robot is lost or the two are closer than min_sep_m, and again
    where they come apart: the window's tracker can swap them there. Each stretch takes its majority, and
    a frame with a clear vote of its own keeps it (a swap the cuts missed, or one inside a close pass).
    Frames with no vote at all (merged, lost) keep the window's labels."""
    seen = np.asarray(seen, bool)
    seen = np.repeat(seen[:, None], 2, 1) if seen.ndim == 1 else seen
    both, one = seen.all(1), seen.sum(1) == 1
    close = both & (np.linalg.norm(P[:, 0] - P[:, 1], axis=1) < min_sep_m)
    state = np.where(~both, 0, np.where(close, 1, 2))       # lost, close, clear: a new stretch at each change
    stretch = np.cumsum(np.r_[0, state[1:] != state[:-1]])
    k1 = seen[:, 1].astype(int) * one                        # the robot a one-robot frame has
    P1 = P[np.arange(len(t)), k1]
    v = np.zeros(len(t), int)
    for tc, Q, ok in refs:
        if len(tc) < 2:
            continue
        j = np.clip(np.searchsorted(tc, t), 1, len(tc) - 1)
        j = np.where(np.abs(tc[j - 1] - t) < np.abs(tc[j] - t), j - 1, j)
        near = ok[j] & (np.abs(tc[j] - t) < 0.02)
        same = np.where(both, np.linalg.norm(P - Q[j], axis=2).sum(1), np.linalg.norm(P1 - Q[j, k1], axis=1))
        cross = np.where(both, np.linalg.norm(P - Q[j][:, ::-1], axis=2).sum(1), np.linalg.norm(P1 - Q[j, 1 - k1], axis=1))
        use = near & (both | one)
        v += np.where(use & (cross + margin_m < same), 1, np.where(use & (same + margin_m < cross), -1, 0))
    flip = np.zeros(len(t), bool)
    for k in np.unique(stretch):
        m = stretch == k
        flip[m] = v[m].sum() > 0
    return np.where(v > 0, True, np.where(v < 0, False, flip))


def off_track(t: np.ndarray, P: np.ndarray, seen: np.ndarray, refs: list, tol_m: float = 0.3,
              lag_s: float = 0.05, need_all: bool = True) -> np.ndarray:
    """(n, 2) frames of a hit window whose robot is far from where the whole-fight tracks (floor_track)
    put that robot at that moment: the window's tracker followed something else there (a piece of the
    other robot, debris, the other robot itself), and a stretch of such frames is a velocity change that
    never happened. A reference counts only where it sees both robots apart. The 720p proxies' frame times
    wander up to about 40 ms from the 4K originals', so the tolerance grows with the robot's speed by
    lag_s. need_all: flagged only when every reference that sees the robot disagrees (one reference can
    have the robots swapped)."""
    seen = np.asarray(seen, bool)
    n_far = np.zeros(P.shape[:2], int)
    n_ref = np.zeros(P.shape[:2], int)
    for tc, Q, ok in refs:
        if len(tc) < 3:
            continue
        j = np.clip(np.searchsorted(tc, t), 1, len(tc) - 1)
        j = np.where(np.abs(tc[j - 1] - t) < np.abs(tc[j] - t), j - 1, j)
        near = ok[j] & (np.abs(tc[j] - t) < 0.02)
        v = np.linalg.norm(np.gradient(np.where(ok[:, None, None], Q, np.nan), tc, axis=0), axis=2)[j]
        tol = tol_m + lag_s * np.clip(np.nan_to_num(v, nan=10.0), 0.0, 10.0)
        d = np.linalg.norm(P - Q[j], axis=2)
        chk = near[:, None] & seen & np.isfinite(d)
        n_ref += chk
        n_far += chk & (d > tol)
    return (n_far > 0) & ((n_far == n_ref) if need_all else True)


def follow_coarse(res: TrackResult, coarse: TrackResult, cal_f, cal_c, z: float, min_sep_m: float,
                  anchor: tuple | None = None) -> int:
    """Give a hit window's robots the labels the camera's whole-fight track has (and the anchor's, when
    given as a floor_track of another camera). The window's own tracker can swap them in a contact, and its
    colour check has only the window's first 0.15 s to learn from; the whole-fight tracks were relabelled
    with the whole fight's colour evidence. Returns how many frames were swapped."""
    if len(res.t) < 3 or len(coarse.t) < 3:
        return 0
    _, P, _ = floor_track(res, cal_f, z)
    seen = ~res.merged & ~res.missing & np.isfinite(P).all(2)
    refs = [floor_track(coarse, cal_c, z)] + ([anchor] if anchor is not None else [])
    flip = label_flips(res.t, P, seen, refs, min_sep_m)
    res.swap_slots(flip)
    return int(flip.sum())


def settle_labels(out: "FightResult") -> None:
    """Swap the robot labels of every camera over an anchor run where at least two cameras see the robots
    the other way round (or, with one robot seen, see the other robot there), and they outweigh the rest
    (the anchor's own vote counts twice: it followed identity frame by frame, the others vote from one
    look or one comparison)."""
    swapped = [(ta, tb) for (ta, tb, k), v in out.votes.items()
               if -np.asarray(v)[np.asarray(v) < 0].sum() >= 2
               and -np.asarray(v)[np.asarray(v) < 0].sum() > np.asarray(v)[np.asarray(v) > 0].sum()]
    if not swapped:
        return
    # a robot's own unbroken stretch is one identity: if part of it is the wrong way round, all of it is
    for _ in range(3):
        grown = [(ta, tb) for (ta, tb, k) in out.votes if k >= 0 and (ta, tb) not in swapped
                 and any(ta <= b and tb >= a for a, b in swapped)]
        if not grown:
            break
        swapped += grown
    # runs overlap (a robot's own stretch spans the other's comings and goings): every decided run says
    # the labels there are the wrong way round, so the swap covers their union, applied once
    for x in list(out.tracks.values()) + list(out.witnesses.values()):
        m = np.zeros(len(x.t), bool)
        for ta, tb in swapped:
            m |= (x.t >= ta - 1e-6) & (x.t <= tb + 1e-6)
        x.swap_slots(m) if hasattr(x, "swap_slots") else x.swap(m)
        # its own colour check said otherwise there: the names are in doubt, whatever it was sure of
        for d in ((getattr(x, "meta", None) or {}).get("identity") or {}).get("decisions") or []:
            if "p_wrong" in d and any(d["t0"] <= tb and d["t1"] >= ta for ta, tb in swapped):
                d["p_wrong"] = max(d["p_wrong"], 0.5)
    out.notes.append(f"{len(swapped)} stretches relabelled in every camera because most cameras saw the robots "
                     f"the other way round")


def _misfit(tr: TrackResult) -> bool:
    """The per-fight check found that the event calibration does not fit this fight's cage edges."""
    return "does not fit" in str(tr.meta.get("bump", {}).get("fight", {}).get("reason", ""))


def pick_anchor(cams: list[str], calibs: dict, tracks: dict | None = None) -> str:
    """The reference camera for the multi-camera checks: among calibrations that were checked by eye
    (shipped in the repo) if there are any, one of the known high views (auto-calibrated low cameras can
    report a wrong height), the one that saw both robots apart most often; otherwise the highest camera."""
    pool = [c for c in cams if "checked" in calibs[c].notes] or cams
    if tracks is not None:            # nor one whose calibration does not fit this fight's cage edges
        pool = [c for c in pool if not _misfit(tracks[c])] or pool
    high = [c for c in pool if config.short_camera_name(c) in ANCHOR_PREFERENCE]
    if high:
        if tracks is None:
            return min(high, key=lambda c: ANCHOR_PREFERENCE.index(config.short_camera_name(c)))
        return max(high, key=lambda c: int((~tracks[c].missing.any(1) & ~tracks[c].merged.any(1)).sum()))
    return max(pool, key=lambda c: calibs[c].center[2])


def gate_cameras(out: "FightResult", z: float, max_px_640: float = 6.0, min_inlier_frac: float = 0.15) -> None:
    """Check the cameras against each other using the robots themselves. Each camera is put on the
    anchor's clock, then lined up with the anchor (crosscal.cross_check): its pose is refined, its robot
    labels follow the anchor's, and it is dropped if its geometry still disagrees. Each also votes on
    whether the anchor has the robots the right way round (settle_labels decides). confirm_detections
    then keeps only positions another camera confirms: wall rails, the house bot, debris and bad merge
    splits are seen by one camera at a time, so they fall out."""
    from ..crosscal import cross_check, sync_offsets
    cams = list(out.tracks)
    anchor = pick_anchor(cams, {c: out.tracks[c].meta["calib"] for c in cams}, out.tracks)
    out.anchor = anchor
    A = out.tracks[anchor]
    # camera videos of one fight are offset by up to 4 s (neither audio nor file times show it):
    # put every camera on the anchor's clock first, from the floor motion both cameras see
    lags, sync_notes = sync_offsets(out.tracks, anchor, z=z)
    out.notes += sync_notes
    for c in cams:
        if c == anchor:
            continue
        lag = lags[c]
        if np.isfinite(lag):
            out.tracks[c].t = out.tracks[c].t - lag
            out.tracks[c].meta["video_lag_s"] = lag
            if abs(lag) > 0.02:
                out.notes.append(f"{c}: video runs {lag:+.2f} s against {anchor}; moved onto its clock")
        else:
            # two views of different moments would be taken for one: one camera is better
            out.notes.append(f"{c}: DROPPED, its clock against {anchor} could not be found")
            out.dropped[c] = out.tracks.pop(c)
    cal_a = A.meta["calib"]
    checks = {}
    for c in cams:
        if c == anchor or c not in out.tracks:
            continue
        B = out.tracks[c]

        def passes(inf):
            return (inf.get("n", 0) >= 40 and inf.get("inlier_frac", 0) >= min_inlier_frac
                    and inf.get("median_px_640", np.inf) <= max_px_640)

        cal, info, outl, chk, swp, paired = cross_check(A, cal_a, B, B.meta["calib"], z)
        ok = passes(info)
        if not ok:
            from ..camera import rotate_world
            for k in (1, 2, 3):          # corners named from the wrong corner?
                r = cross_check(A, cal_a, B, rotate_world(B.meta["calib"], k), z)
                if passes(r[1]):
                    cal, info, outl, chk, swp, paired = r
                    ok = True
                    out.notes.append(f"{c}: corner names were off by {k * 90} deg; corrected from the robot tracks")
                    break
        if not ok:
            why = info.get("reason") or (f"{info['inlier_frac']:.0%} of detections match the anchor, "
                                         f"median {info['median_px_640']:.1f} px")
            out.notes.append(f"{c}: DROPPED, disagrees with anchor {anchor} ({why})")
            out.dropped[c] = out.tracks.pop(c)
            continue
        B.meta["calib"] = cal
        checks[c] = (info, outl, chk, swp, paired)
    # the anchor can swap the robots too (after a contact): every other camera votes, per anchor
    # segment, whether the anchor has them the wrong way round; settle_labels decides (with the low
    # cameras' votes, when there are any)
    out.votes = {}
    for i0_, i1_, k_ in label_runs(A, min_len=3):
        seg = (float(A.t[i0_]), float(A.t[i1_ - 1]), k_)
        out.votes[seg] = [2]              # the anchor's own, as labelled: it tracked identity frame by frame
        if k_ >= 0:
            continue                      # one robot seen: only the low cameras' looks can check it
        for c, (info, outl, chk, swp, paired) in checks.items():
            B = out.tracks[c]
            w = (B.t >= seg[0] - 1e-6) & (B.t <= seg[1] + 1e-6) & paired & ~outl.any(1)
            if w.sum() >= 5:
                out.votes[seg].append(-1 if swp[w].mean() > 0.5 else 1)
    for c, (info, outl, chk, swp, paired) in checks.items():
        B = out.tracks[c]
        # labels: each of this camera's clean segments follows the anchor's labelling by majority
        nsw = 0
        for i0_, i1_ in contact_segments(B, min_len=3):
            votes = swp[i0_:i1_][paired[i0_:i1_] & ~outl[i0_:i1_].any(1)]
            if votes.size >= 3 and votes.mean() > 0.5:
                m = np.zeros(len(B.t), bool)
                m[i0_:i1_] = True
                B.swap_slots(m)
                outl[m] = outl[m][:, ::-1]
                chk[m] = chk[m][:, ::-1]
                nsw += 1
        out.notes.append(f"{c}: geometry matches {anchor} to {info['median_px_640']:.1f} px (median, 640 px wide); "
                         f"{nsw} segments relabelled to match it -> kept")


def confirm_detections(out: "FightResult", z: float, extra: dict | None = None) -> None:
    """Every camera, the anchor included, keeps only detections another camera confirms (plus short
    unchecked stretches between confirmed ones): no single camera is taken as truth. `extra` marks
    detections a low camera confirmed (it found the robot there)."""
    from ..crosscal import CONFIRMED, DISPUTED, consensus, keep_mask
    st = consensus(out.tracks, {c: t.meta["calib"] for c, t in out.tracks.items()}, z) if len(out.tracks) >= 2 \
        else {c: np.zeros(t.missing.shape, np.int8) for c, t in out.tracks.items()}
    A = out.tracks.get(out.anchor)
    XA = floor_xy(A, A.meta["calib"], z) if A is not None else None
    for c, tr in out.tracks.items():
        if extra and c in extra:
            st[c][extra[c] & ~tr.missing] = CONFIRMED
        if XA is not None and c != out.anchor:
            # a robot this camera labels k where the anchor, with the two robots apart, has the other
            # one: its label is wrong there (the anchor's labels are settled), so it cannot count
            j = np.clip(np.searchsorted(A.t, tr.t), 0, len(A.t) - 1)
            X, Y = floor_xy(tr, tr.meta["calib"], z), XA[j]
            apart = np.linalg.norm(Y[:, 0] - Y[:, 1], axis=1) > 0.6
            for k in range(2):
                own = np.linalg.norm(X[:, k] - Y[:, k], axis=1) < 0.3
                other = np.linalg.norm(X[:, k] - Y[:, 1 - k], axis=1) < 0.3
                st[c][apart & other & ~own & ~tr.missing[:, k], k] = DISPUTED
        clean = ~tr.missing
        keep = keep_mask(tr, st[c])
        drop = clean & ~keep
        tr.missing |= drop
        n = max(int(clean.sum()), 1)
        out.notes.append(f"{c}: {int((st[c] == CONFIRMED).sum()) / n:.0%} of detections confirmed by another camera, "
                         f"{int((st[c] == DISPUTED).sum()) / n:.0%} disputed; {int(drop.sum())} dropped")


def witness_confirms(out: "FightResult", fused: tuple, z: float, near_m: float = 0.35) -> dict[str, np.ndarray]:
    """Detections of each high camera that a low camera backs: at that moment a low camera found the
    robot where the high cameras put it, and this camera has it within near_m of there."""
    t_f, xy_f, ok_f = fused

    def nearest(t):
        k = np.clip(np.searchsorted(t_f, t), 1, len(t_f) - 1)
        k = np.where(np.abs(t_f[k - 1] - t) < np.abs(t_f[k] - t), k - 1, k)
        return k, np.abs(t_f[k] - t) <= 1 / 30

    seen = np.zeros(ok_f.shape, bool)
    for w in out.witnesses.values():
        k, v = nearest(w.t)
        seen[k[v]] |= w.seen[v]
    res = {}
    for c, tr in out.tracks.items():
        k, v = nearest(tr.t)
        d = np.linalg.norm(floor_xy(tr, tr.meta["calib"], z) - xy_f[k], axis=2)
        res[c] = v[:, None] & seen[k] & (d <= near_m)
    return res
