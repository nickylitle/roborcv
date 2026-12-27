"""Positions through a contact, and the times around first touch."""
from __future__ import annotations

import cv2
import numpy as np

from ..camera import backproject
from ..hits import ROBOT_RADIUS_M, ViewTrack, _metres_per_px
from .checks import label_flips
from .model import FightResult, floor_track, robot_size


def _contact_prep(views, wins: list[dict], swaps, out: "FightResult", wc: int, z: float):
    """What contact.resolve_contact needs for one hit: every camera's window (its colour evidence turned
    round or dropped where the cross-camera check swapped that camera's labels) and both robots' starting
    places and sizes. Returns (windows, priors, reference view, its whole-fight track), or the reason it
    cannot start."""
    from ..contact import RobotPrior, ViewWindow
    flips = {}
    for cam, seg in swaps:                 # a camera whose labels the cross-camera check swapped
        flips.setdefault(cam, set()).add(seg)
    vws = []
    for w in wins:
        f = flips.get(w["camera"], set())
        llr = w["llr"]
        if llr is not None and f:
            # swapped on both sides of the contact: its colours count the other way; on one side only, they
            # cannot be trusted
            llr = [-x for x in llr] if {0, 2} <= f else None
        vws.append(ViewWindow(w["calib"], np.asarray(w["t"]), w["masks"], w["offsets"], llr))
    ref = next((v for v in views[0] if v.camera == out.anchor), views[0][0])
    i_ref = [v.camera for v in views[0]].index(ref.camera)
    tr_ref = out.tracks.get(ref.camera)
    t_first = min(float(np.min(w["t"])) for w in wins)
    # where both robots were last seen apart before the windows start, or else the time nearest that
    # inside them (small cages: the robots are near each other for the whole window). The resolver starts
    # from one time, so both robots' places come from the same frame where they can
    both = views[0][i_ref].good & views[1][i_ref].good
    priors = []
    for s in range(2):
        v = views[s][i_ref]
        g = both if both.any() else v.good
        if not g.any():
            return f"{ref.camera} has no clean frame of robot {s} near the contact"
        before = np.flatnonzero(g & (v.t < t_first))
        j = before[-1] if before.size else int(np.flatnonzero(g)[np.argmin(np.abs(v.t[g] - t_first))])
        xy0 = backproject(v.calib.theta, v.uv[j][None], z, v.calib.cx, v.calib.cy)[0, :2]
        L, W = robot_size(tr_ref, s, wc)
        h = out.heights[s] if out.heights is not None and np.isfinite(out.heights[s]) else 2 * z   # no low camera calibrated or recording
        priors.append(RobotPrior(L, W, float(h), xy0=xy0, t0=float(v.t[j])))
    return vws, tuple(priors), ref, tr_ref


def through_contact(views, wins: list[dict], swaps, gap: tuple[float, float], out: "FightResult", wc: int,
                    z: float, R: dict | None = None) -> tuple[float, float, float] | None:
    """Both robots' floor positions through the contact, from every camera's hit window at once
    (contact.py), added to the hit as one more view per robot. With them the impact is where the robots'
    boxes first touch, and the after-hit segment starts where the boxes are apart again: robots often stay
    touching 0.1 to 0.25 s with the weapon exchange inside (Larg v Supernova: 7 of 11 contacts), and frames
    still in contact are not the hit's result. A contact too long for one impact is a shove after the hit,
    whose result shows from first touch on: there the after-hit segment starts at first touch. Returns
    (last apart before the touch, where the after-hit segment starts, first touch), or None to keep the
    old gap. R: the resolver's answer when it was already worked out (in another process)."""
    from ..contact import resolve_contact

    def why(reason: str) -> None:            # the hit keeps its old gap; the note says what stopped this
        out.notes.append(f"contact {gap[0]:.2f}-{gap[1]:.2f} s not measured through: {reason}")

    prep = _contact_prep(views, wins, swaps, out, wc, z)
    if isinstance(prep, str):
        return why(prep)
    vws, priors, ref, tr_ref = prep
    if R is None:
        R = resolve_contact(vws, priors)
    t = np.asarray(R["t"])
    if len(t) < 4:
        return why(f"only {len(t)} times resolved")
    both = np.flatnonzero(np.asarray(R["robots"][0]["ok"]) & np.asarray(R["robots"][1]["ok"]))
    if both.size:          # the resolver names the robots by colour: keep the slots' naming
        P = [np.asarray(R["robots"][s]["xy"][both[0]]) for s in range(2)]
        if sum(np.linalg.norm(P[1 - s] - priors[s].xy0) for s in range(2)) < sum(
                np.linalg.norm(P[s] - priors[s].xy0) for s in range(2)):
            R["robots"], R["sizes"] = R["robots"][::-1], np.asarray(R["sizes"])[::-1]
    for s in range(2):
        r = R["robots"][s]
        xy, ok = np.asarray(r["xy"]), np.asarray(r["ok"]) & np.isfinite(np.asarray(r["xy"])).all(1)
        uv = ref.calib.to_image(np.c_[xy, np.full(len(xy), z)])
        # one camera alone states its errors about 1.3 times too small (contact.py's own tests)
        one = np.asarray(R["n_views"]) <= 1
        sd = np.sqrt(np.trace(np.asarray(r["xy_cov"]), axis1=1, axis2=2) / 2 + 0.002 ** 2) * np.where(one, 1.3, 1.0)
        mpp = _metres_per_px(ref.calib, uv, z)
        views[s].append(ViewTrack("contact", ref.calib, t, uv, ok, sync_sd_s=0.004, readout_max_s=0.0,
                                  px_sd=sd / mpp, theta=np.asarray(r["yaw"])))
    if tr_ref is not None:      # the resolver's colour naming can still swap partway: follow the anchor's track
        a, b = views[0][-1], views[1][-1]
        X = np.stack([np.asarray(R["robots"][q]["xy"], float) for q in range(2)], 1)
        flip = label_flips(t, X, np.stack([a.good, b.good], 1), [floor_track(tr_ref, tr_ref.meta["calib"], z)],
                           2 * ROBOT_RADIUS_M[wc])
        for f in ("uv", "good", "theta", "px_sd"):
            x, y = np.array(getattr(a, f)), np.array(getattr(b, f))     # copies: R keeps the resolver's naming
            x[flip], y[flip] = y[flip], x[flip]
            setattr(a, f, x), setattr(b, f, y)
    # kept, in slot order, whether or not a touch is found below: what the touch rule can be checked on later
    flip = flip if tr_ref is not None else np.zeros(len(t), bool)
    sw = lambda x: np.where(flip.reshape((-1,) + (1,) * (x.ndim - 1)), x[:, ::-1], x)
    getattr(out, "contacts", []).append(dict(gap=np.asarray(gap, float), t=t, sizes=np.asarray(R["sizes"], float),
                             xy=sw(np.stack([np.asarray(R["robots"][q]["xy"], float) for q in range(2)], 1)),
                             yaw=sw(np.stack([np.asarray(R["robots"][q]["yaw"], float) for q in range(2)], 1)),
                             ok=sw(np.stack([np.asarray(R["robots"][q]["ok"], bool) for q in range(2)], 1))))
    # the impact: the time the two boxes touch after a time they were apart
    sizes = np.asarray(R["sizes"])
    ok = np.asarray(R["robots"][0]["ok"]) & np.asarray(R["robots"][1]["ok"])
    sep = np.array([_box_gap(R["robots"][0]["xy"][k], R["robots"][0]["yaw"][k], sizes[0],
                             R["robots"][1]["xy"][k], R["robots"][1]["yaw"][k], sizes[1]) if ok[k] else np.nan
                    for k in range(len(t))])
    found = pick_touch(t, sep, ok, gap)
    if found is None:
        X = [np.asarray(R["robots"][q]["xy"]) for q in range(2)]
        stacked = np.linalg.norm(X[0] - X[1], axis=1) < 0.45 * (min(sizes[0][:2]) + min(sizes[1][:2]))
        closest = f"boxes {100 * np.nanmin(sep):.0f} cm apart at closest; " if ok.any() else ""
        return why(f"never resolved touching ({closest}both robots sure in {int(ok.sum())} of {len(t)} times; one on "
                   f"top of the other, which boxes on the floor cannot describe, in {int(np.nansum(stacked))})")
    if found[0] > found[2] or (t[ok & (t > found[2])] <= found[2] + 0.1).all():
        return why("no sure positions more than 0.1 s after first touch")
    # closer than about a third of a robot length the two blobs start to run together at the resolver's
    # scale and the robots read a centimetre or two off (the striker slows down that never happened):
    # those last frames of the approach are left out of the before-contact fit
    near = (t < found[2]) & (sep < 0.3 * float(np.mean(sizes[:, 0])))
    for s in range(2):
        views[s][-1].good[near] = False
    return found


def pick_touch(t: np.ndarray, sep: np.ndarray, ok: np.ndarray, gap: tuple[float, float]
               ) -> tuple[float, float, float] | None:
    """The touch that belongs to a hit: (last apart before it, where the after-hit segment starts, first touch),
    from the box gap sep (m) at the resolver's times t, ok where both robots are sure. None when they never
    touch. They can touch, part and meet again inside the window: the hit's touch is the one nearest the
    tracker's contact gap."""
    touch = np.flatnonzero(ok & (sep < 0.02))
    if not touch.size:
        return None
    apart = ok & (sep >= 0.02)
    runs = np.split(touch, [j for j in range(1, len(touch)) if apart[touch[j - 1]:touch[j]].any()])
    k = min(runs, key=lambda r: max(gap[0] - t[r[-1]], t[r[0]] - gap[1], 0.0))[0]
    before = np.flatnonzero(apart[:k])
    lo = float(t[before[-1]]) if before.size else float(gap[0])
    return lo, after_contact(t, sep, ok, float(t[k]), lo, float(gap[1])), float(t[k])


def after_contact(t: np.ndarray, sep: np.ndarray, ok: np.ndarray, t_touch: float, lo: float, t_end: float,
                  max_contact_s: float = 0.35) -> float:
    """Where a hit's after-hit segment starts, given the box gap sep (m) at the resolver's times t: the
    first sure time after the touch with the boxes apart again, or the tracker's own contact end t_end when
    the resolver never sees them part. A contact longer than max_contact_s (fit_hit's limit for one
    impact) is a shove after the hit, whose result shows from first touch on: the segment starts there."""
    part = np.flatnonzero(ok & (t > t_touch) & (sep >= 0.02))
    hi = float(t[part[0]]) if part.size else max(t_end, t_touch)
    return t_touch if hi - lo > max_contact_s else hi


def impact_window(gap: tuple[float, float], touch: tuple[float, float, float] | None) -> tuple[float, float]:
    """Where the impact can be: up to first touch when the contact was resolved, not up to where the
    after-hit segment starts. The audio offset is set from clicks inside these windows, so a window
    stretched to when the robots part loosens it and moves every hit's click."""
    return (gap[0], touch[2]) if touch else gap


def touch_time(gap: tuple[float, float], touch: tuple[float, float, float]) -> tuple[float, float]:
    """The impact time through_contact found, as the (mean, sd) fit_hit draws it from: evenly between the
    last frame the boxes were apart and the first they touched."""
    a, b = impact_window(gap, touch)
    return 0.5 * (a + b), max(b - a, 1e-3) / np.sqrt(12)


def _box_gap(p0, yaw0, s0, p1, yaw1, s1) -> float:
    """Distance between two robots' floor footprints (oriented rectangles), negative when they overlap."""
    def corners(p, yaw, sz):
        c, s_ = np.cos(yaw), np.sin(yaw)
        x, y = np.array([1, 1, -1, -1]) * sz[0] / 2, np.array([1, -1, -1, 1]) * sz[1] / 2
        return np.c_[p[0] + c * x - s_ * y, p[1] + s_ * x + c * y].astype(np.float32)
    A, B = corners(p0, yaw0, s0), corners(p1, yaw1, s1)
    def edge_pts(P):
        return np.concatenate([P[i] + np.linspace(0, 1, 12)[:, None] * (P[(i + 1) % 4] - P[i]) for i in range(4)])
    d = [cv2.pointPolygonTest(B, (float(x), float(y)), True) for x, y in edge_pts(A)] + \
        [cv2.pointPolygonTest(A, (float(x), float(y)), True) for x, y in edge_pts(B)]
    return float(-max(d))      # pointPolygonTest is positive inside: any point inside means overlap
