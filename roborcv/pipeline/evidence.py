"""The event stage of process_fight: every source's evidence of failures, launches and fight events."""
from __future__ import annotations

import numpy as np

from .. import events
from ..camera import backproject
from ..hits import ROBOT_RADIUS_M
from ..witness import launch_evidence
from .model import FightRun, floor_xy, reference_track


def gather_evidence(run: FightRun) -> list[events.Evidence]:
    """Votes for events from the commentary, the match record, the audio and the cameras. events.combine
    turns them into events."""
    rec, out, dur, post_s = run.rec, run.out, run.dur, run.post_s
    ev = events.transcript_evidence([l for l in rec.transcript if -2 <= l.get("t0", 0) <= dur + post_s], rec.names)
    ev += events.moment_evidence(rec.moments, rec.names)
    ev += events.stats_evidence(rec.win_method, rec.winner_slot, dur)
    if out.tones:
        ev += events.audio_evidence(out.tones, dur)
    if out.witnesses:
        ev += launch_evidence(list(out.witnesses.values()), out.heights)
    # higher and longer lifts are surer (a tracked piece of debris rarely stays on the other camera's ray).
    # The centroid alone cannot tell a throw from a robot stood on end: either way it is off the floor plane
    ev += [events.Evidence("vision", "launch", a_, s_, min(1.5, 0.8 + peak + (b_ - a_)),
                           f"{cams[0]} and {cams[1]}: centroid up {peak:.2f} m for {b_ - a_:.2f} s (their rays agree; "
                           f"thrown, or stood on end)") for a_, b_, s_, peak, cams in out.lifts]
    return ev + _track_evidence(run) if out.tracks else ev


def _track_evidence(run: FightRun) -> list[events.Evidence]:
    """Votes read from the reference track: stopped robots, fire, smoke, the house bot, drive sides."""
    rec, out, wc, floor_m, dur, z_nom = run.rec, run.out, run.wc, run.floor_m, run.dur, run.z_nom
    ev = []
    ref = reference_track(out)
    cal = ref.meta["calib"]
    xy = floor_xy(ref, cal, z_nom)
    good = ~ref.missing & np.isfinite(xy).all(2)
    # a robot held where it vanished (nothing has moved there since: a dead robot sunk into the
    # background) is still there and still: it counts as seen, at its last place, for contact and immobility
    xy_e, good_e = xy.copy(), good.copy()
    if ref.held is not None:
        for s_ in range(2):
            hold = ref.held[:, s_] & ~good[:, s_]
            if hold.any() and good[:, s_].any():
                last = np.maximum.accumulate(np.where(good[:, s_], np.arange(len(ref.t)), -1))
                use = hold & (last >= 0)
                xy_e[use, s_] = xy[last[use], s_]
                good_e[use, s_] = True
    sep = np.linalg.norm(xy_e[:, 0] - xy_e[:, 1], axis=1)
    contact = (sep < 2 * ROBOT_RADIUS_M[wc] + 0.15) | ref.merged.any(1)
    fire_slot = np.full(len(ref.t), -1)
    okf = np.isfinite(ref.fire_xy).all(1)
    if okf.any():
        # a burning robot is often lost (flames change its look): measure from where each robot was
        # last seen (up to 10 s), and give the fire to neither when it is not on or by a robot
        seen = good & np.isfinite(xy).all(2)
        last = np.full_like(xy, np.nan)
        for s_ in range(2):
            k = np.maximum.accumulate(np.where(seen[:, s_], np.arange(len(ref.t)), -1))
            fresh = (k >= 0) & (ref.t - ref.t[np.maximum(k, 0)] <= 10.0)
            last[fresh, s_] = xy[k[fresh], s_]
        fxy = backproject(cal.theta, ref.fire_xy[okf], 0.05, cal.cx, cal.cy)[:, :2]
        d = np.stack([np.linalg.norm(fxy - last[okf, s_], axis=1) for s_ in range(2)], 1)
        d = np.where(np.isfinite(d), d, np.inf)
        near = d.min(1) <= 2 * ROBOT_RADIUS_M[wc] + 0.3
        fire_slot[np.flatnonzero(okf)[near]] = d[near].argmin(1)
    hxy = np.full((len(ref.t), 2), np.nan)
    if ref.house_uv is not None:
        okh = np.isfinite(ref.house_uv).all(1)
        if okh.any():
            hxy[okh] = backproject(cal.theta, ref.house_uv[okh], 0.15, cal.cx, cal.cy)[:, :2]
    inside = (ref.t >= 0) & (ref.t <= dur)
    hev, house_active = events.house_bot_evidence(ref.t[inside], hxy[inside])
    contact = contact.copy()
    contact[inside] |= house_active                # while the house bot moves, robot motion may be pushed
    ev += events.vision_evidence(ref.t[inside], xy_e[inside], good_e[inside], ref.fire_px[inside],
                                 fire_slot[inside], contact[inside], floor_half_m=(floor_m[0] / 2, floor_m[1] / 2),
                                 wall_band_m=ROBOT_RADIUS_M[wc] + 0.15)
    ev += hev
    # one drive side down, read from the robots' paths over the whole fight (driveside.py): a vision vote
    # that also finds a side coming back, which the commentary rarely says
    try:
        from .. import archetype, driveside
        from ..behaviour import kinematics
        pos_, vel_ = kinematics(ref.t, xy, good & ~ref.merged, ref.held)
        width_ = [float(np.nanmedian(ref.footprint[:, s_, 1])) if np.isfinite(ref.footprint[:, s_, 1]).any()
                  else np.nan for s_ in range(2)]
        fight_ = dict(duration_s=dur, weight_class=wc, winner_slot=rec.winner_slot, win_method=rec.win_method)
        hit_t = [h["t"] for h in out.hits if h["result"].diagnostics.get("valid", True)]
        fams = tuple(archetype.lookup(n).family for n in rec.names)
        ev += driveside.evidence(driveside.fight_drive(fight_, ref.t, pos_, vel_, ref.merged, width_, hit_t, fams))
    except Exception as e:  # noqa: BLE001     # never lose a fight's events to this vote
        out.notes.append(f"drive sides not read ({type(e).__name__}: {e})")
    return ev
