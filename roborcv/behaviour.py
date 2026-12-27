"""Driving behaviour of each robot in a processed fight, from the exported floor tracks.

One fight: fight_behaviour(export dir) reads summary.json and the best-tracked high camera's track,
puts both robots on the floor (metres, origin at the cage centre) and measures how each one drove:
speed, closing on the opponent, time near it, wall use, cage control, and for every valid hit who was
driving at whom, how fast, and where the opponent sat in each robot's own heading frame.
Many fights: pool(outbox) keeps the newest export of each fight and writes driving.csv (a row per
robot per fight) and driving_hits.csv (a row per robot per valid hit); summary_text() compares
winners with losers and weapon families.

Positions are the blob centroid at a nominal height, so a robot in the air reads a little off its
floor spot. A number that rests on too little clean track is NaN, never a guess.
"""
from __future__ import annotations

import csv
import glob
import json
import os
from pathlib import Path

import numpy as np

from .config import event_key

GAP_S = 0.25        # longest gap in a robot's track that is bridged by a straight line (s)
SPAN_S = 0.1        # velocity is the position change from this long before to this long after (s)
NEAR_M = 0.5        # centroids closer than this are "near" (m)
WALL_M = 0.3        # a centroid closer than this to a wall is "at the wall" (m)
MOVE = 0.3          # a velocity component toward the opponent above this is "closing" (m/s)
FAST = 1.0          # floor speed above this is "fast" (m/s)
MIN_S = 10.0        # a fight metric needs this many seconds of usable track (s)
PRE_S = 0.5         # the run-in to a hit: this long before first touch (s)
HIGH = ("Overhead-High", "Ceiling-High")
REPO = Path(__file__).resolve().parents[1]

FIGHT_METRICS = ("speed_p50", "speed_p90", "fast_share", "accel_p90", "closing_share", "retreat_share",
                 "closing_speed_p50", "near_share", "wall_share", "centre_share", "facing_share")
HIT_SUMS = ("initiated_share", "hit_speed_p50", "off_front_p50", "front_hit_share", "pinned_share")


def _wq(x, w, q: float) -> float:
    """Quantile q of x with weights w (seconds per frame); NaN values of x are left out."""
    k = np.isfinite(x) & (w > 0)
    if not k.any():
        return np.nan
    i = np.argsort(x[k])
    c = np.cumsum(w[k][i])
    return float(x[k][i][min(np.searchsorted(c, q * c[-1]), k.sum() - 1)])


def _share(mask, known, w, min_s: float = MIN_S) -> float:
    """Share of the known time (weights w, seconds) in which mask holds; NaN under min_s of known time."""
    tot = float(w[known].sum())
    return float(w[known & mask].sum() / tot) if tot >= min_s else np.nan


def _wall_dist(pos, floor_m):
    """Distance from each position (..., 2) to the nearest wall (m). The floor is centred on the origin."""
    return np.min(np.asarray(floor_m, float) / 2 - np.abs(pos), axis=-1)


def kinematics(t, xy, clean, held=None, gap_s: float = GAP_S, span_s: float = SPAN_S):
    """Positions and velocities to measure from.

    t (F,) seconds; xy (F, 2, 2) floor metres per slot; clean (F, 2) frames whose position is trusted;
    held (F, 2) frames where the tracker lost a robot that had not moved (it is put where it was last
    seen). Gaps up to gap_s are bridged by a straight line, longer ones stay NaN.
    Returns pos (F, 2, 2) in m and vel (F, 2, 2) in m/s. vel is the position change over t +- span_s,
    and is NaN where either end is unknown."""
    t = np.asarray(t, float)
    F = len(t)
    pos = np.full((F, 2, 2), np.nan)
    vel = np.full((F, 2, 2), np.nan)
    a = np.clip(np.searchsorted(t, t - span_s - 1e-9), 0, F - 1)
    b = np.clip(np.searchsorted(t, t + span_s + 1e-9, "right") - 1, 0, F - 1)
    for s in range(2):
        k = np.asarray(clean)[:, s] & np.isfinite(xy[:, s]).all(1)
        p = np.where(k[:, None], xy[:, s], np.nan)
        if held is not None and k.any():             # a held robot stays at its last clean position
            last = np.maximum.accumulate(np.where(k, np.arange(F), -1))
            h = np.asarray(held)[:, s] & ~k & (last >= 0)
            p[h] = p[last[h]]
            k = k | h
        idx = np.flatnonzero(k)
        if len(idx) < 2:
            continue
        j = np.searchsorted(idx, np.arange(F))
        before, after = idx[np.clip(j - 1, 0, len(idx) - 1)], idx[np.clip(j, 0, len(idx) - 1)]
        inside = (np.arange(F) >= idx[0]) & (np.arange(F) <= idx[-1])
        fill = k | (inside & (t[after] - t[before] <= gap_s))
        for c in range(2):
            pos[fill, s, c] = np.interp(t[fill], t[idx], p[idx, c])
        dt = t[b] - t[a]
        ok = (dt >= span_s) & np.isfinite(pos[a, s, 0]) & np.isfinite(pos[b, s, 0]) & np.isfinite(pos[:, s, 0])
        vel[ok, s] = (pos[b[ok], s] - pos[a[ok], s]) / dt[ok, None]
    return pos, vel


def _toward(pos, vel, s):
    """Component of robot s's velocity along the line to the other robot (m/s, positive = closing)."""
    o = pos[:, 1 - s] - pos[:, s]
    d = np.linalg.norm(o, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (vel[:, s] * o).sum(1) / np.where(d > 1e-6, d, np.nan)


def _bearing(pos, heading, s):
    """Where the other robot sits in robot s's own frame (rad, 0 = dead ahead, +-pi = behind)."""
    o = pos[:, 1 - s] - pos[:, s]
    return np.angle(np.exp(1j * (np.arctan2(o[:, 1], o[:, 0]) - heading[:, s])))


def drive_metrics(t, pos, vel, floor_m, merged=None, heading=None, t0: float = -np.inf, t1: float = np.inf):
    """Whole-fight driving numbers for both robots, from kinematics() output, over t0 <= t <= t1.

    floor_m: (L, W) of the cage floor in metres. merged (F,) frames where the two blobs are one (the
    robots are touching): they count as near. heading (F, 2) rad, the direction each robot's front
    points on the floor, NaN where not known. Returns two dicts (slot 0, slot 1):
      track_s            seconds of usable position for this robot
      pair_s             seconds with both robots' positions
      speed_p50/p90      floor speed (m/s)
      fast_share         share of track time above 1 m/s
      accel_p90          size of the velocity change rate (m/s^2), 90th percentile; hits are in it
      closing_share      share of pair time driving at the opponent (toward component > 0.3 m/s)
      retreat_share      share of pair time driving away from it (< -0.3 m/s)
      closing_speed_p50  median toward component while closing (m/s)
      near_share, near_s time with centroids within 0.5 m or blobs merged, out of pair + merged time
      wall_share         share of track time within 0.3 m of a wall
      centre_share       share of pair time closer to the cage centre than the opponent
      heading_s          seconds with the front known and both positions
      facing_share       share of that time with the opponent within 45 degrees of the front
    Time shares weight each frame by its duration, so a 30 fps stretch counts the same as a 60 fps one."""
    t = np.asarray(t, float)
    F = len(t)
    w = np.clip(np.gradient(t), 0, 0.1) if F > 1 else np.zeros(F)
    w = np.where((t >= t0) & (t <= t1), w, 0.0)
    have = np.isfinite(pos).all(2)
    pair = have.all(1)
    dist = np.linalg.norm(pos[:, 0] - pos[:, 1], axis=1)
    touching = (np.zeros(F, bool) if merged is None else np.asarray(merged, bool)) & ~pair
    near = np.where(pair, dist < NEAR_M, touching)
    rc = np.linalg.norm(pos, axis=2)
    a = np.clip(np.searchsorted(t, t - SPAN_S - 1e-9), 0, F - 1)
    b = np.clip(np.searchsorted(t, t + SPAN_S + 1e-9, "right") - 1, 0, F - 1)
    out = []
    for s in range(2):
        sp = np.linalg.norm(vel[:, s], axis=1)
        moving = np.isfinite(sp)
        with np.errstate(invalid="ignore", divide="ignore"):
            acc = np.linalg.norm(vel[b, s] - vel[a, s], axis=1) / np.where(t[b] - t[a] >= SPAN_S, t[b] - t[a], np.nan)
        tw = _toward(pos, vel, s)
        tw_ok = np.isfinite(tw)
        enough = w[moving].sum() >= MIN_S
        r = dict(track_s=float(w[have[:, s]].sum()), pair_s=float(w[pair].sum()),
                 speed_p50=_wq(sp, w, 0.5) if enough else np.nan,
                 speed_p90=_wq(sp, w, 0.9) if enough else np.nan,
                 fast_share=_share(sp > FAST, moving, w),
                 accel_p90=_wq(acc, w, 0.9) if w[np.isfinite(acc)].sum() >= MIN_S else np.nan,
                 closing_share=_share(tw > MOVE, tw_ok, w), retreat_share=_share(tw < -MOVE, tw_ok, w),
                 closing_speed_p50=_wq(np.where(tw > MOVE, tw, np.nan), w, 0.5) if w[tw_ok].sum() >= MIN_S else np.nan,
                 near_share=_share(near, pair | touching, w), near_s=float(w[near].sum()),
                 wall_share=_share(_wall_dist(pos[:, s], floor_m) < WALL_M, have[:, s], w),
                 centre_share=_share(rc[:, s] < rc[:, 1 - s], pair, w),
                 heading_s=0.0, facing_share=np.nan)
        if heading is not None:
            bear = _bearing(pos, heading, s)
            hk = np.isfinite(bear)
            r["heading_s"] = float(w[hk].sum())
            r["facing_share"] = _share(np.abs(bear) < np.pi / 4, hk, w)
        out.append(r)
    return out


def hit_metrics(t, pos, vel, floor_m, hit_times, heading=None):
    """The run-in to each hit, a dict per hit per robot (slot 0 then slot 1 for each time in hit_times).

    A hit time is first touch. Velocities span +-0.1 s, so the run-in uses frames up to 0.1 s before it:
      toward         mean component of this robot's velocity at the opponent over the 0.4 s run-in (m/s)
      opp_toward     the same for the opponent
      initiator      1 if this robot was driving at the other harder by more than 0.3 m/s, 0 if the other
                     was, NaN if neither clearly or the run-in is not tracked
      speed_in       floor speed over the last 0.2 s before touch (m/s)
      bearing_deg    where the opponent sat in this robot's heading frame over the 0.5 s before touch
                     (0 = dead ahead, +-180 = behind, sign = turn direction in floor coordinates);
                     NaN unless the front is known there
      off_front_deg  the size of bearing_deg (0 to 180)
      wall_m         distance to the nearest wall at touch (m)
      at_wall        1 if within 0.3 m of a wall
      pinned         1 if at the wall and the opponent is further from that same wall (this robot is the
                     wall-side one)"""
    t = np.asarray(t, float)
    half = np.asarray(floor_m, float) / 2
    tw = [_toward(pos, vel, s) for s in range(2)]
    rows = []
    for th in hit_times:
        run = (t >= th - PRE_S) & (t <= th - SPAN_S + 1e-9)
        last = (t >= th - SPAN_S - 0.2) & (t <= th - SPAN_S + 1e-9)
        pre = (t >= th - PRE_S) & (t <= th + 1e-9)
        m = []
        for s in range(2):
            k = run & np.isfinite(tw[s])
            m.append(float(tw[s][k].mean()) if k.sum() >= 3 and np.ptp(t[k]) >= 0.1 else np.nan)
        for s in range(2):
            r = dict(t=float(th), slot=s, toward=m[s], opp_toward=m[1 - s], initiator=np.nan, speed_in=np.nan,
                     bearing_deg=np.nan, off_front_deg=np.nan, wall_m=np.nan, at_wall=np.nan, pinned=np.nan)
            d = m[s] - m[1 - s]
            if np.isfinite(d) and abs(d) > MOVE:
                r["initiator"] = float(d > 0)
            k = last & np.isfinite(vel[:, s, 0])
            if k.sum() >= 2:
                r["speed_in"] = float(np.linalg.norm(vel[k, s].mean(0)))
            if heading is not None:
                bear = _bearing(pos, heading, s)
                k = pre & np.isfinite(bear)
                if k.sum() >= 3:
                    r["bearing_deg"] = float(np.degrees(np.angle(np.exp(1j * bear[k]).mean())))
                    r["off_front_deg"] = abs(r["bearing_deg"])
            k = np.flatnonzero((t >= th - 0.3) & (t <= th + 1e-9) & np.isfinite(pos[:, s, 0]))
            if len(k):
                p = pos[k[-1], s]
                gap = half - np.abs(p)                     # distance to the nearer wall on each axis
                ax = int(np.argmin(gap))
                r["wall_m"] = float(gap[ax])
                r["at_wall"] = float(gap[ax] < WALL_M)
                q = pos[k[-1], 1 - s]
                if np.isfinite(q).all():                   # same wall: measured on the side this robot is on
                    side = np.sign(p[ax]) or 1.0
                    r["pinned"] = float(r["at_wall"] and half[ax] - side * q[ax] > gap[ax])
            rows.append(r)
    return rows


def hit_summary(rows) -> dict:
    """One robot's hit rows pooled over a fight: counts, and shares/medians with their own counts."""
    col = lambda name: np.array([r[name] for r in rows], float) if rows else np.zeros(0)
    fin = lambda x: x[np.isfinite(x)]
    ini, pin, spd = fin(col("initiator")), fin(col("pinned")), fin(col("speed_in"))
    off = fin(col("off_front_deg")[col("initiator") == 1])     # an attack angle: only hits it drove in
    mean = lambda x: float(x.mean()) if len(x) else np.nan
    return dict(n_hits=len(rows), n_initiative=len(ini), initiated_share=mean(ini),
                hit_speed_p50=float(np.median(spd)) if len(spd) else np.nan,
                n_bearing=len(off), off_front_p50=float(np.median(off)) if len(off) else np.nan,
                front_hit_share=mean(off < 45.0), n_wall=len(pin), pinned_share=mean(pin))


def fill_from_contacts(t, xy, clean, windows, max_step_s: float = 0.1) -> int:
    """Put the contact resolver's positions (windows export, "contact@<t>.t/.xy/.ok": both robots on the
    floor through each contact, from all cameras) where the track has none: the robots merge into one blob
    at exactly the moments that matter (the run-in to a hit). xy (F, 2, 2) and clean (F, 2) are filled in
    place, by straight lines between the resolver's own frames no more than max_step_s apart.
    Returns the number of robot-frames filled."""
    t = np.asarray(t, float)
    n = 0
    # in a fixed order: where two contacts overlap, the first one fills the frame
    for k in sorted({f.rsplit(".", 1)[0] for f in windows.files if f.startswith("contact@")}):
        tc, xc, ok = windows[f"{k}.t"], windows[f"{k}.xy"], windows[f"{k}.ok"]
        for s in range(2):
            j = np.flatnonzero(ok[:, s] & np.isfinite(xc[:, s]).all(1))
            if len(j) < 2:
                continue
            i = np.flatnonzero(~clean[:, s] & (t >= tc[j[0]]) & (t <= tc[j[-1]]))
            if not len(i):
                continue
            nxt = np.clip(np.searchsorted(tc[j], t[i]), 1, len(j) - 1)
            close = tc[j][nxt] - tc[j][nxt - 1] <= max_step_s
            i = i[close]
            for a in range(2):
                xy[i, s, a] = np.interp(t[i], tc[j], xc[j, s, a])
            clean[i, s] = True
            n += len(i)
    return n


def heading_from_contacts(t, heading, windows, max_step_s: float = 0.1, agree_deg: float = 20.0,
                          min_frames: int = 5, memory_s: float = 1.0) -> int:
    """Fill blank headings (F, 2; floor frame, front known) through contacts from the contact resolver's
    box yaw ("contact@<t>.yaw"). A box yaw is an axis, not a front, and may lie along the robot's length
    or its width, so per robot and fight the offset between yaw and heading (mod 180 deg) is measured on
    frames that have both, and used only when at least min_frames exist and 70% of them agree within
    agree_deg. Each filled frame takes the half turn nearest the robot's heading at most memory_s
    before it (a robot does not turn round in a frame). Fills in place; returns robot-frames filled."""
    t = np.asarray(t, float)
    keys = sorted({f.rsplit(".", 1)[0] for f in windows.files if f.startswith("contact@")})
    if not keys:
        return 0
    tc = np.concatenate([windows[f"{k}.t"] for k in keys])
    yaw = np.concatenate([windows[f"{k}.yaw"] for k in keys])
    ok = np.concatenate([windows[f"{k}.ok"] for k in keys]) & np.isfinite(yaw)
    o = np.argsort(tc)
    tc, yaw, ok = tc[o], yaw[o], ok[o]
    j = np.clip(np.searchsorted(t, tc), 1, len(t) - 1)
    j = np.where(np.abs(t[j - 1] - tc) < np.abs(t[j] - tc), j - 1, j)           # nearest track frame
    near = np.abs(t[j] - tc) < 0.02
    n = 0
    for s in range(2):
        both = ok[:, s] & near & np.isfinite(heading[j, s])
        if both.sum() < min_frames:
            continue
        d = yaw[both, s] - heading[j[both], s]
        off = np.angle(np.exp(2j * d).mean()) / 2
        if np.mean(np.abs(np.angle(np.exp(2j * (d - off)))) / 2 < np.radians(agree_deg)) < 0.7:
            continue
        good = np.flatnonzero(ok[:, s])
        for i in np.flatnonzero(~np.isfinite(heading[:, s]) & (t >= tc[good[0]]) & (t <= tc[good[-1]])):
            k = good[np.argmin(np.abs(tc[good] - t[i]))]
            if abs(tc[k] - t[i]) > max_step_s:
                continue
            prev = np.flatnonzero(np.isfinite(heading[:i, s]) & (t[:i] >= t[i] - memory_s))
            if not len(prev):
                continue
            ax = yaw[k, s] - off
            ref = heading[prev[-1], s]
            heading[i, s] = ax + np.pi * np.round((ref - ax) / np.pi)        # the half turn nearest the last heading
            n += 1
    return n


def last_driven(t, vel, slot: int, t1: float, min_speed: float = 0.3, min_s: float = 0.3) -> float:
    """The last time robot `slot` was driving (floor speed above min_speed for min_s in a row) up to t1.
    A robot knocked out sits still for the 10 s count and often longer before it; measured past this
    time the loser's speed, closing and centre numbers say "dead", not how it drove. NaN if it never drove."""
    t = np.asarray(t, float)
    sp = np.linalg.norm(vel[:, slot], axis=1)
    go = np.isfinite(sp) & (sp > min_speed) & (t <= t1)
    last = np.nan
    run0 = None
    for i in range(len(t)):
        if go[i]:
            run0 = t[i] if run0 is None else run0
            if t[i] - run0 >= min_s:
                last = t[i]
        else:
            run0 = None
    return float(last)


def load_fight(export_dir, calib_root=None) -> dict | None:
    """The best-tracked high camera of one exported fight, on the floor. None when it has no summary, no
    high-camera track or no calibration for it. Returns dict(summary, fight, track, cal, t, pos, vel,
    heading (F, 2; floor frame, front known, else NaN), clean, contact_filled, heading_filled)."""
    from . import config
    from .camera import Calibration
    from .pipeline import floor_xy
    from .track import TrackResult

    d = Path(export_dir)
    if not (d / "summary.json").exists():
        return None
    S = json.loads((d / "summary.json").read_text(encoding="utf-8"))
    f = S["fight"]
    dur = float(f.get("duration_s") or np.inf)
    cals = Path(calib_root or REPO / "calibrations") / event_key(f["tournament_id"], f["cage"])
    best = None
    for p in sorted(glob.glob(str(d / "*.npz"))):
        if p.endswith("_witness.npz") or not any(p.endswith(h + ".npz") for h in HIGH):
            continue
        tr = TrackResult.load(p)
        if not ((cals / f"{tr.camera}.yaml").exists() or any(d.glob(f"*__{tr.camera}.calib.yaml"))) or len(tr.t) < 10:
            continue
        n = int((~tr.missing & ~tr.merged)[(tr.t >= 0) & (tr.t <= dur)].sum())
        if best is None or n > best[0]:
            best = (n, tr)
    if best is None:
        return None
    tr = best[1]
    zp = config.league()["priors"]["centroid_height_m"][int(f["weight_class"])]
    own = sorted(d.glob(f"*__{tr.camera}.calib.yaml"))      # the camera refitted to this fight, if exported
    cal = Calibration.load(own[0] if own else cals / f"{tr.camera}.yaml").scaled(tr.width, tr.height)
    xy = floor_xy(tr, cal, 0.5 * (zp["low"] + zp["high"]))
    clean = ~tr.missing & ~tr.merged & np.isfinite(xy).all(2)
    win = sorted(d.glob("*__windows.npz"))
    n_filled = fill_from_contacts(tr.t, xy, clean, np.load(win[0])) if win else 0
    pos, vel = kinematics(tr.t, xy, clean, tr.held)
    front = tr.meta.get("heading_front_rad")
    conf = tr.theta_conf if tr.theta_conf is not None else np.ones(clean.shape)
    heading = np.where(clean & np.isfinite(front) & (conf > 0.05), tr.theta, np.nan)   # as overlay.py reads it
    n_head = heading_from_contacts(tr.t, heading, np.load(win[0])) if win else 0
    return dict(summary=S, fight=f, track=tr, cal=cal, t=tr.t, pos=pos, vel=vel, heading=heading, clean=clean,
                contact_filled=n_filled, heading_filled=n_head)


def fight_behaviour(export_dir, calib_root=None, window=(0.0, np.inf)) -> dict | None:
    """Driving metrics of one exported fight, or None when it has no summary, no high-camera track or
    no calibration for it. window (s from the fight start) limits the driving and the hits to part of
    the fight, e.g. (0, 30) for the opening before damage builds up.
    Returns dict(fight, camera, robots [2 dicts], hits [rows])."""
    L = load_fight(export_dir, calib_root)
    if L is None:
        return None
    S, f, tr, cal, pos, vel, heading, clean = (L[k] for k in ("summary", "fight", "track", "cal", "pos", "vel",
                                                             "heading", "clean"))
    n_filled, n_head = L["contact_filled"], L["heading_filled"]
    dur = float(f.get("duration_s") or np.inf)
    # a fight won by knockout, TKO or tap-out is measured only up to the loser's last drive: after that
    # one robot is dead, and both robots' numbers would describe that, not their driving
    t_end = t_hits = dur
    if f.get("winner_slot") is not None and str(f.get("win_method", "")).upper() in ("KO", "TKO", "TO"):
        t_dead = last_driven(tr.t, vel, 1 - int(f["winner_slot"]), dur)
        if np.isfinite(t_dead):                     # the hit that ended it comes just after that last drive
            t_end, t_hits = min(dur, t_dead), min(dur, t_dead + 2.0)
    t_start, t_end, t_hits = float(window[0]), min(t_end, float(window[1])), min(t_hits, float(window[1]))
    robots = drive_metrics(tr.t, pos, vel, cal.floor_m, tr.merged.any(1), heading, t_start, t_end)
    valid = [h for h in S.get("hits", []) if h.get("valid") and max(0.0, t_start) <= h["t"] <= t_hits]
    hits = hit_metrics(tr.t, pos, vel, cal.floor_m, [h["t"] for h in valid], heading)
    def dv(h, s):
        """Robot s's median velocity change in hit h (NaN when not measured or not valid), and 1 when it is not
        resolved: then the change was too small to tell from none."""
        q = h["quantities"].get(f"slot{s}.dv") or {}
        note = q.get("notes") or ""
        if q.get("p50") is None or "not valid" in note:
            return np.nan, None
        return float(q["p50"]), int("unresolved" in note)

    arch = {i: a for i, a in enumerate(S.get("robots") or [])}
    in_fight = (tr.t >= 0) & (tr.t <= dur)
    for r in hits:
        h, s = valid[[x["t"] for x in valid].index(r["t"])], r["slot"]
        (mine, mine_un), (theirs, theirs_un) = dv(h, s), dv(h, 1 - s)
        r.update(hit_id=h.get("hit_id"), robot=f[f"slot{s}"], opponent=f[f"slot{1 - s}"],
                 dv_p50=mine, opp_dv_p50=theirs, identity_p=h.get("identity_p"),
                 dv_unresolved=mine_un, opp_dv_unresolved=theirs_un)
    fi = tr.meta.get("heading_front_info") or []      # how each front was decided (older exports: none)
    for s, r in enumerate(robots):
        a = arch.get(s) or {}
        r.update(slot=s, robot=f[f"slot{s}"], opponent=f[f"slot{1 - s}"], family=a.get("family", ""),
                 kind=a.get("kind", ""), won=(None if f.get("winner_slot") is None else int(f["winner_slot"] == s)),
                 measured_to_s=round(float(t_end), 1), contact_filled=int(n_filled), heading_filled=int(n_head),
                 front_from=(fi[s].get("front_from", "") if fi[s].get("ok") else "unknown") if s < len(fi) else "",
                 front_share=float(fi[s].get("front", np.nan)) if s < len(fi) else np.nan,
                 front_peak=float(fi[s].get("peak", np.nan)) if s < len(fi) else np.nan,
                 clean_share=float(clean[in_fight, s].mean()) if in_fight.any() else np.nan,
                 held_share=float(tr.held[in_fight, s].mean()) if tr.held is not None and in_fight.any() else 0.0,
                 **hit_summary([h for h in hits if h["slot"] == s]))
    return dict(fight=f, camera=tr.camera, robots=robots, hits=hits)


def _archetypes(path) -> dict:
    """robot name -> (family, kind) from the wiki archetype table, {} when it is not there."""
    if not Path(path).exists():
        return {}
    with open(path, newline="", encoding="utf-8") as fh:
        return {r["robot"]: (r["family"], r["kind"]) for r in csv.DictReader(fh)}


def newest_exports(outbox) -> dict:
    """fight_id -> export folder: the newest export of each fight under outbox that has a high camera's track."""
    newest = {}
    for sp in glob.glob(os.path.join(str(outbox), "*", "summary.json")):
        try:
            f = json.loads(Path(sp).read_text(encoding="utf-8"))["fight"]
        except (ValueError, KeyError, OSError):
            continue
        d = os.path.dirname(sp)
        if not any(p.endswith(h + ".npz") for p in os.listdir(d) for h in HIGH):
            continue
        if f["fight_id"] not in newest or f.get("processed_at", "") > newest[f["fight_id"]][0]:
            newest[f["fight_id"]] = (f.get("processed_at", ""), d)
    return {k: d for k, (_, d) in sorted(newest.items())}


def pool(outbox, out_dir=None, robots_csv=None, calib_root=None, window=(0.0, np.inf), suffix=""):
    """Every exported fight under outbox (the newest export of each fight), as rows for the two tables.
    With out_dir, also writes driving{suffix}.csv and driving_hits{suffix}.csv there. window: as in
    fight_behaviour. Returns (robot rows, hit rows)."""
    arch = _archetypes(robots_csv or REPO / "roborcv_data" / "stats" / "robots.csv")
    rows, hit_rows = [], []
    for fid, d in newest_exports(outbox).items():
        try:
            b = fight_behaviour(d, calib_root, window)
        except Exception as e:                      # one bad export must not stop the night's pooling
            print(f"skipped {d}: {type(e).__name__}: {e}")
            continue
        if b is None:
            continue
        f = b["fight"]
        head = dict(fight_id=fid, job=os.path.basename(d), weight=f["weight_class"], camera=b["camera"],
                    win_method=f.get("win_method"), duration_s=round(float(f.get("duration_s") or np.nan), 1))
        for r in b["robots"]:
            if r["family"] in ("", "unknown") and r["robot"] in arch:
                r["family"], r["kind"] = arch[r["robot"]]
            rows.append({**head, **r})
        for h in b["hits"]:
            me = b["robots"][h["slot"]]
            hit_rows.append({**head, "family": me["family"], "kind": me["kind"], "won": me["won"], **h})
    if out_dir is not None:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        for name, table in ((f"driving{suffix}.csv", rows), (f"driving_hits{suffix}.csv", hit_rows)):
            if table:
                with open(Path(out_dir) / name, "w", newline="", encoding="utf-8") as fh:
                    wr = csv.DictWriter(fh, list(table[0]))
                    wr.writeheader()
                    for r in table:
                        wr.writerow({k: (("" if np.isnan(v) else f"{v:.4g}") if isinstance(v, float) else v)
                                     for k, v in r.items()})
    return rows, hit_rows


def summary_text(rows, hit_rows) -> str:
    """Winners against losers on each metric (medians, and in how many fights the winner was the higher
    one), then medians by weapon family, then the hits. Every number carries its count."""
    val = lambda r, m: float(r[m]) if r.get(m) is not None else np.nan
    med = lambda x: (f"{np.median(x):7.2f}" if len(x) else "      -")
    fights = {}
    for r in rows:
        fights.setdefault(r["fight_id"], {})[r["won"]] = r
    pairs = [(v[1], v[0]) for v in fights.values() if 1 in v and 0 in v]
    L = [f"{len(fights)} fights, {len(rows)} robot-fights, {len(hit_rows) // 2} valid hits",
         "", "winner vs loser (medians over fights where both have the number)",
         f"{'metric':<18} {'winner':>7} {'loser':>7}   winner higher in"]
    for m in FIGHT_METRICS + HIT_SUMS:
        if m == "near_share":                       # the same number for both robots of a fight
            continue
        p = [(val(a, m), val(b, m)) for a, b in pairs]
        p = np.array([x for x in p if np.isfinite(x).all()]).reshape(-1, 2)
        L.append(f"{m:<18} {med(p[:, 0])} {med(p[:, 1])}   {int((p[:, 0] > p[:, 1]).sum())} of {len(p)} fights")
    fams = sorted({r["family"] or "unknown" for r in rows})
    L += ["", "by weapon family: median (robot-fights with the number)"]
    L.append(f"{'metric':<18} " + " ".join(f"{f[:13]:>13}" for f in fams))
    for m in FIGHT_METRICS + HIT_SUMS:
        cells = []
        for fam in fams:
            x = np.array([val(r, m) for r in rows if (r["family"] or "unknown") == fam])
            x = x[np.isfinite(x)]
            cells.append(f"{med(x).strip():>8} ({len(x):>2})")
        L.append(f"{m:<18} " + " ".join(cells))
    H = lambda name, sel=lambda h: True: np.array([val(h, name) for h in hit_rows if sel(h)])
    fin = lambda x: x[np.isfinite(x)]
    L += ["", "hits (a row per robot per valid hit)"]
    for label, sel in (("winners", lambda h: h["won"] == 1), ("losers", lambda h: h["won"] == 0)):
        # where the opponent sat off the front only means an attack angle when this robot drove in
        i, p = fin(H("initiator", sel)), fin(H("pinned", sel))
        o = fin(H("off_front_deg", lambda h: sel(h) and h.get("initiator") == 1))
        L.append(f"{label:<8} initiated {i.mean() if len(i) else np.nan:.2f} (n={len(i)})   driving in, opponent off the front, "
                 f"median {np.median(o) if len(o) else np.nan:.0f} deg (n={len(o)})   pinned at a wall "
                 f"{p.mean() if len(p) else np.nan:.2f} (n={len(p)})")
    measured = lambda h: h.get("initiator") == 1 and not h.get("dv_unresolved") and not h.get("opp_dv_unresolved")
    both = np.c_[H("dv_p50", measured), H("opp_dv_p50", measured)]
    both = both[np.isfinite(both).all(1)]
    L.append(f"the robot driving in took the smaller velocity change in {int((both[:, 0] < both[:, 1]).sum())} "
             f"of {len(both)} hits where both changes were measured")
    return "\n".join(L)
