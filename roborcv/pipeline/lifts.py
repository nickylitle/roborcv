"""Robots lifted off the floor, seen by two high cameras."""
from __future__ import annotations

import numpy as np

from ..camera import Calibration, rodrigues
from ..hits import drop_robot
from ..track import TrackResult
from .model import FightResult

FLIGHT_SURE_M = 0.15  # a flight arc this high, seen by two low cameras, counts as a throw without the lift detector


def _rays(cal: Calibration, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from ..camera import undistort_normalized
    xu, yu = undistort_normalized(cal.theta, uv, cal.cx, cal.cy)
    d = np.stack([xu, yu, np.ones_like(xu)], 1) @ rodrigues(cal.theta[3:6])
    return cal.center, d / np.linalg.norm(d, axis=1, keepdims=True)


def triangulate(A: TrackResult, B: TrackResult, s: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Robot s seen cleanly by two cameras on one clock: (times, 3D centroid where the two rays pass
    closest, how far apart the rays pass). A robot in the air is off the floor plane that a single camera
    has to assume; two cameras find its height."""
    j = np.clip(np.searchsorted(B.t, A.t), 1, len(B.t) - 1)
    j = np.where(np.abs(B.t[j - 1] - A.t) < np.abs(B.t[j] - A.t), j - 1, j)
    clean = lambda T, i: ~T.missing[i, s] & ~T.merged[i, s] & np.isfinite(T.uv[i, s]).all(1)
    ok = clean(A, slice(None)) & clean(B, j) & (np.abs(B.t[j] - A.t) < 0.6 / 60)
    if not ok.any():
        return np.zeros(0), np.zeros((0, 3)), np.zeros(0)
    C1, d1 = _rays(A.meta["calib"], A.uv[ok, s])
    C2, d2 = _rays(B.meta["calib"], B.uv[j[ok], s])
    w0 = C1 - C2
    b, dd, e = (d1 * d2).sum(1), (d1 * w0).sum(1), (d2 * w0).sum(1)
    den = np.maximum(1.0 - b * b, 1e-9)
    P1 = C1 + ((b * e - dd) / den)[:, None] * d1
    P2 = C2 + ((e - b * dd) / den)[:, None] * d2
    return A.t[ok], 0.5 * (P1 + P2), np.linalg.norm(P1 - P2, axis=1)


def high_lifts(out: "FightResult", min_rise_m: float = 0.10, max_miss_m: float = 0.05) -> list[tuple]:
    """Lifts seen by the anchor and another high camera together: each robot's centroid rises more than
    min_rise_m above where it usually rides while the two cameras' rays still meet (pass within
    max_miss_m). Same form as witness.launches: (t_start, t_end, slot, peak rise, cameras)."""
    if out.anchor not in out.tracks:
        return []
    A, res = out.tracks[out.anchor], []
    for cam, B in out.tracks.items():
        # a camera whose clock could not be matched to the anchor's sees the robot somewhere else at the
        # same clock time, and the two rays can then meet off the floor: no lift from it
        if cam == out.anchor or len(B.t) < 2 or "video_lag_s" not in B.meta:
            continue
        for s_ in range(2):
            t, X, miss = triangulate(A, B, s_)
            meet = miss < max_miss_m
            if meet.sum() < 30:
                continue
            rise = X[:, 2] - np.median(X[meet, 2])
            idx = np.nonzero((rise > min_rise_m) & meet)[0]
            for g in np.split(idx, np.nonzero(np.diff(t[idx]) > 0.1)[0] + 1) if len(idx) else []:
                if len(g) >= 3:
                    res.append((float(t[g[0]]), float(t[g[-1]]), s_, float(rise[g].max()), [out.anchor, cam]))
    return res


def flag_launches(out: "FightResult", min_p: float = 0.5, pad_s: float = 1.0, loose_s: float = 3.0) -> None:
    """A robot thrown into the air moves out of the floor plane, so a floor-plane fit of that hit is
    wrong in an unknown direction. Hits near a launch that the evidence supports are marked invalid
    (kept and shown, never pooled), except how high it flew: the low cameras measure that off the floor. Near means within pad_s of a lift the cameras saw, or within loose_s
    of a commentary or AI-moment claim that no seen lift explains (their times are loose). One event can
    gather several throws over 15 s, and the robots are on the floor in between."""
    rec = out.record
    launches = [e for e in out.events if e.kind == "launch" and e.probability >= min_p]

    def near(h_t, e):
        seen = [x.t for x in e.evidence if x.source == "vision"]
        loose = [x.t for x in e.evidence if x.source != "vision" and all(abs(x.t - v) > loose_s for v in seen)]
        if not seen and not loose:
            return e.t_start - pad_s <= h_t <= e.t_end + pad_s
        return any(abs(h_t - v) <= pad_s for v in seen) or any(abs(h_t - c) <= loose_s for c in loose)

    for h in out.hits:
        for e in launches:
            if near(h["t"], e):
                why = (f"launch of {rec.names[e.slot] if e.slot is not None else 'a robot'} at {e.t_start:.1f} s "
                       f"(p {e.probability:.2f}): airborne, floor-plane fit not valid")
                flown = h["result"].diagnostics.get("flight", {})
                for slot in ([e.slot] if e.slot is not None else [0, 1]):   # the robot that stayed down still counts
                    if f"slot{slot}" not in flown:                         # its flight was fitted: measured in 3-D
                        drop_robot(h["result"], slot, why, keep=("launch_height", "ke_launch"))
