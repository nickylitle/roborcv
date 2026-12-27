"""Turn headings to each robot's front."""
from __future__ import annotations

import numpy as np

from ..track import TrackResult
from .model import floor_xy

FRONT_SURE = 0.65         # share of driving (or attacking) one way along the axis that makes that end the front


def forward_heading(tr: TrackResult, z: float, min_speed: float = 0.8, span_s: float = 0.1) -> list[dict]:
    """Turn each robot's heading from its look template's arbitrary zero to the robot's front, in place.

    A robot drives along its heading, so the direction it travels at speed fixes the axis to within a half
    turn, and the end it mostly drives (at the other robot) with is its front. The axis is the peak of the
    travel-minus-heading angle over the fight, not its mean: a robot knocked sideways, sliding or crabbing on
    a damaged drive spreads that angle widely (Larg v Supernova: the mean put Larg's front 14 degrees off,
    the peak 5, against 139 hand-labelled frames). The half second after a jump in velocity (a hit) is left
    out. One turn per look template holds for the whole fight: against the labels, both robots' template
    offsets held within a few degrees through Larg's four flips (a left-right symmetric robot looks the same
    upside down) and Supernova's 40 s upside down; a robot whose underside looks different gets a second
    template (headings(looks=2)) and that its own turn. So does a stretch where the robots' labels were
    swapped: its headings were read off the other tracker slot's templates. Without a clear peak (chance would
    give one as high in under 1% of fights) or a clear front, the heading stays relative: turns and spin rates
    only, no front.
    Sets tr.meta["heading_front_rad"] (F, 2): the turn applied, nan where the front is unknown."""
    F = len(tr.t)
    turn_f = np.full((F, 2), np.nan)
    tr.meta["heading_front_rad"] = turn_f
    out = [dict(ok=False, n=0) for _ in range(2)]
    if tr.theta is None or F < 10:
        return out
    xy = floor_xy(tr, tr.meta["calib"], z)
    t = tr.t
    dt = float(np.median(np.diff(t)))
    clean = ~tr.missing & ~tr.merged & np.isfinite(xy).all(2)
    k = max(1, int(round(span_s / dt)))
    i = np.arange(k, F - k)
    a, b = i - k, i + k
    grid = np.radians(np.arange(0.0, 180.0, 1.0))
    for s in range(2):
        v = np.full((F, 2), np.nan)
        v[i] = (xy[b, s] - xy[a, s]) / (t[b] - t[a])[:, None]
        sp = np.linalg.norm(v, axis=1)
        jump = np.zeros(F, bool)                    # a velocity change no drive makes in 0.2 s: a hit, a knock
        dv = np.linalg.norm(v[2 * k:] - v[:-2 * k], axis=1)
        jump[k:F - k][np.nan_to_num(dv) > 2.5] = True
        slide = np.zeros(F, bool)
        for j in np.flatnonzero(jump):
            slide[j:j + int(0.6 / dt)] = True
        chord = sp[i] * (t[b] - t[a])
        straight = np.linalg.norm(xy[i, s] - 0.5 * (xy[a, s] + xy[b, s]), axis=1) < 0.25 * chord + 0.02
        use = (clean[a, s] & clean[b, s] & clean[i, s] & np.isfinite(tr.theta[i, s]) & (t[b] - t[a] < 3 * k * dt)
               & (sp[i] > min_speed) & straight & ~slide[i])
        # each look template (top, underside) of each tracker slot has its own zero, so each gets its own turn
        # to the front: 0 and 1 are slot 0's two looks, 2 and 3 slot 1's
        lk = tr.look[:, s] if tr.look is not None else np.zeros(F, int)
        lk = np.where(lk >= 0, lk + 2 * tr.source[:, s], -1)
        per = []
        for look in range(4):
            r = dict(ok=False, n=0)
            per.append(r)
            idx = i[use & (lk[i] == look)]
            n = r["n"] = len(idx)
            if n < 30:
                continue
            d = np.arctan2(v[idx, 1], v[idx, 0]) - tr.theta[idx, s]
            dens = np.exp(8.0 * np.cos(2 * (d[:, None] - grid[None]))).sum(0)
            phi, peak = float(grid[int(np.argmax(dens))]), float(dens.max() / dens.mean())
            r["peak"] = peak
            if peak < 1 + 7 / np.sqrt(n):              # no clearer than chance: the axis is not known
                continue
            o = xy[idx, 1 - s] - xy[idx, s]
            dist = np.linalg.norm(o, axis=1)
            attack = np.isfinite(dist) & (dist < 1.5) & ((v[idx] * o).sum(1) > 0.7 * sp[idx] * dist)
            basis = attack if attack.sum() >= 10 else np.ones(n, bool)
            frac = float((np.cos(d[basis] - phi) > 0).mean())
            r.update(front=max(frac, 1 - frac), front_from="driving at the other robot" if attack.sum() >= 10 else "driving")
            if max(frac, 1 - frac) < FRONT_SURE:        # drove both ways about equally: the axis, not the front
                continue
            turn = phi + (0.0 if frac >= 0.5 else np.pi)
            turn_f[lk == look, s] = turn
            tr.theta[lk == look, s] += turn
            r.update(ok=True, turn_deg=float(np.degrees(turn) % 360))
        # a look left on its own zero cannot be mixed with the others: its headings are dropped, unless
        # none of them found its front, when the look seen most stays relative
        keep = [r["ok"] for r in per] if any(r["ok"] for r in per) else \
            [look == int(np.argmax(np.bincount(lk[lk >= 0], minlength=4))) for look in range(4)]
        for look in range(4):
            if not keep[look]:
                tr.theta[lk == look, s] = np.nan
        out[s] = dict(max(per, key=lambda r: (r["ok"], r["n"])),
                      looks=sum(per[k]["ok"] or per[k + 2]["ok"] for k in (0, 1)))
    return out
