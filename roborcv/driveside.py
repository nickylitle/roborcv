"""One side of a robot's drive down, and back up, from how it moves on the floor (exported tracks, no video).

A two-sided (tank) drive moves forward at v = (vL + vR) / 2 and turns at w = (vR - vL) / B. With one side
dead the robot can only pivot about that side: |v| = |w| B / 2, so every stretch of travel is a tight arc
of radius about B / 2 and it can no longer drive straight. Headings are too sparse and too often a half
turn out on real tracks to read v and w apart (HISTORY 7b), so the detector reads the path: how fast the
direction of travel turns at a given speed, i.e. the turn radius of each 0.3 s step of travel, in units
of the robot's half width. Which side is dead, whether the robot is upside down (that swaps the sides as
seen from above) and whether its front is known do not change a turn radius, so none of them is needed;
the price is that left and right are not told apart.

Centroid noise (about 1.5 cm) turns a slow straight step into an apparent tight turn, so each step is
judged by its likelihood under each state with that noise included: a slow step says little, a fast
straight one says a lot (a drive with one side dead cannot do it).

The whole fight is read at once by a hidden Markov model (both sides working; one side down, leaning
anticlockwise or clockwise; immobile), smoothed forward and backward, so a side may go down and come
back any number of times. The two one-side states stand for the way the pivots mostly turn (forward on
the working side turns one way, reverse the other), not for which side is dead. Steps in contact with the other robot, just after a hit, on a flickering track or with no
position say nothing. Meltybrains translate with no tank kinematics: they are not judged.
How far to trust it: docs/HISTORY.md, section 11b.
"""
from __future__ import annotations

import numpy as np

BIN_S = 0.3                 # one observation per this many seconds
SPAN_S = 0.15               # each step's travel is read from the position 0.3 s before, at and 0.3 s after it
MOVE = 0.2                  # a step faster than this is travel whose turn is read (m/s)
STILL = 0.08                # slower than this is standing still (m/s)
SIGMA_M = 0.015             # centroid noise per axis (m): residual of 0.6 s of track about a smooth path
NEAR_M = 0.45               # centroids closer than this are in contact (m)
AFTER_HIT_S = 1.0           # a hit throws the robot about for this long
JUMP_M = 0.12               # a frame-to-frame jump larger than this is the track flickering, not driving (m)
WIDTH_M = {3: 0.18, 12: 0.28, 30: 0.38}   # typical robot width when the track gives none
ABSTAIN = ("meltybrain", "multibot")   # no single tank drive to judge

# Prior on a travel step's true log10(turn radius / half width), per state. A working drive goes
# anywhere (two normals). One side down pivots on a radius near the half width (the centroid sits a
# little off the dead wheel) and cannot drive straight; a share of its steps are anything (slides,
# pushes). Fitted with the noise model on comfortable winners and on stretches the commentary calls
# one-side driving (HISTORY 11b).
X_GRID = np.linspace(-1.0, 3.0, 81)
BOTH = ((0.11, -0.35, 0.23), (0.89, 0.87, 0.66))      # (weight, mean, sd)
ONE_MU, ONE_SD, ONE_MIX = 0.15, 0.47, 0.9
# A pivot turns one way while the working side drives forward and the other way in reverse; drivers
# mostly drive forward, so a one-sided robot's tight steps lean one way (labelled stretches: median
# 69% one way against 60% for comfortable winners). Upside down, the lean flips.
TURN_Q = 0.7
TEMPER = 0.5                # steps of one robot are not independent (a driver's habits last seconds):
                            # each step's evidence counts this much
# States: both sides working; one side down, turning mostly anticlockwise; the same, clockwise; immobile.
# Share of steps that stand still / creep / travel in each
P_STEP = np.array([[0.35, 0.15, 0.50], [0.35, 0.15, 0.50], [0.35, 0.15, 0.50], [0.97, 0.025, 0.005]])
# chance per step of each change: a side fails rarely and comes back now and then; the lean flips when
# the robot is turned over or the driver changes habit
P_FAIL, P_RECOVER, P_FLIP, P_STOP, P_RESTART = 1e-3, 3e-3, 3e-3, 2e-4, 2e-3
MIN_S = 3.0                 # an interval shorter than this is not reported (s)
MIN_STEPS = 10              # nor one resting on fewer travel steps than this
MIN_TRAVEL = 20             # fewer travel steps than this in a fight: not judged


def _norm(x, mu, sd):
    return np.exp(-0.5 * ((x - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))


def observations(t, pos, other=None, merged=None, hit_times=(), t_end: float | None = None, bin_s: float = BIN_S):
    """One robot's steps through the fight.

    t (F,) s; pos (F, 2) floor m (NaN where unknown); other (F, 2) the other robot; merged (F,) frames in
    one blob with it. Returns grid times g (n,), step kind (n,: -1 says nothing, 0 still, 1 creeping,
    2 travel), speed (n,, m/s) and turn (n,, rad/s, the turn of the direction of travel; NaN unless travel)."""
    t = np.asarray(t, float)
    p = np.asarray(pos, float)
    t_end = float(t[-1]) if t_end is None else t_end
    g = np.arange(0.0, t_end, bin_s)
    n = len(g)
    kind, sp, turn = np.full(n, -1), np.full(n, np.nan), np.full(n, np.nan)
    if len(t) < 2 or n < 3:
        return g, kind, sp, turn

    def at(tt, q):              # position at times tt from the nearest frame within 0.05 s
        j = np.clip(np.searchsorted(t, tt), 1, len(t) - 1)
        j = np.where(np.abs(t[j - 1] - tt) < np.abs(t[j] - tt), j - 1, j)
        return np.where((np.abs(t[j] - tt) < 0.05)[:, None], q[j], np.nan)

    times = (g - 2 * SPAN_S, g, g + 2 * SPAN_S)
    P0, P, P1 = (at(tt, p) for tt in times)
    va, vb = (P - P0) / (2 * SPAN_S), (P1 - P) / (2 * SPAN_S)          # before and after each step
    sp = np.linalg.norm(0.5 * (va + vb), axis=1)
    known = np.isfinite(sp)
    kind[known] = np.where(sp[known] < STILL, 0, np.where(sp[known] < MOVE, 1, 2))
    tr = kind == 2
    turn[tr] = np.angle(np.exp(1j * (np.arctan2(vb[tr, 1], vb[tr, 0]) - np.arctan2(va[tr, 1], va[tr, 0])))) / (2 * SPAN_S)
    # contact and the moments after a hit say nothing about the drive: the robot is pushed or thrown
    busy = np.zeros(n, bool)
    for tt in times:
        if other is not None:
            busy |= np.linalg.norm(at(tt, p) - at(tt, np.asarray(other, float)), axis=1) < NEAR_M
        if merged is not None:
            busy |= np.asarray(merged, bool)[np.clip(np.searchsorted(t, tt), 0, len(t) - 1)]
    for h in hit_times:
        busy |= (g >= h - 2 * SPAN_S) & (g <= h + AFTER_HIT_S)
    # a track that flickers between two blobs makes tight "turns" out of nothing: a step whose frames
    # jump further than any drive moves in one frame says nothing either
    jump = np.r_[0.0, np.linalg.norm(np.diff(p, axis=0), axis=1)]
    big = np.flatnonzero(np.nan_to_num(jump) > JUMP_M)
    if len(big):
        lo, hi = np.searchsorted(t, times[0]), np.searchsorted(t, times[2], "right")
        busy |= np.searchsorted(big, hi) > np.searchsorted(big, lo)
    kind[busy] = -1
    turn[busy] = np.nan
    return g, kind, sp, turn


def travel_likelihood(sp, turn, width_m: float):
    """Likelihood of each travel step's measured turn (n,) under a working drive and under a pivot, (n, 2).
    The true turn rate is speed / radius, with the radius from each one's prior; the measured one adds
    the centroid noise of the turn estimate, sqrt(6) sigma / (speed 0.3 s) / 0.3 s."""
    w_true = sp[:, None] / (10 ** X_GRID[None] * width_m / 2)
    sd = np.sqrt(6) * SIGMA_M / (sp * 2 * SPAN_S) / (2 * SPAN_S)
    a = np.abs(turn)[:, None]
    lik = _norm(a, w_true, sd[:, None]) + _norm(a, -w_true, sd[:, None])        # the turn's sign is not used
    both = sum(w * _norm(X_GRID, mu, s) for w, mu, s in BOTH)
    dx = X_GRID[1] - X_GRID[0]
    return np.c_[lik @ both * dx, lik @ _norm(X_GRID, ONE_MU, ONE_SD) * dx]


def emissions(kind, sp, turn, width_m: float):
    """Likelihood of each step under each state (n, 4): both working, one side down leaning anticlockwise,
    the same clockwise, immobile."""
    e = np.ones((len(kind), 4))
    for k in (0, 1, 2):
        e[kind == k] = P_STEP[:, k]
    tr = kind == 2
    if tr.any():
        both, pivot = travel_likelihood(sp[tr], turn[tr], width_m).T
        ccw = turn[tr] > 0
        lean = [np.where(ccw, 2 * TURN_Q, 2 * (1 - TURN_Q)), np.where(ccw, 2 * (1 - TURN_Q), 2 * TURN_Q)]
        e[tr] *= np.c_[both, *(ONE_MIX * pivot * q + (1 - ONE_MIX) * both for q in lean), both]
        e[tr] /= e[tr].max(1, keepdims=True)
    return e ** TEMPER


def smooth(e, start=(0.98, 0.005, 0.005, 0.01)):
    """Forward-backward over the whole fight: P(state | every step) (n, 4)."""
    k = len(start)
    A = np.array([[1 - P_FAIL - P_STOP, P_FAIL / 2, P_FAIL / 2, P_STOP],
                  [P_RECOVER, 1 - P_RECOVER - P_FLIP - P_STOP, P_FLIP, P_STOP],
                  [P_RECOVER, P_FLIP, 1 - P_RECOVER - P_FLIP - P_STOP, P_STOP],
                  [P_RESTART / 2, P_RESTART / 4, P_RESTART / 4, 1 - P_RESTART]])
    n = len(e)
    a = np.zeros((n, k))
    c = np.zeros(n)
    p = np.asarray(start, float)
    for i in range(n):
        a[i] = p * e[i]
        c[i] = a[i].sum()
        a[i] /= c[i]
        p = a[i] @ A
    b = np.ones(k)
    post = np.zeros((n, k))
    for i in range(n - 1, -1, -1):
        post[i] = a[i] * b
        post[i] /= post[i].sum()
        b = A @ (e[i] * b) / c[i]
    return post


def intervals(g, p, seen, min_s: float = MIN_S, level: float = 0.5, min_steps: int = 1):
    """Runs where p (n,) exceeds level, from the first to the last step that saw something (seen, (n,)):
    across a stretch with no evidence the smoothing only interpolates, so the run's edges there mean
    nothing. Runs shorter than min_s or seen on fewer than min_steps steps are left out. Returns [(t_start, t_end, mean p)]."""
    out = []
    on = np.diff(np.r_[0, (p > level).astype(int), 0])
    for a, b in zip(np.flatnonzero(on == 1), np.flatnonzero(on == -1)):
        k = a + np.flatnonzero(seen[a:b])
        if len(k) >= min_steps and g[k[-1]] + BIN_S - g[k[0]] >= min_s:
            out.append((float(g[k[0]]), float(g[k[-1]] + BIN_S), float(p[k[0]:k[-1] + 1].mean())))
    return out


def detect(t, pos, other=None, merged=None, width_m: float = 0.28, hit_times=(), t_end: float | None = None,
           family: str = "") -> dict:
    """One robot's drive through a fight. Returns dict:
      judged       False when the robot has no tank drive to judge or too little travel to judge it
      why          the reason when not judged
      travel_steps steps of travel whose turn was read
      down         [(t_start, t_end, probability)] one side down (probability: mean over the interval)
      immobile     [(t_start, t_end, probability)]
      first_lost_s start of the first one-side interval (NaN if none)
      recovered_s  the first travel step after it that reads as both sides working (NaN if none)
      down_s       expected seconds with one side down; down_share the same over the fight's length
      p_down       the largest smoothed probability of one side down
      g, post      the step times and P(both working, one side down, immobile) (n, 3), smoothed"""
    g, kind, sp, turn = observations(t, pos, other, merged, hit_times, t_end)
    r = dict(judged=False, why="", travel_steps=int((kind == 2).sum()), down=[], immobile=[], first_lost_s=np.nan,
             recovered_s=np.nan, down_s=np.nan, down_share=np.nan, p_down=np.nan, g=g, post=None)
    if family in ABSTAIN:
        r["why"] = f"{family}: no tank drive to judge"
        return r
    if r["travel_steps"] < MIN_TRAVEL:
        r["why"] = f"{r['travel_steps']} steps of travel clear of the other robot (needs {MIN_TRAVEL})"
        return r
    p4 = smooth(emissions(kind, sp, turn, width_m))
    post = np.c_[p4[:, 0], p4[:, 1] + p4[:, 2], p4[:, 3]]
    down = intervals(g, post[:, 1], kind == 2, min_steps=MIN_STEPS)
    r.update(judged=True, post=post, down=down, immobile=intervals(g, post[:, 2], kind >= 0),
             down_s=float(post[:, 1].sum() * BIN_S), down_share=float(post[:, 1].mean()), p_down=float(post[:, 1].max()))
    if down:
        r["first_lost_s"] = down[0][0]
        back = np.flatnonzero((g >= down[0][1]) & (kind == 2) & (post[:, 0] > 0.5))
        if len(back):
            r["recovered_s"] = float(g[back[0]])
    return r


def fight_drive(fight: dict, t, pos, vel, merged, width=(np.nan, np.nan), hit_times=(), families=("", "")) -> list[dict]:
    """Both robots of one fight, from the floor tracks (behaviour.load_fight: t, pos and vel (F, 2, 2),
    merged (F, 2)). width: each robot's footprint width (m), NaN for the weight class's typical one.
    A fight won by KO, TKO or tap-out is judged up to the loser's last drive: the winner's victory spins
    after it are not driving. Returns detect()'s dict per slot, plus judged_to_s."""
    from .behaviour import last_driven
    dur = float(fight.get("duration_s") or t[-1])
    t_end = dur
    if fight.get("winner_slot") is not None and str(fight.get("win_method", "")).upper() in ("KO", "TKO", "TO"):
        t_dead = last_driven(t, vel, 1 - int(fight["winner_slot"]), dur)
        t_end = min(dur, t_dead + 2.0) if np.isfinite(t_dead) else dur
    out = []
    for s in range(2):
        w = width[s] if np.isfinite(width[s]) and width[s] > 0.05 else WIDTH_M.get(int(fight["weight_class"]), 0.28)
        r = detect(t, pos[:, s], pos[:, 1 - s], np.asarray(merged)[:, s], w, hit_times, t_end, families[s])
        r["judged_to_s"] = t_end
        out.append(r)
    return out


def _families(robots_csv) -> dict:
    """robot name -> weapon family from the wiki archetype table ("multibot" when its weapon row says so)."""
    import csv
    from pathlib import Path
    if not Path(robots_csv).exists():
        return {}
    with open(robots_csv, newline="", encoding="utf-8") as fh:
        return {r["robot"]: _family(r) for r in csv.DictReader(fh)}


def _family(r: dict) -> str:
    """Weapon family of one archetype row ("multibot" when its weapon row says so), "" when there is none."""
    return "multibot" if "multi" in (r.get("weapon_text") or "").lower() else r.get("family") or ""


def fight_drive_side(export_dir, calib_root=None, families: dict | None = None) -> dict | None:
    """Drive sides of both robots in one exported fight (no video). None when behaviour.load_fight has no
    track for it. Returns dict(fight, robots [detect() dict per slot, with robot, opponent, family])."""
    from .behaviour import load_fight
    L = load_fight(export_dir, calib_root)
    if L is None:
        return None
    f, tr = L["fight"], L["track"]
    names = [f["slot0"], f["slot1"]]
    own = L["summary"].get("robots") or [{}, {}]            # the families the fight was processed with
    fam = [(families or {}).get(n) or _family(own[s]) for s, n in enumerate(names)]
    width = [float(np.nanmedian(tr.footprint[:, s, 1])) if np.isfinite(tr.footprint[:, s, 1]).any() else np.nan
             for s in range(2)]
    hits = [h["t"] for h in L["summary"].get("hits", []) if h.get("valid")]
    res = fight_drive(f, L["t"], L["pos"], L["vel"], tr.merged, width, hits, fam)
    for s, r in enumerate(res):
        r.update(slot=s, robot=names[s], opponent=names[1 - s], family=fam[s], opp_family=fam[1 - s])
    return dict(fight=f, robots=res)


def evidence(results) -> list:
    """events.Evidence (vision, drive_down) for each one-side interval of fight_drive()'s results, so the
    intervals can be combined with the commentary's claims (events.combine)."""
    from .events import Evidence
    # strength 1 + 2 (p - 0.5): with the vision weight and the events prior, an interval alone reads as an
    # event of about P, the detector's measured precision (75 to 80% against commentary, 7 Dec)
    return [Evidence("vision", "drive_down", a, s, 1.0 + 2.0 * (p - 0.5),
                     f"travels only on tight arcs (one drive side down) from {a:.1f} to {b:.1f} s, P={p:.2f}")
            for s, r in enumerate(results) for a, b, p in r["down"]]


def pool(outbox, out_csv=None, robots_csv=None, calib_root=None) -> list[dict]:
    """Every exported fight under outbox (newest export of each): a row per robot per fight. With out_csv,
    writes them there. Intervals are written "start-end:probability", separated by spaces."""
    import csv
    from pathlib import Path
    from .behaviour import REPO, newest_exports
    fams = _families(robots_csv or REPO / "roborcv_data" / "stats" / "robots.csv")
    span = lambda iv: " ".join(f"{a:.1f}-{b:.1f}:{p:.2f}" for a, b, p in iv)
    rows = []
    for fid, d in newest_exports(outbox).items():
        try:
            res = fight_drive_side(d, calib_root, fams)
        except Exception as e:                      # one bad export must not stop the pooling
            print(f"skipped {d}: {type(e).__name__}: {e}")
            continue
        if res is None:
            continue
        f = res["fight"]
        for r in res["robots"]:
            rows.append(dict(fight_id=fid, job=Path(d).name, weight=f["weight_class"], robot=r["robot"],
                             opponent=r["opponent"], family=r["family"], opp_family=r["opp_family"],
                             won=None if f.get("winner_slot") is None else int(f["winner_slot"] == r["slot"]),
                             win_method=f.get("win_method"), duration_s=round(float(f.get("duration_s") or np.nan), 1),
                             judged_to_s=round(r["judged_to_s"], 1), judged=int(r["judged"]), why=r["why"],
                             travel_steps=r["travel_steps"], n_down=len(r["down"]), first_lost_s=r["first_lost_s"],
                             recovered_s=r["recovered_s"], down_s=r["down_s"], down_share=r["down_share"],
                             p_down=r["p_down"], down=span(r["down"]), immobile=span(r["immobile"])))
    if out_csv is not None and rows:
        Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
        with open(out_csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, list(rows[0]))
            w.writeheader()
            for r in rows:
                w.writerow({k: (("" if np.isnan(v) else f"{v:.4g}") if isinstance(v, float) else v)
                            for k, v in r.items()})
    return rows
