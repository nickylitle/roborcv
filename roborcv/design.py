"""Design numbers for a weight class, optionally against one kind of opponent, from every stored fight.

What a builder sizes parts to: the hits a robot takes (impulse per hit and the worst hit per fight), how
high it is launched, how often weapons and drives fail, and how long fights last. Read straight from the
results database, so the numbers follow the data as fights are added.

Rules, as in the analyses (docs/data/HOW_TO_USE.md): only valid hits with the names trusted (identity_p at
most 0.05) and no "not valid" note; a hit whose change is unresolved is an upper limit (its p95), and
quantiles treat it as one (reverse Kaplan-Meier), not as zero and not as its limit; failures are events
with probability 0.5 or more. Intervals bootstrap whole robot-fights."""
from __future__ import annotations

import json
import re
import sqlite3

import numpy as np

from .uncertainty import beta_interval

FAILURES = ("weapon_down", "drive_down", "immobile")
FINISHES = ("KO", "TKO", "TO")


def _family(name: str, wiki=None) -> tuple[str, str]:
    from . import archetype
    a = archetype.lookup(name, wiki)
    return a.family, a.kind


_key = lambda s: re.sub(r"[^a-z0-9]", "", (s or "").lower())


def _tone_owners(con) -> dict:
    """fight_id -> [(plateau Hz, robot key)] for tones owned at p > 0.9 given the tone is a weapon."""
    hz = {(f, l): h for f, l, h in con.execute("SELECT fight_id, label, plateau_hz FROM weapons")}
    out: dict = {}
    try:
        rows = con.execute("SELECT fight_id, label, robot, p, p_background FROM weapon_owners").fetchall()
    except sqlite3.OperationalError:
        return out
    for fid, lab, robot, p, pb in rows:
        if hz.get((fid, lab)) and p / max(1e-9, 1 - (pb or 0)) > 0.9:
            out.setdefault(fid, []).append((hz[(fid, lab)], _key(robot)))
    return out


def _slot_by_tone(fid, evidence_json, tone_owner, names) -> int | None:
    """The slot whose owned tone matches the falling tone (within 6%, octaves folded), if exactly one."""
    heard = [float(m.group(1)) for e in json.loads(evidence_json or "[]") if e.get("source") == "audio"
             for m in [re.search(r"~(\d+(?:\.\d+)?) Hz", e.get("text", ""))] if m]
    owners = {o for f in heard for ph, o in tone_owner.get(fid, []) if any(abs(f * k / ph - 1) < 0.06 for k in (1, 2, 0.5))}
    if len(owners) != 1:
        return None
    o = owners.pop()
    hit = [s for (f, s), n in names.items() if f == fid and n == o]
    return hit[0] if hit else None


def _boot(values_by_unit: list, stat, n: int = 400, seed: int = 0) -> tuple[float, float, float]:
    """stat over all units, and its 90% interval resampling whole units (robot-fights). A resample whose
    stat falls among the limits is below every measured value; an end that lands there is NaN."""
    if not values_by_unit:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    flat = lambda units: np.concatenate(units) if units else np.zeros((0, 2))
    est = stat(flat(values_by_unit))
    idx = rng.integers(0, len(values_by_unit), (n, len(values_by_unit)))
    reps = [stat(flat([values_by_unit[i] for i in row])) for row in idx]
    with np.errstate(invalid="ignore"):
        ends = np.percentile(np.where(np.isnan(reps), -np.inf, reps), (5, 95))
    lo, hi = np.where(np.isfinite(ends), ends, np.nan)
    return float(est), float(lo), float(hi)


def robot_fights(con: sqlite3.Connection, weight: int, vs: str | None = None, family=_family) -> list[dict]:
    """One dict per robot per fight at this weight, with the opponent's family; vs keeps only robot-fights
    whose opponent's family or kind (e.g. "vertical", "undercutter") matches."""
    out, cache = [], {}
    rows = con.execute("SELECT fight_id, slot0, slot1, winner_slot, win_method, duration_s FROM fights "
                       "WHERE weight_class=?", (int(weight),)).fetchall()   # read first: hold no lock while looking up
    for fid, a, b, ws, wm, dur in rows:
        for s, (me, opp) in enumerate(((a, b), (b, a))):
            if opp not in cache:
                cache[opp] = family(opp)
            fam, kind = cache[opp]
            if vs and vs.lower() not in (str(fam).lower(), str(kind).lower()):
                continue
            out.append(dict(fight_id=fid, slot=s, robot=me, opponent=opp, opp_family=fam, opp_kind=kind,
                            won=None if ws is None else int(ws == s), win_method=wm, duration_s=dur))
    return out


def _taken(con, rfs: list, name: str) -> list:
    """Per robot-fight, (value, unresolved) rows for quantity `name` over this robot's usable hits: the
    median, or for an unresolved change its p95, which is then only an upper limit."""
    keys = {(r["fight_id"], r["slot"]) for r in rfs}
    got: dict = {k: [] for k in keys}
    for fid, slot, p50, p95, notes, valid, ip in con.execute(
            "SELECT q.fight_id, q.slot, q.p50, q.p95, q.notes, h.valid, h.identity_p FROM quantities q "
            "JOIN hits h ON h.hit_id = q.hit_id WHERE q.name = ? AND q.slot IS NOT NULL", (name,)):
        if (fid, slot) not in got or not valid or (ip is not None and ip > 0.05) or "not valid" in (notes or ""):
            continue
        cens = "unresolved" in (notes or "")
        v = p95 if cens else p50
        if v is not None and np.isfinite(v):
            got[(fid, slot)].append((float(v), float(cens)))
    return [np.array(got[k], float).reshape(-1, 2) for k in sorted(keys)]


def usable_hits(con, name: str, weight: int | None = None, robot: str | None = None) -> np.ndarray:
    """Rows of (value, is_limit) for quantity `name` over every usable hit, of one weight class or robot
    (its BrettZone clean name) if given."""
    rfs = [dict(fight_id=fid, slot=s) for fid, wc, *clean in con.execute(
               "SELECT fight_id, weight_class, slot0_clean, slot1_clean FROM fights") for s in range(2)
           if weight in (None, wc) and robot in (None, clean[s])]
    return np.concatenate([np.zeros((0, 2)), *_taken(con, rfs, name)])


def censored_quantile(rows: np.ndarray, q: float) -> float:
    """Quantile q (0 to 100) of values some of which are only upper limits (rows of value, is_limit):
    reverse Kaplan-Meier. NaN when the quantile falls among the limits."""
    if len(rows) == 0:
        return np.nan
    x, d = -rows[:, 0], rows[:, 1] == 0
    o = np.lexsort((~d, x))
    x, d = x[o], d[o]
    S = np.cumprod(np.where(d, 1 - 1 / (len(x) - np.arange(len(x))), 1.0))
    k = np.flatnonzero(d & (S <= q / 100.0))
    return float(-x[k[0]]) if len(k) else np.nan


def _worst(rows: np.ndarray) -> np.ndarray:
    """The largest hit of a robot-fight; an upper limit only when every hit is one."""
    res = rows[rows[:, 1] == 0]
    return np.array([[res[:, 0].max(), 0.0]] if len(res) else [[rows[:, 0].max(), 1.0]])


def design_numbers(con: sqlite3.Connection, weight: int, vs: str | None = None, family=_family) -> dict:
    """What a robot of this weight class (lb) takes in a fight, from the results database: hits, launches,
    failures, fight lengths. vs: only against this archetype family. Each number is (value, low, high), a
    90% interval from resampling whole fights; NaN when there is no data."""
    rfs = robot_fights(con, weight, vs, family)
    fights = {r["fight_id"] for r in rfs}
    out = dict(weight=int(weight), vs=vs or "any", fights=len(fights), robot_fights=len(rfs))
    if not rfs:
        return out
    imp = _taken(con, rfs, "impulse")
    with_hits = [x for x in imp if len(x)]
    q = lambda p: (lambda v: censored_quantile(v, p))
    out["hits"] = sum(len(x) for x in imp)
    out["unresolved_share"] = float(np.concatenate(with_hits)[:, 1].mean()) if with_hits else np.nan
    out["impulse_per_hit"] = {f"p{p}": _boot(with_hits, q(p)) for p in (50, 90, 99)}
    worst = [_worst(x) for x in with_hits]
    out["worst_hit_per_fight"] = {f"p{p}": _boot(worst, q(p)) for p in (50, 90)}
    dv = [x for x in _taken(con, rfs, "dv") if len(x)]
    out["dv_per_hit"] = {f"p{p}": _boot(dv, q(p)) for p in (50, 90)}
    lh = [x for x in _taken(con, rfs, "launch_height") if len(x)]
    out["launch_height"] = dict(launched_fights=len(lh), p90=_boot(lh, q(90)) if lh else (np.nan,) * 3)
    # failures: events tied to this robot, probability 0.5 or more. Audio weapon_down events carry no
    # robot: they are given to the robot that owns the falling tone (as in the analyses' load_common.py)
    keys = {(r["fight_id"], r["slot"]) for r in rfs}
    names = {(r["fight_id"], r["slot"]): _key(r["robot"]) for r in rfs}
    tone_owner = _tone_owners(con)
    seen = {k: set() for k in FAILURES}
    for fid, slot, kind, ev in con.execute(
            "SELECT fight_id, slot, kind, evidence_json FROM events WHERE probability >= 0.5 AND kind IN (%s)"
            % ",".join("?" * len(FAILURES)), FAILURES):
        if slot is None and kind == "weapon_down":
            slot = _slot_by_tone(fid, ev, tone_owner, names)
        if (fid, slot) in keys:
            seen[kind].add((fid, slot))
    n = len(rfs)
    out["failure_rate"] = {k: beta_interval(len(v), n) for k, v in seen.items()}
    decided = [r for r in rfs if r["won"] is not None]
    lost_finish = sum(1 for r in decided if r["won"] == 0 and r["win_method"] in FINISHES)
    out["lost_by_finish"] = beta_interval(lost_finish, len(decided))
    out["win_rate"] = beta_interval(sum(r["won"] for r in decided), len(decided))
    per_fight = {r["fight_id"]: r for r in rfs}.values()
    dur = np.array([r["duration_s"] for r in per_fight if r["duration_s"]])
    out["duration_s"] = dict(p50=float(np.median(dur)) if len(dur) else np.nan,
                             p90=float(np.percentile(dur, 90)) if len(dur) else np.nan,
                             finish_share=float(np.mean([r["win_method"] in FINISHES for r in per_fight])))
    return out


def format_numbers(d: dict) -> str:
    """design_numbers as text for people."""
    low = lambda v: f"{v:.3g}" if np.isfinite(v) else "below the limits"
    f = lambda t, u="": f"{t[0]:.3g}{u} [{low(t[1])}, {t[2]:.3g}]" if np.isfinite(t[0]) else "n/a"
    r = lambda t: f"{t[0]:.0%} [{t[1]:.0%}, {t[2]:.0%}]" if np.isfinite(t[0]) else "n/a"
    lines = [f"{d['weight']} lb against {d['vs']}: {d['fights']} fights, {d['robot_fights']} robot-fights"]
    if not d["robot_fights"]:
        return lines[0] + "\n(no fights)"
    ip, w = d["impulse_per_hit"], d["worst_hit_per_fight"]
    lines += [
        f"hits taken (usable): {d['hits']}, {d['unresolved_share']:.0%} unresolved (treated as upper limits)",
        f"impulse per hit, N s      p50 {f(ip['p50'])}  p90 {f(ip['p90'])}  p99 {f(ip['p99'])}",
        f"worst hit per fight, N s  p50 {f(w['p50'])}  p90 {f(w['p90'])}   <- size structure to this p90",
        f"velocity change, m/s      p50 {f(d['dv_per_hit']['p50'])}  p90 {f(d['dv_per_hit']['p90'])}",
        f"launched (low camera saw it) in {d['launch_height']['launched_fights']} robot-fights; "
        f"launch height p90 {f(d['launch_height']['p90'], ' m')}",
        "failures per robot-fight (probability >= 0.5): "
        + ", ".join(f"{k} {r(v)}" for k, v in d["failure_rate"].items()),
        f"lost by KO, TKO or tap-out {r(d['lost_by_finish'])}; won {r(d['win_rate'])}",
        f"fight length p50 {d['duration_s']['p50']:.0f} s, p90 {d['duration_s']['p90']:.0f} s; "
        f"{d['duration_s']['finish_share']:.0%} end in a finish",
        "intervals: 90%, resampling whole robot-fights; rates: Jeffreys",
    ]
    return "\n".join(lines)
