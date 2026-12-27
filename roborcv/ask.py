"""Answer questions about a robot across all its fights. First question: weapon speed.

"What is the weapon RPM of X?"
  1. find every fight of X on BrettZone (tournament fight lists, cached),
  2. read only the audio of each fight (the small 360p proxy),
  3. find the weapon tone families in each fight,
  4. X's weapon is the family that recurs across X's fights (opponents change, X's weapon does not);
     with a single fight both candidates are reported,
  5. convert to RPM. The tone's fundamental is one revolution for a weapon with any imbalance; if the
     loudest tone is instead the blade pass of an N-tooth weapon, the true RPM is the reported one / N.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from . import audio as audio_mod
from . import config
from .events import dominant_fundamentals, tone_presence


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def find_robot_fights(bz, robot: str, weight_class: int | None = None, max_fights: int | None = None) -> list[dict]:
    """Every BrettZone fight of a robot, newest tournaments first."""
    want = _norm(robot)
    data = bz.tournaments()
    items = data.get("tournaments", data) if isinstance(data, dict) else data

    def date(it):       # the list comes in no date order; an event still open ends in year 0000
        if isinstance(it, str):
            return ""
        end = it.get("endTime") or "0"
        return it.get("createTime") or "" if end.startswith("0") else end
    ids = []
    for it in sorted(items, key=date, reverse=True):
        tid = it if isinstance(it, str) else (it.get("id") or it.get("tournamentID") or it.get("tournament_id"))
        if not tid:
            continue
        if weight_class and not re.search(rf"_{weight_class}lb_?$", str(tid)):      # one event is nhrl_mar26_12lb_
            continue
        ids.append(str(tid))
    out = []
    for tid in ids:
        try:
            fl = bz.tournament_fights(tid)
        except Exception:  # noqa: BLE001
            continue
        for f in fl.get("fights", []):
            names = [f.get("player1", ""), f.get("player2", "")]
            for slot, n in enumerate(names):
                if _norm(n) == want:
                    out.append(dict(tournament=tid, game=f["id"], slot=slot, robot=n, opponent=names[1 - slot]))
        if max_fights and len(out) >= max_fights:
            break
    return out[:max_fights] if max_fights else out


def control_fights(bz, robot_fights: list[dict], per_tournament: int = 3, max_total: int = 8) -> list[dict]:
    """Fights at the same tournaments that do not involve the robot (newest first)."""
    want = _norm(robot_fights[0]["robot"]) if robot_fights else ""
    out = []
    for tid in dict.fromkeys(f["tournament"] for f in robot_fights):
        try:
            fl = bz.tournament_fights(tid)
        except Exception:  # noqa: BLE001
            continue
        n = 0
        for f in fl.get("fights", []):
            names = [f.get("player1", ""), f.get("player2", "")]
            if want in (_norm(x) for x in names):
                continue
            out.append(dict(tournament=tid, game=f["id"], slot=None, robot=names[0], opponent=names[1]))
            n += 1
            if n >= per_tournament:
                break
        if len(out) >= max_total:
            break
    return out[:max_total]


@dataclass
class FightTones:
    tournament: str
    game: str
    opponent: str
    families: list[dict] = field(default_factory=list)     # f0, plateau stats, seconds present
    note: str = ""


def fight_weapon_tones(rec, audio_path: str, offset_s: float, duration_s: float, n_max: int = 2) -> list[dict]:
    """Weapon tone families of one fight: each with its full-speed (plateau) frequency and spread."""
    from .media import read_audio
    sr, x, ta = read_audio(audio_path, offset_s - 1.0, offset_s + duration_s + 2.0)
    spec, tones = audio_mod.weapon_tones(x, sr, ta - offset_s)
    fams = []
    grid = np.arange(0.0, duration_s, 0.1)
    f0s = dominant_fundamentals(tones, 0.0, duration_s, n_max=n_max)
    # each tone track counts for one family only, the one with the nearest harmonic (the stronger on a tie):
    # otherwise the faster weapon's tone also reads as the slower one at full speed
    home = [min((round(abs(np.log(np.median(tr.f) / (h * f0))), 3), i, h) for i, f0 in enumerate(f0s) for h in (1, 2, 3))[1:]
            for tr in tones] if f0s else []
    for i, f0 in enumerate(f0s):
        # every point of the fundamental (or of h x fundamental, divided back) near this family
        pts = []
        for tr, (fam, h) in zip(tones, home):
            r = tr.f / (h * f0)
            m = (r > 0.6) & (r < 1.15) & (tr.t >= 0) & (tr.t <= duration_s)
            if fam == i and m.sum() >= 3:
                pts.append(tr.f[m] / h)
        if not pts:
            continue
        f = np.concatenate(pts)
        # full speed: the top of the distribution (spin-ups, sags under load and spin-downs sit below)
        top = f[f >= np.percentile(f, 75)]
        on = tone_presence(tones, f0, grid).sum() * 0.1
        fams.append(dict(f0_hz=float(f0), full_hz=float(np.median(top)), full_lo_hz=float(np.percentile(top, 5)),
                         full_hi_hz=float(np.percentile(top, 95)), seconds_on=float(on), n_points=int(len(f))))
    return fams


def attribute(per_fight: list[FightTones], rel_tol: float = 0.12) -> list[dict]:
    """Group tone families across fights; the robot's own weapon is the group present in the most
    fights. Harmonic relations (x2, /2) are folded so a fight that only caught the 2nd harmonic joins."""
    cands = []
    for i, ft in enumerate(per_fight):
        for fam in ft.families:
            cands.append((i, fam))
    groups: list[dict] = []
    for i, fam in sorted(cands, key=lambda c: -c[1]["seconds_on"]):
        f = fam["full_hz"]
        # the nearest group, not the first one in reach
        near = min(((abs(np.log(f * k / g["ref_hz"])), j, k) for j, g in enumerate(groups) for k in (1.0, 2.0, 0.5)
                    if abs(f * k / g["ref_hz"] - 1.0) < rel_tol), key=lambda c: c[0], default=None)
        if near is None:
            groups.append(dict(ref_hz=f, fights={i: dict(fam, folded=1.0)}, raw={i: [f]}))
            continue
        _, j, k = near
        g = groups[j]
        if i not in g["fights"]:
            g["fights"][i] = dict(fam, full_hz=f * k, full_lo_hz=fam["full_lo_hz"] * k,
                                  full_hi_hz=fam["full_hi_hz"] * k, folded=k)
        g["raw"].setdefault(i, []).append(f)
    groups.sort(key=lambda g: (-len(g["fights"]), -sum(x["seconds_on"] for x in g["fights"].values())))
    return groups


def _in_fight(ft: FightTones, hz: float, rel_tol: float = 0.03) -> bool:
    return any(abs(f["full_hz"] * k / hz - 1.0) < rel_tol for f in ft.families for k in (1.0, 2.0, 0.5))


def rpm_answer(robot: str, per_fight: list[FightTones], controls: list[FightTones] | None = None,
               n_boot: int = 2000, seed: int = 1, max_control_rate: float = 0.3,
               teeth: int | None = None) -> dict:
    """controls: fights at the same events without this robot. A tone that also shows up there is the
    arena (fans, lights, other machines) or a common weapon speed, not this robot's weapon.
    teeth: weapon tooth count if known. One tooth sounds once per revolution (tooth and imbalance
    together), so the lowest of its tones is the rotation."""
    groups = attribute(per_fight)
    n_f = len(per_fight)
    res = dict(robot=robot, fights_analysed=n_f, fights_with_tones=sum(bool(f.families) for f in per_fight))
    controls = list(controls or [])
    if controls:
        res["control_fights"] = len(controls)
        kept, env = [], []
        for g in groups:
            rate = sum(_in_fight(c, g["ref_hz"]) for c in controls) / len(controls)
            g["control_rate"] = rate
            (env if rate >= max_control_rate else kept).append(g)
        res["background_tones"] = [dict(hz=round(g["ref_hz"], 1), rpm_equiv=round(g["ref_hz"] * 60),
                                        in_control_fights=f"{g['control_rate']:.0%}") for g in env]
        groups = kept
    if not groups:
        res["answer"] = ("no weapon tone specific to this robot found"
                         + (" (every tone also appears in fights without it)" if controls else ""))
        return res
    rng = np.random.default_rng(seed)

    def summarise(g):
        vals = np.array([x["full_hz"] for x in g["fights"].values()])
        med = float(np.median(vals))
        if len(vals) > 1:
            boot = np.median(rng.choice(vals, (n_boot, len(vals))), axis=1)
            lo, hi = np.percentile(boot, [5, 95])
        else:
            x = next(iter(g["fights"].values()))
            lo, hi = x["full_lo_hz"], x["full_hi_hz"]
        return dict(hz=med, hz_lo=float(lo), hz_hi=float(hi), rpm=med * 60, rpm_lo=float(lo) * 60,
                    rpm_hi=float(hi) * 60, fights=len(vals),
                    per_fight={f"{per_fight[i].tournament}/{per_fight[i].game} v {per_fight[i].opponent}":
                               round(x["full_hz"] * 60) for i, x in g["fights"].items()})

    g0 = groups[0]
    low = [i for i, fs in g0["raw"].items() if any(abs(2 * f / g0["ref_hz"] - 1.0) < 0.12 for f in fs)]
    if low and len(low) >= max(2, len(g0["fights"]) / 2):
        if teeth:   # any weapon repeats once per revolution (imbalance): the lowest octave is the rotation
            g0["ref_hz"] /= 2
            for x in g0["fights"].values():
                for k in ("full_hz", "full_lo_hz", "full_hi_hz"):
                    x[k] /= 2
            res["octave_note"] = (f"a tone one octave lower is in {len(low)} of {len(g0['fights'])} fights: "
                                  "it is the rotation and the louder one its second harmonic")
        else:
            res["octave_note"] = (f"a tone one octave lower is in {len(low)} of {len(g0['fights'])} fights: "
                                  "if it is the rotation, the RPM is half")
    best = summarise(g0)
    res["weapon"] = best
    res["other_tones"] = [summarise(g) for g in groups[1:3]]
    if n_f > 1 and best["fights"] >= max(2, int(0.6 * n_f)):
        res["attribution"] = f"tone present in {best['fights']} of {n_f} fights: this robot's weapon"
    elif n_f > 1:
        res["attribution"] = (f"most common tone, but only in {best['fights']} of {n_f} fights: "
                              "attribution uncertain")
    else:
        res["attribution"] = "one fight only: the tone could belong to either robot"
    if teeth == 1:
        res["assumption"] = "one tooth: one pulse per revolution, so RPM = 60 x tone frequency"
    elif teeth:
        res["assumption"] = (f"{teeth} teeth: if the tone is the imbalance (once per revolution) RPM = 60 x f; "
                             f"if it is the blade pass ({teeth} per revolution) RPM = 60 x f / {teeth}")
        res["rpm_if_blade_pass"] = round(best["rpm"] / teeth)
    else:
        res["assumption"] = ("tooth count unknown: RPM taken as 60 x tone frequency (one revolution per cycle); "
                             "if the tone is the blade pass of an N-tooth weapon, divide by N")
    if controls:
        res["attribution"] += (f"; seen in {groups[0]['control_rate']:.0%} of {len(controls)} fights without it")
    res["answer"] = (f"{robot}: weapon about {best['rpm']:.0f} RPM "
                     f"(90% interval {best['rpm_lo']:.0f} to {best['rpm_hi']:.0f}) at full speed, from "
                     f"{best['fights']} fight(s). {res['attribution']}.")
    return res
