"""Failure-mode events: evidence from vision, audio, BrettZone AI moments, announcer transcripts and
fight stats, combined per (kind, robot, time) into one probability.

Commentators and AI summaries are sometimes wrong, so each claim is one weighted vote. The weights
below are starting guesses in log-odds units and must be calibrated against hand-labelled fights;
every event keeps its full evidence list so nothing is hidden behind the number.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np
from scipy.ndimage import median_filter

KINDS = ("weapon_down", "drive_down", "immobile", "fire", "smoke", "battery", "knockout", "tap_out",
         "unstick", "launch", "flip", "pin", "stuck", "stuck_on_rail")

# log-odds weight per unit strength, by source
WEIGHTS = {"transcript": 1.2, "moment": 1.5, "vision": 2.0, "audio": 1.5, "stats": 3.0, "judges": 3.0}
PRIOR_LOGIT = -2.0
CLUSTER_S = 8.0
# one fire flickers in and out of view and one weapon can be heard as two tones: however many votes of these
# an event has, only the strongest counts
_COUNT_ONCE = {("vision", "fire"), ("audio", "weapon_down")}

_NO_SPIN_UP = (r"\b(can'?t|cannot|won'?t|couldn'?t|isn'?t|doesn'?t|not|never|unable to)\b[^.!?]{0,20}"
               r"\bspin(s|ning)? (it |back )?up\b")
_PATTERNS: dict[str, list[str]] = {
    "weapon_down": [
        r"\b(weapon|blade|drum|disc|disk|bar|spinner|beater|motor)\b[^.!?]{0,40}\b(down|dead|out|stopped|gone|done|died|seized|cooked|crispy|fried|toast)\b",
        r"\bgiven up the ghost\b", r"\b(not|isn'?t|no longer|stopped) spinning\b",
        r"\b(lost|losing|without) (its|their|the|her|his) (weapon|spinner|drum|blade)\b", r"\bno weapon\b",
        r"\bweapon (has )?(now )?stopped\b", _NO_SPIN_UP],
    "drive_down": [
        r"\b(drive|wheel|wheels|drivetrain|mobility|tread)\b[^.!?]{0,30}\b(down|dead|out|gone|lost|broken|failing|damaged|off)\b",
        r"\b(one|1) side of (the |their |its )?drive\b", r"\bonly (one|1) (side|wheel)\b",
        r"\b(can'?t|cannot|unable to) (drive|move|turn)\b", r"\bdriving in circles\b"],
    "immobile": [r"\b(not|isn'?t|no longer) moving\b", r"\bimmobil", r"\bdead in the water\b", r"\bhigh[- ]?cent"],
    "fire": [r"\bon fire\b", r"\bfire\b", r"\bflames?\b", r"\bburn(ing|s|t)?\b", r"\bablaze\b", r"\bignit", r"\bcombust"],
    "smoke": [r"\bsmok(e|ing|es|y)\b"],
    "battery": [r"\bbatter(y|ies)\b", r"\blipo\b"],
    "knockout": [r"\bcount(ed|ing)? (it |him |her |them )?out\b", r"\bcountdown\b", r"\b(ten|10)[- ]count\b",
                 r"\bknock(ed|s)? out\b"],
    "tap_out": [r"\btap(ped|s)? out\b"],
    "unstick": [r"\bun-?\s?stick"],
    "launch": [r"\blaunch", r"\bairtime\b", r"\bsent flying\b", r"\binto the (air|sky|roof)\b", r"\broof shot"],
    "flip": [r"\bflipp?(ed|ing)? (over|upside)\b", r"\bupside[- ]down\b", r"\binverted\b", r"\bself[- ]right"],
    "pin": [r"\bpin(ned|ning)?\b"],
    "stuck_on_rail": [r"\b(stuck|beached|hung up|high.centered|perched|caught)\b[^.]{0,25}\b(rail|rails|wall|side of the cage|lip)\b",
                      r"\bon (the|top of the) (rail|rails)\b"],
    "stuck": [r"\bstuck\b", r"\bwedged\b", r"\bhung up\b"],
}
_NEGATIONS: dict[str, list[str]] = {
    "weapon_down": [r"\bweapon (is )?(back|spinning|up to speed)\b",
                    r"^(?!.*" + _NO_SPIN_UP + r").*\bspin(s|ning)? (it |back )?up\b",
                    r"\bstill spinning\b", r"\bweapon('s| is) (still )?(working|alive|fine)\b"],
    "drive_down": [r"\bdriv(es|ing) (fine|well|great)\b", r"\bstill driving\b"],
    "immobile": [r"\bit'?s moving\b", r"\bshows? motion\b", r"\bmoving again\b", r"\bdrives? away\b"],
    "fire": [r"\b(not|isn'?t|wasn'?t|never|no longer|no) (really |actually )?(on |a |any )?(fire|flames?|burning)\b"],
}
# first words of robot names that commentators say all the time: such a robot goes by its full name only
_COMMON_WORDS = set("thats just very good lets little fight huge pretty under spin half full floor unstick knockout "
                    "thing self dead event count".split())
_MOMENT_KIND = {"fire": "fire", "knockout": "knockout", "stuck": "stuck", "launch": "launch", "flip": "flip",
                "tap_out": "tap_out", "pin": "pin", "self_right": "flip", "damage": None, "big_hit": None,
                "first_hit": None, "final_exchange": None, "comeback": None, "other": None}
# moment labels where the robot named is the one it happened to
_PASSIVE = re.compile(r"^(?!.*\bsends\b).*\b(pinned|thrown|launched|sent|tossed|propped|bounces|airborne|counted out)\b")


@dataclass
class Evidence:
    source: str
    kind: str
    t: float
    slot: int | None
    strength: float          # positive supports the event, negative argues against it
    text: str = ""


@dataclass
class Event:
    kind: str
    slot: int | None
    t_start: float
    t_end: float
    probability: float
    evidence: list[Evidence] = field(default_factory=list)

    def to_dict(self) -> dict:
        """The event and its evidence as plain values, ready for JSON."""
        return dict(kind=self.kind, slot=self.slot, t_start=self.t_start, t_end=self.t_end,
                    probability=self.probability,
                    evidence=[dict(source=e.source, kind=e.kind, t=e.t, slot=e.slot, strength=e.strength,
                                   text=e.text) for e in self.evidence])


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def _named(text: str, names: Sequence[str]) -> list[int]:
    """The slots a line mentions by bot name."""
    low = _norm(text)
    hits = []
    for k, n in enumerate(names):
        cands = {_norm(n)}
        first = re.split(r"[\s\-_(]+", n.strip())[0]
        if len(first) >= 4 and _norm(first) not in _COMMON_WORDS:
            cands.add(_norm(first))
        if any(c and c in low for c in cands):
            hits.append(k)
    return hits


def _who(text: str, names: Sequence[str]) -> int | None:
    """Slot mentioned in a line (by bot name), or None when neither or both are named."""
    hits = _named(text, names)
    return hits[0] if len(hits) == 1 else None


def transcript_evidence(lines: Iterable[dict], names: Sequence[str]) -> list[Evidence]:
    """Votes from the commentary. lines: dicts with "text" and "t0" (s). names: both robots, by slot.
    Strength -1 is a vote against ("still spinning")."""
    out = []
    last_slot, last_t = None, -1e9
    for ln in lines:
        text = ln.get("text", "")
        t = float(ln.get("t0", 0.0))
        low = text.lower()
        named = _named(text, names)
        slot = named[0] if len(named) == 1 else None
        if not named and t - last_t < 15.0:
            slot = last_slot            # follow-up to the most recent named line ("that motor", "it's on fire")
        for kind, pats in _PATTERNS.items():
            if any(re.search(p, low) for p in pats):
                neg = any(re.search(p, low) for p in _NEGATIONS.get(kind, []))
                out.append(Evidence("transcript", kind, t, slot, -1.0 if neg else 1.0, text))
            elif any(re.search(p, low) for p in _NEGATIONS.get(kind, [])):
                out.append(Evidence("transcript", kind, t, slot, -1.0, text))
        if len(named) == 1:
            last_slot, last_t = slot, t
    return out


def moment_evidence(moments: Iterable[dict], names: Sequence[str]) -> list[Evidence]:
    """Votes from BrettZone's marked moments: dicts with kind, t (s), label and player."""
    out = []
    for m in moments:
        kind = _MOMENT_KIND.get(m.get("kind", ""), None)
        if kind is None:
            continue
        label = m.get("label", "")
        # the moment's "player" is the actor. A label usually names the robot it happened to, but one that
        # names the actor ("X LAUNCHES TPU", "X WINS BY KO") is about the other robot, unless it says that
        # the actor was thrown itself. A flamethrower at work is not its own robot on fire
        slot, actor = _who(label, names), m.get("player")
        if actor is not None:
            actor = int(actor)
            if kind in ("launch", "pin") and slot is None:
                slot = 1 - actor
            elif kind in ("launch", "pin", "knockout") and slot == actor and not _PASSIVE.search(label.lower()):
                slot = 1 - actor
            elif kind == "fire" and slot == actor:
                slot = None
        out.append(Evidence("moment", kind, float(m.get("t", 0.0)), slot, 1.0, label))
    return out


def stats_evidence(win_method: str, winner_slot: int | None, t_end: float | None) -> list[Evidence]:
    """A vote from the official result at t_end (s): the loser was knocked out or tapped out. Empty for a
    judges' decision."""
    out = []
    if winner_slot is None or t_end is None:
        return out
    loser = 1 - winner_slot
    wm = (win_method or "").upper()
    if wm == "KO":
        out.append(Evidence("stats", "knockout", t_end, loser, 1.0, "BrettZone win method KO"))
    elif wm in ("TO", "TAP"):
        out.append(Evidence("stats", "tap_out", t_end, loser, 1.0, "BrettZone win method tap out"))
    return out


def dominant_fundamentals(tone_tracks, t_lo: float, t_hi: float, n_max: int = 2, tol: float = 0.05,
                          f_lo: float = 40.0, f_hi: float = 1500.0) -> list[float]:
    """Fundamental frequencies that explain the most tone-seconds (every track votes for f/h, h = 1..6). Each
    one after the first is chosen on the tracks not yet explained: one weapon's harmonics are not two weapons."""
    cands = []
    tracks = []                 # (median frequency, seconds) of each track long enough, worked out once
    for tr in tone_tracks:
        m = (tr.t >= t_lo) & (tr.t <= t_hi)
        if m.sum() < 3:
            continue
        f = float(np.median(tr.f[m]))
        tracks.append((f, tr.t[m][-1] - tr.t[m][0]))
        for h in range(1, 7):
            if f_lo <= f / h <= f_hi:
                cands.append(f / h)
    if not cands:
        return []
    fs = np.array(cands)
    out: list[float] = []
    for _ in range(n_max):
        best, score = None, 0.0
        for f0 in fs:
            if any(abs(f0 / g - round(f0 / g)) < tol * max(1, round(f0 / g)) or abs(g / f0 - round(g / f0)) < tol * max(1, round(g / f0)) for g in out):
                continue
            sc = 0.0
            for f, w in tracks:
                r = f / f0
                if round(r) >= 1 and abs(r - round(r)) / round(r) < tol:
                    sc += w / round(r) ** 0.5
            if sc > score:
                best, score = float(f0), sc
        if best is None or score < 3.0:
            break
        out.append(best)
        tracks = [(f, w) for f, w in tracks
                  if round(f / best) < 1 or abs(f / best - round(f / best)) / round(f / best) >= tol]
    return out


def tone_presence(tone_tracks, f0: float, t_grid: np.ndarray, sag: float = 0.72, over: float = 1.06) -> np.ndarray:
    """Presence of f0's family on a time grid, judged on the fundamental and 2nd harmonic only (higher
    harmonics would match almost any tone). Allows the weapon to sag to 72% of f0 under load."""
    pres = np.zeros(len(t_grid), bool)
    for tr in tone_tracks:
        for h in (1, 2):
            r = tr.f / (h * f0)
            ok = (r > sag) & (r < over)
            if ok.mean() >= 0.6:
                pres |= (t_grid >= tr.start) & (t_grid <= tr.end)
                break
    return pres


def _sustained(pres: np.ndarray, step: float, min_seg_s: float) -> np.ndarray:
    """Keep only runs of presence lasting at least min_seg_s (short blips are not a running weapon)."""
    out = np.zeros_like(pres)
    i = 0
    n = len(pres)
    while i < n:
        if pres[i]:
            j = i
            while j + 1 < n and pres[j + 1]:
                j += 1
            if (j - i + 1) * step >= min_seg_s:
                out[i:j + 1] = True
            i = j + 1
        else:
            i += 1
    return out


def audio_evidence(tone_tracks, fight_end: float, min_on_s: float = 8.0, gap_s: float = 4.0,
                   step: float = 0.1, min_seg_s: float = 2.0) -> list[Evidence]:
    """A dominant weapon tone that runs for a long time and then stops for good (no sustained return
    before the fight ends) suggests that weapon stopped. Slot is unknown from audio alone."""
    out = []
    grid = np.arange(0.0, fight_end + step, step)
    for f0 in dominant_fundamentals(tone_tracks, 0.0, fight_end):
        pres = _sustained(tone_presence(tone_tracks, f0, grid), step, min_seg_s)
        if pres.sum() * step < min_on_s:
            continue
        last = grid[pres][-1]
        if last < fight_end - gap_s:
            out.append(Evidence("audio", "weapon_down", float(last), None, min(1.0, pres.sum() * step / 30.0),
                                f"weapon tone ~{f0:.0f} Hz family (sustained {pres.sum() * step:.0f} s) last sustained at {last:.1f} s"))
    return out


def vision_evidence(t: np.ndarray, xy: np.ndarray, good: np.ndarray, fire_px: np.ndarray | None = None,
                    fire_slot: np.ndarray | None = None, contact: np.ndarray | None = None,
                    v_still: float = 0.05, min_still_s: float = 3.0, fire_min_px: float = 40,
                    fire_min_s: float = 0.4, floor_half_m: tuple[float, float] | None = None,
                    wall_band_m: float = 0.35) -> list[Evidence]:
    """Immobility intervals (not in contact) and persistent fire, from fused floor tracks. An
    immobile robot whose centre is within wall_band_m of a wall is also reported as stuck_on_rail
    (beached on the wooden wall rail, or at least stopped against the wall)."""
    out = []
    dt = np.gradient(t)
    for s in range(2):
        v = np.full(len(t), np.nan)
        ok = good[:, s]
        if ok.sum() > 5:
            from scipy.ndimage import uniform_filter1d
            p = xy[:, s].copy()
            for c in range(2):
                p[~ok, c] = np.interp(t[~ok], t[ok], p[ok, c])
            p = uniform_filter1d(p, size=9, axis=0)
            v = np.linalg.norm(np.gradient(p, t, axis=0), axis=1)
        still = (v < v_still) & ok
        if contact is not None:
            still &= ~contact
        i = 0
        while i < len(t):
            if still[i]:
                j = i
                while j + 1 < len(t) and still[j + 1]:
                    j += 1
                if t[j] - t[i] >= min_still_s:
                    out.append(Evidence("vision", "immobile", float(t[i]), s, min(1.0, (t[j] - t[i]) / 10.0),
                                        f"no motion for {t[j] - t[i]:.1f} s"))
                    if floor_half_m is not None:
                        pm = np.nanmedian(xy[i:j + 1, s], axis=0)
                        wall = float(min(floor_half_m[0] - abs(pm[0]), floor_half_m[1] - abs(pm[1])))
                        if np.isfinite(wall) and wall < wall_band_m:
                            out.append(Evidence("vision", "stuck_on_rail", float(t[i]), s,
                                                min(1.0, (t[j] - t[i]) / 10.0),
                                                f"stopped {max(wall, 0) * 100:.0f} cm from the wall for {t[j] - t[i]:.1f} s"))
                i = j + 1
            else:
                i += 1
    if fire_px is not None:
        on = fire_px > fire_min_px
        i = 0
        while i < len(t):
            if on[i]:
                j = i
                while j + 1 < len(t) and on[j + 1]:
                    j += 1
                if t[j] - t[i] >= fire_min_s:
                    sl = None
                    if fire_slot is not None:
                        vals = fire_slot[i:j + 1]
                        vals = vals[vals >= 0]
                        if vals.size:
                            sl = int(np.bincount(vals.astype(int)).argmax())
                    out.append(Evidence("vision", "fire", float(t[i]), sl, min(1.0, (t[j] - t[i]) / 2.0),
                                        f"flame-coloured region for {t[j] - t[i]:.1f} s"))
                i = j + 1
            else:
                i += 1
    return out


def house_bot_evidence(t: np.ndarray, xy: np.ndarray, min_move_m: float = 0.3, max_gap_s: float = 0.5,
                       min_s: float = 1.0) -> tuple[list[Evidence], np.ndarray]:
    """House bot floor positions (nan when not seen as foreground) -> unstick evidence and a mask of
    frames when it is moving (more than 0.1 m within a second either way). A run counts only if the house bot
    travels at least min_move_m: a parked house bot that differs from the background model is a ghost, not an
    unstick. The unstick starts when it first moves, not when it is first seen."""
    seen = np.isfinite(xy).all(1)
    active = np.zeros(len(t), bool)
    out = []
    idx = np.flatnonzero(seen)
    if not len(idx):
        return out, active
    runs = np.split(idx, np.flatnonzero(np.diff(t[idx]) > max_gap_s) + 1)
    for r in runs:
        if t[r[-1]] - t[r[0]] < min_s:
            continue
        p = xy[r]
        k = min(31, len(p) // 2 * 2 + 1)
        ps = np.c_[median_filter(p[:, 0], size=k, mode="nearest"), median_filter(p[:, 1], size=k, mode="nearest")]
        span = float(np.linalg.norm(ps - ps[0], axis=1).max())
        if span < min_move_m:
            continue
        a, b = (np.clip(np.searchsorted(t[r], t[r] + d), 0, len(r) - 1) for d in (-1.0, 1.0))
        go = np.linalg.norm(ps[b] - ps[a], axis=1) > 0.1
        if not go.any():
            continue
        active[r[0]:r[-1] + 1] = np.interp(t[r[0]:r[-1] + 1], t[r], go) > 0.5
        dur = float(t[r[-1]] - t[r[0]])
        out.append(Evidence("vision", "unstick", float(t[r[go][0]]), None, min(1.0, dur / 5.0),
                            f"house bot moved {span:.1f} m, in view for {dur:.1f} s"))
    return out, active


def combine(evidence: Iterable[Evidence], weights: dict[str, float] | None = None,
            prior_logit: float = PRIOR_LOGIT, window_s: float = CLUSTER_S) -> list[Event]:
    """Cluster evidence by kind, slot and time; combine with a log-odds sum (_COUNT_ONCE: the strongest vote only)."""
    W = dict(WEIGHTS, **(weights or {}))
    ev = sorted(evidence, key=lambda e: (e.kind, -1 if e.slot is None else e.slot, e.t))
    events: list[Event] = []
    for kind in KINDS:
        ks = [e for e in ev if e.kind == kind]
        if not ks:
            continue
        # slot-less evidence joins any same-kind cluster nearby, else forms its own
        clusters: list[list[Evidence]] = []
        for e in sorted(ks, key=lambda e: e.t):
            placed = False
            for c in clusters:
                cs = {x.slot for x in c if x.slot is not None}
                if abs(e.t - np.mean([x.t for x in c])) <= window_s and (e.slot is None or not cs or e.slot in cs):
                    c.append(e)
                    placed = True
                    break
            if not placed:
                clusters.append([e])
        for c in clusters:
            logit, best = prior_logit, {}
            for x in c:
                k, w = (x.source, x.kind), W.get(x.source, 1.0) * x.strength
                if k in _COUNT_ONCE:
                    best[k] = max(best.get(k, 0.0), w)
                else:
                    logit += w
            logit += sum(best.values())
            slots = [x.slot for x in c if x.slot is not None]
            slot = int(np.bincount(slots).argmax()) if slots else None
            if sum(x.strength for x in c) <= 0:
                continue
            events.append(Event(kind, slot, min(x.t for x in c), max(x.t for x in c),
                                float(1 / (1 + np.exp(-logit))), c))
    return sorted(events, key=lambda e: e.t_start)
