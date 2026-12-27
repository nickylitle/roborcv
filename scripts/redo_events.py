"""Correct stored fight events for bugs fixed in December 2026. No video is needed.
  - One weapon heard as two tones, and one fire flickering in view, counted as several votes.
  - Commentary and marked moments were given to the wrong robot (events.transcript_evidence, moment_evidence).
  - A house bot parked in view counted as moving: its unstick came too early, and no robot was called immobile
    meanwhile. A robot resting against a lost one was called immobile.

    .venv/Scripts/python scripts/redo_events.py [DB] [--dry]

DB defaults to the configured results database. --dry counts what would change and writes nothing. The events
table is first copied to events_before_<date>.sqlite beside the database. Running it again changes nothing.

Each fight's votes are rebuilt from the API cache (commentary, moments), the stored tones (audio) and the stored
reference track (stops, house bot); every other vote is kept as stored. A rebuilt vote is used only when the code
from before the fixes, read from git, gives back the stored events from the same data: otherwise the tones or the
track are not the ones the events came from, and the stored votes stay (or, for the commentary, the whole fight)."""
import collections
import datetime as dt
import json
import sqlite3
import subprocess
import sys
import types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from roborcv import config, events, store
from roborcv.camera import Calibration
from roborcv.pipeline import evidence, pick_anchor
from roborcv.track import TrackResult

BEFORE = "6857e62"                  # the last commit without the fixes
WORKERS = 8                         # processes, about a second of work a fight
POST_S = 20.0                       # commentary is read up to this long after the fight (FightRun.post_s)
TRACK_KINDS = ("immobile", "stuck_on_rail", "unstick")
SHOWN = ("weapon_down", "fire", "immobile", "stuck_on_rail", "unstick", "drive_down", "knockout", "launch", "pin")


def before(path: str, name: str, package: str):
    """A module as it was before the fixes."""
    root = Path(__file__).resolve().parents[1]
    code = subprocess.run(["git", "show", f"{BEFORE}:{path}"], cwd=root, capture_output=True, check=True).stdout
    mod = types.ModuleType(name)
    mod.__package__ = package
    sys.modules[name] = mod
    exec(compile(code.decode("utf-8"), path, "exec"), mod.__dict__)
    return mod


OLD = before("roborcv/events.py", "events_before", "roborcv")
OLD_EVIDENCE = before("roborcv/pipeline/evidence.py", "evidence_before", "roborcv.pipeline")
OLD_EVIDENCE.events = OLD
CODE = ((OLD, OLD_EVIDENCE), (events, evidence))


def cached(folder: Path, what: str, tour: str, game: str, *keys) -> list:
    """The commentary lines or moments of a fight from the API cache, [] when there are none."""
    f = folder / f"{what}_fight_{tour}_{game}.json"
    got = json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
    for k in keys:
        got = (got or {}).get(k)
    return got or []


def read_tone(con: sqlite3.Connection, tone_id: int):
    a, b, t, f = con.execute("SELECT t_start, t_end, t_series, f_series FROM tones WHERE tone_id = ?", (tone_id,)).fetchone()
    return SimpleNamespace(start=a, end=b, t=np.frombuffer(t, np.float32).astype(float),
                           f=np.frombuffer(f, np.float32).astype(float))


def track_votes(tracks: Path, tour: str, game: str, wc: int, dur: float) -> list | None:
    """The reference track's votes on stops and the house bot, [before, after the fixes], or None without it."""
    trs, cals = {}, {}
    for f in tracks.glob(f"{tour}__{game}__*.calib.yaml"):
        npz = f.with_name(f.name.replace(".calib.yaml", ".npz"))
        if npz.exists():
            tr = TrackResult.load(npz)
            trs[tr.camera], cals[tr.camera] = tr, Calibration.load(f)
    if not trs:
        return None
    anchor = pick_anchor(list(trs), cals, trs)
    tr = trs[anchor]
    tr.meta["calib"] = cals[anchor].scaled(tr.width, tr.height)
    zp = config.league()["priors"]["centroid_height_m"][wc]
    # hits=None: the vote on drive sides, stored and not redone here, gives up at once (a note in out.notes)
    run = SimpleNamespace(rec=None, out=SimpleNamespace(tracks=trs, anchor=anchor, hits=None, notes=[]), wc=wc,
                          floor_m=tr.meta["calib"].floor_m, dur=dur, z_nom=0.5 * (zp["low"] + zp["high"]))
    return [[e for e in ev._track_evidence(run) if e.kind in TRACK_KINDS] for _, ev in CODE]


def same(got, stored) -> bool:
    """Are two lists of events the same, votes included?"""
    key = lambda e: (e.kind, -1 if e.slot is None else e.slot, round(e.t_start, 4), round(e.t_end, 4), round(e.probability, 6),
                     sorted((v.source, round(v.t, 4), -1 if v.slot is None else v.slot, round(v.strength, 5)) for v in e.evidence))
    return sorted(map(key, got)) == sorted(map(key, stored))


def part(v) -> str:
    """Which source a stored vote is rebuilt from ("rest": kept as it is)."""
    if v.source in ("transcript", "moment"):
        return "said"
    if v.source == "audio":
        return "audio"
    return "track" if v.source == "vision" and v.kind in TRACK_KINDS else "rest"


def redo_fight(db: Path, row, stored: list, tones: list) -> tuple[list, dict]:
    """One fight's corrected events (the stored ones when they cannot be rebuilt), and what was counted."""
    count = collections.Counter()
    _, tour, game, wc, dur, *names = row
    have = collections.defaultdict(list)
    for e in stored:
        for v in e.evidence:
            have[part(v)].append(v)
    lines = [ln for ln in cached(db.parent / "api_cache", "transcripts", tour, game, "transcript", "lines")
             if -2 <= ln.get("t0", 0) <= dur + POST_S]
    moments = cached(db.parent / "api_cache", "moments", tour, game, "keyMoments", "moments")
    made = {"said": [m.transcript_evidence(lines, names) + m.moment_evidence(moments, names) for m, _ in CODE]}
    # the code that gives back the stored events: 0 before the fixes, 1 after them (this script ran already)
    fits = lambda k, votes: same(CODE[k][0].combine(sum(votes.values(), [])), stored)
    codes = [k for k in (0, 1) if fits(k, {**have, "said": made["said"][k]})]
    if not codes:
        count["fights left as they are: commentary or moments not the ones used"] += 1
        return stored, count
    use = {**have, "said": made["said"][1]}
    made["audio"] = [m.audio_evidence(tones, dur) if tones else [] for m, _ in CODE]
    made["track"] = track_votes(db.parent / "tracks", tour, game, wc, dur)
    for p in ("audio", "track"):
        if made[p] and any(fits(k, {**have, "said": made["said"][k], p: made[p][k]}) for k in codes):
            use[p] = made[p][1]
        elif have[p] or made[p]:
            count[f"fights keeping their stored {p} votes"] += 1
    return events.combine(sum(use.values(), [])), count


def event_ids(con: sqlite3.Connection) -> dict:
    """fight_id -> the ids of its events."""
    ids = collections.defaultdict(list)
    for i, fid in con.execute("SELECT event_id, fight_id FROM events ORDER BY event_id"):
        ids[fid].append(i)
    return ids


def redo(con: sqlite3.Connection, db: Path) -> tuple[list, dict]:
    """For every fight whose events change (its fight_id, its stored event ids, the new rows), and what was counted."""
    count, changes = collections.Counter(), []
    seen = {k: [0, 0] for k in SHOWN}                       # events of probability 0.5 or more, before and after
    rows = collections.defaultdict(list)
    ids = event_ids(con)
    for fid, kind, slot, a, b, p, ev in con.execute(
            "SELECT fight_id, kind, slot, t_start, t_end, probability, evidence_json FROM events ORDER BY event_id"):
        rows[fid].append(events.Event(kind, slot, a, b, p, [events.Evidence(**v) for v in json.loads(ev)]))
    tone_ids = collections.defaultdict(list)                # the table has no index by fight
    for tone_id, fid in con.execute("SELECT tone_id, fight_id FROM tones ORDER BY tone_id"):
        tone_ids[fid].append(tone_id)
    fights = con.execute("SELECT fight_id, tournament_id, game_id, weight_class, duration_s, slot0, slot1, slot0_clean, "
                         "slot1_clean FROM fights ORDER BY fight_id").fetchall()
    with ProcessPoolExecutor(WORKERS) as pool:
        jobs = [pool.submit(redo_fight, db, row[:-2], rows[row[0]], [read_tone(con, i) for i in tone_ids[row[0]]])
                for row in fights]
        done = [j.result() for j in jobs]
    for (*row, clean0, clean1), (new, counted) in zip(fights, done):
        fid, stored = row[0], rows[row[0]]
        count.update(counted)
        count["fights"] += 1
        for k, evs in enumerate((stored, new)):
            for e in evs:
                if e.probability >= 0.4999999 and e.kind in seen:
                    seen[e.kind][k] += 1
        if same(new, stored):
            continue
        count["fights changed"] += 1
        changes.append((fid, ids[fid], [
            (fid, e.kind, e.slot, (clean0, clean1)[e.slot] if e.slot is not None else None, e.t_start, e.t_end,
             e.probability, json.dumps(e.to_dict()["evidence"])) for e in new]))
    return changes, {**count, **{f"{k} of 0.5 or more": f"{a} -> {b}" for k, (a, b) in seen.items()}}


def backup(con: sqlite3.Connection, path: Path) -> int:
    """Copy the events table to a new database, and check the copy."""
    con.execute("ATTACH ? AS bak", (str(path),))
    con.execute("CREATE TABLE bak.events AS SELECT * FROM main.events")
    con.commit()
    n = [con.execute(f"SELECT count(*), sum(length(evidence_json)), sum(probability) FROM {d}.events").fetchone()
         for d in ("main", "bak")]
    con.execute("DETACH bak")
    if n[0] != n[1] or not n[0][0]:
        raise SystemExit(f"backup is not complete: {n}")
    return n[0][0]


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    db, dry = Path(args[0]) if args else config.Settings().db_path, "--dry" in sys.argv
    con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True) if dry else store.connect(db)
    copy = db.with_name(f"events_before_{dt.date.today()}.sqlite")
    if not dry and copy.exists():
        raise SystemExit(f"{copy} exists already: an earlier run's backup. Move it first.")
    changes, count = redo(con, db)         # the slow part, before the database is locked for writing
    if not dry and changes:
        print("backed up", backup(con, copy), "events")
        with con:                          # all of it or none of it
            con.execute("BEGIN IMMEDIATE")
            now = event_ids(con)
            for fid, was, rows in changes:
                if now[fid] != was:        # the worker processed it again meanwhile, with the fixes
                    count["fights processed again meanwhile, not touched"] = \
                        count.get("fights processed again meanwhile, not touched", 0) + 1
                    continue
                con.executemany("DELETE FROM events WHERE event_id = ?", [(i,) for i in was])
                con.executemany("INSERT INTO events (fight_id, kind, slot, robot, t_start, t_end, probability, "
                                "evidence_json) VALUES (?,?,?,?,?,?,?,?)", rows)
    for what, n in count.items():
        print(f"{what}: {n}")
