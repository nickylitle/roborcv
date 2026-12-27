"""SQLite storage: fights, hits, quantities (percentiles plus Monte Carlo samples), events, weapon tones,
weapon speed timelines and spin-ups."""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
from pathlib import Path
from typing import Iterable

import numpy as np

from . import __version__

SCHEMA = """
CREATE TABLE IF NOT EXISTS fights (
  fight_id TEXT PRIMARY KEY, tournament_id TEXT, game_id TEXT, weight_class INTEGER, cage TEXT,
  slot0 TEXT, slot1 TEXT, slot0_clean TEXT, slot1_clean TEXT, win_method TEXT, winner_slot INTEGER,
  start_unix REAL, duration_s REAL, cameras_used TEXT, processed_at TEXT, roborcv_version TEXT, notes TEXT);
CREATE TABLE IF NOT EXISTS hits (
  hit_id INTEGER PRIMARY KEY AUTOINCREMENT, fight_id TEXT, t REAL, coarse_dv REAL, cameras TEXT,
  birge_slot0 REAL, birge_slot1 REAL, valid INTEGER, flags TEXT, contact_s REAL, identity_p REAL, per_view TEXT);
CREATE TABLE IF NOT EXISTS quantities (
  q_id INTEGER PRIMARY KEY AUTOINCREMENT, fight_id TEXT, hit_id INTEGER, robot TEXT, slot INTEGER,
  name TEXT, unit TEXT, p2_5 REAL, p5 REAL, p50 REAL, p95 REAL, p97_5 REAL, mean REAL, sd REAL,
  n INTEGER, samples BLOB, notes TEXT);
CREATE TABLE IF NOT EXISTS events (
  event_id INTEGER PRIMARY KEY AUTOINCREMENT, fight_id TEXT, kind TEXT, slot INTEGER, robot TEXT,
  t_start REAL, t_end REAL, probability REAL, evidence_json TEXT);
CREATE TABLE IF NOT EXISTS tones (
  tone_id INTEGER PRIMARY KEY AUTOINCREMENT, fight_id TEXT, t_start REAL, t_end REAL, f_median REAL,
  f_sd_median REAL, harmonic INTEGER, grp INTEGER, t_series BLOB, f_series BLOB);
CREATE TABLE IF NOT EXISTS weapons (
  fight_id TEXT, label TEXT, robot TEXT, plateau_hz REAL, seconds_on REAL, t_series BLOB, f_series BLOB,
  f_sd_series BLOB, conf_series BLOB);
CREATE TABLE IF NOT EXISTS spinups (
  fight_id TEXT, label TEXT, robot TEXT, t_start REAL, t_end REAL, f_start_hz REAL, plateau_hz REAL,
  fit_rms_hz REAL, tau_p5 REAL, tau_p50 REAL, tau_p95 REAL, t90_p5 REAL, t90_p50 REAL, t90_p95 REAL);
CREATE TABLE IF NOT EXISTS weapon_owners (
  fight_id TEXT, label TEXT, robot TEXT, p REAL, p_background REAL, fitted_at TEXT);
CREATE INDEX IF NOT EXISTS q_name ON quantities(name);
CREATE INDEX IF NOT EXISTS q_robot ON quantities(robot);
CREATE INDEX IF NOT EXISTS e_kind ON events(kind);
"""


def connect(path: str | Path) -> sqlite3.Connection:
    """Open the results database, making it or adding newer columns if needed. Writes to the file: open it
    read-only yourself for analysis."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    # The worker writes while analyses and the data publisher read: in WAL mode readers never block a
    # write, and a writer waits up to 2 min for another writer instead of failing at once.
    con = sqlite3.connect(str(path), timeout=120)
    con.execute("PRAGMA journal_mode=WAL")
    con.executescript(SCHEMA)
    have = {r[1] for r in con.execute("PRAGMA table_info(hits)")}
    for col, typ in (("contact_s", "REAL"), ("identity_p", "REAL"), ("per_view", "TEXT")):   # older databases
        if col not in have:
            con.execute(f"ALTER TABLE hits ADD COLUMN {col} {typ}")
    return con


def _blob(x: np.ndarray) -> bytes:
    return np.asarray(x, dtype=np.float32).tobytes()


def samples_from_blob(b: bytes) -> np.ndarray:
    """Monte Carlo samples as stored in the database (float32, read-only)."""
    return np.frombuffer(b, dtype=np.float32)


def _per_view_json(hr) -> str:
    """Each camera's own velocity change per robot (before fusing), for checking cameras against each other."""
    out = {}
    for slot, pv in (hr.per_view or {}).items():
        out[slot] = dict(used=list(pv.get("used", [])), views={
            cam: dict(dv=[round(float(x), 4) for x in v["dv"]], sd=round(float(np.sqrt(np.trace(v["cov"]) / 2)), 4),
                      n_pre=int(v["n_pre"]), n_post=int(v["n_post"])) for cam, v in pv.get("views", {}).items()})
    return json.dumps(out)


def save_fight(con: sqlite3.Connection, result) -> None:
    """Replace everything stored for this fight with the new result."""
    rec = result.record
    fid = rec.fight_id
    # weapon_owners too: its tone labels belong to the old result (`roborcv owners` fits them again)
    for tbl in ("fights", "hits", "quantities", "events", "tones", "weapons", "spinups", "weapon_owners"):
        con.execute(f"DELETE FROM {tbl} WHERE fight_id = ?", (fid,))
    dur = (rec.stop_unix - rec.start_unix) if (rec.stop_unix and rec.start_unix) else rec.timer_s
    con.execute("INSERT INTO fights VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (fid, rec.tournament_id, rec.game_id, rec.weight_class, rec.cage, rec.names[0], rec.names[1],
                 rec.clean[0], rec.clean[1], rec.win_method, rec.winner_slot, rec.start_unix, dur,
                 json.dumps(sorted(result.tracks)), dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                 __version__, json.dumps(result.notes)))
    for h in result.hits:
        hr = h["result"]
        cur = con.execute("INSERT INTO hits (fight_id, t, coarse_dv, cameras, birge_slot0, birge_slot1, valid, flags, "
                          "contact_s, identity_p, per_view) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                          (fid, float(h["t"]), float(h["coarse_dv"]), json.dumps(hr.diagnostics.get("cameras", [])),
                           float(hr.per_view.get("slot0", {}).get("birge", np.nan)),
                           float(hr.per_view.get("slot1", {}).get("birge", np.nan)),
                           int(bool(hr.diagnostics.get("valid", True))), json.dumps(hr.diagnostics.get("flags", [])),
                           h.get("contact_s"), h.get("identity_p"), _per_view_json(hr)))
        hid = cur.lastrowid
        for name, q in hr.quantities.items():
            slot = int(name[4]) if name.startswith("slot") else None
            robot = rec.clean[slot] if slot is not None else None
            sm = q.summary()
            con.execute("INSERT INTO quantities (fight_id, hit_id, robot, slot, name, unit, p2_5, p5, p50, p95, p97_5, "
                        "mean, sd, n, samples, notes) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (fid, hid, robot, slot, name if slot is None else name.split(".", 1)[-1], q.unit, sm["p2_5"], sm["p5"], sm["p50"],
                         sm["p95"], sm["p97_5"], sm["mean"], sm["sd"], sm["n"], _blob(q.samples), q.notes))
    for e in result.events:
        con.execute("INSERT INTO events (fight_id, kind, slot, robot, t_start, t_end, probability, evidence_json) "
                    "VALUES (?,?,?,?,?,?,?,?)",
                    (fid, e.kind, e.slot, rec.clean[e.slot] if e.slot is not None else None, e.t_start, e.t_end,
                     e.probability, json.dumps(e.to_dict()["evidence"])))
    for tr in result.tones or []:
        con.execute("INSERT INTO tones (fight_id, t_start, t_end, f_median, f_sd_median, harmonic, grp, t_series, "
                    "f_series) VALUES (?,?,?,?,?,?,?,?,?)",
                    (fid, tr.start, tr.end, float(np.median(tr.f)), float(np.median(tr.f_sd)), int(tr.harmonic),
                     int(tr.group), _blob(tr.t), _blob(tr.f)))
    wa = getattr(result, "weapons", None)     # robot stays NULL until ask.py attributes the weapon across fights
    for w in (wa.timelines if wa else []):
        con.execute("INSERT INTO weapons VALUES (?,?,?,?,?,?,?,?,?)",
                    (fid, w.label, None, w.plateau_hz, w.seconds_on, _blob(w.t), _blob(w.f), _blob(w.f_sd), _blob(w.conf)))
    for u in (wa.spinups if wa else []):
        con.execute("INSERT INTO spinups VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (fid, u["weapon"], None, u["t_start"], u["t_end"], u["f_start_hz"], u["plateau_hz"], u["fit_rms_hz"],
                     *(u[k].pct(q) for k in ("tau_s", "t90_s") for q in (5, 50, 95))))
    con.commit()


def pooled_samples(con: sqlite3.Connection, name: str, robot: str | None = None,
                   weight_class: int | None = None, include_unresolved: bool = False,
                   max_identity_p: float | None = 0.05) -> list[np.ndarray]:
    """Monte Carlo samples of one quantity across valid hits (for aggregate distributions).

    By default only resolved measurements are pooled: an unresolved one is an upper limit whose samples
    are biased high. That makes pooled distributions describe hits big enough to measure, a selection
    that should be stated wherever they are shown. For one robot, hits where the robots' names may be
    swapped (identity_p above max_identity_p) are left out: they could be the other robot's numbers."""
    sql = ("SELECT q.samples FROM quantities q JOIN fights f ON f.fight_id = q.fight_id "
           "JOIN hits h ON h.hit_id = q.hit_id WHERE q.name = ? AND h.valid = 1")
    sql += " AND (q.notes IS NULL OR q.notes NOT LIKE 'not valid%')"    # e.g. that robot was in the air
    if not include_unresolved:
        sql += " AND (q.notes IS NULL OR q.notes NOT LIKE '%unresolved%')"
    args: list = [name]
    if robot:
        sql += " AND q.robot = ?"
        args.append(robot.lower())
        if max_identity_p is not None:
            sql += " AND (h.identity_p IS NULL OR h.identity_p <= ?)"
            args.append(float(max_identity_p))
    if weight_class:
        sql += " AND f.weight_class = ?"
        args.append(int(weight_class))
    return [samples_from_blob(r[0]) for r in con.execute(sql, args)]


def read_owner_probs(path: str | Path) -> dict:
    """Owner probabilities of weapon tones from a CSV with columns fight_id, weapon, robot, p (one row
    per tone and candidate robot; robot as in fights.slot0_clean). Returns {(fight_id, weapon): {robot: p}}."""
    import csv
    out: dict = {}
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            out.setdefault((r["fight_id"], r["weapon"]), {})[r["robot"]] = float(r["p"])
    return out


def owner_probs(con: sqlite3.Connection) -> dict:
    """Owner probabilities from the last `roborcv owners` fit, {(fight_id, weapon): {robot: p}}; {} if none."""
    out: dict = {}
    for fid, label, robot, p in con.execute("SELECT fight_id, label, robot, p FROM weapon_owners"):
        out.setdefault((fid, label), {})[robot] = float(p)
    return out


def pooled_weapon(con: sqlite3.Connection, owner_p: dict | None = None, min_p: float = 0.9,
                  weight_class: int | None = None) -> dict:
    """Weapon numbers per robot from the tones it owns with probability at least min_p. owner_p as from
    read_owner_probs; by default the weapon_owners table. Energy lost per hit leaves out unresolved drops
    (upper limits) and a drop already counted at another hit. Returns
    {robot: dict(ke_lost_fraction=[(p50, owner p)], spinup_t90_s=[(p50, owner p)])}."""
    owner_p = owner_probs(con) if owner_p is None else owner_p
    wc = {r[0]: r[1] for r in con.execute("SELECT fight_id, weight_class FROM fights")}
    out: dict = {}

    def add(fid, label, key, value):
        if value is None or (weight_class and wc.get(fid) != int(weight_class)):
            return
        for robot, p in owner_p.get((fid, label), {}).items():
            if p >= min_p:
                d = out.setdefault(robot, dict(ke_lost_fraction=[], spinup_t90_s=[]))
                d[key].append((float(value), float(p)))

    for fid, name, p50, notes in con.execute(
            "SELECT fight_id, name, p50, notes FROM quantities WHERE name LIKE 'weapon_%.ke_lost_fraction'"):
        if "unresolved" not in (notes or "") and "same drop as" not in (notes or ""):
            add(fid, name.split(".")[0][len("weapon_"):], "ke_lost_fraction", p50)
    for fid, label, t90 in con.execute("SELECT fight_id, label, t90_p50 FROM spinups"):
        add(fid, label, "spinup_t90_s", t90)
    return out


def event_rates(con: sqlite3.Connection, kind: str, min_p: float = 0.5, weight_class: int | None = None):
    """Per robot: fights with a qualifying event / fights processed. A weapon_down heard in the audio names
    no robot: it counts for the owner of the falling tone, as in design.design_numbers."""
    from .design import _key, _slot_by_tone, _tone_owners
    sql = "SELECT fight_id, slot0_clean, slot1_clean FROM fights"
    args: list = []
    if weight_class:
        sql += " WHERE weight_class = ?"
        args.append(int(weight_class))
    fights = list(con.execute(sql, args))
    names = {(fid, s): _key(n) for fid, *clean in fights for s, n in enumerate(clean)}
    owners = _tone_owners(con)
    hit = set()
    for fid, slot, ev in con.execute("SELECT fight_id, slot, evidence_json FROM events WHERE kind = ? AND "
                                     "probability >= ?", (kind, min_p)):
        if slot is None and kind == "weapon_down":
            slot = _slot_by_tone(fid, ev, owners, names)
        hit.add((fid, slot))
    tally: dict[str, list[int]] = {}
    for fid, a, b in fights:
        for s, robot in enumerate((a, b)):
            k, n = tally.get(robot, [0, 0])
            tally[robot] = [k + int((fid, s) in hit), n + 1]
    return tally
