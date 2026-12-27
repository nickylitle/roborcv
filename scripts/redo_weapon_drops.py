"""Correct the stored weapon numbers for bugs fixed in December 2026. No video or audio is needed: every hit's
weapon_X.speed_pre, .speed_post, .speed_ratio and .ke_lost_fraction are measured again from the weapon timelines
in the database, the way the pipeline does it. Rows that come out different are replaced, and where only the
notes differ only those are written.
  - A hit only heard keeps the numbers of the weapon that fell, not the other one's.
  - A hit found by its sound gets the fall it was found by, also where that lies over 0.3 s from the hit's time.
  - Two hits that share one drop: the later one's notes say so.
  - A climb that reaches back to a standstill leaves an upper limit ("unresolved").
  - "not valid" notes go: they are about the robots' tracks, and these numbers come from the audio.
  - A spin-up listed twice is kept once.
Two weapons merged into one timeline are not corrected: that needs the audio.

    .venv/Scripts/python scripts/redo_weapon_drops.py [DB] [--dry]

DB defaults to the configured results database. --dry counts what would change and writes nothing. The rows it
changes are first copied to weapon_numbers_before_<date>.sqlite beside the database. Running it again changes
nothing."""
import collections
import datetime as dt
import re
import sqlite3
import sys
from pathlib import Path

import numpy as np

from roborcv import config, store, weapon

NAMES = [f"weapon_{lab}.{n}" for lab in "AB" for n in ("speed_pre", "speed_post", "speed_ratio", "ke_lost_fraction")]
HEARD_ONLY = re.compile(r"heard, not seen: weapon (\w+) fell")
BY_SOUND = re.compile(r"found by its sound: weapon (\w+) fell at ([\d.]+) s")
NOT_VALID = re.compile(r"^not valid: .*?; (?=weapon )")       # from hits.drop_robot
blob = lambda b: np.frombuffer(b, dtype=np.float32).astype(float)    # noqa: E731


def timelines(con: sqlite3.Connection, fid: str) -> list[weapon.WeaponTimeline]:
    """The fight's stored weapon timelines."""
    out = []
    for lab, plateau, t, f, sd, conf in con.execute(
            "SELECT label, plateau_hz, t_series, f_series, f_sd_series, conf_series FROM weapons "
            "WHERE fight_id = ? AND plateau_hz > 0 ORDER BY label", (fid,)):
        f = blob(f)
        out.append(weapon.WeaponTimeline(label=lab, t=blob(t), f=np.where(f > 0, f, np.nan), f_sd=np.nan_to_num(blob(sd), nan=1.0),
                                         conf=np.nan_to_num(blob(conf)), plateau_hz=float(plateau)))
    return out


def measure(tls: list[weapon.WeaponTimeline], t: float, flags: str) -> list[dict]:
    """One hit's weapon numbers as the pipeline gives them. flags: the hit's, as stored."""
    only, sound = HEARD_ONLY.search(flags), BY_SOUND.search(flags)
    if only:                               # one fall of one weapon, at the hit's time
        return [weapon._measure(tl, a, b) for tl in tls if tl.label == only[1]
                for a, b in weapon._drops(tl) if abs(tl.t[a] - t) < 0.01]
    out = []
    for tl in tls:
        far = sound and sound[1] == tl.label and abs(float(sound[2]) - t) > 0.3
        out.append(weapon.hit_drop(tl, float(sound[2]) if far else t))
    return out


def close(old: dict, new: dict) -> bool:
    """Are a weapon's stored numbers at a hit the ones measured now? The timelines are stored as float32, which is
    enough to make the random draws come out differently: p5, p50 and p95 may differ by part of their interval."""
    return old.keys() == new.keys() and all(
        abs(x - q.pct(p)) <= 0.02 * max(1.0, abs(q.median)) + 0.25 * (q.pct(95) - q.pct(5))
        for n, q in new.items() for x, p in zip(old[n][1:4], (5, 50, 95)))


def plan(con: sqlite3.Connection) -> tuple[list, list, list, list, dict]:
    """What to change: q_ids to delete, rows to insert (fight, hit, Quantity), (new notes, q_id) to update, spinups
    rowids to delete, and counts."""
    count = collections.Counter()
    old: dict = {}                         # {(hit, weapon): {name: (q_id, p5, p50, p95, notes)}}, read once: no index by hit
    for q_id, hid, name, *row in con.execute(f"SELECT q_id, hit_id, name, p5, p50, p95, notes FROM quantities "
                                             f"WHERE name IN ({','.join('?' * len(NAMES))})", NAMES):
        old.setdefault((hid, name[len("weapon_"):].split(".")[0]), {})[name] = (q_id, *row)
    hits: dict = {}
    for hid, fid, t, flags in con.execute("SELECT hit_id, fight_id, t, flags FROM hits ORDER BY t"):
        hits.setdefault(fid, []).append((hid, t, flags or ""))
    delete, insert, renote = [], [], []
    for (fid,) in con.execute("SELECT DISTINCT fight_id FROM weapons WHERE plateau_hz > 0").fetchall():
        tls = timelines(con, fid)
        # hits only heard come last: a drop shared with a measured hit stays with that hit
        found = [dict(hid=hid, t=t, only=HEARD_ONLY.search(flags), weapons=measure(tls, t, flags)) for hid, t, flags in
                 sorted(hits.get(fid, []), key=lambda h: (bool(HEARD_ONLY.search(h[2])), h[1]))]
        weapon.shared_drops(found)
        count["fights"] += 1
        for h in found:
            why = {d["weapon"]: d["status"] for d in h["weapons"]}
            now = {d["weapon"]: {q.name: q for q in (d["speed_pre"], d["speed_post"], d["speed_ratio"], d["ke_lost"])}
                   for d in h["weapons"] if "speed_ratio" in d}
            for lab in "AB":
                was, new = old.get((h["hid"], lab), {}), now.get(lab, {})
                notes = {n: q.notes for n, q in new.items()}
                # a fall that was measured stays when only the draws put it past the steadiness limit
                kept = not new and (h["only"] and h["only"][1] == lab or why.get(lab, "").startswith("speed before the hit not"))
                if kept:
                    notes = {n: NOT_VALID.sub("", x[4] or "") for n, x in was.items()}
                count["readings before"] += bool(was)
                count["readings after"] += bool(notes)
                before = " ".join(x[4] or "" for x in was.values())
                for what in ("not valid", "unresolved", "same drop as"):
                    if was and notes and (what in before) != (what in " ".join(notes.values())):
                        count[f"'{what}' note " + ("gone" if what in before else "added")] += 1
                if kept or close(was, new):
                    changed = [(notes[n], x[0]) for n, x in was.items() if notes[n] != x[4]]
                    count["only notes changed"] += bool(changed)
                    renote += changed
                    continue
                count["removed" if not new else "added" if not was else "numbers changed"] += 1
                delete += [x[0] for x in was.values()]
                insert += [(fid, h["hid"], q) for q in new.values()]
    twice, last = [], None
    for row, fid, lab, t0, t1 in con.execute("SELECT rowid, fight_id, label, t_start, t_end FROM spinups "
                                             "ORDER BY fight_id, label, t_start, t_end DESC"):
        if last and last[:2] == (fid, lab) and t0 < last[2]:
            twice.append(row)
        else:
            last = fid, lab, t1
    count["spin-ups listed twice"] = len(twice)
    return delete, insert, renote, twice, dict(count)


def backup(con: sqlite3.Connection, path: Path, rows: list, twice: list) -> int:
    """Copy the quantities rows (q_ids) and spinups rows (rowids) about to change to a new database, and check
    the copy."""
    if path.exists():
        raise SystemExit(f"{path} exists already: an earlier run's backup. Move it first.")
    con.execute("ATTACH ? AS bak", (str(path),))
    n = 0
    for tbl, key, ids in (("quantities", "q_id", rows), ("spinups", "rowid", twice)):
        con.execute(f"CREATE TABLE bak.{tbl} AS SELECT * FROM main.{tbl} WHERE 0")
        con.executemany(f"INSERT INTO bak.{tbl} SELECT * FROM main.{tbl} WHERE {key} = ?", [(i,) for i in ids])
        got = con.execute(f"SELECT count(*) FROM bak.{tbl}").fetchone()[0]
        if tbl == "quantities":
            got -= con.execute("SELECT count(*) FROM bak.quantities b JOIN main.quantities q ON q.q_id = b.q_id "
                               "WHERE b.samples IS NOT q.samples OR b.notes IS NOT q.notes OR b.p50 IS NOT q.p50").fetchone()[0]
        if got != len(ids):
            raise SystemExit(f"backup of {tbl} is not complete: {got} of {len(ids)} rows")
        n += got
    con.commit()
    con.execute("DETACH bak")
    return n


def apply(con: sqlite3.Connection, delete: list, insert: list, renote: list, twice: list) -> None:
    """Make the planned changes, all of them or none."""
    with con:
        con.execute("BEGIN IMMEDIATE")
        gone = sum(con.execute("DELETE FROM quantities WHERE q_id = ?", (i,)).rowcount for i in delete)
        gone += sum(con.execute("UPDATE quantities SET notes = ? WHERE q_id = ?", x).rowcount for x in renote)
        gone += sum(con.execute("DELETE FROM spinups WHERE rowid = ?", (i,)).rowcount for i in twice)
        there = all(con.execute("SELECT 1 FROM hits WHERE hit_id = ?", (h,)).fetchone() for h in {h for _, h, _ in insert})
        if gone != len(delete) + len(renote) + len(twice) or not there:
            raise RuntimeError("a fight was stored again meanwhile: nothing changed, run it again")
        for fid, hid, q in insert:
            sm = q.summary()
            con.execute("INSERT INTO quantities (fight_id, hit_id, robot, slot, name, unit, p2_5, p5, p50, p95, p97_5, "
                        "mean, sd, n, samples, notes) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (fid, hid, None, None, q.name, q.unit, sm["p2_5"], sm["p5"], sm["p50"], sm["p95"], sm["p97_5"],
                         sm["mean"], sm["sd"], sm["n"], store._blob(q.samples), q.notes))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    db, dry = Path(args[0]) if args else config.Settings().db_path, "--dry" in sys.argv
    con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True) if dry else store.connect(db)
    delete, insert, renote, twice, count = plan(con)
    print(count)
    if not dry and (delete or insert or renote or twice):
        n = backup(con, db.with_name(f"weapon_numbers_before_{dt.date.today()}.sqlite"), delete + [q for _, q in renote], twice)
        print("backed up", n, "rows")
        apply(con, delete, insert, renote, twice)
        print("done")
