"""Correct stored hits for two bugs fixed in December 2026. No video is needed.
  - The total energy never held the robot's spin: ke_rot_delivered and d_ang_mom are added and
    ke_total_delivered is computed again, from the stored spin change, impulse and velocity change.
  - Launch heights near a launch were marked not valid, though the low cameras measure them.

    .venv/Scripts/python scripts/redo_spin_energy.py [DB] [--dry]

DB defaults to the configured results database. --dry counts what would change and writes nothing. The rows it
changes are first copied to spin_and_launch_before_<date>.sqlite beside the database. Running it again gives
the same numbers."""
import datetime as dt
import re
import sqlite3
import sys
import zlib
from pathlib import Path

import numpy as np

from roborcv import config, store
from roborcv.camera import Calibration
from roborcv.hits import NOT_VALID_NOTE, ROBOT_SIZE_M, UNRESOLVED_NOTE, spin_energy, total_energy_note
from roborcv.pipeline import pick_anchor, robot_size
from roborcv.track import TrackResult
from roborcv.uncertainty import Quantity, sample

LAUNCH = re.compile(r"^not valid: launch of .*?: airborne, floor-plane fit not valid(; )?")
READ = ("dv", "impulse", "ke_trans_delivered", "ke_total_delivered", "d_yaw_rate")
ADDED = ("ke_rot_delivered", "d_ang_mom")
CHANGED = "name IN ('ke_total_delivered','ke_rot_delivered','d_ang_mom','launch_height','ke_launch')"


def sizes(tracks: Path, tournament: str, game: str, wc: int) -> list:
    """Both robots' (length, width) from the fight's stored reference track, as the hit fit takes them."""
    trs, cals = {}, {}
    for f in tracks.glob(f"{tournament}__{game}__*.calib.yaml"):
        npz = f.with_name(f.name.replace(".calib.yaml", ".npz"))
        if npz.exists():
            tr = TrackResult.load(npz)
            trs[tr.camera], cals[tr.camera] = tr, Calibration.load(f)
    tr = trs[pick_anchor(list(trs), cals, trs)] if trs else None
    return [robot_size(tr, s, wc) for s in range(2)]


def new_rows(fid: str, hit: int, slot: int, old: dict, size, k_prior: dict) -> tuple[list[Quantity], str]:
    """One robot's energy rows for one hit, from its stored samples (old: name -> (samples, notes)), and why its
    spin is left out of the total, or ""."""
    dv, J, ke_t = (old[n][0] for n in ("dv", "impulse", "ke_trans_delivered"))
    note = old["ke_total_delivered"][1]
    at = re.search(r"horizontal translation|translation \(launch included\)", note).start()
    marks, thrown = note[:at], note[at:].startswith("translation")
    dropped = marks[:marks.find(UNRESOLVED_NOTE)] if UNRESOLVED_NOTE in marks else marks
    out, spin, why = [], 0.0, "spin not measured"
    if "d_yaw_rate" in old:
        dw = old["d_yaw_rate"][0]
        m = np.median(J[dv > 0] / dv[dv > 0]) if not (dv > 0).all() else J / dv
        rng = np.random.default_rng([zlib.crc32(fid.encode()), hit, slot])
        spin, dL, why = spin_energy(dw, m, sample(k_prior, len(dw), rng), J, size)
        pre = dropped
        if not pre and why.startswith("more"):
            pre = f"{NOT_VALID_NOTE}: {why}; "
        elif why == "spin change not resolved":
            pre += UNRESOLVED_NOTE + "; "
        out = [Quantity("d_ang_mom", "N m s", dL, notes=pre + "yaw angular momentum change, + counter-clockwise from "
                                                              "above; yaw inertia from a wide prior"),
               Quantity("ke_rot_delivered", "J", spin, notes=pre + "yaw inertia from a wide prior")]
    tot = ke_t if why else ke_t + np.nan_to_num(spin, nan=0.0)
    return out + [Quantity("ke_total_delivered", "J", tot, notes=marks + total_energy_note(thrown, why))], why


def redo(con: sqlite3.Connection, tracks: Path, dry: bool = False) -> dict:
    count = dict(fights=0, typical_size=0, robot_hits=0, launch_rows_freed=0)
    k_prior = config.league()["priors"]["yaw_inertia_k"]
    q_ids: dict = {}                       # each fight's rows: the database has no index by fight
    for q_id, fid in con.execute(f"SELECT q_id, fight_id FROM quantities WHERE slot IS NOT NULL AND name IN "
                                 f"({','.join('?' * len(READ + ADDED))})", READ + ADDED):
        q_ids.setdefault(fid, []).append(q_id)
    for fid, tour, game, wc in con.execute("SELECT fight_id, tournament_id, game_id, weight_class FROM fights").fetchall():
        rows: dict = {}
        replaced = []
        for q_id in sorted(q_ids.get(fid, [])):
            hit, slot, robot, name, blob, notes = con.execute(
                "SELECT hit_id, slot, robot, name, samples, notes FROM quantities WHERE q_id = ?", (q_id,)).fetchone()
            rows.setdefault((hit, slot, robot), {})[name] = (store.samples_from_blob(blob).astype(float), notes or "")
            if name in ADDED or name == "ke_total_delivered":
                replaced.append((q_id,))
        if rows:
            size = sizes(tracks, tour, game, wc)
            count["fights"] += 1
            count["typical_size"] += sum(s == ROBOT_SIZE_M[wc] for s in size)
        if not dry:
            con.executemany("DELETE FROM quantities WHERE q_id = ?", replaced)
        for (hit, slot, robot), old in rows.items():
            new, why = new_rows(fid, hit, slot, old, size[slot], k_prior)
            count["robot_hits"] += 1
            count[why or "spin added"] = count.get(why or "spin added", 0) + 1
            if dry:
                continue
            for q in new:
                sm = q.summary()
                con.execute("INSERT INTO quantities (fight_id, hit_id, robot, slot, name, unit, p2_5, p5, p50, p95, p97_5, "
                            "mean, sd, n, samples, notes) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                            (fid, hit, robot, slot, q.name, q.unit, sm["p2_5"], sm["p5"], sm["p50"], sm["p95"], sm["p97_5"],
                             sm["mean"], sm["sd"], sm["n"], store._blob(q.samples), q.notes))
    for q_id, notes in con.execute("SELECT q_id, notes FROM quantities WHERE name IN ('launch_height','ke_launch')").fetchall():
        if LAUNCH.match(notes or ""):
            count["launch_rows_freed"] += 1
            if not dry:
                con.execute("UPDATE quantities SET notes = ? WHERE q_id = ?", (LAUNCH.sub("", notes), q_id))
    return count


def backup(con: sqlite3.Connection, path: Path) -> int:
    """Copy every row this script changes to a new database, and check the copy."""
    if path.exists():
        raise SystemExit(f"{path} exists already: an earlier run's backup. Move it first.")
    con.execute("ATTACH ? AS bak", (str(path),))
    con.execute(f"CREATE TABLE bak.quantities AS SELECT * FROM main.quantities WHERE {CHANGED}")
    con.commit()
    n = [con.execute(f"SELECT count(*), sum(length(samples)) FROM {db}.quantities WHERE {CHANGED}").fetchone() for db in ("main", "bak")]
    con.execute("DETACH bak")
    if n[0] != n[1] or not n[0][0]:
        raise SystemExit(f"backup is not complete: {n}")
    return n[0][0]


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    db, dry = Path(args[0]) if args else config.Settings().db_path, "--dry" in sys.argv
    con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True) if dry else store.connect(db)
    if not dry:
        print("backed up", backup(con, db.with_name(f"spin_and_launch_before_{dt.date.today()}.sqlite")), "rows")
    with con:                              # all of it or none of it
        print(redo(con, db.parent / "tracks", dry))
