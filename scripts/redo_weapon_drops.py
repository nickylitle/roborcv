"""Recompute every stored hit's weapon numbers (weapon_X.speed_pre, .speed_post, .speed_ratio,
.ke_lost_fraction) from the weapon timelines already in the database, with the current weapon.hit_drop.
No video or audio is needed. Run after hit_drop changes (December 2026: search window narrowed to 0.3 s).

    .venv/Scripts/python scripts/redo_weapon_drops.py [DB] [--dry]

DB defaults to the configured results database. --dry counts what would change and writes nothing."""
import sqlite3
import sys

import numpy as np

from roborcv import config, store
from roborcv.weapon import WeaponTimeline, analyse

NAMES = ("speed_pre", "speed_post", "speed_ratio", "ke_lost_fraction")
blob = lambda b: np.frombuffer(b, dtype=np.float32).astype(float)    # noqa: E731


def redo(con: sqlite3.Connection, dry: bool = False) -> dict:
    count = dict(fights=0, before=0, after=0, ratio_moved=0)
    for (fid,) in con.execute("SELECT DISTINCT fight_id FROM weapons WHERE plateau_hz > 0").fetchall():
        tls = []
        for lab, plateau, ts, fs, sds, cs in con.execute(
                "SELECT label, plateau_hz, t_series, f_series, f_sd_series, conf_series FROM weapons "
                "WHERE fight_id = ? AND plateau_hz > 0 ORDER BY label", (fid,)).fetchall():
            f = blob(fs)
            tls.append(WeaponTimeline(label=lab, t=blob(ts), f=np.where(f > 0, f, np.nan), f_sd=np.nan_to_num(blob(sds), nan=1.0),
                                      conf=np.nan_to_num(blob(cs)), plateau_hz=float(plateau)))
        hits = con.execute("SELECT hit_id, t FROM hits WHERE fight_id = ? ORDER BY t", (fid,)).fetchall()
        if not hits or not tls:
            continue
        an = analyse(None, 0, 0.0, [t for _, t in hits], tls=tls)
        old = {(h, n): p50 for h, n, p50 in con.execute(
            "SELECT hit_id, name, p50 FROM quantities WHERE fight_id = ? AND name LIKE 'weapon\\_%' ESCAPE '\\'", (fid,))}
        new = {}
        for (hid, _), wh in zip(hits, an.hits):
            for d in wh["weapons"]:
                if "speed_ratio" in d:
                    for q in (d["speed_pre"], d["speed_post"], d["speed_ratio"], d["ke_lost"]):
                        new[(hid, q.name)] = q
        count["fights"] += 1
        count["before"] += sum(1 for k in old if k[1].endswith(".speed_ratio"))
        count["after"] += sum(1 for k in new if k[1].endswith(".speed_ratio"))
        count["ratio_moved"] += sum(1 for k, q in new.items() if k[1].endswith(".speed_ratio")
                                    and (k not in old or abs(old[k] - q.summary()["p50"]) > 0.01))
        if dry:
            continue
        con.execute("DELETE FROM quantities WHERE fight_id = ? AND slot IS NULL AND (" +
                    " OR ".join(f"name LIKE 'weapon\\_%.{n}' ESCAPE '\\'" for n in NAMES) + ")", (fid,))
        for (hid, name), q in new.items():
            sm = q.summary()
            con.execute("INSERT INTO quantities (fight_id, hit_id, robot, slot, name, unit, p2_5, p5, p50, p95, p97_5, "
                        "mean, sd, n, samples, notes) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (fid, hid, None, None, name, q.unit, sm["p2_5"], sm["p5"], sm["p50"], sm["p95"], sm["p97_5"],
                         sm["mean"], sm["sd"], sm["n"], store._blob(q.samples), q.notes))
        con.commit()
    return count


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    con = store.connect(args[0] if args else config.data_dir() / "roborcv.sqlite")
    print(redo(con, dry="--dry" in sys.argv))
