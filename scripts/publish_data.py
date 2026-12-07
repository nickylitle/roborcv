"""Publish roborcv's results as plain CSV files with a data dictionary, for anyone to use.

Reads the results database (read only) and the exported fights, writes a dataset folder, and with --push
commits and pushes it when anything changed (the folder must be a clone of the data repository).

Usage (repo root):
    python scripts/publish_data.py OUT_DIR [--db PATH] [--outbox DIR] [--push] [--log FILE]

Defaults: --db ~/roborcv_work/data/roborcv.sqlite, --outbox ~/roborcv_work/outbox.
What is left out on purpose: Monte Carlo sample arrays and tone time series (large; the percentiles are
kept), commentary text and other BrettZone material (event evidence is reduced to its sources), video.
"""
import csv
import datetime as dt
import json
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

GUIDES = Path(__file__).resolve().parent.parent / "docs" / "data"
ROBOT_QUANTITIES = ("dv", "dv_x", "dv_y", "impulse", "speed_pre", "speed_post", "ke_trans_delivered",
                    "d_yaw_rate", "yaw_rate_post", "launch_height")


def _write(path: Path, header: list, rows) -> int:
    n = 0
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for r in rows:
            w.writerow(["" if v is None else (round(v, 4) if isinstance(v, float) else v) for v in r])
            n += 1
    return n


def export_db(con: sqlite3.Connection, out: Path) -> dict:
    """The database tables as CSV (no sample arrays). Returns rows written per file."""
    n = {}
    q = lambda sql: con.execute(sql)
    n["fights.csv"] = _write(out / "fights.csv",
        ["fight_id", "tournament_id", "game_id", "weight_lb", "cage", "robot0", "robot1", "win_method", "winner",
         "start_utc", "duration_s", "cameras_used", "roborcv_version"],
        ((f, t, g, w, c, a, b, m, (a, b)[ws] if ws in (0, 1) else None,
          dt.datetime.fromtimestamp(s, dt.timezone.utc).isoformat() if s else None, d, cams, v)
         for f, t, g, w, c, a, b, m, ws, s, d, cams, v in
         q("SELECT fight_id, tournament_id, game_id, weight_class, cage, slot0, slot1, win_method, winner_slot, "
           "start_unix, duration_s, cameras_used, roborcv_version FROM fights ORDER BY start_unix")))
    n["hits.csv"] = _write(out / "hits.csv",
        ["hit_id", "fight_id", "t_s", "valid", "identity_p", "contact_s", "cameras", "flags"],
        q("SELECT hit_id, fight_id, t, valid, identity_p, contact_s, cameras, flags FROM hits ORDER BY fight_id, t"))
    n["quantities.csv"] = _write(out / "quantities.csv",
        ["hit_id", "fight_id", "robot", "name", "unit", "p5", "p50", "p95", "mean", "sd", "notes"],
        q("SELECT hit_id, fight_id, robot, name, unit, p5, p50, p95, mean, sd, notes FROM quantities "
          "ORDER BY fight_id, hit_id, robot, name"))
    # one row per robot per hit with the main numbers side by side
    wide: dict = {}
    for hid, fid, robot, name, p5, p50, p95, notes in q(
            "SELECT hit_id, fight_id, robot, name, p5, p50, p95, notes FROM quantities WHERE name IN (%s)"
            % ",".join(f"'{k}'" for k in ROBOT_QUANTITIES)):
        r = wide.setdefault((hid, robot), dict(hit_id=hid, fight_id=fid, robot=robot, notes=set()))
        r.update({f"{name}_p5": p5, f"{name}_p50": p50, f"{name}_p95": p95})
        if notes:
            r["notes"].add(notes)
    meta = {h: (t, v, ip) for h, t, v, ip in q("SELECT hit_id, t, valid, identity_p FROM hits")}
    cols = [f"{k}_{p}" for k in ROBOT_QUANTITIES for p in ("p5", "p50", "p95")]
    n["robot_hits.csv"] = _write(out / "robot_hits.csv",
        ["hit_id", "fight_id", "t_s", "robot", "valid", "identity_p", *cols, "notes"],
        ([r["hit_id"], r["fight_id"], meta.get(r["hit_id"], (None,) * 3)[0], r["robot"],
          meta.get(r["hit_id"], (None,) * 3)[1], meta.get(r["hit_id"], (None,) * 3)[2],
          *[r.get(c) for c in cols], " | ".join(sorted(r["notes"]))]
         for r in sorted(wide.values(), key=lambda r: (r["fight_id"], r["hit_id"], r["robot"]))))
    n["events.csv"] = _write(out / "events.csv",
        ["fight_id", "kind", "robot", "t_start_s", "t_end_s", "probability", "sources"],
        ((f, k, r, a, b, p, ",".join(sorted({e.get("source", "") for e in json.loads(ev or "[]")})))
         for f, k, r, a, b, p, ev in q("SELECT fight_id, kind, robot, t_start, t_end, probability, evidence_json "
                                       "FROM events ORDER BY fight_id, t_start")))
    has_owners = q("SELECT count(*) FROM sqlite_master WHERE name='weapon_owners'").fetchone()[0]
    n["weapons.csv"] = _write(out / "weapons.csv",
        ["fight_id", "label", "plateau_hz", "rpm_equivalent", "seconds_on"],
        ((f, lb, hz, None if hz is None else round(60 * hz), s)
         for f, lb, hz, s in q("SELECT fight_id, label, plateau_hz, seconds_on FROM weapons ORDER BY fight_id, label")))
    n["spinups.csv"] = _write(out / "spinups.csv",
        ["fight_id", "label", "t_start_s", "t_end_s", "f_start_hz", "plateau_hz", "t90_p5_s", "t90_p50_s", "t90_p95_s"],
        q("SELECT fight_id, label, t_start, t_end, f_start_hz, plateau_hz, t90_p5, t90_p50, t90_p95 FROM spinups "
          "ORDER BY fight_id, t_start"))
    if has_owners:
        n["weapon_owners.csv"] = _write(out / "weapon_owners.csv",
            ["fight_id", "label", "robot", "p", "p_background", "fitted_at"],
            q("SELECT fight_id, label, robot, p, p_background, fitted_at FROM weapon_owners ORDER BY fight_id, label"))
    return n


def export_tracks(outbox: Path, out: Path) -> dict:
    """Driving metrics per robot per fight and drive-side intervals, from the exported tracks."""
    from roborcv.behaviour import pool as driving_pool
    from roborcv.driveside import pool as drive_side_pool
    rows, hit_rows = driving_pool(outbox, out)
    side = drive_side_pool(outbox, out / "drive_side.csv")
    return {"driving.csv": len(rows), "driving_hits.csv": len(hit_rows), "drive_side.csv": len(side)}


README = """# roborcv data: NHRL fights measured from video and audio

Hit physics, driving, failures and weapon speeds for robot-combat fights at NHRL, measured by
[roborcv](https://github.com/nickylitle/roborcv) from BrettZone's fight videos. Updated automatically
as new fights are processed.

**Last updated:** {updated}. **Fights:** {fights} ({by_weight}). **Hits:** {hits}.

## Start here

- [HOW_TO_USE.md](HOW_TO_USE.md): loading the files, the rules for reading the numbers, common questions.
- [COLUMNS.md](COLUMNS.md): every column of every file, with units.
- [FINDINGS.md](FINDINGS.md): what the data has shown so far.

The short version: every measured number has a 90% interval (`p5`, `p50`, `p95`); quote the interval.
Skip rows with `valid` 0, `not valid` in the notes, or `identity_p` above 0.05. `unresolved` means read
`p95` as an upper limit, not the change as zero.

## Files

| File | One row per | What |
|---|---|---|
| `fights.csv` | fight | event, weight, cage, robots, result, duration, cameras used |
| `robot_hits.csv` | robot per hit | velocity change (`dv`, and its x and y parts on the floor), impulse (N s), speed before and after, translational energy received (J), spin change (rad/s), launch height (m), each as p5/p50/p95 |
| `hits.csv` | hit | time, validity, identity probability, contact length, cameras, flags |
| `quantities.csv` | hit, robot and quantity | every quantity in long form, including weapon speed lost per hit (`weapon_A.*`, `weapon_B.*`) |
| `events.csv` | event | failures and fight events (weapon down, drive down, immobile, flip, launch, pin, fire...) with probability and which kinds of evidence support it |
| `weapons.csv` | weapon tone per fight | plateau frequency (Hz) and rpm-equivalent (60 x Hz; one cycle per turn assumed), seconds heard |
| `spinups.csv` | spin-up | time to 90% of plateau speed (p5/p50/p95) |
| `weapon_owners.csv` | tone and robot | probability that the tone is that robot's weapon (one fit across all fights) |
| `driving.csv` | robot per fight | speeds, acceleration, time driving at or away from the opponent, centre and wall time, hits driven into |
| `driving_hits.csv` | robot per hit | approach speed and geometry at each valid hit |
| `drive_side.csv` | robot per fight | intervals with one drive side down, read from the robot's path, and when it came back |

`files.json` lists row counts. Methods: the code repository's `README.md` and `docs/DESIGN.md`.

## Source and licence

Fight videos, results and robot names come from NHRL's BrettZone. This data is derived from them by
measurement; no video or commentary is included. The data is released under CC BY 4.0: use it freely,
credit "roborcv (github.com/nickylitle/roborcv), from NHRL BrettZone video".
"""


def main(argv=None):
    a = list(sys.argv[1:] if argv is None else argv)
    push = "--push" in a
    a = [x for x in a if x != "--push"]
    opt = lambda k, d: a[a.index(k) + 1] if k in a else d
    out = Path(a[0])
    db = Path(opt("--db", Path.home() / "roborcv_work" / "data" / "roborcv.sqlite"))
    outbox = Path(opt("--outbox", Path.home() / "roborcv_work" / "outbox"))
    if "--log" in a:                                # a scheduled run has no console: append to a file
        sys.stdout = sys.stderr = open(opt("--log", ""), "a", encoding="utf-8")
        print(dt.datetime.now().isoformat(timespec="seconds"))
    out.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    n = export_db(con, out)
    if outbox.exists():
        n.update(export_tracks(outbox, out))
    wc = dict(con.execute("SELECT weight_class, count(*) FROM fights GROUP BY weight_class").fetchall())
    for doc in GUIDES.glob("*.md"):                 # the guides live with the code and travel with the data
        shutil.copyfile(doc, out / doc.name)
    (out / "files.json").write_text(json.dumps(n, indent=2), encoding="utf-8")
    (out / "README.md").write_text(README.format(
        updated=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), fights=sum(wc.values()),
        by_weight=", ".join(f"{k} lb: {v}" for k, v in sorted(wc.items())), hits=n["hits.csv"]), encoding="utf-8")
    print(json.dumps(n))
    if push:
        git = lambda *c: subprocess.run(["git", "-C", str(out), *c], capture_output=True, text=True)
        git("add", "-A")
        if git("diff", "--cached", "--quiet").returncode == 0:
            print("no change since the last publish")
            return
        git("commit", "-q", "-m", f"Data update: {sum(wc.values())} fights, {n['hits.csv']} hits")
        r = git("push", "-q")
        print("pushed" if r.returncode == 0 else f"push failed: {r.stderr.strip()}")


if __name__ == "__main__":
    main()
