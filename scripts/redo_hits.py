"""Fit stored hits again where four bugs fixed in December 2026 changed them. No video is needed: the hit's
positions are in windows.npz.
  - Position noise near a wall read as closing on it, and the frames past it were thrown away.
  - Two stray frames in a row beside the contact were both kept, giving huge velocities.
  - The contact ended at a robot not yet in it, before the impact.
  - An earlier touch in the window was used instead of the hit's own.

    .venv/Scripts/python scripts/redo_hits.py [DB] [--dry] [--part i n]

DB defaults to the configured results database. --dry fits and counts, and writes nothing. --part takes every
n-th fight, for a quicker look. The rows it changes are first copied to hits_before_<date>.sqlite beside the
database. A robot is replaced only where the frames its fit uses changed: a fit from stored positions is close to
the original (0.1 m/s median) but not the same, as the contact view's errors were not stored. Hits with a throw
measured in 3-D are left as they are and listed: their heights were not stored."""
import datetime as dt
import json
import re
import sqlite3
import sys
import zlib
from pathlib import Path

import numpy as np

from redo_spin_energy import sizes
from roborcv import config, store
from roborcv.camera import Calibration
from roborcv.hits import NOT_VALID_NOTE, ViewTrack, _metres_per_px, contact_gap, drop_robot, fit_hit
from roborcv.pipeline import distrust_heard_shove, impact_window, pick_touch, run_parallel, touch_time
from roborcv.pipeline.through import _box_gap

LATER = re.compile(rf"^{NOT_VALID_NOTE}: ((?:launch of|shove fit).*?)(?:; |$)")   # marks set after the fit
PARTED = re.compile(r"measured through the contact, at first touch(?:, after-hit from when the robots parted \(([\d.]+) s)?")
CLICK = re.compile(r"impact time from the audio click: ([\d.-]+) s \(sd (\d+) ms")
KEPT = ("launch_height", "ke_launch")


def read_windows(path: Path) -> tuple[dict, list]:
    """windows.npz as ({hit time: {"gap": .., camera: {t, uv, good, wh, theta}}}, [contacts])."""
    hits, contacts = {}, {}
    with np.load(path) as z:
        for key in z.files:
            head, field = key.rsplit(".", 1)
            if head.startswith("contact@"):
                contacts.setdefault(head, {})[field] = z[key]
            elif field == "gap":
                hits.setdefault(head, {})["gap"] = tuple(map(float, z[key]))
            else:
                t, cam = re.match(r"(-?\d+\.\d{3})\.(.+)$", head).groups()
                hits.setdefault(t, {}).setdefault(cam, {})[field] = z[key]
    return hits, list(contacts.values())


def build_views(h: dict, cals: dict, anchor: str, z: float) -> list | None:
    """Both robots' ViewTracks of one hit; None when a camera's calibration is not stored."""
    views = [[], []]
    for cam, v in h.items():
        if cam == "gap" or not len(v["t"]):
            continue
        cal = cals.get(anchor if cam == "contact" else cam)
        if cal is None:
            return None
        cal = cal.scaled(*map(int, v["wh"]))
        for s in range(2):
            uv = v["uv"][:, s].astype(float)
            kw = dict(sync_sd_s=0.010)
            if cam == "contact":          # its errors were not stored: 6 mm, scaled up by the fit's own scatter
                kw = dict(sync_sd_s=0.004, readout_max_s=0.0, px_sd=0.006 / _metres_per_px(cal, uv, z))
            views[s].append(ViewTrack(cam, cal, v["t"].astype(float), uv, v["good"][:, s].astype(bool),
                                      theta=v["theta"][:, s].astype(float) if "theta" in v else None, **kw))
    return views if views[0] else None


def new_gap(t_hit: float, views: list, h: dict, contacts: list, contact_s: float, flags: list, anchor: str):
    """The hit's contact with the fixed rules: (gap, touch or None, the tracker's own contact length). The stored
    gap stays wherever the stored result cannot be told from its stored parts."""
    gap, old = h["gap"], None
    plain = [[v for v in vs if v.camera != "contact"] for vs in views]
    lo, hi = contact_gap(plain, t_hit, prefer=anchor)
    through = next((m for m in map(PARTED.match, flags) if m), None)
    if not through:
        # blob sizes, which can only end a contact later, were not stored: the end never moves earlier
        if abs(lo - gap[0]) < 2e-3 and hi > gap[1] + 2e-3:
            return (lo, hi), None, hi - lo
        return gap, None, contact_s
    old = (gap[0], gap[1], gap[1] - float(through.group(1) or 0))
    for c in contacts:
        a, b = map(float, c["span"])
        if abs(b - a - contact_s) > 2e-3 or not a - 0.4 <= t_hit <= b + 0.4:
            continue
        t, ok, sz = c["t"], c["ok"].astype(bool).all(1), c["sizes"]
        sep = np.array([_box_gap(c["xy"][k, 0], c["yaw"][k, 0], sz[0], c["xy"][k, 1], c["yaw"][k, 1], sz[1])
                        if ok[k] else np.nan for k in range(len(t))])
        first = np.flatnonzero(ok & (sep < 0.02))
        if not first.size or abs(t[first[0]] - old[2]) > 6e-3:
            continue
        old = (*gap, float(t[first[0]]))
        span = (a, max(b, hi) if abs(lo - a) < 2e-3 else b)
        new = pick_touch(t, sep, ok, span)
        if np.allclose(new, old, atol=2e-3) or (t[ok & (t > new[2])] <= new[2] + 0.1).all():
            break
        for s in range(2):                # the approach frames left out go with the touch
            v = views[s][-1]
            if v.camera == "contact" and len(v.t) == len(t):
                v.good = c["ok"][:, s].astype(bool) & ~((t < new[2]) & (sep < 0.3 * float(np.mean(sz[:, 0]))))
        return new[:2], new, span[1] - span[0]
    return gap, old, contact_s


def changed(job: tuple, pv: dict):
    """One hit fitted again if its frames changed: (robots replaced, fit, contact seconds, whether the contact
    moved), or None without a stored calibration. Which frames a fit uses does not depend on its random draws, so
    a fit with few of them finds that out."""
    hr, contact_s, moved = fit_again((*job[:-1], 50))
    if hr is None:
        return None
    now = json.loads(store._per_view_json(hr))
    slots = [s for s in range(2) if moved or frames(pv, s) != frames(now, s)]
    if slots:
        hr, contact_s, moved = fit_again(job)
    return slots, hr, contact_s, moved


def fit_again(job: tuple):
    """One hit fitted again: (its fit or None, new contact seconds, whether its gap moved)."""
    fid, t, h, contacts, cals, anchor, z, wc, cage, height, size, flags, contact_s, n = job
    views = build_views(h, cals, anchor, z)
    if views is None:
        return None, contact_s, False
    gap, touch, contact_s = new_gap(t, views, h, contacts, contact_s, flags, anchor)
    click = next((m for m in map(CLICK.match, flags) if m), None)
    t_impact = (float(click.group(1)), max(int(click.group(2)), 1) / 1000) if click else None
    w = impact_window(gap, touch)
    if t_impact and not w[0] - 0.01 <= t_impact[0] <= w[1] + 0.01:
        t_impact = None                   # a click outside the contact is not this impact's
    if t_impact is None and touch:
        t_impact = touch_time(gap, touch)
    hr = fit_hit(views, t, gap, wc, tuple(cage["floor_m"]), cage["floor_sd_m"], heights=height, n_draws=n,
                 rng=np.random.default_rng([zlib.crc32(fid.encode()), int(1000 * abs(t))]), prefer=anchor,
                 t_impact=t_impact, sizes=size)
    fl = hr.diagnostics.setdefault("flags", [])
    fl += [f for f in flags if f.startswith(("found by its sound", "robot names"))]
    if touch:
        fl.append("measured through the contact, at first touch" + (
            f", after-hit from when the robots parted ({touch[1] - touch[2]:.2f} s later)" if touch[1] > touch[2] else ""))
        if any(f.startswith("found by its sound") for f in flags):
            distrust_heard_shove(hr, touch)
    if t_impact and click and t_impact[0] == float(click.group(1)):
        fl.append(click.string)
    return hr, contact_s, gap != h["gap"]


def frames(pv: dict, slot: int) -> dict:
    """Each camera's frame counts in one robot's stored fit."""
    return {c: (v["n_pre"], v["n_post"]) for c, v in pv.get(f"slot{slot}", {}).get("views", {}).items()}


def fight_jobs(con: sqlite3.Connection, tracks: Path, row: tuple, n_draws: int, count: dict) -> list:
    fid, tour, game, wc, cage, notes, s0, s1 = row
    path = tracks / f"{tour}__{game}__windows.npz"
    if not path.exists():
        return []
    cals = {f.name[len(f"{tour}__{game}__"):-len(".calib.yaml")]: Calibration.load(f)
            for f in tracks.glob(f"{tour}__{game}__*.calib.yaml")}
    text = "\n".join(json.loads(notes))
    m = re.search(r"geometry matches (\S+) to", text) or re.search(r"disagrees with anchor (\S+) ", text)
    anchor = m.group(1) if m else next(iter(cals), None)
    line = next((n for n in json.loads(notes) if n.startswith("robot heights from the low cameras: ")), "")
    height = [float(m.group(1)) if (m := re.search(re.escape(n) + r" ([\d.]+) m(?:,|$)", line)) else np.nan for n in (s0, s1)]
    pr = config.league()["priors"]["centroid_height_m"][wc]
    hits, contacts = read_windows(path)
    size, out = sizes(tracks, tour, game, wc), []
    for hid, t, flags, contact_s, pv in con.execute(
            "SELECT hit_id, t, flags, contact_s, per_view FROM hits WHERE fight_id = ?", (fid,)):
        h, flags = hits.get(f"{t:.3f}"), json.loads(flags)
        if h is None or any("measured in 3-D" in f for f in flags):
            count["no stored positions" if h is None else "thrown, measured in 3-D: left"] += 1
            continue
        out.append((hid, json.loads(pv), (fid, t, h, contacts, cals, anchor, 0.5 * (pr["low"] + pr["high"]), wc,
                                          config.cage_spec(cage, wc), height, size, flags, contact_s, n_draws)))
    return out


def redo(con: sqlite3.Connection, tracks: Path, part=(0, 1), n_draws: int = 2000) -> tuple[list, dict]:
    """Every hit whose fit changed: [(hit id, robots replaced, fit, contact seconds)], and the counts."""
    from collections import Counter
    count, found = Counter(), []
    rows = con.execute("SELECT fight_id, tournament_id, game_id, weight_class, cage, notes, slot0, slot1 FROM fights "
                       "ORDER BY fight_id").fetchall()[part[0]::part[1]]
    for i in range(0, len(rows), 150):          # a block of fights at a time
        jobs = [j for r in rows[i:i + 150] for j in fight_jobs(con, tracks, r, n_draws, count)]
        for (hid, _, _), res in zip(jobs, run_parallel(changed, [(j[2], j[1]) for j in jobs])):
            if isinstance(res, Exception):
                raise res
            count["hits looked at"] += 1
            if res is None:
                count["no calibration stored: left"] += 1
                continue
            slots, hr, contact_s, moved = res
            count["contact moved"] += moved
            if slots:
                count["hits changed"] += 1
                count["robots changed"] += len(slots)
                found.append((hid, slots, hr, contact_s))
        print(f"{min(i + 150, len(rows))} of {len(rows)} fights, {count['hits changed']} hits changed", flush=True)
    return found, count


def plan(con: sqlite3.Connection, found: list) -> tuple[list, list]:
    """The rows to write: (rows to delete, [(hit id, new hit columns, new quantities)]). Marks set after the
    stored fit (a launch, an unchecked shove) are put on the new numbers too."""
    slots_of = {hid: slots for hid, slots, _, _ in found}
    q_ids: dict = {}                       # the database has no index by hit
    for q_id, hid, slot, name in con.execute("SELECT q_id, hit_id, slot, name FROM quantities"):
        if hid in slots_of and not name.startswith("weapon_"):
            q_ids.setdefault(hid, []).append((q_id, slot, name))
    drop, new = [], []
    for hid, slots, hr, contact_s in found:
        fid, pv, b0, b1 = con.execute("SELECT fight_id, per_view, birge_slot0, birge_slot1 FROM hits WHERE hit_id = ?",
                                      (hid,)).fetchone()
        clean = con.execute("SELECT slot0_clean, slot1_clean FROM fights WHERE fight_id = ?", (fid,)).fetchone()
        stays = {}                         # a robot not replaced: whether its numbers count
        for q_id, slot, name in q_ids.get(hid, []):
            notes = con.execute("SELECT notes FROM quantities WHERE q_id = ?", (q_id,)).fetchone()[0] or ""
            if slot is not None and (m := LATER.match(notes)):
                drop_robot(hr, slot, m.group(1), keep=KEPT)
            if slot is None or (slot in slots and name not in KEPT):
                drop.append(q_id)
            elif name == "dv":
                stays[slot] = not notes.startswith(NOT_VALID_NOTE)
        flags = list(dict.fromkeys(hr.diagnostics["flags"]))
        counts = [stays[s] if s in stays else f"slot{s}.dv" in hr.quantities
                  and not hr.quantities[f"slot{s}.dv"].notes.startswith(NOT_VALID_NOTE) for s in range(2)]
        views, now, birge = json.loads(pv), json.loads(store._per_view_json(hr)), [b0, b1]
        for s in slots:
            views[f"slot{s}"] = now.get(f"slot{s}", dict(used=[], views={}))
            birge[s] = float(hr.per_view.get(f"slot{s}", {}).get("birge", np.nan))
        rows = []
        for name, q in hr.quantities.items():
            slot = int(name[4]) if name.startswith("slot") else None
            if slot is not None and slot not in slots:
                continue
            sm = q.summary()
            rows.append((fid, hid, None if slot is None else clean[slot], slot, name if slot is None else name.split(".", 1)[1],
                         q.unit, *(sm[k] for k in ("p2_5", "p5", "p50", "p95", "p97_5", "mean", "sd", "n")),
                         store._blob(q.samples), q.notes))
        new.append(((*birge, int(any(counts)), json.dumps(flags), contact_s, json.dumps(views), hid), rows))
    return drop, new


def write(con: sqlite3.Connection, drop: list, new: list, bak: Path) -> None:
    """Copy the old rows to bak, check the copy, then put the new ones in: all of it or none of it."""
    if bak.exists():
        raise SystemExit(f"{bak} exists already: an earlier run's backup. Move it first.")
    con.execute("ATTACH ? AS bak", (str(bak),))
    con.execute("CREATE TEMP TABLE d (q_id INTEGER PRIMARY KEY)")
    con.execute("CREATE TEMP TABLE h (hit_id INTEGER PRIMARY KEY)")
    con.executemany("INSERT INTO d VALUES (?)", ((q,) for q in drop))
    con.executemany("INSERT INTO h VALUES (?)", ((hit[-1],) for hit, _ in new))
    con.execute("CREATE TABLE bak.quantities AS SELECT * FROM main.quantities WHERE q_id IN (SELECT q_id FROM d)")
    con.execute("CREATE TABLE bak.hits AS SELECT * FROM main.hits WHERE hit_id IN (SELECT hit_id FROM h)")
    con.commit()
    n = [con.execute(f"SELECT count(*) FROM bak.{t}").fetchone()[0] for t in ("quantities", "hits")]
    con.execute("DETACH bak")
    if n != [len(drop), len(new)]:
        raise SystemExit(f"backup is not complete: {n} rows of {[len(drop), len(new)]}")
    with con:
        con.executemany("DELETE FROM quantities WHERE q_id = ?", ((q,) for q in drop))
        for hit, rows in new:
            con.execute("UPDATE hits SET birge_slot0 = ?, birge_slot1 = ?, valid = ?, flags = ?, contact_s = ?, "
                        "per_view = ? WHERE hit_id = ?", hit)
            con.executemany("INSERT INTO quantities (fight_id, hit_id, robot, slot, name, unit, p2_5, p5, p50, p95, p97_5, "
                            "mean, sd, n, samples, notes) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)


if __name__ == "__main__":
    a = sys.argv[1:]
    part = (0, 1)
    if "--part" in a:
        i = a.index("--part")
        part = int(a[i + 1]), int(a[i + 2])
        del a[i:i + 3]
    dry = "--dry" in a
    a = [x for x in a if x != "--dry"]
    db = Path(a[0]) if a else config.Settings().db_path
    con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True) if dry else store.connect(db)
    found, count = redo(con, db.parent / "tracks", part)
    drop, new = plan(con, found)
    if not dry and new:
        write(con, drop, new, db.with_name(f"hits_before_{dt.date.today()}.sqlite"))
    print(dict(count), f"{len(drop)} rows replaced by {sum(len(r) for _, r in new)}", "(dry: nothing written)" if dry else "")
