"""Write a processed fight to a folder: results, samples, tracks, figures and hit windows (no video)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def save_windows(path: Path, res) -> None:
    """What each hit was fitted from, for checking it later without the video: the contact gap and every
    camera's window of both robots (frame times, pixel centroids, usable frames, the image size). Keys are
    "<t>.gap" and "<t>.<camera>.t / .uv / .good / .wh", t the hit time to the millisecond. Every contact
    the resolver worked through, measured or not: "contact@<gap start>.span / .t / .xy / .yaw / .ok / .sizes"
    (floor positions in metres, both robots in slot order)."""
    arrs = {}
    for c in getattr(res, "contacts", []):
        for f, v in c.items():
            arrs[f"contact@{c['gap'][0]:.3f}.{'span' if f == 'gap' else f}"] = np.asarray(v)   # not ".gap": that marks a hit
    for h in res.hits:
        if "views" not in h:
            continue
        k = f"{h['t']:.3f}"
        arrs[f"{k}.gap"] = np.asarray(h["result"].gap, float)
        for a, b in zip(*h["views"]):          # each camera's two robots
            c = f"{k}.{a.camera}"
            arrs[f"{c}.t"], arrs[f"{c}.uv"] = a.t, np.stack([a.uv, b.uv], 1)
            arrs[f"{c}.good"], arrs[f"{c}.wh"] = np.stack([a.good, b.good], 1), np.array([a.calib.width, a.calib.height])
            if a.theta is not None and b.theta is not None:      # headings (for the contact view: box yaw)
                arrs[f"{c}.theta"] = np.stack([a.theta, b.theta], 1)
    if arrs:
        np.savez_compressed(path, **arrs)


def export_fight(s, tournament: str, game: str, out: Path, res=None) -> None:
    """Results only (no video): summary.json, quantity samples (npz), tracks (npz), figures."""
    import shutil
    from . import store
    out.mkdir(parents=True, exist_ok=True)
    con = store.connect(s.db_path)
    fid = f"{tournament}/{game}"
    cols = [d[1] for d in con.execute("PRAGMA table_info(fights)")]
    row = con.execute("SELECT * FROM fights WHERE fight_id = ?", (fid,)).fetchone()
    summary = dict(fight=dict(zip(cols, row)) if row else None, hits=[], events=[])
    if row:                                      # what kind of weapon each robot has, from the NHRL wiki
        from .archetype import Wiki, as_dict, lookup
        f = dict(zip(cols, row))
        summary["robots"] = [as_dict(lookup(f[k], Wiki(s))) for k in ("slot0", "slot1") if f.get(k)]
    samples = {}
    for hid, t, dv, cams, b0, b1, valid, flags, contact_s, identity_p, per_view in con.execute(
            "SELECT hit_id, t, coarse_dv, cameras, birge_slot0, birge_slot1, valid, flags, contact_s, identity_p, per_view "
            "FROM hits WHERE fight_id = ? ORDER BY t", (fid,)):
        qs = {}
        for name, slot, unit, p5, p50, p95, mean, sd, blob, notes in con.execute(
                "SELECT name, slot, unit, p5, p50, p95, mean, sd, samples, notes FROM quantities WHERE hit_id = ?", (hid,)):
            key = f"slot{slot}.{name}" if slot is not None else name
            qs[key] = dict(unit=unit, p5=p5, p50=p50, p95=p95, mean=mean, sd=sd, notes=notes or "")
            samples[f"hit{hid}.{key}"] = store.samples_from_blob(blob).astype(np.float32)
        summary["hits"].append(dict(hit_id=hid, t=t, coarse_dv=dv, cameras=json.loads(cams), birge=[b0, b1],
                                    valid=bool(valid), flags=json.loads(flags or "[]"), contact_s=contact_s,
                                    identity_p=identity_p, per_view=json.loads(per_view or "{}"), quantities=qs))
    for kind, slot, robot, t0, t1, p, ev in con.execute(
            "SELECT kind, slot, robot, t_start, t_end, probability, evidence_json FROM events WHERE fight_id = ? "
            "ORDER BY t_start", (fid,)):
        summary["events"].append(dict(kind=kind, slot=slot, robot=robot, t_start=t0, t_end=t1, probability=p,
                                      evidence=json.loads(ev)))
    wa = getattr(res, "weapons", None)           # each weapon tone, and loudness evidence of whose it is
    if wa is not None:
        from .weapon import families
        loud = {r["weapon"]: r for r in getattr(wa, "loudness", [])}
        summary["weapons"] = [dict(fam, loudness=loud.get(fam["weapon"])) for fam in families(wa.timelines)]
    own = {}
    for label, robot, p, pb in con.execute("SELECT label, robot, p, p_background FROM weapon_owners WHERE fight_id = ?",
                                           (fid,)):
        own.setdefault(label, dict(background=pb))[robot] = p
    if own:                                      # from the last `roborcv owners` fit
        summary["weapon_owners"] = own
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float), encoding="utf-8")
    if samples:
        np.savez_compressed(out / "samples.npz", **samples)
    for f in [*s.tracks_dir.glob(f"{tournament}__{game}__*.npz"), *s.tracks_dir.glob(f"{tournament}__{game}__*.calib.yaml")]:
        shutil.copy(f, out / f.name)
    for f in (s.data_dir / "figures").glob(f"{tournament}__{game}_*"):
        shutil.copy(f, out / f.name)
    if res is not None:
        from . import report
        (out / "report.txt").write_text(report.fight_text(res), encoding="utf-8")
