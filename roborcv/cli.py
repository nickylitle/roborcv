"""roborcv command line.

  roborcv fights TOURNAMENT                     list fights (cached API metadata)
  roborcv calibrate TOURNAMENT GAME CAMERA      mark floor corners/edges once per camera per event
  roborcv process TOURNAMENT GAME               track, measure hits, detect events, store results
  roborcv summary [--robot NAME] [--weight N]   distributions and failure rates from the database
                  [--owners CSV]                and weapon numbers per robot from tone owners
  roborcv owners [--sweeps N] [--chains K]      whose weapon is each tone, fitted over all stored fights
  roborcv validate --trials N [--real-noise]    synthetic ground-truth coverage test

Video is streamed from BrettZone and never kept, unless --local-dir points at files you already have.
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import logging
import sys
from pathlib import Path

import numpy as np

from . import config


def _record(bz, t, g):
    from .api import build_record
    return build_record(bz.fight(t, g), bz.video_feeds(t, g), bz.stats(t, g), bz.moments(t, g), bz.transcript(t, g))


def event_key(tournament_id: str, cage: str) -> str:
    """Calibrations are shared by every fight in the same cage at the same event."""
    base = tournament_id
    for suf in ("_3lb", "_12lb", "_30lb", "_fs"):
        if base.endswith(suf):
            base = base[: -len(suf)]
    return f"{base}_cage{cage}"


def _local(local_dir: str | None, t: str, g: str, camera: str) -> str | None:
    if not local_dir:
        return None
    hits = glob.glob(str(Path(local_dir) / f"{t}__{g}__{camera}-*.mp4")) or glob.glob(str(Path(local_dir) / f"{camera}-*.mp4"))
    return hits[0] if hits else None


def cmd_archetype(a, s):
    from .archetype import Wiki, lookup
    wiki = Wiki(s)
    for n in a.robots:
        print(lookup(n.replace("_", " "), wiki, refresh=a.refresh).describe())


def cmd_fights(a, s):
    from .api import BrettZone
    bz = BrettZone(s)
    data = bz.tournament_fights(a.tournament)
    for f in data.get("fights", []):
        print(f"{f['id']:24s} {f.get('cage', ''):8s} {f['player1']:>22s} v {f['player2']:<22s} "
              f"{f.get('winAnnotation', ''):4s} cams={f.get('cams')}")


def cmd_calibrate(a, s):
    from .api import BrettZone
    from .camera import LENS_IPHONE_15_PRO_ULTRAWIDE, calibrate, click_calibration_points
    from .media import sample_frames
    bz = BrettZone(s)
    rec = _record(bz, a.tournament, a.game)
    r = next(x for x in rec.recordings if x.camera == a.camera)
    src = _local(a.local_dir, a.tournament, a.game, a.camera) or (r.url_720 or r.url_original)
    (t, img), = sample_frames(src, [float(rec.fight_start_offset or 0) + 1.0])
    cage = config.cage_spec(rec.cage, rec.weight_class)
    if a.points:
        pts = json.loads(Path(a.points).read_text())
    else:
        pts = click_calibration_points(img)
    corners = np.array([p if p is not None else [np.nan, np.nan] for p in pts["corners"]], float)
    if len(corners) < 4:
        corners = np.vstack([corners, np.full((4 - len(corners), 2), np.nan)])
    cal = calibrate(a.camera, rec.cage, img.shape[1], img.shape[0], tuple(cage["floor_m"]), corners,
                    [np.array(e, float).reshape(-1, 2) for e in pts["edges"]],
                    height_prior_m=tuple(a.height_prior) if a.height_prior else None,
                    lens_prior=LENS_IPHONE_15_PRO_ULTRAWIDE)
    out = s.calib_dir / event_key(a.tournament, rec.cage) / f"{a.camera}.yaml"
    cal.save(out)
    print(f"saved {out}  rms {cal.rms_px:.2f} px  camera at {np.round(cal.center, 2)} m")


REPO_CALIB_DIR = Path(__file__).resolve().parents[1] / "calibrations"


def find_calibration(s, key: str, camera: str) -> Path | None:
    """Calibrations shipped in the repo (checked, shared through git) win; otherwise a local one made
    on this machine (calibrate-auto, or clicks)."""
    for base in (REPO_CALIB_DIR, s.calib_dir):
        p = base / key / f"{camera}.yaml"
        if p.exists():
            return p
    return None


def pick_audio_source(rec, local_dir, t, g, small: bool = False) -> str | None:
    """First fixed camera (preferred ones first) whose audio track is not silent. Some cameras record
    a silent track; the program feed has commentary over the arena sound, so it is never used here."""
    from .media import read_audio
    pref = [p.lower() for p in config.league()["cameras"]["preferred_audio"]]
    recs = [r for r in rec.recordings if r.role == "fixed"]
    recs.sort(key=lambda r: pref.index(config.short_camera_name(r.camera).lower())
              if config.short_camera_name(r.camera).lower() in pref else len(pref))
    off = float(rec.fight_start_offset or 0.0)
    for r in recs:
        path = _local(local_dir, t, g, r.camera) or ((r.url_360 or r.url_720) if small else None) \
            or (r.url_720 or r.url_original)
        try:
            sr, x, _ = read_audio(path, off, off + 20.0)
        except Exception:  # noqa: BLE001
            continue
        if x.size and float(np.sqrt(np.mean(x.astype(float) ** 2))) > 1e-3:
            return path
    return None


def cmd_process(a, s):
    from .api import BrettZone
    from .camera import Calibration, plausible_camera
    from .pipeline import CameraSource, process_fight
    from . import store, report
    bz = BrettZone(s)
    rec = _record(bz, a.tournament, a.game)
    key = event_key(a.tournament, rec.cage)
    specs = config.load_robot_specs(a.robots)
    sources = []
    for r in rec.recordings:
        if r.role != "fixed" or (a.cameras and r.camera not in a.cameras):
            continue
        cp = find_calibration(s, key, r.camera)
        cal = Calibration.load(cp) if cp else None
        if cal is not None and REPO_CALIB_DIR in cp.parents:
            cal.notes = (cal.notes + " | checked").strip(" |")       # shipped in the repo: looked at by eye
        if cal is not None and not plausible_camera(cal, tuple(config.cage_spec(rec.cage, rec.weight_class)["floor_m"])):
            print(f"{r.camera}: ignoring implausible calibration {cp} (camera at {np.round(cal.center, 1).tolist()})")
            cal = None
        path = _local(a.local_dir, a.tournament, a.game, r.camera) or (r.url_720 or r.url_original)
        sources.append(CameraSource(r, path, cal, offset_s=float(rec.fight_start_offset or 0.0)))
    audio_src = pick_audio_source(rec, a.local_dir, a.tournament, a.game)
    if not any(x.calib for x in sources):
        print(f"no calibrated cameras for {key}; run `roborcv calibrate` first. Events from audio and BrettZone only.")
    res = process_fight(rec, sources, s, audio_source=audio_src,
                        specs=(specs.get(rec.clean[0]), specs.get(rec.clean[1])), fine=a.fine, contact=a.contact)
    from .archetype import Wiki, lookup
    wiki = Wiki(s)
    res.notes += ["archetype " + lookup(n, wiki).describe() for n in rec.names]
    con = store.connect(s.db_path)
    store.save_fight(con, res)
    for f in [*s.tracks_dir.glob(f"{a.tournament}__{a.game}__*.npz"), *s.tracks_dir.glob(f"{a.tournament}__{a.game}__*.calib.yaml")]:
        f.unlink()                                  # a re-run replaces this fight's earlier tracks
    for cam, tr in res.tracks.items():
        tr.save(s.tracks_dir / f"{a.tournament}__{a.game}__{cam}.npz")
        if tr.meta.get("calib") is not None:        # the camera as refitted to this fight's cage edges
            tr.meta["calib"].save(s.tracks_dir / f"{a.tournament}__{a.game}__{cam}.calib.yaml")
    save_windows(s.tracks_dir / f"{a.tournament}__{a.game}__windows.npz", res)
    for cam, w in res.witnesses.items():          # low cameras: heights per frame (no video kept)
        np.savez_compressed(s.tracks_dir / f"{a.tournament}__{a.game}__{cam}_witness.npz", t=w.t, seen=w.seen,
                            z_top=w.z_top, z_bot=w.z_bot, lag_s=w.lag_s)
    if res.spectrogram is not None:
        report.plot_spectrogram(res.spectrogram, res.tones, s.data_dir / "figures" / f"{a.tournament}__{a.game}_tones.png",
                                f"{rec.names[0]} v {rec.names[1]}: weapon tones",
                                [(e.t_start, f"{e.kind} ({rec.names[e.slot] if e.slot is not None else '?'})")
                                 for e in res.events if e.probability >= 0.5][:8])
    if res.tracks:
        from .pipeline import reference_track
        ref = reference_track(res)
        src = next((x for x in sources if x.recording.camera == ref.camera), None)
        try:
            report.identity_sheet(src.path, src.offset_s, ref, rec.names,
                                  s.data_dir / "figures" / f"{a.tournament}__{a.game}_identity.jpg")
        except Exception as e:  # noqa: BLE001
            print(f"identity sheet skipped: {e}")
    print(report.fight_text(res))
    if a.export:
        export_fight(s, a.tournament, a.game, Path(a.export), res)


def cmd_clip(a, s):
    """Cut short 4K windows (true timestamps, no re-encode) around hits, straight from BrettZone."""
    from .api import BrettZone
    from .media import remux_window
    from . import store
    bz = BrettZone(s)
    rec = _record(bz, a.tournament, a.game)
    times = list(a.times or [])
    if not times:
        con = store.connect(s.db_path)
        times = [r[0] for r in con.execute("SELECT t FROM hits WHERE fight_id = ? ORDER BY t", (rec.fight_id,))]
    if not times:
        print("no hit times: pass --times or run `roborcv process` first")
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    off = float(rec.fight_start_offset or 0.0)
    total = 0
    for r in rec.recordings:
        if r.role != "fixed" or (a.cameras and r.camera not in a.cameras):
            continue
        for t in times:
            name = f"{a.tournament}__{a.game}__{r.camera}__4k_t{t:07.2f}.mp4"
            dst = out / name
            if dst.exists():
                continue
            info = remux_window(r.url_original, t + off - a.pad, t + off + a.pad, dst)
            info.update(camera=r.camera, url=r.url_original, fight_time=t, fight_start_offset=off)
            (out / (name[:-4] + ".json")).write_text(json.dumps(info))
            total += dst.stat().st_size
            print(f"{name}  {dst.stat().st_size / 1e6:.1f} MB")
    print(f"done: {total / 1e6:.0f} MB in {out}")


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
    for f in (s.data_dir / "figures").glob(f"{tournament}__{game}*"):
        shutil.copy(f, out / f.name)
    if res is not None:
        from . import report
        (out / "report.txt").write_text(report.fight_text(res), encoding="utf-8")


def cmd_export(a, s):
    export_fight(s, a.tournament, a.game, Path(a.out))


def mount_calibrations(camera: str, skip_key: str = "", root: Path | None = None, floor_m=None) -> list:
    """[(event key, Calibration)] checked fits of this camera at other events. A high camera with fewer
    than two of its own borrows the same camera of the other cages of its size: every cage of a size
    has its Overhead on the same mount (the 3 lb Cage 2, 5 and 6 Overheads sit within 0.3 m of each
    other). floor_m (the cage's size) turns that on. Low cameras are not pooled: their corners differ
    between cages."""
    from .camera import Calibration, is_high_camera
    root = root or REPO_CALIB_DIR
    cs = [(p.parent.name, Calibration.load(p)) for p in sorted(root.glob(f"*/{camera}.yaml")) if p.parent.name != skip_key]
    if len(cs) < 2 and floor_m is not None and is_high_camera(camera):
        cs = [(p.parent.name, c) for p in sorted(root.glob(f"*/Cage-*-{config.short_camera_name(camera)}.yaml"))
              if p.parent.name != skip_key and np.allclose((c := Calibration.load(p)).floor_m, floor_m)]
    return cs


def usual_camera_center(camera: str, skip_key: str = "", root: Path | None = None, floor_m=None):
    """Median position of a camera across the checked calibrations of other events (the cage cameras
    stay on the same mounts, within about 0.25 m, from event to event; see mount_calibrations). None
    with fewer than two."""
    cs = [c.center for _, c in mount_calibrations(camera, skip_key, root, floor_m)]
    return np.median(cs, axis=0) if len(cs) >= 2 else None


def calibrate_camera(tries: list, camera: str, cage: str, floor_m: tuple, marks: dict | None, key: str,
                     ref: tuple | None = None):
    """calibrate-auto for one camera: tries = [(label, image)], robot-free median first. Returns
    (calibration or None, info, image used). The first fit that passes every check wins, so views that
    fit already fit as before. After the floor edges of each image:
      * a high camera: each image again with the floor colour fitted for uneven light
        (camera.floor_region), then the checked fits of its usual mount re-fitted to this view's edges
        (camera.calibrate_from_mount);
      * a low camera, given ref = (calibration, image) of a high camera of the same fight: its floor
        print matched to the high camera's (camera.calibrate_from_print). A low camera's edge fit must
        also agree with that print: its far edges can land on the skirt's outer face."""
    from .camera import (auto_calibrate, calibrate_from_marks, calibrate_from_mount, calibrate_from_print,
                         floor_image, is_high_camera, plausible_camera, print_agreement)
    cal, info, img = None, {}, tries[-1][1]
    reasons = []
    high = is_high_camera(camera)
    starts = mount_calibrations(camera, key, floor_m=floor_m)
    usual = np.median([c.center for _, c in starts], axis=0) if len(starts) >= 2 else None
    if marks is not None:
        attempts = [(lb + " (repo marks)", im, lambda im: calibrate_from_marks(im, camera, cage, floor_m, marks))
                    for lb, im in tries]
    else:
        attempts = [(lb, im, lambda im: auto_calibrate(im, camera, cage, floor_m)) for lb, im in tries]
        if high:
            attempts += [(lb + " (uneven light)", im,
                          lambda im: auto_calibrate(im, camera, cage, floor_m, uneven_light=True)) for lb, im in tries]
            if starts:
                attempts.append((tries[0][0] + " (usual mount)", tries[0][1],
                                 lambda im: calibrate_from_mount(im, camera, starts)))
        elif ref is not None:
            attempts.append((tries[0][0] + f" (floor print, {ref[0].camera})", tries[0][1],
                             lambda im: calibrate_from_print(im, camera, ref[0], ref[1])))
    ref_top = floor_image(ref[0], ref[1]) if ref is not None and not high and marks is None else None
    for label, im, fit in attempts:
        c_, i_ = fit(im)
        if c_ is not None and not plausible_camera(c_, floor_m):
            i_ = dict(i_, reason=f"implausible camera position {np.round(c_.center, 1).tolist()}")
            c_ = None
        if c_ is not None and usual is not None and np.linalg.norm(c_.center - usual) > 0.6:
            i_ = dict(i_, reason=f"camera at {np.round(c_.center, 2).tolist()}, "
                                 f"{np.linalg.norm(c_.center - usual):.2f} m from its usual mount")
            c_ = None
        if c_ is not None and ref_top is not None and "floor print" not in label:
            agree = print_agreement(c_, im, *ref_top)
            if agree < 0.5:
                i_ = dict(i_, reason=f"floor print disagrees with {ref[0].camera} (agreement {agree:.2f})")
                c_ = None
        reasons.append(f"{label}: {i_.get('reason') or 'ok'}")
        if c_ is not None:
            cal, info, img = c_, dict(i_, image=label), im
            break
        info = i_
    info["tries"] = reasons
    return cal, info, img


def cmd_calibrate_auto(a, s):
    """No-click calibration of every fixed camera of a fight; writes overlays for checking. A camera with
    checked marks in the repo (calibrations/marks) is fitted from those instead of from detected edges.
    Nothing in the repo is written: each calibration is saved in the data folder and, with --export, in
    the export folder too (for the worker, the job's outbox)."""
    import cv2
    from .api import BrettZone
    from .camera import floor_corners, is_high_camera
    from .media import median_image, sample_frames
    bz = BrettZone(s)
    rec = _record(bz, a.tournament, a.game)
    cage = config.cage_spec(rec.cage, rec.weight_class)
    floor_m = tuple(cage["floor_m"])
    key = event_key(a.tournament, rec.cage)
    out = Path(a.export) if a.export else s.data_dir / "figures"
    out.mkdir(parents=True, exist_ok=True)
    off = float(rec.fight_start_offset or 0)
    dur = (rec.stop_unix - rec.start_unix) if (rec.stop_unix and rec.start_unix) else (rec.timer_s or 120)
    report = {}
    ref = None          # the first high camera that fits (Overhead first): the low cameras' floor print
    order = sorted((r for r in rec.recordings if r.role == "fixed"),
                   key=lambda r: (not is_high_camera(r.camera), "Overhead" not in r.camera))
    for r in order:
        src = _local(a.local_dir, a.tournament, a.game, r.camera) or (r.url_720 or r.url_original)
        # a robot-free median of the whole fight first, then the single frame
        tries = []
        try:
            med = median_image(src, off, off + dur)
            if med is not None:
                tries.append(("median", med))
        except Exception as e:  # noqa: BLE001
            print(r.camera, f"median image failed ({e})")
        (t, frame), = sample_frames(src, [off + a.at])
        tries.append((f"t={a.at:g}s", frame))
        mp = REPO_CALIB_DIR / "marks" / key / f"{r.camera}.json"
        marks = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else None
        cal, info, img = calibrate_camera(tries, r.camera, rec.cage, floor_m, marks, key, ref)
        if cal is not None and ref is None and is_high_camera(r.camera):
            ref = (cal, img)
        vis = img.copy()
        if cal is not None:
            cal.save(s.calib_dir / key / f"{r.camera}.yaml")
            if a.export:
                cal.save(out / key / f"{r.camera}.yaml")
            cv2.polylines(vis, [r.astype(np.int32) for r in cal.floor_outline_px()], False, (0, 255, 255), 2)
            for k, c in enumerate(floor_corners(*floor_m)):
                uv = cal.to_image(c[None])[0]
                if np.isfinite(uv).all() and 0 < uv[0] < img.shape[1] and 0 < uv[1] < img.shape[0]:
                    cv2.putText(vis, f"c{k}", (int(uv[0]) + 6, int(uv[1]) - 6), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        else:
            # an earlier run's fit of this camera would still be used: set it aside
            old = s.calib_dir / key / f"{r.camera}.yaml"
            if old.exists():
                old.replace(old.with_suffix(".yaml.rejected"))
        cv2.imwrite(str(out / f"calib_{key}_{r.camera}.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 85])
        report[r.camera] = dict(ok=cal is not None, **{k: v for k, v in info.items() if k != "lines"})
        if cal is not None:
            report[r.camera].update(f_over_width=cal.theta[0] / cal.width, k1=cal.theta[1], k2=cal.theta[2])
        print(r.camera, "OK" if cal is not None else f"FAILED: {info.get('reason')}")
    (out / f"calib_{key}.json").write_text(json.dumps(report, indent=1, default=float), encoding="utf-8")


def cmd_frames(a, s):
    """Export one robot-free image per fixed camera (median of the fight's keyframes) for marking."""
    import cv2
    from .api import BrettZone
    from .media import median_image
    bz = BrettZone(s)
    rec = _record(bz, a.tournament, a.game)
    key = event_key(a.tournament, rec.cage)
    out = Path(a.out) if a.out else s.data_dir / "frames"
    out.mkdir(parents=True, exist_ok=True)
    off = float(rec.fight_start_offset or 0)
    dur = (rec.stop_unix - rec.start_unix) if (rec.stop_unix and rec.start_unix) else (rec.timer_s or 120)
    for r in rec.recordings:
        if r.role != "fixed":
            continue
        src = _local(a.local_dir, a.tournament, a.game, r.camera) or (r.url_720 or r.url_original)
        try:
            img = median_image(src, off, off + dur)
        except Exception as e:  # noqa: BLE001
            print(r.camera, f"failed ({e})")
            continue
        if img is None:
            print(r.camera, "too few frames")
            continue
        f = out / f"frame_{key}_{r.camera}.jpg"
        cv2.imwrite(str(f), img, [cv2.IMWRITE_JPEG_QUALITY, 93])
        print(r.camera, f.name, img.shape[1], "x", img.shape[0])


def cmd_sheet(a, s):
    """Identity contact sheet of one camera's saved track (from `process`) at chosen fight times."""
    from .api import BrettZone
    from .track import TrackResult
    from . import report
    rec = _record(BrettZone(s), a.tournament, a.game)
    cams = [r for r in rec.recordings if r.role == "fixed" and (s.tracks_dir / f"{a.tournament}__{a.game}__{r.camera}.npz").exists()]
    if a.camera:
        cams = [r for r in cams if r.camera == a.camera]
    if not cams:
        print("no saved track for that camera: run `roborcv process` first")
        return 1
    r = cams[0]
    tr = TrackResult.load(s.tracks_dir / f"{a.tournament}__{a.game}__{r.camera}.npz")
    src = _local(a.local_dir, a.tournament, a.game, r.camera) or (r.url_720 or r.url_original)
    out = Path(a.out) if a.out else s.data_dir / "figures"
    out.mkdir(parents=True, exist_ok=True)
    dst = out / f"{a.tournament}__{a.game}__{r.camera}_sheet.jpg"
    report.identity_sheet(src, float(rec.fight_start_offset or 0), tr, rec.names, dst, times=a.times)
    print(f"wrote {dst.name}")


def cmd_overlay(a, s):
    """Diagnostic video of a processed fight: one camera's stretch with tracks, headings, hits and events
    drawn on it, plus a CSV of every frame's numbers."""
    from .api import BrettZone
    from .camera import Calibration
    from .pipeline import ROBOT_RADIUS_M
    from .track import TrackResult
    from . import overlay, store
    rec = _record(BrettZone(s), a.tournament, a.game)
    cams = [r for r in rec.recordings if r.role == "fixed" and (s.tracks_dir / f"{a.tournament}__{a.game}__{r.camera}.npz").exists()]
    cams = [r for r in cams if a.camera in r.camera] if a.camera else \
        sorted(cams, key=lambda r: [n in r.camera for n in ("Overhead-High", "Ceiling-High")], reverse=True)
    if not cams:
        print("no saved track for that camera: run `roborcv process` first")
        return 1
    r = cams[0]
    tr = TrackResult.load(s.tracks_dir / f"{a.tournament}__{a.game}__{r.camera}.npz")
    calp = find_calibration(s, event_key(a.tournament, rec.cage), r.camera)
    if calp is None:
        print(f"no calibration for {r.camera}")
        return 1
    wc = rec.weight_class
    pri = config.league()["priors"]["centroid_height_m"][wc]
    con = store.connect(s.db_path)
    fid = f"{a.tournament}/{a.game}"
    t1 = a.end if a.end is not None else a.start + 20.0
    src = _local(a.local_dir, a.tournament, a.game, r.camera) or (r.url_original if a.full_res else (r.url_720 or r.url_original))
    out = Path(a.out) if a.out else s.data_dir / "figures"
    out.mkdir(parents=True, exist_ok=True)
    dst = out / f"{a.tournament}__{a.game}__{config.short_camera_name(r.camera)}__{a.start:.1f}-{t1:.1f}s.mp4"
    cal = Calibration.load(calp).scaled(tr.width, tr.height)
    if not np.isfinite(tr.meta["heading_front_rad"]).any():   # a track saved before fronts were learned
        from .pipeline import forward_heading
        tr.meta["calib"] = cal
        forward_heading(tr, 0.5 * (pri["low"] + pri["high"]))
    info = overlay.render_overlay(src, float(rec.fight_start_offset or 0), tr, cal,
                                  rec.names, 0.5 * (pri["low"] + pri["high"]), ROBOT_RADIUS_M[wc], a.start, t1, dst,
                                  overlay.stored_hits(con, fid, rec.names), overlay.stored_events(con, fid),
                                  tuple(a.show) if a.show else overlay.SHOW)
    print(f"wrote {dst.name} ({info['frames']} frames) and its CSV")


def cmd_calibrate_marks(a, s):
    """Calibrate one camera from a marks file (rough edges and corners) on an exported frame."""
    import cv2
    from .api import BrettZone
    from .camera import calibrate_from_marks, floor_corners
    rec = _record(BrettZone(s), a.tournament, a.game)
    cage = config.cage_spec(rec.cage, rec.weight_class)
    floor_m = tuple(cage["floor_m"])
    img = cv2.imread(a.image)
    marks = json.loads(Path(a.marks).read_text())
    cal, info = calibrate_from_marks(img, a.camera, rec.cage, floor_m, marks)
    print(json.dumps(info, default=float))
    if cal is None:
        return 1
    key = event_key(a.tournament, rec.cage)
    dest = Path(a.save) if a.save else s.calib_dir / key / f"{a.camera}.yaml"
    cal.save(dest)
    vis = img.copy()
    cv2.polylines(vis, [r.astype(np.int32) for r in cal.floor_outline_px()], False, (0, 255, 255), 2)
    for k, c in enumerate(floor_corners(*floor_m)):
        uv = cal.to_image(c[None])[0]
        if np.isfinite(uv).all() and 0 < uv[0] < img.shape[1] and 0 < uv[1] < img.shape[0]:
            cv2.putText(vis, f"c{k}", (int(uv[0]) + 6, int(uv[1]) - 6), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    cv2.imwrite(str(dest.with_suffix(".check.jpg")), vis, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"saved {dest}  rms {cal.rms_px:.2f} px  camera at {np.round(cal.center, 2)} m  f {cal.theta[0]:.0f} px")


def cmd_rpm(a, s):
    """Weapon speed of one robot across its BrettZone fights, from the audio only."""
    from .api import BrettZone
    from .ask import FightTones, control_fights, find_robot_fights, fight_weapon_tones, rpm_answer
    bz = BrettZone(s)
    robot = a.robot.replace("_", " ")
    fights = find_robot_fights(bz, robot, a.weight_class, a.max_fights)
    print(f"{len(fights)} fights found for {robot}")

    def tones_of(f):
        rec = _record(bz, f["tournament"], f["game"])
        dur = (rec.stop_unix - rec.start_unix) if (rec.stop_unix and rec.start_unix) else (rec.timer_s or 180)
        path = pick_audio_source(rec, a.local_dir, f["tournament"], f["game"], small=True)
        if path is None:
            return None
        return fight_weapon_tones(rec, path, float(rec.fight_start_offset or 0), float(dur))

    controls = []
    if a.controls > 0:
        for f in control_fights(bz, fights, max_total=a.controls):
            try:
                fams = tones_of(f)
            except Exception as e:  # noqa: BLE001
                print(f"  control {f['tournament']}/{f['game']}: failed ({e})")
                continue
            if fams is None:
                continue
            controls.append(FightTones(f["tournament"], f["game"], f"{f['robot']} v {f['opponent']}", fams))
            print(f"  control {f['tournament']}/{f['game']} ({f['robot']} v {f['opponent']}): "
                  + (", ".join(f"{x['full_hz'] * 60:.0f}" for x in fams) or "no tone"))
    per = []
    for f in fights:
        try:
            fams = tones_of(f)
        except Exception as e:  # noqa: BLE001
            print(f"  {f['tournament']}/{f['game']}: failed ({e})")
            continue
        if fams is None:
            print(f"  {f['tournament']}/{f['game']}: no usable audio")
            continue
        per.append(FightTones(f["tournament"], f["game"], f["opponent"], fams))
        print(f"  {f['tournament']}/{f['game']} v {f['opponent']}: "
              + (", ".join(f"{x['full_hz'] * 60:.0f} rpm-equivalent ({x['seconds_on']:.0f} s)" for x in fams) or "no tone"))
    ans = rpm_answer(robot, per, controls=controls, teeth=a.teeth)
    for b in ans.get("background_tones", []):
        print(f"  not the robot: {b['rpm_equiv']} rpm-equivalent tone is also in {b['in_control_fights']} of fights without it")
    print(ans["answer"])
    if "assumption" in ans:
        print("note:", ans["assumption"])
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"rpm_{re.sub(r'[^A-Za-z0-9]+', '_', robot)}.json").write_text(json.dumps(ans, indent=1, default=float))


def cmd_worker(a, s):
    from .worker import main as worker_main
    worker_main(a.root, pull=a.pull, poll_s=a.poll, parallel=a.parallel)


def cmd_design(a, s):
    import sqlite3
    from . import design
    con = sqlite3.connect(f"file:{Path(s.db_path).as_posix()}?mode=ro", uri=True, timeout=30)   # read only
    for vs in (a.vs or [None]):
        print(design.format_numbers(design.design_numbers(con, a.weight, vs or None)), end="\n\n")


def cmd_summary(a, s):
    from . import store
    from .uncertainty import beta_interval
    con = store.connect(s.db_path)
    for kind in ("weapon_down", "fire", "immobile", "knockout", "drive_down"):
        rates = store.event_rates(con, kind, a.min_p, a.weight)
        rows = sorted(rates.items(), key=lambda kv: -kv[1][0] / max(kv[1][1], 1))
        if a.robot:
            rows = [r for r in rows if r[0] == a.robot.lower()]
        for robot, (k, n) in rows[: a.top]:
            r, lo, hi = beta_interval(k, n)
            print(f"{kind:12s} {robot:24s} {k}/{n} fights  rate {r:.2f} [90%: {lo:.2f} to {hi:.2f}]")
    for name in ("ke_total_delivered", "impulse", "dv"):
        ss = store.pooled_samples(con, name, a.robot, a.weight)
        if ss:
            med = np.array([np.median(x) for x in ss])
            print(f"{name}: {len(ss)} robot-hits, median of medians {np.median(med):.3g}, "
                  f"90% of hit medians in [{np.percentile(med, 5):.3g}, {np.percentile(med, 95):.3g}]")
    # weapon numbers per robot, from tones whose owner is known: the last `roborcv owners` fit, or a CSV
    owner_p = store.read_owner_probs(a.owners) if a.owners else store.owner_probs(con)
    if owner_p:
        pw = store.pooled_weapon(con, owner_p, a.min_owner_p, a.weight)
        for robot in sorted(pw):
            if a.robot and robot != a.robot.lower():
                continue
            ke = [v for v, _ in pw[robot]["ke_lost_fraction"]]
            t90 = [v for v, _ in pw[robot]["spinup_t90_s"]]
            print(f"weapon {robot:24s} energy lost per hit: "
                  + (f"median {np.median(ke):.0%} over {len(ke)} hits, {sum(k > 0.3 for k in ke)} over 30%" if ke else "none")
                  + "; spin-up to 90%: " + (f"median {np.median(t90):.1f} s over {len(t90)}" if t90 else "none")
                  + f" (tones owned at p >= {a.min_owner_p})")


def cmd_owners(a, s):
    """Whose weapon is each stored tone, fitted over every fight in the database at once; the result
    replaces the weapon_owners table. rpm results (rpm_<Robot>.json) are read from --rpm-dir, by default
    the worker's outbox next to the data folder."""
    import time
    from . import owners, store
    from .archetype import Wiki, lookup
    con = store.connect(s.db_path)
    rpm_dir = Path(a.rpm_dir) if a.rpm_dir else s.data_dir.parent / "outbox"
    wiki = Wiki(s)

    def arch(name):                                  # cached wiki answers; unknown when there is none
        x = lookup(name, wiki)
        return (x.family, x.kind) if x.family != "unknown" else None

    t0 = time.time()
    out = owners.run(con, rpm_dir, arch, sweeps=a.sweeps, chains=a.chains, seed=a.seed,
                     log=lambda m: print(m, flush=True))
    if out["n_tones"]:
        print(f"wrote {out['rows']} rows to weapon_owners: {out['owned']} of {out['n_tones']} tones owned at "
              f"p > 0.9, {out['owned_given_weapon']} at p > 0.9 given the tone is a weapon; {time.time() - t0:.0f} s")


def cmd_validate(a, s):
    from . import validate
    trials = [validate.run_trial(100 + i, real_noise=a.real_noise) for i in range(a.trials)]
    for k, v in validate.coverage_report(trials).items():
        print(f"{k:28s} n={v['n']:3d} cover90={v['coverage90']:.2f} median|err|={v['median_rel_err'] * 100:.1f}% "
              f"median width={v['median_rel_width'] * 100:.1f}%")


def main(argv=None):
    p = argparse.ArgumentParser(prog="roborcv", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=None, help="data directory (default ./roborcv_data)")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("fights"); q.add_argument("tournament"); q.set_defaults(fn=cmd_fights)
    q = sub.add_parser("archetype", help="each robot's weapon type, from the NHRL wiki")
    q.add_argument("robots", nargs="+", help="robot names (underscores for spaces)")
    q.add_argument("--refresh", action="store_true", help="ask the wiki again instead of the cache")
    q.set_defaults(fn=cmd_archetype)
    q = sub.add_parser("calibrate"); q.add_argument("tournament"); q.add_argument("game"); q.add_argument("camera")
    q.add_argument("--local-dir"); q.add_argument("--points", help="JSON with corners/edges instead of clicking")
    q.add_argument("--height-prior", nargs=2, type=float, metavar=("MEAN_M", "SD_M"))
    q.set_defaults(fn=cmd_calibrate)
    q = sub.add_parser("process"); q.add_argument("tournament"); q.add_argument("game")
    q.add_argument("--local-dir"); q.add_argument("--cameras", nargs="*"); q.add_argument("--robots", default=None)
    q.add_argument("--export", help="also write results-only output to this folder")
    q.add_argument("--fine", action="store_true", help="measure hits on 4K windows of the originals (streamed)")
    q.add_argument("--contact", action="store_true",
                   help="resolve both robots through each contact from every camera's hit window (needs --fine)")
    q.set_defaults(fn=cmd_process)
    q = sub.add_parser("rpm"); q.add_argument("robot", help="robot name (underscores for spaces)")
    q.add_argument("--weight-class", type=int); q.add_argument("--max-fights", type=int, default=12)
    q.add_argument("--controls", type=int, default=8, help="fights without the robot, to spot arena tones")
    q.add_argument("--teeth", type=int, help="weapon tooth count, if known")
    q.add_argument("--local-dir"); q.add_argument("--out"); q.set_defaults(fn=cmd_rpm)
    q = sub.add_parser("sheet"); q.add_argument("tournament"); q.add_argument("game"); q.add_argument("--camera")
    q.add_argument("--times", type=float, nargs="+"); q.add_argument("--local-dir"); q.add_argument("--out")
    q.set_defaults(fn=cmd_sheet)
    q = sub.add_parser("overlay"); q.add_argument("tournament"); q.add_argument("game"); q.add_argument("--camera")
    q.add_argument("--start", type=float, default=0.0, help="fight-clock seconds"); q.add_argument("--end", type=float)
    q.add_argument("--show", nargs="*", help="any of: rings heading trail speed hits events clock (default: all)")
    q.add_argument("--full-res", action="store_true", help="draw on the 4K original instead of the 720p proxy")
    q.add_argument("--local-dir"); q.add_argument("--out"); q.set_defaults(fn=cmd_overlay)
    q = sub.add_parser("frames"); q.add_argument("tournament"); q.add_argument("game")
    q.add_argument("--local-dir"); q.add_argument("--out"); q.set_defaults(fn=cmd_frames)
    q = sub.add_parser("calibrate-marks"); q.add_argument("tournament"); q.add_argument("game")
    q.add_argument("--camera", required=True); q.add_argument("--image", required=True)
    q.add_argument("--marks", required=True); q.add_argument("--save"); q.set_defaults(fn=cmd_calibrate_marks)
    q = sub.add_parser("calibrate-auto"); q.add_argument("tournament"); q.add_argument("game")
    q.add_argument("--local-dir"); q.add_argument("--at", type=float, default=1.0, help="fight seconds for the frame")
    q.add_argument("--export"); q.set_defaults(fn=cmd_calibrate_auto)
    q = sub.add_parser("export"); q.add_argument("tournament"); q.add_argument("game"); q.add_argument("--out", required=True)
    q.set_defaults(fn=cmd_export)
    q = sub.add_parser("worker"); q.add_argument("--root", default="~/roborcv_work"); q.add_argument("--pull", action="store_true")
    q.add_argument("--poll", type=float, default=5.0)
    q.add_argument("--parallel", type=int, default=None, help="fights at once (default: from the core count)")
    q.set_defaults(fn=cmd_worker)
    q = sub.add_parser("clip"); q.add_argument("tournament"); q.add_argument("game")
    q.add_argument("--times", nargs="*", type=float, help="fight-clock seconds (default: hits found by `process`)")
    q.add_argument("--pad", type=float, default=0.6); q.add_argument("--cameras", nargs="*")
    q.add_argument("--out", default="roborcv_clips"); q.set_defaults(fn=cmd_clip)
    q = sub.add_parser("design", help="design loads, failure rates and fight lengths for a weight class")
    q.add_argument("--weight", type=int, required=True)
    q.add_argument("--vs", nargs="*", help="opponent family or kind, e.g. vertical horizontal undercutter")
    q.set_defaults(fn=cmd_design)
    q = sub.add_parser("summary"); q.add_argument("--robot"); q.add_argument("--weight", type=int)
    q.add_argument("--min-p", type=float, default=0.5); q.add_argument("--top", type=int, default=15)
    q.add_argument("--owners", help="CSV of weapon tone owner probabilities (fight_id, weapon, robot, p)")
    q.add_argument("--min-owner-p", type=float, default=0.9, help="owner probability a tone needs to count")
    q.set_defaults(fn=cmd_summary)
    q = sub.add_parser("owners", help="whose weapon is each stored tone, one fit over all fights")
    q.add_argument("--sweeps", type=int, default=800, help="Gibbs sweeps per chain (a quarter are burn-in)")
    q.add_argument("--chains", type=int, default=2, help="chains, run one after the other")
    q.add_argument("--seed", type=int, default=0)
    q.add_argument("--rpm-dir", help="folder searched for rpm_<Robot>.json (default: ../outbox of the data folder)")
    q.set_defaults(fn=cmd_owners)
    q = sub.add_parser("validate"); q.add_argument("--trials", type=int, default=30)
    q.add_argument("--real-noise", action="store_true", help="drifting acceleration and wandering centroids, as measured")
    q.set_defaults(fn=cmd_validate)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    s = config.Settings(data_dir=Path(a.data)) if a.data else config.Settings()
    s.ensure_dirs()
    a.fn(a, s)


if __name__ == "__main__":
    sys.exit(main())
