"""roborcv command line.

  roborcv fights TOURNAMENT                     list fights (cached API metadata)
  roborcv calibrate TOURNAMENT GAME CAMERA      mark floor corners/edges once per camera per event
  roborcv process TOURNAMENT GAME               track, measure hits, detect events, store results
  roborcv summary [--robot NAME] [--weight N]   distributions and failure rates from the database
  roborcv validate --trials N                   synthetic ground-truth coverage test

Video is streamed from BrettZone and never kept, unless --local-dir points at files you already have.
"""
from __future__ import annotations

import argparse
import glob
import json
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


def cmd_fights(a, s):
    from .api import BrettZone
    bz = BrettZone(s)
    data = bz.tournament_fights(a.tournament)
    for f in data.get("fights", []):
        print(f"{f['id']:24s} {f.get('cage', ''):8s} {f['player1']:>22s} v {f['player2']:<22s} "
              f"{f.get('winAnnotation', ''):4s} cams={f.get('cams')}")


def cmd_calibrate(a, s):
    from .api import BrettZone
    from .camera import calibrate, click_calibration_points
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
                    height_prior_m=tuple(a.height_prior) if a.height_prior else None)
    out = s.calib_dir / event_key(a.tournament, rec.cage) / f"{a.camera}.yaml"
    cal.save(out)
    print(f"saved {out}  rms {cal.rms_px:.2f} px  camera at {np.round(cal.center, 2)} m")


def cmd_process(a, s):
    from .api import BrettZone
    from .camera import Calibration
    from .pipeline import CameraSource, process_fight
    from . import store, report
    bz = BrettZone(s)
    rec = _record(bz, a.tournament, a.game)
    key = event_key(a.tournament, rec.cage)
    specs = config.load_robot_specs(a.robots)
    sources, audio_src = [], None
    for r in rec.recordings:
        if r.role != "fixed" or (a.cameras and r.camera not in a.cameras):
            continue
        cp = s.calib_dir / key / f"{r.camera}.yaml"
        cal = Calibration.load(cp) if cp.exists() else None
        path = _local(a.local_dir, a.tournament, a.game, r.camera) or (r.url_720 or r.url_original)
        sources.append(CameraSource(r, path, cal, offset_s=float(rec.fight_start_offset or 0.0)))
        if audio_src is None and "Overhead" in r.camera or "Ceiling" in r.camera:
            audio_src = path
    if not any(x.calib for x in sources):
        print(f"no calibrated cameras for {key}; run `roborcv calibrate` first. Events from audio and BrettZone only.")
    res = process_fight(rec, sources, s, audio_source=audio_src,
                        specs=(specs.get(rec.clean[0]), specs.get(rec.clean[1])))
    con = store.connect(s.db_path)
    store.save_fight(con, res)
    for cam, tr in res.tracks.items():
        tr.save(s.tracks_dir / f"{a.tournament}__{a.game}__{cam}.npz")
    if res.spectrogram is not None:
        report.plot_spectrogram(res.spectrogram, res.tones, s.data_dir / "figures" / f"{a.tournament}__{a.game}_tones.png",
                                f"{rec.names[0]} v {rec.names[1]}: weapon tones",
                                [(e.t_start, f"{e.kind} ({rec.names[e.slot] if e.slot is not None else '?'})")
                                 for e in res.events if e.probability >= 0.5][:8])
    print(report.fight_text(res))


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


def cmd_validate(a, s):
    from . import validate
    trials = [validate.run_trial(100 + i) for i in range(a.trials)]
    for k, v in validate.coverage_report(trials).items():
        print(f"{k:28s} n={v['n']:3d} cover90={v['coverage90']:.2f} median|err|={v['median_rel_err'] * 100:.1f}% "
              f"median width={v['median_rel_width'] * 100:.1f}%")


def main(argv=None):
    p = argparse.ArgumentParser(prog="roborcv", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=None, help="data directory (default ./roborcv_data)")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("fights"); q.add_argument("tournament"); q.set_defaults(fn=cmd_fights)
    q = sub.add_parser("calibrate"); q.add_argument("tournament"); q.add_argument("game"); q.add_argument("camera")
    q.add_argument("--local-dir"); q.add_argument("--points", help="JSON with corners/edges instead of clicking")
    q.add_argument("--height-prior", nargs=2, type=float, metavar=("MEAN_M", "SD_M"))
    q.set_defaults(fn=cmd_calibrate)
    q = sub.add_parser("process"); q.add_argument("tournament"); q.add_argument("game")
    q.add_argument("--local-dir"); q.add_argument("--cameras", nargs="*"); q.add_argument("--robots", default=None)
    q.set_defaults(fn=cmd_process)
    q = sub.add_parser("summary"); q.add_argument("--robot"); q.add_argument("--weight", type=int)
    q.add_argument("--min-p", type=float, default=0.5); q.add_argument("--top", type=int, default=15)
    q.set_defaults(fn=cmd_summary)
    q = sub.add_parser("validate"); q.add_argument("--trials", type=int, default=30); q.set_defaults(fn=cmd_validate)
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    s = config.Settings(data_dir=Path(a.data)) if a.data else config.Settings()
    s.ensure_dirs()
    a.fn(a, s)


if __name__ == "__main__":
    sys.exit(main())
