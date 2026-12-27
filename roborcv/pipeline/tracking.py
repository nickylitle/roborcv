"""Whole-fight tracking: one job per camera, high and low."""
from __future__ import annotations

import cv2
import numpy as np

from .. import config
from ..hits import ROBOT_RADIUS_M
from ..identity import reidentify
from ..media import iter_frames, video_info
from ..track import SIG_BINS, TrackResult, heading_tracks
from ..witness import foregrounds, keep_foreground
from .knocks import _SwitchingBackgroundTracker, block_backgrounds, check_bump, keyframe_samples, stabilize
from .model import CameraSource, HOUSE_AREA_M2, ROBOT_AREA_M2


def track_camera(src: CameraSource, weight_class: int, t_start: float, t_end: float,
                 start_xy: np.ndarray, scale: float = 0.5) -> TrackResult:
    """Full-fight tracking for one fixed camera, on the fight clock."""
    cal = src.calib
    info = video_info(src.path)
    w, h = int(round(info.width * scale)), int(round(info.height * scale))
    cal_s = cal.scaled(w, h) if (cal.width, cal.height) != (w, h) else cal
    f0, f1 = t_start + src.offset_s, t_end + src.offset_s
    samples = keyframe_samples(src.path, max(0.0, f0), f1, scale)
    stab, stab_notes = stabilize(samples, cal_s, video=(src.path, scale))
    unseen, own = None, {}
    if stab is not None:
        cal_s = stab.cal
        samples, unseen = stab.turn(samples)
        own = stab.own_backgrounds(src.path, scale, samples, unseen)
    bgs = block_backgrounds(src.path, max(0.0, f0), f1, scale, samples=samples, exclude=unseen)
    cal_s, bump = check_bump(cal_s, bgs)
    zp = config.league()["priors"]["centroid_height_m"][weight_class]
    z = 0.5 * (zp["low"] + zp["high"])
    tr = _SwitchingBackgroundTracker(bgs, cal_s, start_xy=start_xy, robot_area_m2=ROBOT_AREA_M2[weight_class],
                                     centroid_z=z, house_area_m2=HOUSE_AREA_M2.get(weight_class),
                                     seen=(lambda t: stab.seen(t, h, w)) if stab is not None else None,
                                     stretch=stab.stretch if stab is not None else None, own=own)
    tr.prefight_s = max(0.0, src.offset_s - max(0.0, f0))
    # whole-fight colour pass, on the keyframes already read for the backgrounds (those a knocked camera
    # saw in full), each against its own block's background
    centres = np.array([c for c, _ in bgs])
    n_looks = tr.learn_looks((f, bgs[int(np.argmin(np.abs(centres - t)))][1]) for i, (t, f) in enumerate(samples)
                             if unseen is None or unseen[i] is None)

    def frames():
        for t, fr in iter_frames(src.path, max(0.0, f0), f1):
            yield t, fr

    rows = []
    t_prev = None
    for t, full in frames():
        dt = (t - t_prev) if t_prev is not None else 1 / 60
        t_prev = t
        fr = cv2.resize(full, (w, h), interpolation=cv2.INTER_AREA) if scale != 1.0 else full
        if stab is not None:
            fr, full = stab.warp(t, fr), stab.warp(t, full)
        o = tr.step_at(t, fr, max(dt, 1e-4), full)
        o.pop("fg", None)
        rows.append((t - src.offset_s, o))
    F = len(rows)

    def col(key, shape, dtype=float, fill=np.nan):
        a = np.full((F,) + shape, fill, dtype)
        for i, (_, o) in enumerate(rows):
            a[i] = o[key]
        return a

    theta, conf, look = heading_tracks(rows)
    res = TrackResult(camera=src.recording.camera, t=np.array([r[0] for r in rows]), uv=col("uv", (2, 2)),
                      area=col("area", (2,), float, 0.0), merged=col("merged", (2,), bool, False),
                      missing=col("missing", (2,), bool, False), theta=theta, theta_conf=conf,
                      elong=col("elong", (2,)), footprint=col("footprint", (2, 2)), activity=col("activity", (2,)),
                      fire_px=col("fire_px", (), float, 0.0), smoke_px=col("smoke_px", (), float, 0.0),
                      fire_xy=col("fire_xy", (2,)), n_other=col("n_other", (), float, 0.0), width=w, height=h,
                      app=col("app", (2, SIG_BINS), np.float32, 0.0), house_uv=col("house_uv", (2,)),
                      motion=col("motion", (), float, np.nan), held=col("held", (2,), bool, False), look=look)
    from .. import media
    res.meta = dict(scale=scale, calib=cal_s, bgs=bgs, bump=bump, decoder=media.DECODER["used"], stab=stab,
                    stab_notes=stab_notes, own_bgs=own,
                    knocks=[c - src.offset_s for c in stab.cuts] if stab is not None else [],
                    colour_refs=[int(n) for n in tr.ref_n], looks_views=n_looks, look_sigs=tr.ref_sigs,
                    max_area_m2=tr.max_area_m2, first_areas=tr.first_areas)
    return res

NO_PICTURE = "no picture: every keyframe is flat"


LEARN_N = 30           # reference colour frames per robot the live tracker needs (RobotTracker._llr_ready)


def _track_job(src: "CameraSource", wc: int, t0: float, t1: float, start_xy: np.ndarray, scale: float):
    tr = track_camera(src, wc, t0, t1, start_xy, scale)
    return tr, reidentify(tr)


def _witness_prep(src: "CameraSource", wc: int, t0: float, t1: float, scale: float) -> dict:
    """The part of a low camera's work that needs no high camera: its calibration at the working size,
    stabiliser, backgrounds and the share of its floor changing in each frame (for its clock). Runs
    beside the high cameras' tracking."""
    info = video_info(src.path)
    w, h = int(round(info.width * scale)), int(round(info.height * scale))
    cal = src.calib.scaled(w, h) if (src.calib.width, src.calib.height) != (w, h) else src.calib
    f0, f1 = max(0.0, t0 + src.offset_s), t1 + src.offset_s
    samples = keyframe_samples(src.path, f0, f1, scale)
    if all(float(f.std()) <= 4.0 for _, f in samples):
        raise RuntimeError(NO_PICTURE)
    stab, stab_notes = stabilize(samples, cal, video=(src.path, scale))
    unseen = None
    if stab is not None:
        cal = stab.cal
        samples, unseen = stab.turn(samples)
    bgs = block_backgrounds(src.path, f0, f1, scale, samples=samples, exclude=unseen)
    cal, _ = check_bump(cal, bgs)
    floor = cal.floor_mask(h, w, -0.10)
    warp = (lambda t, f: stab.warp(t, f)) if stab is not None else (lambda t, f: f)
    tm, mo, prev, kept = [], [], None, []
    # the one decode of this camera: the witness pass later reads the kept foregrounds, not the video
    for tf, fg, gain, fr in foregrounds(((tf, warp(tf, fr)) for tf, fr in iter_frames(src.path, f0, f1, scale=scale)),
                                        cal, bgs, seen=(lambda t: stab.seen(t, h, w)) if stab is not None else None):
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        mo.append(float((cv2.absdiff(g, prev)[floor] > 12).mean()) if prev is not None else np.nan)
        tm.append(tf - src.offset_s)
        prev = g
        kept.append(keep_foreground(tf, fg, gain, fr))
    return dict(cal=cal, stab=stab, stab_notes=stab_notes, bgs=bgs, f0=f0, f1=f1, t=np.array(tm), motion=np.array(mo),
                kept=kept)


def _stage1_job(kind: str, args: tuple):
    """High cameras track and low cameras prepare in one pool, so the low cameras' first pass uses the
    processes the high cameras leave idle."""
    return _track_job(*args) if kind == "track" else _witness_prep(*args)


def _witness_job(src: "CameraSource", prep: dict, wc: int, scale: float, anchor_t: np.ndarray,
                 anchor_motion: np.ndarray, fused: tuple, robot_h: float):
    """One low camera as a witness (witness.py), in its own process: put it on the anchor's clock from
    the floor motion both cameras see, then measure both robots in every frame."""
    from types import SimpleNamespace
    from ..crosscal import video_lag
    from ..witness import kept_foregrounds, scan_lag, watch
    cal, stab, bgs, f0, f1 = prep["cal"], prep["stab"], prep["bgs"], prep["f0"], prep["f1"]
    cam = src.recording.camera
    lag, _ = video_lag(SimpleNamespace(t=anchor_t, motion=anchor_motion),
                       SimpleNamespace(t=prep["t"], motion=prep["motion"]))
    note = f"video runs {lag:+.2f} s against the anchor"
    if not np.isfinite(lag):
        # the floor motion does not line up: try every lag on the keyframes and keep the one that finds
        # the robots where the high cameras put them
        samples = keyframe_samples(src.path, f0, f1, scale)
        if stab is not None:
            samples, _ = stab.turn(samples)
        lag, _ = scan_lag(samples, cal, bgs, fused, ROBOT_RADIUS_M[wc], robot_h, src.offset_s)
        if not np.isfinite(lag):         # its lifts would land on the wrong hits
            raise RuntimeError("its clock against the high cameras could not be found")
        note = (f"video runs {lag:+.2f} s against the anchor (from where the robots are found; the floor "
                f"motion does not line up)")
    wit = watch(kept_foregrounds(prep["kept"]), cal, bgs, fused,
                ROBOT_RADIUS_M[wc], robot_h, cam,
                lag, src.offset_s)
    wit.notes += [f"{cam}: {n}" for n in prep["stab_notes"]]
    wit.notes.append(f"{cam}: low camera, witness only; {note}; each robot measured in "
                     f"{wit.seen[:, 0].mean():.0%} / {wit.seen[:, 1].mean():.0%} of frames")
    return wit
