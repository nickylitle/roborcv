"""process_fight: one fight from recordings to results, stage by stage.

The hit stages are in hitstage.py and the event stage in evidence.py. FightRun carries what they share.
"""
from __future__ import annotations

import numpy as np

from .. import audio as audio_mod, config, events, weapon as weapon_mod
from ..api import FightRecord
from ..identity import label_runs
from ..media import read_audio
from ..witness import fused_floor, identity_votes, is_low, standing_heights
from .checks import confirm_detections, gate_cameras, settle_labels, witness_confirms
from .evidence import gather_evidence
from .heading import forward_heading
from .heard import heard_hits
from .hitstage import measure_hits
from .lifts import flag_launches, high_lifts
from .model import CameraSource, FightResult, FightRun, floor_xy, log, reference_track, start_positions
from .parallel import pool_size, run_parallel
from .tracking import LEARN_N, NO_PICTURE, _stage1_job, _witness_job


def process_fight(rec: FightRecord, sources: list[CameraSource], settings: config.Settings | None = None,
                  audio_source: str | None = None, specs=(None, None), scale: float = 0.5,
                  post_s: float = 20.0, fine: bool = False, contact: bool = False) -> FightResult:
    """Measure one fight: tracks, hits, weapon speeds and events, all in the returned FightResult.

    sources: the cameras with their calibrations. audio_source: path or URL of the recording to listen to
    (None: no audio). specs: known facts about each robot. scale: image scale of the whole-fight tracking.
    post_s: seconds kept after the fight ends. fine: measure hits on 4K windows. contact: resolve both
    robots through each contact."""
    s = settings or config.Settings()
    wc = rec.weight_class
    cage = config.cage_spec(rec.cage, wc)
    run = FightRun(
        rec=rec, sources=sources, s=s, audio_source=audio_source, specs=specs, scale=scale, post_s=post_s, fine=fine,
        contact=contact, out=FightResult(rec), wc=wc, cage=cage, floor_m=tuple(cage["floor_m"]),
        dur=(rec.stop_unix - rec.start_unix) if (rec.stop_unix and rec.start_unix) else rec.timer_s,
        z_nom=float(np.mean([v for k, v in config.league()["priors"]["centroid_height_m"][wc].items()
                             if k in ("low", "high")])))
    # the whole audio track streams in on a thread beside the video work (about 20 s from a URL, which
    # this process would otherwise spend after the tracking, waiting on the network)
    if audio_source is not None:
        from concurrent.futures import ThreadPoolExecutor
        ex_ = ThreadPoolExecutor(1)
        run.audio_job = ex_.submit(read_audio, audio_source)
        ex_.shutdown(wait=False)            # the thread ends by itself when the track is read

    low, preps = _track(run)
    if run.out.tracks:
        _watch_low(run, low, preps)
    run.lap("low cameras")
    _find_fronts(run)
    weapon_job = measure_hits(run) if run.out.tracks else None
    run.lap("hit fits")
    if audio_source is not None:
        _weapon_speeds(run, weapon_job)
    run.lap("audio")
    run.out.events = events.combine(gather_evidence(run))
    flag_launches(run.out)
    run.lap("events")
    run.out.notes.append("time: " + ", ".join(f"{k} {v:.0f} s" for k, v in run.spent.items())
                         + f"; total {sum(run.spent.values()):.0f} s")
    return run.out


def _track(run: FightRun) -> tuple[list, list]:
    """Track the robots in every high camera and put the cameras on one clock and one set of robot labels
    (run.out.tracks). Returns the low cameras and what was prepared for each (a result or an Exception)."""
    out, wc, sources, scale, dur, post_s = run.out, run.wc, run.sources, run.scale, run.dur, run.post_s
    start_xy, z_nom = start_positions(run.floor_m, wc), run.z_nom
    # 1. coarse tracking per calibrated fixed camera, one process per camera. Low cameras (side on)
    # cannot follow the robots on their own: when a high camera is there, they witness instead (1b)
    todo, low = [], []
    for src in sources:
        if src.calib is None or src.recording.role != "fixed":
            out.notes.append(f"{src.recording.camera}: skipped (no calibration or not a fixed camera)")
            continue
        (low if is_low(src.calib) else todo).append(src)
    if not todo:
        todo, low = low, []
    jobs = ([("track", (x, wc, -1.0, dur + post_s, start_xy, scale)) for x in todo]
            + [("prep", (x, wc, -1.0, dur + post_s, scale)) for x in low])
    log.info("tracking %d cameras (and preparing %d low ones) in %d processes", len(todo), len(low), pool_size(len(jobs)))
    stage1 = run_parallel(_stage1_job, jobs)
    preps = stage1[len(todo):]
    for src, res in zip(todo, stage1[:len(todo)]):
        if isinstance(res, Exception):
            out.notes.append(f"{src.recording.camera}: tracking failed ({res})")
            continue
        tr, rep = res
        out.notes += [f"{src.recording.camera}: {n}" for n in tr.meta.get("stab_notes", [])]
        b = tr.meta.get("bump", {})
        bf = b.get("fight", {})
        if bf.get("rotation_deg") is not None and not bf.get("reason"):
            out.notes.append(f"{src.recording.camera}: re-fitted to this fight's cage edges (turned "
                             f"{bf['rotation_deg']:.2f} deg, boundary rms {bf.get('rms_before_px', float('nan')):.1f} -> "
                             f"{bf.get('rms_after_px', float('nan')):.1f} px)"
                             + (f"; moved during the fight near {', '.join(f'{t:.0f} s' for t, _ in b['blocks_moved'])}"
                                if b.get("blocks_moved") else ""))
        elif bf.get("reason"):
            out.notes.append(f"{src.recording.camera}: event calibration used as is ({bf['reason']})")
            if b.get("blocks_moved"):
                out.notes.append(f"{src.recording.camera}: camera may have moved near "
                                 f"{', '.join(f'{t:.0f} s' for t, _ in b['blocks_moved'])}")
        out.notes.append(f"{src.recording.camera}: identity check {rep.get('swapped_segments', 0)} segment swaps of "
                         f"{rep.get('segments', 0)}; colour separation {rep.get('appearance_separation', float('nan')):.2f}"
                         + (" (weak: robots look alike)" if rep.get('weak') else ""))
        n_ref = tr.meta.get("colour_refs", [LEARN_N, LEARN_N])
        if tr.meta.get("look_sigs") is not None:
            out.notes.append(f"{src.recording.camera}: the robots met before their colours were learned; colours "
                             f"taken from {tr.meta['looks_views']} views across the whole fight with the robots apart")
        elif min(n_ref) < LEARN_N:
            out.notes.append(f"{src.recording.camera}: the robots' colours were not learned before first contact "
                             f"({n_ref[0]} and {n_ref[1]} of {LEARN_N} frames): the live tracking followed position "
                             f"only, and the whole-fight colour check set the names")
        tr.meta["identity"] = rep
        out.tracks[src.recording.camera] = tr
    if len(out.tracks) >= 2:
        gate_cameras(out, z_nom)          # puts every kept camera on the anchor's clock and robot labels
        for src in sources:               # the 4K windows are cut on each camera's own clock
            tr_ = out.tracks.get(src.recording.camera)
            if tr_ is not None:
                src.offset_s += float(tr_.meta.get("video_lag_s", 0.0))

    run.lap("tracking + camera checks")
    if out.tracks:
        out.notes.append("video decoding: " + ", ".join(sorted({str(t.meta.get("decoder", "software"))
                                                                for t in out.tracks.values()})))
    return low, preps


def _watch_low(run: FightRun, low: list, preps: list) -> None:
    """The low cameras' part: robot heights, lifts and votes on the robot labels. Then every camera's
    detections are checked against the others'."""
    rec, out, wc, scale, z_nom = run.rec, run.out, run.wc, run.scale, run.z_nom
    # 1b. low cameras witness: they look for each robot where the high cameras put it, read its height
    # and whether it is off the floor, and vote by its look on whether the labels are the right way round
    ref = reference_track(out)
    for i0_, i1_, k_ in label_runs(ref, min_len=3):
        out.votes.setdefault((float(ref.t[i0_]), float(ref.t[i1_ - 1]), k_), [2])
    extra = None
    if low:
        fused = fused_floor(out.tracks, ref.camera, z_nom)
        ready_low = [(x, pr) for x, pr in zip(low, preps) if not isinstance(pr, Exception)]
        failed = [(x, pr) for x, pr in zip(low, preps) if isinstance(pr, Exception)]
        jobs = [(x, pr, wc, scale, ref.t, ref.motion, fused, 2 * z_nom) for x, pr in ready_low]
        for src, res in failed + list(zip([x for x, _ in ready_low], run_parallel(_witness_job, jobs))):
            if isinstance(res, Exception):
                out.notes.append(f"{src.recording.camera}: no picture (the video is black or flat all fight); "
                                 f"not used" if NO_PICTURE in str(res) else
                                 f"{src.recording.camera}: witness failed ({res})")
                continue
            out.witnesses[src.recording.camera] = res
            out.notes += res.notes
            for seg, v in identity_votes(res, list(out.votes)).items():
                if v:
                    out.votes[seg].append(v)
        for _, pr in ready_low:          # the kept foregrounds (about 100 MB a camera) are done with
            pr.pop("kept", None)
    settle_labels(out)
    if low:                              # after the labels are settled: both are kept per robot
        extra = witness_confirms(out, fused_floor(out.tracks, ref.camera, z_nom), z_nom)
        out.heights = standing_heights(list(out.witnesses.values()))
        if np.isfinite(out.heights).any():
            out.notes.append("robot heights from the low cameras: " + ", ".join(
                f"{rec.names[s_]} {out.heights[s_]:.2f} m" for s_ in range(2) if np.isfinite(out.heights[s_])))
    # a robot in the air is off the floor plane, so the floor check below disputes and drops it in every
    # camera: find the lifts first (the cameras' rays meeting is their own agreement)
    out.lifts = high_lifts(out)
    if len(out.tracks) >= 2:
        confirm_detections(out, z_nom, extra)


def _find_fronts(run: FightRun) -> None:
    """Turn every camera's headings to each robot's front, and note how each front was decided."""
    rec, out, z_nom = run.rec, run.out, run.z_nom
    for cam, tr_ in out.tracks.items():          # headings from each look template's own zero to the front
        hf = forward_heading(tr_, z_nom)
        tr_.meta["heading_front_info"] = [{k: v for k, v in h.items() if k in ("ok", "n", "peak", "front", "front_from", "looks")}
                                          for h in hf]           # how each front was decided, for later filtering
        out.notes.append(f"{cam}: heading front " + "; ".join(
            f"{rec.names[s_]} " + (f"from {h['front_from']} ({h['n']} frames, peak {h['peak']:.1f}x the mean, "
                                   f"{100 * h['front']:.0f}% one way)" if h["ok"] else
                                   f"unknown ({h['n']} frames of straight driving"
                                   + (f", peak {h['peak']:.1f}x the mean" if "peak" in h else "")
                                   + (f", {100 * h['front']:.0f}% one way" if "front" in h else "") + "): relative only")
            for s_, h in enumerate(hf)))


def _weapon_speeds(run: FightRun, weapon_job: tuple | None) -> None:
    """Weapon tones and speed timelines, the speed each weapon lost per hit, evidence of whose weapon each
    is, and hits only heard. weapon_job: the analysis measure_hits started, used when it still fits."""
    rec, out, sources, wc, dur, z_nom = run.rec, run.out, run.sources, run.wc, run.dur, run.z_nom
    audio_source, audio_job, audio = run.audio_source, run.audio_job, run.audio
    src = next((x for x in sources if x.path == audio_source), None)
    off = src.offset_s if src else 0.0
    if weapon_job is not None and weapon_job[:2] == ([h["t"] for h in out.hits], off):   # as asked of the thread
        (sr, x, ta), spec, tones, out.weapons = weapon_job[2].result()
    else:
        sr, x, ta = audio or (audio_job.result() if audio_job.exception() is None else read_audio(audio_source))
        spec, tones = audio_mod.weapon_tones(x, sr, ta - off)
        # weapon speed timelines, the speed each weapon loses at each hit, spin-ups
        out.weapons = weapon_mod.analyse(x, sr, ta - off, [h["t"] for h in out.hits], t_to=(dur or 180.0) + 5.0)
    out.spectrogram, out.tones = spec, tones
    weapon_mod.attach(out.weapons, out.hits)
    if out.tracks and src is not None and src.calib is not None and out.weapons.timelines:
        try:                    # whose tone is whose: evidence from loudness against distance to the mic
            ref = reference_track(out)
            xy = floor_xy(ref, ref.meta["calib"], z_nom)
            xy[ref.missing | ref.merged] = np.nan
            d = np.linalg.norm(np.concatenate([xy, np.full(xy.shape[:2] + (1,), z_nom)], 2) - src.calib.center, axis=2)
            out.weapons.loudness = weapon_mod.loudness_evidence(x, sr, ta - off, out.weapons.timelines, ref.t, d)
            for r in out.weapons.loudness:
                if "abs" in r:
                    p, w = r["abs"]["p_slot0"], r["abs"]["w"]
                    lean = rec.names[0] if p > 0.95 else rec.names[1] if p < 0.05 else "neither robot clearly"
                    out.notes.append(f"weapon {r['weapon']} ({r['plateau_hz']:.0f} Hz): loudness follows {lean} "
                                     f"(weights {w[0]:+.2f} / {w[1]:+.2f}, {r['seconds']:.0f} s; evidence only)")
        except Exception as e:  # noqa: BLE001
            out.notes.append(f"weapon loudness against distance not measured ({e})")
    if out.tracks:
        try:
            heard = heard_hits(out.weapons, reference_track(out), wc, z_nom)
        except Exception as e:  # noqa: BLE001
            heard = []
            out.notes.append(f"weapon falls inside contacts not checked ({e})")
        if heard:
            out.hits = sorted(out.hits + heard, key=lambda h: h["t"])
            out.notes.append(f"{len(heard)} weapon falls heard with the robots together and no video hit: "
                             f"kept as hits with the weapon's numbers")
