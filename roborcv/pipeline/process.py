"""process_fight: one fight from recordings to results."""
from __future__ import annotations

import numpy as np

from .. import audio as audio_mod, config, events, impact as impact_mod, weapon as weapon_mod
from ..api import FightRecord
from ..camera import backproject
from ..hits import ROBOT_RADIUS_M, ViewTrack, contact_gap, fit_hit, flight_fit, harmonize_identities, hit_candidates
from ..identity import label_runs
from ..media import read_audio
from ..witness import bottom_heights, fused_floor, identity_votes, is_low, launch_evidence, launches, standing_heights
from .checks import confirm_detections, gate_cameras, settle_labels, witness_confirms
from .heading import forward_heading
from .heard import _weapon_analysis, distrust_heard_shove, heard_candidates, heard_hits
from .lifts import FLIGHT_SURE_M, flag_launches, high_lifts
from .model import (CameraSource, FightResult, P_NAMES, floor_track, floor_xy, identity_risk, log, reference_track,
                    start_positions, steady)
from .parallel import pool_size, run_parallel
from .through import _contact_prep, impact_window, through_contact, touch_time
from .tracking import LEARN_N, NO_PICTURE, _stage1_job, _witness_job
from .windows import _fine_job, sync_windows, window_jobs


def _fit_job(views, t_hit: float, gap, wc: int, floor_m, floor_sd_m: float, specs, heights, launch, bottoms,
             n_draws: int, seed, prefer, t_impact):
    """One hit's physics, in its own process: the flight arcs of a robot thrown into the air (from the low
    cameras' bottom heights, started at the click when there is one), then the hit fit. A throw the lift
    detector missed counts when the arc is clear: a high one seen by two cameras."""
    rng = np.random.default_rng(seed)
    flights = [None, None]
    for sl_ in range(2):
        if bottoms[sl_] is not None:
            t_, z_, c_ = bottoms[sl_]
            fl_ = flight_fit(t_, z_, gap, n_draws, rng, cam=c_, t_impact=t_impact)
            if fl_ is not None and (np.isfinite(launch[sl_]) or (fl_["peak"] >= FLIGHT_SURE_M and fl_["n_air"] >= 5
                                                                 and fl_["n_cams"] >= 2)):
                flights[sl_] = fl_
    hr = fit_hit(views, t_hit, gap, wc, floor_m, floor_sd_m, specs=specs, heights=heights, launch=launch,
                 flights=flights, n_draws=n_draws, rng=rng, prefer=prefer, t_impact=t_impact)
    return hr, flights


# ---------------------------------------------------------------- the fight

def process_fight(rec: FightRecord, sources: list[CameraSource], settings: config.Settings | None = None,
                  audio_source: str | None = None, specs=(None, None), scale: float = 0.5,
                  post_s: float = 20.0, fine: bool = False, contact: bool = False) -> FightResult:
    s = settings or config.Settings()
    wc = rec.weight_class
    cage = config.cage_spec(rec.cage, wc)
    floor_m = tuple(cage["floor_m"])
    dur = (rec.stop_unix - rec.start_unix) if (rec.stop_unix and rec.start_unix) else rec.timer_s
    out = FightResult(rec)
    start_xy = start_positions(floor_m, wc)
    z_nom = float(np.mean([v for k, v in config.league()["priors"]["centroid_height_m"][wc].items() if k in ("low", "high")]))
    import time
    clock = [time.perf_counter()]
    spent: dict[str, float] = {}

    def lap(stage: str) -> None:              # wall time per stage, for the log
        now = time.perf_counter()
        spent[stage] = spent.get(stage, 0.0) + now - clock[0]
        clock[0] = now

    # the whole audio track streams in on a thread beside the video work (about 20 s from a URL, which
    # this process would otherwise spend after the tracking, waiting on the network)
    audio_job = None
    if audio_source is not None:
        from concurrent.futures import ThreadPoolExecutor
        ex_ = ThreadPoolExecutor(1)
        audio_job = ex_.submit(read_audio, audio_source)
        ex_.shutdown(wait=False)            # the thread ends by itself when the track is read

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

    lap("tracking + camera checks")
    if out.tracks:
        out.notes.append("video decoding: " + ", ".join(sorted({str(t.meta.get("decoder", "software"))
                                                                for t in out.tracks.values()})))

    # 1b. low cameras witness: they look for each robot where the high cameras put it, read its height
    # and whether it is off the floor, and vote by its look on whether the labels are the right way round
    if out.tracks:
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
            extra = witness_confirms(out, fused, z_nom)
            out.heights = standing_heights(list(out.witnesses.values()))
            if np.isfinite(out.heights).any():
                out.notes.append("robot heights from the low cameras: " + ", ".join(
                    f"{rec.names[s_]} {out.heights[s_]:.2f} m" for s_ in range(2) if np.isfinite(out.heights[s_])))
        settle_labels(out)
        # a robot in the air is off the floor plane, so the floor check below disputes and drops it in every
        # camera: find the lifts first (the cameras' rays meeting is their own agreement)
        out.lifts = high_lifts(out)
        if len(out.tracks) >= 2:
            confirm_detections(out, z_nom, extra)

    lap("low cameras")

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

    # 2. hit candidates from the camera with the most clean frames
    audio, weapon_job = None, None
    if out.tracks:
        ref = reference_track(out)
        cal = ref.meta["calib"]
        xy = floor_xy(ref, cal, z_nom)
        good = ~ref.missing & ~ref.merged & np.isfinite(xy).all(2) & steady(ref, ref.t)[:, None]
        cands = [c for c in hit_candidates(ref.t, xy, good, ROBOT_RADIUS_M[wc], dv_thresh=1.0) if 0 <= c["t"] <= dur]
        if audio_source is not None:
            from concurrent.futures import ThreadPoolExecutor
            a_src = next((x for x in sources if x.path == audio_source), None)
            a_off, tls = a_src.offset_s if a_src else 0.0, None
            if s.heard_candidates:
                # weapon falls inside contacts the video's hit finder cannot see become candidates too
                try:
                    sr_, x_, ta_ = audio_job.result()
                    tls = weapon_mod.timelines(x_, sr_, ta_ - a_off, t_from=-1.0, t_to=(dur or 180.0) + 5.0)
                    an0 = weapon_mod.analyse(x_, sr_, ta_ - a_off, [c["t"] for c in cands], tls=tls)
                    new = [h for h in heard_candidates(an0, ref, wc, z_nom, s.hit_window_s)
                           if 0 <= h["t"] <= dur and all(abs(h["t"] - c["t"]) >= 0.35 for c in cands)]
                    cands = sorted(cands + new, key=lambda c: c["t"])
                    out.notes.append(f"{len(new)} hit candidates from weapon falls inside contacts")
                except Exception as e:  # noqa: BLE001
                    out.notes.append(f"hit candidates from weapon falls not found ({e})")
            # step 4's weapon analysis needs only the audio and the hits' times (the candidates', in order):
            # it runs on a thread beside the 4K windows and contacts, which work in other processes
            hit_ts = [c["t"] for c in cands]
            ex_ = ThreadPoolExecutor(1)
            weapon_job = (hit_ts, a_off, ex_.submit(_weapon_analysis, audio_job, audio_source, a_off, hit_ts,
                                                    (dur or 180.0) + 5.0, tls))
            ex_.shutdown(wait=False)
        # 3. physics per candidate, from every camera (4K windows when asked, else the coarse track)
        fine_res: dict[str, dict] = {}
        if fine and cands:
            cams = [cam for cam in out.tracks
                    if next(x for x in sources if x.recording.camera == cam).recording.url_original]
            starts = {}                       # where the anchor saw each robot as each window starts
            for c in cands:
                t0, st = c["t"] - s.hit_window_s, np.full((2, 2), np.nan)
                for s_ in range(2):
                    ok = np.isfinite(xy[:, s_]).all(1) & (np.abs(ref.t - t0) < 0.5)
                    if ok.any():
                        st[s_] = xy[np.flatnonzero(ok)[np.argmin(np.abs(ref.t[ok] - t0))], s_]
                starts[c["t"]] = st
            anchor = floor_track(ref, cal, z_nom)       # every other camera's windows are checked against it too
            split = window_jobs(cams, [c["t"] for c in cands], pool_size(len(cams) * len(cands)))
            jobs = [(next(x for x in sources if x.recording.camera == cam), out.tracks[cam], ts, wc,
                     s.hit_window_s, contact, starts, None if out.tracks[cam] is ref else anchor) for cam, ts in split]
            for (cam, ts), res in zip(split, run_parallel(_fine_job, jobs)):
                if isinstance(res, Exception):
                    out.notes.append(f"{cam}: 4K windows at {', '.join(f'{t:.2f}' for t in ts)} s failed ({res}); "
                                     f"used the proxy")
                else:
                    fine_res.setdefault(cam, {}).update(res)
            # the video's own hits set the window clocks and the audio offset; hits found by sound only follow
            out.notes += sync_windows(fine_res, out.anchor, z_nom, lag_from={c["t"] for c in cands if not c.get("heard")})
            lap("4K windows")
        lifted = (launches(list(out.witnesses.values()), out.heights) if out.witnesses else []) + out.lifts
        ready, pending = [], []
        for c in cands:
            views = [[], []]
            wins = []
            for cam, r in out.tracks.items():
                src = next(x for x in sources if x.recording.camera == cam)
                fv = fine_res.get(cam, {}).get(c["t"])
                if isinstance(fv, Exception):
                    out.notes.append(f"{cam}: 4K window at {c['t']:.2f} s failed ({fv}); used the proxy")
                    fv = None
                if fv is not None:
                    fv, win = fv
                    if win is not None:
                        wins.append(win)
                    for sl in range(2):
                        views[sl].append(fv[sl])
                    continue
                w = np.abs(r.t - c["t"]) <= s.hit_window_s
                for sl in range(2):
                    g = ~r.missing[w, sl] & ~r.merged[w, sl] & np.isfinite(r.uv[w, sl]).all(1) & steady(r, r.t[w])
                    views[sl].append(ViewTrack(cam, r.meta["calib"], r.t[w], r.uv[w, sl], g, sync_sd_s=src.sync_sd_s,
                                               px_sd=1.0, theta=r.theta[w, sl], area=r.area[w, sl]))
            gap = contact_gap(views, c["t"], prefer=out.anchor)
            contact_s = float(gap[1] - gap[0])       # the robots not seen apart: the contact, or longer
            swaps = harmonize_identities(views, [gap[0], gap[1]], z=z_nom, keep=out.anchor) if len(views[0]) > 1 else []
            pending.append((c, views, wins, gap, contact_s, swaps))
        # every hit's contact resolved in its own process
        prep = {}
        for i, p_ in enumerate(pending):
            if contact and p_[2]:
                try:
                    prep[i] = _contact_prep(p_[1], p_[2], p_[5], out, wc, z_nom)
                except Exception as e:  # noqa: BLE001     # through_contact below meets it again and notes it
                    prep[i] = e
        todo_ = [i for i, x in prep.items() if isinstance(x, tuple)]
        from ..contact import resolve_contact
        resolved = dict(zip(todo_, run_parallel(resolve_contact, [prep[i][:2] for i in todo_])))
        for i, (c, views, wins, gap, contact_s, swaps) in enumerate(pending):
            touch = None
            if contact and not wins:
                out.notes.append(f"contact {gap[0]:.2f}-{gap[1]:.2f} s not measured through: no camera kept a contact window")
            if contact and wins:
                try:
                    if isinstance(resolved.get(i), Exception):
                        raise resolved[i]
                    touch = through_contact(views, wins, swaps, gap, out, wc, z_nom, R=resolved.get(i))
                except Exception as e:  # noqa: BLE001
                    out.notes.append(f"contact at {c['t']:.2f} s not resolved ({e})")
            gap = touch[:2] if touch else gap
            launch = [np.nan, np.nan]
            for a_, b_, sl_, peak_, _ in lifted:      # lift right after the hit, seen by two low cameras
                if c["t"] - 0.3 <= a_ <= c["t"] + 0.8:
                    launch[sl_] = np.nanmax([launch[sl_], peak_])
            ready.append((c, views, gap, touch, contact_s, launch))
        lap("contacts" if contact else "hit views")
        # the impact inside each contact from its click in the audio. All hits are needed first: together
        # they set how far the audio runs off the video
        clicks = [None] * len(ready)
        if audio_source is not None and ready:
            src = next((x for x in sources if x.path == audio_source), None)
            try:
                audio = audio_job.result()
                clicks, ck = impact_mod.impact_times(audio[1], audio[0], audio[2] - (src.offset_s if src else 0.0),
                                                     [impact_window(r[2], r[3]) for r in ready],
                                                     offset_from=[not r[0].get("heard") for r in ready])
                out.notes.append(f"impact times from audio clicks: {sum(k.confident for k in clicks)} of {len(clicks)} hits; "
                                 + (f"audio runs {1000 * ck['offset_s']:+.0f} ms against the video "
                                    f"(sd {1000 * ck['offset_sd_s']:.0f} ms, {ck['n_hits']} hits agree)"
                                    if np.isfinite(ck["offset_s"]) else "too few clear clicks to set the audio's offset"))
            except Exception as e:  # noqa: BLE001     # the hits are still fitted, without audio times
                clicks = [None] * len(ready)
                out.notes.append(f"impact times from audio failed ({e}); hits fitted without them")
        # every hit fitted in its own process, each with its own random draws (seeded from the fight's seed
        # and the hit's number, so a rerun gives the same numbers)
        jobs = []
        for i, ((c, views, gap, touch, contact_s, launch), click) in enumerate(zip(ready, clicks)):
            timed = click is not None and click.confident
            heights = [bottom_heights(list(out.witnesses.values()), sl_, gap[0] - 0.5, gap[1] + 1.5)
                       if out.witnesses else None for sl_ in range(2)]
            jobs.append((views, c["t"], gap, wc, floor_m, cage["floor_sd_m"], specs, out.heights, launch, heights,
                         s.n_draws, (s.seed, i), out.anchor, (click.t, click.sd) if timed else
                         touch_time(gap, touch) if touch else None))
        fits = run_parallel(_fit_job, jobs)
        for (c, views, gap, touch, contact_s, launch), click, fit in zip(ready, clicks, fits):
            if isinstance(fit, Exception):
                raise fit
            timed = click is not None and click.confident
            hr, flights = fit
            flags = hr.diagnostics.setdefault("flags", [])
            for sl_, fl_ in enumerate(flights):
                if fl_ is not None:
                    flags.append(f"{rec.names[sl_]} thrown {fl_['peak']:.2f} m up (launch speed "
                                 f"{np.median(fl_['v0']):.1f} m/s from {fl_['n_air']} heights in the air): measured in 3-D")
            if touch:
                flags.append("measured through the contact, at first touch" + (
                    f", after-hit from when the robots parted ({touch[1] - touch[2]:.2f} s later)"
                    if touch[1] > touch[2] else ""))
            if timed:
                flags.append(f"impact time from the audio click: {click.t:.3f} s (sd {1000 * click.sd:.0f} ms)")
            if c.get("heard"):
                flags.append(f"found by its sound: weapon {c['heard']} fell at {c['t_fall']:.2f} s with the robots "
                             f"together, where the video's hit finder saw no hit")
                distrust_heard_shove(hr, touch)
            p_id = identity_risk(ref, c["t"])
            if p_id > P_NAMES:
                flags.append(f"robot names uncertain here: {100 * p_id:.0f}% chance they are swapped")
            elif not np.isfinite(p_id):
                flags.append("robot names not checked by colour here")
            out.hits.append(dict(t=c["t"], coarse_dv=c["dv"], result=hr, contact_s=contact_s, identity_p=p_id,
                                 views=views))
        out.notes.append("hit physics from 4K windows (true timestamps)" if fine else
                         "hit physics from 720p proxies (constant-rate timestamps); run with --fine for 4K windows")

    lap("hit fits")

    # 4. audio weapon tones
    if audio_source is not None:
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

    lap("audio")

    # 5. events
    ev = events.transcript_evidence([l for l in rec.transcript if -2 <= l.get("t0", 0) <= dur + post_s], rec.names)
    ev += events.moment_evidence(rec.moments, rec.names)
    ev += events.stats_evidence(rec.win_method, rec.winner_slot, dur)
    if out.tones:
        ev += events.audio_evidence(out.tones, dur)
    if out.witnesses:
        ev += launch_evidence(list(out.witnesses.values()), out.heights)
    # higher and longer lifts are surer (a tracked piece of debris rarely stays on the other camera's ray).
    # The centroid alone cannot tell a throw from a robot stood on end: either way it is off the floor plane
    ev += [events.Evidence("vision", "launch", a_, s_, min(1.5, 0.8 + peak + (b_ - a_)),
                           f"{cams[0]} and {cams[1]}: centroid up {peak:.2f} m for {b_ - a_:.2f} s (their rays agree; "
                           f"thrown, or stood on end)") for a_, b_, s_, peak, cams in out.lifts]
    if out.tracks:
        ref = reference_track(out)
        cal = ref.meta["calib"]
        xy = floor_xy(ref, cal, z_nom)
        good = ~ref.missing & np.isfinite(xy).all(2)
        sep = np.linalg.norm(xy[:, 0] - xy[:, 1], axis=1)
        contact = (sep < 2 * ROBOT_RADIUS_M[wc] + 0.15) | ref.merged.any(1)
        fire_slot = np.full(len(ref.t), -1)
        okf = np.isfinite(ref.fire_xy).all(1)
        if okf.any():
            # a burning robot is often lost (flames change its look): measure from where each robot was
            # last seen (up to 10 s), and give the fire to neither when it is not on or by a robot
            seen = good & np.isfinite(xy).all(2)
            last = np.full_like(xy, np.nan)
            for s_ in range(2):
                k = np.maximum.accumulate(np.where(seen[:, s_], np.arange(len(ref.t)), -1))
                fresh = (k >= 0) & (ref.t - ref.t[np.maximum(k, 0)] <= 10.0)
                last[fresh, s_] = xy[k[fresh], s_]
            fxy = backproject(cal.theta, ref.fire_xy[okf], 0.05, cal.cx, cal.cy)[:, :2]
            d = np.stack([np.linalg.norm(fxy - last[okf, s_], axis=1) for s_ in range(2)], 1)
            d = np.where(np.isfinite(d), d, np.inf)
            near = d.min(1) <= 2 * ROBOT_RADIUS_M[wc] + 0.3
            fire_slot[np.flatnonzero(okf)[near]] = d[near].argmin(1)
        hxy = np.full((len(ref.t), 2), np.nan)
        if ref.house_uv is not None:
            okh = np.isfinite(ref.house_uv).all(1)
            if okh.any():
                hxy[okh] = backproject(cal.theta, ref.house_uv[okh], 0.15, cal.cx, cal.cy)[:, :2]
        inside = (ref.t >= 0) & (ref.t <= dur)
        hev, house_active = events.house_bot_evidence(ref.t[inside], hxy[inside])
        contact = contact.copy()
        contact[inside] |= house_active                # while the house bot moves, robot motion may be pushed
        # a robot held where it vanished (nothing has moved there since: a dead robot sunk into the
        # background) is still there and still: it counts as seen, at its last place, for immobility
        xy_e, good_e = xy.copy(), good.copy()
        if ref.held is not None:
            for s_ in range(2):
                hold = ref.held[:, s_] & ~good[:, s_]
                if hold.any() and good[:, s_].any():
                    last = np.maximum.accumulate(np.where(good[:, s_], np.arange(len(ref.t)), -1))
                    use = hold & (last >= 0)
                    xy_e[use, s_] = xy[last[use], s_]
                    good_e[use, s_] = True
        ev += events.vision_evidence(ref.t[inside], xy_e[inside], good_e[inside], ref.fire_px[inside],
                                     fire_slot[inside], contact[inside], floor_half_m=(floor_m[0] / 2, floor_m[1] / 2),
                                     wall_band_m=ROBOT_RADIUS_M[wc] + 0.15)
        ev += hev
        # one drive side down, read from the robots' paths over the whole fight (driveside.py): a vision vote
        # that also finds a side coming back, which the commentary rarely says
        try:
            from .. import archetype, driveside
            from ..behaviour import kinematics
            pos_, vel_ = kinematics(ref.t, xy, good & ~ref.merged, ref.held)
            width_ = [float(np.nanmedian(ref.footprint[:, s_, 1])) if np.isfinite(ref.footprint[:, s_, 1]).any()
                      else np.nan for s_ in range(2)]
            fight_ = dict(duration_s=dur, weight_class=wc, winner_slot=rec.winner_slot, win_method=rec.win_method)
            hit_t = [h["t"] for h in out.hits if h["result"].diagnostics.get("valid", True)]
            fams = tuple(archetype.lookup(n).family for n in rec.names)
            ev += driveside.evidence(driveside.fight_drive(fight_, ref.t, pos_, vel_, ref.merged, width_, hit_t, fams))
        except Exception as e:  # noqa: BLE001     # never lose a fight's events to this vote
            out.notes.append(f"drive sides not read ({type(e).__name__}: {e})")
    out.events = events.combine(ev)
    flag_launches(out)
    lap("events")
    out.notes.append("time: " + ", ".join(f"{k} {v:.0f} s" for k, v in spent.items())
                     + f"; total {sum(spent.values()):.0f} s")
    return out
