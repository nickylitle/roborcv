"""The hit stages of process_fight: find the hits, look at each in 4K, resolve the contact, time the
impact, fit the physics."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .. import impact as impact_mod, weapon as weapon_mod
from ..hits import ROBOT_RADIUS_M, ViewTrack, contact_gap, fit_hit, flight_fit, harmonize_identities, hit_candidates
from ..track import TrackResult
from ..witness import bottom_heights, launches
from .heard import _weapon_analysis, distrust_heard_shove, heard_candidates
from .lifts import FLIGHT_SURE_M
from .model import P_NAMES, FightRun, floor_track, floor_xy, identity_risk, reference_track, robot_size, steady
from .parallel import pool_size, run_parallel
from .through import _contact_prep, impact_window, through_contact, touch_time
from .windows import _fine_job, sync_windows, window_jobs


def measure_hits(run: FightRun) -> tuple | None:
    """Find and measure every hit of a tracked fight (run.out.hits). Returns the weapon analysis started
    beside it, (hit times, audio offset, future), or None without audio."""
    ref = reference_track(run.out)
    xy = floor_xy(ref, ref.meta["calib"], run.z_nom)
    cands, weapon_job = _find_candidates(run, ref, xy)
    fine_res = _look_in_4k(run, ref, xy, cands) if run.fine and cands else {}
    ready = _through_contacts(run, _hit_views(run, cands, fine_res))
    run.lap("contacts" if run.contact else "hit views")
    _fit_hits(run, ref, ready, _impact_clicks(run, ready))
    return weapon_job


def _find_candidates(run: FightRun, ref: TrackResult, xy: np.ndarray) -> tuple[list[dict], tuple | None]:
    """Hit candidates from the camera with the most clean frames, then from the audio. xy: both robots'
    floor positions (F, 2, 2) in metres. Returns (candidates in time order, the weapon analysis job)."""
    s, out, wc, sources, dur, z_nom = run.s, run.out, run.wc, run.sources, run.dur, run.z_nom
    audio_source, audio_job, weapon_job = run.audio_source, run.audio_job, None
    good = ~ref.missing & ~ref.merged & np.isfinite(xy).all(2) & steady(ref, ref.t)[:, None]
    cands = [c for c in hit_candidates(ref.t, xy, good, ROBOT_RADIUS_M[wc], dv_thresh=1.0) if 0 <= c["t"] <= dur]
    if audio_source is not None:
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
    return cands, weapon_job


def _look_in_4k(run: FightRun, ref: TrackResult, xy: np.ndarray, cands: list[dict]) -> dict[str, dict]:
    """Track both robots again in the 4K window of every hit: {camera: {hit time: (views, contact window)}}."""
    s, out, wc, sources, contact, z_nom = run.s, run.out, run.wc, run.sources, run.contact, run.z_nom
    cal, fine_res = ref.meta["calib"], {}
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
             s.hit_window_s, contact, starts, None if out.tracks[cam] is ref else anchor, z_nom) for cam, ts in split]
    for (cam, ts), res in zip(split, run_parallel(_fine_job, jobs)):
        if isinstance(res, Exception):
            out.notes.append(f"{cam}: 4K windows at {', '.join(f'{t:.2f}' for t in ts)} s failed ({res}); "
                             f"used the proxy")
        else:
            fine_res.setdefault(cam, {}).update(res)
    # the video's own hits set the window clocks and the audio offset; hits found by sound only follow
    out.notes += sync_windows(fine_res, out.anchor, z_nom, lag_from={c["t"] for c in cands if not c.get("heard")})
    run.lap("4K windows")
    return fine_res


def _hit_views(run: FightRun, cands: list[dict], fine_res: dict[str, dict]) -> list[tuple]:
    """Every camera's view of each hit, from its 4K window or else its whole-fight track. One
    (candidate, views, contact windows, gap, contact seconds, label swaps) per hit."""
    s, out, sources, z_nom = run.s, run.out, run.sources, run.z_nom
    pending = []
    n_proxy = 0
    for c in cands:
        views = [[], []]
        wins = []
        for cam, r in out.tracks.items():
            src = next(x for x in sources if x.recording.camera == cam)
            fv = fine_res.get(cam, {}).get(c["t"])
            if isinstance(fv, Exception):
                out.notes.append(f"{cam}: 4K window at {c['t']:.2f} s failed ({fv}); used the proxy")
                fv = None
            if fv is not None and not len(fv[0][0].t):       # no 4K frames there
                fv = None
            n_proxy += fv is None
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
    n = len(cands) * len(out.tracks)
    out.notes.append("hit physics from 720p proxies (constant-rate timestamps)" + ("" if run.fine else "; run with --fine for 4K windows")
                     if n_proxy == n else "hit physics from 4K windows (true timestamps)"
                     + (f"; {n_proxy} of {n} camera views had none and used 720p" if n_proxy else ""))
    return pending


def _through_contacts(run: FightRun, pending: list[tuple]) -> list[tuple]:
    """Resolve each contact (with run.contact) and look for a lift just after it. One
    (candidate, views, gap, touch, contact seconds, launch heights) per hit."""
    out, wc, contact, z_nom = run.out, run.wc, run.contact, run.z_nom
    from ..contact import resolve_contact
    lifted = (launches(list(out.witnesses.values()), out.heights) if out.witnesses else []) + out.lifts
    ready = []
    # every hit's contact resolved in its own process
    prep = {}
    for i, p_ in enumerate(pending):
        if contact and p_[2]:
            try:
                prep[i] = _contact_prep(p_[1], p_[2], p_[5], out, wc, z_nom)
            except Exception as e:  # noqa: BLE001     # through_contact below meets it again and notes it
                prep[i] = e
    todo_ = [i for i, x in prep.items() if isinstance(x, tuple)]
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
            # of two hits that could have thrown it, the one nearest its start
            if c["t"] - 0.3 <= a_ <= c["t"] + 0.8 and abs(c["t"] - a_) <= min(abs(p_[0]["t"] - a_) for p_ in pending):
                launch[sl_] = np.nanmax([launch[sl_], peak_])
        ready.append((c, views, gap, touch, contact_s, launch))
    return ready


def _impact_clicks(run: FightRun, ready: list[tuple]) -> list:
    """The impact time of each hit from its click in the audio: one impact.Click or None per hit."""
    out, sources, audio_source = run.out, run.sources, run.audio_source
    # the impact inside each contact from its click in the audio. All hits are needed first: together
    # they set how far the audio runs off the video
    clicks = [None] * len(ready)
    if audio_source is not None and ready:
        src = next((x for x in sources if x.path == audio_source), None)
        try:
            audio = run.audio = run.audio_job.result()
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
    return clicks


def _fit_job(views, t_hit: float, gap, wc: int, floor_m, floor_sd_m: float, specs, heights, launch, bottoms,
             n_draws: int, seed, prefer, t_impact, sizes):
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
                 flights=flights, n_draws=n_draws, rng=rng, prefer=prefer, t_impact=t_impact, sizes=sizes)
    return hr, flights


def _fit_hits(run: FightRun, ref: TrackResult, ready: list[tuple], clicks: list) -> None:
    """Fit every hit's physics and add it, with its flags, to run.out.hits."""
    s, rec, out, wc, cage, floor_m, specs = run.s, run.rec, run.out, run.wc, run.cage, run.floor_m, run.specs
    # every hit fitted in its own process, each with its own random draws (seeded from the fight's seed
    # and the hit's number, so a rerun gives the same numbers)
    jobs = []
    sizes = [robot_size(out.tracks.get(out.anchor), sl_, wc) for sl_ in range(2)]
    for i, ((c, views, gap, touch, contact_s, launch), click) in enumerate(zip(ready, clicks)):
        timed = click is not None and click.confident
        heights = [bottom_heights(list(out.witnesses.values()), sl_, gap[0] - 0.5, gap[1] + 1.5)
                   if out.witnesses else None for sl_ in range(2)]
        jobs.append((views, c["t"], gap, wc, floor_m, cage["floor_sd_m"], specs, out.heights, launch, heights,
                     s.n_draws, (s.seed, i), out.anchor, (click.t, click.sd) if timed else
                     touch_time(gap, touch) if touch else None, sizes))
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
