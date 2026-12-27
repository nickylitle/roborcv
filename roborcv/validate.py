"""End-to-end validation on synthetic fights: does each 90% interval contain the truth ~90% of the time?"""
from __future__ import annotations

import numpy as np

from . import synth
from .camera import calibrate, camera_center
from .hits import ViewTrack, contact_gap, fit_hit, harmonize_identities
from .track import RobotTracker, run_tracker

QUANTITIES = ["slot0.dv", "slot1.dv", "slot0.impulse", "slot1.impulse", "slot0.ke_trans_delivered",
              "slot1.ke_trans_delivered", "slot0.speed_post", "slot1.speed_post", "momentum_ratio",
              "slot0.d_yaw_rate", "slot1.d_yaw_rate"]


def run_trial(seed: int, width: int = 960, height: int = 540, weight_class: int = 3, n_draws: int = 600,
              sync_sd: float = 0.004, readout_max: float = 0.016, window: float = 0.4,
              cameras: list[str] | None = None, verbose: bool = False, real_noise: bool = False) -> dict:
    """real_noise: the robots' acceleration drifts (synth.DRIFT_Q) and every camera's centroids wander
    (synth.WANDER_SD), as measured on real fights; off, the motion is smooth and the noise independent."""
    rng = np.random.default_rng(seed)
    floor = (2.4384, 2.4384) if weight_class == 3 else (4.8768, 4.8768)
    robots, truth = synth.random_hit_scenario(rng, floor, weight_class)
    if real_noise:
        for r in robots:
            r.drift = synth.drift_path(rng, *synth.DRIFT_Q)
    cams = synth.standard_cameras(floor, width, height, rng, cage="small" if weight_class == 3 else "large")
    if cameras:
        cams = [c for c in cams if c.name in cameras]
    views = [[], []]
    for cam in cams:
        corners, edges = synth.simulated_clicks(cam, floor, rng)
        cal = calibrate(cam.name, "sim", cam.width, cam.height, floor, corners, edges,
                        height_prior_m=(float(camera_center(cam.theta)[2]), 0.15) if "Overhead" in cam.name else None)
        bg = synth.render_background(cam, floor)
        t0 = -window
        start = np.array([r.state(t0, 0.0)[0][0] for r in robots]) + rng.normal(0, 0.02, (2, 2))
        area = float(np.mean([r.L * r.W for r in robots]))
        tr = RobotTracker(cal, bg, start, area, centroid_z=float(np.mean([r.H for r in robots])) * 0.8)
        frames = synth.render_frames(cam, bg, robots, 0.0, -window, window, rng,
                                     wander=synth.WANDER_SD if real_noise else 0.0)
        res = run_tracker(frames, tr, cam.name)
        off_est = cam.clock_offset + rng.normal(0, sync_sd)
        t_fight = res.t - off_est
        for s in range(2):
            good = ~res.merged[:, s] & ~res.missing[:, s] & np.isfinite(res.uv[:, s]).all(1)
            views[s].append(ViewTrack(cam.name, cal, t_fight, res.uv[:, s], good, sync_sd_s=sync_sd,
                                      readout_max_s=readout_max, readout_sign=0, px_sd=1.0,
                                      theta=res.theta[:, s]))
    gap = contact_gap(views, 0.0)
    swaps = harmonize_identities(views, [gap[0], gap[1]], z=float(np.mean([r.H for r in robots])) * 0.8)
    if verbose and swaps:
        print("  identity swaps fixed:", swaps)
    hr = fit_hit(views, 0.0, gap, weight_class, floor, 0.0127, n_draws=n_draws, rng=rng)
    out = {"seed": seed, "gap": gap, "truth": truth, "birge": {k: v["birge"] for k, v in hr.per_view.items()}}
    for qn in QUANTITIES:
        q = hr.quantities.get(qn)
        if q is None:
            continue
        s = q.summary()
        out[qn] = dict(truth=truth.get(qn), p5=s["p5"], p50=s["p50"], p95=s["p95"], sd=s["sd"])
        if verbose:
            print(f"  {qn:28s} truth {truth.get(qn):8.3f}  p50 {s['p50']:8.3f}  [{s['p5']:8.3f}, {s['p95']:8.3f}]")
    return out


def run_contact_trial(seed: int, weight_class: int = 12, push_s: float = 0.6, width: int = 960, height: int = 540,
                      n_draws: int = 600, window: float = 0.7, contact: bool = True, sync_sd: float = 0.004) -> dict:
    """A hit after which the robots push on together (blobs merged all through the push), measured the
    way a fight is: each camera's hit window tracked and its contact kept, then (with contact) both robots
    resolved through the contact from every camera at once and the impact put where their boxes touch."""
    from types import SimpleNamespace
    from .pipeline import ContactGrab, through_contact, touch_time
    rng = np.random.default_rng(seed)
    floor = (2.4384, 2.4384) if weight_class == 3 else (4.8768, 4.8768)
    robots, truth = synth.random_push_hit_scenario(rng, floor, weight_class, push_s)
    cams = synth.standard_cameras(floor, width, height, rng, cage="small" if weight_class == 3 else "large")
    z = float(np.mean([r.H for r in robots])) * 0.5
    views, wins = [[], []], []
    for cam in cams:
        corners, edges = synth.simulated_clicks(cam, floor, rng)
        cal = calibrate(cam.name, "sim", cam.width, cam.height, floor, corners, edges,
                        height_prior_m=(float(camera_center(cam.theta)[2]), 0.15) if "Overhead" in cam.name else None)
        bg = synth.render_background(cam, floor)
        start = np.array([r.state(-window)[0][0] for r in robots]) + rng.normal(0, 0.02, (2, 2))
        tr = RobotTracker(cal, bg, start, float(np.mean([r.L * r.W for r in robots])), centroid_z=z)
        grab = ContactGrab(tr)
        res = run_tracker(synth.render_frames(cam, bg, robots, 0.0, -window, push_s + 0.4, rng), tr, cam.name,
                          on_frame=grab)
        off = cam.clock_offset + rng.normal(0, sync_sd)
        res.t = res.t - off
        for s in range(2):
            good = ~res.merged[:, s] & ~res.missing[:, s] & np.isfinite(res.uv[:, s]).all(1)
            views[s].append(ViewTrack(cam.name, cal, res.t, res.uv[:, s], good, sync_sd_s=sync_sd, px_sd=1.0,
                                      theta=res.theta[:, s]))
        w = grab.window(cal, cam.name, res)
        if w is not None:
            w["t"] = w["t"] - off
            wins.append(w)
    gap = contact_gap(views, 0.0)
    swaps = harmonize_identities(views, [gap[0], gap[1]], z=z)
    t_impact = None
    if contact and wins:
        out = SimpleNamespace(anchor=views[0][0].camera, tracks={}, heights=np.full(2, np.nan), notes=[])
        touch = through_contact(views, wins, swaps, gap, out, weight_class, z)
        if touch:
            gap, t_impact = touch[:2], touch_time(touch[:2], touch)
    hr = fit_hit(views, 0.0, gap, weight_class, floor, 0.0127, n_draws=n_draws, rng=rng, t_impact=t_impact)
    out = {"seed": seed, "gap": gap, "truth": truth, "valid": hr.diagnostics.get("valid", True),
           "flags": hr.diagnostics.get("flags", []), "per_view": hr.per_view}
    for qn in QUANTITIES:
        q = hr.quantities.get(qn)
        if q is not None:
            sm = q.summary()
            out[qn] = dict(truth=truth.get(qn), p5=sm["p5"], p50=sm["p50"], p95=sm["p95"], sd=sm["sd"])
    return out


def coverage_report(trials: list[dict]) -> dict:
    """Per quantity, over the trials of run_trial: how often the 90% interval holds the truth, the median
    error and width relative to the truth, and the mean error in sd."""
    rep = {}
    for qn in QUANTITIES:
        rows = [t[qn] for t in trials if qn in t and np.isfinite(t[qn]["p5"])]
        if not rows:
            continue
        tr = np.array([r["truth"] for r in rows])
        lo = np.array([r["p5"] for r in rows])
        hi = np.array([r["p95"] for r in rows])
        md = np.array([r["p50"] for r in rows])
        sd = np.array([r["sd"] for r in rows])
        rep[qn] = dict(n=len(rows), coverage90=float(np.mean((tr >= lo) & (tr <= hi))),
                       median_rel_err=float(np.median(np.abs(md - tr) / np.maximum(np.abs(tr), 1e-9))),
                       median_rel_width=float(np.median((hi - lo) / np.maximum(np.abs(tr), 1e-9))),
                       mean_z=float(np.mean((md - tr) / np.maximum(sd, 1e-12))))
    return rep
