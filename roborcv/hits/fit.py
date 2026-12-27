"""fit_hit: the physics of one hit for both robots."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from ..camera import backproject
from ..uncertainty import Quantity, fuse
from .flight import flight_z
from .model import (G, HitResult, MIN_SPAN_S, NOT_VALID_NOTE, ROBOT_RADIUS_M, ROBOT_SIZE_M, UNRESOLVED_NOTE,
                    V_PLAUSIBLE_MPS, ViewTrack, WALL_INSET_M, YAW_RATE_SYS, _metres_per_px, drop_robot, is_resolved)
from .segments import (ACCEL_DRIFT, _combine_views, _free_runs, _robot_samples, _segment_fit, _spikes,
                       _velocity_draws, _yaw_rate, consistent_views)


@dataclass
class _Window:
    """When one hit happened and which seconds around it count (fight clock, s), with the draws every robot
    and camera shares."""
    lo: float                    # the impact lies between lo and hi
    hi: float
    t_hit: float
    t_hit_draws: np.ndarray      # (D,)
    t_pre: float
    t_post: float
    min_side_s: float
    scale: np.ndarray            # (D,) floor scale


def _fit_views(res: HitResult, slot: int, views: Sequence[ViewTrack], w: _Window, lim: float, fl: dict | None,
               h_nom: float, weight_class: int, floor_m, prefer: str | None) -> tuple[list, dict, float]:
    """Nominal fit of one robot in each camera, and which cameras agree. lim: where the after-hit segment
    ends. fl: its flight, if thrown. Returns (the kept views with their floor positions (n, 2) and metres per
    pixel, each camera's (before, after) frames, how much to widen the scatter)."""
    lo, hi, t_hit, t_pre, t_post, min_side_s = w.lo, w.hi, w.t_hit, w.t_pre, w.t_post, w.min_side_s
    v0n, t0n = (float(np.median(fl["v0"])), float(np.median(fl["t0"]))) if fl is not None else (0.0, 0.0)
    vs = views
    seg_pts = []
    per_view = {}
    runs = {}
    for v in vs:
        z_air = flight_z(v.t, v0n, t0n) if fl is not None else 0.0
        P = backproject(v.calib.theta, v.uv, h_nom + z_air, v.calib.cx, v.calib.cy)[:, :2]
        mpp = _metres_per_px(v.calib, v.uv, h_nom)
        reach = ROBOT_RADIUS_M.get(weight_class, 0.2) + WALL_INSET_M
        rp, rq = _free_runs(v.t, v.good, P, lo, hi, floor_m, reach)
        # wrong positions out first (a stray one can also end a run at a wall it never reached), over
        # the span the Monte Carlo can use (its impact times stay inside the gap)
        bad = (_spikes(v.t, P, rp & (v.t >= min(lo - t_pre, lo - min_side_s)), lo)
               | _spikes(v.t, P, rq & (v.t <= min(lim, max(hi + t_post, hi + min_side_s))), hi))
        runs[v.camera] = _free_runs(v.t, v.good & ~bad, P, lo, hi, floor_m, reach) if bad.any() else (rp, rq)
        if bad.any():
            res.diagnostics.setdefault("spikes", {})[f"slot{slot}:{v.camera}"] = [round(float(x), 3) for x in v.t[bad]]
        pre = runs[v.camera][0] & (v.t >= min(t_hit - t_pre, lo - min_side_s))
        post = runs[v.camera][1] & (v.t <= min(lim, max(t_hit + t_post, hi + min_side_s)))
        sig = v.px_sd * mpp                  # px_sd: one number, or one per frame
        fp = _segment_fit(v.t[pre] - t_hit, P[pre], sig[pre], drift=ACCEL_DRIFT[0])
        fq = _segment_fit(v.t[post] - t_hit, P[post], sig[post], drift=ACCEL_DRIFT[1])
        if fp and fq and min(fp["n"], fq["n"]) >= 3:      # two frames fit any line: their scatter is unknown
            dv = fq["coef"][1] - fp["coef"][1]
            cov = np.eye(2) * (fp["var_v"] + fq["var_v"])
            per_view[v.camera] = dict(dv=dv, cov=cov, n_pre=fp["n"], n_post=fq["n"])
        seg_pts.append((v, P, mpp, pre, post))
    keep = consistent_views(per_view, prefer)
    dropped = sorted(set(per_view) - set(keep))
    if dropped:
        res.diagnostics.setdefault("dropped_views", {})[f"slot{slot}"] = dropped
    # only views with their own before-and-after fit, agreeing with the rest, enter the Monte Carlo:
    # a camera that sees the robot on one side of the hit only cannot be checked
    seg_pts = [x for x in seg_pts if x[0].camera in keep]
    if keep:
        fr = fuse([per_view[c]["dv"] for c in keep], [per_view[c]["cov"] for c in keep])
        birge = fr.birge if np.isfinite(fr.birge) else 1.0
    else:
        fr, birge = None, 1.0
    stat_scale = max(1.0, birge)
    res.per_view[f"slot{slot}"] = dict(views=per_view, birge=birge, used=keep,
                                       fused_dv=None if fr is None else fr.mean.tolist())
    return seg_pts, runs, stat_scale


def _draw_velocities(res: HitResult, slot: int, seg_pts: list, runs: dict, cam_draw: dict, hs: np.ndarray, w: _Window,
                     lim: float, fl: dict | None, stat_scale: float, rng: np.random.Generator):
    """Monte Carlo velocities of one robot just before and just after the hit: two (D, 2) arrays in m/s, NaN
    where no camera gives one. hs: (D,) centroid heights in metres."""
    lo, hi, t_hit_draws, t_pre, t_post, min_side_s, scale = (w.lo, w.hi, w.t_hit_draws, w.t_pre, w.t_post,
                                                             w.min_side_s, w.scale)
    D = len(hs)
    # back-project every view's points for every draw at once
    proj = {}
    for v, P, mpp, pre, post in seg_pts:
        cd = cam_draw[v.camera]
        z_air = flight_z(v.t[None, :], fl["v0"][:, None], fl["t0"][:, None]) if fl is not None else 0.0
        Pd = backproject(cd["theta"], v.uv, hs[:, None] + z_air, v.calib.cx, v.calib.cy)[..., :2]
        Pd *= scale[:, None, None]
        td = v.t[None, :] + cd["dt"][:, None] + (v.uv[None, :, 1] / v.calib.height) * cd["ro"][:, None]
        proj[v.camera] = (Pd, td, v.px_sd * mpp, v)
    # each camera gets its own Monte Carlo (its calibration, sync and shutter draws), then the
    # cameras are combined draw by draw, weighted by the spread of their own draws. A camera whose
    # scale is shaky therefore counts for little, instead of dragging a shared fit around.
    per = []
    for cam, (Pd, td, sig, v) in proj.items():
        a_pre = np.full((D, 2), np.nan)
        a_post = np.full((D, 2), np.nan)
        th = t_hit_draws[:, None]
        pre = runs[cam][0] & (td >= np.minimum(th - t_pre, lo - min_side_s))
        post = runs[cam][1] & (td <= np.minimum(lim, np.maximum(th + t_post, hi + min_side_s)))
        span = lambda m: np.where(m, td, -np.inf).max(1) - np.where(m, td, np.inf).min(1)
        # frames too close in time to give a velocity: the draw is left out
        ok = (pre.sum(1) >= 2) & (post.sum(1) >= 2) & (span(pre) >= MIN_SPAN_S) & (span(post) >= MIN_SPAN_S)
        if ok.any():
            for m, dst, q in ((pre, a_pre, ACCEL_DRIFT[0]), (post, a_post, ACCEL_DRIFT[1])):
                vd, var = _velocity_draws(td[ok] - th[ok], Pd[ok], sig, m[ok], drift=q)
                dst[ok] = vd + rng.normal(0.0, 1.0, vd.shape) * np.sqrt(var)[:, None]
        # a draw past any physical speed is a fit that blew up (two frames almost at the same time, one
        # stray position), not a possibility: it is left out and filled from the camera's sound draws
        wild = (np.linalg.norm(a_pre, axis=1) > 3 * V_PLAUSIBLE_MPS) | (np.linalg.norm(a_post, axis=1) > 3 * V_PLAUSIBLE_MPS)
        a_pre[wild], a_post[wild] = np.nan, np.nan
        fitted = np.isfinite(a_pre).all(1) & np.isfinite(a_post).all(1)
        res.diagnostics.setdefault("wild_draws", {})[f"slot{slot}:{cam}"] = round(float(wild.mean()), 3)
        if fitted.sum() >= 20 and wild.mean() < 0.2:
            per.append((a_pre, a_post))
    if per:
        return _combine_views(per, stat_scale)
    return np.full((D, 2), np.nan), np.full((D, 2), np.nan)


def _draw_spin(vs: list[ViewTrack], runs: dict, w: _Window, lim: float, rng: np.random.Generator):
    """Yaw rate of one robot just before and just after the hit, from its heading tracks (views steep enough
    to give a heading): two (D,) arrays in rad/s, or None without a heading on both sides."""
    lo, hi, t_hit, t_hit_draws, t_pre, t_post, min_side_s = (w.lo, w.hi, w.t_hit, w.t_hit_draws, w.t_pre, w.t_post,
                                                             w.min_side_s)
    D = len(t_hit_draws)
    om_pre, om_post = [], []
    for v in vs:
        if v.theta is None:
            continue
        ok = np.isfinite(v.theta)
        rp, rq = runs.get(v.camera, (v.good & (v.t < lo + 1e-9), v.good & (v.t > hi - 1e-9)))
        pre = _yaw_rate(v.t, v.theta, ok & rp & (v.t >= min(t_hit - t_pre, lo - min_side_s)), t_hit_draws, False, rng)
        post = _yaw_rate(v.t, v.theta, ok & rq & (v.t <= min(lim, max(t_hit + t_post, hi + min_side_s))), t_hit_draws, True, rng)
        if pre is not None and post is not None:
            om_pre.append(pre)
            om_post.append(post)
    if not om_pre:
        return None

    def comb(lst):
        m = np.array([w.mean() for w in lst])
        s2 = np.array([max(w.var(), 1e-6) for w in lst])
        w = 1 / s2
        mu = (m * w).sum() / w.sum()
        var = 1 / w.sum()
        if len(lst) > 1:
            chi2 = ((m - mu) ** 2 * w).sum()
            var *= max(1.0, chi2 / (len(lst) - 1))
        return mu, np.sqrt(var)

    mu0, s0 = comb(om_pre)
    mu1, s1 = comb(om_post)
    # a robot's measured heading drifts by a few degrees as it crosses the floor (its sides show
    # differently to the camera): a slope error that the fit's own residuals cannot see
    s0, s1 = np.hypot(s0, YAW_RATE_SYS), np.hypot(s1, YAW_RATE_SYS)
    return rng.normal(mu0, s0, D), rng.normal(mu1, s1, D)


def total_energy_note(thrown: bool, no_spin: str) -> str:
    """What a hit's total energy holds. no_spin: why its spin is left out, or ""."""
    note = "translation (launch included)" if thrown else "horizontal translation"
    note += f"; without spin energy: {no_spin}" if no_spin else " + yaw"
    return note if thrown else note + "; launch energy not included"


def spin_energy(dw: np.ndarray, m: np.ndarray, k: np.ndarray, impulse: np.ndarray,
                size: tuple[float, float]) -> tuple[np.ndarray, np.ndarray, str]:
    """Energy (J) and angular momentum (N m s) of a change in spin dw (rad/s), one per draw, for a robot of mass m
    (kg), size (length, width) (m) and inertia factor k. Also returns why it cannot be counted in the hit's total
    energy, or "" when it can. The impulse (N s) turns the robot by its lever arm, at most the distance to a
    corner: more spin than that did not come from this hit, or the heading slipped."""
    L, W = size
    I = k * m * (L ** 2 + W ** 2) / 12.0
    dL = I * dw
    if not is_resolved(dw[:, None]):
        why = "spin change not resolved"
    elif np.nanmedian(np.abs(dL)) > np.nanpercentile(impulse, 95) * np.hypot(L, W) / 2:
        why = "more spin than an impulse this size can give"
    else:
        why = ""
    return 0.5 * I * dw ** 2, dL, why


def _add_quantities(res: HitResult, robot: list[dict], vel: dict, flights, launch, rng: np.random.Generator) -> None:
    """Each robot's speeds, velocity change, impulse, energies and spin change, from its drawn velocities."""
    D = len(robot[0]["m"])
    q = res.quantities
    for slot in range(2):
        r = robot[slot]
        v = vel.get(slot)
        if v is None:
            continue
        dv = v["vpost"] - v["vpre"]
        m = r["m"]
        tag = f"slot{slot}"
        fl = flights[slot] if flights is not None else None
        vz = fl["v0"] if fl is not None else np.zeros(D)       # thrown up: the launch speed was 0 before
        dv3 = np.c_[dv, vz]
        q[f"{tag}.speed_pre"] = Quantity(f"{tag}.speed_pre", "m/s", np.linalg.norm(v["vpre"], axis=1))
        q[f"{tag}.speed_post"] = Quantity(f"{tag}.speed_post", "m/s", np.linalg.norm(np.c_[v["vpost"], vz], axis=1))
        q[f"{tag}.dv"] = Quantity(f"{tag}.dv", "m/s", np.linalg.norm(dv3, axis=1))
        q[f"{tag}.impulse"] = Quantity(f"{tag}.impulse", "N s", m * np.linalg.norm(dv3, axis=1))
        # energy the hit gave this robot's motion, measured in the robot's own frame just before the hit:
        # 1/2 m |dv|^2 = J^2 / 2m. Unlike the change in ground-frame KE it does not depend on how fast the
        # robot happened to be driving, and it is never negative.
        ke_t = 0.5 * m * (dv3 ** 2).sum(1)
        q[f"{tag}.ke_trans_delivered"] = Quantity(f"{tag}.ke_trans_delivered", "J", ke_t,
                                                  notes="1/2 m |dv|^2, robot's pre-hit frame")
        q[f"{tag}.dv_x"] = Quantity(f"{tag}.dv_x", "m/s", dv[:, 0])
        q[f"{tag}.dv_y"] = Quantity(f"{tag}.dv_y", "m/s", dv[:, 1])
        if fl is not None:
            note = (f"airborne: launch speed from its flight arc ({fl['n_air']} height readings in the air); "
                    f"positions corrected for its height")
            q[f"{tag}.dv_z"] = Quantity(f"{tag}.dv_z", "m/s", vz, notes=note)
            for k in ("dv", "impulse", "speed_post"):
                q[f"{tag}.{k}"].notes = note
        if np.isfinite(v["wpre"]).any():
            q[f"{tag}.yaw_rate_post"] = Quantity(f"{tag}.yaw_rate_post", "rad/s", v["wpost"])
            q[f"{tag}.d_yaw_rate"] = Quantity(f"{tag}.d_yaw_rate", "rad/s", v["wpost"] - v["wpre"])
            ke_r, dL, no_spin = spin_energy(v["wpost"] - v["wpre"], m, r["k"], q[f"{tag}.impulse"].samples, r["size"])
            bad = f"{NOT_VALID_NOTE}: {no_spin}; " if no_spin.startswith("more") else ""
            q[f"{tag}.d_ang_mom"] = Quantity(f"{tag}.d_ang_mom", "N m s", dL,
                                             notes=bad + "yaw angular momentum change, + counter-clockwise from above; "
                                                         "yaw inertia from a wide prior")
            q[f"{tag}.ke_rot_delivered"] = Quantity(f"{tag}.ke_rot_delivered", "J", ke_r,
                                                    notes=bad + "yaw inertia from a wide prior")
        else:
            ke_r, no_spin = 0.0, "spin not measured"
        q[f"{tag}.ke_total_delivered"] = Quantity(
            f"{tag}.ke_total_delivered", "J", ke_t if no_spin else ke_t + np.nan_to_num(ke_r, nan=0.0),
            notes=total_energy_note(fl is not None, no_spin))
    # a launch: the energy that went into lifting the robot, m g h at the top of its flight (the
    # vertical part of the launch; a lower bound if it left the low cameras' view)
    for slot in range(2):
        fl = flights[slot] if flights is not None else None
        if fl is not None:
            tag = f"slot{slot}"
            q[f"{tag}.launch_height"] = Quantity(f"{tag}.launch_height", "m", fl["v0"] ** 2 / (2 * G),
                                                 notes="top of the fitted flight arc, v0^2 / 2g")
            q[f"{tag}.ke_launch"] = Quantity(f"{tag}.ke_launch", "J", 0.5 * robot[slot]["m"] * fl["v0"] ** 2,
                                             notes="1/2 m v0^2: the vertical part of the launch")
            res.diagnostics.setdefault("flight", {})[tag] = dict(v0=float(np.median(fl["v0"])), n_air=fl["n_air"])
        elif launch is not None and np.isfinite(launch[slot]):
            tag = f"slot{slot}"
            hl = np.clip(rng.normal(launch[slot], 0.03, D), 0.0, None)
            q[f"{tag}.launch_height"] = Quantity(f"{tag}.launch_height", "m", hl,
                                                 notes="rise of the robot's bottom, from the low cameras")
            q[f"{tag}.ke_launch"] = Quantity(f"{tag}.ke_launch", "J", robot[slot]["m"] * 9.81 * hl,
                                             notes="m g h at the top of the flight: the vertical part of the launch")


def _judge(res: HitResult, robot: list[dict], vel: dict, flights, views, hi: float, max_contact_s: float) -> None:
    """Mark numbers that cannot be told from no change, compare the two robots' impulses, and drop a robot
    whose numbers cannot be real."""
    q = res.quantities
    # physical plausibility: floor-plane speeds far above anything a robot of this class reaches mean
    # the robot was airborne (its projection onto the floor is meaningless) or tracking failed
    unresolved = []
    for slot, v in vel.items():
        fl = flights[slot] if flights is not None else None
        if not is_resolved(v["vpost"] - v["vpre"] if fl is None else np.c_[v["vpost"] - v["vpre"], fl["v0"]]):
            unresolved.append(slot)
            for k in ("dv", "impulse", "ke_trans_delivered", "ke_total_delivered", "dv_x", "dv_y"):
                key = f"slot{slot}.{k}"
                if key in q:
                    q[key].notes = (UNRESOLVED_NOTE + "; " + q[key].notes).strip("; ")
        if np.isfinite(v["wpre"]).any() and not is_resolved((v["wpost"] - v["wpre"])[:, None]):
            for k in ("d_yaw_rate", "d_ang_mom", "ke_rot_delivered"):
                key = f"slot{slot}.{k}"
                if key in q:
                    q[key].notes = (UNRESOLVED_NOTE + "; " + q[key].notes).strip("; ")
    res.diagnostics["unresolved_slots"] = unresolved
    res.diagnostics.update(flags=[], valid=True)
    implausible = {}
    for slot in range(2):
        for k in (f"slot{slot}.speed_pre", f"slot{slot}.speed_post"):
            if k in q and q[k].median > V_PLAUSIBLE_MPS and slot not in implausible:
                implausible[slot] = f"{k} median {q[k].median:.1f} m/s exceeds {V_PLAUSIBLE_MPS:.0f} m/s: airborne or tracking error"
        # an interval reaching far past anything physical says nothing (Torrent v Blue Cheese 4.0 s: Blue Cheese
        # barely moved on video, measured 16 [4, 277] m/s while Torrent flew over it)
        k = f"slot{slot}.dv"
        if k in q and slot not in implausible and q[k].summary()["p95"] > 3 * V_PLAUSIBLE_MPS:
            implausible[slot] = f"{k} reaches {q[k].summary()['p95']:.0f} m/s at p95: too uncertain to use, the track likely slipped"
    if 0 in vel and 1 in vel:
        j0 = robot[0]["m"][:, None] * (vel[0]["vpost"] - vel[0]["vpre"])
        j1 = robot[1]["m"][:, None] * (vel[1]["vpost"] - vel[1]["vpre"])
        n0, n1 = np.linalg.norm(j0, axis=1), np.linalg.norm(j1, axis=1)
        pre = UNRESOLVED_NOTE + "; " if unresolved else ""
        q["momentum_ratio"] = Quantity("momentum_ratio", "-", n0 / n1,
                                       notes=pre + "|J slot0| / |J slot1|, expect about 1 if only robot-robot impulse acted")
        cosang = np.einsum("ij,ij->i", j0, j1) / (n0 * n1)
        q["impulse_opposition"] = Quantity("impulse_opposition", "-", -cosang,
                                           notes=pre + "1 = exactly opposite impulses")
    for slot in range(2):
        first = [float(v.t[v.good & (v.t > hi)].min()) for v in views[slot] if (v.good & (v.t > hi)).any()]
        if slot not in implausible and (not first or min(first) > hi + max_contact_s):
            implausible[slot] = (f"{'not seen' if not first else 'first seen again ' + format(min(first) - hi, '.2f') + ' s'} "
                                 f"after the contact: thrown, hidden or carried, not measured")
    for slot, why in sorted(implausible.items()):
        drop_robot(res, slot, why)


def fit_hit(views: Sequence[Sequence[ViewTrack]], t_hit: float, gap: tuple[float, float],
            weight_class: int, floor_m: tuple[float, float], floor_sd_m: float,
            specs: Sequence[Any] = (None, None), n_draws: int = 2000, t_pre: float = 0.30,
            t_post: float = 0.30, post_limits: Sequence[float] | None = None,
            rng: np.random.Generator | None = None, prefer: str | None = None,
            heights: Sequence[float] | None = None, launch: Sequence[float] | None = None,
            flights: Sequence[dict | None] | None = None,
            max_contact_s: float = 0.35, min_side_s: float = 0.1,
            t_impact: tuple[float, float] | None = None,
            sizes: Sequence[tuple[float, float]] | None = None) -> HitResult:
    """Fit one hit for both robots.

    views[slot] is the list of ViewTrack for that robot (one per camera).
    gap is (last clean frame before contact, first clean frame after), on the fight clock. The impact
    is placed in the gap (a candidate's time can fall just outside it); velocities come from t_pre
    before and t_post after it, and at least min_side_s past each edge of the gap. A contact longer than
    max_contact_s is not fitted: drive forces act all along it.
    post_limits[slot] cuts the post-hit segment (e.g. before the robot reaches a wall).
    prefer names the camera to keep when cameras disagree and no majority settles it (the anchor).
    heights[slot]: each robot's measured height (m, low cameras), replacing the centroid-height prior.
    launch[slot]: how high the robot's bottom rose after the hit (m, low cameras), nan if it stayed down.
    flights[slot]: flight_fit of a robot thrown into the air. Its image positions are back-projected at
    its height in the flight (an airborne robot looks displaced away from the camera), its after-hit
    segment ends when it lands, and its launch speed is the vertical part of its velocity change.
    t_impact: (mean, sd) of the impact time on the fight clock from another source (the audio click).
    The impact is then drawn from that normal, kept inside the gap, instead of evenly over the gap.
    sizes[slot]: each robot's (length, width) on the floor (m), for its spin energy; the class's typical
    size by default.
    """
    rng = rng or np.random.default_rng()
    D = n_draws
    res = HitResult(t_hit=t_hit, gap=gap)
    lo, hi = gap
    if not hi > lo:
        lo, hi = t_hit - 1e-3, t_hit + 1e-3
    if hi - lo > max_contact_s:
        res.diagnostics.update(valid=False, flags=[f"contact lasted {hi - lo:.2f} s: a push or a pin, not one impact"])
        return res
    if t_impact is not None and np.isfinite(t_impact[0]):
        t_hit = t_impact[0]
        t_hit_draws = np.clip(rng.normal(t_impact[0], t_impact[1], D), lo, hi)
        res.diagnostics["t_impact"] = (float(t_impact[0]), float(t_impact[1]))
    else:
        t_hit_draws = rng.uniform(lo, hi, D)
    t_hit = float(np.clip(t_hit, lo, hi))
    scale = 1.0 + rng.normal(0.0, floor_sd_m / float(np.mean(floor_m)), D)

    robot = []
    for slot in range(2):
        m, h, k = _robot_samples(weight_class, specs[slot] if specs else None, D, rng)
        if heights is not None and np.isfinite(heights[slot]):
            h = np.clip(rng.normal(heights[slot] / 2, 0.015, D), 0.01, None)   # blob centroid ~ mid-height
        robot.append(dict(m=m, h=h, k=k, size=sizes[slot] if sizes is not None else ROBOT_SIZE_M[weight_class]))

    # per-camera systematic draws, shared between the two robots seen by the same camera
    cams = sorted({v.camera for vs in views for v in vs})
    cam_draw = {}
    for c in cams:
        v0 = next(v for vs in views for v in vs if v.camera == c)
        th = v0.calib.sample_theta(D, rng)
        dt = rng.normal(0.0, v0.sync_sd_s, D)
        if v0.readout_sign == 0:
            ro = rng.uniform(-v0.readout_max_s, v0.readout_max_s, D)
        else:
            ro = v0.readout_sign * rng.uniform(0.0, v0.readout_max_s, D)
        cam_draw[c] = dict(theta=th, dt=dt, ro=ro)
    w = _Window(lo, hi, t_hit, t_hit_draws, t_pre, t_post, min_side_s, scale)
    vel = {}
    for slot in range(2):
        vs = [v for v in views[slot] if v.good.sum() >= 3]
        h_nom = float(np.median(robot[slot]["h"]))
        lim = post_limits[slot] if post_limits is not None else max(t_hit + t_post, hi + min_side_s)
        fl = flights[slot] if flights is not None else None
        if fl is not None:
            v0n, t0n = float(np.median(fl["v0"])), float(np.median(fl["t0"]))
            if 2 * v0n / G >= 0.15:                      # long enough in the air: the landing ends the segment
                lim = min(lim, t0n + 2 * v0n / G)
        seg_pts, runs, stat_scale = _fit_views(res, slot, vs, w, lim, fl, h_nom, weight_class, floor_m, prefer)
        vpre, vpost = _draw_velocities(res, slot, seg_pts, runs, cam_draw, robot[slot]["h"], w, lim, fl, stat_scale, rng)
        spin = _draw_spin([x[0] for x in seg_pts], runs, w, lim, rng)
        wpre, wpost = spin if spin is not None else (np.full(D, np.nan), np.full(D, np.nan))
        vel[slot] = dict(vpre=vpre, vpost=vpost, wpre=wpre, wpost=wpost)
    _add_quantities(res, robot, vel, flights, launch, rng)
    _judge(res, robot, vel, flights, views, hi, max_contact_s)
    res.diagnostics.update(cameras=cams, n_draws=D)
    return res
