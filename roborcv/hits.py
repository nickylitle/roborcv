"""Hit detection and hit physics with Monte Carlo distributions and multi-camera fusion.

A hit is fitted per robot as two motion segments, before and after the contact:
    p(tau) = a + b tau + c tau^2,  tau = t - t_hit
and the velocity change is dv = b_post - b_pre. Frames where the robots' blobs are merged
(contact) are excluded. Every camera with a clean view contributes its own points, at its
own frame times, so unsynchronised cameras add temporal samples.

Monte Carlo per draw:
  shared (same value for every camera): robot masses, centroid heights, floor scale, hit time
  per camera (independent): calibration parameters, sync offset, rolling-shutter readout
  statistical: residual noise, scaled up by the cross-camera Birge ratio when views disagree
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from . import config
from .camera import Calibration, backproject
from .uncertainty import Quantity, fuse, mass_samples, sample

V_PLAUSIBLE_MPS = 20.0
MIN_SPAN_S = 0.025        # a segment's frames must span more than one frame time to give a velocity
UNRESOLVED_NOTE = "unresolved: consistent with no change, read p95 as an upper limit"
NOT_VALID_NOTE = "not valid"
ROBOT_RADIUS_M = {3: 0.13, 12: 0.21, 30: 0.30}    # half a typical robot's length, by weight class
WALL_INSET_M = 0.15     # the kick plate and rail stand inside the floor edge: on Larg v Supernova's overhead
                        # robot centres stop 0.34 to 0.37 m from the side walls' floor edge
G = 9.81
YAW_RATE_SYS = 0.16     # rad/s on each side of a hit; synthetic hits: errors of 0.2 rad/s that the fit called 0.05
RISE_MIN_M = 0.25       # an arc seen only rising must reach this high (and 4 noise sd) ...
RISE_MIN_S = 0.05       # ... over at least this long (3 frames at 60 fps)


def drop_robot(res: HitResult, slot: int, why: str) -> None:
    """One robot's numbers in a hit cannot be trusted (it flew, or its track broke), the other's can: that
    robot's quantities and the pair's are marked not valid (kept and shown, never pooled) and the other
    robot's stand. With both robots dropped the hit is not valid."""
    for name, q in res.quantities.items():
        if name.startswith(f"slot{slot}.") or not name.startswith("slot"):
            if NOT_VALID_NOTE not in q.notes:
                q.notes = (f"{NOT_VALID_NOTE}: {why}; " + q.notes).strip("; ")
    d = res.diagnostics
    d.setdefault("flags", []).append(why)
    dropped = d.setdefault("dropped_slots", [])
    if slot not in dropped:
        dropped.append(slot)
    d["valid"] = bool(d.get("valid", True)) and len(dropped) < 2     # never makes an unmeasured hit valid


def is_resolved(dv: np.ndarray, level_chi2: float | None = None) -> bool:
    """Is a velocity change (Monte Carlo samples, (D, k)) distinguishable from zero?

    The size of a noisy vector is biased upward (pure noise still gives |dv| of about 1.2 sigma), so a
    magnitude is only reported as a value when the 90% region of the vector itself excludes zero."""
    d = np.asarray(dv, float)
    d = d[np.isfinite(d).all(1)]
    if len(d) < 20:
        return False
    k = d.shape[1]
    thr = level_chi2 if level_chi2 is not None else {1: 2.706, 2: 4.605, 3: 6.251}[k]
    # a few wild draws (a fit that ran off) must not decide it: drop the 5% farthest from the median,
    # then scale the spread back up by the share of a normal cloud's variance that such a cut removes
    med = np.median(d, 0)
    r = np.sqrt((((d - med) / (np.median(np.abs(d - med), 0) * 1.4826 + 1e-12)) ** 2).sum(1))
    core = d[r <= np.percentile(r, 95)]
    from scipy.stats import chi2
    consist = chi2.cdf(chi2.ppf(0.95, k), k + 2) / 0.95
    mu = core.mean(0)
    S = np.atleast_2d(np.cov(core.T)) / consist + np.eye(k) * 1e-12
    return float(mu @ np.linalg.solve(S, mu)) >= thr   # no NHRL robot moves across the floor this fast; higher means airborne or a tracking error


@dataclass
class ViewTrack:
    """One camera's measurements of one robot inside a hit window."""
    camera: str
    calib: Calibration            # at the resolution of uv
    t: np.ndarray                 # (n,) frame times on the fight clock (nominal sync applied)
    uv: np.ndarray                # (n, 2) pixel centroids
    good: np.ndarray              # (n,) usable (not merged, not missing)
    sync_sd_s: float = 0.004
    readout_max_s: float = 0.015  # |rolling-shutter readout| bound; sign unknown unless readout_sign set
    readout_sign: int = 0         # +1 top-to-bottom known, -1 reversed, 0 unknown
    px_sd: Any = 1.0              # centroid noise in pixels, one number or one per frame (scaled by residuals)
    theta: np.ndarray | None = None   # (n,) floor-plane heading (rad, unwrapped, NaN where not confident)
    area: np.ndarray | None = None    # (n,) blob area (any unit): a blob far bigger than usual holds both robots


@dataclass
class HitResult:
    t_hit: float
    gap: tuple[float, float]
    quantities: dict[str, Quantity] = field(default_factory=dict)
    per_view: dict[str, Any] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _design(tau: np.ndarray, order: int) -> np.ndarray:
    return np.stack([tau ** k for k in range(order + 1)], axis=1)


def _wls(tau: np.ndarray, y: np.ndarray, w: np.ndarray, order: int):
    """Weighted polynomial fit of a 2-D trajectory. Returns coefficients (order+1, 2), cov of b, chi2, dof."""
    A = _design(tau, order)
    Aw = A * np.sqrt(w)[:, None]
    yw = y * np.sqrt(w)[:, None]
    coef, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
    res = yw - Aw @ coef
    chi2 = float((res ** 2).sum())
    dof = max(2 * (len(tau) - (order + 1)), 0)
    cov_unit = np.linalg.pinv(Aw.T @ Aw)
    return coef, cov_unit, chi2, dof


ACCEL_SD = 8.0     # m/s2: away from contact only the floor pushes a robot, and tyres grip at about 1 g
# The acceleration is not constant over a segment: driving, wheel scrub and spin change it, and each camera's
# blob centroid wanders slowly with the robot's look. Both bend the path smoothly, so the quadratic absorbs
# them and its residuals stay small while the velocity extrapolated to the impact is off. They are modelled
# as the acceleration drifting as a random walk away from the impact, intensity q (m/s^2.5, per axis), before
# and after the hit. Measured by restricted likelihood on 2,900 free-motion segments of the n batch's 4K
# windows (overhead and ceiling, about 95 fights): 12 before, 23 after (overhead alone 12 and 16.5, ceiling
# 16.5 and 31; the ceiling's own wander adds to it). Two cameras' velocity changes then agree within 2.15
# combined sd for 0.93 of 320 pairs (0.68 without).
ACCEL_DRIFT = (12.0, 23.0)


def _drift_cov(a: np.ndarray) -> np.ndarray:
    """Covariance (m2) of a position's departure from the segment's quadratic when the acceleration drifts
    as a random walk of unit intensity (1 m/s^2.5) away from the impact, at |tau| = a (..., n): the
    twice-integrated Wiener process, s^3 t^2 / 12 - s^4 t / 24 + s^5 / 120 for s <= t."""
    s = np.minimum(a[..., :, None], a[..., None, :])
    t = np.maximum(a[..., :, None], a[..., None, :])
    return s ** 3 * t ** 2 / 12 - s ** 4 * t / 24 + s ** 5 / 120


def _segment_fit(tau: np.ndarray, P: np.ndarray, sig: np.ndarray, max_order: int = 2,
                 cam: np.ndarray | None = None, accel_sd: float | None = ACCEL_SD, drift: float = 0.0):
    """Polynomial fit of one motion segment. With `cam` labels, every camera gets its own
    intercept (each camera sees a slightly different point on the robot), while velocity and
    acceleration are shared. Returned coef[1] is always the velocity at tau = 0.

    accel_sd: a normal prior (per axis) on the acceleration. The velocity at the impact is an
    extrapolation into the contact, and a free acceleration fitted to a few noisy frames makes it
    wild; outside contact a robot cannot accelerate much faster than its tyres grip.

    drift: ACCEL_DRIFT's q for this segment. var_v, the velocity's variance per axis, then adds what a
    drifting acceleration does to the velocity at tau = 0 (frames far from the impact count for less than
    the fit gives them), and the white noise's chi-squared scaling leaves out the scatter the drift explains."""
    n = len(tau)
    if n < 2:
        return None
    if cam is None:                          # one camera (the Monte Carlo's case): no sorting needed
        ci, k = np.zeros(n, int), 1
    else:
        ucam, ci = np.unique(cam, return_inverse=True)
        k = len(ucam)
    free = n - k
    if free < 1:
        return None
    order = 2 if (max_order >= 2 and free >= 4) else 1
    cols = [(ci == j).astype(float) for j in range(k)] + [tau ** p for p in range(1, order + 1)]
    A = np.stack(cols, axis=1)
    w = 1.0 / sig ** 2
    sw = np.sqrt(w)[:, None]
    Aw, yw = A * sw, P * sw
    n_prior = 0
    if order == 2 and accel_sd:
        prior = np.zeros((1, A.shape[1]))
        prior[0, -1] = 2.0 / accel_sd            # the tau^2 coefficient is half the acceleration
        Aw, yw = np.vstack([Aw, prior]), np.vstack([yw, np.zeros((1, P.shape[1]))])
        n_prior = 1
    # least squares and its covariance from one SVD (what lstsq and pinv(Aw.T Aw) each did with their own):
    # called about 30,000 times a fight, so the second decomposition was half the hit-fit time
    U, S, Vt = np.linalg.svd(Aw, full_matrices=False)
    keep = S > np.finfo(float).eps * max(Aw.shape) * S[0]
    Si = np.where(keep, 1.0 / np.where(keep, S, 1.0), 0.0)
    coef = Vt.T @ (Si[:, None] * (U.T @ yw))
    res = yw - Aw @ coef
    chi2 = float((res ** 2).sum())
    dof = max(2 * (n + n_prior - A.shape[1]), 0)
    cov_full = (Vt.T * Si ** 2) @ Vt
    # re-pack so that index 1 is the velocity, matching the single-camera layout
    v_idx = k
    coef_out = np.vstack([coef[:1].mean(0, keepdims=True), coef[v_idx:v_idx + 1], coef[v_idx + 1:]])
    cov_unit = np.zeros((coef_out.shape[0], coef_out.shape[0]))
    cov_unit[1, 1] = cov_full[v_idx, v_idx]
    var_v = cov_unit[1, 1] * max(1.0, chi2 / max(dof, 1))
    if drift:
        m = ((Vt.T * Si) @ U.T)[v_idx, :n] * sw[:, 0]       # the velocity's weight on each frame
        K = drift ** 2 * _drift_cov(np.abs(tau))
        Hd = (Aw @ ((Vt.T * Si) @ U.T))[:n, :n]
        e = 2 * float(np.trace(K * sw * sw.T) - np.sum(Hd * (K * sw * sw.T).T))   # chi2 the drift explains
        var_v = cov_unit[1, 1] * max(1.0, (chi2 - e) / max(dof, 1)) + float(m @ K @ m)
    return dict(coef=coef_out, cov_unit=cov_unit, chi2=chi2, dof=dof, order=order, n=n, var_v=var_v)


def _velocity_draws(tau: np.ndarray, P: np.ndarray, sig: np.ndarray, use: np.ndarray,
                    accel_sd: float | None = ACCEL_SD, drift: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """_segment_fit (one camera) for many Monte Carlo draws at once: tau (D, n), P (D, n, 2), sig (n,),
    use (D, n) the frames each draw fits, at least 2. Frames left out get zero weight, which changes
    nothing in a least-squares fit. Returns each draw's velocity at tau = 0 (D, 2) and its variance per
    axis (D,), scaled up by the fit's reduced chi-squared when that is above 1, plus the acceleration drift's
    share (as _segment_fit's var_v)."""
    D = len(tau)
    v, var = np.full((D, 2), np.nan), np.full(D, np.nan)
    n = use.sum(1)
    for order in (1, 2):
        g = np.flatnonzero((n >= 5) == (order == 2))       # 2nd order needs 4 frames beyond the intercept
        if not g.size:
            continue
        u = use[g]
        sw = np.where(u, 1.0 / sig, 0.0)[..., None]
        A = np.where(u[..., None], tau[g][..., None] ** np.arange(order + 1), 0.0) * sw
        y = np.where(u[..., None], P[g], 0.0) * sw
        n_prior = int(order == 2 and bool(accel_sd))
        if n_prior:                               # the tau^2 coefficient is half the acceleration
            prior = np.zeros((len(g), 1, order + 1))
            prior[..., -1] = 2.0 / accel_sd
            A, y = np.concatenate([A, prior], 1), np.concatenate([y, np.zeros((len(g), 1, 2))], 1)
        U, S, Vt = np.linalg.svd(A, full_matrices=False)
        rows = np.maximum(n[g] + n_prior, order + 1)
        keep = S > np.finfo(float).eps * rows[:, None] * S[:, :1]
        Si = np.where(keep, 1.0 / np.where(keep, S, 1.0), 0.0)
        coef = Vt.transpose(0, 2, 1) @ (Si[..., None] * (U.transpose(0, 2, 1) @ y))
        chi2 = ((y - A @ coef) ** 2).sum((1, 2))
        dof = np.maximum(2 * (n[g] + n_prior - (order + 1)), 1)
        v[g] = coef[:, 1]
        var[g] = (Vt[:, :, 1] ** 2 * Si ** 2).sum(1) * np.maximum(1.0, chi2 / dof)
        if drift:
            nf = tau.shape[1]
            Mv = (Vt.transpose(0, 2, 1) @ (Si[..., None] * U.transpose(0, 2, 1)))[:, 1, :nf]   # (G, n)
            m = Mv * sw[..., 0]                    # the velocity's weight on each frame
            K = drift ** 2 * _drift_cov(np.abs(np.where(u, tau[g], 0.0)))      # frames left out may have no time
            Kw = K * (sw * sw.transpose(0, 2, 1))
            H = (A @ (Vt.transpose(0, 2, 1) @ (Si[..., None] * U.transpose(0, 2, 1))))[:, :nf, :nf]
            e = 2 * (np.trace(Kw, axis1=1, axis2=2) - np.einsum("gij,gji->g", H, Kw))     # chi2 the drift explains
            var[g] = ((Vt[:, :, 1] ** 2 * Si ** 2).sum(1) * np.maximum(1.0, (chi2 - e) / dof)
                      + np.einsum("gi,gij,gj->g", m, K, m))
    return v, var


def _metres_per_px(cal: Calibration, uv: np.ndarray, z: float) -> np.ndarray:
    P0 = backproject(cal.theta, uv, z, cal.cx, cal.cy)
    P1 = backproject(cal.theta, uv + [1.0, 0.0], z, cal.cx, cal.cy)
    P2 = backproject(cal.theta, uv + [0.0, 1.0], z, cal.cx, cal.cy)
    return 0.5 * (np.linalg.norm(P1 - P0, axis=1) + np.linalg.norm(P2 - P0, axis=1))


def _robot_samples(weight_class: int, spec, n: int, rng: np.random.Generator):
    lg = config.league()
    m = mass_samples(weight_class, n, rng, spec)
    h = sample(lg["priors"]["centroid_height_m"][int(weight_class)], n, rng)
    k = sample(lg["priors"]["yaw_inertia_k"], n, rng)
    return m, h, k


def _combine_views(per: list, inflate: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Combine per-camera Monte Carlo draws of (v_pre, v_post), each (D, 2), into one set of draws.

    Weights are the inverse covariance of each camera's own draws (so they include its calibration,
    sync and shutter uncertainty), applied to the velocity change and to the pre-hit velocity alike.
    Draws a camera could not fit are filled from its own valid draws, keeping the draw count."""
    D = per[0][0].shape[0]
    rng = np.random.default_rng(0)
    pres, posts, W = [], [], []
    for a_pre, a_post in per:
        ok = np.isfinite(a_pre).all(1) & np.isfinite(a_post).all(1)
        idx = np.flatnonzero(ok)
        fill = np.where(ok, np.arange(D), rng.choice(idx, D))
        a_pre, a_post = a_pre[fill], a_post[fill]
        dv = a_post - a_pre
        W.append(np.linalg.inv(np.cov(dv.T) + np.eye(2) * 1e-6))
        pres.append(a_pre)
        posts.append(a_post)
    Wsum = np.sum(W, axis=0)
    Winv = np.linalg.inv(Wsum)
    vpre = sum(np.einsum("ij,dj->di", Winv @ w, x) for w, x in zip(W, pres))
    vpost = sum(np.einsum("ij,dj->di", Winv @ w, x) for w, x in zip(W, posts))
    if inflate > 1.0:                                     # cameras disagree more than their errors allow
        m_pre, m_post = vpre.mean(0), vpost.mean(0)
        vpre = m_pre + (vpre - m_pre) * inflate
        vpost = m_post + (vpost - m_post) * inflate
    return vpre, vpost


def consistent_views(per_view: dict, prefer: str | None = None, chi2_max: float = 13.8,
                     floor_sd: float = 0.3, max_sd_ratio: float = 3.0) -> list[str]:
    """Cameras to fuse for one robot in one hit: the most informative set whose velocity changes agree
    pairwise (chi-square, 2 dof, 99.9%).

    A camera far less precise than the best one adds little and risks a lot (a low camera's errors are
    large and its scale shaky), so views more than max_sd_ratio times less precise than the best are
    left out. Among agreeing sets the one carrying the most information (sum of inverse variances) wins,
    not the largest one: two vague cameras agreeing with each other must not outvote one sharp camera.
    floor_sd (m/s) keeps tiny statistical errors from rejecting cameras over timing details."""
    from itertools import combinations
    cams = list(per_view)
    if len(cams) <= 1:
        return cams
    sd = {c: float(np.sqrt(np.trace(per_view[c]["cov"]) / 2) + 1e-9) for c in cams}
    best_sd = min(sd.values())
    cams = [c for c in cams if sd[c] <= max(max_sd_ratio * best_sd, 1.0)]
    info = {c: float(np.trace(np.linalg.inv(per_view[c]["cov"] + np.eye(2) * floor_sd ** 2))) for c in cams}

    def chi2(a, b):
        d = per_view[a]["dv"] - per_view[b]["dv"]
        S = per_view[a]["cov"] + per_view[b]["cov"] + np.eye(2) * 2 * floor_sd ** 2
        return float(d @ np.linalg.solve(S, d))
    pair = {(a, b): chi2(a, b) for a, b in combinations(cams, 2)}
    subsets = [sub for r in range(1, len(cams) + 1) for sub in combinations(cams, r)
               if all(pair[(a, b)] < chi2_max for a, b in combinations(sub, 2))]
    best = max(subsets, key=lambda sub: (sum(info[c] for c in sub), prefer in sub if prefer else 0))
    return list(best)


def _yaw_rate(t: np.ndarray, theta: np.ndarray, use: np.ndarray, t_at: np.ndarray, after: bool,
              rng: np.random.Generator) -> np.ndarray | None:
    """Samples of the yaw rate (rad/s) at the times t_at, from the headings of the frames in use.

    Only the unbroken run of frames next to the hit counts (at most one frame missing in a row): a
    longer hole means the heading was lost, to blur or a tumble, and the turns in it cannot be counted.
    None when there are too few frames or the spin is too fast to follow (about 140 rad/s at 60 fps).
    Before the hit the rate is taken as constant. After it the wheels scrub sideways, which brakes the
    spin like dry friction, at a constant rate: heading = a + w0 tau - 1/2 d tau^2, so the rate at
    separation is not read low. The braking term is kept only if it does oppose the spin."""
    i = np.nonzero(use)[0]
    if len(i) < 3:
        return None
    i = i[::1 if after else -1]
    gap = np.abs(np.diff(t[i])) > 2.5 * np.median(np.diff(t))
    i = i[: int(np.argmax(gap)) + 1 if gap.any() else None]
    if len(i) < 3:
        return None
    tau, th = t[i] - t_at.mean(), np.unwrap(theta[i])
    if np.abs(np.diff(th)).max() > 0.75 * np.pi:
        return None        # near half a turn between frames: which way it turned can no longer be told
    c, cov = np.polyfit(tau, th, 1, cov=True)
    c, cov = np.r_[0.0, c], np.pad(cov, ((1, 0), (1, 0)))
    if after and len(i) >= 6:
        c2, cov2 = np.polyfit(tau, th, 2, cov=True)
        if c2[0] * c2[1] < 0:
            c, cov = c2, cov2
    d = rng.multivariate_normal(c, cov, len(t_at), method="eigh")
    return d[:, 1] + 2 * d[:, 0] * (t_at - t_at.mean())


def flight_z(t, v0, t0):
    """Height (m) of a robot thrown off the floor at t0 with vertical speed v0: free flight, 0 on the floor."""
    tau = np.asarray(t, float) - t0
    return np.clip(v0 * tau - 0.5 * G * tau ** 2, 0.0, None)


def flight_fit(t: np.ndarray, z: np.ndarray, gap: tuple[float, float], n_draws: int, rng: np.random.Generator,
               cam: np.ndarray | None = None, z_sd: float | None = None, max_peak_m: float = 2.5,
               t_impact: tuple[float, float] | None = None) -> dict | None:
    """Vertical launch speed of a robot thrown off the floor, from the height of its bottom above the
    floor (low cameras: noisy, and seen in only some frames).

    In free flight z = v0 tau - g tau^2 / 2 from the impact (tau = t - t0, t0 somewhere in the contact
    gap) until it lands, and z = 0 on the floor before and after. That is energy conservation
    (v0^2 = v^2 + 2 g z at any height on the way up or down) fitted to every reading at once, so the
    noisy heights and the time in the air all count. No peak is needed: a height and the time it took
    to get there give v0. A Student-t likelihood keeps a stray reading from deciding it. The arc's top
    stays below max_peak_m (the large cages' ceiling cameras hang 2.4 to 2.6 m up). t_impact: (mean, sd)
    of the impact time from its click in the audio; without it t0 is anywhere in the gap, and for an arc
    seen only rising that spread sets most of the interval.
    Returns draws of v0 (m/s) and t0, or None when the arc does not rise clearly above the readings'
    scatter. An arc seen only on its way up must also reach well above the scatter, over RISE_MIN_S,
    and its v0 must stay clear of the cap: Larg v Supernova 20.1 s, three readings 5 to 13 cm up right
    after the contact, would otherwise give a throw to the ceiling."""
    t, z = np.asarray(t, float), np.asarray(z, float)
    cam = np.zeros(t.size, int) if cam is None else np.asarray(cam)
    ok = np.isfinite(t) & np.isfinite(z)
    t, z, cam = t[ok], z[ok], cam[ok]
    lo, hi = gap
    if z_sd is None:                                   # the readings' own scatter while on the floor
        fl = z[t < lo - 0.05]
        z_sd = 1.4826 * float(np.median(np.abs(fl - np.median(fl)))) if fl.size >= 8 else 0.06
    z_sd = max(z_sd, 0.02)
    before = z[(t > lo - 0.3) & (t <= lo)]
    if before.size >= 3 and np.median(before) > max(0.04, 2 * z_sd):
        return None                                    # already off the floor before the hit: not thrown by it
    v_max = np.sqrt(2 * G * max_peak_m)
    v0 = np.arange(0.0, v_max, 0.02)
    t0 = np.linspace(lo, hi, 7) if hi > lo else np.array([lo])
    prior = np.zeros(t0.size)
    if t_impact is not None and np.isfinite(t_impact[0]):    # the click pins the impact inside the gap
        t0 = np.unique(np.clip(t_impact[0] + t_impact[1] * np.linspace(-3, 3, 13), lo, hi))
        prior = -0.5 * ((t0 - t_impact[0]) / t_impact[1]) ** 2
    zm = flight_z(t[None, None, :], v0[:, None, None], t0[None, :, None])
    for _ in range(2):          # the second pass widens the noise to the arc's own misfit, if larger
        ll = -2.0 * np.log1p(((z - zm) / z_sd) ** 2 / 3.0).sum(2) + prior   # Student-t, 3 degrees of freedom
        p = np.exp(ll - ll.max())
        p /= p.sum()
        iv, it = np.unravel_index(int(p.argmax()), p.shape)
        t_land = t0[it] + 2 * v0[iv] / G
        near = (t > t0[it] - 0.1) & (t < t_land + 0.3)
        r = (z - zm[iv, it])[near]
        if r.size < 5:
            break
        z_sd = max(z_sd, 1.4826 * float(np.median(np.abs(r - np.median(r)))))
    air = (t > t0[it]) & (t < t_land)
    n_air, peak = int(air.sum()), float(v0[iv] ** 2 / (2 * G))
    apex = t0[it] + v0[iv] / G
    up = air & (t < apex)
    falling = int(((t >= apex) & (t < t_land + 0.3)).sum())
    if n_air < 4 or not up.any() or peak < 1.5 * z_sd:
        return None
    iv, it = np.unravel_index(rng.choice(p.size, n_draws, p=p.ravel()), p.shape)
    if not falling:        # seen only on the way up: the rise itself must be clear and say where it ends
        if (z[up].max() < max(RISE_MIN_M, 4 * z_sd) or np.ptp(t[up]) < RISE_MIN_S
                or np.percentile(v0[iv], 95) > v_max - 0.1):
            return None
    return dict(v0=np.clip(v0[iv] + rng.uniform(-0.01, 0.01, n_draws), 0.0, None), t0=t0[it], n_air=n_air,
                z_sd=z_sd, peak=peak, n_cams=int(np.unique(cam[air]).size))


def _free_runs(t: np.ndarray, good: np.ndarray, P: np.ndarray, lo: float, hi: float, floor_m, reach: float,
               max_hole: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """The frames before and after a contact in which the robot moves freely: the unbroken run of good
    frames next to the contact (a hole longer than max_hole s can hide another contact), ended where
    the robot meets a wall (its centre within reach of a wall it is closing on): it bounces there, and
    a fit across the bounce would mix the wall's push into the hit's."""
    half = np.asarray(floor_m, float) / 2
    runs = []
    for after in (False, True):
        i = np.flatnonzero(good & ((t > hi - 1e-9) if after else (t < lo + 1e-9)))
        i = i if after else i[::-1]                 # walking away from the contact
        if i.size:
            stop = np.flatnonzero(np.abs(np.diff(t[i])) > max_hole)
            i = i[: stop[0] + 1] if stop.size else i
        if i.size > 1:
            d = (half - np.abs(P[i])).min(1)       # distance to the nearest wall
            wall = (d < reach) & np.r_[False, np.diff(d) < 0]
            i = i[: int(np.argmax(wall))] if wall.any() else i
        m = np.zeros(len(t), bool)
        m[i] = True
        runs.append(m)
    return runs[0], runs[1]


SPIKE_M = 0.15     # a frame this far off the path its segment's other frames give is a wrong position


def _spikes(t: np.ndarray, P: np.ndarray, use: np.ndarray, t0: float, floor_m: float = SPIKE_M) -> np.ndarray:
    """Frames of one motion segment whose position is off the path the segment's other frames give: a
    blob split wrongly as the robots part, a spark or a piece of the other robot taken for the robot.
    One such frame at the contact end is what the segment fit extrapolates to the impact (Larg v
    Supernova 45.15 s: 0.83 m off, Supernova's velocity change read 9 m/s against 0.4).

    Each frame is predicted from the others (the segment fit without it); the worst is dropped while it
    misses by more than floor_m and 5 robust sd of the other frames' scatter about that fit, and the
    rest are checked again. On Larg v Supernova's 4K windows the misses run 0.7 cm median and 4.5 cm at
    p90. At most a third of the frames go. A frame at the end of a segment is predicted by extrapolating
    the others, so the scatter test grows with that prediction's own error (sqrt(1 + leverage)): without
    that, a fair last frame of a scattered segment went (Larg v Supernova 56.09 s, contact view: 23 cm off
    at leverage 4.4, and dropping it moved Larg's velocity change from 6.8 to 9.7 m/s). The floor does not
    grow: a frame that far off is wrong wherever it sits (the n-batch's camera pairs lost a third of their
    gain when it grew too). The leverage is the plain polynomial's, which leaves out the fit's acceleration
    prior and so overstates a long extrapolation: it is capped at 4 (the same hit's Supernova frame 71 cm
    off after a 70 ms hole, leverage 20, still goes)."""
    i = np.flatnonzero(use)
    bad = np.zeros(len(t), bool)
    n_max = len(i) // 3

    def path(k, at):
        f = _segment_fit(t[k] - t0, P[k], np.full(len(k), 0.02))
        tau = (t[at] - t0)[:, None]
        X = np.vander(t[k] - t0, f["order"] + 1, increasing=True)
        x = tau ** np.arange(f["order"] + 1)
        lev = np.einsum("ij,jk,ik->i", x, np.linalg.pinv(X.T @ X), x)
        return sum(f["coef"][p] * tau ** p for p in range(f["order"] + 1)), lev

    while len(i) >= 6 and bad.sum() < n_max:
        pr = [path(np.delete(i, j), [x]) for j, x in enumerate(i)]
        miss = np.array([np.linalg.norm(P[x] - q[0][0]) for x, q in zip(i, pr)])
        grow = np.sqrt(1 + np.minimum([q[1][0] for q in pr], 4.0))
        j = int(np.argmax(miss / grow))
        k = np.delete(i, j)
        scatter = 1.4826 * float(np.median(np.linalg.norm(P[k] - path(k, k)[0], axis=1)))
        if miss[j] <= max(floor_m, 5 * scatter * grow[j]):
            break
        bad[i[j]] = True
        i = np.delete(i, j)
    return bad


def fit_hit(views: Sequence[Sequence[ViewTrack]], t_hit: float, gap: tuple[float, float],
            weight_class: int, floor_m: tuple[float, float], floor_sd_m: float,
            specs: Sequence[Any] = (None, None), n_draws: int = 2000, t_pre: float = 0.30,
            t_post: float = 0.30, post_limits: Sequence[float] | None = None,
            rng: np.random.Generator | None = None, prefer: str | None = None,
            heights: Sequence[float] | None = None, launch: Sequence[float] | None = None,
            flights: Sequence[dict | None] | None = None,
            max_contact_s: float = 0.35, min_side_s: float = 0.1,
            t_impact: tuple[float, float] | None = None) -> HitResult:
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
        robot.append(dict(m=m, h=h, k=k))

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
        # ---------- nominal per-view and joint fits (statistical error and cross-camera consistency)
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
        vs = [v for v in vs if v.camera in keep]
        if keep:
            fr = fuse([per_view[c]["dv"] for c in keep], [per_view[c]["cov"] for c in keep])
            birge = fr.birge if np.isfinite(fr.birge) else 1.0
        else:
            fr, birge = None, 1.0
        stat_scale = max(1.0, birge)
        res.per_view[f"slot{slot}"] = dict(views=per_view, birge=birge, used=keep,
                                           fused_dv=None if fr is None else fr.mean.tolist())

        # ---------- Monte Carlo
        vpre = np.full((D, 2), np.nan)
        vpost = np.full((D, 2), np.nan)
        wpre = np.full(D, np.nan)
        wpost = np.full(D, np.nan)
        if not vs:
            vel[slot] = dict(vpre=vpre, vpost=vpost, wpre=wpre, wpost=wpost)
            continue
        hs = robot[slot]["h"]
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
            vpre, vpost = _combine_views(per, stat_scale)
        vel[slot] = dict(vpre=vpre, vpost=vpost, wpre=wpre, wpost=wpost)

        # ---------- yaw rate at the hit from the heading tracks (views steep enough to give a heading)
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
        if om_pre:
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
            vel[slot]["wpre"] = rng.normal(mu0, s0, D)
            vel[slot]["wpost"] = rng.normal(mu1, s1, D)

    # ---------- derived quantities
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
            fp = r.get("footprint")
            L, W = fp if fp is not None else (np.nan, np.nan)
            q[f"{tag}.yaw_rate_post"] = Quantity(f"{tag}.yaw_rate_post", "rad/s", v["wpost"])
            q[f"{tag}.d_yaw_rate"] = Quantity(f"{tag}.d_yaw_rate", "rad/s", v["wpost"] - v["wpre"])
            if np.isfinite(L) and np.isfinite(W):
                I = r["k"] * m * (L ** 2 + W ** 2) / 12.0
                ke_r = 0.5 * I * (v["wpost"] - v["wpre"]) ** 2
                q[f"{tag}.d_ang_mom"] = Quantity(f"{tag}.d_ang_mom", "N m s", I * (v["wpost"] - v["wpre"]),
                                                 notes="yaw angular momentum change, + counter-clockwise from above; "
                                                       "yaw inertia from a wide prior")
                q[f"{tag}.ke_rot_delivered"] = Quantity(f"{tag}.ke_rot_delivered", "J", ke_r,
                                                        notes="yaw inertia from a wide prior")
        if f"{tag}.ke_rot_delivered" in q:
            tot = ke_t + np.nan_to_num(q[f"{tag}.ke_rot_delivered"].samples, nan=0.0)
        else:
            tot = ke_t
        q[f"{tag}.ke_total_delivered"] = Quantity(f"{tag}.ke_total_delivered", "J", tot,
                                                  notes="translation (launch included) + yaw" if fl is not None
                                                  else "horizontal translation + yaw; launch energy not included")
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
            for k in ("d_yaw_rate", "ke_rot_delivered"):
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
    res.diagnostics.update(cameras=cams, n_draws=D)
    return res


def set_footprints(robot_fp: Sequence[tuple[float, float] | None], res: HitResult) -> None:  # pragma: no cover
    """Placeholder kept for API stability."""
    return None


# ---------------------------------------------------------------- cross-camera identity check

def harmonize_identities(views: Sequence[list[ViewTrack]], split_times: Sequence[float], z: float = 0.04,
                         margin_m: float = 0.05, keep: str | None = None) -> list[tuple[str, int]]:
    """Fix robot identity swaps that happen in some cameras but not others.

    views[slot][i] must be camera i for both slots. Time is cut into segments at split_times
    (contacts). In each segment every camera votes on whether its slot labels agree with each
    other camera's (positions compared on the floor). The swap pattern that minimises
    disagreement (ties: fewest swaps) is applied in place; when as many cameras would flip as stay, camera
    keep (the anchor) stays. Returns (camera, segment) swaps.
    """
    n = len(views[0])
    if n < 2:
        return []
    cams = [views[0][i].camera for i in range(n)]
    pos = []
    for i in range(n):
        v0, v1 = views[0][i], views[1][i]
        P0 = backproject(v0.calib.theta, v0.uv, z, v0.calib.cx, v0.calib.cy)[:, :2]
        P1 = backproject(v1.calib.theta, v1.uv, z, v1.calib.cx, v1.calib.cy)[:, :2]
        pos.append((v0.t, P0, P1, v0.good & v1.good))
    edges = [-np.inf] + sorted(split_times) + [np.inf]
    swaps = []
    for k in range(len(edges) - 1):
        a, b = edges[k], edges[k + 1]
        A = np.zeros((n, n))
        for i in range(n):
            ti, P0i, P1i, gi = pos[i]
            si = gi & (ti > a) & (ti < b)
            if si.sum() < 2:
                continue
            for j in range(n):
                if j == i:
                    continue
                tj, P0j, P1j, gj = pos[j]
                sj = gj & (tj > a) & (tj < b)
                if sj.sum() < 2:
                    continue
                Q0 = np.stack([np.interp(ti[si], tj[sj], P0j[sj, c]) for c in range(2)], 1)
                Q1 = np.stack([np.interp(ti[si], tj[sj], P1j[sj, c]) for c in range(2)], 1)
                d_same = np.linalg.norm(P0i[si] - Q0, axis=1) + np.linalg.norm(P1i[si] - Q1, axis=1)
                d_swap = np.linalg.norm(P0i[si] - Q1, axis=1) + np.linalg.norm(P1i[si] - Q0, axis=1)
                A[i, j] = np.sum(d_swap > d_same + margin_m) - np.sum(d_same > d_swap + margin_m)
        if not A.any():
            continue
        best, best_score = None, None
        for mask in range(1 << n):
            x = np.array([(mask >> i) & 1 for i in range(n)])
            agree = np.where(x[:, None] == x[None, :], 1.0, -1.0)
            score = float((A * agree).sum())
            key = (score, -x.sum())
            if best_score is None or key > best_score:
                best, best_score = x, key
        if best.sum() * 2 > n:            # keep the majority labelling, flip the minority
            best = 1 - best
        elif best.sum() * 2 == n and keep in cams and best[cams.index(keep)]:
            best = 1 - best               # no majority (two cameras disagreeing): the anchor's labels stand
        for i in np.nonzero(best)[0]:
            v0, v1 = views[0][i], views[1][i]
            seg = (v0.t > a) & (v0.t < b)
            for attr in ("uv", "good", "theta"):
                x0, x1 = getattr(v0, attr), getattr(v1, attr)
                if x0 is None or x1 is None:
                    continue
                tmp = x0[seg].copy()
                x0[seg] = x1[seg]
                x1[seg] = tmp
            swaps.append((cams[i], k))
    return swaps


# ---------------------------------------------------------------- coarse hit candidates

def hit_candidates(t: np.ndarray, xy: np.ndarray, good: np.ndarray, robot_radius_m: float,
                   dv_thresh: float = 1.0, win: float = 0.12, min_sep: float = 0.35,
                   contact_margin_m: float = 0.10) -> list[dict]:
    """Find likely hits from floor-plane tracks of both robots (one camera or fused).

    xy: (F, 2, 2) positions; good: (F, 2). A candidate needs the robots within contact range
    and a velocity change above dv_thresh (m/s) for at least one robot across the gap.
    """
    F = len(t)
    if F < 10:
        return []
    sep = np.linalg.norm(xy[:, 0] - xy[:, 1], axis=1)
    near = sep < (2 * robot_radius_m + contact_margin_m)
    cands = []
    for i in np.nonzero(near)[0]:
        ti = t[i]
        best = 0.0
        for s in range(2):
            pre = good[:, s] & (t < ti) & (t >= ti - win)
            post = good[:, s] & (t > ti) & (t <= ti + win)
            if pre.sum() < 3 or post.sum() < 3:
                continue
            vp = np.polyfit(t[pre] - ti, xy[pre, s], 1)[0]
            vq = np.polyfit(t[post] - ti, xy[post, s], 1)[0]
            best = max(best, float(np.linalg.norm(vq - vp)))
        if best >= dv_thresh:
            cands.append(dict(t=float(ti), dv=best, idx=int(i)))
    # non-maximum suppression in time
    cands.sort(key=lambda c: -c["dv"])
    kept: list[dict] = []
    for c in cands:
        if all(abs(c["t"] - k["t"]) >= min_sep for k in kept):
            kept.append(c)
    return sorted(kept, key=lambda c: c["t"])


def contact_gap(views: Sequence[Sequence[ViewTrack]], t_center: float, search: float = 0.3,
                prefer: str | None = None) -> tuple[float, float]:
    """(last frame with both robots seen separately before the contact, first such frame after it).

    Taken from one camera: the preferred one (the anchor) if present, else the one with the most clean
    frames near the hit. Side views see the robots overlap far more often than the overhead view does,
    so mixing cameras would stretch or scramble the contact. The contact is the run of not-clean frames
    nearest the hit."""
    cams = [v.camera for v in views[0]]
    if not cams:
        return (t_center - 1 / 120, t_center + 1 / 120)

    def pair(cam):
        v0 = next(v for v in views[0] if v.camera == cam)
        v1 = next(v for v in views[1] if v.camera == cam)
        return v0.t, v0.good & v1.good

    def n_clean(cam):
        t, g = pair(cam)
        return int((g & (np.abs(t - t_center) <= search)).sum())

    cam = prefer if prefer in cams else max(cams, key=n_clean)
    t, good = pair(cam)
    bad = np.flatnonzero(~good & (np.abs(t - t_center) <= search))
    if bad.size:
        runs = np.split(bad, np.flatnonzero(np.diff(bad) > 1) + 1)
        run = min(runs, key=lambda r: float(np.min(np.abs(t[r] - t_center))))
        a, b = t[run[0]], t[run[-1]]
    else:
        a = b = t_center
    before = good & (t < a)
    after = good & (t > b)
    lo = float(t[before].max()) if before.any() else float(a)
    hi = float(t[after].min()) if after.any() else float(b)
    # one robot seen alone again, at its usual size, ends the contact even while the other is still out of
    # sight (thrown out of view, hidden): only the robot that stayed down is measured then (fit_hit)
    for q in range(2):
        v = next(v for v in views[q] if v.camera == cam)
        alone = v.good & (t > a)
        if v.area is not None:
            usual = np.nanmedian(v.area[v.good]) if v.good.any() else np.nan
            alone &= ~(v.area > 1.3 * usual)
        if alone.any():
            hi = min(hi, float(t[alone].min()))
    if not hi > lo:
        return (t_center - 1 / 120, t_center + 1 / 120)
    return (lo, hi)