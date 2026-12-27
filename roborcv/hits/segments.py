"""Motion just before and after a hit: fits, Monte Carlo draws, stray frames."""
from __future__ import annotations

import numpy as np

from .. import config
from ..uncertainty import mass_samples, sample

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
    return s * s * s * (t * t / 12 - s * t / 24 + s * s / 120)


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


WALL_CLOSE_M = 0.03     # a robot this much nearer the wall than it was is closing on it; less is position noise


def _free_runs(t: np.ndarray, good: np.ndarray, P: np.ndarray, lo: float, hi: float, floor_m, reach: float,
               max_hole: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """The frames before and after a contact in which the robot moves freely: the unbroken run of good
    frames next to the contact (a hole longer than max_hole s can hide another contact), ended where
    the robot meets a wall (its centre within reach of a wall and WALL_CLOSE_M nearer it than it has been):
    it bounces there, and a fit across the bounce would mix the wall's push into the hit's."""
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
            wall = (d < reach) & (np.maximum.accumulate(d) - d > WALL_CLOSE_M)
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
    off after a 70 ms hole, leverage 20, still goes).

    Two such frames in a row at the contact end hide each other: each looks fair beside the other, and the
    fit reads a huge velocity. So when no single frame goes, those two are predicted together from the rest.
    They go when both miss by the same limits and by about as much: a jump, where a real bend in the path
    grows steadily towards its end."""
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
        if miss[j] > max(floor_m, 5 * scatter * grow[j]):
            bad[i[j]] = True
            i = np.delete(i, j)
            continue
        end = np.argsort(np.abs(t[i] - t0))[:2]
        k = np.delete(i, end)
        if len(k) < 6 or bad.sum() + 2 > n_max:
            break
        q, lev = path(k, i[end])
        off = np.linalg.norm(P[i[end]] - q, axis=1)
        scatter = 1.4826 * float(np.median(np.linalg.norm(P[k] - path(k, k)[0], axis=1)))
        if (off <= np.maximum(floor_m, 5 * scatter * np.sqrt(1 + np.minimum(lev, 4.0)))).any() or off.min() < 0.5 * off.max():
            break
        bad[i[end]] = True
        i = k
    return bad
