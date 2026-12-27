"""Launch speed of a robot thrown off the floor."""
from __future__ import annotations

import numpy as np

from .model import G, RISE_MIN_M, RISE_MIN_S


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
                z_sd=z_sd, peak=peak, n_cams=int(np.unique(cam[air & (z > max(0.04, 2 * z_sd))]).size))
