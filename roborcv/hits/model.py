"""Shared limits, the per-camera view of a hit, and its result."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..camera import Calibration, backproject
from ..uncertainty import Quantity

V_PLAUSIBLE_MPS = 20.0
MIN_SPAN_S = 0.025        # a segment's frames must span more than one frame time to give a velocity
UNRESOLVED_NOTE = "unresolved: consistent with no change, read p95 as an upper limit"
NOT_VALID_NOTE = "not valid"
ROBOT_RADIUS_M = {3: 0.13, 12: 0.21, 30: 0.30}    # half a typical robot's length, by weight class
ROBOT_SIZE_M = {3: (0.22, 0.18), 12: (0.38, 0.30), 30: (0.55, 0.45)}   # typical footprint (L, W)
WALL_INSET_M = 0.15     # the kick plate and rail stand inside the floor edge: on Larg v Supernova's overhead
                        # robot centres stop 0.34 to 0.37 m from the side walls' floor edge
G = 9.81
YAW_RATE_SYS = 0.16     # rad/s on each side of a hit; synthetic hits: errors of 0.2 rad/s that the fit called 0.05
RISE_MIN_M = 0.25       # an arc seen only rising must reach this high (and 4 noise sd) ...
RISE_MIN_S = 0.05       # ... over at least this long (3 frames at 60 fps)


def drop_robot(res: HitResult, slot: int, why: str, keep: tuple[str, ...] = ()) -> None:
    """One robot's numbers in a hit cannot be trusted (it flew, or its track broke), the other's can: that
    robot's quantities and the pair's are marked not valid (kept and shown, never pooled) and the other
    robot's stand. keep: that robot's numbers that do not depend on what went wrong. With both robots dropped
    the hit is not valid."""
    for name, q in res.quantities.items():
        pair = not name.startswith("slot") and not name.startswith("weapon_")      # weapon speeds come from the sound
        if (name.startswith(f"slot{slot}.") and name.split(".")[1] not in keep) or pair:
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


def _metres_per_px(cal: Calibration, uv: np.ndarray, z: float) -> np.ndarray:
    P0 = backproject(cal.theta, uv, z, cal.cx, cal.cy)
    P1 = backproject(cal.theta, uv + [1.0, 0.0], z, cal.cx, cal.cy)
    P2 = backproject(cal.theta, uv + [0.0, 1.0], z, cal.cx, cal.cy)
    return 0.5 * (np.linalg.norm(P1 - P0, axis=1) + np.linalg.norm(P2 - P0, axis=1))
