"""Hits and weapon speeds from the audio."""
from __future__ import annotations

import numpy as np

from .. import audio as audio_mod, weapon as weapon_mod
from ..camera import backproject
from ..hits import HitResult, ROBOT_RADIUS_M, drop_robot
from ..media import read_audio
from ..track import TrackResult


def heard_falls(an, ref: TrackResult, weight_class: int, z: float) -> list[tuple[dict, float, tuple[float, float]]]:
    """Weapon falls no hit was paired with, with the robots together then (sharing a blob, or closer than
    two robot radii plus 0.2 m on the reference camera): a weapon biting inside a contact, which the
    video's hit finder cannot see (it needs both robots seen apart within 0.12 s either side). Returns
    (fall, fall time, spell) per fall; spell = (last frame before the fall with both robots seen apart,
    first such frame after it), the fall time twice when they are seen apart there."""
    cal = ref.meta["calib"]
    P = [backproject(cal.theta, ref.uv[:, s_], z, cal.cx, cal.cy)[:, :2] for s_ in range(2)]
    apart = ~ref.missing.any(1) & ~ref.merged.any(1) & np.isfinite(P[0]).all(1) & np.isfinite(P[1]).all(1)
    out = []
    for d in an.impacts:
        if d.get("hit_t") is not None or "speed_ratio" not in d:
            continue
        t_f = float(d["t_drop"][0])
        w = np.abs(ref.t - t_f) <= 0.15
        if not w.any():
            continue
        sep = np.linalg.norm(P[0][w] - P[1][w], axis=1)
        close = np.isfinite(sep).any() and np.nanmin(sep) < 2 * ROBOT_RADIUS_M[weight_class] + 0.2
        if not (ref.merged[w].any(1).mean() >= 0.5 or close):
            continue
        i = int(np.argmin(np.abs(ref.t - t_f)))
        if apart[i]:
            spell = (t_f, t_f)
        else:
            a = np.flatnonzero(apart[:i])
            b = np.flatnonzero(apart[i:])
            spell = (float(ref.t[a[-1]]) if a.size else -np.inf, float(ref.t[i + b[0]]) if b.size else np.inf)
        out.append((d, t_f, spell))
    return out


def heard_candidates(an, ref: TrackResult, weight_class: int, z: float, window: float,
                     min_sep: float = 0.35) -> list[dict]:
    """Hit candidates from weapon falls inside contacts (heard_falls), so they get 4K windows, the contact
    resolver and the hit fit like the video's own candidates. Only where the robots are seen apart again
    on both sides inside one hit window (0.1 s spare each side): over a longer contact no window holds a
    before and an after to fit. The candidate sits mid-contact (its window then holds both sides), or as near
    to it as within 0.25 s of the fall: hit_drop looks for the fall 0.3 s either side of the hit. A fall
    within min_sep of one already taken adds nothing. In the n-batch 38% of such falls qualify; the rest
    stay heard only (median contact 1.6 s). The fall's audio time is kept as t_fall."""
    out = []
    for d, t_f, (lo, hi) in sorted(heard_falls(an, ref, weight_class, z), key=lambda x: x[1]):
        t = float(np.clip(0.5 * (lo + hi), t_f - 0.25, t_f + 0.25))
        if max(t - lo, hi - t) > window - 0.1:
            continue
        if any(abs(t - c["t"]) < min_sep for c in out):
            continue
        out.append(dict(t=t, dv=float("nan"), heard=d["weapon"], t_fall=t_f))
    return out

HEARD_SHOVE_WHY = "shove fit of a hit found by its sound: not checked yet, so never pooled"


def distrust_heard_shove(hr: HitResult, touch) -> bool:
    """A hit found by its sound and fitted as a shove (after-hit segment from first touch) is kept and shown
    but never pooled: on Larg v Supernova the one such fit (51.13 s) read 2.9 and 4.7 m/s against references
    of 0.5 and 1.1. Returns whether it was marked."""
    if not touch or touch[1] > touch[2]:
        return False
    for sl_ in range(2):
        drop_robot(hr, sl_, HEARD_SHOVE_WHY)
    flags = hr.diagnostics["flags"]
    flags[:] = list(dict.fromkeys(flags))
    return True


def heard_hits(an, ref: TrackResult, weight_class: int, z: float) -> list[dict]:
    """Weapon falls inside contacts that no hit took (heard_falls; Larg v Supernova: 9 such falls, the
    weapon losing up to 84% of its energy). Kept as hits with the weapon's numbers only; no velocity
    change is measured. The flag says how long the robots were not seen apart around the fall."""
    out = []
    for d, t_f, (lo, hi) in heard_falls(an, ref, weight_class, z):
        hr = HitResult(t_hit=t_f, gap=(t_f, t_f))
        for q in (d["speed_pre"], d["speed_post"], d["speed_ratio"], d["ke_lost"]):
            hr.quantities[q.name] = q
        why = (f"robots not seen apart for {hi - lo:.2f} s around it" if np.isfinite(hi - lo) and hi > lo else
               "robots not seen apart again in the track" if hi > lo else "robots near but apart")
        hr.diagnostics.update(valid=True, flags=[f"heard, not seen: weapon {d['weapon']} fell with the robots "
                                                 f"together; no velocity change measured ({why})"])
        out.append(dict(t=t_f, coarse_dv=float("nan"), result=hr, contact_s=None, identity_p=float("nan"),
                        heard_only=True))
    return out


def _weapon_analysis(audio_job, audio_source: str, off: float, hit_ts: list[float], t_to: float, tls=None):
    """Step 4's weapon tones and weapon speed timelines (process_fight runs it on a thread): the audio, as
    read beside the tracking (read again if that failed, as step 4 does), its tones, and the analysis.
    tls: the weapon timelines when step 2 already worked them out."""
    try:
        sr, x, ta = audio_job.result()
    except Exception:  # noqa: BLE001
        sr, x, ta = read_audio(audio_source)
    spec, tones = audio_mod.weapon_tones(x, sr, ta - off)
    return (sr, x, ta), spec, tones, weapon_mod.analyse(x, sr, ta - off, hit_ts, t_to=t_to, tls=tls)
