"""Fight processing: per-camera full-fight tracking (coarse pass), hit candidates, hit physics,
weapon tones, failure-mode events. Video is read from local files or streamed from URLs.

Time conventions: t_file = seconds in a recording's own timestamps; t_fight = wall-clock seconds
since the fight started (BrettZone's `offset + t` convention), t_file = t_fight + offset_cam.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from . import audio as audio_mod
from . import impact as impact_mod
from . import weapon as weapon_mod
from . import config, events
from .api import FightRecord, Recording
from .camera import Calibration, backproject, rodrigues, rotation_to_rvec
from .hits import (ROBOT_RADIUS_M, HitResult, ViewTrack, _metres_per_px, contact_gap, drop_robot, fit_hit, flight_fit,
                   harmonize_identities, hit_candidates)
from .identity import contact_segments, label_runs, reidentify
from .media import iter_frames, read_audio, sample_frames, video_info
from .track import run_tracker as _run_tracker  # noqa: F401
from .track import SIG_BINS, RobotTracker, TrackResult, foreground, heading_tracks, median_background, run_tracker
from .witness import (bottom_heights, foregrounds, fused_floor, identity_votes, is_low, keep_foreground, launch_evidence,
                      launches, standing_heights)

log = logging.getLogger("roborcv")

ROBOT_AREA_M2 = {3: 0.04, 12: 0.10, 30: 0.22}
ROBOT_SIZE_M = {3: (0.22, 0.18), 12: (0.38, 0.30), 30: (0.55, 0.45)}      # typical footprint (L, W)
# blobs bigger than this are the house bot (Fluffy / Flo footprint ~0.32 m2). The 3 lb house bot (the
# "BRETT" box) is a tall box: from the low 3 lb overhead its blob reads 0.36 to 0.53 m2 of floor while it
# drives, against 0.05 to 0.07 m2 for a beetle and about 0.15 m2 for two in contact
HOUSE_AREA_M2 = {3: 0.20, 12: 0.24, 30: 0.40}


@dataclass
class CameraSource:
    recording: Recording
    path: str                      # local file or URL
    calib: Calibration | None
    offset_s: float                # t_file = t_fight + offset_s
    sync_sd_s: float = 0.010


@dataclass
class FightResult:
    record: FightRecord
    tracks: dict[str, TrackResult] = field(default_factory=dict)
    hits: list[dict] = field(default_factory=list)
    events: list[events.Event] = field(default_factory=list)
    tones: list = field(default_factory=list)
    weapons: Any = None                               # weapon.WeaponAnalysis (speed timelines, spin-ups)
    spectrogram: Any = None
    notes: list[str] = field(default_factory=list)
    anchor: str | None = None                         # reference camera for the multi-camera checks
    dropped: dict[str, TrackResult] = field(default_factory=dict)   # cameras that failed the checks
    witnesses: dict[str, Any] = field(default_factory=dict)         # low cameras (witness.Witness)
    votes: dict[tuple[float, float], list[int]] = field(default_factory=dict)  # per anchor segment: +1 kept, -1 swapped
    heights: Any = None                               # (2,) each robot's height (m) from the low cameras
    lifts: list = field(default_factory=list)         # two-camera lifts (high_lifts), found before the floor check
    contacts: list = field(default_factory=list)      # every contact the resolver worked through, measured or not


# ---------------------------------------------------------------- backgrounds

def keyframe_samples(path: str, t0: float, t1: float, scale: float, sample_dt: float = 1.0) -> list:
    """One keyframe per sample_dt (file time, frame)."""
    samples = []
    next_t = -np.inf
    for t, f in iter_frames(path, t0, t1, scale=scale, keyframes_only=True):
        if t >= next_t:
            samples.append((t, f))
            next_t = t + sample_dt
    if not samples:
        raise RuntimeError(f"no frames read from {path}")
    return samples


def block_backgrounds(path: str, t0: float, t1: float, scale: float, block_s: float = 10.0,
                      half_window_s: float = 25.0, sample_dt: float = 1.0, samples: list | None = None,
                      exclude: list | None = None) -> list[tuple[float, np.ndarray]]:
    """Rolling median backgrounds: debris piles up and floors get cut during a fight, so a single
    background for the whole fight drifts. One background per block, from samples within +-half_window_s.
    exclude: per sample, the pixels to leave out (or None), such as what a knocked camera did not see."""
    samples = samples or keyframe_samples(path, t0, t1, scale, sample_dt)
    ts = np.array([s[0] for s in samples])
    out = []
    for c in np.arange(t0 + block_s / 2, t1 + block_s, block_s):
        idx = np.nonzero(np.abs(ts - c) <= half_window_s)[0]
        if len(idx) < 9:
            idx = np.argsort(np.abs(ts - c))[:9]
        ex = None
        if exclude is not None and any(exclude[i] is not None for i in idx):
            none = np.zeros(samples[0][1].shape[:2], bool)
            ex = [none if exclude[i] is None else exclude[i] for i in idx]
        out.append((float(c), median_background([samples[i][1] for i in idx], exclude=ex)))
    return out


class Stabilizer:
    """A camera knocked during the fight (or re-aimed since it was calibrated), put back into one view.

    The keyframes are cut where the image jumps; each stable stretch gets its own pose (turned about the
    camera's centre until the floor boundary sits on the image's edges), and every frame is turned into
    the pose of the longest stretch. The tracker then sees a still camera with one calibration."""

    def __init__(self, cuts: list[float], cals: list[Calibration], ref: int, fixes: list | None = None):
        self.cuts, self.cals, self.ref = cuts, cals, ref
        self.fixes = fixes or [None] * len(cals)       # residual_flow corrections per stretch
        self._maps: dict = {}

    @property
    def cal(self) -> Calibration:
        return self.cals[self.ref]

    def __getstate__(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k != "_maps"} | {"_maps": {}}   # rebuilt on use

    def stretch(self, t: float) -> int:
        return int(np.searchsorted(self.cuts, t, side="right"))

    def _map(self, i: int, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
        key = (i, w, h)
        if key not in self._maps:
            from .camera import apply_flow, view_map
            mx, my = view_map(self.cal.scaled(w, h), self.cals[i].scaled(w, h))
            if self.fixes[i] is not None:
                mx, my = apply_flow(mx, my, self.fixes[i])
            self._maps[key] = (mx, my)
        return self._maps[key]

    def warp(self, t: float, frame: np.ndarray) -> np.ndarray:
        i = self.stretch(t)
        if i == self.ref:
            return frame
        h, w = frame.shape[:2]
        mx, my = self._map(i, w, h)
        return cv2.remap(frame, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    def seen(self, t: float, h: int, w: int) -> np.ndarray | None:
        """Pixels of the reference view that the camera saw at file time t (None: all of them)."""
        i = self.stretch(t)
        if i == self.ref:
            return None
        key = ("seen", i, w, h)
        if key not in self._maps:
            mx, my = self._map(i, w, h)
            m = (mx >= 1) & (mx <= w - 2) & (my >= 1) & (my <= h - 2)
            self._maps[key] = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        return self._maps[key]

    def turn(self, samples: list) -> tuple[list, list]:
        """Samples (file time, frame) turned into the reference view, and the pixels each did not see."""
        h, w = samples[0][1].shape[:2]
        unseen = [self.seen(t, h, w) for t, _ in samples]
        return [(t, self.warp(t, f)) for t, f in samples], [None if m is None else ~m for m in unseen]

    def own_backgrounds(self, path: str, scale: float, samples: list, unseen: list, min_samples: int = 20) -> dict:
        """Backgrounds of each stretch long enough to have its own, from its own (turned) samples only:
        a turn about the lens leaves a pixel or two of misalignment, and more on tall scenery near the
        camera (the mount pivots off the lens), which another stretch's background would show as change."""
        out = {}
        for k in range(len(self.cals)):
            idx = [i for i, (t, _) in enumerate(samples) if self.stretch(t) == k]
            if len(idx) >= min_samples:
                out[k] = block_backgrounds(path, samples[idx[0]][0], samples[idx[-1]][0], scale,
                                           samples=[samples[i] for i in idx], exclude=[unseen[i] for i in idx])
        return out


def _turn_deg(a: Calibration, b: Calibration) -> float:
    return float(np.degrees(np.linalg.norm(rotation_to_rvec(rodrigues(a.theta[3:6]) @ rodrigues(b.theta[3:6]).T))))


def _jumps(g: list, jump_px: float = 1.0, recent: int = 5) -> list[int]:
    """Indices of the keyframes where the picture jumps. Each keyframe is phase-correlated with the median of
    the last few of its stable stretch: the start of a stretch alone stops matching as debris piles up and
    the light drifts (correlation 0.15 a minute into a fight), so a knock late in a fight was missed. It is
    also tried against the stretch's first keyframe while that still matches, which catches a slow sag that
    never moves far between two keyframes."""
    win = cv2.createHanningWindow(g[0].shape[::-1], cv2.CV_32F)
    starts = [0]
    for i in range(1, len(g)):
        a = max(starts[-1], i - recent)
        ref = g[a] if i - a == 1 else np.median(np.stack(g[a:i]), 0).astype(np.float32)
        for r_img in (ref, g[starts[-1]]):
            (dx, dy), r = cv2.phaseCorrelate(r_img, g[i], win)
            if np.hypot(dx, dy) > jump_px and r > 0.2:
                starts.append(i)
                break
    return starts


def stabilize(samples: list, cal: Calibration, jump_px: float = 1.0,
              video: tuple[str, float] | None = None) -> tuple["Stabilizer | None", list[str]]:
    """Find where a camera's image jumps (phase correlation of keyframes at 320 px wide, see _jumps), fit
    the longest stretch's pose to the cage's edges, and register every other stretch to it by matching the
    scenery (a turn about the camera's centre). video=(path, scale) times each knock to the frame.
    Returns (Stabilizer, or None if the camera is steady and its calibration fits, notes)."""
    from .camera import refine_from_edges, reregister, residual_flow, search_rotation

    def small(f):
        h = int(round(320 * f.shape[0] / f.shape[1]))
        return np.float32(cv2.cvtColor(cv2.resize(f, (320, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY))

    g = [small(f) for _, f in samples]
    # a dropped feed (black or frozen-grey frames) is no view at all: it starts no stretch and joins no median
    view = [float(x.std()) > 4.0 for x in g]
    if not any(view):
        return None, []
    samples = [x for x, v in zip(samples, view) if v]
    g = [x for x, v in zip(g, view) if v]
    starts = _jumps(g, jump_px)
    win = cv2.createHanningWindow(g[0].shape[::-1], cv2.CV_32F)
    while True:
        bounds = starts + [len(samples)]
        meds = [median_background([f for _, f in samples[a:b]]) for a, b in zip(bounds[:-1], bounds[1:])]
        ref = int(np.argmax(np.diff(bounds)))
        turned, _ = search_rotation(cal, meds[ref])
        c = turned if turned is not None else cal
        fit, _ = refine_from_edges(c, meds[ref])
        c = fit if fit is not None else c
        if len(meds) == 1:
            break
        cals, how = [], []
        for k, m in enumerate(meds):
            if k == ref:
                cals.append(c)
                continue
            reg = reregister(c, meds[ref], m, max_rot_deg=15.0)
            cals.append(reg.calibration if reg.ok else c)
            how.append(f"{reg.rotation_deg:.1f} deg" if reg.ok else f"not measured ({reg.reason})")
        # a jump whose two sides register to the same pose was the picture changing (a big robot, smoke,
        # the lights), or a turn too small to matter: no knock there
        same = {j for j in range(1, len(cals)) if _turn_deg(cals[j], cals[j - 1]) < 0.1}
        if not same:
            break
        starts = [s_ for j, s_ in enumerate(starts) if j not in same]
    notes = []
    if turned is not None:
        notes.append(f"camera re-aimed since its calibration: turned {_turn_deg(c, cal):.1f} deg to fit this "
                     f"fight's cage edges")
    if len(meds) == 1:
        return (Stabilizer([], [c], 0), notes) if turned is not None else (None, notes)
    # what a turn about the lens leaves (the mount pivots off the lens): a smooth shift field per stretch
    stab = Stabilizer([0.5 * (samples[i - 1][0] + samples[i][0]) for i in starts[1:]], cals, ref)
    h, w = meds[ref].shape[:2]
    floor = c.floor_mask(h, w, -0.10)
    fixes, left = [], []
    for k, m in enumerate(meds):
        t_k = samples[bounds[k]][0]
        seen = stab.seen(t_k, h, w)
        coef, inf = (None, {}) if k == ref else residual_flow(meds[ref], stab.warp(t_k, m), floor & seen)
        fixes.append(coef)
        if coef is not None:
            left.append(f"{inf['shift_px_max']:.1f} px")
    cuts = []
    for i in starts[1:]:
        ta, tb = samples[i - 1][0], samples[i][0]
        cut = 0.5 * (ta + tb)
        if video is not None:
            path, scale = video
            g0 = g[i - 1]       # the keyframe just before: the stretch's first may no longer match well
            jump = np.hypot(*cv2.phaseCorrelate(g0, g[i], win)[0])
            for t, f in iter_frames(path, ta, tb, scale=320.0 / (samples[0][1].shape[1] / scale)):
                if np.hypot(*cv2.phaseCorrelate(g0, small(f), win)[0]) > 0.5 * jump:
                    cut = t
                    break
        cuts.append(cut)
    notes.append(f"camera knocked during the fight at {', '.join(f'{t:.1f} s' for t in cuts)} (file time), turned "
                 f"{', '.join(how)}" + (f" and shifted up to {', '.join(left)} by the mount" if left else "")
                 + "; every stretch turned back into one view")
    return Stabilizer(cuts, cals, ref, fixes), notes


class _SwitchingBackgroundTracker(RobotTracker):
    """RobotTracker whose background follows the rolling block backgrounds."""

    def __init__(self, bgs, *a, seen=None, stretch=None, own=None, **k):
        super().__init__(*a, bg=bgs[0][1], **k)
        self.bgs = bgs
        self._seen = seen               # file time -> pixels a knocked camera saw then (None: all)
        self._stretch = stretch         # file time -> stable stretch of a knocked camera
        self._lists = {None: bgs, **(own or {})}       # stretch -> its own block backgrounds
        self._base_mask = self.mask
        self._seen_now = None
        self._key = None
        self._centres = {k_: np.array([c for c, _ in v]) for k_, v in self._lists.items()}
        self._globals = {k_: np.median(np.stack([b for _, b in v]), axis=0).astype(v[0][1].dtype) if len(v) >= 3
                         else None for k_, v in self._lists.items()}
        self.t_now = bgs[0][0]
        self._parked: dict[int, np.ndarray] = {}
        self.bg_global = self._globals[None]

    def step_at(self, t: float, frame: np.ndarray, dt: float, full: np.ndarray | None = None) -> dict:
        if self._seen is not None:
            m = self._seen(t)
            if m is not self._seen_now:
                self._seen_now = m
                self.mask = self._base_mask if m is None else (self._base_mask & m)
        if self._stretch is not None:
            k_ = self._stretch(t)
            self._key = k_ if k_ in self._lists else None
            # a short stretch borrows backgrounds turned in from the others: allow their misalignment
            self.fg_tol = 2 if self._key is None and self._seen_now is not None else 0
        key = self._key
        i = int(np.argmin(np.abs(self._centres[key] - t)))
        self.bg = self._lists[key][i][1]
        self.bg_global = self._globals[key]
        if self.bg_global is not None:
            if (key, i) not in self._parked:
                # where this block's background differs from the whole fight's, something stood still
                # for much of the block: a stopped robot that the block background has swallowed
                fg, _ = foreground(self.bg, self.bg_global, self.mask, blur_sigma=self.blur)
                self._parked[(key, i)] = cv2.dilate(fg.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
            self.parked = self._parked[(key, i)]
        return self.step(frame, dt, full)


def track_camera(src: CameraSource, weight_class: int, t_start: float, t_end: float,
                 start_xy: np.ndarray, scale: float = 0.5) -> TrackResult:
    """Full-fight tracking for one fixed camera, on the fight clock."""
    cal = src.calib
    info = video_info(src.path)
    w, h = int(round(info.width * scale)), int(round(info.height * scale))
    cal_s = cal.scaled(w, h) if (cal.width, cal.height) != (w, h) else cal
    f0, f1 = t_start + src.offset_s, t_end + src.offset_s
    samples = keyframe_samples(src.path, max(0.0, f0), f1, scale)
    stab, stab_notes = stabilize(samples, cal_s, video=(src.path, scale))
    unseen, own = None, {}
    if stab is not None:
        cal_s = stab.cal
        samples, unseen = stab.turn(samples)
        own = stab.own_backgrounds(src.path, scale, samples, unseen)
    bgs = block_backgrounds(src.path, max(0.0, f0), f1, scale, samples=samples, exclude=unseen)
    cal_s, bump = check_bump(cal_s, bgs)
    zp = config.league()["priors"]["centroid_height_m"][weight_class]
    z = 0.5 * (zp["low"] + zp["high"])
    tr = _SwitchingBackgroundTracker(bgs, cal_s, start_xy=start_xy, robot_area_m2=ROBOT_AREA_M2[weight_class],
                                     centroid_z=z, house_area_m2=HOUSE_AREA_M2.get(weight_class),
                                     seen=(lambda t: stab.seen(t, h, w)) if stab is not None else None,
                                     stretch=stab.stretch if stab is not None else None, own=own)
    tr.prefight_s = max(0.0, src.offset_s - max(0.0, f0))
    # whole-fight colour pass, on the keyframes already read for the backgrounds (those a knocked camera
    # saw in full), each against its own block's background
    centres = np.array([c for c, _ in bgs])
    n_looks = tr.learn_looks((f, bgs[int(np.argmin(np.abs(centres - t)))][1]) for i, (t, f) in enumerate(samples)
                             if unseen is None or unseen[i] is None)

    def frames():
        for t, fr in iter_frames(src.path, max(0.0, f0), f1):
            yield t, fr

    rows = []
    t_prev = None
    for t, full in frames():
        dt = (t - t_prev) if t_prev is not None else 1 / 60
        t_prev = t
        fr = cv2.resize(full, (w, h), interpolation=cv2.INTER_AREA) if scale != 1.0 else full
        if stab is not None:
            fr, full = stab.warp(t, fr), stab.warp(t, full)
        o = tr.step_at(t, fr, max(dt, 1e-4), full)
        o.pop("fg", None)
        rows.append((t - src.offset_s, o))
    F = len(rows)

    def col(key, shape, dtype=float, fill=np.nan):
        a = np.full((F,) + shape, fill, dtype)
        for i, (_, o) in enumerate(rows):
            a[i] = o[key]
        return a

    theta, conf, look = heading_tracks(rows)
    res = TrackResult(camera=src.recording.camera, t=np.array([r[0] for r in rows]), uv=col("uv", (2, 2)),
                      area=col("area", (2,), float, 0.0), merged=col("merged", (2,), bool, False),
                      missing=col("missing", (2,), bool, False), theta=theta, theta_conf=conf,
                      elong=col("elong", (2,)), footprint=col("footprint", (2, 2)), activity=col("activity", (2,)),
                      fire_px=col("fire_px", (), float, 0.0), smoke_px=col("smoke_px", (), float, 0.0),
                      fire_xy=col("fire_xy", (2,)), n_other=col("n_other", (), float, 0.0), width=w, height=h,
                      app=col("app", (2, SIG_BINS), np.float32, 0.0), house_uv=col("house_uv", (2,)),
                      motion=col("motion", (), float, np.nan), held=col("held", (2,), bool, False), look=look)
    from . import media
    res.meta = dict(scale=scale, calib=cal_s, bgs=bgs, bump=bump, decoder=media.DECODER["used"], stab=stab,
                    stab_notes=stab_notes, own_bgs=own,
                    knocks=[c - src.offset_s for c in stab.cuts] if stab is not None else [],
                    colour_refs=[int(n) for n in tr.ref_n], looks_views=n_looks, look_sigs=tr.ref_sigs,
                    max_area_m2=tr.max_area_m2)
    return res


NO_PICTURE = "no picture: every keyframe is flat"
KNOCK_S = 0.15       # around a knock the picture shakes and the turned-back view is not yet right


def steady(tr: TrackResult, t: np.ndarray) -> np.ndarray:
    """False at times (fight clock) when this track's camera was being knocked."""
    k = np.asarray((tr.meta or {}).get("knocks") or [], float)
    t = np.asarray(t, float)
    return ~(np.abs(t[:, None] - k[None]) < KNOCK_S).any(1) if k.size else np.ones(t.shape, bool)


def check_bump(cal: Calibration, bgs: list, max_rot_deg: float = 3.0) -> tuple[Calibration, dict]:
    """The event calibration, re-fitted to this fight: the camera's rotation is re-estimated so the
    floor boundary sits on the cage edges in the robot-free background. Each background block is also
    checked against that, so a knock during the fight shows up as a note. Lens and position stay
    fixed: a bump turns a camera, it does not move it."""
    from .camera import refine_from_edges
    med = np.median(np.stack([b for _, b in bgs]), axis=0).astype(np.uint8) if len(bgs) > 1 else bgs[0][1]
    info: dict = {}
    try:
        new, inf = refine_from_edges(cal, med, max_rot_deg=max_rot_deg)
    except Exception as e:  # noqa: BLE001
        new, inf = None, {"reason": str(e)}
    info["fight"] = {k: v for k, v in inf.items()
                     if k in ("rotation_deg", "rms_before_px", "rms_after_px", "reason", "n_points")}
    # only a clear improvement counts as a bump: re-fitting noise would add error, not remove it
    if new is not None and not (inf["rms_after_px"] < 0.7 * inf["rms_before_px"] and inf["rms_after_px"] <= 2.5):
        info["fight"]["reason"] = "no bump: the event calibration already fits this fight's cage edges"
        new = None
    out = new if new is not None else cal
    moves = []
    if len(bgs) > 2:
        for t, b in bgs:
            try:
                nb, ib = refine_from_edges(out, b, max_rot_deg=max_rot_deg)
            except Exception:  # noqa: BLE001
                continue
            if nb is not None and ib.get("rotation_deg", 0.0) > 0.5 and ib["rms_after_px"] < 0.7 * ib["rms_before_px"]:
                moves.append((round(float(t), 1), round(float(ib["rotation_deg"]), 2)))
    info["blocks_moved"] = moves
    return out, info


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
    before and an after to fit. The candidate sits mid-contact (its window then holds both sides); a fall
    within min_sep of one already taken adds nothing. In the n-batch 38% of such falls qualify; the rest
    stay heard only (median contact 1.6 s). The fall's audio time is kept as t_fall."""
    out = []
    for d, t_f, (lo, hi) in sorted(heard_falls(an, ref, weight_class, z), key=lambda x: x[1]):
        if hi - lo > 2 * (window - 0.1):
            continue
        t = 0.5 * (lo + hi)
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


def floor_track(tr: TrackResult, cal, z: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A whole-fight track's two robots on the floor (t, (F, 2, 2) positions, frames that see both apart):
    the reference a hit window's labels are checked against."""
    P = np.stack([backproject(cal.theta, tr.uv[:, s_], z, cal.cx, cal.cy)[:, :2] for s_ in range(2)], 1)
    return tr.t, P, ~tr.merged.any(1) & ~tr.missing.any(1) & np.isfinite(P).all((1, 2))


def label_flips(t: np.ndarray, P: np.ndarray, seen: np.ndarray, refs: list, min_sep_m: float,
                margin_m: float = 0.1) -> np.ndarray:
    """The frames of a hit window whose two robots must be swapped to sit on the reference tracks' robots.

    seen: (n, 2) which robots the window has in each frame ((n,) for both or neither). Each frame votes
    once per reference (floor_track) that sees both robots apart: a frame with both robots by both
    positions, a frame with one robot by whether it sits on that robot or the other. The window is cut
    into stretches at every frame where a robot is lost or the two are closer than min_sep_m, and again
    where they come apart: the window's tracker can swap them there. Each stretch takes its majority, and
    a frame with a clear vote of its own keeps it (a swap the cuts missed, or one inside a close pass).
    Frames with no vote at all (merged, lost) keep the window's labels."""
    seen = np.asarray(seen, bool)
    seen = np.repeat(seen[:, None], 2, 1) if seen.ndim == 1 else seen
    both, one = seen.all(1), seen.sum(1) == 1
    close = both & (np.linalg.norm(P[:, 0] - P[:, 1], axis=1) < min_sep_m)
    state = np.where(~both, 0, np.where(close, 1, 2))       # lost, close, clear: a new stretch at each change
    stretch = np.cumsum(np.r_[0, state[1:] != state[:-1]])
    k1 = seen[:, 1].astype(int) * one                        # the robot a one-robot frame has
    P1 = P[np.arange(len(t)), k1]
    v = np.zeros(len(t), int)
    for tc, Q, ok in refs:
        if len(tc) < 2:
            continue
        j = np.clip(np.searchsorted(tc, t), 1, len(tc) - 1)
        j = np.where(np.abs(tc[j - 1] - t) < np.abs(tc[j] - t), j - 1, j)
        near = ok[j] & (np.abs(tc[j] - t) < 0.02)
        same = np.where(both, np.linalg.norm(P - Q[j], axis=2).sum(1), np.linalg.norm(P1 - Q[j, k1], axis=1))
        cross = np.where(both, np.linalg.norm(P - Q[j][:, ::-1], axis=2).sum(1), np.linalg.norm(P1 - Q[j, 1 - k1], axis=1))
        use = near & (both | one)
        v += np.where(use & (cross + margin_m < same), 1, np.where(use & (same + margin_m < cross), -1, 0))
    flip = np.zeros(len(t), bool)
    for k in np.unique(stretch):
        m = stretch == k
        flip[m] = v[m].sum() > 0
    return np.where(v > 0, True, np.where(v < 0, False, flip))


def off_track(t: np.ndarray, P: np.ndarray, seen: np.ndarray, refs: list, tol_m: float = 0.3,
              lag_s: float = 0.05, need_all: bool = True) -> np.ndarray:
    """(n, 2) frames of a hit window whose robot is far from where the whole-fight tracks (floor_track)
    put that robot at that moment: the window's tracker followed something else there (a piece of the
    other robot, debris, the other robot itself), and a stretch of such frames is a velocity change that
    never happened. A reference counts only where it sees both robots apart. The 720p proxies' frame times
    wander up to about 40 ms from the 4K originals', so the tolerance grows with the robot's speed by
    lag_s. need_all: flagged only when every reference that sees the robot disagrees (one reference can
    have the robots swapped)."""
    seen = np.asarray(seen, bool)
    n_far = np.zeros(P.shape[:2], int)
    n_ref = np.zeros(P.shape[:2], int)
    for tc, Q, ok in refs:
        if len(tc) < 3:
            continue
        j = np.clip(np.searchsorted(tc, t), 1, len(tc) - 1)
        j = np.where(np.abs(tc[j - 1] - t) < np.abs(tc[j] - t), j - 1, j)
        near = ok[j] & (np.abs(tc[j] - t) < 0.02)
        v = np.linalg.norm(np.gradient(np.where(ok[:, None, None], Q, np.nan), tc, axis=0), axis=2)[j]
        tol = tol_m + lag_s * np.clip(np.nan_to_num(v, nan=10.0), 0.0, 10.0)
        d = np.linalg.norm(P - Q[j], axis=2)
        chk = near[:, None] & seen & np.isfinite(d)
        n_ref += chk
        n_far += chk & (d > tol)
    return (n_far > 0) & ((n_far == n_ref) if need_all else True)


def follow_coarse(res: TrackResult, coarse: TrackResult, cal_f, cal_c, z: float, min_sep_m: float,
                  anchor: tuple | None = None) -> int:
    """Give a hit window's robots the labels the camera's whole-fight track has (and the anchor's, when
    given as a floor_track of another camera). The window's own tracker can swap them in a contact, and its
    colour check has only the window's first 0.15 s to learn from; the whole-fight tracks were relabelled
    with the whole fight's colour evidence. Returns how many frames were swapped."""
    if len(res.t) < 3 or len(coarse.t) < 3:
        return 0
    _, P, _ = floor_track(res, cal_f, z)
    seen = ~res.merged & ~res.missing & np.isfinite(P).all(2)
    refs = [floor_track(coarse, cal_c, z)] + ([anchor] if anchor is not None else [])
    flip = label_flips(res.t, P, seen, refs, min_sep_m)
    res.swap_slots(flip)
    return int(flip.sum())


def fine_views(src: CameraSource, url: str, coarse: TrackResult, t_hit: float, weight_class: int,
               window: float = 0.4, scale: float = 0.5, z: float = 0.045, grab: bool = False,
               start_fallback: np.ndarray | None = None, anchor: tuple | None = None):
    """Track both robots in a short window of the full-resolution original, with its true timestamps.

    Background: the coarse block background nearest the hit, upsampled; frame and background are both
    blurred slightly so the upsampling does not show up as foreground."""
    info = video_info(url)
    w, h = int(round(info.width * scale)), int(round(info.height * scale))
    cal_f = coarse.meta["calib"].scaled(w, h)
    bgs = coarse.meta.get("bgs")
    if not bgs:
        return None
    stab = coarse.meta.get("stab")
    if stab is not None:
        bgs = (coarse.meta.get("own_bgs") or {}).get(stab.stretch(t_hit + src.offset_s), bgs)
    c = np.array([b[0] for b in bgs])
    bg = cv2.resize(bgs[int(np.argmin(np.abs(c - (t_hit + src.offset_s))))][1], (w, h), interpolation=cv2.INTER_CUBIC)
    i0 = int(np.argmin(np.abs(coarse.t - (t_hit - window))))
    cal_c = coarse.meta["calib"]
    start = np.full((2, 2), np.nan)
    for s_ in range(2):
        ok = np.isfinite(coarse.uv[:, s_]).all(1) & (np.abs(coarse.t - coarse.t[i0]) < 0.3)
        if ok.any():
            j = np.nonzero(ok)[0][np.argmin(np.abs(coarse.t[ok] - coarse.t[i0]))]
            start[s_] = backproject(cal_c.theta, coarse.uv[j, s_][None], z, cal_c.cx, cal_c.cy)[0, :2]
    if start_fallback is not None:        # a robot this camera had lost there: start where the anchor saw it,
        fb = np.asarray(start_fallback, float)        # unless that is where this camera has the other robot
        for s_ in range(2):
            o = start[1 - s_]
            if not np.isfinite(start[s_]).all() and np.isfinite(fb[s_]).all() and not (
                    np.isfinite(o).all() and np.linalg.norm(fb[s_] - o) < 2 * ROBOT_RADIUS_M[weight_class]):
                start[s_] = fb[s_]
    if not np.isfinite(start).all():
        return None
    tr = RobotTracker(cal_f, bg, start, ROBOT_AREA_M2[weight_class], centroid_z=z, blur_sigma=1.5 / scale)
    tr.max_area_m2 = coarse.meta.get("max_area_m2", tr.max_area_m2)
    frames = ((t - src.offset_s, stab.warp(t, f) if stab is not None else f)
              for t, f in iter_frames(url, t_hit - window + src.offset_s, t_hit + window + src.offset_s, scale=scale,
                                      keep=True))
    grab = ContactGrab(tr) if grab else None       # the contact resolver's view of the window (--contact)
    res = run_tracker(frames, tr, src.recording.camera, on_frame=grab)
    reidentify(res, ref_window=(res.t[0], res.t[0] + 0.15)) if len(res.t) > 10 else None
    follow_coarse(res, coarse, cal_f, cal_c, z, 2 * ROBOT_RADIUS_M[weight_class], anchor)
    _, Pf, _ = floor_track(res, cal_f, z)
    off = off_track(res.t, Pf, ~res.merged & ~res.missing & np.isfinite(Pf).all(2),
                    [floor_track(coarse, cal_c, z)] + ([anchor] if anchor is not None else []))
    views = []
    for s_ in range(2):
        g = ~res.missing[:, s_] & ~res.merged[:, s_] & np.isfinite(res.uv[:, s_]).all(1) & steady(coarse, res.t) & ~off[:, s_]
        views.append(ViewTrack(src.recording.camera, cal_f, res.t, res.uv[:, s_], g, sync_sd_s=src.sync_sd_s,
                               px_sd=1.0, theta=res.theta[:, s_], area=res.area[:, s_]))
    return views, grab.window(cal_f, src.recording.camera, res) if grab else None


def sync_windows(fine_res: dict, anchor: str, z: float, min_hits: int = 3, lag_from=None) -> list[str]:
    """Put every camera's 4K hit windows on the anchor's windows' clock. The whole-fight sync is measured on
    the 720p proxies, and the 4K originals are a frame or so off it (crosscal.window_lag): over about 95
    fights the ceiling's windows ran 6 ms median, 32 and 27 ms at p10 and p90, from the overhead's. Each hit
    gives a lag; one hit's alone scatters, so the camera is moved by the median over the fight (camera pairs
    on those fights: within 2.15 sd 0.65 to 0.67, p90 gap 4.0 to 3.8 m/s; per-hit lags did worse).
    The contact-resolver frames are left where they are: contact.py pairs the cameras' frames by time, and a
    one-frame change in that pairing moved its first touch and parting by up to 0.25 s on Larg v Supernova
    (8 of 24 robot-hits changed, as many worse as better against the gold track). Moving them waits for a
    resolver that does not depend on which frames pair up. fine_res: {camera: {hit time: (views, contact
    window)}}. lag_from: the hit times whose windows may set the lag (default all)."""
    from .crosscal import window_lag

    def floor(views):
        P = np.stack([backproject(v.calib.theta, v.uv, z, v.calib.cx, v.calib.cy)[:, :2] for v in views], 1)
        return views[0].t, P, np.stack([v.good for v in views], 1)

    ok = lambda fv: isinstance(fv, tuple) and fv[0] is not None
    ref = {t: fv for t, fv in fine_res.get(anchor, {}).items() if ok(fv)}
    notes = []
    for cam, wins in fine_res.items():
        if cam == anchor or not ref:
            continue
        lags = [r[0] for t, fv in wins.items() if ok(fv) and t in ref and (lag_from is None or t in lag_from)
                for r in [window_lag(*floor(ref[t][0]), *floor(fv[0]))] if r is not None]
        if len(lags) < min_hits:
            notes.append(f"{cam}: 4K window clock not checked against {anchor}'s ({len(lags)} hits show it)")
            continue
        lag = float(np.median(lags))
        for fv in wins.values():
            if ok(fv):
                for v in fv[0]:
                    v.t = v.t + lag
        notes.append(f"{cam}: 4K windows run {-1000 * lag:+.0f} ms against {anchor}'s (median of {len(lags)} hits, "
                     f"spread {1000 * 1.4826 * float(np.median(np.abs(np.subtract(lags, lag)))):.0f} ms); moved onto its clock")
    return notes


KEEP_S = 0.25         # s kept before each contact and after it: the hit fit's before and after segments
FLIGHT_SURE_M = 0.15  # a flight arc this high, seen by two low cameras, counts as a throw without the lift detector


class ContactGrab:
    """What the contact resolver needs from one camera's hit window, kept small enough to send back from
    the camera's process: the foreground around the two robots in each frame where they touch or nearly
    do, and each robot's colours from frames where they are well apart (which tell their pixels apart
    inside a shared blob). Kept at half the window's resolution."""

    def __init__(self, tracker: RobotTracker, ds: int = 2):
        self.tr, self.ds = tracker, ds
        self.clean: list = []
        self.rows: list = []
        self.trail: list = []          # the last KEEP_S of frames before the robots close in
        self.last_close = -np.inf      # when the robots last touched or nearly did
        self.last = np.full((2, 2), np.nan)
        self.shape = (0, 0)

    def __call__(self, t: float, o: dict, frame: np.ndarray) -> None:
        from .track import PixelLab, lab_hist
        self.shape = frame.shape[:2]
        uv = np.where(o["missing"][:, None], np.nan, o["uv"])
        seen = np.isfinite(uv).all(1)
        self.last[seen] = uv[seen]
        if not np.isfinite(self.last).all():
            return
        r = max(self.tr._radius_px(self.last[s], s) for s in range(2))
        sep = float(np.linalg.norm(self.last[0] - self.last[1]))
        fg = o["fg"]
        close = sep < 3.0 * r or o["merged"].any()
        if seen.all() and not close:
            lab = PixelLab(frame)
            pix = [_disc_pixels(fg, uv[s], 0.9 * r) for s in range(2)]
            if min(len(p) for p in pix) > 20:
                self.clean.append((t, uv.copy(), [lab_hist(lab, p) for p in pix]))
        H, W = fg.shape
        m = 3.0 * r            # a robot length past both robots, so a lost or fast one stays inside
        x0, y0 = (max(0, int(self.last[:, k].min() - m)) for k in (0, 1))
        x1, y1 = min(W, int(self.last[:, 0].max() + m) + 1), min(H, int(self.last[:, 1].max() + m) + 1)
        x0, y0 = x0 // self.ds * self.ds, y0 // self.ds * self.ds
        if x1 - x0 < 2 * self.ds or y1 - y0 < 2 * self.ds:
            return
        row = (t, x0, y0, fg[y0:y1, x0:x1].copy(), cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2LAB))
        if close:
            # the approach too, so the hit's before-contact velocity comes from the same positions as the after
            self.rows += self.trail + [row]
            self.trail = []
            self.last_close = t
        elif t <= self.last_close + KEEP_S:
            # and the parting: a hit throws the robots apart within a few frames, and the resolver needs
            # their positions after the touch as much as before it
            self.rows.append(row)
        else:
            self.trail = [x for x in self.trail if x[0] > t - KEEP_S] + [row]

    def window(self, calib: Calibration, camera: str, res: TrackResult) -> dict | None:
        """The frames kept, with a colour log-likelihood ratio map (robot 0 over robot 1) per frame when
        both robots' colours were seen apart. The colours go to the slots the window's tracks end up in
        (the whole-window relabelling may have swapped the tracker's)."""
        if not self.rows:
            return None
        h, n = [np.zeros(512), np.zeros(512)], 0
        for t, uv, hs in self.clean:
            i = int(np.argmin(np.abs(res.t - t)))
            sw = np.allclose(res.uv[i, 0], uv[1]) and np.allclose(res.uv[i, 1], uv[0])
            h[0] += hs[1 if sw else 0]
            h[1] += hs[0 if sw else 1]
            n += 1
        known = n >= 3
        h = [x / max(n, 1) for x in h]
        H, W = self.shape
        out = dict(camera=camera, calib=calib.scaled(W // self.ds, H // self.ds), t=[], masks=[], offsets=[],
                   llr=[] if known else None)
        for t, x0, y0, m, lab in self.rows:
            w, hh = m.shape[1] // self.ds, m.shape[0] // self.ds
            out["t"].append(t)
            out["masks"].append(cv2.resize(m.astype(np.uint8), (w, hh), interpolation=cv2.INTER_AREA) > 0)
            out["offsets"].append((x0 // self.ds, y0 // self.ds))
            if known:
                v = lab.astype(int) * 8 // 256
                idx = (v[..., 0] * 8 + v[..., 1]) * 8 + v[..., 2]
                llr = (np.log(h[0][idx]) - np.log(h[1][idx])).astype(np.float32)
                out["llr"].append(cv2.resize(llr, (w, hh), interpolation=cv2.INTER_AREA).astype(np.float16))
        out["t"] = np.array(out["t"])
        return out


def _contact_prep(views, wins: list[dict], swaps, out: "FightResult", wc: int, z: float):
    """What contact.resolve_contact needs for one hit: every camera's window (its colour evidence turned
    round or dropped where the cross-camera check swapped that camera's labels) and both robots' starting
    places and sizes. Returns (windows, priors, reference view, its whole-fight track), or the reason it
    cannot start."""
    from .contact import RobotPrior, ViewWindow
    flips = {}
    for cam, seg in swaps:                 # a camera whose labels the cross-camera check swapped
        flips.setdefault(cam, set()).add(seg)
    vws = []
    for w in wins:
        f = flips.get(w["camera"], set())
        llr = w["llr"]
        if llr is not None and f:
            # swapped on both sides of the contact: its colours count the other way; on one side only, they
            # cannot be trusted
            llr = [-x for x in llr] if {0, 2} <= f else None
        vws.append(ViewWindow(w["calib"], np.asarray(w["t"]), w["masks"], w["offsets"], llr))
    ref = next((v for v in views[0] if v.camera == out.anchor), views[0][0])
    i_ref = [v.camera for v in views[0]].index(ref.camera)
    tr_ref = out.tracks.get(ref.camera)
    t_first = min(float(np.min(w["t"])) for w in wins)
    # where both robots were last seen apart before the windows start, or else the time nearest that
    # inside them (small cages: the robots are near each other for the whole window). The resolver starts
    # from one time, so both robots' places come from the same frame where they can
    both = views[0][i_ref].good & views[1][i_ref].good
    priors = []
    for s in range(2):
        v = views[s][i_ref]
        g = both if both.any() else v.good
        if not g.any():
            return f"{ref.camera} has no clean frame of robot {s} near the contact"
        before = np.flatnonzero(g & (v.t < t_first))
        j = before[-1] if before.size else int(np.flatnonzero(g)[np.argmin(np.abs(v.t[g] - t_first))])
        xy0 = backproject(v.calib.theta, v.uv[j][None], z, v.calib.cx, v.calib.cy)[0, :2]
        L, W = ROBOT_SIZE_M[wc][:2]
        if tr_ref is not None:
            fp = tr_ref.footprint[:, s][~tr_ref.missing[:, s] & ~tr_ref.merged[:, s]]
            fp = fp[np.isfinite(fp).all(1)]
            if len(fp) >= 30:
                L, W = np.median(fp, 0)
        h = out.heights[s] if out.heights is not None and np.isfinite(out.heights[s]) else 2 * z   # no low camera calibrated or recording
        priors.append(RobotPrior(float(L), float(W), float(h), xy0=xy0, t0=float(v.t[j])))
    return vws, tuple(priors), ref, tr_ref


def through_contact(views, wins: list[dict], swaps, gap: tuple[float, float], out: "FightResult", wc: int,
                    z: float, R: dict | None = None) -> tuple[float, float, float] | None:
    """Both robots' floor positions through the contact, from every camera's hit window at once
    (contact.py), added to the hit as one more view per robot. With them the impact is where the robots'
    boxes first touch, and the after-hit segment starts where the boxes are apart again: robots often stay
    touching 0.1 to 0.25 s with the weapon exchange inside (Larg v Supernova: 7 of 11 contacts), and frames
    still in contact are not the hit's result. A contact too long for one impact is a shove after the hit,
    whose result shows from first touch on: there the after-hit segment starts at first touch. Returns
    (last apart before the touch, where the after-hit segment starts, first touch), or None to keep the
    old gap. R: the resolver's answer when it was already worked out (in another process)."""
    from .contact import resolve_contact

    def why(reason: str) -> None:            # the hit keeps its old gap; the note says what stopped this
        out.notes.append(f"contact {gap[0]:.2f}-{gap[1]:.2f} s not measured through: {reason}")

    prep = _contact_prep(views, wins, swaps, out, wc, z)
    if isinstance(prep, str):
        return why(prep)
    vws, priors, ref, tr_ref = prep
    if R is None:
        R = resolve_contact(vws, priors)
    t = np.asarray(R["t"])
    if len(t) < 4:
        return why(f"only {len(t)} times resolved")
    both = np.flatnonzero(np.asarray(R["robots"][0]["ok"]) & np.asarray(R["robots"][1]["ok"]))
    if both.size:          # the resolver names the robots by colour: keep the slots' naming
        P = [np.asarray(R["robots"][s]["xy"][both[0]]) for s in range(2)]
        if sum(np.linalg.norm(P[1 - s] - priors[s].xy0) for s in range(2)) < sum(
                np.linalg.norm(P[s] - priors[s].xy0) for s in range(2)):
            R["robots"], R["sizes"] = R["robots"][::-1], np.asarray(R["sizes"])[::-1]
    for s in range(2):
        r = R["robots"][s]
        xy, ok = np.asarray(r["xy"]), np.asarray(r["ok"]) & np.isfinite(np.asarray(r["xy"])).all(1)
        uv = ref.calib.to_image(np.c_[xy, np.full(len(xy), z)])
        # one camera alone states its errors about 1.3 times too small (contact.py's own tests)
        one = np.asarray(R["n_views"]) <= 1
        sd = np.sqrt(np.trace(np.asarray(r["xy_cov"]), axis1=1, axis2=2) / 2 + 0.002 ** 2) * np.where(one, 1.3, 1.0)
        mpp = _metres_per_px(ref.calib, uv, z)
        views[s].append(ViewTrack("contact", ref.calib, t, uv, ok, sync_sd_s=0.004, readout_max_s=0.0,
                                  px_sd=sd / mpp, theta=np.asarray(r["yaw"])))
    if tr_ref is not None:      # the resolver's colour naming can still swap partway: follow the anchor's track
        a, b = views[0][-1], views[1][-1]
        X = np.stack([np.asarray(R["robots"][q]["xy"], float) for q in range(2)], 1)
        flip = label_flips(t, X, np.stack([a.good, b.good], 1), [floor_track(tr_ref, tr_ref.meta["calib"], z)],
                           2 * ROBOT_RADIUS_M[wc])
        for f in ("uv", "good", "theta", "px_sd"):
            x, y = np.array(getattr(a, f)), np.array(getattr(b, f))     # copies: R keeps the resolver's naming
            x[flip], y[flip] = y[flip], x[flip]
            setattr(a, f, x), setattr(b, f, y)
    # kept, in slot order, whether or not a touch is found below: what the touch rule can be checked on later
    flip = flip if tr_ref is not None else np.zeros(len(t), bool)
    sw = lambda x: np.where(flip.reshape((-1,) + (1,) * (x.ndim - 1)), x[:, ::-1], x)
    getattr(out, "contacts", []).append(dict(gap=np.asarray(gap, float), t=t, sizes=np.asarray(R["sizes"], float),
                             xy=sw(np.stack([np.asarray(R["robots"][q]["xy"], float) for q in range(2)], 1)),
                             yaw=sw(np.stack([np.asarray(R["robots"][q]["yaw"], float) for q in range(2)], 1)),
                             ok=sw(np.stack([np.asarray(R["robots"][q]["ok"], bool) for q in range(2)], 1))))
    # the impact: the first time the two boxes touch after a time they were apart
    sizes = np.asarray(R["sizes"])
    ok = np.asarray(R["robots"][0]["ok"]) & np.asarray(R["robots"][1]["ok"])
    sep = np.array([_box_gap(R["robots"][0]["xy"][k], R["robots"][0]["yaw"][k], sizes[0],
                             R["robots"][1]["xy"][k], R["robots"][1]["yaw"][k], sizes[1]) if ok[k] else np.nan
                    for k in range(len(t))])
    touch = np.flatnonzero(ok & (sep < 0.02))
    if not touch.size:
        X = [np.asarray(R["robots"][q]["xy"]) for q in range(2)]
        stacked = np.linalg.norm(X[0] - X[1], axis=1) < 0.45 * (min(sizes[0][:2]) + min(sizes[1][:2]))
        closest = f"boxes {100 * np.nanmin(sep):.0f} cm apart at closest; " if ok.any() else ""
        return why(f"never resolved touching ({closest}both robots sure in {int(ok.sum())} of {len(t)} times; one on "
                   f"top of the other, which boxes on the floor cannot describe, in {int(np.nansum(stacked))})")
    k = touch[0]
    apart = np.flatnonzero(ok[:k] & (sep[:k] >= 0.02))
    lo = float(t[apart[-1]]) if apart.size else gap[0]
    if lo > float(t[k]) or (t[ok & (t > t[k])] <= t[k] + 0.1).all():
        return why("no sure positions more than 0.1 s after first touch")
    # closer than about a third of a robot length the two blobs start to run together at the resolver's
    # scale and the robots read a centimetre or two off (the striker slows down that never happened):
    # those last frames of the approach are left out of the before-contact fit
    near = (t < t[k]) & (sep < 0.3 * float(np.mean(sizes[:, 0])))
    for s in range(2):
        views[s][-1].good[near] = False
    return (lo, after_contact(t, sep, ok, float(t[k]), lo, float(gap[1])), float(t[k]))


def after_contact(t: np.ndarray, sep: np.ndarray, ok: np.ndarray, t_touch: float, lo: float, t_end: float,
                  max_contact_s: float = 0.35) -> float:
    """Where a hit's after-hit segment starts, given the box gap sep (m) at the resolver's times t: the
    first sure time after the touch with the boxes apart again, or the tracker's own contact end t_end when
    the resolver never sees them part. A contact longer than max_contact_s (fit_hit's limit for one
    impact) is a shove after the hit, whose result shows from first touch on: the segment starts there."""
    part = np.flatnonzero(ok & (t > t_touch) & (sep >= 0.02))
    hi = float(t[part[0]]) if part.size else max(t_end, t_touch)
    return t_touch if hi - lo > max_contact_s else hi


def impact_window(gap: tuple[float, float], touch: tuple[float, float, float] | None) -> tuple[float, float]:
    """Where the impact can be: up to first touch when the contact was resolved, not up to where the
    after-hit segment starts. The audio offset is set from clicks inside these windows, so a window
    stretched to when the robots part loosens it and moves every hit's click."""
    return (gap[0], touch[2]) if touch else gap


def touch_time(gap: tuple[float, float], touch: tuple[float, float, float]) -> tuple[float, float]:
    """The impact time through_contact found, as the (mean, sd) fit_hit draws it from: evenly between the
    last frame the boxes were apart and the first they touched."""
    a, b = impact_window(gap, touch)
    return 0.5 * (a + b), max(b - a, 1e-3) / np.sqrt(12)


def _box_gap(p0, yaw0, s0, p1, yaw1, s1) -> float:
    """Distance between two robots' floor footprints (oriented rectangles), negative when they overlap."""
    def corners(p, yaw, sz):
        c, s_ = np.cos(yaw), np.sin(yaw)
        x, y = np.array([1, 1, -1, -1]) * sz[0] / 2, np.array([1, -1, -1, 1]) * sz[1] / 2
        return np.c_[p[0] + c * x - s_ * y, p[1] + s_ * x + c * y].astype(np.float32)
    A, B = corners(p0, yaw0, s0), corners(p1, yaw1, s1)
    def edge_pts(P):
        return np.concatenate([P[i] + np.linspace(0, 1, 12)[:, None] * (P[(i + 1) % 4] - P[i]) for i in range(4)])
    d = [cv2.pointPolygonTest(B, (float(x), float(y)), True) for x, y in edge_pts(A)] + \
        [cv2.pointPolygonTest(A, (float(x), float(y)), True) for x, y in edge_pts(B)]
    return float(-max(d))      # pointPolygonTest is positive inside: any point inside means overlap


def _disc_pixels(mask: np.ndarray, c: np.ndarray, r: float) -> np.ndarray:
    """(x, y) of the set pixels of mask within r of c."""
    H, W = mask.shape
    x0, x1 = max(0, int(c[0] - r)), min(W, int(c[0] + r) + 1)
    y0, y1 = max(0, int(c[1] - r)), min(H, int(c[1] + r) + 1)
    yy, xx = np.nonzero(mask[y0:y1, x0:x1])
    xx, yy = xx + x0, yy + y0
    near = (xx - c[0]) ** 2 + (yy - c[1]) ** 2 <= r * r
    return np.c_[xx[near], yy[near]].astype(float)


FRONT_SURE = 0.65         # share of driving (or attacking) one way along the axis that makes that end the front


def forward_heading(tr: TrackResult, z: float, min_speed: float = 0.8, span_s: float = 0.1) -> list[dict]:
    """Turn each robot's heading from its look template's arbitrary zero to the robot's front, in place.

    A robot drives along its heading, so the direction it travels at speed fixes the axis to within a half
    turn, and the end it mostly drives (at the other robot) with is its front. The axis is the peak of the
    travel-minus-heading angle over the fight, not its mean: a robot knocked sideways, sliding or crabbing on
    a damaged drive spreads that angle widely (Larg v Supernova: the mean put Larg's front 14 degrees off,
    the peak 5, against 139 hand-labelled frames). The half second after a jump in velocity (a hit) is left
    out. One turn per look template holds for the whole fight: against the labels, both robots' template
    offsets held within a few degrees through Larg's four flips (a left-right symmetric robot looks the same
    upside down) and Supernova's 40 s upside down; a robot whose underside looks different gets a second
    template (headings(looks=2)) and that its own turn. Without a clear peak (chance would give one as high
    in under 1% of fights) or a clear front, the heading stays relative: turns and spin rates only, no front.
    Sets tr.meta["heading_front_rad"] (F, 2): the turn applied, nan where the front is unknown."""
    F = len(tr.t)
    turn_f = np.full((F, 2), np.nan)
    tr.meta["heading_front_rad"] = turn_f
    out = [dict(ok=False, n=0) for _ in range(2)]
    if tr.theta is None or F < 10:
        return out
    xy = floor_xy(tr, tr.meta["calib"], z)
    t = tr.t
    dt = float(np.median(np.diff(t)))
    clean = ~tr.missing & ~tr.merged & np.isfinite(xy).all(2)
    k = max(1, int(round(span_s / dt)))
    i = np.arange(k, F - k)
    a, b = i - k, i + k
    grid = np.radians(np.arange(0.0, 180.0, 1.0))
    for s in range(2):
        v = np.full((F, 2), np.nan)
        v[i] = (xy[b, s] - xy[a, s]) / (t[b] - t[a])[:, None]
        sp = np.linalg.norm(v, axis=1)
        jump = np.zeros(F, bool)                    # a velocity change no drive makes in 0.2 s: a hit, a knock
        dv = np.linalg.norm(v[2 * k:] - v[:-2 * k], axis=1)
        jump[k:F - k][np.nan_to_num(dv) > 2.5] = True
        slide = np.zeros(F, bool)
        for j in np.flatnonzero(jump):
            slide[j:j + int(0.6 / dt)] = True
        chord = sp[i] * (t[b] - t[a])
        straight = np.linalg.norm(xy[i, s] - 0.5 * (xy[a, s] + xy[b, s]), axis=1) < 0.25 * chord + 0.02
        use = (clean[a, s] & clean[b, s] & clean[i, s] & np.isfinite(tr.theta[i, s]) & (t[b] - t[a] < 3 * k * dt)
               & (sp[i] > min_speed) & straight & ~slide[i])
        # each look template (top, underside) has its own zero, so each gets its own turn to the front
        lk = tr.look[:, s] if tr.look is not None else np.zeros(F, int)
        per = []
        for look in (0, 1):
            r = dict(ok=False, n=0)
            per.append(r)
            idx = i[use & (lk[i] == look)]
            n = r["n"] = len(idx)
            if n < 30:
                continue
            d = np.arctan2(v[idx, 1], v[idx, 0]) - tr.theta[idx, s]
            dens = np.exp(8.0 * np.cos(2 * (d[:, None] - grid[None]))).sum(0)
            phi, peak = float(grid[int(np.argmax(dens))]), float(dens.max() / dens.mean())
            r["peak"] = peak
            if peak < 1 + 7 / np.sqrt(n):              # no clearer than chance: the axis is not known
                continue
            o = xy[idx, 1 - s] - xy[idx, s]
            dist = np.linalg.norm(o, axis=1)
            attack = np.isfinite(dist) & (dist < 1.5) & ((v[idx] * o).sum(1) > 0.7 * sp[idx] * dist)
            basis = attack if attack.sum() >= 10 else np.ones(n, bool)
            frac = float((np.cos(d[basis] - phi) > 0).mean())
            r.update(front=max(frac, 1 - frac), front_from="driving at the other robot" if attack.sum() >= 10 else "driving")
            if max(frac, 1 - frac) < FRONT_SURE:        # drove both ways about equally: the axis, not the front
                continue
            turn = phi + (0.0 if frac >= 0.5 else np.pi)
            turn_f[lk == look, s] = turn
            tr.theta[lk == look, s] += turn
            r.update(ok=True, turn_deg=float(np.degrees(turn) % 360))
        # a look left on its own zero cannot be mixed with the other: its headings are dropped, unless
        # neither look found its front, when the look seen more stays relative
        keep = [r["ok"] for r in per] if any(r["ok"] for r in per) else \
            [look == int(np.argmax(np.bincount(np.maximum(lk, 0), minlength=2))) for look in (0, 1)]
        for look in (0, 1):
            if not keep[look]:
                tr.theta[lk == look, s] = np.nan
        out[s] = dict(max(per, key=lambda r: (r["ok"], r["n"])), looks=sum(r["ok"] for r in per))
    return out


def floor_xy(res: TrackResult, cal: Calibration, z: float) -> np.ndarray:
    out = np.full(res.uv.shape, np.nan)
    for s in range(2):
        ok = np.isfinite(res.uv[:, s]).all(1)
        if ok.any():
            out[ok, s] = backproject(cal.theta, res.uv[ok, s], z, cal.cx, cal.cy)[:, :2]
    return out


def _rays(cal: Calibration, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from .camera import undistort_normalized
    xu, yu = undistort_normalized(cal.theta, uv, cal.cx, cal.cy)
    d = np.stack([xu, yu, np.ones_like(xu)], 1) @ rodrigues(cal.theta[3:6])
    return cal.center, d / np.linalg.norm(d, axis=1, keepdims=True)


def triangulate(A: TrackResult, B: TrackResult, s: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Robot s seen cleanly by two cameras on one clock: (times, 3D centroid where the two rays pass
    closest, how far apart the rays pass). A robot in the air is off the floor plane that a single camera
    has to assume; two cameras find its height."""
    j = np.clip(np.searchsorted(B.t, A.t), 1, len(B.t) - 1)
    j = np.where(np.abs(B.t[j - 1] - A.t) < np.abs(B.t[j] - A.t), j - 1, j)
    clean = lambda T, i: ~T.missing[i, s] & ~T.merged[i, s] & np.isfinite(T.uv[i, s]).all(1)
    ok = clean(A, slice(None)) & clean(B, j) & (np.abs(B.t[j] - A.t) < 0.6 / 60)
    if not ok.any():
        return np.zeros(0), np.zeros((0, 3)), np.zeros(0)
    C1, d1 = _rays(A.meta["calib"], A.uv[ok, s])
    C2, d2 = _rays(B.meta["calib"], B.uv[j[ok], s])
    w0 = C1 - C2
    b, dd, e = (d1 * d2).sum(1), (d1 * w0).sum(1), (d2 * w0).sum(1)
    den = np.maximum(1.0 - b * b, 1e-9)
    P1 = C1 + ((b * e - dd) / den)[:, None] * d1
    P2 = C2 + ((e - b * dd) / den)[:, None] * d2
    return A.t[ok], 0.5 * (P1 + P2), np.linalg.norm(P1 - P2, axis=1)


def high_lifts(out: "FightResult", min_rise_m: float = 0.10, max_miss_m: float = 0.05) -> list[tuple]:
    """Lifts seen by the anchor and another high camera together: each robot's centroid rises more than
    min_rise_m above where it usually rides while the two cameras' rays still meet (pass within
    max_miss_m). Same form as witness.launches: (t_start, t_end, slot, peak rise, cameras)."""
    if out.anchor not in out.tracks:
        return []
    A, res = out.tracks[out.anchor], []
    for cam, B in out.tracks.items():
        # a camera whose clock could not be matched to the anchor's sees the robot somewhere else at the
        # same clock time, and the two rays can then meet off the floor: no lift from it
        if cam == out.anchor or len(B.t) < 2 or "video_lag_s" not in B.meta:
            continue
        for s_ in range(2):
            t, X, miss = triangulate(A, B, s_)
            if len(t) < 30:
                continue
            rise = X[:, 2] - np.median(X[:, 2])
            idx = np.nonzero((rise > min_rise_m) & (miss < max_miss_m))[0]
            for g in np.split(idx, np.nonzero(np.diff(t[idx]) > 0.1)[0] + 1) if len(idx) else []:
                if len(g) >= 3:
                    res.append((float(t[g[0]]), float(t[g[-1]]), s_, float(rise[g].max()), [out.anchor, cam]))
    return res


def start_positions(floor_m: tuple[float, float], weight_class: int) -> np.ndarray:
    """Slot 0 starts in the red corner (c0), slot 1 in the blue corner (c2), about one robot length in."""
    L, W = floor_m
    inset = 2.2 * ROBOT_RADIUS_M[weight_class]
    return np.array([[-L / 2 + inset, -W / 2 + inset], [L / 2 - inset, W / 2 - inset]])


# ---------------------------------------------------------------- parallel work (one process per camera)

def pool_size(n_jobs: int) -> int:
    """Processes to use: one per camera, leaving a core free. ROBORCV_WORKERS overrides (1 = serial)."""
    env = os.environ.get("ROBORCV_WORKERS")
    if env:
        return max(1, min(n_jobs, int(env)))
    return max(1, min(n_jobs, (os.cpu_count() or 2) - 1, 6))


def _child_init() -> None:
    cv2.setNumThreads(2)            # the camera processes already run side by side
    os.environ["ROBORCV_THREADS"] = "2"


def _call(fn, args: tuple):
    """fn(*args); a failure names the file, line and function where it happened (the fight log keeps
    only the message, and the camera runs in another process)."""
    try:
        return fn(*args)
    except Exception as e:  # noqa: BLE001
        import traceback
        tb = traceback.extract_tb(e.__traceback__)[-1]
        raise RuntimeError(f"{type(e).__name__}: {e} [{Path(tb.filename).name}:{tb.lineno} in {tb.name}]") from None


def run_parallel(fn, arglist: list[tuple]) -> list:
    """fn(*args) for every args tuple, in separate processes when that helps. Results come back in
    order; an exception in one job is returned in its place so one bad camera cannot sink the fight."""
    def safe(a):
        try:
            return _call(fn, a)
        except Exception as e:  # noqa: BLE001
            return e
    n = pool_size(len(arglist))
    if n <= 1:
        return [safe(a) for a in arglist]
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(n, mp_context=mp.get_context("spawn"), initializer=_child_init) as ex:
        futs = [ex.submit(_call, fn, a) for a in arglist]
        out = []
        for f in futs:
            try:
                out.append(f.result())
            except Exception as e:  # noqa: BLE001
                out.append(e)
        return out


LEARN_N = 30           # reference colour frames per robot the live tracker needs (RobotTracker._llr_ready)
P_NAMES = 0.05         # above this chance that the robots' names are swapped, a hit stays out of per-robot pools


def identity_risk(ref: TrackResult, t: float, span: float = 1.0) -> float:
    """The chance that the robots' names are the wrong way round around time t: the largest, over the
    anchor's clean stretches within span of t, of the whole-fight colour check's posterior that its
    labelling of that stretch is wrong. nan where colour could not check the names."""
    dec = (ref.meta.get("identity") or {}).get("decisions") or []
    p = [d["p_wrong"] for d in dec if "p_wrong" in d and d["t0"] <= t + span and d["t1"] >= t - span]
    return max(p) if p else float("nan")


def _track_job(src: "CameraSource", wc: int, t0: float, t1: float, start_xy: np.ndarray, scale: float):
    tr = track_camera(src, wc, t0, t1, start_xy, scale)
    return tr, reidentify(tr)


def _witness_prep(src: "CameraSource", wc: int, t0: float, t1: float, scale: float) -> dict:
    """The part of a low camera's work that needs no high camera: its calibration at the working size,
    stabiliser, backgrounds and the share of its floor changing in each frame (for its clock). Runs
    beside the high cameras' tracking."""
    info = video_info(src.path)
    w, h = int(round(info.width * scale)), int(round(info.height * scale))
    cal = src.calib.scaled(w, h) if (src.calib.width, src.calib.height) != (w, h) else src.calib
    f0, f1 = max(0.0, t0 + src.offset_s), t1 + src.offset_s
    samples = keyframe_samples(src.path, f0, f1, scale)
    if all(float(f.std()) <= 4.0 for _, f in samples):
        raise RuntimeError(NO_PICTURE)
    stab, stab_notes = stabilize(samples, cal, video=(src.path, scale))
    unseen = None
    if stab is not None:
        cal = stab.cal
        samples, unseen = stab.turn(samples)
    bgs = block_backgrounds(src.path, f0, f1, scale, samples=samples, exclude=unseen)
    cal, _ = check_bump(cal, bgs)
    floor = cal.floor_mask(h, w, -0.10)
    warp = (lambda t, f: stab.warp(t, f)) if stab is not None else (lambda t, f: f)
    tm, mo, prev, kept = [], [], None, []
    # the one decode of this camera: the witness pass later reads the kept foregrounds, not the video
    for tf, fg, gain, fr in foregrounds(((tf, warp(tf, fr)) for tf, fr in iter_frames(src.path, f0, f1, scale=scale)),
                                        cal, bgs):
        g = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        mo.append(float((cv2.absdiff(g, prev)[floor] > 12).mean()) if prev is not None else np.nan)
        tm.append(tf - src.offset_s)
        prev = g
        kept.append(keep_foreground(tf, fg, gain, fr))
    return dict(cal=cal, stab=stab, stab_notes=stab_notes, bgs=bgs, f0=f0, f1=f1, t=np.array(tm), motion=np.array(mo),
                kept=kept)


def _stage1_job(kind: str, args: tuple):
    """High cameras track and low cameras prepare in one pool, so the low cameras' first pass uses the
    processes the high cameras leave idle."""
    return _track_job(*args) if kind == "track" else _witness_prep(*args)


def _witness_job(src: "CameraSource", prep: dict, wc: int, scale: float, anchor_t: np.ndarray,
                 anchor_motion: np.ndarray, fused: tuple, robot_h: float):
    """One low camera as a witness (witness.py), in its own process: put it on the anchor's clock from
    the floor motion both cameras see, then measure both robots in every frame."""
    from types import SimpleNamespace
    from .crosscal import video_lag
    from .witness import kept_foregrounds, scan_lag, watch
    cal, stab, bgs, f0, f1 = prep["cal"], prep["stab"], prep["bgs"], prep["f0"], prep["f1"]
    cam = src.recording.camera
    lag, _ = video_lag(SimpleNamespace(t=anchor_t, motion=anchor_motion),
                       SimpleNamespace(t=prep["t"], motion=prep["motion"]))
    note = f"video runs {lag:+.2f} s against the anchor"
    if not np.isfinite(lag):
        # the floor motion does not line up: try every lag on the keyframes and keep the one that finds
        # the robots where the high cameras put them
        samples = keyframe_samples(src.path, f0, f1, scale)
        if stab is not None:
            samples, _ = stab.turn(samples)
        lag, _ = scan_lag(samples, cal, bgs, fused, ROBOT_RADIUS_M[wc], robot_h, src.offset_s)
        note = (f"video runs {lag:+.2f} s against the anchor (from where the robots are found; the floor "
                f"motion does not line up)") if np.isfinite(lag) else             "video sync with the high cameras not measurable, clocks taken as given"
    wit = watch(kept_foregrounds(prep["kept"]), cal, bgs, fused,
                ROBOT_RADIUS_M[wc], robot_h, cam,
                lag if np.isfinite(lag) else 0.0, src.offset_s)
    wit.notes += [f"{cam}: {n}" for n in prep["stab_notes"]]
    wit.notes.append(f"{cam}: low camera, witness only; {note}; each robot measured in "
                     f"{wit.seen[:, 0].mean():.0%} / {wit.seen[:, 1].mean():.0%} of frames")
    return wit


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


def window_jobs(cams: list[str], times: list[float], n_proc: int) -> list[tuple[str, list[float]]]:
    """The 4K hit windows as (camera, hit times) jobs: each camera's hits dealt round to as many jobs as
    there are processes per camera, so every process is busy (one job per camera left most of them idle)."""
    k = max(1, min(len(times), n_proc // max(1, len(cams))))
    return [(cam, times[i::k]) for cam in cams for i in range(k)]


def _fine_job(src: "CameraSource", coarse: TrackResult, times: list[float], wc: int, window: float,
              grab: bool = False, starts: dict | None = None, anchor: tuple | None = None) -> dict:
    """All 4K hit windows of one camera, in one process (the container and background are reused)."""
    from .media import close_kept
    out = {}
    try:
        for t in times:
            try:
                out[t] = fine_views(src, src.recording.url_original, coarse, t, wc, window, grab=grab,
                                    start_fallback=(starts or {}).get(t), anchor=anchor)
            except Exception as e:  # noqa: BLE001
                out[t] = e
    finally:
        close_kept()
    return out


# ---------------------------------------------------------------- multi-camera consistency gate

ANCHOR_PREFERENCE = ("Ceiling-High", "Overhead-High", "Overhead")


def reference_track(out: "FightResult") -> TrackResult:
    """The track that drives hit detection and vision events: the anchor when there is one, else the
    camera with the most clean frames."""
    if out.anchor in out.tracks:
        return out.tracks[out.anchor]
    return max(out.tracks.values(), key=lambda r: (~r.missing & ~r.merged).sum())


def settle_labels(out: "FightResult") -> None:
    """Swap the robot labels of every camera over an anchor run where at least two cameras see the robots
    the other way round (or, with one robot seen, see the other robot there), and they outweigh the rest
    (the anchor's own vote counts twice: it followed identity frame by frame, the others vote from one
    look or one comparison)."""
    swapped = [(ta, tb) for (ta, tb, k), v in out.votes.items()
               if -np.asarray(v)[np.asarray(v) < 0].sum() >= 2
               and -np.asarray(v)[np.asarray(v) < 0].sum() > np.asarray(v)[np.asarray(v) > 0].sum()]
    if not swapped:
        return
    # a robot's own unbroken stretch is one identity: if part of it is the wrong way round, all of it is
    for _ in range(3):
        grown = [(ta, tb) for (ta, tb, k) in out.votes if k >= 0 and (ta, tb) not in swapped
                 and any(ta <= b and tb >= a for a, b in swapped)]
        if not grown:
            break
        swapped += grown
    # runs overlap (a robot's own stretch spans the other's comings and goings): every decided run says
    # the labels there are the wrong way round, so the swap covers their union, applied once
    for x in list(out.tracks.values()) + list(out.witnesses.values()):
        m = np.zeros(len(x.t), bool)
        for ta, tb in swapped:
            m |= (x.t >= ta - 1e-6) & (x.t <= tb + 1e-6)
        x.swap_slots(m) if hasattr(x, "swap_slots") else x.swap(m)
    out.notes.append(f"{len(swapped)} stretches relabelled in every camera because most cameras saw the robots "
                     f"the other way round")


def _misfit(tr: TrackResult) -> bool:
    """The per-fight check found that the event calibration does not fit this fight's cage edges."""
    return "does not fit" in str(tr.meta.get("bump", {}).get("fight", {}).get("reason", ""))


def pick_anchor(cams: list[str], calibs: dict, tracks: dict | None = None) -> str:
    """The reference camera for the multi-camera checks: among calibrations that were checked by eye
    (shipped in the repo) if there are any, one of the known high views (auto-calibrated low cameras can
    report a wrong height), the one that saw both robots apart most often; otherwise the highest camera."""
    pool = [c for c in cams if "checked" in calibs[c].notes] or cams
    if tracks is not None:            # nor one whose calibration does not fit this fight's cage edges
        pool = [c for c in pool if not _misfit(tracks[c])] or pool
    high = [c for c in pool if config.short_camera_name(c) in ANCHOR_PREFERENCE]
    if high:
        if tracks is None:
            return min(high, key=lambda c: ANCHOR_PREFERENCE.index(config.short_camera_name(c)))
        return max(high, key=lambda c: int((~tracks[c].missing.any(1) & ~tracks[c].merged.any(1)).sum()))
    return max(pool, key=lambda c: calibs[c].center[2])


def gate_cameras(out: "FightResult", z: float, max_px_640: float = 6.0, min_inlier_frac: float = 0.15) -> None:
    """Check the cameras against each other using the robots themselves. Each camera is put on the
    anchor's clock, then lined up with the anchor (crosscal.cross_check): its pose is refined, its robot
    labels follow the anchor's, and it is dropped if its geometry still disagrees. Each also votes on
    whether the anchor has the robots the right way round (settle_labels decides). confirm_detections
    then keeps only positions another camera confirms: wall rails, the house bot, debris and bad merge
    splits are seen by one camera at a time, so they fall out."""
    from .crosscal import cross_check, sync_offsets
    cams = list(out.tracks)
    anchor = pick_anchor(cams, {c: out.tracks[c].meta["calib"] for c in cams}, out.tracks)
    out.anchor = anchor
    A = out.tracks[anchor]
    # camera videos of one fight are offset by up to a second (neither audio nor file times show it):
    # put every camera on the anchor's clock first, from the floor motion both cameras see
    lags, sync_notes = sync_offsets(out.tracks, anchor, z=z)
    out.notes += sync_notes
    for c in cams:
        if c == anchor:
            continue
        lag = lags[c]
        if np.isfinite(lag):
            out.tracks[c].t = out.tracks[c].t - lag
            out.tracks[c].meta["video_lag_s"] = lag
            if abs(lag) > 0.02:
                out.notes.append(f"{c}: video runs {lag:+.2f} s against {anchor}; moved onto its clock")
        else:
            out.notes.append(f"{c}: video sync with {anchor} not measurable from floor motion; clocks taken as given")
    cal_a = A.meta["calib"]
    checks = {}
    for c in cams:
        if c == anchor:
            continue
        B = out.tracks[c]

        def passes(inf):
            return (inf.get("n", 0) >= 40 and inf.get("inlier_frac", 0) >= min_inlier_frac
                    and inf.get("median_px_640", np.inf) <= max_px_640)

        cal, info, outl, chk, swp, paired = cross_check(A, cal_a, B, B.meta["calib"], z)
        ok = passes(info)
        if not ok:
            from .camera import rotate_world
            for k in (1, 2, 3):          # corners named from the wrong corner?
                r = cross_check(A, cal_a, B, rotate_world(B.meta["calib"], k), z)
                if passes(r[1]):
                    cal, info, outl, chk, swp, paired = r
                    ok = True
                    out.notes.append(f"{c}: corner names were off by {k * 90} deg; corrected from the robot tracks")
                    break
        if not ok:
            why = info.get("reason") or (f"{info['inlier_frac']:.0%} of detections match the anchor, "
                                         f"median {info['median_px_640']:.1f} px")
            out.notes.append(f"{c}: DROPPED, disagrees with anchor {anchor} ({why})")
            out.dropped[c] = out.tracks.pop(c)
            continue
        B.meta["calib"] = cal
        checks[c] = (info, outl, chk, swp, paired)
    # the anchor can swap the robots too (after a contact): every other camera votes, per anchor
    # segment, whether the anchor has them the wrong way round; settle_labels decides (with the low
    # cameras' votes, when there are any)
    out.votes = {}
    for i0_, i1_, k_ in label_runs(A, min_len=3):
        seg = (float(A.t[i0_]), float(A.t[i1_ - 1]), k_)
        out.votes[seg] = [2]              # the anchor's own, as labelled: it tracked identity frame by frame
        if k_ >= 0:
            continue                      # one robot seen: only the low cameras' looks can check it
        for c, (info, outl, chk, swp, paired) in checks.items():
            B = out.tracks[c]
            w = (B.t >= seg[0] - 1e-6) & (B.t <= seg[1] + 1e-6) & paired & ~outl.any(1)
            if w.sum() >= 5:
                out.votes[seg].append(-1 if swp[w].mean() > 0.5 else 1)
    for c, (info, outl, chk, swp, paired) in checks.items():
        B = out.tracks[c]
        # labels: each of this camera's clean segments follows the anchor's labelling by majority
        nsw = 0
        for i0_, i1_ in contact_segments(B, min_len=3):
            votes = swp[i0_:i1_][paired[i0_:i1_] & ~outl[i0_:i1_].any(1)]
            if votes.size >= 3 and votes.mean() > 0.5:
                m = np.zeros(len(B.t), bool)
                m[i0_:i1_] = True
                B.swap_slots(m)
                outl[m] = outl[m][:, ::-1]
                chk[m] = chk[m][:, ::-1]
                nsw += 1
        out.notes.append(f"{c}: geometry matches {anchor} to {info['median_px_640']:.1f} px (median, 640 px wide); "
                         f"{nsw} segments relabelled to match it -> kept")


def confirm_detections(out: "FightResult", z: float, extra: dict | None = None) -> None:
    """Every camera, the anchor included, keeps only detections another camera confirms (plus short
    unchecked stretches between confirmed ones): no single camera is taken as truth. `extra` marks
    detections a low camera confirmed (it found the robot there)."""
    from .crosscal import CONFIRMED, DISPUTED, consensus, keep_mask
    st = consensus(out.tracks, {c: t.meta["calib"] for c, t in out.tracks.items()}, z) if len(out.tracks) >= 2 \
        else {c: np.zeros(t.missing.shape, np.int8) for c, t in out.tracks.items()}
    A = out.tracks.get(out.anchor)
    XA = floor_xy(A, A.meta["calib"], z) if A is not None else None
    for c, tr in out.tracks.items():
        if extra and c in extra:
            st[c][extra[c] & ~tr.missing] = CONFIRMED
        if XA is not None and c != out.anchor:
            # a robot this camera labels k where the anchor, with the two robots apart, has the other
            # one: its label is wrong there (the anchor's labels are settled), so it cannot count
            j = np.clip(np.searchsorted(A.t, tr.t), 0, len(A.t) - 1)
            X, Y = floor_xy(tr, tr.meta["calib"], z), XA[j]
            apart = np.linalg.norm(Y[:, 0] - Y[:, 1], axis=1) > 0.6
            for k in range(2):
                own = np.linalg.norm(X[:, k] - Y[:, k], axis=1) < 0.3
                other = np.linalg.norm(X[:, k] - Y[:, 1 - k], axis=1) < 0.3
                st[c][apart & other & ~own & ~tr.missing[:, k], k] = DISPUTED
        clean = ~tr.missing
        keep = keep_mask(tr, st[c])
        drop = clean & ~keep
        tr.missing |= drop
        n = max(int(clean.sum()), 1)
        out.notes.append(f"{c}: {int((st[c] == CONFIRMED).sum()) / n:.0%} of detections confirmed by another camera, "
                         f"{int((st[c] == DISPUTED).sum()) / n:.0%} disputed; {int(drop.sum())} dropped")


def witness_confirms(out: "FightResult", fused: tuple, z: float, near_m: float = 0.35) -> dict[str, np.ndarray]:
    """Detections of each high camera that a low camera backs: at that moment a low camera found the
    robot where the high cameras put it, and this camera has it within near_m of there."""
    t_f, xy_f, ok_f = fused

    def nearest(t):
        k = np.clip(np.searchsorted(t_f, t), 1, len(t_f) - 1)
        k = np.where(np.abs(t_f[k - 1] - t) < np.abs(t_f[k] - t), k - 1, k)
        return k, np.abs(t_f[k] - t) <= 1 / 30

    seen = np.zeros(ok_f.shape, bool)
    for w in out.witnesses.values():
        k, v = nearest(w.t)
        seen[k[v]] |= w.seen[v]
    res = {}
    for c, tr in out.tracks.items():
        k, v = nearest(tr.t)
        d = np.linalg.norm(floor_xy(tr, tr.meta["calib"], z) - xy_f[k], axis=2)
        res[c] = v[:, None] & seen[k] & (d <= near_m)
    return res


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
        from .contact import resolve_contact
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
            from . import archetype, driveside
            from .behaviour import kinematics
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


def flag_launches(out: "FightResult", min_p: float = 0.5, pad_s: float = 1.0, loose_s: float = 3.0) -> None:
    """A robot thrown into the air moves out of the floor plane, so a floor-plane fit of that hit is
    wrong in an unknown direction. Hits near a launch that the evidence supports are marked invalid
    (kept and shown, never pooled). Near means within pad_s of a lift the cameras saw, or within loose_s
    of a commentary or AI-moment claim that no seen lift explains (their times are loose). One event can
    gather several throws over 15 s, and the robots are on the floor in between."""
    rec = out.record
    launches = [e for e in out.events if e.kind == "launch" and e.probability >= min_p]

    def near(h_t, e):
        seen = [x.t for x in e.evidence if x.source == "vision"]
        loose = [x.t for x in e.evidence if x.source != "vision" and all(abs(x.t - v) > loose_s for v in seen)]
        if not seen and not loose:
            return e.t_start - pad_s <= h_t <= e.t_end + pad_s
        return any(abs(h_t - v) <= pad_s for v in seen) or any(abs(h_t - c) <= loose_s for c in loose)

    for h in out.hits:
        for e in launches:
            if near(h["t"], e):
                why = (f"launch of {rec.names[e.slot] if e.slot is not None else 'a robot'} at {e.t_start:.1f} s "
                       f"(p {e.probability:.2f}): airborne, floor-plane fit not valid")
                flown = h["result"].diagnostics.get("flight", {})
                for slot in ([e.slot] if e.slot is not None else [0, 1]):   # the robot that stayed down still counts
                    if f"slot{slot}" not in flown:                         # its flight was fitted: measured in 3-D
                        drop_robot(h["result"], slot, why)
