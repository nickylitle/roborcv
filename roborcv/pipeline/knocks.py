"""Cameras knocked or moved during a fight, and the rolling background."""
from __future__ import annotations

import cv2
import numpy as np

from ..camera import Calibration, rodrigues, rotation_to_rvec
from ..media import iter_frames
from ..track import RobotTracker, foreground, median_background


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
        """The calibration of the view every frame is turned into."""
        return self.cals[self.ref]

    def __getstate__(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k != "_maps"} | {"_maps": {}}   # rebuilt on use

    def stretch(self, t: float) -> int:
        """Which stretch between knocks the time t (s) falls in."""
        return int(np.searchsorted(self.cuts, t, side="right"))

    def _map(self, i: int, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
        key = (i, w, h)
        if key not in self._maps:
            from ..camera import apply_flow, view_map
            mx, my = view_map(self.cal.scaled(w, h), self.cals[i].scaled(w, h))
            if self.fixes[i] is not None:
                mx, my = apply_flow(mx, my, self.fixes[i])
            self._maps[key] = (mx, my)
        return self._maps[key]

    def warp(self, t: float, frame: np.ndarray) -> np.ndarray:
        """The frame taken at time t (s) as the camera would have seen it in the reference stretch.
        Black where it saw nothing."""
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
    from ..camera import refine_from_edges, reregister, residual_flow, search_rotation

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


def check_bump(cal: Calibration, bgs: list, max_rot_deg: float = 3.0) -> tuple[Calibration, dict]:
    """The event calibration, re-fitted to this fight: the camera's rotation is re-estimated so the
    floor boundary sits on the cage edges in the robot-free background. Each background block is also
    checked against that, so a knock during the fight shows up as a note. Lens and position stay
    fixed: a bump turns a camera, it does not move it."""
    from ..camera import refine_from_edges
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
