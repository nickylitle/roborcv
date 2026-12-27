"""Low cameras as witnesses.

A camera a few tens of centimetres above the floor sees the robots side on. They hide each other, their
sides smear over metres of floor, and every light flicker on the floor logos looks like motion, so such a
camera cannot follow the robots on its own. It does see each robot large and clear, and it sees height.
So it follows the high cameras: where they put each robot on the floor, it looks for that robot, measures
how high its top and its bottom are (a robot thrown into the air leaves the floor), and says by its look
whether the high cameras have the two robots the right way round.
"""
from __future__ import annotations

import zlib
from dataclasses import dataclass, field

import cv2
import numpy as np

from .camera import Calibration, backproject, rodrigues
from .events import Evidence
from .track import SIG_BINS, PixelLab, TrackResult, color_signature, hist_dist

LOW_ANGLE_DEG = 65.0    # view angle from vertical at the floor centre beyond which a camera is low
FG_DIFF = 30            # colour difference from the background (0-255) that marks a robot pixel
COLUMN_TOP_M = 1.5      # how high above a robot to look (launches)


def is_low(cal: Calibration) -> bool:
    """Whether the camera sees the floor centre side on (more than 65 degrees off vertical)."""
    C = cal.center
    return bool(np.degrees(np.arctan2(np.hypot(C[0], C[1]), C[2])) > LOW_ANGLE_DEG)


@dataclass
class Witness:
    camera: str
    t: np.ndarray            # (F,) frame times on the anchor's clock
    seen: np.ndarray         # (F, 2) found where the high cameras put it, not hidden by the other robot
    z_top: np.ndarray        # (F, 2) height of the robot's highest point above the floor (m)
    z_bot: np.ndarray        # (F, 2) height of its lowest point (m); about 0 on the floor
    sig: np.ndarray          # (F, 2, SIG_BINS) colour signature under normal light, zeros otherwise
    wall_m: np.ndarray       # (F, 2) distance from the nearest wall (m); near a wall the rails can hide
                             # the robot's bottom and the crowd shows through the wall behind it
    lag_s: float = 0.0
    notes: list[str] = field(default_factory=list)

    def swap(self, mask: np.ndarray) -> None:
        """Trade the two robots in the frames of mask (F,), in place."""
        for a in (self.seen, self.z_top, self.z_bot, self.sig, self.wall_m):
            a[mask] = a[mask][:, ::-1].copy()


def fused_floor(tracks: dict[str, TrackResult], anchor: str, z: float, max_dt: float = 1 / 30):
    """Each robot's floor position at the anchor's frame times, where a high camera sees it apart from
    the other robot: the anchor's own, else the mean of the other cameras'. Returns (t, xy, ok)."""
    t = tracks[anchor].t

    def at(tr):
        cal = tr.meta["calib"]
        good = ~tr.missing & ~tr.merged & np.isfinite(tr.uv).all(2)
        j = np.clip(np.searchsorted(tr.t, t), 1, len(tr.t) - 1)
        j = np.where(np.abs(tr.t[j - 1] - t) < np.abs(tr.t[j] - t), j - 1, j)
        xy = np.full((len(t), 2, 2), np.nan)
        for s in range(2):
            m = (np.abs(tr.t[j] - t) <= max_dt) & good[j, s]
            if m.any():
                xy[m, s] = backproject(cal.theta, tr.uv[j[m], s], z, cal.cx, cal.cy)[:, :2]
        return xy

    xy = at(tracks[anchor])
    others = [at(tr) for c, tr in tracks.items() if c != anchor]
    if others:
        o = np.stack(others)
        n = np.isfinite(o).sum(0)
        mean = np.where(n > 0, np.nansum(o, 0) / np.maximum(n, 1), np.nan)
        xy = np.where(np.isfinite(xy), xy, mean)
    return t, xy, np.isfinite(xy).all(2)


def pixel_rays(cal: Calibration, H: int, W: int) -> np.ndarray:
    """Unit direction (H, W, 3) of the ray through every pixel centre, pointing away from the camera."""
    ys, xs = np.mgrid[0:H, 0:W]
    d = backproject(cal.theta, np.c_[xs.ravel() + 0.5, ys.ravel() + 0.5], 0.0, cal.cx, cal.cy) - cal.center
    d *= np.sign(d @ rodrigues(cal.theta[3:6])[2])[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        return (d / np.linalg.norm(d, axis=1, keepdims=True)).reshape(H, W, 3)


def ray_heights(rays: np.ndarray, C: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Height above the floor at which each ray crosses the upright plane through floor point p that
    faces the camera."""
    n = (p - C[:2]) / np.linalg.norm(p - C[:2])
    nd = rays[..., 0] * n[0] + rays[..., 1] * n[1]
    with np.errstate(invalid="ignore", divide="ignore"):
        return C[2] + float(n @ (p - C[:2])) / np.where(nd > 1e-6, nd, np.nan) * rays[..., 2]


def column(cal: Calibration, p: np.ndarray, r: float, z0: float, z1: float) -> np.ndarray | None:
    """Image outline (convex, float32) of an upright cylinder of radius r from height z0 to z1 at p."""
    a = np.linspace(0.0, 2 * np.pi, 12, endpoint=False)
    ring = p + r * np.c_[np.cos(a), np.sin(a)]
    X = np.r_[np.c_[ring, np.full(12, z0)], np.c_[ring, np.full(12, z1)]]
    depth = (X @ rodrigues(cal.theta[3:6]).T + cal.theta[6:9])[:, 2]
    if not np.isfinite(depth).all() or depth.min() < 0.05:
        return None             # reaches the camera's own plane (a robot right under a low camera)
    uv = cal.to_image(X)
    if not np.isfinite(uv).all() or np.abs(uv).max() > 4 * max(cal.width, cal.height):
        return None
    return cv2.convexHull(uv.astype(np.float32))


def measure(fg: np.ndarray, cal: Calibration, rays: np.ndarray, p: np.ndarray, r: float, h: float):
    """Find the robot standing at floor point p (radius r, height h) in a foreground mask and return
    (z_top, z_bot, pixel x, pixel y), or None if it is not there or not wholly in view."""
    H, W = fg.shape
    out = column(cal, p, 1.3 * r, -0.05, COLUMN_TOP_M)
    body = column(cal, p, r, 0.0, h)
    if out is None or body is None:
        return None
    x0, y0, w, hh = cv2.boundingRect(out)
    X0, Y0, X1, Y1 = max(x0, 0), max(y0, 0), min(x0 + w, W), min(y0 + hh, H)
    bx, by, bw, bh = cv2.boundingRect(body)
    if X1 <= X0 or Y1 <= Y0 or bx < 0 or by < 0 or bx + bw > W or by + bh > H:
        return None                                     # the robot's body is not wholly in view
    roi = np.zeros((Y1 - Y0, X1 - X0), np.uint8)
    cv2.fillConvexPoly(roi, np.round(out[:, 0] - [X0, Y0]).astype(np.int32), 1)
    core = np.zeros_like(roi)
    cv2.fillConvexPoly(core, np.round(body[:, 0] - [X0, Y0]).astype(np.int32), 1)
    m = (fg[Y0:Y1, X0:X1] & roi.astype(bool)).astype(np.uint8)
    n, lab = cv2.connectedComponents(m, connectivity=8)
    if n <= 1:
        return None
    # the robot is the piece of foreground that fills most of where its body should be (debris and
    # people behind the cage wall are other pieces); in the air it has left that place, but for specks of
    # noise: the largest piece
    in_core = np.bincount(lab[core.astype(bool)], minlength=n)
    cnt = np.bincount(lab.ravel(), minlength=n)
    in_core[0] = cnt[0] = 0
    least = 0.25 * cv2.contourArea(body)
    k = int(np.argmax(in_core))
    if cnt[k] < least:
        k = int(np.argmax(cnt))
    if cnt[k] < least:
        return None
    ys, xs = np.nonzero(lab == k)
    xs, ys = xs + X0, ys + Y0
    z = ray_heights(rays[ys, xs], cal.center, p)
    z = z[np.isfinite(z)]
    if len(z) < 10:
        return None
    return float(np.percentile(z, 97)), float(np.percentile(z, 3)), xs, ys


_BG_LEVEL: dict = {}


def _foreground(fr: np.ndarray, bg: np.ndarray, floor: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Robot pixels against the background after a gain per colour channel from the floor (so a light
    change of the whole cage is not a robot), and that gain."""
    hit = _BG_LEVEL.get(id(bg))            # the background's floor level, once per background (kept with it)
    if hit is None or hit[0] is not bg or hit[1] is not floor:
        if len(_BG_LEVEL) >= 64:
            _BG_LEVEL.clear()
        hit = _BG_LEVEL[id(bg)] = (bg, floor, np.maximum(np.median(bg.reshape(-1, 3)[floor], 0), 1.0))
    g = np.median(fr.reshape(-1, 3)[floor], 0) / hit[2]
    # the gained background through a table per channel: both images are 8-bit, so this is the same as
    # clip(bg * g) and |fr - that| worked out pixel by pixel, about 5 times faster
    lut = np.clip(np.arange(256)[:, None] * g, 0, 255).astype(np.uint8)[None]
    d = cv2.absdiff(fr, cv2.LUT(bg, lut))
    return np.maximum(np.maximum(d[..., 0], d[..., 1]), d[..., 2]) > FG_DIFF, g    # as d.max(2), far faster


def _fill(fg: np.ndarray, cal: Calibration, p: np.ndarray, r: float, h: float) -> float:
    """Share of a robot body's outline (upright cylinder at floor point p) that is foreground; nan when
    the body is not wholly in view."""
    body = column(cal, p, r, 0.0, h)
    if body is None:
        return float("nan")
    x, y, w, hh = cv2.boundingRect(body)
    if x < 0 or y < 0 or x + w > fg.shape[1] or y + hh > fg.shape[0] or w * hh == 0:
        return float("nan")
    m = np.zeros((hh, w), np.uint8)
    cv2.fillConvexPoly(m, np.round(body[:, 0] - [x, y]).astype(np.int32), 1)
    a = int(m.sum())
    return float((fg[y:y + hh, x:x + w] & m.astype(bool)).sum() / a) if a else float("nan")


def scan_lag(samples: list, cal: Calibration, bgs: list, fused, robot_r: float, robot_h: float,
             offset_s: float, max_lag_s: float = 4.0) -> tuple[float, float]:
    """The camera's video lag behind the anchor, from where the robots actually are: in sparse frames
    (file time, frame), try every lag and score how much of each robot's body outline, placed where the
    high cameras put it at that moment, is foreground. For a camera whose floor motion does not line up
    with the anchor's. Returns (lag, best score over the best score half a second or more away); nan if
    the best lag does not stand out."""
    t_f, xy_f, ok_f = fused
    H, W = bgs[0][1].shape[:2]
    floor = np.flatnonzero(cal.floor_mask(H, W, 0.0))[::7]
    c = np.array([b[0] for b in bgs])
    fgs = [(tf, _foreground(fr, bgs[int(np.argmin(np.abs(c - tf)))][1], floor)[0]) for tf, fr in samples]

    def score(L):
        f = []
        for tf, fg in fgs:
            ta = tf - offset_s - L
            k = int(np.clip(np.searchsorted(t_f, ta), 1, len(t_f) - 1))
            k = k - 1 if abs(t_f[k - 1] - ta) < abs(t_f[k] - ta) else k
            if abs(t_f[k] - ta) <= 1 / 30:
                f += [_fill(fg, cal, xy_f[k, s], robot_r, robot_h) for s in range(2) if ok_f[k, s]]
        f = np.array(f, float)
        return float(np.nanmean(f)) if np.isfinite(f).sum() >= 30 else float("nan")

    coarse = np.arange(-max_lag_s, max_lag_s + 1e-9, 0.1)
    sc = np.array([score(L) for L in coarse])
    if not np.isfinite(sc).any():
        return float("nan"), 0.0
    best = coarse[int(np.nanargmax(sc))]
    fine = np.arange(best - 0.1, best + 0.1 + 1e-9, 1 / 30)
    sf = np.array([score(L) for L in fine])
    lag = float(fine[int(np.nanargmax(sf))])
    far = sc[np.abs(coarse - lag) >= 0.5]
    q = float(np.nanmax(sf) / max(np.nanmax(far), 1e-6)) if np.isfinite(far).any() else 0.0
    # a best lag at the end of the range may only be where a longer one was cut off (Torrent's Red-High
    # came out at +2.60 s against a 2.5 s range, the other low cameras at +1.0 to +1.1 s)
    return (lag, q) if q >= 1.25 and abs(lag) < max_lag_s - 0.15 else (float("nan"), q)


def foregrounds(frames, cal: Calibration, bgs: list, seen=None):
    """(file time, robot pixels, light gain, frame) for each (file time, BGR frame) of a low camera,
    each against its nearest block background: all of a frame that watch reads, and none of it needs a
    high camera. seen: file time -> pixels a knocked camera saw then (None: all); the black it did not see
    is no robot."""
    H, W = bgs[0][1].shape[:2]
    floor = np.flatnonzero(cal.floor_mask(H, W, 0.0))[::7]     # a sample of floor pixels for light levels
    bi = 0
    for tf, fr in frames:
        while bi + 1 < len(bgs) and abs(bgs[bi + 1][0] - tf) <= abs(bgs[bi][0] - tf):
            bi += 1
        fg, g = _foreground(fr, bgs[bi][1], floor)
        m = seen(tf) if seen is not None else None
        yield tf, fg if m is None else fg & m, g, fr


def keep_foreground(tf: float, fg: np.ndarray, g: np.ndarray, fr: np.ndarray) -> tuple:
    """One item of foregrounds() kept small, so the low camera's first pass can hand it to watch and its
    video is decoded once: the mask bit-packed and compressed (about 3 kB), the frame's colours only where
    the mask is set (watch reads colours only at robot pixels, which are foreground)."""
    return tf, fg.shape, zlib.compress(np.packbits(fg).tobytes(), 1), g, fr[fg]


class _KeptColours:
    """A kept frame's colours at its foreground pixels, read like the frame: image[ys, xs] -> (n, 3)."""

    def __init__(self, fg: np.ndarray, colours: np.ndarray):
        self.shape, self._fg, self._c, self._at = fg.shape + (3,), fg, colours, None

    def __getitem__(self, idx) -> np.ndarray:
        if self._at is None:
            self._at = np.flatnonzero(self._fg)
        q = np.asarray(idx[0]) * self.shape[1] + np.asarray(idx[1])
        i = np.minimum(np.searchsorted(self._at, q), max(len(self._at) - 1, 0))
        if not len(self._at) or not np.array_equal(self._at[i], q):
            raise ValueError("colour asked for off the kept foreground")
        return self._c[i]


def kept_foregrounds(kept: list):
    """keep_foreground's items back as foregrounds() gives them (the frame as _KeptColours)."""
    for tf, shape, packed, g, colours in kept:
        fg = np.unpackbits(np.frombuffer(zlib.decompress(packed), np.uint8), count=shape[0] * shape[1])
        fg = fg.reshape(shape).astype(bool)
        yield tf, fg, g, _KeptColours(fg, colours)


def watch(items, cal: Calibration, bgs: list, fused, robot_r: float, robot_h: float, camera: str,
          lag_s: float, offset_s: float) -> Witness:
    """Measure both robots in every frame of a low camera. items yields (file time, robot pixels, light
    gain, frame) as foregrounds() or kept_foregrounds() give them; bgs are (file time, background) blocks;
    fused is (t, xy, ok) from fused_floor."""
    t_f, xy_f, ok_f = fused
    H, W = bgs[0][1].shape[:2]
    rays = pixel_rays(cal, H, W)
    T, seen, zt, zb, sig, wall = [], [], [], [], [], []
    half = np.asarray(cal.floor_m, float) / 2
    for tf, fg, g, fr in items:
        ta = tf - offset_s - lag_s
        normal = bool(np.all(np.abs(g - 1.0) < 0.12))
        k = int(np.clip(np.searchsorted(t_f, ta), 1, len(t_f) - 1))
        k = k - 1 if abs(t_f[k - 1] - ta) < abs(t_f[k] - ta) else k
        ok, sg, res = np.zeros(2, bool), np.zeros((2, SIG_BINS), np.float32), [None, None]
        if abs(t_f[k] - ta) <= 1 / 30:
            cols = [column(cal, xy_f[k, s], 1.3 * robot_r, -0.05, COLUMN_TOP_M) if ok_f[k, s] else None
                    for s in range(2)]
            hidden = False
            if cols[0] is not None and cols[1] is not None:
                inter = cv2.intersectConvexConvex(cols[0], cols[1])[0]
                hidden = inter > 0.05 * min(cv2.contourArea(cols[0]), cv2.contourArea(cols[1]))
            if not hidden:
                res = [measure(fg, cal, rays, xy_f[k, s], robot_r, robot_h) if cols[s] is not None else None
                       for s in range(2)]
        z_top, z_bot = np.full(2, np.nan), np.full(2, np.nan)
        for s, r_ in enumerate(res):
            if r_ is None:
                continue
            z_top[s], z_bot[s] = r_[0], r_[1]
            ok[s] = True
            if normal:
                sg[s] = color_signature(PixelLab(fr), np.c_[r_[2], r_[3]])
        T.append(ta)
        wall.append(np.min(half - np.abs(xy_f[k]), 1) if abs(t_f[k] - ta) <= 1 / 30 else np.full(2, np.nan))
        seen.append(ok)
        zt.append(z_top)
        zb.append(z_bot)
        sig.append(sg)
    return Witness(camera, np.array(T), np.array(seen).reshape(-1, 2), np.array(zt).reshape(-1, 2),
                   np.array(zb).reshape(-1, 2), np.array(sig, np.float32).reshape(-1, 2, SIG_BINS),
                   np.array(wall).reshape(-1, 2), lag_s)


def ref_looks(w: Witness, t_ref: float = 3.0, min_frames: int = 5) -> list:
    """Each robot's look to this camera in the first seconds, when the robots are still near their
    starting corners and so certainly the right way round (None if not seen enough)."""
    has = w.sig.sum(2) > 0.5
    return [w.sig[(w.t <= t_ref) & has[:, s], s].mean(0) if ((w.t <= t_ref) & has[:, s]).sum() >= min_frames
            else None for s in range(2)]


def identity_votes(w: Witness, runs: list[tuple[float, float, int]], min_frames: int = 12) -> dict[tuple, int]:
    """Per run (t0, t1, k): +1 if this camera sees each robot where it is labelled, -1 if the other way
    round, 0 if it cannot tell. k = -1: both robots seen; k = 0 or 1: only that one, and the question is
    whether it is the other robot."""
    has = w.sig.sum(2) > 0.5
    ref = ref_looks(w)
    out = {run: 0 for run in runs}
    if ref[0] is None or ref[1] is None:
        return out
    d_ref = hist_dist(ref[0], ref[1])
    if d_ref < 0.25:                    # the two robots look alike to this camera
        return out
    for run in runs:
        m = (w.t >= run[0] - 1e-6) & (w.t <= run[1] + 1e-6)
        slots = (0, 1) if run[2] < 0 else (run[2],)
        a = {s: w.sig[m & has[:, s], s] for s in slots}
        if min(len(x) for x in a.values()) < min_frames:
            continue
        keep = sum(hist_dist(a[s].mean(0), ref[s]) for s in slots)
        swap = sum(hist_dist(a[s].mean(0), ref[1 - s]) for s in slots)
        margin = 0.3 * d_ref * len(slots) / 2
        out[run] = 1 if keep < swap - margin else (-1 if swap < keep - margin else 0)
    return out


def standing_heights(ws: list[Witness], clear_m: float = 0.4) -> np.ndarray:
    """Each robot's height (m) from all low cameras: the median top above the median bottom, over
    frames away from the walls."""
    out = np.full(2, np.nan)
    for s in range(2):
        v = []
        for w in ws:
            m = w.seen[:, s] & (np.nan_to_num(w.wall_m[:, s]) >= clear_m)
            if m.sum() >= 20:
                v.append(w.z_top[m, s] - np.median(w.z_bot[m, s]))
        if v:
            out[s] = float(np.median(np.concatenate(v)))
    return out


def lifts(w: Witness, s: int, heights: np.ndarray, clear_m: float = 0.4, min_frames: int = 4) -> list[tuple]:
    """Runs of frames in which this camera sees robot s off the floor: its bottom and its top both
    higher than usual by a clear margin, away from the walls (there the rails can hide a robot's
    bottom). Returns (t_start, t_end, peak bottom height)."""
    m = w.seen[:, s] & (np.nan_to_num(w.wall_m[:, s]) >= clear_m)
    if m.sum() < 20:
        return []
    b0, t0 = float(np.median(w.z_bot[m, s])), float(np.median(w.z_top[m, s]))
    lift = max(0.06, 0.4 * heights[s]) if np.isfinite(heights[s]) else 0.06
    up = m & (w.z_bot[:, s] - b0 > lift) & (w.z_top[:, s] - t0 > 0.7 * lift)
    ref = ref_looks(w)
    runs, i = [], 0
    while i < len(up):
        if up[i]:
            j = i
            while j + 1 < len(up) and up[j + 1]:
                j += 1
            # what went up must look like the robot: a robot that died sinks into the background, and
            # then the smoke rising off it is all that moves there
            sg = w.sig[i:j + 1, s][w.sig[i:j + 1, s].sum(1) > 0.5]
            looks = (len(sg) and ref[s] is not None and ref[1 - s] is not None
                     and hist_dist(sg.mean(0), ref[s]) < min(0.45, hist_dist(sg.mean(0), ref[1 - s])))
            if j + 1 - i >= min_frames and looks:
                runs.append((float(w.t[i]), float(w.t[j]), float(np.max(w.z_bot[i:j + 1, s]) - b0)))
            i = j
        i += 1
    return runs


def bottom_heights(ws: list[Witness], s: int, t0: float, t1: float, clear_m: float = 0.4):
    """Robot s's bottom above the floor between t0 and t1, from every low camera (each camera's reading
    with the robot on the floor, its median over the fight, taken off), away from the walls:
    (t, z, camera index)."""
    T, Z, C = [], [], []
    for c, w in enumerate(ws):
        m = w.seen[:, s] & (np.nan_to_num(w.wall_m[:, s]) >= clear_m) & np.isfinite(w.z_bot[:, s])
        if m.sum() < 20:
            continue
        b0 = float(np.median(w.z_bot[m, s]))
        k = m & (w.t >= t0) & (w.t <= t1)
        T.append(w.t[k])
        Z.append(w.z_bot[k, s] - b0)
        C.append(np.full(int(k.sum()), c))
    return tuple(np.concatenate(a) for a in (T, Z, C)) if T else (np.zeros(0), np.zeros(0), np.zeros(0, int))


def launches(ws: list[Witness], heights: np.ndarray, tol_s: float = 0.1) -> list[tuple]:
    """Lifts seen by at least two low cameras at the same time: (t_start, t_end, slot, peak height of
    the robot's bottom, cameras)."""
    out = []
    for s in range(2):
        runs = {w.camera: lifts(w, s, heights) for w in ws}
        for cam, rs in runs.items():
            for a, b, peak in rs:
                agree = {c: [p for a2, b2, p in ro if a2 <= b + tol_s and b2 >= a - tol_s]
                         for c, ro in runs.items() if c != cam}
                agree = {c: v for c, v in agree.items() if v}
                if agree:
                    pk = sorted([peak] + [max(v) for v in agree.values()])
                    # two cameras: the lower (a crowd pixel can only add height); more: the median
                    out.append((a, b, s, float(pk[0] if len(pk) == 2 else np.median(pk)), [cam] + sorted(agree)))
    return out


def launch_evidence(ws: list[Witness], heights: np.ndarray) -> list[Evidence]:
    """A robot thrown into the air: one piece of evidence per low camera that sees the lift together
    with another."""
    return [Evidence("vision", "launch", a, s, 0.8, f"{cams[0]}: off the floor for {b - a:.2f} s, bottom up to "
                     f"{peak:.2f} m (also seen by {', '.join(cams[1:])})") for a, b, s, peak, cams in launches(ws, heights)]
