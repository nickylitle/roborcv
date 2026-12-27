"""The 4K window around each hit."""
from __future__ import annotations

import cv2
import numpy as np

from ..camera import Calibration, backproject
from ..hits import ROBOT_RADIUS_M, ViewTrack
from ..identity import reidentify
from ..media import iter_frames, video_info
from ..track import RobotTracker, TrackResult, run_tracker
from .checks import follow_coarse, off_track
from .model import CameraSource, ROBOT_AREA_M2, floor_track, steady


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
    if "first_areas" in coarse.meta:      # each robot's own size, under the name it has now
        tr.first_areas = [list(coarse.meta["first_areas"][k]) for k in coarse.source[0]]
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
    from ..crosscal import window_lag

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
        from ..track import PixelLab, lab_hist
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


def _disc_pixels(mask: np.ndarray, c: np.ndarray, r: float) -> np.ndarray:
    """(x, y) of the set pixels of mask within r of c."""
    H, W = mask.shape
    x0, x1 = max(0, int(c[0] - r)), min(W, int(c[0] + r) + 1)
    y0, y1 = max(0, int(c[1] - r)), min(H, int(c[1] + r) + 1)
    yy, xx = np.nonzero(mask[y0:y1, x0:x1])
    xx, yy = xx + x0, yy + y0
    near = (xx - c[0]) ** 2 + (yy - c[1]) ** 2 <= r * r
    return np.c_[xx[near], yy[near]].astype(float)


def window_jobs(cams: list[str], times: list[float], n_proc: int) -> list[tuple[str, list[float]]]:
    """The 4K hit windows as (camera, hit times) jobs: each camera's hits dealt round to as many jobs as
    there are processes per camera, so every process is busy (one job per camera left most of them idle)."""
    k = max(1, min(len(times), n_proc // max(1, len(cams))))
    return [(cam, times[i::k]) for cam in cams for i in range(k)]


def _fine_job(src: "CameraSource", coarse: TrackResult, times: list[float], wc: int, window: float,
              grab: bool = False, starts: dict | None = None, anchor: tuple | None = None, z: float = 0.045) -> dict:
    """All 4K hit windows of one camera, in one process (the container and background are reused)."""
    from ..media import close_kept
    out = {}
    try:
        for t in times:
            try:
                out[t] = fine_views(src, src.recording.url_original, coarse, t, wc, window, z=z, grab=grab,
                                    start_fallback=(starts or {}).get(t), anchor=anchor)
            except Exception as e:  # noqa: BLE001
                out[t] = e
    finally:
        close_kept()
    return out
