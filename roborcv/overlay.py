"""Diagnostic video: a short stretch of one camera with what the program saw drawn on it, to check the
tracking by eye. Each robot gets a floor ring (solid: tracked alone; dashed: in contact, its position
split from a shared blob; faint with '?': lost, at where it was last seen; square: held, stopped and
faded into the background), its heading where its front is known (solid arrow: read from the image;
dashed: along its travel while it drives fast and straight too blurred to read, see travel_headings),
a 1 s trail and its floor speed. Hits flash where the robots met and their measured numbers
stay on screen for 2 s; events show while they last. A CSV next to the video has every frame's numbers.
Only the stretch asked for is read from the stream, and nothing but the drawn clip is written."""
from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

from .camera import Calibration, backproject
from .media import iter_frames

SHOW = ("rings", "heading", "trail", "speed", "hits", "events", "clock")
_COL = [(139, 77, 226), (237, 140, 51)]              # slot colours (BGR), as in the reports
_FONT = cv2.FONT_HERSHEY_SIMPLEX


def stored_hits(con, fight_id: str, names) -> list[tuple[float, bool, str]]:
    """(time, valid, one line per robot) for each hit saved by `process`."""
    out = []
    dv = {(hid, slot): row for hid, slot, *row in con.execute(
        "SELECT hit_id, slot, p5, p50, p95, notes FROM quantities WHERE name = 'dv' AND fight_id = ?", (fight_id,))}
    for hid, t, valid in con.execute("SELECT hit_id, t, valid FROM hits WHERE fight_id = ? ORDER BY t", (fight_id,)):
        parts = []
        for s in range(2):
            row = dv.get((hid, s))
            if row is None or row[1] is None or not np.isfinite(row[1]):
                parts.append(f"{names[s]}: not measured")
            elif "not valid" in (row[3] or ""):
                parts.append(f"{names[s]}: not valid")
            elif "unresolved" in (row[3] or ""):
                parts.append(f"{names[s]}: dv < {row[2]:.2f} m/s")
            else:
                parts.append(f"{names[s]}: dv {row[1]:.2f} [{row[0]:.2f}, {row[2]:.2f}] m/s")
        out.append((float(t), bool(valid), ("" if valid else "INVALID  ") + "   ".join(parts)))
    return out


def stored_events(con, fight_id: str) -> list[tuple[str, str, float, float, float]]:
    """A fight's events from the database: (kind, robot or "?", start s, end s, probability), by start."""
    return [(k, r or "?", float(a), float(b), float(p)) for k, r, a, b, p in con.execute(
        "SELECT kind, robot, t_start, t_end, probability FROM events WHERE fight_id = ? ORDER BY t_start", (fight_id,))]


def travel_headings(t: np.ndarray, xy: np.ndarray, clean: np.ndarray, th: np.ndarray, max_gap_s: float = 1.0,
                    min_speed: float = 0.5, span_s: float = 0.1) -> np.ndarray:
    """Headings for the frames the look template could not read (a small robot blurred at speed), for the
    drawing only: a robot driving fast and straight points along its travel, and the end it points with is
    the one nearer the closest heading that was read, before or after, within max_gap_s. A robot sliding
    sideways after a hit does not point where it moves, which is why no measurement uses these.
    th (F, 2): headings on the robot's front, nan where not read. Returns (F, 2), nan where none is drawn."""
    out = np.full(th.shape, np.nan)
    for s in range(2):
        known = np.flatnonzero(np.isfinite(th[:, s]))
        if not known.size:
            continue
        for i in np.flatnonzero(clean[:, s] & ~np.isfinite(th[:, s])):
            k = known[np.argmin(np.abs(t[known] - t[i]))]
            if abs(t[k] - t[i]) > max_gap_s:
                continue
            w = np.flatnonzero(clean[:, s] & (np.abs(t - t[i]) <= span_s))
            a, b = w[t[w] <= t[i]], w[t[w] >= t[i]]
            if len(a) < 2 or len(b) < 2 or t[w[-1]] - t[w[0]] < span_s:
                continue
            v = np.polyfit(t[w] - t[i], xy[w, s], 1)[0]
            da, db = xy[a[-1], s] - xy[a[0], s], xy[b[-1], s] - xy[b[0], s]
            straight = np.dot(da, db) > np.cos(np.radians(20)) * np.linalg.norm(da) * np.linalg.norm(db)
            if np.linalg.norm(v) < min_speed or not straight:
                continue
            d = np.arctan2(v[1], v[0])
            out[i, s] = d if np.cos(d - th[k, s]) >= 0 else d + np.pi
    return out


def _dashed_arrow(img, a, b, col, width):
    for q in (0, 2):                         # two dashes, then a last one with the head (as big as the solid's)
        p0, p1 = a + (b - a) * q / 6, a + (b - a) * (q + 1) / 6
        cv2.line(img, tuple(p0.astype(int)), tuple(p1.astype(int)), col, width, cv2.LINE_AA)
    cv2.arrowedLine(img, tuple((a + (b - a) * 4 / 6).astype(int)), tuple(b.astype(int)), col, width, cv2.LINE_AA,
                    tipLength=0.75)


def render_overlay(video: str, offset_s: float, track, calib: Calibration, names, z: float, robot_r_m: float,
                   t0: float, t1: float, out_path: str | Path, hits=(), events=(), show=SHOW) -> dict:
    """Draw [t0, t1] (fight clock) of one camera. track: that camera's saved TrackResult (on the anchor's
    clock, its lag in meta); calib: the camera's calibration at the track's resolution."""
    import av
    lag = float((getattr(track, "meta", None) or {}).get("video_lag_s", 0.0))
    t = track.t
    xy = np.full(track.uv.shape, np.nan)
    for s in range(2):
        ok = np.isfinite(track.uv[:, s]).all(1)
        xy[ok, s] = backproject(calib.theta, track.uv[ok, s], z, calib.cx, calib.cy)[:, :2]
    seen = ~track.missing & np.isfinite(xy).all(2)
    clean = seen & ~track.merged
    speed = np.full((len(t), 2), np.nan)
    for s in range(2):              # over about 0.1 s of clean frames, so pixel jitter does not read as speed
        for i in np.flatnonzero(clean[:, s]):
            w = np.flatnonzero(clean[:, s] & (np.abs(t - t[i]) <= 0.05))
            if len(w) >= 3 and t[w[-1]] - t[w[0]] > 0.02:
                speed[i, s] = float(np.linalg.norm(np.polyfit(t[w] - t[i], xy[w, s], 1)[0]))
    front = track.meta.get("heading_front_rad")
    th_read = np.full((len(t), 2), np.nan)          # headings read from the image, on the robot's front
    if track.theta is not None and front is not None:
        conf = track.theta_conf if track.theta_conf is not None else np.ones((len(t), 2))
        th_read = np.where(np.isfinite(front) & (conf > 0.05), track.theta, np.nan)
    th_travel = travel_headings(t, xy, clean, th_read)
    ang = np.linspace(0, 2 * np.pi, 33)
    ring = np.c_[np.cos(ang), np.sin(ang)] * robot_r_m

    def img_pts(P, k):              # floor points at height z -> pixels of the frame being drawn
        return (calib.to_image(np.c_[P, np.full(len(P), z)]) * k).astype(np.int32)

    out_path = Path(out_path)
    rows, container, stream, n = [], None, None, 0
    try:
        for ts, img in iter_frames(video, t0 + offset_s + lag, t1 + offset_s + lag):
            tt = ts - offset_s - lag
            if tt < t0 - 1e-3:
                continue
            if container is None:
                H, W = img.shape[:2]
                container = av.open(str(out_path), "w")
                fps = round(1.0 / max(float(np.median(np.diff(t))), 1e-3))
                stream = container.add_stream("libx264", rate=int(fps))
                stream.width, stream.height, stream.pix_fmt = W - W % 2, H - H % 2, "yuv420p"
                stream.options = {"crf": "23", "preset": "veryfast"}
            k = img.shape[1] / max(track.width, 1)
            i = int(np.argmin(np.abs(t - tt)))
            row = {"t": round(tt, 4)}
            for s in range(2):
                j = i
                while not seen[j, s] and j > 0 and t[i] - t[j] < 5.0:
                    j -= 1
                row.update({f"{names[s]}_x": "", f"{names[s]}_y": "", f"{names[s]}_state": "lost",
                            f"{names[s]}_speed": "", f"{names[s]}_heading_deg": "", f"{names[s]}_heading_from": ""})
                if not seen[j, s]:
                    continue
                lost, merged, held = j != i, bool(track.merged[i, s]), bool(track.held[i, s]) if track.held is not None else False
                state = "lost" if lost else "held" if held else "contact" if merged else "clean"
                row.update({f"{names[s]}_x": round(xy[j, s, 0], 4), f"{names[s]}_y": round(xy[j, s, 1], 4),
                            f"{names[s]}_state": state})
                col = tuple(int(c * (0.45 if lost else 1.0)) for c in _COL[s])
                if "trail" in show:
                    w = clean[:, s] & (t <= t[i]) & (t >= t[i] - 1.0)
                    if w.sum() >= 2:
                        cv2.polylines(img, [img_pts(xy[w, s], k)], False, col, 2, cv2.LINE_AA)
                if "rings" in show:
                    P = img_pts(xy[j, s] + ring, k)
                    if held:
                        x, y, w_, h_ = cv2.boundingRect(P)
                        cv2.rectangle(img, (x, y), (x + w_, y + h_), (0, 0, 0), 6)
                        cv2.rectangle(img, (x, y), (x + w_, y + h_), col, 3)
                    elif merged and not lost:
                        for a in range(0, len(P) - 1, 2):
                            cv2.line(img, tuple(P[a]), tuple(P[a + 1]), col, 4, cv2.LINE_AA)
                    else:
                        cv2.polylines(img, [P], True, (0, 0, 0), 2 if lost else 7, cv2.LINE_AA)
                        cv2.polylines(img, [P], True, col, 1 if lost else 4, cv2.LINE_AA)
                # solid: read from the image; dashed: from the travel while the image was too blurred to read
                read = np.isfinite(th_read[i, s])
                th = th_read[i, s] if read else th_travel[i, s]
                if "heading" in show and not lost and np.isfinite(th):
                    row[f"{names[s]}_heading_deg"] = round(float(np.degrees(th)) % 360, 1)
                    row[f"{names[s]}_heading_from"] = "image" if read else "travel"
                    a, b = img_pts(np.array([xy[i, s], xy[i, s] + 1.6 * robot_r_m * np.array([np.cos(th), np.sin(th)])]), k)
                    if read:
                        cv2.arrowedLine(img, tuple(a), tuple(b), (0, 0, 0), 6, cv2.LINE_AA, tipLength=0.25)
                        cv2.arrowedLine(img, tuple(a), tuple(b), (255, 255, 255), 2, cv2.LINE_AA, tipLength=0.25)
                    else:
                        _dashed_arrow(img, a.astype(float), b.astype(float), (0, 0, 0), 6)
                        _dashed_arrow(img, a.astype(float), b.astype(float), (255, 255, 255), 2)
                label = names[s] + ("?" if lost else "")
                if "speed" in show and np.isfinite(speed[i, s]) and not lost:
                    label += f"  {speed[i, s]:.1f} m/s"
                    row[f"{names[s]}_speed"] = round(float(speed[i, s]), 3)
                p = img_pts(xy[j, s][None] + [robot_r_m, -robot_r_m], k)[0]
                cv2.putText(img, label, tuple(p), _FONT, 0.8, (0, 0, 0), 5, cv2.LINE_AA)
                cv2.putText(img, label, tuple(p), _FONT, 0.8, col, 2, cv2.LINE_AA)
            banners = []
            if "hits" in show:
                for th_, valid, text in hits:
                    if abs(tt - th_) <= 0.15 and seen[i].all():
                        cv2.polylines(img, [img_pts(xy[i].mean(0) + 2.2 * ring, k)], True, (255, 255, 255), 3, cv2.LINE_AA)
                    if 0 <= tt - th_ <= 2.0:
                        banners.append(f"HIT {th_:.2f} s  {text}")
            if "events" in show:
                banners += [f"{kind} {who} p={p:.2f}" for kind, who, a, b, p in events if a <= tt <= b + 1.0]
            for r_, text in enumerate(banners[:4]):
                y = img.shape[0] - 20 - 34 * r_
                cv2.putText(img, text, (16, y), _FONT, 0.75, (0, 0, 0), 5, cv2.LINE_AA)
                cv2.putText(img, text, (16, y), _FONT, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
            if "clock" in show:
                cv2.putText(img, f"{tt:7.2f} s  {track.camera}", (16, 36), _FONT, 0.9, (0, 0, 0), 5, cv2.LINE_AA)
                cv2.putText(img, f"{tt:7.2f} s  {track.camera}", (16, 36), _FONT, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
            fr = av.VideoFrame.from_ndarray(np.ascontiguousarray(img[:stream.height, :stream.width]), format="bgr24")
            for pkt in stream.encode(fr):
                container.mux(pkt)
            rows.append(row)
            n += 1
    finally:
        if container is not None:
            for pkt in stream.encode():
                container.mux(pkt)
            container.close()
    if rows:
        with open(out_path.with_suffix(".csv"), "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
    return dict(frames=n, video=str(out_path), csv=str(out_path.with_suffix(".csv")) if rows else None)
