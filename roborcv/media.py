"""Video and audio access with true per-frame timestamps (PyAV), streaming from URLs or local files.

Nothing is written to disk when reading from a URL. `temp_copy` exists for flaky connections:
it downloads to a temporary file and deletes it on exit, even if processing fails.
"""
from __future__ import annotations

import contextlib
import datetime as dt
import itertools
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

_FNAME_TS = re.compile(r"(\d{4})-(\d{2})-(\d{2})_(\d{2})-(\d{2})-(\d{2})\.(\d{1,6})")


def filename_start_unix(name: str) -> float | None:
    """Recording start time encoded in a BrettZone file name, e.g. 'Cage-6-Blue-2026-12-05_18-37-47.283.mp4'.

    The timestamps line up with fight start times in UTC (checked on 2026-12-05 footage).
    """
    m = _FNAME_TS.search(Path(name).name)
    if not m:
        return None
    y, mo, d, h, mi, s, frac = m.groups()
    t = dt.datetime(int(y), int(mo), int(d), int(h), int(mi), int(s), tzinfo=dt.timezone.utc)
    return t.timestamp() + float("0." + frac)


@dataclass
class VideoInfo:
    width: int
    height: int
    fps: float
    duration: float
    frames: int
    has_audio: bool
    audio_rate: int | None


_HW = {"device": None, "resolved": False}
DECODER = {"used": "software"}           # what this process's last full decode ran on (for the log)


def _hw_device() -> str | None:
    """The hardware video decoder to use (NVIDIA first, then Windows' generic D3D11, Intel, Apple,
    Linux VAAPI), or None for software. ROBORCV_HWDEC=0 turns it off. Decided once per process."""
    if not _HW["resolved"]:
        _HW["resolved"] = True
        if os.environ.get("ROBORCV_HWDEC", "1") != "0":
            try:
                from av.codec.hwaccel import hwdevices_available
                avail = set(hwdevices_available())
                _HW["device"] = next((d for d in ("cuda", "d3d11va", "qsv", "videotoolbox", "vaapi") if d in avail), None)
            except Exception:  # noqa: BLE001 (old PyAV without hardware decoding)
                _HW["device"] = None
    return _HW["device"]


def _open(src: str | os.PathLike, hw: bool = False):
    import av
    opts = {"timeout": "15000000", "reconnect": "1", "reconnect_streamed": "1"} if str(src).startswith("http") else {}
    dev = _hw_device() if hw else None
    if dev:
        try:
            from av.codec.hwaccel import HWAccel
            return av.open(str(src), options=opts, hwaccel=HWAccel(device_type=dev, allow_software_fallback=True))
        except Exception:  # noqa: BLE001 (no usable device here: software from now on)
            _HW["device"] = None
    return av.open(str(src), options=opts)


_INFO: dict = {}


def video_info(src: str | os.PathLike) -> VideoInfo:
    """Size, rate, length and audio of a video. A URL's answer is kept for the process (each 4K hit
    window asks again, and opening the remote file costs about a second)."""
    if str(src).startswith("http") and str(src) in _INFO:
        return _INFO[str(src)]
    info = _video_info(src)
    if str(src).startswith("http"):
        _INFO[str(src)] = info
    return info


def _video_info(src: str | os.PathLike) -> VideoInfo:
    with contextlib.closing(_open(src)) as c:
        v = c.streams.video[0]
        a = c.streams.audio[0] if c.streams.audio else None
        dur = float(v.duration * v.time_base) if v.duration else float(c.duration / 1e6 if c.duration else 0)
        fps = float(v.average_rate) if v.average_rate else 0.0
        return VideoInfo(v.codec_context.width, v.codec_context.height, fps, dur, int(v.frames or 0),
                         a is not None, a.rate if a else None)


_KEPT: dict = {}      # (source, hardware) -> a container left open for the next window of the same file


def close_kept() -> None:
    """Close the containers iter_frames(keep=True) left open."""
    while _KEPT:
        _KEPT.popitem()[1].close()


def iter_frames(src: str | os.PathLike, t_start: float | None = None, t_end: float | None = None,
                scale: float = 1.0, step: int = 1, roi: tuple[int, int, int, int] | None = None,
                keyframes_only: bool = False, keep: bool = False) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (timestamp_s, BGR frame) with the container's own timestamps (not frame index / fps).

    roi = (x, y, w, h) in full-resolution pixels, applied before scaling. keyframes_only decodes just
    the keyframes (every 0.5 s in BrettZone proxies): enough for background models, ~30x faster.
    keep: leave the container open for the next call on the same source, which seeks in it (opening a
    remote 4K file costs about a second a hit window; the frames are the same). close_kept() ends it.
    """
    import cv2
    hw = _hw_device() is not None and not keyframes_only
    key = (str(src), hw)
    c = _KEPT.pop(key, None) if keep and not keyframes_only else None
    reused = c is not None
    c = c if reused else _open(src, hw=hw)
    keep_open = False
    try:
        v = c.streams.video[0]
        if not reused:                      # set once, before the decoder opens
            v.thread_type = "AUTO"
        if keyframes_only:
            v.codec_context.skip_frame = "NONKEY"
        if (t_start is not None and t_start > 0) or reused:
            c.seek(int(max(t_start or 0.0, 0.0) / v.time_base), stream=v, backward=True, any_frame=False)
        k = 0
        frames = c.decode(v)
        if hw:
            # a hardware decoder that opens but cannot decode this stream: start again in software
            try:
                first = next(frames)
            except StopIteration:
                return
            except Exception:  # noqa: BLE001
                c.close()
                _HW["device"] = None
                yield from iter_frames(src, t_start, t_end, scale, step, roi, keyframes_only, keep)
                return
            DECODER["used"] = _HW["device"] if v.codec_context.is_hwaccel else "software"
            frames = itertools.chain([first], frames)
        for fr in frames:
            if fr.pts is None:
                continue
            t = float(fr.pts * v.time_base)
            if t_start is not None and t < t_start:
                continue
            if t_end is not None and t > t_end:
                break
            k += 1
            if (k - 1) % step:
                continue
            img = fr.to_ndarray(format="bgr24")
            if roi is not None:
                x, y, w, h = roi
                img = img[y:y + h, x:x + w]
            if scale != 1.0:
                img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            yield t, img
        keep_open = keep and not keyframes_only
    except GeneratorExit:                   # the caller stopped reading: the container is still good
        keep_open = keep and not keyframes_only
        raise
    finally:
        if keep_open:
            _KEPT[key] = c
        else:
            c.close()


def sample_frames(src: str | os.PathLike, times: list[float], scale: float = 1.0) -> list[tuple[float, np.ndarray]]:
    """One decoded frame at (or just after) each requested time. Each needs a seek, so keep the list short."""
    import cv2
    out = []
    c = _open(src)
    try:
        v = c.streams.video[0]
        for ts in times:
            c.seek(int(max(ts, 0) / v.time_base), stream=v, backward=True, any_frame=False)
            for fr in c.decode(v):
                if fr.pts is None:
                    continue
                t = float(fr.pts * v.time_base)
                if t >= ts:
                    img = fr.to_ndarray(format="bgr24")
                    if scale != 1.0:
                        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                    out.append((t, img))
                    break
    finally:
        c.close()
    return out


def read_audio(src: str | os.PathLike, t_start: float | None = None, t_end: float | None = None,
               rate: int | None = None) -> tuple[int, np.ndarray, float]:
    """Decode the audio track to mono float32. Returns (rate, samples, t0 of the first sample)."""
    import av
    c = _open(src)
    try:
        a = c.streams.audio[0]
        sr = rate or a.rate
        rs = av.AudioResampler(format="flt", layout="mono", rate=sr)
        if t_start:
            c.seek(int(t_start / a.time_base), stream=a, backward=True)
        chunks, t0 = [], None
        for fr in c.decode(a):
            if fr.pts is None:
                continue
            t = float(fr.pts * a.time_base)
            if t_end is not None and t > t_end:
                break
            for o in rs.resample(fr):
                arr = o.to_ndarray().reshape(-1)
                if t0 is None:
                    t0 = t
                chunks.append(arr)
        data = np.concatenate(chunks) if chunks else np.zeros(0, np.float32)
        if t_start and t0 is not None and t0 < t_start:
            cut = int(round((t_start - t0) * sr))
            data, t0 = data[cut:], t0 + cut / sr
        return sr, data.astype(np.float32), float(t0 or 0.0)
    finally:
        c.close()


@contextlib.contextmanager
def temp_copy(url: str, min_free_gb: float = 2.0, keep: bool = False, chunk: int = 1 << 20):
    """Download a URL to a temporary file and always delete it afterwards (unless keep=True)."""
    import requests
    tmpdir = Path(tempfile.mkdtemp(prefix="roborcv_"))
    free = shutil.disk_usage(tmpdir).free / 1e9
    if free < min_free_gb:
        shutil.rmtree(tmpdir, ignore_errors=True)
        raise OSError(f"only {free:.1f} GB free in {tmpdir}; need {min_free_gb} GB")
    path = tmpdir / Path(url.split("?")[0]).name
    try:
        with requests.get(url, stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(path, "wb") as fh:
                for part in r.iter_content(chunk):
                    fh.write(part)
        yield path
    finally:
        if not keep:
            shutil.rmtree(tmpdir, ignore_errors=True)


def remux_window(src: str | os.PathLike, t0: float, t1: float, out_path: str | os.PathLike) -> dict:
    """Copy the video packets covering [t0, t1] (file time) into a small MP4 without re-encoding.

    Starts at the keyframe before t0 so the clip decodes on its own. The clip's own timestamps may be
    rebased by the muxer, so the original time of its first frame is returned (and should be stored
    next to the clip): original_time = clip_time - clip_first_time + first_pts_s.
    """
    import av
    inp = _open(src)
    try:
        vin = inp.streams.video[0]
        inp.seek(int(max(t0, 0) / vin.time_base), stream=vin, backward=True, any_frame=False)
        out = av.open(str(out_path), "w", format="mp4")
        try:
            vout = out.add_stream_from_template(vin)
            first, last, n = None, None, 0
            for pkt in inp.demux(vin):
                if pkt.pts is None:
                    continue
                ts = float(pkt.pts * vin.time_base)
                if ts > t1 and pkt.is_keyframe:
                    break
                if ts > t1 + 0.05:
                    break
                if first is None:
                    if not pkt.is_keyframe:
                        continue
                    first = ts
                last = ts
                pkt.stream = vout
                out.mux(pkt)
                n += 1
        finally:
            out.close()
        return dict(first_pts_s=first, last_pts_s=last, packets=n)
    finally:
        inp.close()


def median_image(src: str | os.PathLike, t_start: float, t_end: float, n: int = 40) -> np.ndarray | None:
    """Per-pixel median of about n keyframes spread over [t_start, t_end]: the cage with the robots,
    smoke and people moving through it removed. Used for calibration."""
    frames, next_t = [], t_start
    step = max((t_end - t_start) / n, 0.5)
    for t, img in iter_frames(src, t_start, t_end, keyframes_only=True):
        if t >= next_t:
            frames.append(img)
            next_t = t + step
    if len(frames) < 5:
        return None
    return np.median(np.stack(frames), axis=0).astype(np.uint8)
