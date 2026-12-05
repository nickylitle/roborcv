"""Weapon tones from fight audio: tonal peak tracking with per-point frequency uncertainty.

A spinning weapon produces a strong tone at the tooth-pass frequency (rpm * teeth / 60) and its
harmonics. Peaks are picked per short-time spectrum, refined to sub-bin frequency, linked over time
into tracks, and grouped into harmonic families. RPM needs the tooth count (robots.yaml); without
it the frequency track is kept and RPM is reported for plausible tooth counts.

AAC at 128 to 192 kbps (BrettZone proxies / originals) keeps everything below about 15 kHz, far
above the frequencies used here.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage, signal


@dataclass
class ToneTrack:
    t: np.ndarray            # seconds (same clock as the audio t0 given)
    f: np.ndarray            # Hz
    f_sd: np.ndarray         # Hz, 1-sigma per point
    snr_db: np.ndarray
    group: int = -1          # harmonic family id
    harmonic: int = 1        # multiple of the family fundamental

    @property
    def start(self) -> float:
        return float(self.t[0])

    @property
    def end(self) -> float:
        return float(self.t[-1])

    @property
    def duration(self) -> float:
        return self.end - self.start

    def end_trend(self, span_s: float = 1.0) -> float:
        """Relative frequency slope (1/s) over the last span_s: negative = spinning down."""
        m = self.t >= self.end - span_s
        if m.sum() < 3:
            return 0.0
        p = np.polyfit(self.t[m] - self.t[m][0], np.log(self.f[m]), 1)
        return float(p[0])

    def rpm(self, teeth: int) -> np.ndarray:
        return self.f * 60.0 / teeth


@dataclass
class Spectrogram:
    f: np.ndarray
    t: np.ndarray
    db: np.ndarray
    rate: int
    meta: dict = field(default_factory=dict)


def spectrogram(x: np.ndarray, rate: int, t0: float = 0.0, nperseg: int = 8192, hop: int = 2048,
                fmax: float = 8000.0) -> Spectrogram:
    f, t, Z = signal.stft(x, fs=rate, window="hann", nperseg=nperseg, noverlap=nperseg - hop,
                          boundary=None, padded=False)
    keep = f <= fmax
    db = 20 * np.log10(np.abs(Z[keep]) + 1e-9)
    return Spectrogram(f[keep], t + t0, db, rate)


def pick_peaks(spec: Spectrogram, fmin: float = 60.0, fmax: float = 6000.0, prom_db: float = 12.0,
               max_peaks: int = 10, floor_bins: int = 61):
    """Per frame: list of (freq_hz, freq_sd_hz, snr_db)."""
    db = spec.db
    floor = ndimage.median_filter(db, size=(floor_bins, 1), mode="nearest")
    ex = db - floor
    df = spec.f[1] - spec.f[0]
    band = (spec.f >= fmin) & (spec.f <= fmax)
    out = []
    for j in range(db.shape[1]):
        col = ex[:, j]
        cand = np.nonzero(band[1:-1] & (col[1:-1] > prom_db) & (col[1:-1] >= col[:-2]) & (col[1:-1] >= col[2:]))[0] + 1
        if cand.size > max_peaks:
            cand = cand[np.argsort(col[cand])[::-1][:max_peaks]]
        pk = []
        for i in cand:
            a, b, c = db[i - 1, j], db[i, j], db[i + 1, j]
            den = a - 2 * b + c
            delta = 0.5 * (a - c) / den if den < 0 else 0.0
            delta = float(np.clip(delta, -0.5, 0.5))
            snr_lin = 10 ** (col[i] / 10)
            sd = max(0.02 * df, df * 0.5 / np.sqrt(snr_lin))
            pk.append((spec.f[i] + delta * df, sd, float(col[i])))
        out.append(pk)
    return out


def link_tracks(spec: Spectrogram, peaks, max_rel_jump: float = 0.035, max_gap: int = 2,
                min_len_s: float = 0.6) -> list[ToneTrack]:
    active: list[dict] = []
    done: list[dict] = []
    for j, pk in enumerate(peaks):
        used = set()
        for tr in sorted(active, key=lambda a: -len(a["f"])):      # longest tracks pick first
            f_last = tr["f"][-1]
            # predict with the track's own slope so crossing tones keep their identities
            if len(tr["f"]) >= 3:
                slope = (tr["f"][-1] - tr["f"][-3]) / 2.0
                f_pred = f_last + slope * (1 + tr["gap"])
            else:
                f_pred = f_last
            best, bd = None, None
            for k, (f, sd, snr) in enumerate(pk):
                if k in used:
                    continue
                d = abs(f - f_pred) / f_pred
                if d <= max_rel_jump * (1 + tr["gap"]) and (bd is None or d < bd):
                    best, bd = k, d
            if best is not None:
                f, sd, snr = pk[best]
                used.add(best)
                tr["t"].append(spec.t[j]); tr["f"].append(f); tr["sd"].append(sd); tr["snr"].append(snr)
                tr["gap"] = 0
            else:
                tr["gap"] += 1
        still = []
        for tr in active:
            (done if tr["gap"] > max_gap else still).append(tr)
        active = still
        for k, (f, sd, snr) in enumerate(pk):
            if k not in used:
                active.append(dict(t=[spec.t[j]], f=[f], sd=[sd], snr=[snr], gap=0))
    done += active
    tracks = [ToneTrack(np.array(d["t"]), np.array(d["f"]), np.array(d["sd"]), np.array(d["snr"]))
              for d in done if d["t"][-1] - d["t"][0] >= min_len_s]
    return sorted(tracks, key=lambda x: x.start)


def group_harmonics(tracks: list[ToneTrack], tol: float = 0.02, max_h: int = 8) -> list[ToneTrack]:
    """Assign harmonic families: tracks overlapping in time whose frequency ratio is an integer."""
    gid = 0
    for i, a in enumerate(tracks):
        if a.group >= 0:
            continue
        a.group, a.harmonic = gid, 1
        for b in tracks[i + 1:]:
            if b.group >= 0:
                continue
            lo, hi = max(a.start, b.start), min(a.end, b.end)
            if hi - lo < 0.3:
                continue
            ma = (a.t >= lo) & (a.t <= hi)
            mb = (b.t >= lo) & (b.t <= hi)
            fa, fb = np.median(a.f[ma]), np.median(b.f[mb])
            r = fb / fa
            n = round(r)
            if 2 <= n <= max_h and abs(r - n) / n < tol:
                b.group, b.harmonic = gid, n
            elif 2 <= round(1 / r) <= max_h and abs(1 / r - round(1 / r)) / round(1 / r) < tol:
                b.group, b.harmonic = gid, 1
                a.harmonic = round(1 / r)
        gid += 1
    return tracks


def is_background_tone(tr: ToneTrack, mains_hz: float = 60.0) -> bool:
    """Electrical hum (multiples of the 60 Hz mains) and other perfectly steady lines are not weapons:
    a weapon tone sags at every hit and ramps on spin-up."""
    f = float(np.median(tr.f))
    steady = float(np.std(tr.f)) < max(0.8, 0.002 * f)
    k = round(f / mains_hz)
    near_mains = k >= 1 and abs(f - k * mains_hz) < 1.5
    return steady and (near_mains or tr.duration > 20.0)


def weapon_tones(x: np.ndarray, rate: int, t0: float = 0.0, **kw) -> tuple[Spectrogram, list[ToneTrack]]:
    spec = spectrogram(x, rate, t0)
    tracks = [tr for tr in link_tracks(spec, pick_peaks(spec, **kw)) if not is_background_tone(tr)]
    return spec, group_harmonics(tracks)


def spin_down_events(tracks: list[ToneTrack], min_duration_s: float = 3.0, slope_thresh: float = -0.15):
    """Long tones that end while falling in frequency: candidate 'weapon stopped' times."""
    ev = []
    for tr in tracks:
        if tr.harmonic != 1 or tr.duration < min_duration_s:
            continue
        s = tr.end_trend()
        if s < slope_thresh:
            ev.append(dict(t=tr.end, f_last=float(tr.f[-1]), slope=s, group=tr.group))
    return ev
