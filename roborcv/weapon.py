"""Weapon speed from fight audio: a speed timeline per weapon, the speed lost at each hit, spin-ups.

A spinning weapon sounds as a family of tones at multiples of one fundamental, and the fundamental
is proportional to weapon speed. Nothing here needs the tooth count: every result is a frequency in
Hz or a ratio of two frequencies of the same weapon.

Steps
  1. salience: for every candidate fundamental and every 20 ms, how much of a harmonic family
     stands above the local spectral floor.
  2. track: the best path through the salience. Speed may fall at once (a hit) but climbs only at a
     motor-limited rate, and the tone may vanish (an "off" state). The path's harmonics are then
     erased from the spectrum and a second path is tracked, so two weapons can sound at once.
  3. identity: path pieces are joined into weapons by their full-speed (plateau) frequency.
  4. hit_drop: speed just before a hit and just after it. The first clean frames after an impact come
     some tenths of a second late, so the after value is the climb that follows, fitted and
     extrapolated back to the drop time.
  5. spin_ups: every climb to a plateau, fitted with f = P - (P - f_start) exp(-(t - t_start) / tau).

Which robot owns which weapon is not decided here: weapons are labelled A, B by loudness.
families() gives ask.attribute() what it needs to settle that across fights.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage, optimize, signal

from .uncertainty import Quantity

RATE = 16000          # Hz: harmonics up to 3 kHz are used, 16 kHz keeps the transform small
NFFT = 2048           # 128 ms window: 7.8 Hz bins separate the harmonics of a 45 Hz fundamental
HOP = 320             # 20 ms
F0_MIN, F0_MAX = 45.0, 700.0    # fundamentals searched, Hz (2700 to 42000 rev/min at one cycle per turn)
F_TOP = 3000.0        # harmonics above this are not used
MAX_RISE_HZ_S = 600.0 # fastest climb of the fundamental a motor can give (a 3 lb weapon: 350 Hz in 1 s)
MIN_SALIENCE = 12.0   # salience (see _salience) above which a family counts as heard; noise peaks reach about 11
GAP_S = 0.07          # frames closer than this to a drop mix the tone before and after (half a window)


# ---------------------------------------------------------------- 1. salience

def _whitened(x: np.ndarray, rate: int, t0: float):
    """Short-time spectrum as level above the local floor in frequency, 0 to 30 dB. -> f, t, L[f, t]"""
    if rate != RATE:
        x = signal.resample_poly(x, RATE, rate)
    f, t, Z = signal.stft(x, fs=RATE, nperseg=NFFT, noverlap=NFFT - HOP, boundary=None, padded=False)
    keep = f <= F_TOP + 50
    L = 20 * np.log10(np.abs(Z[keep]) + 1e-9)
    L = np.clip(L - ndimage.median_filter(L, size=(41, 1), mode="nearest"), 0, 30)
    return f[keep], t + t0, L.astype(np.float32)


def _harmonics(f0: np.ndarray) -> np.ndarray:
    """Number of harmonics of each candidate below F_TOP (at most 12)."""
    return np.minimum(12, (F_TOP / f0).astype(int))


def _salience(L: np.ndarray, df: float, f0: np.ndarray) -> np.ndarray:
    """S[f0, t] = sum over harmonics h of (level at h f0 - level halfway to the harmonic below),
    divided by sqrt(number of harmonics). The halfway term cancels the noise and marks down a
    candidate at twice the true fundamental (whose halfway points are the odd harmonics); the square
    root marks down one at half the true fundamental (half of its harmonics are missing)."""
    Lm = ndimage.maximum_filter1d(L, size=3, axis=0)
    nh = _harmonics(f0)
    S = np.zeros((len(f0), L.shape[1]), np.float32)
    top = L.shape[0] - 1
    for h in range(1, 13):
        use = nh >= h
        on = np.clip(np.round(h * f0[use] / df).astype(int), 0, top)
        between = np.clip(np.round((h - 0.5) * f0[use] / df).astype(int), 0, top)
        S[use] += Lm[on] - Lm[between]
    return S / np.sqrt(nh)[:, None].astype(np.float32)


# ---------------------------------------------------------------- 2. tracking

def _viterbi(S: np.ndarray, df0: float, dt: float, switch: float = 40.0, drop: float = 12.0,
             move: float = 0.3) -> np.ndarray:
    """Best path through S[f0, t]; returns the f0 index per frame, -1 where the weapon is not heard.

    Per frame a path gains S - MIN_SALIENCE while on a fundamental and nothing while off. It may move
    up or down by at most MAX_RISE_HZ_S freely, fall any distance for a small cost (a hit), and go
    silent or come back anywhere for a larger one. A jump up is only possible through silence."""
    n_f, n_t = S.shape
    R = max(1, int(round(MAX_RISE_HZ_S * dt / df0)))
    gain = S - MIN_SALIENCE
    reach = -move * np.abs(np.arange(-R, R + 1.0)).astype(np.float32)   # a small cost per Hz moved steadies the path
    D = np.empty((n_t, n_f), np.float32)       # best score ending on each fundamental
    D_off = np.empty(n_t, np.float32)          # best score ending silent
    how = np.empty((n_t, n_f), np.int8)        # 0 moved within R, 1 fell, 2 came from silence
    D[0], D_off[0], how[0] = gain[:, 0] - switch, 0.0, 2
    for n in range(1, n_t):
        near = ndimage.grey_dilation(D[n - 1], structure=reach, mode="constant", cval=-1e9)
        fell = np.maximum.accumulate(D[n - 1][::-1])[::-1] - drop
        woke = np.full(n_f, D_off[n - 1] - switch, np.float32)
        opts = np.stack([near, fell, woke])
        how[n] = np.argmax(opts, axis=0)
        D[n] = opts[how[n], np.arange(n_f)] + gain[:, n]
        D_off[n] = max(D_off[n - 1], D[n - 1].max() - switch)
    path = np.full(n_t, -1)
    j = int(np.argmax(D[-1])) if D[-1].max() > D_off[-1] else -1
    for n in range(n_t - 1, -1, -1):
        path[n] = j
        if n == 0:
            break
        if j < 0:
            if D_off[n] != D_off[n - 1]:                      # silence began here
                j = int(np.argmax(D[n - 1]))
        elif how[n, j] == 0:
            lo = max(0, j - R)
            k = np.arange(lo, min(n_f, j + R + 1))
            j = int(k[np.argmax(D[n - 1, k] - move * np.abs(k - j))])
        elif how[n, j] == 1:
            j = j + int(np.argmax(D[n - 1, j:]))
        else:
            j = -1
    return path


def _refine(L: np.ndarray, df: float, f0: np.ndarray):
    """Per frame: the fundamental from every harmonic that stands out, each located to a fraction of
    a bin, combined by least squares (a harmonic h measures h times finer). -> f, sd, harmonic levels"""
    n_t = L.shape[1]
    f, sd = np.full(n_t, np.nan), np.full(n_t, np.nan)
    lev = np.zeros((12, n_t), np.float32)
    for n in np.nonzero(np.isfinite(f0))[0]:
        col, hs, fh, w = L[:, n], [], [], []
        for h in range(1, int(_harmonics(np.array([f0[n]]))[0]) + 1):
            c = int(round(h * f0[n] / df))
            i = c - 2 + int(np.argmax(col[c - 2:c + 3])) if 2 <= c < len(col) - 3 else 0
            if i < 1 or i > len(col) - 2:
                continue
            lev[h - 1, n] = col[i]
            if col[i] < 8.0:                                   # dB above the floor
                continue
            a, b, c2 = col[i - 1], col[i], col[i + 1]
            den = a - 2 * b + c2
            pos = (i + (float(np.clip(0.5 * (a - c2) / den, -0.5, 0.5)) if den < 0 else 0.0)) * df
            if abs(pos / h - f0[n]) > max(2.0, 0.02 * f0[n]):  # some other tone
                continue
            hs.append(h); fh.append(pos)
            w.append(1.0 / max(0.05 * df, 0.5 * df / np.sqrt(10 ** (b / 10))) ** 2)
        if not hs:
            continue
        hs, fh, w = np.array(hs, float), np.array(fh), np.array(w)
        den = np.sum(w * hs ** 2)
        f[n] = np.sum(w * hs * fh) / den
        formal = 1.0 / np.sqrt(den)
        scatter = np.sqrt(np.sum(w * (fh - hs * f[n]) ** 2) / (max(len(hs) - 1, 1) * den)) if len(hs) > 1 else 0.0
        sd[n] = max(formal, scatter)
    return f, sd, lev


def _erase(L: np.ndarray, df: float, f0: np.ndarray, dt: float) -> np.ndarray:
    """Copy of L without the harmonics of a tracked fundamental (NaN = nothing to erase). A tone that
    moves during the 128 ms window is smeared, more so at high harmonics; the gap follows that."""
    L = L.copy()
    ok = np.isfinite(f0)
    rate = np.zeros(len(f0))
    if ok.sum() > 2:
        rate[ok] = np.abs(np.gradient(f0[ok])) / dt             # Hz/s between heard frames
    for n in np.nonzero(ok)[0]:
        for h in range(1, int(F_TOP / f0[n]) + 1):
            c = int(round(h * f0[n] / df))
            w = 2 + int(min(h * rate[n], 400.0) * NFFT / RATE / 2 / df)
            L[max(0, c - w):c + w + 1, n] = 0.0
    return L


# ---------------------------------------------------------------- 3. timelines

@dataclass
class WeaponTimeline:
    label: str                  # "A" = heard longest; the owner robot is not known from one fight
    t: np.ndarray               # s, fight clock
    f: np.ndarray               # Hz, fundamental; NaN where the weapon is not heard
    f_sd: np.ndarray            # Hz, 1-sigma per frame
    conf: np.ndarray            # 0 to 1: how clearly the family stands out in that frame
    plateau_hz: float           # full speed: the level the weapon keeps returning to
    profile: np.ndarray = field(default_factory=lambda: np.zeros(12))   # mean level of each harmonic, dB

    @property
    def heard(self) -> np.ndarray:
        return np.isfinite(self.f)

    @property
    def seconds_on(self) -> float:
        return float(self.heard.sum() * (self.t[1] - self.t[0])) if len(self.t) > 1 else 0.0


def _plateau(f: np.ndarray) -> float:
    """Full speed: the top of the speeds held (climbs, sags and spin-downs lie below)."""
    f = f[np.isfinite(f)]
    return float(np.median(f[f >= np.percentile(f, 75)])) if f.size else float("nan")


def timelines(x: np.ndarray, rate: int, t0: float = 0.0, n_max: int = 2, min_on_s: float = 3.0) -> list[WeaponTimeline]:
    """Speed timeline of each weapon heard in the audio (at most n_max). t0 = time of the first sample."""
    fb, t, L = _whitened(x, rate, t0)
    df, dt = float(fb[1] - fb[0]), HOP / RATE
    grid = np.arange(F0_MIN, F0_MAX, 1.0)
    paths = []
    for _ in range(n_max):
        S = _salience(L, df, grid)
        idx = _viterbi(S, 1.0, dt)
        f, sd, lev = _refine(L, df, np.where(idx >= 0, grid[np.clip(idx, 0, None)], np.nan))
        s = np.where(idx >= 0, S[np.clip(idx, 0, None), np.arange(len(t))], 0.0)
        s[~np.isfinite(f)] = 0.0
        paths.append(dict(f=f, sd=sd, lev=lev, s=s))
        L = _erase(L, df, f, dt)
    out = []
    for p in _weapons(paths, dt):
        if np.isfinite(p["f"]).sum() * dt < min_on_s:
            continue
        on = np.isfinite(p["f"])
        out.append(WeaponTimeline("", t, p["f"], p["sd"], np.clip(p["s"] / 12.0, 0, 1), _plateau(p["f"]),
                                  p["lev"][:, on].mean(axis=1)))
    out.sort(key=lambda w: -w.seconds_on)
    for k, w in enumerate(out):
        w.label = "AB"[k] if k < 2 else str(k)
    return out


def _pieces(paths: list[dict], dt: float) -> list[dict]:
    """Cut every path where the tone is lost or falls by more than 4% between frames. Within a piece
    the speed moves smoothly, so a piece is one weapon. A piece that holds within 2.5% of its top
    speed for 0.6 s has reached a plateau."""
    out = []
    for k, p in enumerate(paths):
        f = p["f"]
        ok = np.isfinite(f)
        cut = np.ones(len(f), bool)                               # True where a new piece starts
        cut[1:] = ~ok[:-1] | (f[1:] < 0.96 * f[:-1])
        starts = np.nonzero(ok & cut)[0]
        for a in starts:
            b = a + 1
            while b < len(f) and ok[b] and not cut[b]:
                b += 1
            if b - a < 5:
                continue
            g = f[a:b]
            top = np.percentile(g, 90)
            level = np.abs(g / top - 1) < 0.025
            out.append(dict(path=k, a=a, b=b, top=top, f_start=g[0], level_s=level.sum() * dt,
                            plateau=float(np.median(g[level])) if level.sum() * dt >= 0.6 else np.nan, weapon=-1))
    return sorted(out, key=lambda q: q["a"])


def _weapons(paths: list[dict], dt: float, n_max: int = 2, tol: float = 0.13, join_s: float = 1.5) -> list[dict]:
    """Join path pieces into weapons. A path follows whichever family is loudest, so it can hop from
    one weapon to another; what identifies a weapon is the plateau it returns to.

    1. Pieces with a plateau are grouped by plateau frequency (within tol; two pieces heard at the same
       time are never the same weapon).
    2. A group that begins right after another group's piece ends, lower, and after which the other is
       never heard again, is the same weapon running slower (damaged or throttled), and is merged.
    3. The n_max groups with the most plateau time are the weapons.
    4. Every other piece (a climb cut short by the next hit, a sag) joins the weapon whose piece ends
       or starts within join_s of it, if it stays below that weapon's plateau."""
    pcs = _pieces(paths, dt)
    n_t = len(paths[0]["f"])

    def overlap(p, q):
        return min(p["b"], q["b"]) - max(p["a"], q["a"])

    groups: list[list[dict]] = []
    for p in sorted((q for q in pcs if np.isfinite(q["plateau"])), key=lambda q: -q["level_s"]):
        for g in groups:
            if abs(np.log(p["plateau"] / g[0]["plateau"])) < tol and all(overlap(p, q) < 0.5 / dt for q in g):
                g.append(p)
                break
        else:
            groups.append([p])
    groups.sort(key=lambda g: -max(q["plateau"] for q in g))
    for i, g in enumerate(groups):                                # step 2, from the fastest group down
        for h in groups[i + 1:]:
            if not g or not h:
                continue
            first = min(h, key=lambda q: q["a"])
            before = [q for q in g if 0 <= first["a"] - q["b"] <= join_s / dt]
            if before and all(q["a"] < first["a"] for q in g):
                g.extend(h)
                h.clear()
    groups = sorted((g for g in groups if g), key=lambda g: -sum(q["level_s"] for q in g))[:n_max]
    groups = [g for g in groups if sum(q["level_s"] for q in g) >= 2.0]
    for k, g in enumerate(groups):
        for q in g:
            q["weapon"] = k
    tops = [max(q["plateau"] for q in g) for g in groups]
    changed = True
    while changed:                                                # step 4, repeated so chains of short climbs attach
        changed = False
        for p in pcs:
            if p["weapon"] >= 0:
                continue
            best = None
            for q in pcs:
                k = q["weapon"]
                if k < 0 or p["top"] > 1.1 * tops[k]:
                    continue
                gap = max(p["a"] - q["b"], q["a"] - p["b"])
                if 0 <= gap <= join_s / dt and (best is None or gap < best[0]):
                    if all(overlap(p, r) <= 0 for r in pcs if r["weapon"] == k):
                        best = (gap, k)
            if best:
                p["weapon"], changed = best[1], True
    out = []
    for k in range(len(groups)):
        w = dict(f=np.full(n_t, np.nan), sd=np.full(n_t, np.nan), s=np.zeros(n_t), lev=np.zeros((12, n_t), np.float32))
        for p in pcs:
            if p["weapon"] == k:
                src, sl = paths[p["path"]], slice(p["a"], p["b"])
                better = src["s"][sl] > w["s"][sl]
                for key in ("f", "sd", "s"):
                    w[key][sl] = np.where(better, src[key][sl], w[key][sl])
                w["lev"][:, sl] = np.where(better, src["lev"][:, sl], w["lev"][:, sl])
        out.append(w)
    return out
