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
F_TOP = 2000.0        # harmonics above this are not used
MAX_RISE_HZ_S = 600.0 # fastest climb of the fundamental a motor can give (a 3 lb weapon: 350 Hz in 1 s)
MIN_SALIENCE = 9.0    # salience (see _salience) above which a family counts as heard; noise peaks reach about 11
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


def _salience(L: np.ndarray, df: float, f0: np.ndarray) -> np.ndarray:
    """S[f0, t] = sum over harmonics h of (level at h f0 - level halfway to the harmonic below),
    divided by sqrt(number of harmonics). The halfway term cancels the noise and marks down a
    candidate at twice the true fundamental (whose halfway points are the odd harmonics); the square
    root marks down one at half the true fundamental (half of its harmonics are missing)."""
    Lm = ndimage.maximum_filter1d(L, size=3, axis=0)
    nh = (F_TOP / f0).astype(int)                                # the same band for every candidate
    S = np.zeros((len(f0), L.shape[1]), np.float32)
    top = L.shape[0] - 1
    for h in range(1, int(nh.max()) + 1):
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
        for h in range(1, min(12, int(F_TOP / f0[n])) + 1):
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
    conf: np.ndarray            # 0 to 1: how far the family stands above the detection threshold (1 = 20 above)
    plateau_hz: float           # full speed: the level the weapon keeps returning to
    profile: np.ndarray = field(default_factory=lambda: np.zeros(12))   # mean level of each harmonic, dB

    @property
    def heard(self) -> np.ndarray:
        """Frames (n,) where the weapon is heard."""
        return np.isfinite(self.f)

    @property
    def seconds_on(self) -> float:
        """Total seconds the weapon is heard."""
        return float(self.heard.sum() * (self.t[1] - self.t[0])) if len(self.t) > 1 else 0.0


def _plateau(f: np.ndarray) -> float:
    """Full speed: the top of the speeds held (climbs, sags and spin-downs lie below)."""
    f = f[np.isfinite(f)]
    return float(np.median(f[f >= np.percentile(f, 75)])) if f.size else float("nan")


def timelines(x: np.ndarray, rate: int, t0: float = 0.0, n_max: int = 2, min_on_s: float = 3.0,
              t_from: float | None = None, t_to: float | None = None) -> list[WeaponTimeline]:
    """Speed timeline of each weapon heard in the audio (at most n_max). t0 = time of the first sample.
    t_from, t_to: only this span is searched (weapons do not spin before the fight starts, announcers
    talk, and a voice is a harmonic family too)."""
    fb, t, L = _whitened(x, rate, t0)
    keep = (t >= (-np.inf if t_from is None else t_from)) & (t <= (np.inf if t_to is None else t_to))
    t, L = t[keep], L[:, keep]
    if len(t) < 50:                                               # under a second of audio
        return []
    df, dt = float(fb[1] - fb[0]), HOP / RATE
    grid = np.arange(F0_MIN, F0_MAX, 1.0)
    paths, L0 = [], L
    for _ in range(n_max + 1):                                    # one path more than weapons wanted: a third family
        S = _salience(L, df, grid)                                # then has a path of its own
        idx = _viterbi(S, 1.0, dt)
        f, sd, lev = _refine(L, df, np.where(idx >= 0, grid[np.clip(idx, 0, None)], np.nan))
        s = np.where(idx >= 0, S[np.clip(idx, 0, None), np.arange(len(t))], 0.0)
        for q in paths:                                           # what is left of an erased family is not a new weapon
            r = f / q["f"]
            f[np.abs(r / np.round(np.clip(r, 0.5, None) * 2) * 2 - 1) < 0.04] = np.nan   # ratios 1/2, 1, 3/2, 2, ...
        s[~np.isfinite(f)] = 0.0
        paths.append(dict(f=f, sd=sd, lev=lev, s=s))
        L = _erase(L, df, f, dt)
    out = []
    for p in _weapons(paths, dt, n_max):
        _drop_visits(p["f"], L0, df)
        on = np.isfinite(p["f"])
        if on.sum() * dt < min_on_s:
            continue
        conf = np.clip((p["s"] - MIN_SALIENCE) / 20.0, 0, 1) * on
        out.append(WeaponTimeline("", t, p["f"], p["sd"], conf, _plateau(p["f"]), p["lev"][:, on].mean(axis=1)))
    out.sort(key=lambda w: -w.seconds_on)
    for k, w in enumerate(out):
        w.label = "AB"[k] if k < 2 else str(k)
    return out


def _drop_visits(f: np.ndarray, L: np.ndarray, df: float, hold: int = 25, back: int = 250) -> None:
    """A weapon is at one speed at a time. Where the track falls but the tone it left sounds on for
    0.5 s (two of its first four harmonics each 12 dB above the floor in most frames), the track has gone to
    another family: those frames are removed, up to its return to the old speed (within 3%) or 5 s."""
    i = np.nonzero(np.isfinite(f))[0]
    for a, b in zip(i[:-1], i[1:]):
        if not f[b] < 0.96 * f[a] or not np.isfinite(f[a]):
            continue
        rows = np.clip(np.round(np.arange(1, 5) * f[a] / df).astype(int), 2, L.shape[0] - 3)
        cols = np.arange(b + 4, min(b + 4 + hold, L.shape[1]))    # past the window that still holds the old tone
        lev = np.max([L[rows + k][:, cols] for k in (-1, 0, 1)], axis=0)
        if len(cols) == hold and np.sum(np.mean(lev >= 12.0, axis=1) > 0.7) >= 2:   # a climbing tone only crosses them
            later = np.arange(b, min(b + back, len(f)))
            home = later[np.abs(f[later] / f[a] - 1) < 0.03]
            f[b:(home[0] if home.size else later[-1] + 1)] = np.nan


def _pieces(paths: list[dict], dt: float) -> list[dict]:
    """Cut every path where the tone is lost or falls by more than 4% between frames, then chain runs
    that continue one another without a step (within 0.2 s and 3%), also from one path to the other:
    the two paths trade families when their loudness crosses. Within a piece the speed moves smoothly,
    so a piece is one weapon. A piece that holds within 2.5% of its top speed for 0.6 s has reached a
    plateau."""
    runs = []
    for k, p in enumerate(paths):
        f = p["f"]
        ok = np.isfinite(f)
        cut = np.ones(len(f), bool)                               # True where a new run starts
        cut[1:] = ~ok[:-1] | (f[1:] < 0.96 * f[:-1])
        for a in np.nonzero(ok & cut)[0]:
            b = a + 1
            while b < len(f) and ok[b] and not cut[b]:
                b += 1
            runs.append((int(a), int(b), k))
    runs.sort()
    chains: list[list[tuple]] = []
    for r in runs:
        f0 = paths[r[2]]["f"][r[0]]
        step = [abs(np.log(f0 / paths[c[-1][2]]["f"][c[-1][1] - 1])) if 0 <= r[0] - c[-1][1] <= 10 else 1.0
                for c in chains]
        chains[int(np.argmin(step))].append(r) if chains and min(step) < 0.03 else chains.append([r])
    out = []
    for c in chains:
        g = np.concatenate([paths[k]["f"][a:b] for a, b, k in c])
        if len(g) < 15:                                           # under 0.3 s: nothing to measure
            continue
        top = np.percentile(g, 90)
        level = np.abs(g / top - 1) < 0.025
        out.append(dict(runs=c, a=c[0][0], b=c[-1][1], top=top, f_start=g[0], f_end=g[-1], level_s=level.sum() * dt,
                        plateau=float(np.median(g[level])) if level.sum() * dt >= 0.6 else np.nan, weapon=-1))
    return sorted(out, key=lambda q: q["a"])


def _weapons(paths: list[dict], dt: float, n_max: int = 2, tol: float = 0.13, join_s: float = 1.5) -> list[dict]:
    """Join path pieces into weapons. A path follows whichever family is loudest, so it can hop from
    one weapon to another; what identifies a weapon is the plateau it returns to.

    1. Pieces with a plateau are grouped by plateau frequency: a piece joins the group whose piece
       nearest in time has the same plateau within tol (so a plateau that sags slowly with the battery
       stays one weapon). Two pieces heard at the same time are never the same weapon.
    2. Every other piece (a climb cut short by the next hit, a sag) joins the weapon whose piece ends
       or starts within join_s of it, if the weapon could have moved from one to the other: any
       fall, but a rise only at a motor's rate. Longer pieces choose first.
    3. A weapon that starts right after another's piece ends, lower, and after which the other is
       never heard again, is the same weapon running slower (damaged or throttled): merged. One heard
       beside the other for longer than the window that mixes both speeds of a fall is a second weapon.
    4. A weapon heard again after 10 s of silence, slower and only briefly, is a third family there.
    5. The n_max weapons heard longest are kept."""
    pcs = _pieces(paths, dt)
    n_t = len(paths[0]["f"])

    def overlap(p, q):
        return min(p["b"], q["b"]) - max(p["a"], q["a"])

    def can_follow(p, q):                                         # q after p, same weapon
        gap, r = (q["a"] - p["b"]) * dt, q["f_start"] / p["f_end"]
        if gap < 0.5 and min(abs(r - 2), abs(r - 3)) < 0.12:      # back up from half or a third: a tracking slip
            return False
        return q["f_start"] <= 1.05 * p["f_end"] + 0.25 * MAX_RISE_HZ_S * gap     # strict: a wrong join swaps weapons

    groups: list[list[dict]] = []
    for p in sorted((q for q in pcs if np.isfinite(q["plateau"])), key=lambda q: -q["level_s"]):
        best = None
        for g in groups:
            if any(overlap(p, q) > 0.5 / dt for q in g):
                continue
            near = min(g, key=lambda q: -overlap(p, q))           # nearest in time
            d = abs(np.log(p["plateau"] / near["plateau"]))
            if d < tol and (best is None or d < best[0]):
                best = (d, g)
        best[1].append(p) if best else groups.append([p])
    groups = [g for g in groups if sum(q["level_s"] for q in g) >= 2.0]
    for k, g in enumerate(groups):
        for q in g:
            q["weapon"] = k
    tops = [max(q["plateau"] for q in g) for g in groups]
    changed = True
    while changed:                                                # step 2, repeated so chains of short climbs attach
        changed = False
        for p in sorted(pcs, key=lambda q: q["a"] - q["b"]):
            if p["weapon"] >= 0:
                continue
            best = None
            for k in range(len(groups)):
                mine = [q for q in pcs if q["weapon"] == k]
                if p["top"] > 1.25 * tops[k] or any(overlap(p, q) > 0 for q in mine):
                    continue
                prev = max((q for q in mine if q["b"] <= p["a"]), key=lambda q: q["b"], default=None)
                nxt = min((q for q in mine if q["a"] >= p["b"]), key=lambda q: q["a"], default=None)
                if prev and not can_follow(prev, p) or nxt and not can_follow(p, nxt):
                    continue
                gap = min(p["a"] - prev["b"] if prev else 1e9, nxt["a"] - p["b"] if nxt else 1e9)
                if gap <= join_s / dt and (best is None or gap < best[0]):
                    best = (gap, k)
            if best:
                p["weapon"], changed = best[1], True
    ids = list(range(len(groups)))
    for k in sorted(ids, key=lambda k: -tops[k]):                 # step 3, from the fastest weapon down
        for j in ids:
            mine, other = ([q for q in pcs if q["weapon"] == i] for i in (k, j))
            if j == k or not mine or not other or tops[j] >= tops[k]:
                continue
            first = min(other, key=lambda q: q["a"])
            last = max(mine, key=lambda q: q["a"])
            if (last["a"] < first["a"] and -NFFT / HOP <= first["a"] - max(q["b"] for q in mine) <= join_s / dt
                    and can_follow(last, first)):
                for q in other:
                    q["weapon"] = k
    for k in ids:                                                 # a jump up inside one weapon: the shorter piece is wrong
        while True:                                               # (usually a moment at half the fundamental)
            mine = sorted((q for q in pcs if q["weapon"] == k), key=lambda q: q["a"])
            bad = next(((p, q) for p, q in zip(mine, mine[1:]) if not can_follow(p, q)), None)
            # a short lower piece between two at the same speed: the weapon never dropped
            dip = next((m for p, m, q in zip(mine, mine[1:], mine[2:]) if (m["b"] - m["a"]) * dt < 0.6
                        and m["top"] < 0.9 * p["f_end"] and q["f_start"] > 0.95 * p["f_end"]), None)
            if bad is None and dip is None:
                break
            (dip or min(bad, key=lambda q: q["b"] - q["a"]))["weapon"] = -1
    for k in ids:                                                 # back after 10 s of silence, slower and for under a
        mine = sorted((q for q in pcs if q["weapon"] == k), key=lambda q: q["a"])   # quarter of its time: a third family
        for i in range(1, len(mine)):
            late, on = mine[i:], sum(q["b"] - q["a"] for q in mine)
            if ((late[0]["a"] - max(q["b"] for q in mine[:i])) * dt > 10.0 and max(q["top"] for q in late) < 0.9 * tops[k]
                    and sum(q["b"] - q["a"] for q in late) < 0.25 * on):
                for q in late:
                    q["weapon"] = -1
                break
    out = []
    for k in ids:
        w = dict(f=np.full(n_t, np.nan), sd=np.full(n_t, np.nan), s=np.zeros(n_t), lev=np.zeros((12, n_t), np.float32))
        for p in pcs:
            if p["weapon"] == k:
                for a, b, path in p["runs"]:
                    for key in ("f", "sd", "s"):
                        w[key][a:b] = paths[path][key][a:b]
                    w["lev"][:, a:b] = paths[path]["lev"][:, a:b]
        out.append(w)
    return sorted(out, key=lambda w: -np.isfinite(w["f"]).sum())[:n_max]


# ---------------------------------------------------------------- 4. hits

def _climb(t, P, f1, tau):
    """Speed t seconds after it was f1: back towards the plateau P with time constant tau."""
    return P - (P - f1) * np.exp(-t / tau)


def _fit(t, f, rng, n, top):
    """Climb law fitted to a run, then n parameter draws from the covariance. f1 is the speed at t = 0,
    which may lie before or after the run, so the speed wanted is itself a fitted parameter. Frames
    20 ms apart share most of a 128 ms window, so their errors are not independent: the covariance is
    scaled up by the overlap. -> best (P, f1, tau), draws; (None, None) if it fails."""
    hi = 1.3 * max(top, f.max())
    bounds = ([f.min(), 0.0, 0.03], [hi, hi, 30.0])
    try:
        popt, pcov = optimize.curve_fit(_climb, t, f, p0=(f.max(), f[np.argmin(np.abs(t))], 0.5), bounds=bounds, maxfev=4000)
    except (RuntimeError, ValueError):
        return None, None
    pcov = pcov * (NFFT / HOP)
    if not np.all(np.isfinite(pcov)) or pcov[1, 1] > (0.05 * hi) ** 2:      # the run does not pin the speed at t = 0
        return None, None
    return popt, np.clip(rng.multivariate_normal(popt, pcov, n, method="svd"), *bounds)


def _drops(tl: WeaponTimeline, min_fall: float = 0.04, max_gap_s: float = 4.0):
    """Sudden falls of the fundamental: (index of the last frame before, index of the first after),
    also across a silence. A fall in several steps less than 0.3 s apart is one drop."""
    i = np.nonzero(tl.heard)[0]
    out: list[tuple[int, int]] = []
    for a, b in zip(i[:-1], i[1:]):
        if tl.f[b] < (1 - min_fall) * tl.f[a] and tl.t[b] - tl.t[a] <= max_gap_s:
            if out and tl.t[a] - tl.t[out[-1][1]] <= 0.3:
                a = out.pop()[0]
            out.append((int(a), int(b)))
    return out


def _run(tl: WeaponTimeline, j: int, step: int = 1, max_s: float = 3.0, gap_s: float = 0.5) -> np.ndarray:
    """Heard frames of the smooth run from frame j forwards (step 1) or backwards (-1), in time order:
    up to the next sudden fall, a silence longer than gap_s, or max_s."""
    dt = tl.t[1] - tl.t[0]
    out, e = [j], j
    while 0 <= e + step < len(tl.t) and abs(tl.t[e + step] - tl.t[j]) <= max_s and abs(e + step - out[-1]) * dt <= gap_s:
        e += step
        if tl.heard[e]:
            lo, hi = sorted((out[-1], e))
            if tl.f[hi] < 0.96 * tl.f[lo]:
                break
            out.append(e)
    return np.array(out[::step])


def _speed_at(tl: WeaponTimeline, idx: np.ndarray, td: np.ndarray, ref: float, near: float, rng, n: int):
    """Speed at the times td (all close to ref), extrapolated from the run idx, whose frame nearest
    to ref is at `near`. A run after ref that rises by 3% or more: the climb law, which also reaches
    back over a silence. Else a straight line through the 0.3 s next to `near` (0.3 s of a climb
    bends by under 1%). -> samples (None: too few frames, or a silence the climb law cannot be
    taken over), whether the climb law was tried."""
    t, f = tl.t[idx], tl.f[idx]
    if near > ref and len(idx) >= 15 and f[-5:].mean() > 1.03 * f[:5].mean():
        popt, draws = _fit(t - ref, f, rng, n, tl.plateau_hz)
        if popt is not None or near - ref > 0.15:
            return (None if popt is None else np.clip(_climb(td - ref, *draws.T), 0, None)), True
    m = np.abs(t - near) <= 0.3
    if m.sum() < 5:
        return None, False
    A = np.vander(t[m] - near, 2)
    coef = np.linalg.lstsq(A, f[m], rcond=None)[0]
    s2 = max(float(np.sum((f[m] - A @ coef) ** 2)) / (m.sum() - 2), float(np.median(tl.f_sd[idx][m])) ** 2)
    c = rng.multivariate_normal(coef, np.linalg.inv(A.T @ A) * s2 * (NFFT / HOP), n, method="svd")
    return c[:, 0] * (td - near) + c[:, 1], False


def _measure(tl: WeaponTimeline, a: int, b: int, t_hit: float | None = None, max_silence_s: float = 1.0,
             min_conf: float = 0.15, n: int = 400, seed: int = 0) -> dict:
    """Speed just before and just after a fall between frames a (last before) and b (first after).
    t_hit given: no sudden fall, the two sides are compared at t_hit. See hit_drop."""
    rng = np.random.default_rng(seed)
    sudden = t_hit is None
    t_lo, t_hi = float(tl.t[a]), float(tl.t[b])
    out = dict(weapon=tl.label, plateau_hz=tl.plateau_hz, status="ok", sudden=sudden, t_drop=(t_lo, t_hi))
    # the tone breaks at the impact: the drop is where the silence starts, give or take half a window
    td = rng.uniform(t_lo - GAP_S, t_lo + GAP_S, n) if sudden else np.full(n, t_hit)
    before, after = _run(tl, a, -1), _run(tl, b)
    if sudden:                                                     # frames next to the drop mix both speeds
        before, after = before[tl.t[before] <= t_lo - GAP_S], after[tl.t[after] >= t_hi + GAP_S]
    if len(before) < 5 or len(after) < 5:
        return dict(out, status=f"not heard {'before' if len(before) < 5 else 'after'} the hit")
    out["conf"] = float(min(np.median(tl.conf[before[-25:]]), np.median(tl.conf[after[:25]])))   # the weaker side decides
    if out["conf"] < min_conf:
        return dict(out, status="tone too weak around the hit")
    pre, _ = _speed_at(tl, before, td, t_lo, t_lo, rng, n)
    post, _ = _speed_at(tl, after, td, t_lo, t_hi, rng, n)
    silent = t_hi - t_lo
    stood = post is not None and np.percentile(post, 5) <= 0       # the climb reaches back to a standstill
    if pre is None or post is None and silent <= 0.15:
        return dict(out, status=f"not heard {'before' if pre is None else 'after'} the hit")
    out["climbing"] = bool(tl.f[before[-1]] > 1.03 * tl.f[before[max(-25, -len(before))]])   # still spinning up when hit
    if silent > 0.15 or stood:
        first = rng.normal(tl.f[b], tl.f_sd[b], n)
        if post is None or silent > max_silence_s or stood:
            pre, post = _speed_at(tl, before, np.full(n, t_lo), t_lo, t_lo, rng, n)[0], first
            why = (f"silent {silent:.1f} s after the hit" if silent > 0.15 else
                   "the climb after the hit reaches back to a standstill")
            out["status"] = f"unresolved: {why}, upper limit from the first speed heard again"
        else:                                                      # between the two bounds, a free climb more likely
            post = post + rng.uniform(0, 1, n) ** 2 * (first - post)
    if np.percentile(pre, 95) - np.percentile(pre, 5) > 0.1 * np.median(pre):
        return dict(out, status="speed before the hit not steady enough to measure")
    ratio = np.clip(post, 0, None) / pre
    note = f"weapon {tl.label}, plateau {tl.plateau_hz:.1f} Hz" + ", hit while climbing" * out["climbing"]
    if out["status"] != "ok":
        note += "; " + out["status"]
    r = float(np.median(ratio))
    if min(abs(r - 1 / 2), abs(r - 1 / 3)) < 0.03:                # the tracker can slip to half the fundamental
        note += "; ratio near 1/2 or 1/3: may be a tracking slip, check the spectrogram"
    q = lambda name, unit, v: Quantity(f"weapon_{tl.label}.{name}", unit, v, notes=note)   # noqa: E731
    out.update(speed_pre=q("speed_pre", "Hz", pre), speed_post=q("speed_post", "Hz", post),
               speed_ratio=q("speed_ratio", "-", ratio), ke_lost=q("ke_lost_fraction", "-", 1 - ratio ** 2))
    return out


def impacts(tl: WeaponTimeline, **kw) -> list[dict]:
    """Every sudden fall of one weapon's speed, measured as in hit_drop, whether or not the video saw
    a hit there (a weapon also bites the floor and the walls, and a video hit time can be the landing
    a second after the bite)."""
    return [_measure(tl, a, b, **kw) for a, b in _drops(tl)]


def hit_drop(tl: WeaponTimeline, t_hit: float, search_s: float = 0.3, **kw) -> dict:
    """Speed of one weapon just before and just after a hit at t_hit.

    The drop is the largest sudden fall starting within search_s of t_hit; with no sudden fall the two
    sides are compared at t_hit. Real drops start within -0.3 to +0.2 s of video hit times (7,261
    hit-weapons, roborcv_data/stats/drop_offsets.py); falls unrelated to the hit come about 0.1 per
    second, so the window is kept that narrow (it was -1.2 to +0.6 s: about three chance falls in it for
    each real one).
    Each side is the smooth run of the tone next to the drop, extrapolated to the drop time: before,
    a straight line through the last 0.3 s, which follows a weapon that is still spinning up; after,
    the climb law fitted to the climb that follows. The drop time is the last frame heard before the
    fall, give or take half a window.

    Where the tone is silent for more than 0.15 s after the impact, the weapon may have climbed freely
    through the silence (the climb law fitted to what follows: the lowest the speed can have been) or been held until
    it is heard again (the first speed heard: the highest). The after value is drawn between the two
    with weight u squared, u uniform: half the draws lie in the quarter next to the free climb. A
    silence longer than max_silence_s, or a climb that reaches back to a standstill (after any silence or
    none), leaves only the upper limit (status and notes start with "unresolved", as for the other hit numbers).
    Returns status "ok" with Quantity samples, or the reason the weapon could not be measured."""
    near = [(a, b) for a, b in _drops(tl) if t_hit - search_s <= tl.t[a] <= t_hit + search_s]
    if near:
        return _measure(tl, *min(near, key=lambda d: tl.f[d[1]] / tl.f[d[0]]), **kw)
    k = np.nonzero(tl.heard)[0]                                    # no sudden fall: frames either side of t_hit
    before, after = k[tl.t[k] <= t_hit], k[tl.t[k] > t_hit]
    if not before.size or not after.size or tl.t[after[0]] - tl.t[before[-1]] > 0.2:
        return dict(weapon=tl.label, plateau_hz=tl.plateau_hz, status="not heard around the hit", sudden=False)
    return _measure(tl, int(before[-1]), int(after[0]), t_hit, **kw)


# ---------------------------------------------------------------- 5. spin-ups

def spin_ups(tl: WeaponTimeline, min_gain: float = 1.25, max_s: float = 8.0, n: int = 400, seed: int = 0) -> list[dict]:
    """Every climb to a plateau: where the weapon is first heard, after each drop and after each
    silence. Fitted with f = P - (P - f_start) exp(-(t - t_start) / tau); a climb counts if the speed
    rises by min_gain, the run lasts two time constants, its last speed is above 0.93 P and the fit
    leaves less than 3% of P rms.

    tau_s: time constant. t90_s: time from rest to 90% of the plateau under that law (tau ln 10).
    t90_here_s: time this climb took from its own starting speed to 90%."""
    rng = np.random.default_rng(seed)
    k = np.nonzero(tl.heard)[0]
    if k.size < 10:
        return []
    starts = {int(k[0])} | {b for _, b in _drops(tl, max_gap_s=np.inf)}
    starts |= {int(j) for i, j in zip(k[:-1], k[1:]) if tl.t[j] - tl.t[i] > 0.3}
    out = []
    for j in sorted(starts):
        idx = _run(tl, j, max_s=max_s)
        if len(idx) < 15:
            continue
        idx = idx[int(np.argmin(tl.f[idx][:max(1, int(np.argmax(tl.f[idx])))])):]   # from the lowest speed before the top
        if out and tl.t[idx[0]] < out[-1]["t_end"]:                # the same climb, met again after a short silence
            continue
        t, f = tl.t[idx] - tl.t[idx[0]], tl.f[idx]
        if t[-1] < 1.0 or np.percentile(f, 90) < min_gain * f[0]:
            continue
        popt, draws = _fit(t, f, rng, n, 0.0)
        if popt is None or f[-5:].mean() < 0.93 * popt[0] or t[-1] < 2 * popt[2]:
            continue
        P, f1, tau = draws.T
        here = tau * np.log(np.clip((P - f1) / (0.1 * P), 1.0, None))
        rms = float(np.sqrt(np.mean((f - _climb(t, *popt)) ** 2)))
        if rms > 0.03 * popt[0]:                                   # not a plain spin-up (throttle moved, or a bad track)
            continue
        out.append(dict(weapon=tl.label, t_start=float(tl.t[idx[0]]), t_end=float(tl.t[idx[-1]]),
                        f_start_hz=float(f[0]), plateau_hz=float(popt[0]), fit_rms_hz=rms,
                        tau_s=Quantity("tau", "s", tau), t90_s=Quantity("t90", "s", tau * np.log(10.0)),
                        t90_here_s=Quantity("t90_here", "s", here)))
    return out


# ---------------------------------------------------------------- whole fight

@dataclass
class WeaponAnalysis:
    timelines: list[WeaponTimeline]
    hits: list[dict]             # per hit: dict(t=..., weapons=[hit_drop result per weapon])
    spinups: list[dict]
    impacts: list[dict] = field(default_factory=list)   # every sudden fall of every weapon; hit_t = its video hit or None
    loudness: list[dict] = field(default_factory=list)  # per weapon: loudness_evidence(), whose it may be


def shared_drops(hits: list[dict]) -> dict:
    """Two hits close together can share one drop: the numbers of the second one in the list get a note, so
    that the drop counts once. hits: as in WeaponAnalysis. -> {(weapon, t_drop): time of the hit that has it}"""
    taken: dict = {}
    for h in hits:
        for d in h["weapons"]:
            if not d["sudden"]:
                continue
            drop = d["weapon"], d["t_drop"]
            t = taken.get(drop)
            if t is None:
                taken[drop] = h["t"]
            elif "speed_ratio" in d:
                d["same_drop_as"] = t
                for q in ("speed_pre", "speed_post", "speed_ratio", "ke_lost"):
                    d[q].notes += f"; same drop as the hit at {t:.2f} s"
    return taken


def analyse(x: np.ndarray, rate: int, t0: float, hit_times=(), t_from: float | None = -1.0,
            t_to: float | None = None, tls: list[WeaponTimeline] | None = None) -> WeaponAnalysis:
    """Timelines, per-hit speed drops, all sudden drops and spin-ups for one fight. t0 = fight-clock
    time of sample 0. tls: the timelines when already worked out (the hit times changed since)."""
    tls = timelines(x, rate, t0, t_from=t_from, t_to=t_to) if tls is None else tls
    hits = [dict(t=float(th), weapons=[hit_drop(tl, float(th)) for tl in tls]) for th in hit_times]
    falls = [d for tl in tls for d in impacts(tl)                  # a wobble of the track is not a fall
             if "speed_ratio" not in d or d["speed_ratio"].pct(95) < 1.0]
    taken = shared_drops(hits)
    for d in falls:
        d["hit_t"] = taken.get((d["weapon"], d["t_drop"]))
    return WeaponAnalysis(tls, hits, [s for tl in tls for s in spin_ups(tl)], falls)


def attach(an: WeaponAnalysis, hits: list[dict]) -> None:
    """Put each weapon's per-hit numbers with the pipeline's other hit quantities (slot None, names
    weapon_A.speed_pre, .speed_post, .speed_ratio, .ke_lost_fraction; the plateau is in the notes).
    Where a weapon could not be measured the reason goes to the hit's diagnostics."""
    for h, wh in zip(hits, an.hits):
        hr = h["result"]
        for d in wh["weapons"]:
            if "speed_ratio" in d:
                for q in (d["speed_pre"], d["speed_post"], d["speed_ratio"], d["ke_lost"]):
                    hr.quantities[q.name] = q
            if d["status"] != "ok":
                hr.diagnostics.setdefault("weapon", {})[d["weapon"]] = d["status"]


def loudness_evidence(x: np.ndarray, rate: int, t0: float, tls: list[WeaponTimeline], t_pos: np.ndarray,
                      dist: np.ndarray, block_s: float = 1.0, n_boot: int = 400, seed: int = 0) -> list[dict]:
    """Whose weapon each tone may be: a tone grows louder as its robot comes nearer the microphone.

    t_pos (F,) s on the fight clock and dist (F, 2) m: each robot's distance to the microphone (NaN where
    not tracked). Each tone's level (power at its first 8 harmonics) is fitted against both robots'
    -20 log10(distance) at once, so two robots that move together are told apart; a weight of 1 is free
    field, the owner's is above 0 and the other's near 0. Fitted twice: on the absolute level, and on the
    level above the frame's background (which undoes the phone's automatic gain, but rises when a noisy
    robot comes near). 1 s blocks are bootstrapped for the intervals.
    Evidence only, not a decision: on 12 test fights it named a plausible owner in about half and gave
    clearly negative weights (not physical) in several. Returns one dict per timeline:
    weapon, plateau_hz, frames, seconds, and for "abs" and "rel": w (2,), lo (2,), hi (2,) at 5 and 95%,
    p_slot0 (share of bootstrap draws with slot 0's weight above slot 1's). Empty fits give frames 0."""
    if rate != RATE:
        x = signal.resample_poly(x, RATE, rate)
    f, tt, Z = signal.stft(x, fs=RATE, nperseg=NFFT, noverlap=NFFT - HOP, boundary=None, padded=False)
    tt = tt + t0
    P = np.abs(Z) ** 2
    df = f[1]
    band = (f > 150) & (f < F_TOP)
    floor = 10 * np.log10(np.median(P[band], axis=0) * band.sum() + 1e-20)
    X = np.full((tt.size, 2), np.nan)
    for k in range(2):
        d = np.interp(tt, t_pos, dist[:, k], left=np.nan, right=np.nan)
        gap = np.interp(tt, t_pos, (~np.isfinite(dist[:, k])).astype(float), left=1, right=1) > 0.01
        X[:, k] = np.where(gap, np.nan, -20 * np.log10(np.maximum(d, 0.05)))
    rng = np.random.default_rng(seed)
    out = []
    for tl in tls:
        fi = np.interp(tt, tl.t, np.where(tl.heard, tl.f, np.nan), left=np.nan, right=np.nan)
        L = np.full(tt.size, np.nan)
        for i in np.flatnonzero(np.isfinite(fi)):
            b = np.round(np.arange(1, 9) * fi[i] / df).astype(int)
            b = b[(b >= 1) & (b * df < F_TOP)]
            L[i] = 10 * np.log10(sum(P[j - 1:j + 2, i].sum() for j in b) + 1e-20)
        k = np.isfinite(L) & np.isfinite(X).all(1)
        r = dict(weapon=tl.label, plateau_hz=float(tl.plateau_hz), frames=int(k.sum()), seconds=0.0)
        tb = (tt[k] // block_s).astype(int)
        ub = np.unique(tb)
        r["seconds"] = float(ub.size * block_s)
        if k.sum() < 50 or ub.size < 5:
            out.append(r)
            continue
        A = np.c_[X[k], np.ones(k.sum())]
        rows = [np.flatnonzero(tb == u) for u in ub]
        draws = [np.concatenate([rows[i] for i in rng.integers(0, ub.size, ub.size)]) for _ in range(n_boot)]
        for name, y in (("abs", L[k]), ("rel", L[k] - floor[k])):
            w = np.linalg.lstsq(A, y, rcond=None)[0][:2]
            bs = np.array([np.linalg.lstsq(A[m], y[m], rcond=None)[0][:2] for m in draws])
            r[name] = dict(w=w.round(3).tolist(), lo=np.percentile(bs, 5, 0).round(3).tolist(),
                           hi=np.percentile(bs, 95, 0).round(3).tolist(), p_slot0=float(np.mean(bs[:, 0] > bs[:, 1])))
        out.append(r)
    return out


def families(tls: list[WeaponTimeline]) -> list[dict]:
    """The timelines in the form ask.attribute() groups across fights (same keys as
    ask.fight_weapon_tones), so the robot that owns each weapon can be settled there."""
    out = []
    for w in tls:
        f = w.f[w.heard]
        top = f[f >= np.percentile(f, 75)]
        out.append(dict(f0_hz=w.plateau_hz, full_hz=float(np.median(top)), full_lo_hz=float(np.percentile(top, 5)),
                        full_hi_hz=float(np.percentile(top, 95)), seconds_on=w.seconds_on, n_points=int(f.size),
                        weapon=w.label))
    return out
