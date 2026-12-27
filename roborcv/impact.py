"""Impact times from fight audio: the broadband click of a hit, placed on the fight clock.

A hit is a short broadband burst; a weapon is a set of steady tones. Each frequency bin is compared
with its own level over the last few tenths of a second, so steady tones cancel, and the median over
bins is taken, so a tone that moves into new bins (a spin-up) does not count. An onset is a sharp rise
of that median.

The audio of a recording runs a little off its own video (a few tens of ms, plus about 3 ms per metre
of sound travel). One hit cannot tell that offset from its own unknown impact time, so the offset is
estimated from all hits together: the value that puts the most clicks inside their video contact gaps.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage, signal

SNR_MIN = 6.0          # onset strength (in units of the local noise) to count as a click at all
SNR_SURE = 9.0         # ... to help set the audio-to-video offset
EDGE_S = 0.017         # a contact gap's ends are frame times: clicks this far outside still belong to it
CONFIDENT = 0.8          # a stray click still lands inside the gap, so a fair chance of one is bearable


@dataclass
class Impact:
    t: float = np.nan          # impact on the fight clock (offset removed), nan when no click was found
    sd: float = np.nan         # 1-sigma of t: onset timing and the offset's uncertainty (shared by a fight's hits)
    conf: float = 0.0          # chance the click is this hit's and not a stray one; 0 with no click
    snr: float = 0.0           # onset strength over the local noise
    t_audio: float = np.nan    # the click's time in the audio itself (offset not removed)

    @property
    def confident(self) -> bool:
        """Is the click clear enough to time the hit with?"""
        return self.conf >= CONFIDENT


def onset_strength(x: np.ndarray, rate: int, t0: float = 0.0, win_s: float = 0.0053, hop_s: float = 0.001,
                   fmin: float = 2000.0, fmax: float = 16000.0, arm_s: float = 0.025) -> tuple[np.ndarray, np.ndarray]:
    """(t, strength): the broadband step in level at each time, over its noise.

    Per frequency bin, the mean level (dB) over arm_s after t minus the mean over arm_s before; then the
    median over bins. A steady tone steps in no bin and a sweeping tone in a few, a click in most. The
    band starts above most weapon fundamentals."""
    nperseg, hop = int(round(win_s * rate)), int(round(hop_s * rate))
    f, t, Z = signal.stft(x, fs=rate, window="hann", nperseg=nperseg, noverlap=nperseg - hop,
                          boundary=None, padded=False)
    db = 20 * np.log10(np.abs(Z[(f >= fmin) & (f <= fmax)]) + 1e-7)
    r = max(2, int(round(arm_s * rate / hop)))
    cs = np.cumsum(np.pad(db, ((0, 0), (1, 0))), axis=1)
    step = np.zeros(db.shape[1])
    i = np.arange(r, db.shape[1] - r)
    step[i] = np.median((cs[:, i + r] - 2 * cs[:, i] + cs[:, i - r]) / r, axis=0)
    # a dropout (digital silence) starts and ends with a step in every bin: not a click
    silent = ndimage.binary_dilation(np.median(db, axis=0) < -110.0, iterations=r + 1)
    step[silent] = 0.0
    if silent.all():
        return t + t0, step
    noise = 1.4826 * np.median(np.abs(step[~silent] - np.median(step[~silent]))) + 1e-9
    return t + t0, step / noise


def onsets(x: np.ndarray, rate: int, t0: float, t_from: float, t_to: float, pad_s: float = 0.6,
           min_sep_s: float = 0.03) -> list[tuple[float, float]]:
    """Broadband onsets (time, snr) between t_from and t_to (audio clock), strongest first."""
    a = max(0, int((t_from - pad_s - t0) * rate))
    b = min(len(x), int((t_to + pad_s - t0) * rate))
    if b - a < rate // 4:
        return []
    t, s = onset_strength(x[a:b], rate, t0 + a / rate)
    pk, _ = signal.find_peaks(s, height=SNR_MIN, distance=max(1, int(min_sep_s / (t[1] - t[0]))))
    pk = pk[(t[pk] >= t_from) & (t[pk] <= t_to)]
    return sorted(((float(t[i]), float(s[i])) for i in pk), key=lambda o: -o[1])


def audio_offset(clicks: list[list[tuple[float, float]]], gaps: list[tuple[float, float]],
                 max_offset_s: float = 0.3, min_hits: int = 3, step_s: float = 0.001) -> tuple[float, float, int]:
    """(offset, sd, n): audio time minus video time, from every hit's strong clicks together.

    Each click of a hit allows the offsets that put it inside that hit's contact gap. The offset allowed
    by the most hits wins, and the width of that range is its uncertainty. nan unless at least min_hits
    agree and they are clearly more than agree on any other offset (stray clicks line up by chance)."""
    offs = np.arange(-max_offset_s, max_offset_s + step_s / 2, step_s)
    score = np.zeros(len(offs), int)
    for cl, (lo, hi) in zip(clicks, gaps):
        ok = np.zeros(len(offs), bool)
        for tc, snr in cl:
            if snr >= SNR_SURE:
                ok |= (tc - offs >= lo - EDGE_S) & (tc - offs <= hi + EDGE_S)
        score += ok
    best = int(score.max())
    sel = offs[score == best]
    widest = max((hi - lo for cl, (lo, hi) in zip(clicks, gaps) if cl), default=0.0) + 2 * EDGE_S
    elsewhere = score[(offs < sel[0] - widest) | (offs > sel[-1] + widest)]
    rival = int(elsewhere.max()) if elsewhere.size else 0
    if best < min_hits or best < rival + 2 or sel[-1] - sel[0] > widest:
        return np.nan, np.nan, best
    half = (sel[-1] - sel[0]) / 2 - EDGE_S          # the range without the allowance at the gaps' ends
    return float((sel[0] + sel[-1]) / 2), float(max(half / np.sqrt(3), EDGE_S / 2)), best


def impact_times(x: np.ndarray, rate: int, t0: float, gaps: list[tuple[float, float]],
                 max_offset_s: float = 0.3, max_gap_s: float = 0.35,
                 onset_sd_s: float = 0.004, offset_from: list[bool] | None = None) -> tuple[list[Impact], dict]:
    """The impact click of each hit, and the fight's audio-to-video offset.

    x, rate, t0: mono audio and the fight-clock time of its first sample (nominal sync).
    gaps: each hit's video contact gap (lo, hi) on the fight clock. Gaps over max_gap_s are skipped
    (fit_hit does not fit them).
    offset_from: which hits may set the offset (default all); the others only get their clicks.
    Returns one Impact per gap and dict(offset_s, offset_sd_s, n_hits, clicks_per_s). With no settled
    offset no impact is given.

    A cage is full of clicks that are not this hit (wall and floor strikes, other cages). conf is the
    chance that none of those, as strong as the click found, fell in the gap; their rate comes from the
    audio around the hits, outside the gaps."""
    clicks = [onsets(x, rate, t0, lo - max_offset_s - EDGE_S, hi + max_offset_s + EDGE_S)
              if hi - lo <= max_gap_s else [] for lo, hi in gaps]
    use = [True] * len(gaps) if offset_from is None else list(offset_from)
    off, off_sd, n = audio_offset([c for c, u in zip(clicks, use) if u], [g for g, u in zip(gaps, use) if u], max_offset_s)
    info = dict(offset_s=off, offset_sd_s=off_sd, n_hits=n, clicks_per_s=np.nan)
    out = [Impact() for _ in gaps]
    if not np.isfinite(off):
        return out, info
    inside = [[c for c in cl if lo - EDGE_S <= c[0] - off <= hi + EDGE_S] for cl, (lo, hi) in zip(clicks, gaps)]
    stray = np.array([c[1] for cl, ins in zip(clicks, inside) for c in cl if c not in ins])
    listened = sum(2 * max_offset_s for cl in clicks if cl) + 1e-9
    info["clicks_per_s"] = float(len(stray) / listened)
    for imp, ins, (lo, hi) in zip(out, inside, gaps):
        if not ins:
            continue
        tc, snr = ins[0]                 # strongest first
        per_s = ((stray >= snr).sum() + 1) / listened
        conf = float(np.exp(-per_s * (hi - lo + 2 * EDGE_S)))
        if len(ins) > 1 and ins[1][1] > 0.6 * snr:      # two clicks in the gap: which one is the hit?
            conf *= 0.5
        imp.t, imp.sd, imp.conf, imp.snr, imp.t_audio = tc - off, float(np.hypot(onset_sd_s, off_sd)), conf, snr, tc
    return out, info
