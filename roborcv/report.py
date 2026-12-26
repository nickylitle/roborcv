"""Figures (dark theme) and text summaries.

Palette (dark surface #191919, validated with the dataviz checker): slot 0 / red corner = magenta
#e24d8b, slot 1 / blue corner = blue #338ced, tones = yellow #d28e05, extra = aqua #00a888.
Spectrograms use a single-hue blue ramp (sequential), never a rainbow.
"""
from __future__ import annotations

import numpy as np

from .hits import V_PLAUSIBLE_MPS

SURFACE = "#191919"
PANEL = "#202020"
TEXT = "#efefef"
TEXT2 = "#9c9c9c"
GRID = "#2e2e2e"
SLOT = ["#e24d8b", "#338ced"]
TONE = "#d28e05"
AQUA = "#00a888"
CRITICAL = "#dc3c3d"
BLUE_RAMP = ["#191919", "#0e3d7e", "#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd"]


def _context(flag: str) -> bool:
    """A flag that says how a hit was measured (the pipeline adds these after the fit), not why a robot
    was not measured."""
    return (flag.startswith(("measured through the contact", "impact time from the audio click", "robot names"))
            or flag.endswith("measured in 3-D"))


def fight_text(res) -> str:
    """Plain-text fight summary: hits with 90% intervals, then events with their evidence."""
    rec = res.record
    lines = [f"{rec.names[0]} (red) v {rec.names[1]} (blue), {rec.weight_class} lb, cage {rec.cage}, "
             f"{rec.win_method} win for {rec.names[rec.winner_slot] if rec.winner_slot is not None else '?'}",
             f"cameras tracked: {', '.join(sorted(res.tracks)) or 'none'}"]
    for n in res.notes:
        lines.append(f"note: {n}")
    for h in res.hits:
        hr = h["result"]
        q = hr.quantities
        flag = "" if hr.diagnostics.get("valid", True) else "  [INVALID: " + "; ".join(hr.diagnostics["flags"]) + "]"
        drop = hr.diagnostics.get("dropped_views", {})
        dtxt = ("  (left out, disagreed: " + "; ".join(f"{rec.names[int(k[-1])]}: {', '.join(v)}"
                                                       for k, v in drop.items()) + ")") if drop else ""
        lines.append(f"hit at {h['t']:.2f} s{flag}{dtxt}")
        for s in range(2):
            parts = []
            dv = q.get(f"slot{s}.dv")
            launch = ""
            if f"slot{s}.ke_launch" in q:
                hl, el = q[f"slot{s}.launch_height"].summary(), q[f"slot{s}.ke_launch"].summary()
                launch = (f"launched: bottom {hl['p50']:.2f} [{hl['p5']:.2f}, {hl['p95']:.2f}] m up, "
                          f"m g h {el['p50']:.3g} [{el['p5']:.3g}, {el['p95']:.3g}] J")
            if s in hr.diagnostics.get("dropped_slots", []) and hr.diagnostics.get("valid", True):
                lines.append(f"   {rec.names[s]:>16s}: not valid ({dv.notes.split(';')[0][len('not valid: '):] if dv else ''})"
                             + (f" | {launch}" if launch else ""))
                continue
            if dv is not None and "unresolved" in dv.notes and dv.summary()["p95"] > V_PLAUSIBLE_MPS:
                lines.append(f"   {rec.names[s]:>16s}: not measured (too uncertain: the bound on dv is above "
                             f"{V_PLAUSIBLE_MPS:.0f} m/s)" + (f" | {launch}" if launch else ""))
                continue
            if dv is not None and "unresolved" not in dv.notes and dv.summary()["p50"] > V_PLAUSIBLE_MPS:
                lines.append(f"   {rec.names[s]:>16s}: not measured (a dv of {dv.summary()['p50']:.0f} m/s is not "
                             f"physical: the track slipped or the robot was in the air)" + (f" | {launch}" if launch else ""))
                continue
            for k, label in (("dv", "dv"), ("impulse", "J"), ("ke_total_delivered", "KE")):
                key = f"slot{s}.{k}"
                if key in q:
                    sm = q[key].summary()
                    if not np.isfinite(sm["p50"]):
                        continue
                    if "unresolved" in q[key].notes:
                        parts.append(f"{label} < {sm['p95']:.3g} {q[key].unit}")
                    else:
                        parts.append(f"{label} {sm['p50']:.3g} [{sm['p5']:.3g}, {sm['p95']:.3g}] {q[key].unit}")
            why = ("; ".join(f for f in hr.diagnostics.get("flags", []) if not _context(f))
                   or "robot not tracked cleanly before and after")
            tag = "  (unresolved: upper limits)" if s in hr.diagnostics.get("unresolved_slots", []) and parts else ""
            lines.append(f"   {rec.names[s]:>16s}: " + (" | ".join(parts) + tag if parts else f"not measured ({why})")
                         + (f" | {launch}" if launch else ""))
        for k in sorted(k for k in q if k.startswith("weapon_") and k.endswith(".speed_ratio")):
            w, r = k.split(".")[0], q[k].summary()
            e = q.get(f"{k.split('.')[0]}.ke_lost_fraction")
            if "unresolved" in q[k].notes:          # the tone was silent too long: only a bound
                txt = f"speed after/before < {r['p95']:.2f}" + (f", energy lost > {e.summary()['p5']:.0%}" if e else "")
            else:
                txt = f"speed after/before {r['p50']:.2f} [{r['p5']:.2f}, {r['p95']:.2f}]" + (
                    f", energy lost {e.summary()['p50']:.0%} [{e.summary()['p5']:.0%}, {e.summary()['p95']:.0%}]" if e else "")
            lines.append(f"   {'weapon ' + w[len('weapon_'):]:>16s}: {txt} (from the audio; owner not resolved)")
    for e in res.events:
        who = rec.names[e.slot] if e.slot is not None else "?"
        src = ", ".join(sorted({x.source for x in e.evidence}))
        lines.append(f"event {e.kind:12s} {who:>16s} {e.t_start:6.1f} to {e.t_end:6.1f} s  p={e.probability:.2f}  ({src})")
    return "\n".join(lines)


def _style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": PANEL, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "axes.titlecolor": TEXT, "text.color": TEXT,
        "xtick.color": TEXT2, "ytick.color": TEXT2, "grid.color": GRID, "axes.grid": True,
        "grid.linewidth": 0.6, "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
        "legend.facecolor": PANEL, "legend.edgecolor": GRID, "legend.labelcolor": TEXT,
        "font.family": "DejaVu Sans",
    })


def _blue_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list("blue_seq", BLUE_RAMP)


def plot_spectrogram(spec, tracks, path, title: str, markers: list[tuple[float, str]] | None = None,
                     fmax: float = 2200.0, t_range: tuple[float, float] | None = None) -> None:
    """Save a picture of a spectrogram with its tones drawn on it. markers: (time s, label) lines. fmax in
    Hz, t_range in s."""
    import matplotlib.pyplot as plt
    _style()
    fig, ax = plt.subplots(figsize=(13, 5.2), dpi=130)
    keep = spec.f <= fmax
    tmask = np.ones_like(spec.t, bool) if t_range is None else (spec.t >= t_range[0]) & (spec.t <= t_range[1])
    db = spec.db[keep][:, tmask]
    vmax = np.percentile(db, 99.7)
    ax.pcolormesh(spec.t[tmask], spec.f[keep], db, shading="auto", cmap=_blue_cmap(), vmin=vmax - 55, vmax=vmax,
                  rasterized=True)
    for tr in tracks:
        if tr.duration < 1.5 or tr.f.mean() > fmax:
            continue
        m = np.ones_like(tr.t, bool) if t_range is None else (tr.t >= t_range[0]) & (tr.t <= t_range[1])
        ax.plot(tr.t[m], tr.f[m], color=TONE if tr.harmonic == 1 else AQUA, lw=1.4 if tr.harmonic == 1 else 0.9,
                alpha=0.95)
    if markers:
        ylab = fmax * 0.97
        for i, (t, label) in enumerate(markers):
            if t_range is not None and not (t_range[0] <= t <= t_range[1]):
                continue
            ax.axvline(t, color=TEXT2, lw=0.8, ls=(0, (3, 3)))
            ax.text(t + 0.6, ylab - (i % 4) * fmax * 0.065, label, color=TEXT, fontsize=8, va="top",
                    bbox=dict(boxstyle="round,pad=0.25", fc=SURFACE, ec=GRID, alpha=0.85))
    ax.set_ylim(0, fmax)
    ax.set_xlabel("fight clock (s)")
    ax.set_ylabel("frequency (Hz)")
    ax.set_title(title, loc="left")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=TONE, lw=1.6, label="tracked tone (fundamental)"),
                       Line2D([], [], color=AQUA, lw=1.0, label="tracked tone (harmonic)")],
              loc="lower right", fontsize=8)
    fig.tight_layout()
    from pathlib import Path as _P
    _P(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def identity_sheet(video: str, offset_s: float, track, names: tuple[str, str], path, n_even: int = 8,
                   n_splits: int = 4, scale: float = 0.375, times: list[float] | None = None) -> None:
    """Frames across the fight with each robot's track drawn on it, to check identity by eye: evenly
    spaced times plus the moments just after the longest contacts end (where swaps happen), or the
    given times. Ring = tracked alone, thin ring = in contact, '?' = lost (last place drawn faint)."""
    import cv2
    from .media import sample_frames
    t = track.t
    good = ~track.missing.all(1)
    if not good.any():
        return
    lo, hi = float(t[0]), float(t[-1])
    if times is None:
        times = list(np.linspace(float(t[good][0]) + 1.0, float(t[good][-1]) - 1.0, n_even))
        m = track.merged.any(1)
        ends = np.flatnonzero(m[:-1] & ~m[1:])
        if len(ends):
            starts = [int(np.flatnonzero(~m[: e + 1])[-1]) + 1 if (~m[: e + 1]).any() else 0 for e in ends]
            longest = sorted(zip([t[e] - t[s_] for s_, e in zip(starts, ends)], ends))[::-1][:n_splits]
            times += [float(t[e]) + 0.5 for _, e in longest]
    times = sorted(x for x in times if lo <= x <= hi)
    cols = [tuple(int(SLOT[k][i:i + 2], 16) for i in (5, 3, 1)) for k in range(2)]     # BGR
    meta = getattr(track, "meta", None) or {}
    stab = meta.get("stab")                     # a knocked camera: tracked in its reference view
    lag = float(meta.get("video_lag_s", 0.0))   # a camera put on the anchor's clock: its frames show t + lag
    tiles = []
    for tt, img in sample_frames(video, [x + offset_s + lag for x in times]):
        if stab is not None:
            img = stab.warp(tt, img)
        i = int(np.argmin(np.abs(t - (tt - offset_s - lag))))
        k = img.shape[1] / max(track.width, 1)
        for s in range(2):
            # a position that the multi-camera check did not confirm counts as lost here
            seen = ~track.missing[:, s] & np.isfinite(track.uv[:, s]).all(1)
            j = i
            while not seen[j] and j > 0 and t[i] - t[j] < 5.0:
                j -= 1
            if not seen[j]:
                continue
            uv = track.uv[j, s]
            p = (int(uv[0] * k), int(uv[1] * k))
            lost = j != i
            # black under-strokes keep a red ring readable on a red robot
            w = 2 if (lost or track.merged[i, s]) else 6
            for col, extra in (((0, 0, 0), 5), (cols[s], 0)):
                cv2.circle(img, p, int(34 * k / 2), col, w + extra)
                cv2.putText(img, names[s] + ("?" if lost else ""), (p[0] + int(36 * k / 2), p[1] - 10 - 34 * s),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.3, col, 3 + extra)
        cv2.putText(img, f"{tt - offset_s - lag:.1f} s", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (255, 255, 255), 4)
        tiles.append(cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA))
    if not tiles:
        return
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[r:r + 4]) for r in range(0, len(tiles), 4)])
    cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 80])
