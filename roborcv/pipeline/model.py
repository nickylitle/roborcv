"""What the stages share: the camera source, the fight result, the reference track."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..api import FightRecord, Recording
from ..camera import Calibration, backproject
from ..events import Event
from ..hits import ROBOT_RADIUS_M, ROBOT_SIZE_M
from ..track import TrackResult

log = logging.getLogger("roborcv")

ROBOT_AREA_M2 = {3: 0.04, 12: 0.10, 30: 0.22}
# blobs bigger than this are the house bot (Fluffy / Flo footprint ~0.32 m2). The 3 lb house bot (the
# "BRETT" box) is a tall box: from the low 3 lb overhead its blob reads 0.36 to 0.53 m2 of floor while it
# drives, against 0.05 to 0.07 m2 for a beetle and about 0.15 m2 for two in contact
HOUSE_AREA_M2 = {3: 0.20, 12: 0.24, 30: 0.40}



def robot_size(tr: TrackResult | None, slot: int, wc: int) -> tuple[float, float]:
    """A robot's (length, width) on the floor (m): the median over its clean frames in this track, or its
    class's typical size with fewer than 30 of them."""
    if tr is not None:
        fp = tr.footprint[:, slot][~tr.missing[:, slot] & ~tr.merged[:, slot]]
        fp = fp[np.isfinite(fp).all(1)]
        if len(fp) >= 30:
            return tuple(float(x) for x in np.median(fp, 0))
    return ROBOT_SIZE_M[wc]


@dataclass
class CameraSource:
    recording: Recording
    path: str                      # local file or URL
    calib: Calibration | None
    offset_s: float                # t_file = t_fight + offset_s
    sync_sd_s: float = 0.010


@dataclass
class FightResult:
    record: FightRecord
    tracks: dict[str, TrackResult] = field(default_factory=dict)
    hits: list[dict] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)
    tones: list = field(default_factory=list)
    weapons: Any = None                               # weapon.WeaponAnalysis (speed timelines, spin-ups)
    spectrogram: Any = None
    notes: list[str] = field(default_factory=list)
    anchor: str | None = None                         # reference camera for the multi-camera checks
    dropped: dict[str, TrackResult] = field(default_factory=dict)   # cameras that failed the checks
    witnesses: dict[str, Any] = field(default_factory=dict)         # low cameras (witness.Witness)
    votes: dict[tuple[float, float], list[int]] = field(default_factory=dict)  # per anchor segment: +1 kept, -1 swapped
    heights: Any = None                               # (2,) each robot's height (m) from the low cameras
    lifts: list = field(default_factory=list)         # two-camera lifts (high_lifts), found before the floor check
    contacts: list = field(default_factory=list)      # every contact the resolver worked through, measured or not


@dataclass
class FightRun:
    """One fight while it is processed: what was asked for, what was found, and time spent per stage."""
    rec: FightRecord
    sources: list[CameraSource]
    s: Any                       # config.Settings
    audio_source: str | None
    specs: tuple                 # each robot's config.RobotSpec, or None
    scale: float                 # image scale of the whole-fight tracking
    post_s: float                # seconds kept after the fight ends
    fine: bool
    contact: bool
    out: FightResult
    wc: int                      # weight class (lb)
    cage: dict
    floor_m: tuple[float, float]
    dur: float                   # length of the fight (s)
    z_nom: float                 # height assumed for a robot's centroid (m)
    audio_job: Any = None        # future of media.read_audio: (rate, samples, start time)
    audio: tuple | None = None   # its result, once the hit stages have read it
    spent: dict[str, float] = field(default_factory=dict)
    clock: float = field(default_factory=time.perf_counter)

    def lap(self, stage: str) -> None:
        """Add the time since the last call to this stage, for the log."""
        now = time.perf_counter()
        self.spent[stage] = self.spent.get(stage, 0.0) + now - self.clock
        self.clock = now


KNOCK_S = 0.15       # around a knock the picture shakes and the turned-back view is not yet right


def steady(tr: TrackResult, t: np.ndarray) -> np.ndarray:
    """False at times (fight clock) when this track's camera was being knocked."""
    k = np.asarray((tr.meta or {}).get("knocks") or [], float)
    t = np.asarray(t, float)
    return ~(np.abs(t[:, None] - k[None]) < KNOCK_S).any(1) if k.size else np.ones(t.shape, bool)


def floor_track(tr: TrackResult, cal, z: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A whole-fight track's two robots on the floor (t, (F, 2, 2) positions, frames that see both apart):
    the reference a hit window's labels are checked against."""
    P = np.stack([backproject(cal.theta, tr.uv[:, s_], z, cal.cx, cal.cy)[:, :2] for s_ in range(2)], 1)
    return tr.t, P, ~tr.merged.any(1) & ~tr.missing.any(1) & np.isfinite(P).all((1, 2))


def floor_xy(res: TrackResult, cal: Calibration, z: float) -> np.ndarray:
    """Both robots' floor positions (F, 2, 2) in metres from a track, taking their centroids at height z
    (m). NaN where not seen."""
    out = np.full(res.uv.shape, np.nan)
    for s in range(2):
        ok = np.isfinite(res.uv[:, s]).all(1)
        if ok.any():
            out[ok, s] = backproject(cal.theta, res.uv[ok, s], z, cal.cx, cal.cy)[:, :2]
    return out


def start_positions(floor_m: tuple[float, float], weight_class: int) -> np.ndarray:
    """Slot 0 starts in the red corner (c0), slot 1 in the blue corner (c2), about one robot length in."""
    L, W = floor_m
    inset = 2.2 * ROBOT_RADIUS_M[weight_class]
    return np.array([[-L / 2 + inset, -W / 2 + inset], [L / 2 - inset, W / 2 - inset]])
P_NAMES = 0.05         # above this chance that the robots' names are swapped, a hit stays out of per-robot pools


def identity_risk(ref: TrackResult, t: float, span: float = 1.0) -> float:
    """The chance that the robots' names are the wrong way round around time t: the largest, over the
    anchor's clean stretches within span of t, of the whole-fight colour check's posterior that its
    labelling of that stretch is wrong. nan where colour could not check the names."""
    dec = (ref.meta.get("identity") or {}).get("decisions") or []
    p = [d["p_wrong"] for d in dec if "p_wrong" in d and d["t0"] <= t + span and d["t1"] >= t - span]
    return max(p) if p else float("nan")


# ---------------------------------------------------------------- multi-camera consistency gate

ANCHOR_PREFERENCE = ("Ceiling-High", "Overhead-High", "Overhead")


def reference_track(out: "FightResult") -> TrackResult:
    """The track that drives hit detection and vision events: the anchor when there is one, else the
    camera with the most clean frames."""
    if out.anchor in out.tracks:
        return out.tracks[out.anchor]
    return max(out.tracks.values(), key=lambda r: (~r.missing & ~r.merged).sum())
