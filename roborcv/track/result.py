"""TrackResult: one camera's per-frame arrays, saved and loaded."""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from .looks import SIG_BINS


@dataclass
class TrackResult:
    """Per-frame arrays for one camera. Slot axis is size 2 (slot 0, slot 1)."""
    camera: str
    t: np.ndarray                 # (F,) frame timestamps, seconds in the file's own clock
    uv: np.ndarray                # (F, 2, 2) pixel centroid at the tracking resolution
    area: np.ndarray              # (F, 2) blob area in pixels
    merged: np.ndarray            # (F, 2) bool
    missing: np.ndarray           # (F, 2) bool
    theta: np.ndarray             # (F, 2) floor-plane heading (rad, full circle, unwrapped; zero is arbitrary
                                  # per robot and camera; NaN where not confident), see headings()
    elong: np.ndarray             # (F, 2) principal-axis ratio (1 = round)
    footprint: np.ndarray         # (F, 2, 2) L, W estimate in metres (floor plane)
    activity: np.ndarray          # (F, 2) weapon/blob temporal activity
    fire_px: np.ndarray           # (F,) fire-coloured foreground pixels
    smoke_px: np.ndarray          # (F,) smoke-coloured foreground pixels
    fire_xy: np.ndarray           # (F, 2) centroid of fire pixels (pixels), nan if none
    n_other: np.ndarray           # (F,) unassigned blobs (debris, house robot, ...)
    width: int = 0
    height: int = 0
    app: np.ndarray | None = None  # (F, 2, 108) colour signature per robot (color_signature), 0 when merged
    house_uv: np.ndarray | None = None  # (F, 2) house-bot blob centroid when it is moving, nan otherwise
    motion: np.ndarray | None = None    # (F,) share of the floor changing since the last frame (camera sync)
    theta_conf: np.ndarray | None = None  # (F, 2) heading confidence from headings(), 0 where there was no view
    held: np.ndarray | None = None        # (F, 2) lost, but nothing has moved where it vanished: still there
    look: np.ndarray | None = None        # (F, 2) which of a robot's two heading templates fitted (0, 1; -1 no view):
                                          # each has its own zero, so each gets its own turn to the front
    source: np.ndarray | None = None      # (F, 2) which of the tracker's two slots this data came from: its heading
                                          # templates are per tracker slot, and swap_slots moves data between slots
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.source is None:
            self.source = np.tile([0, 1], (len(self.t), 1))

    def save(self, path) -> None:
        """Write the track as a compressed .npz (the fields above, by name)."""
        np.savez_compressed(path, camera=self.camera, t=self.t, uv=self.uv, area=self.area, merged=self.merged,
                            missing=self.missing, theta=self.theta, elong=self.elong, footprint=self.footprint,
                            activity=self.activity, fire_px=self.fire_px, smoke_px=self.smoke_px,
                            fire_xy=self.fire_xy, n_other=self.n_other, width=self.width, height=self.height,
                            app=(self.app if self.app is not None else np.zeros((len(self.t), 2, SIG_BINS))).astype(np.float16),
                            house_uv=(self.house_uv if self.house_uv is not None else np.full((len(self.t), 2), np.nan)),
                            motion=(self.motion if self.motion is not None else np.full(len(self.t), np.nan)).astype(np.float32),
                            theta_conf=(self.theta_conf if self.theta_conf is not None else np.zeros((len(self.t), 2))).astype(np.float32),
                            held=(self.held if self.held is not None else np.zeros((len(self.t), 2), bool)),
                            look=(self.look if self.look is not None else np.zeros((len(self.t), 2))).astype(np.int8),
                            source=self.source.astype(np.int8),
                            # t is on the anchor camera's clock: how far this camera's own video runs behind it
                            video_lag_s=float(self.meta.get("video_lag_s", np.nan)),
                            # the turn that put each robot's heading on its front, per frame (nan: relative only)
                            heading_front=np.broadcast_to(np.asarray(self.meta.get("heading_front_rad", np.nan), np.float32),
                                                          (len(self.t), 2)),
                            # how each robot's front was decided (forward_heading: ok, n, peak, front, front_from)
                            heading_front_info=json.dumps(self.meta.get("heading_front_info", []), default=float))

    @classmethod
    def load(cls, path) -> "TrackResult":
        """Read what save wrote. Arrays that older files lack come back as None or NaN."""
        z = np.load(path, allow_pickle=False)
        tr = cls(str(z["camera"]), z["t"], z["uv"], z["area"], z["merged"], z["missing"], z["theta"], z["elong"],
                 z["footprint"], z["activity"], z["fire_px"], z["smoke_px"], z["fire_xy"], z["n_other"],
                 int(z["width"]), int(z["height"]), z["app"].astype(np.float32) if "app" in z else None,
                 z["house_uv"] if "house_uv" in z else None,
                 z["motion"].astype(float) if "motion" in z else None,
                 z["theta_conf"].astype(float) if "theta_conf" in z else None,
                 z["held"] if "held" in z else None, z["look"].astype(int) if "look" in z else None,
                 z["source"].astype(int) if "source" in z else None)
        if "video_lag_s" in z and np.isfinite(float(z["video_lag_s"])):
            tr.meta["video_lag_s"] = float(z["video_lag_s"])
        tr.meta["heading_front_rad"] = (np.broadcast_to(z["heading_front"].astype(float), (len(tr.t), 2)).copy()
                                        if "heading_front" in z else np.full((len(tr.t), 2), np.nan))
        tr.meta["heading_front_info"] = json.loads(str(z["heading_front_info"])) if "heading_front_info" in z else []
        return tr

    def swap_slots(self, mask: np.ndarray) -> None:
        """Exchange slot 0 and slot 1 data on the frames in mask (identity correction)."""
        for name in ("uv", "area", "merged", "missing", "theta", "theta_conf", "elong", "footprint", "activity", "app",
                     "held", "look", "source"):
            a = getattr(self, name)
            if a is None:
                continue
            tmp = a[mask, 0].copy()
            a[mask, 0] = a[mask, 1]
            a[mask, 1] = tmp
