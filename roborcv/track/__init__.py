"""Background model, robot detection and two-robot tracking for one fixed camera.

Classical pipeline (no learned detector in v0.1): per-pixel median background with
track-aware exclusion, foreground by colour difference, connected components, a
constant-velocity Kalman filter per robot slot, k-means splitting of merged blobs.

Per frame and per robot it records the pixel centroid, blob area, a merged flag,
floor-plane orientation and footprint, plus simple per-frame signals used by the
event detectors (weapon-region activity, fire-coloured and smoke-coloured pixel counts).

Files:
  image.py       Backgrounds, foreground and blobs of one frame.
  looks.py       Colour signatures that tell the two robots apart.
  result.py      TrackResult: one camera's per-frame arrays, saved and loaded.
  heading.py     Orientation and full-circle heading of a robot seen from above.
  tracker.py     RobotTracker: follows the two robots through one camera's frames.
"""
# Every name other code uses, so `from roborcv.track import X` works wherever X lives.
from .image import (median_background, floor_mask, Blob, foreground, blobs, split_blob, FIRE_HSV_LO, FIRE_HSV_HI,
                    REPEAT_LEVELS)
from .looks import PixelLab, lab_hist, SIG_BINS, color_signature, hist_dist
from .result import TrackResult
from .heading import _topdown, headings, PATCH_N, heading_tracks
from .tracker import assign, RobotTracker, run_tracker
