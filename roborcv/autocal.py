"""Calibrate a fight's cameras without clicks, and find the stored calibration of a camera."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import config

REPO_CALIB_DIR = Path(__file__).resolve().parents[1] / "calibrations"


def find_calibration(s, key: str, camera: str) -> Path | None:
    """Calibrations shipped in the repo (checked, shared through git) win; otherwise a local one made
    on this machine (calibrate-auto, or clicks)."""
    for base in (REPO_CALIB_DIR, s.calib_dir):
        p = base / key / f"{camera}.yaml"
        if p.exists():
            return p
    return None


def mount_calibrations(camera: str, skip_key: str = "", root: Path | None = None, floor_m=None) -> list:
    """[(event key, Calibration)] checked fits of this camera at other events. A high camera with fewer
    than two of its own borrows the same camera of the other cages of its size: every cage of a size
    has its Overhead on the same mount (the 3 lb Cage 2, 5 and 6 Overheads sit within 0.3 m of each
    other). floor_m (the cage's size) turns that on. Low cameras are not pooled: their corners differ
    between cages."""
    from .camera import Calibration, is_high_camera
    root = root or REPO_CALIB_DIR
    cs = [(p.parent.name, Calibration.load(p)) for p in sorted(root.glob(f"*/{camera}.yaml")) if p.parent.name != skip_key]
    if len(cs) < 2 and floor_m is not None and is_high_camera(camera):
        cs = [(p.parent.name, c) for p in sorted(root.glob(f"*/Cage-*-{config.short_camera_name(camera)}.yaml"))
              if p.parent.name != skip_key and np.allclose((c := Calibration.load(p)).floor_m, floor_m)]
    return cs


def usual_camera_center(camera: str, skip_key: str = "", root: Path | None = None, floor_m=None):
    """Median position of a camera across the checked calibrations of other events (the cage cameras
    stay on the same mounts, within about 0.25 m, from event to event; see mount_calibrations). None
    with fewer than two."""
    cs = [c.center for _, c in mount_calibrations(camera, skip_key, root, floor_m)]
    return np.median(cs, axis=0) if len(cs) >= 2 else None


def calibrate_camera(tries: list, camera: str, cage: str, floor_m: tuple, marks: dict | None, key: str,
                     ref: tuple | None = None):
    """calibrate-auto for one camera: tries = [(label, image)], robot-free median first. Returns
    (calibration or None, info, image used). The first fit that passes every check wins, so views that
    fit already fit as before. After the floor edges of each image:
      * a high camera: each image again with the floor colour fitted for uneven light
        (camera.floor_region), then the checked fits of its usual mount re-fitted to this view's edges
        (camera.calibrate_from_mount);
      * a low camera, given ref = (calibration, image) of a high camera of the same fight: its floor
        print matched to the high camera's (camera.calibrate_from_print). A low camera's edge fit must
        also agree with that print: its far edges can land on the skirt's outer face."""
    from .camera import (auto_calibrate, calibrate_from_marks, calibrate_from_mount, calibrate_from_print,
                         floor_image, is_high_camera, plausible_camera, print_agreement)
    cal, info, img = None, {}, tries[-1][1]
    reasons = []
    high = is_high_camera(camera)
    starts = mount_calibrations(camera, key, floor_m=floor_m)
    usual = np.median([c.center for _, c in starts], axis=0) if len(starts) >= 2 else None
    if marks is not None:
        attempts = [(lb + " (repo marks)", im, lambda im: calibrate_from_marks(im, camera, cage, floor_m, marks))
                    for lb, im in tries]
    else:
        attempts = [(lb, im, lambda im: auto_calibrate(im, camera, cage, floor_m)) for lb, im in tries]
        if high:
            attempts += [(lb + " (uneven light)", im,
                          lambda im: auto_calibrate(im, camera, cage, floor_m, uneven_light=True)) for lb, im in tries]
            if starts:
                attempts.append((tries[0][0] + " (usual mount)", tries[0][1],
                                 lambda im: calibrate_from_mount(im, camera, starts)))
        elif ref is not None:
            attempts.append((tries[0][0] + f" (floor print, {ref[0].camera})", tries[0][1],
                             lambda im: calibrate_from_print(im, camera, ref[0], ref[1])))
    ref_top = floor_image(ref[0], ref[1]) if ref is not None and not high and marks is None else None
    for label, im, fit in attempts:
        c_, i_ = fit(im)
        if c_ is not None and not plausible_camera(c_, floor_m):
            i_ = dict(i_, reason=f"implausible camera position {np.round(c_.center, 1).tolist()}")
            c_ = None
        if c_ is not None and usual is not None and np.linalg.norm(c_.center - usual) > 0.6:
            i_ = dict(i_, reason=f"camera at {np.round(c_.center, 2).tolist()}, "
                                 f"{np.linalg.norm(c_.center - usual):.2f} m from its usual mount")
            c_ = None
        if c_ is not None and ref_top is not None and "floor print" not in label:
            agree = print_agreement(c_, im, *ref_top)
            if agree < 0.5:
                i_ = dict(i_, reason=f"floor print disagrees with {ref[0].camera} (agreement {agree:.2f})")
                c_ = None
        reasons.append(f"{label}: {i_.get('reason') or 'ok'}")
        if c_ is not None:
            cal, info, img = c_, dict(i_, image=label), im
            break
        info = i_
    info["tries"] = reasons
    return cal, info, img
