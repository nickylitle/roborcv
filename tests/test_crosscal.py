"""Tests of roborcv/crosscal.py."""
import numpy as np

from roborcv import synth

FLOOR = (2.4384, 2.4384)      # an 8 ft cage, metres


def test_video_sync_through_light_rhythm():
    """Camera videos offset by most of a second are put on one clock from floor motion, even when the
    arena lights flash in a rhythm (which on its own lines up at every flash)."""
    from types import SimpleNamespace
    from roborcv.crosscal import sync_offsets
    rng = np.random.default_rng(3)
    fps = 59.94
    T = np.arange(0.0, 120.0, 1 / fps)
    bursts = np.convolve(rng.exponential(1.0, len(T)) * (rng.random(len(T)) < 0.02), np.ones(5), "same")
    lights = 0.6 * (np.sin(2 * np.pi * T / 0.35) > 0.9) + 0.5 * (np.sin(2 * np.pi * T / 40.0) + 1)
    truth = {"A": 0.0, "B": 0.77, "C": 0.84, "D": 0.86}
    tracks = {k: SimpleNamespace(t=T, motion=np.interp(T - lag, T, bursts + lights) + 0.05 * rng.random(len(T)))
              for k, lag in truth.items()}
    lags, _ = sync_offsets(tracks, "A", fps=fps)
    for k, lag in truth.items():
        assert abs(lags[k] - lag) < 1.5 / fps, (k, lags[k], lag)


def test_cameras_synced_from_robot_paths_when_floor_motion_fails():
    """A camera whose floor motion cannot be matched is put on the anchor's clock from where the two
    cameras place the driving robots."""
    from roborcv.camera import Calibration, project
    from roborcv.crosscal import sync_offsets
    from roborcv.track import TrackResult
    cams = synth.standard_cameras(FLOOR, 640, 360, np.random.default_rng(4))
    t = np.arange(0, 40, 1 / 60)
    F = len(t)
    tracks = {}
    for cam, lag in ((cams[0], 0.0), (cams[1], 1.02)):
        tt = t - lag                    # this camera's clock reads `lag` more for the same moment
        P = [np.c_[0.8 * np.sin(tt / 1.7), 0.6 * np.cos(tt / 2.3), 0.03 + 0 * tt],
             np.c_[-0.7 * np.cos(tt / 2.9), 0.5 * np.sin(tt / 1.3), 0.03 + 0 * tt]]
        uv = np.stack([project(cam.theta, P[s], cam.cx, cam.cy) for s in range(2)], 1)
        z2, z = np.zeros((F, 2)), np.zeros(F)
        tr = TrackResult(cam.name, t, uv, z2 + 400, z2.astype(bool), z2.astype(bool), z2, z2 + 1, np.zeros((F, 2, 2)), z2,
                         z, z, np.zeros((F, 2)), z, 640, 360)
        tr.meta["calib"] = Calibration(cam.name, "sim", 640, 360, cam.theta.copy(), np.eye(9) * 1e-6, FLOOR, 1.0, 20)
        tracks[cam.name] = tr
    lags, notes = sync_offsets(tracks, cams[0].name, z=0.03)
    assert abs(lags[cams[1].name] - 1.02) < 1.5 / 60, (lags, notes)
