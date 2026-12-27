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


def _driving_robots(lag_s):
    """Tracks of two robots driving about, seen by two cameras, the second running lag_s behind."""
    from roborcv.camera import Calibration, project
    from roborcv.track import TrackResult
    cams = synth.standard_cameras(FLOOR, 640, 360, np.random.default_rng(4))
    t = np.arange(0, 40, 1 / 60)
    F = len(t)
    tracks = {}
    for cam, lag in ((cams[0], 0.0), (cams[1], lag_s)):
        tt = t - lag                    # this camera's clock reads `lag` more for the same moment
        P = [np.c_[0.8 * np.sin(tt / 1.7), 0.6 * np.cos(tt / 2.3), 0.03 + 0 * tt],
             np.c_[-0.7 * np.cos(tt / 2.9), 0.5 * np.sin(tt / 1.3), 0.03 + 0 * tt]]
        uv = np.stack([project(cam.theta, P[s], cam.cx, cam.cy) for s in range(2)], 1)
        z2, z = np.zeros((F, 2)), np.zeros(F)
        tr = TrackResult(cam.name, t, uv, z2 + 400, z2.astype(bool), z2.astype(bool), z2, z2 + 1, np.zeros((F, 2, 2)), z2,
                         z, z, np.zeros((F, 2)), z, 640, 360)
        tr.meta["calib"] = Calibration(cam.name, "sim", 640, 360, cam.theta.copy(), np.eye(9) * 1e-6, FLOOR, 1.0, 20)
        tracks[cam.name] = tr
    return tracks


def test_cameras_synced_from_robot_paths_when_floor_motion_fails():
    """A camera whose floor motion cannot be matched is put on the anchor's clock from where the two
    cameras place the driving robots."""
    from roborcv.crosscal import sync_offsets
    for lag in (1.02, 3.4):
        tracks = _driving_robots(lag)
        a, b = tracks
        lags, notes = sync_offsets(tracks, a, z=0.03)
        assert abs(lags[b] - lag) < 1.5 / 60, (lags, notes)


def test_no_clock_when_the_real_lag_lies_past_the_search():
    """The best lag at the end of the search is only where a longer one was cut off: no answer, by floor
    motion or by paths."""
    from types import SimpleNamespace
    from roborcv.crosscal import track_lag, video_lag
    a, b = _driving_robots(1.03).values()
    assert abs(track_lag(a, b, 0.03, max_lag_s=1.5)[0] - 1.03) < 0.02
    assert np.isnan(track_lag(a, b, 0.03, max_lag_s=1.0)[0])
    T = np.arange(0.0, 60.0, 1 / 60)
    rng = np.random.default_rng(3)
    moves = np.convolve(rng.exponential(1.0, len(T)) * (rng.random(len(T)) < 0.02), np.ones(9), "same")
    a, b = SimpleNamespace(t=T, motion=moves), SimpleNamespace(t=T, motion=np.interp(T - 1.03, T, moves))
    assert abs(video_lag(a, b, max_lag_s=1.5)[0] - 1.03) < 0.02
    assert np.isnan(video_lag(a, b, max_lag_s=1.0)[0])


def test_covariance_after_the_anchor_refit_keeps_lens_and_pose_together():
    """The refitted pose is only as good as the lens it was fitted with: the covariance is a real one, and
    its cameras still put the robots where the anchor saw them."""
    from roborcv.camera import Calibration, project
    from roborcv.crosscal import _refine
    cam = synth.standard_cameras(FLOOR, 640, 360, np.random.default_rng(4))[1]
    rng = np.random.default_rng(5)
    cov = np.diag([20.0, 0.03, 0.02, 0.01, 0.01, 0.01, 0.05, 0.05, 0.1]) ** 2
    cov[0, 8] = cov[8, 0] = 0.95 * 20.0 * 0.1                 # a longer lens, farther away
    cal = Calibration(cam.name, "sim", 640, 360, cam.theta + np.r_[0, 0, 0, 0.01, -0.01, 0, 0.02, 0, 0], cov, FLOOR, 1.0, 20)
    X = rng.uniform(-1.0, 1.0, (600, 2))
    X3 = np.c_[X, np.full(600, 0.03)]
    U = project(cam.theta, X3, cam.cx, cam.cy) + rng.normal(0, 1.0, (600, 2))
    new = _refine(cal, U, X, 0.03, 12.0, 1.0)
    sd = np.sqrt(np.diag(new.cov))
    assert np.linalg.eigvalsh(new.cov / np.outer(sd, sd)).min() > -1e-9
    assert np.allclose(new.cov[:3, :3], cov[:3, :3])
    P = np.stack([project(th, X3, cam.cx, cam.cy) for th in new.sample_theta(400, rng)])
    assert np.median(P.std(0)) < 1.0, np.median(P.std(0))
