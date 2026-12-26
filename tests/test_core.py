"""Fast checks of the measurement core. Run: pytest -q"""
import cv2
import numpy as np
import pytest

from roborcv import audio, events, synth
from roborcv.api import build_record
from roborcv.camera import LENS_IPHONE_15_PRO_ULTRAWIDE, backproject, calibrate, project
from roborcv.media import filename_start_unix
from roborcv.uncertainty import Quantity, beta_interval, fuse

FLOOR = (2.4384, 2.4384)


def _cam(seed=0):
    rng = np.random.default_rng(seed)
    return synth.look_at_camera("Red", [-1.5, -1.5, 1.25], [0, 0, 0], 1100, -0.07, 0.01, 1920, 1080), rng


def test_calibration_recovers_floor_points():
    cam, rng = _cam()
    corners, edges = synth.simulated_clicks(cam, FLOOR, rng, sd=1.0)
    cal = calibrate("Red", "sim", cam.width, cam.height, FLOOR, corners, edges)
    pts = np.c_[rng.uniform(-1, 1, (30, 2)), np.zeros(30)]
    uv = project(cam.theta, pts, cam.cx, cam.cy)
    err = np.linalg.norm(cal.to_floor(uv)[:, :2] - pts[:, :2], axis=1)
    assert np.median(err) < 0.01 and cal.rms_px < 2.0


def test_calibration_with_hidden_corner():
    cam, rng = _cam(1)
    corners, edges = synth.simulated_clicks(cam, FLOOR, rng, sd=1.0)
    corners[1] = np.nan                           # out of view: initialised from its two edges
    cal = calibrate("Red", "sim", cam.width, cam.height, FLOOR, corners, edges)
    uv = project(cam.theta, np.array([[0.3, -0.2, 0.0]]), cam.cx, cam.cy)
    assert np.linalg.norm(cal.to_floor(uv)[0, :2] - [0.3, -0.2]) < 0.02


def test_lens_prior_pulls_a_poorly_constrained_camera():
    # straight down from high up: distortion trades against height and focal length, so the fit
    # alone cannot tell the lens (true lens = the iPhone ultra-wide's)
    (k1, _), (k2, _) = LENS_IPHONE_15_PRO_ULTRAWIDE
    big = (4.8768, 4.8768)
    cam = synth.look_at_camera("Overhead", [0.1, -0.05, 4.4], [0, 0, 0], 560, k1, k2, 1280, 720)
    corners, edges = synth.simulated_clicks(cam, big, np.random.default_rng(2), sd=1.5)
    kw = dict(height_prior_m=(4.4, 1.0))
    free = calibrate("Overhead", "sim", 1280, 720, big, corners, edges, **kw)
    held = calibrate("Overhead", "sim", 1280, 720, big, corners, edges, lens_prior=LENS_IPHONE_15_PRO_ULTRAWIDE, **kw)
    assert np.sqrt(free.cov[1, 1]) > 0.05 and abs(free.theta[1] - k1) > 0.05     # free fit: lens unknown
    assert abs(held.theta[1] - k1) < 0.015 and abs(held.theta[2] - k2) < 0.015
    assert np.sqrt(held.cov[1, 1]) < 0.03 and held.rms_px < 1.2 * free.rms_px


def test_lens_prior_barely_moves_a_well_constrained_camera():
    # a corner camera that sees the whole floor in strong perspective, with a lens about two prior sds
    # away from the iPhone's: the data decide, not the prior
    big = (4.8768, 4.8768)
    cam = synth.look_at_camera("Ceiling", [-2.5, -2.45, 2.4], [0.3, 0.3, 0], 490, -0.10, 0.045, 1280, 720)
    rng = np.random.default_rng(1)
    corners, edges = synth.simulated_clicks(cam, big, rng, sd=1.0)
    free = calibrate("Ceiling", "sim", 1280, 720, big, corners, edges)
    held = calibrate("Ceiling", "sim", 1280, 720, big, corners, edges, lens_prior=LENS_IPHONE_15_PRO_ULTRAWIDE)
    uv = project(cam.theta, np.c_[rng.uniform(-2.2, 2.2, (40, 2)), np.zeros(40)], cam.cx, cam.cy)
    assert abs(held.theta[1] - free.theta[1]) < 0.01 and abs(held.theta[1] + 0.10) < 0.02
    assert np.linalg.norm(held.to_floor(uv) - free.to_floor(uv), axis=1).max() < 0.006


def test_backproject_height_plane():
    cam, _ = _cam()
    X = np.array([[0.4, 0.1, 0.05]])
    uv = project(cam.theta, X, cam.cx, cam.cy)
    P = backproject(cam.theta, uv, 0.05, cam.cx, cam.cy)
    assert np.allclose(P, X, atol=1e-6)


def test_fusion_inflates_when_views_disagree():
    agree = fuse([np.array([1.0]), np.array([1.05])], [np.eye(1) * 0.01, np.eye(1) * 0.01])
    clash = fuse([np.array([1.0]), np.array([2.0])], [np.eye(1) * 0.01, np.eye(1) * 0.01])
    assert not agree.inflated and agree.cov[0, 0] < 0.01
    assert clash.inflated and clash.birge > 1 and clash.cov[0, 0] > 0.01


def test_quantity_summary_and_rates():
    q = Quantity("x", "m/s", np.random.default_rng(0).normal(5, 1, 20000))
    s = q.summary()
    assert abs(s["p50"] - 5) < 0.05 and abs((s["p95"] - s["p5"]) - 3.29) < 0.1
    r, lo, hi = beta_interval(3, 10)
    assert lo < 0.3 < hi


def test_transcript_claims_and_attribution():
    lines = [{"t0": 75.0, "text": "More smoke is starting to come out of Larg."},
             {"t0": 84.0, "text": "It's given up the ghost!"},
             {"t0": 120.0, "text": "Supernova's weapon is still spinning."},
             {"t0": 127.0, "text": "Count him out, that's a knockout."}]
    ev = events.transcript_evidence(lines, ["Larg", "Supernova"])
    kinds = {(e.kind, e.slot, e.strength > 0) for e in ev}
    assert ("smoke", 0, True) in kinds
    assert ("weapon_down", 0, True) in kinds           # follow-up within 15 s of the line naming Larg
    assert ("weapon_down", 1, False) in kinds          # negation
    assert any(k == "knockout" for k, _, _ in kinds)


def test_weapon_tone_tracking_and_spin_down():
    sr = 48000
    t = np.arange(0, 12, 1 / sr)
    f = np.where(t < 8, 200.0, 200.0 * np.exp(-(t - 8) * 0.6))       # steady, then spinning down
    ph = 2 * np.pi * np.cumsum(f) / sr
    x = (np.sin(ph) + 0.5 * np.sin(2 * ph) + 0.3 * np.sin(2 * np.pi * 120 * t)   # 120 Hz mains hum
         + 0.05 * np.random.default_rng(0).normal(size=t.size)).astype(np.float32)
    x[t > 10.5] = 0.05 * np.random.default_rng(1).normal(size=(t > 10.5).sum())
    spec, tracks = audio.weapon_tones(x, sr)
    main = [tr for tr in tracks if abs(np.median(tr.f[tr.t < 7]) - 200) < 2 and tr.duration > 5] if tracks else []
    assert main, "200 Hz weapon tone not tracked"
    assert np.median(np.abs(main[0].f[main[0].t < 7] - 200)) < 0.5
    assert not any(abs(np.median(tr.f) - 120) < 1.5 and np.std(tr.f) < 1.0 for tr in tracks), "steady mains hum should be filtered"


def test_filename_start_time():
    ts = filename_start_unix("Cage-6-Overhead-High-2026-12-05_18-37-47.391.mp4")
    assert abs(ts - 1796495867.391) < 1e-3


def test_build_record_minimal():
    fight = {"fight": {"player1": {"name": "A", "cleanName": "a", "slotIdx": "0", "tournamentID": "t", "gameID": "g",
                                   "WeightClass": "3", "isWinner": "1", "winAnnotation": "KO", "startTime": "100",
                                   "stopTime": "190", "duration": "180"},
                       "player2": {"name": "B", "cleanName": "b", "slotIdx": "1", "tournamentID": "t", "gameID": "g",
                                   "WeightClass": "3", "isWinner": "0", "winAnnotation": "KO", "startTime": "100",
                                   "stopTime": "190", "duration": "180"}}}
    feeds = {"fightStartOffset": 5.0, "recordings": [
        {"camera": "Cage-6-Overhead-High", "s3path": "https://x/streams/Cage-6-Overhead-High-2026-12-05_18-37-47.391.mp4",
         "proxy720": "https://x/proxy/a_720p.mp4"}]}
    rec = build_record(fight, feeds)
    assert rec.names == ["A", "B"] and rec.winner_slot == 0 and rec.cage == "6" and rec.weight_class == 3
    assert rec.recordings[0].role == "fixed"


@pytest.mark.slow
def test_synthetic_hit_interval_contains_truth():
    from roborcv import validate
    r = validate.run_trial(1, n_draws=400)
    for k in ("slot0.dv", "slot1.dv", "slot1.impulse"):
        assert r[k]["p5"] <= r[k]["truth"] <= r[k]["p95"], k


@pytest.mark.slow
def test_identity_survives_shoving_match():
    """Two robots shove together while turning, then break apart: labels must come out right."""
    from roborcv.camera import backproject
    from roborcv.identity import reidentify
    from roborcv.track import RobotTracker, run_tracker
    for colors in ("distinct", "identical"):
        rng = np.random.default_rng(201)
        robots, (t0, t1), T = synth.random_shove_scenario(rng, colors, contact_s=0.8)
        cam = synth.standard_cameras(FLOOR, 960, 540, rng)[0]
        corners, edges = synth.simulated_clicks(cam, FLOOR, rng)
        cal = calibrate(cam.name, "sim", cam.width, cam.height, FLOOR, corners, edges, height_prior_m=(1.3, 0.15))
        bg = synth.render_background(cam, FLOOR)
        start = np.array([r.state(t0)[0][0] for r in robots])
        tr = RobotTracker(cal, bg, start, 0.04, centroid_z=0.05)
        res = run_tracker(synth.render_frames(cam, bg, robots, 0.0, t0, t1, rng), tr, cam.name)
        res.t = res.t - cam.clock_offset
        reidentify(res, ref_window=(t0 + 0.02, t0 + 0.3))
        j = np.nonzero((res.t > T + 0.3) & np.isfinite(res.uv).all((1, 2)))[0][-1]
        est = backproject(cal.theta, res.uv[j], 0.05, cal.cx, cal.cy)[:, :2]
        tru = np.array([rb.state(res.t[j])[0][0] for rb in robots])
        assert np.linalg.norm(est - tru, axis=1).sum() < np.linalg.norm(est - tru[::-1], axis=1).sum(), colors


@pytest.mark.slow
@pytest.mark.parametrize("big", [False, True])
def test_robots_that_meet_at_once_are_known_from_the_rest_of_the_fight(big):
    """The robots touch half a second in and shove, turning, for three seconds, then drive apart: too
    few clean frames to learn from at the start. Their looks (and, for a robot far bigger than its class,
    its size) come from views across the whole fight, and both are followed under the right names."""
    from roborcv.camera import backproject
    from roborcv.identity import reidentify
    from roborcv.track import RobotTracker, run_tracker
    rng = np.random.default_rng(5)
    size = [(0.42, 0.36) if big else (0.22, 0.18), (0.22, 0.18)]
    robots = []
    for k, sgn in enumerate((-1, 1)):
        r = 0.5 * size[k][0] + 0.01            # this robot's centre from the point where they touch
        keys = [[0.0, sgn * (r + 0.75), 0.0, 0.0], [0.5, sgn * r, 0.0, 0.0]]
        for tt in np.linspace(0.5, 3.3, 16)[1:]:
            a = 2.6 * (tt - 0.5)
            keys.append([tt, sgn * r * np.cos(a), sgn * r * np.sin(a), a])
        keys += [[3.9, sgn * 0.8 * np.cos(a), sgn * 0.8 * np.sin(a), a], [4.9, sgn * 0.8, sgn * 0.7, 1.0],
                 [5.9, -sgn * 0.7, sgn * 0.8, 2.0], [6.9, -sgn * 0.8, -sgn * 0.6, 3.0]]
        robots.append(synth.SynthPathRobot(*size[k], 0.06, 1.33, [(40, 40, 210), (210, 160, 40)][k],
                                           [(30, 30, 120), (120, 90, 30)][k], np.array(keys)))
    cam = synth.standard_cameras(FLOOR, 640, 360, rng)[0]
    corners, edges = synth.simulated_clicks(cam, FLOOR, rng)
    cal = calibrate(cam.name, "sim", cam.width, cam.height, FLOOR, corners, edges, height_prior_m=(1.3, 0.15))
    bg = synth.render_background(cam, FLOOR)
    frames = list(synth.render_frames(cam, bg, robots, 0.0, 0.0, 6.9, rng))
    tr = RobotTracker(cal, bg, np.array([r.state(0.0)[0][0] for r in robots]), 0.04, centroid_z=0.03)
    assert tr.learn_looks((fr, bg) for _, fr in frames[::10]) >= 8       # a view every sixth of a second
    res = run_tracker(iter(frames), tr, cam.name)
    assert tr.ref_sigs is not None             # taken at first contact, named by the few frames before it
    res.meta["look_sigs"] = tr.ref_sigs
    res.t = res.t - cam.clock_offset
    assert reidentify(res)["ok"]               # the whole-fight check needs no clean first seconds either
    late = res.t > 3.6
    est = backproject(cal.theta, res.uv.reshape(-1, 2), 0.03, cal.cx, cal.cy)[:, :2].reshape(-1, 2, 2)
    tru = np.stack([rb.state(res.t)[0] for rb in robots], 1)
    good = np.isfinite(res.uv).all(2) & ~res.merged & (np.linalg.norm(est - tru, axis=2) < 0.2)
    assert good[late].mean() > 0.95


def test_heading_follows_a_spinning_square_robot():
    """Square robots (no long axis) with a marked top, turning at known rates: the heading must follow."""
    from roborcv.track import RobotTracker, run_tracker
    rng = np.random.default_rng(7)
    cam = synth.standard_cameras(FLOOR, 960, 540, rng)[0]
    cam.clock_offset = 0.0
    corners, edges = synth.simulated_clicks(cam, FLOOR, rng)
    cal = calibrate(cam.name, "sim", cam.width, cam.height, FLOOR, corners, edges, height_prior_m=(1.3, 0.15))
    bg = synth.render_background(cam, FLOOR)
    rates = (6.0, -25.0)                                   # rad/s; the second turns 24 degrees per frame
    robots = [synth.SynthRobot(0.2, 0.2, 0.05, 1.3, col, (30, 30, 30), np.array(p), np.zeros(2), np.zeros(2),
                               np.zeros(2), 0.0, 0.3, w, w)
              for col, p, w in (((40, 90, 200), [-0.6, -0.5], rates[0]), ((200, 120, 40), [-0.6, 0.5], rates[1]))]
    start = np.array([r.state(0.0, 9.0)[0][0] for r in robots])
    res = run_tracker(synth.render_frames(cam, bg, robots, 9.0, 0.0, 1.5, rng), RobotTracker(cal, bg, start, 0.04, centroid_z=0.04),
                      cam.name)
    for s, w in enumerate(rates):
        ok = np.isfinite(res.theta[:, s])
        err = res.theta[ok, s] - w * res.t[ok]             # constant if right: the heading's zero is arbitrary
        assert ok.mean() > 0.8 and np.std(err) < np.radians(4), (s, ok.mean(), np.degrees(np.std(err)))
        assert abs(np.polyfit(res.t[ok], res.theta[ok, s], 1)[0] - w) < 0.02 * abs(w)


def test_repeated_frames_are_skipped():
    """When the camera falls to 30 frames a second the recording fills every other slot with a copy: the
    tracker must drop the copies, so the track holds only real frames at their own times and stays smooth."""
    from roborcv.camera import backproject
    from roborcv.track import RobotTracker, run_tracker
    rng = np.random.default_rng(11)
    cam = synth.standard_cameras(FLOOR, 960, 540, rng)[0]
    cam.clock_offset = 0.0
    corners, edges = synth.simulated_clicks(cam, FLOOR, rng)
    cal = calibrate(cam.name, "sim", cam.width, cam.height, FLOOR, corners, edges, height_prior_m=(1.3, 0.15))
    bg = synth.render_background(cam, FLOOR)
    vel = ([1.2, 0.3], [0.8, -0.4])
    robots = [synth.SynthRobot(0.2, 0.18, 0.05, 1.3, col, (30, 30, 30), np.array(p), np.array(v), np.zeros(2),
                               np.array(v), 0.0, 0.3, 0.0, 0.0)
              for col, p, v in (((40, 90, 200), [0.3, -0.4], vel[0]), ((200, 120, 40), [0.3, 0.5], vel[1]))]
    frames = list(synth.render_frames(cam, bg, robots, 0.0, -0.6, -0.05, rng))
    copied = [(t, frames[i - i % 2][1]) for i, (t, _) in enumerate(frames)]     # odd slots repeat the frame before
    start = np.array([r.state(-0.6, 0.0)[0][0] for r in robots])
    res = run_tracker(iter(copied), RobotTracker(cal, bg, start, 0.04, centroid_z=0.04), cam.name)
    assert np.allclose(res.t, [t for t, _ in frames[::2]])
    for s, v in enumerate(vel):
        ok = ~res.missing[:, s] & np.isfinite(res.uv[:, s]).all(1)
        P = backproject(cal.theta, res.uv[ok, s], 0.04, cal.cx, cal.cy)[:, :2]
        c = np.polyfit(res.t[ok], P, 1)
        assert np.linalg.norm(c[0] - v) < 0.05 * np.linalg.norm(v), (s, c[0], v)
        assert np.abs(P - np.polyval(c[:, 0], res.t[ok])[:, None] * [1, 0] - np.polyval(c[:, 1], res.t[ok])[:, None] * [0, 1]).max() < 0.01


def test_flight_fit_finds_the_launch_speed_from_noisy_heights():
    """A robot thrown up at 2.2 m/s: its bottom's height read at 60 fps but seen in a third of the frames,
    7 cm of noise and a few wild readings. The free-flight fit must find v0; one that stayed down gives none."""
    from roborcv.hits import G, flight_fit, flight_z
    rng = np.random.default_rng(5)
    t = np.arange(-0.5, 1.2, 1 / 60)
    seen = rng.random(t.size) < 0.35
    z = flight_z(t, 2.2, 0.01) + rng.normal(0, 0.07, t.size)
    wild = rng.random(t.size) < 0.05
    z[wild] += rng.normal(0, 0.3, wild.sum())
    fl = flight_fit(t[seen], z[seen], (-0.01, 0.03), 2000, rng)
    p5, p50, p95 = np.percentile(fl["v0"], [5, 50, 95])
    assert p5 <= 2.2 <= p95 and abs(p50 - 2.2) < 0.25, (p5, p50, p95)
    assert abs(np.median(fl["v0"]) ** 2 / (2 * G) - 2.2 ** 2 / (2 * G)) < 0.06       # the top of the arc
    flat = rng.normal(0, 0.07, t.size)
    fl0 = flight_fit(t[seen], flat[seen], (-0.01, 0.03), 2000, rng)
    assert fl0 is None


def test_flight_fit_from_the_rise_alone():
    """A robot thrown up at 4.5 m/s and lost from view before its top (Larg v Supernova 13.5 s: seen at
    0.7 to 0.8 m, then gone). The heights on the way up and the time since the impact give v0 without a
    peak; the click's time narrows it. Three readings 5 to 13 cm up right after a contact (20.1 s) are
    not a throw."""
    from roborcv.hits import flight_fit, flight_z
    rng = np.random.default_rng(3)
    t = np.r_[np.arange(-0.5, -0.02, 1 / 60), np.arange(0.12, 0.2, 1 / 60)]
    z = flight_z(t, 4.5, 0.0) + rng.normal(0, 0.03, t.size)
    for t_imp, width in ((None, 1.6), ((0.0, 0.005), 0.4)):
        fl = flight_fit(t, z, (-0.08, 0.06), 2000, rng, t_impact=t_imp)
        p5, p50, p95 = np.percentile(fl["v0"], [5, 50, 95])
        assert p5 <= 4.5 <= p95 and p95 - p5 < width, (t_imp, p5, p50, p95)
    t2 = np.r_[np.arange(-0.5, -0.02, 1 / 60), [0.07, 0.08, 0.1]]
    z2 = np.r_[rng.normal(0, 0.03, t2.size - 3), [0.05, 0.09, 0.13]]
    assert flight_fit(t2, z2, (-0.08, 0.06), 2000, rng) is None


def test_launched_robot_is_measured_in_3d():
    """Robot B is thrown up at 2 m/s and sideways by the hit. Seen from a camera 1.3 m up, it looks pushed
    away from the camera while in the air; with its flight fitted, the hit fit must give the true 3-D
    velocity change (horizontal change and launch speed together) inside its interval."""
    from roborcv.hits import ViewTrack, fit_hit, flight_fit, flight_z
    rng = np.random.default_rng(8)
    cam = synth.standard_cameras(FLOOR, 960, 540, rng)[0]
    corners, edges = synth.simulated_clicks(cam, FLOOR, rng)
    cal = calibrate(cam.name, "sim", cam.width, cam.height, FLOOR, corners, edges, height_prior_m=(1.3, 0.15))
    t = np.arange(-0.45, 0.45, 1 / 60)
    pre = t < 0
    vA = (np.array([1.5, 0.2]), np.array([0.3, 0.1]))
    vB = (np.array([-0.2, 0.0]), np.array([1.8, 0.9]))
    v0 = 2.0
    pA = np.where(pre[:, None], [-0.30, 0.0] + t[:, None] * vA[0], [-0.30, 0.0] + t[:, None] * vA[1])
    pB = np.where(pre[:, None], [0.0, 0.0] + t[:, None] * vB[0], [0.0, 0.0] + t[:, None] * vB[1])
    hc = 0.04                                              # centroid above the robot's bottom
    zB = flight_z(t, v0, 0.0)
    good = np.abs(t) > 0.02                                # in contact for a frame or two
    views = []
    for p, z in ((pA, np.zeros_like(t)), (pB, zB)):
        uv = cal.to_image(np.c_[p, hc + z]) + rng.normal(0, 0.3, (t.size, 2))
        views.append([ViewTrack(cam.name, cal, t, uv, good.copy(), sync_sd_s=0.002, px_sd=1.0)])
    seen = rng.random(t.size) < 0.4
    fl = flight_fit(t[seen], zB[seen] + rng.normal(0, 0.05, seen.sum()), (-0.02, 0.02), 1000, rng)
    hr = fit_hit(views, 0.0, (-0.02, 0.02), 3, FLOOR, 0.0127, n_draws=1000, rng=rng,
                 heights=[2 * hc, 2 * hc], flights=[None, fl])
    truth = np.linalg.norm(np.r_[vB[1] - vB[0], v0])
    q = hr.quantities["slot1.dv"].summary()
    assert q["p5"] <= truth <= q["p95"] and abs(q["p50"] - truth) < 0.15 * truth, (q, truth)
    qa = hr.quantities["slot0.dv"].summary()
    assert qa["p5"] <= np.linalg.norm(vA[1] - vA[0]) <= qa["p95"]
    assert "slot1" in hr.diagnostics["flight"]


def test_hits_fitted_in_other_processes_match_a_direct_fit():
    """Each hit is fitted in its own process with its own seed: the numbers must be the ones a direct fit
    with that seed gives, and two hits must not share their random draws."""
    from roborcv.hits import ViewTrack
    from roborcv.pipeline import _fit_job, run_parallel
    rng = np.random.default_rng(9)
    cam = synth.standard_cameras(FLOOR, 960, 540, rng)[0]
    corners, edges = synth.simulated_clicks(cam, FLOOR, rng)
    cal = calibrate(cam.name, "sim", cam.width, cam.height, FLOOR, corners, edges, height_prior_m=(1.3, 0.15))
    t = np.arange(-0.45, 0.45, 1 / 60)
    views = []
    for p0, va, vb in (([-0.3, 0.0], [1.5, 0.2], [0.3, 0.1]), ([0.0, 0.0], [-0.2, 0.0], [1.2, 0.4])):
        p = np.where((t < 0)[:, None], p0 + t[:, None] * va, p0 + t[:, None] * vb)
        uv = cal.to_image(np.c_[p, np.full(t.size, 0.04)]) + rng.normal(0, 0.3, (t.size, 2))
        views.append([ViewTrack(cam.name, cal, t, uv, np.abs(t) > 0.02, sync_sd_s=0.002, px_sd=1.0)])
    job = lambda seed: (views, 0.0, (-0.02, 0.02), 3, FLOOR, 0.0127, None, [0.08, 0.08], [np.nan, np.nan],
                        [None, None], 400, seed, None, None)
    there = run_parallel(_fit_job, [job((1, 0)), job((1, 1))])
    here = _fit_job(*job((1, 0)))
    q = lambda r: r[0].quantities["slot0.dv"].summary()
    assert q(there[0]) == q(here)
    assert q(there[1]) != q(here)


def test_hit_window_takes_its_labels_from_the_whole_fight_track():
    """A hit window's own tracker swaps the robots in the contact; the camera's whole-fight track (already
    relabelled) has them right. The window's stretch after the contact must be swapped back, and a window
    that is right must be left alone."""
    from roborcv.camera import Calibration
    from roborcv.pipeline import follow_coarse
    from roborcv.track import TrackResult
    rng = np.random.default_rng(4)
    cam = synth.standard_cameras(FLOOR, 640, 360, rng)[0]
    cal_c = Calibration(cam.name, "sim", 640, 360, cam.theta.copy(), np.eye(9) * 1e-6, FLOOR, 1.0, 20)
    cal_f = cal_c.scaled(1280, 720)

    def track(cal, t, swap_after=None):
        a = np.where(t[:, None] < 0, [-0.1, 0.0] + np.outer(-t, [-1.0, 0.0]), [-0.1, 0.0] + np.outer(t, [-0.6, 0.8]))
        b = np.where(t[:, None] < 0, [0.1, 0.0] + np.outer(-t, [1.0, 0.0]), [0.1, 0.0] + np.outer(t, [0.7, -0.6]))
        uv = np.stack([cal.to_image(np.c_[p, np.full(len(t), 0.045)]) for p in (a, b)], 1)
        merged = np.repeat((np.abs(t) < 0.04)[:, None], 2, 1)
        F = len(t)
        tr = TrackResult(cam.name, t, uv, np.ones((F, 2)), merged, np.zeros((F, 2), bool), np.full((F, 2), np.nan),
                         np.ones((F, 2)), np.ones((F, 2, 2)), np.zeros((F, 2)), np.zeros(F), np.zeros(F),
                         np.full((F, 2), np.nan), np.zeros(F))
        if swap_after is not None:
            tr.swap_slots(t > swap_after)
        return tr

    coarse = track(cal_c, np.arange(-0.6, 0.6, 1 / 30))
    fine = track(cal_f, np.arange(-0.4, 0.4, 1 / 60) + 0.004, swap_after=-0.04)     # swapped from the contact on
    truth = track(cal_f, fine.t)
    assert follow_coarse(fine, coarse, cal_f, cal_c, 0.045, 0.42) > 0
    apart = ~fine.merged.any(1)                 # merged frames hold no position of either robot
    assert np.allclose(fine.uv[apart], truth.uv[apart])
    assert follow_coarse(fine, coarse, cal_f, cal_c, 0.045, 0.42) == 0


def test_two_cameras_that_disagree_keep_the_anchors_labels():
    """Two cameras, one swapped after the contact: there is no majority, so the anchor's labels must stand
    and the other camera is the one swapped back, whichever order the cameras come in."""
    from roborcv.camera import Calibration
    from roborcv.hits import ViewTrack, harmonize_identities
    rng = np.random.default_rng(5)
    cams = synth.standard_cameras(FLOOR, 640, 360, rng)[:2]
    t = np.arange(-0.3, 0.3, 1 / 60)
    true = [np.c_[-0.2 - t, 0.1 * t], np.c_[0.2 + t, -0.1 * t]]
    for anchor_first in (True, False):
        views = [[], []]
        for k, cam in enumerate(cams):
            cal = Calibration(cam.name, "sim", 640, 360, cam.theta.copy(), np.eye(9) * 1e-6, FLOOR, 1.0, 20)
            uv = [cal.to_image(np.c_[p, np.full(len(t), 0.04)]) for p in true]
            if k == 1:                                   # the second camera swapped from the contact on
                uv[0][t > 0], uv[1][t > 0] = uv[1][t > 0].copy(), uv[0][t > 0].copy()
            for s_ in range(2):
                views[s_].append(ViewTrack(cam.name, cal, t, uv[s_], np.abs(t) > 0.03))
        if not anchor_first:
            views = [v[::-1] for v in views]
        swaps = harmonize_identities(views, [-0.03, 0.03], keep=cams[0].name)
        assert swaps == [(cams[1].name, 2)]


def test_hit_windows_are_spread_over_every_process():
    """Two cameras and six processes: each camera's hits go to three jobs, every hit once per camera."""
    from roborcv.pipeline import window_jobs
    times = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
    jobs = window_jobs(["A", "B"], times, 6)
    assert len(jobs) == 6
    for cam in ("A", "B"):
        assert sorted(t for c, ts in jobs if c == cam for t in ts) == times
    assert window_jobs(["A", "B"], [1.0], 6) == [("A", [1.0]), ("B", [1.0])]
    assert window_jobs(["A", "B", "C"], times, 2) == [("A", times), ("B", times), ("C", times)]


def test_hit_window_swap_at_a_close_pass_follows_the_anchor():
    """The window's tracker swaps the robots as they pass close without ever merging, and the camera's own
    whole-fight track has lost them by then: the anchor's track alone must put the labels back, also on the
    close frames where the anchor still tells them apart. A window that is right is left alone."""
    from roborcv.pipeline import label_flips
    t = np.arange(-0.4, 0.4, 1 / 60)
    true = np.stack([np.c_[t, np.full(len(t), 0.1)], np.c_[-t, np.full(len(t), -0.1)]], 1)
    seen = true.copy()
    seen[t > 0] = seen[t > 0][:, ::-1]                       # swapped as they pass
    both = np.ones(len(t), bool)
    own = (t, true, t < -0.25)                               # the camera's own track lost them early
    anchor = (t + 0.003, true, np.ones(len(t), bool))
    flip = label_flips(t, seen, both, [own, anchor], 0.42)
    assert np.array_equal(flip, t > 0)
    assert not label_flips(t, true, both, [own, anchor], 0.42).any()
    # after the pass the window loses one robot and keeps the other under the wrong name: that frame
    # still votes, by which of the anchor's robots it sits on
    one = np.c_[np.ones(len(t), bool), t <= 0.2]
    flip = label_flips(t, seen, one, [own, anchor], 0.42)
    assert np.array_equal(flip, t > 0)


def test_weapon_fall_inside_a_contact_is_kept_as_a_heard_hit():
    """A weapon fall the video saw no hit for counts as a hit when the robots were together then (a bite
    inside a shove), with the weapon's numbers and no velocity change; one with the robots apart does not."""
    from types import SimpleNamespace
    from roborcv.camera import Calibration
    from roborcv.pipeline import heard_hits
    from roborcv.track import TrackResult
    from roborcv.uncertainty import Quantity
    rng = np.random.default_rng(2)
    cam = synth.standard_cameras(FLOOR, 640, 360, rng)[0]
    cal = Calibration(cam.name, "sim", 640, 360, cam.theta.copy(), np.eye(9) * 1e-6, FLOOR, 1.0, 20)
    t = np.arange(0, 20, 1 / 30)
    a = np.c_[np.zeros_like(t), np.zeros_like(t)]
    b = np.where((t > 4) & (t < 6), 0.15, 0.9)[:, None] * [1.0, 0.0]          # together from 4 to 6 s
    uv = np.stack([cal.to_image(np.c_[p, np.full(len(t), 0.045)]) for p in (a, b)], 1)
    F = len(t)
    ref = TrackResult(cam.name, t, uv, np.ones((F, 2)), np.repeat(((t > 4) & (t < 6))[:, None], 2, 1),
                      np.zeros((F, 2), bool), np.full((F, 2), np.nan), np.ones((F, 2)), np.ones((F, 2, 2)),
                      np.zeros((F, 2)), np.zeros(F), np.zeros(F), np.full((F, 2), np.nan), np.zeros(F), meta={"calib": cal})
    q = lambda n, v: Quantity(f"weapon_A.{n}", "-", np.full(100, v))
    fall = lambda tf, hit_t: dict(t_drop=(tf, tf + 0.02), hit_t=hit_t, weapon="A", speed_pre=q("speed_pre", 200.0),
                                  speed_post=q("speed_post", 140.0), speed_ratio=q("speed_ratio", 0.7),
                                  ke_lost=q("ke_lost_fraction", 0.51))
    an = SimpleNamespace(impacts=[fall(5.0, None), fall(12.0, None), fall(5.5, 5.4)])
    out = heard_hits(an, ref, 3, 0.045)
    assert [round(h["t"], 2) for h in out] == [5.0]
    assert "weapon_A.ke_lost_fraction" in out[0]["result"].quantities and out[0]["heard_only"]
    assert "not seen apart for 2.0" in out[0]["result"].diagnostics["flags"][0]


def test_weapon_fall_inside_a_short_contact_becomes_a_hit_candidate():
    """A weapon fall inside a contact short enough for one hit window to hold the robots apart on both
    sides is a hit candidate, centred on the contact; one inside a long contact, a fall a hit already took,
    and a second fall in the same contact are not."""
    from types import SimpleNamespace
    from roborcv.camera import Calibration
    from roborcv.pipeline import heard_candidates
    from roborcv.track import TrackResult
    from roborcv.uncertainty import Quantity
    rng = np.random.default_rng(2)
    cam = synth.standard_cameras(FLOOR, 640, 360, rng)[0]
    cal = Calibration(cam.name, "sim", 640, 360, cam.theta.copy(), np.eye(9) * 1e-6, FLOOR, 1.0, 20)
    t = np.arange(0, 20, 1 / 30)
    together = ((t > 4) & (t < 6)) | ((t > 10) & (t < 10.4))      # a 2 s shove and a 0.4 s contact
    a = np.c_[np.zeros_like(t), np.zeros_like(t)]
    b = np.where(together, 0.15, 0.9)[:, None] * [1.0, 0.0]
    uv = np.stack([cal.to_image(np.c_[p, np.full(len(t), 0.045)]) for p in (a, b)], 1)
    F = len(t)
    ref = TrackResult(cam.name, t, uv, np.ones((F, 2)), np.repeat(together[:, None], 2, 1),
                      np.zeros((F, 2), bool), np.full((F, 2), np.nan), np.ones((F, 2)), np.ones((F, 2, 2)),
                      np.zeros((F, 2)), np.zeros(F), np.zeros(F), np.full((F, 2), np.nan), np.zeros(F), meta={"calib": cal})
    q = lambda n, v: Quantity(f"weapon_A.{n}", "-", np.full(100, v))
    fall = lambda tf, hit_t, w="A": dict(t_drop=(tf, tf + 0.02), hit_t=hit_t, weapon=w, speed_pre=q("speed_pre", 200.0),
                                         speed_post=q("speed_post", 140.0), speed_ratio=q("speed_ratio", 0.7),
                                         ke_lost=q("ke_lost_fraction", 0.51))
    an = SimpleNamespace(impacts=[fall(5.0, None), fall(10.1, None), fall(10.25, None, "B"), fall(10.3, 10.2)])
    out = heard_candidates(an, ref, 3, 0.045, window=0.6)
    assert len(out) == 1 and out[0]["heard"] == "A" and out[0]["t_fall"] == 10.1
    assert abs(out[0]["t"] - 10.2) < 0.03 and np.isnan(out[0]["dv"])


def test_unresolved_velocity_change_is_an_upper_limit():
    from roborcv.hits import is_resolved
    rng = np.random.default_rng(3)
    noise = rng.normal(0.0, 2.2, (2000, 2))
    assert not is_resolved(noise)                 # |dv| of pure noise still has a median near 2.6 m/s
    assert is_resolved(noise / 2.2 * 1.0 + [4.0, 0.0])


def test_launch_near_hit_drops_the_airborne_robot_only():
    """A robot in the air is off the floor plane, so its numbers for a hit near a launch are not valid; the
    robot that stayed down keeps its own (a spinner's recoil hop must not throw away what it did to the other
    robot). Pair numbers go with the airborne one; a launch of an unknown robot drops the whole hit."""
    from types import SimpleNamespace
    from roborcv.events import Event, Evidence
    from roborcv.hits import HitResult, NOT_VALID_NOTE
    from roborcv.pipeline import flag_launches
    from roborcv.uncertainty import Quantity
    rec = SimpleNamespace(names=("A", "B"))

    def hit(t_):
        r = HitResult(t_hit=t_, gap=(t_ - 0.01, t_ + 0.01), diagnostics={"flags": [], "valid": True})
        r.quantities = {k: Quantity(k, "m/s", np.ones(4)) for k in ("slot0.dv", "slot1.dv", "momentum_ratio")}
        return dict(t=t_, result=r)
    near, far = hit(52.7), hit(20.0)
    flag_launches(SimpleNamespace(record=rec, hits=[near, far], events=[Event("launch", 0, 52.4, 57.8, 0.6, [])]))
    d, q = near["result"].diagnostics, near["result"].quantities
    assert d["valid"] and d["dropped_slots"] == [0] and "launch of A" in d["flags"][0]
    assert q["slot0.dv"].notes.startswith(NOT_VALID_NOTE) and q["momentum_ratio"].notes.startswith(NOT_VALID_NOTE)
    assert q["slot1.dv"].notes == "" and far["result"].diagnostics["flags"] == []
    unknown = hit(52.7)
    flag_launches(SimpleNamespace(record=rec, hits=[unknown], events=[Event("launch", None, 52.4, 57.8, 0.6, [])]))
    assert unknown["result"].diagnostics["valid"] is False
    pushed = hit(52.7)                                      # a push already not measured stays not measured
    pushed["result"].diagnostics["valid"] = False
    flag_launches(SimpleNamespace(record=rec, hits=[pushed], events=[Event("launch", 0, 52.4, 57.8, 0.6, [])]))
    assert pushed["result"].diagnostics["valid"] is False
    # one event gathered throws seen at 34.4 and 48.5 s, an AI moment the first explains (35.5 s) and a
    # commentary claim no seen lift explains (29.0 s): a hit at 41 s, between the throws, is on the floor
    ev = [Evidence("vision", "launch", t_, 0, 1.0, "lift") for t_ in (34.4, 48.5)] + \
        [Evidence("moment", "launch", 35.5, 0, 1.0, "THROWN"), Evidence("transcript", "launch", 29.0, 0, 1.0, "flies")]
    hits = {t_: hit(t_) for t_ in (31.0, 41.0, 48.9)}
    flag_launches(SimpleNamespace(record=rec, hits=list(hits.values()), events=[Event("launch", 0, 29.0, 48.5, 0.99, ev)]))
    assert [hits[t_]["result"].diagnostics.get("dropped_slots", []) for t_ in (31.0, 41.0, 48.9)] == [[0], [], [0]]


def test_pipeline_entry_points_exist():
    from roborcv import pipeline
    for name in ("process_fight", "gate_cameras", "flag_launches", "track_camera", "fine_views", "check_bump"):
        assert hasattr(pipeline, name), name


def test_rpm_attribution_follows_the_recurring_tone():
    from roborcv.ask import FightTones, rpm_answer
    fam = lambda hz, on: dict(f0_hz=hz, full_hz=hz, full_lo_hz=hz * 0.97, full_hi_hz=hz * 1.02, seconds_on=on, n_points=50)
    fights = [FightTones("t1", "g1", "A", [fam(400.0, 60), fam(250.0, 80)]),
              FightTones("t2", "g2", "B", [fam(405.0, 50), fam(610.0, 90)]),
              FightTones("t3", "g3", "C", [fam(810.0, 40)])]          # only the 2nd harmonic caught here
    ans = rpm_answer("X", fights)
    assert ans["weapon"]["fights"] == 3
    assert abs(ans["weapon"]["rpm"] - 405 * 60) < 0.03 * 405 * 60
    # one tooth: a tone an octave below in most fights is the rotation, the loud one its 2nd harmonic
    low = [FightTones(f"t{i}", f"g{i}", "O", [fam(400.0 + i, 60), fam(200.0 + i, 20)]) for i in range(3)]
    assert abs(rpm_answer("X", low)["weapon"]["rpm"] - 401 * 60) < 0.03 * 401 * 60
    assert abs(rpm_answer("X", low, teeth=1)["weapon"]["rpm"] - 200.5 * 60) < 0.03 * 200 * 60


def _stop_scene(same_look: bool):
    """Robot 1 drives into robot 0 and shoves it a little way; robot 0 stops there (dead) while robot 1
    carries on across the floor."""
    rng = np.random.default_rng(7)
    cam = synth.standard_cameras(FLOOR, 960, 540, rng)[0]
    corners, edges = synth.simulated_clicks(cam, FLOOR, rng)
    cal = calibrate(cam.name, "sim", cam.width, cam.height, FLOOR, corners, edges, height_prior_m=(1.3, 0.15))
    bg = synth.render_background(cam, FLOOR)
    a = synth.SynthPathRobot(0.22, 0.18, 0.06, 1.33, (40, 40, 210), (30, 30, 120),
                             np.array([[-0.2, -0.8, -0.8, 0.0], [0.8, -0.1, -0.1, 0.4], [1.0, -0.1, -0.1, 0.4],
                                       [1.4, 0.15, -0.25, 0.6], [3.5, 0.15, -0.25, 0.6]]))
    b = synth.SynthPathRobot(0.22, 0.18, 0.06, 1.33, *(((40, 40, 210), (30, 30, 120)) if same_look else
                                                       ((210, 160, 40), (120, 90, 30))),
                             np.array([[-0.2, 0.8, 0.8, 3.0], [1.0, 0.13, 0.12, 3.3], [1.4, 0.38, -0.02, 3.3],
                                       [2.2, 0.95, -0.4, 3.3], [3.5, 1.0, -0.45, 3.3]]))
    return rng, cam, cal, bg, [a, b]


@pytest.mark.parametrize("whole_fight_bg,same_look", [(True, False), (False, True)])
def test_stopped_robot_keeps_its_track(whole_fight_bg, same_look):
    """The stopped robot sinks into the rolling background: its track must stay where it stopped (found
    again against the whole-fight background, or held there), and never jump onto the robot driving off."""
    import cv2
    from roborcv.camera import backproject
    from roborcv.track import RobotTracker, foreground
    rng, cam, cal, bg, robots = _stop_scene(same_look)
    tr = RobotTracker(cal, bg, np.array([r.state(-0.2)[0][0] for r in robots]), 0.04, centroid_z=0.03)
    (_, bg_a), = list(synth.render_frames(cam, bg, robots[:1], 0.0, 3.0, 3.0, rng))[:1]   # robot 0 parked
    rows = []
    for ts, fr in synth.render_frames(cam, bg, robots, 0.0, -0.2, 3.4, rng):
        t = ts - cam.clock_offset
        if t > 1.6 and tr.bg is bg:       # the block background now holds the parked robot
            tr.bg = bg_a
            if whole_fight_bg:
                tr.bg_global = bg
                tr.parked = cv2.dilate(foreground(bg_a, bg, tr.mask)[0].astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
        o = tr.step(fr, 1 / cam.fps)
        if t > 1.8:
            rows.append((t, o["uv"].copy(), bool(o["held"][0])))
    n_seen = n_held = 0
    for t, uv, held in rows:
        n_held += held
        tru = np.array([r.state(t)[0][0] for r in robots])
        for s in range(2):
            if np.isfinite(uv[s]).all():
                xy = backproject(cal.theta, uv[s][None], 0.03, cal.cx, cal.cy)[0, :2]
                assert np.linalg.norm(xy - tru[s]) < 0.3, (t, s)       # never on the other robot
                n_seen += s == 0
    if whole_fight_bg:
        assert n_seen > 0.8 * len(rows)       # and found again against the whole-fight background
    assert n_seen + n_held > 0.8 * len(rows)  # seen, or known to be still where it stopped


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


def test_low_camera_height_gauge():
    """A low camera finds a robot where the high cameras put it and reads its top and bottom heights,
    on the floor and in the air."""
    import cv2
    from roborcv.camera import Calibration
    from roborcv.synth import look_at_camera
    from roborcv.witness import is_low, measure, pixel_rays
    W, H = 640, 360
    sc = look_at_camera("low", [-2.5, -2.4, 0.55], [0.0, 0.0, 0.1], 420.0, -0.05, 0.0, W, H)
    cal = Calibration("low", "test", W, H, sc.theta, np.eye(9) * 1e-8, (4.8768, 4.8768), 0.5, 20)
    assert is_low(cal)
    rays = pixel_rays(cal, H, W)
    rng = np.random.default_rng(1)
    bg = np.clip(120 + rng.normal(0, 4, (H, W, 3)), 0, 255).astype(np.uint8)
    p, L, Hb = np.array([0.4, 0.3]), 0.30, 0.12
    for z0 in (0.0, 0.35):
        img = bg.copy()
        c = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * L / 2 + p
        X = np.r_[np.c_[c, np.full(4, z0)], np.c_[c, np.full(4, z0 + Hb)]]
        uv = cal.to_image(X)
        cv2.fillConvexPoly(img, cv2.convexHull(np.round(uv).astype(np.int32)), (40, 60, 200))
        fg = np.abs(img.astype(np.int16) - bg.astype(np.int16)).max(2) > 30
        z_top, z_bot, xs, ys = measure(fg, cal, rays, p, 0.21, 0.14)
        assert abs(z_top - (z0 + Hb)) < 0.05 and abs(z_bot - z0) < 0.05, (z0, z_top, z_bot)


def test_low_camera_synced_from_where_the_robots_are_found():
    """A low camera whose floor motion cannot be matched is put on the anchor's clock by trying every lag
    and keeping the one that finds both robots where the high cameras put them."""
    import cv2
    from roborcv.camera import Calibration
    from roborcv.synth import look_at_camera
    from roborcv.witness import scan_lag
    W, H = 640, 360
    sc = look_at_camera("low", [-2.5, -2.4, 0.55], [0.0, 0.0, 0.1], 420.0, -0.05, 0.0, W, H)
    cal = Calibration("low", "test", W, H, sc.theta, np.eye(9) * 1e-8, (4.8768, 4.8768), 0.5, 20)
    rng = np.random.default_rng(2)
    bg = np.clip(120 + rng.normal(0, 4, (H, W, 3)), 0, 255).astype(np.uint8)
    path = lambda ta: np.array([[0.9 * np.sin(ta / 1.3), 0.8 * np.cos(ta / 1.9)],
                                [-0.8 * np.cos(ta / 1.7), 0.9 * np.sin(ta / 2.3)]])
    t_f = np.arange(0, 60, 1 / 60)
    fused = (t_f, np.stack([path(ta) for ta in t_f]), np.ones((len(t_f), 2), bool))
    lag, offset = 0.93, 10.0
    samples = []
    for tf in offset + np.arange(1.0, 58.0, 1.0):
        img = bg.copy()
        for p in path(tf - offset - lag):        # this camera shows each moment lag seconds late
            c = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * 0.15 + p
            uv = cal.to_image(np.r_[np.c_[c, np.zeros(4)], np.c_[c, np.full(4, 0.12)]])
            cv2.fillConvexPoly(img, cv2.convexHull(np.round(uv).astype(np.int32)), (40, 60, 200))
        samples.append((tf, img))
    found, q = scan_lag(samples, cal, [(offset + 30.0, bg)], fused, 0.21, 0.14, offset)
    assert abs(found - lag) < 0.05 and q >= 1.5, (found, q)


@pytest.mark.parametrize("lit_from_start", [True, False])
def test_lost_robot_never_settles_on_the_parked_house_bot(lit_from_start):
    """A house bot is parked all fight, so it is part of the background; only a light on it shows up as
    foreground, and that light looks exactly like robot 1 (the worst case). Robot 1 drops out of sight,
    then drives about in plain view.
    Light blinking from the start: the tracker has seen it is scenery, so the track never goes there.
    Light coming on only once robot 1 is lost: nothing tells it from robot 1 lying there, but the track
    must go back to the real robot once that drives, and never return to the house bot."""
    from itertools import chain
    from roborcv.camera import backproject
    from roborcv.track import RobotTracker
    rng = np.random.default_rng(11)
    cam = synth.standard_cameras(FLOOR, 960, 540, rng)[0]
    cam.fps = 30.0
    corners, edges = synth.simulated_clicks(cam, FLOOR, rng)
    cal = calibrate(cam.name, "sim", cam.width, cam.height, FLOOR, corners, edges, height_prior_m=(1.3, 0.15))
    box_xy = np.array([-0.8, 0.8])
    still = lambda xy: np.array([[-9.0, *xy, 0.0], [99.0, *xy, 0.0]])
    box = synth.SynthPathRobot(0.5, 0.5, 0.12, 20.0, (150, 150, 155), (90, 90, 95), still(box_xy))
    looks = ((40, 40, 210), (30, 30, 120)), ((210, 160, 40), (120, 90, 30))
    lamp = synth.SynthPathRobot(0.22, 0.18, 0.06, 1.33, *looks[1], still(box_xy))
    bg = synth.render_background(cam, FLOOR)
    synth._draw_robot(bg, cam, box_xy, 0.0, box)
    a = synth.SynthPathRobot(0.22, 0.18, 0.06, 1.33, *looks[0],
                             np.array([[0.0, -0.9, -0.9, 0.0], [1.5, 0.2, -0.9, 0.0], [3.0, -0.6, -0.5, 1.0],
                                       [5.0, 0.0, -0.9, 0.0], [8.0, -0.7, -0.6, 1.0]]))
    b = synth.SynthPathRobot(0.22, 0.18, 0.06, 1.33, *looks[1],
                             np.array([[0.0, 0.9, 0.9, 3.0], [1.5, 0.9, -0.3, 3.0], [3.0, 0.3, 0.6, 2.0],
                                       [4.5, 0.9, 0.3, 2.0], [6.0, 0.2, 0.2, 3.0], [8.0, 0.9, -0.8, 3.0]]))
    gone, back, end = 3.0, 4.5, 8.0           # robot 1 is out of sight between gone and back
    frames = chain(synth.render_frames(cam, bg, [a, b], 0.0, 0.0, gone, rng),
                   synth.render_frames(cam, bg, [a], 0.0, gone, back, rng),
                   synth.render_frames(cam, bg, [a, b], 0.0, back, end, rng))
    tr = RobotTracker(cal, bg, np.array([r.state(0.0)[0][0] for r in (a, b)]), 0.04, centroid_z=0.03)
    t_prev, on_box, good = -1.0, [], []
    for ts, fr in frames:
        t = ts - cam.clock_offset
        if t - t_prev < 0.5 / cam.fps:
            continue                          # the frame shared by two stretches
        t_prev = t
        if (t % 0.5 < 0.4) if lit_from_start else (t > gone + 0.2):
            synth._draw_robot(fr, cam, box_xy, 0.0, lamp)
        uv = tr.step(fr, 1 / cam.fps)["uv"][1]
        xy = backproject(cal.theta, uv[None], 0.03, cal.cx, cal.cy)[0, :2] if np.isfinite(uv).all() else np.full(2, np.nan)
        if t > gone + 0.2 and np.linalg.norm(xy - box_xy) < 0.35:
            on_box.append(round(t, 2))
        if t > back + 2.0:
            good.append(np.linalg.norm(xy - b.state(t)[0][0]) < 0.15)
    if lit_from_start:
        assert not on_box, on_box
    assert np.mean(good) > 0.9 and not [t for t in on_box if t > back + 2.0], (np.mean(good), on_box)


def test_hit_window_keeps_the_contact_for_the_resolver():
    """A hit window keeps, for each frame where the robots touch or nearly do, the foreground around them
    at half resolution, and a colour map learned from the frames where they were apart that says which
    robot each pixel looks like (positive: robot 0)."""
    from roborcv.camera import project
    from roborcv.pipeline import ContactGrab
    from roborcv.track import RobotTracker, run_tracker
    rng = np.random.default_rng(4)
    robots, (t0, t1), T = synth.random_shove_scenario(rng, colors="distinct", contact_s=0.5)
    cam = synth.standard_cameras(FLOOR, 960, 540, rng)[0]
    cam.fps = 30.0
    corners, edges = synth.simulated_clicks(cam, FLOOR, rng)
    cal = calibrate(cam.name, "sim", cam.width, cam.height, FLOOR, corners, edges, height_prior_m=(1.3, 0.15))
    bg = synth.render_background(cam, FLOOR)
    tr = RobotTracker(cal, bg, np.array([r.state(t0)[0][0] for r in robots]), 0.04, centroid_z=0.03)
    grab = ContactGrab(tr)
    frames = ((ts - cam.clock_offset, f) for ts, f in synth.render_frames(cam, bg, robots, 0.0, t0, t1, rng))
    res = run_tracker(frames, tr, cam.name, on_frame=grab)
    w = grab.window(cal, cam.name, res)
    assert w is not None and w["llr"] is not None and w["calib"].width == cam.width // 2
    touching = (w["t"] > 0.05) & (w["t"] < T - 0.05)
    assert touching.sum() >= 0.8 * T * cam.fps
    sides = []
    for k in np.flatnonzero(touching):
        x0, y0 = w["offsets"][k]
        for s, r in enumerate(robots):
            p = r.state(w["t"][k])[0][0]
            u, v = project(w["calib"].theta, np.array([[p[0], p[1], 0.03]]), w["calib"].cx, w["calib"].cy)[0]
            i, j = int(round(v)) - y0, int(round(u)) - x0
            assert w["masks"][k][i, j]                          # the robot is inside the kept foreground
            sides.append((s, float(w["llr"][k][max(i - 1, 0):i + 2, max(j - 1, 0):j + 2].mean())))
    for s in range(2):
        vals = np.array([v for k, v in sides if k == s])
        assert np.mean(vals > 0 if s == 0 else vals < 0) > 0.9, (s, vals)


def test_hit_window_keeps_the_parting_as_well_as_the_approach():
    """Frames are kept from KEEP_S before the robots close in to KEEP_S after they part again: a hit
    throws them apart within a few frames, and the resolver needs positions on both sides of the touch."""
    from roborcv.pipeline import KEEP_S, ContactGrab

    class _Tracker:
        def _radius_px(self, uv, s):
            return 10.0

    grab = ContactGrab(_Tracker())
    frame, fg = np.zeros((200, 400, 3), np.uint8), np.zeros((200, 400), bool)
    ts = np.arange(0, 1.2, 1 / 60)
    for t in ts:
        sep = 20.0 if 0.5 <= t < 0.6 else 100.0          # touching (under 3 radii) for 0.1 s
        uv = np.array([[150.0, 100.0], [150.0 + sep, 100.0]])
        grab(float(t), dict(missing=np.zeros(2, bool), uv=uv, fg=fg, merged=np.zeros(2, bool)), frame)
    kept = np.array([r[0] for r in grab.rows])
    assert abs(kept.min() - (0.5 - KEEP_S)) < 0.02 and abs(kept.max() - (0.6 + KEEP_S)) < 0.02, (kept.min(), kept.max())
    assert np.all(np.diff(kept) > 0)                     # each frame once, in order


def test_lost_robot_does_not_take_a_light_streak():
    """The stage light turns red, which one gain cannot undo, so colours say nothing, and a light streak on
    the rail shows as a robot-sized blob that stays put. Robot 1 is out of sight when the streak appears:
    its track must never take the streak, and must take robot 1 once that drives about again."""
    from itertools import chain
    from roborcv.camera import backproject
    from roborcv.track import RobotTracker
    rng = np.random.default_rng(5)
    cam = synth.standard_cameras(FLOOR, 960, 540, rng)[0]
    cam.fps = 30.0
    corners, edges = synth.simulated_clicks(cam, FLOOR, rng)
    cal = calibrate(cam.name, "sim", cam.width, cam.height, FLOOR, corners, edges, height_prior_m=(1.3, 0.15))
    looks = ((40, 40, 210), (30, 30, 120)), ((210, 160, 40), (120, 90, 30))
    streak_xy = np.array([-1.0, -0.5])         # 0.9 m from where robot 1 vanishes
    streak = synth.SynthPathRobot(0.22, 0.18, 0.02, 1.33, (235, 235, 255), (200, 200, 230),
                                  np.array([[-9.0, *streak_xy, 0.0], [99.0, *streak_xy, 0.0]]))
    bg = synth.render_background(cam, FLOOR)
    a = synth.SynthPathRobot(0.22, 0.18, 0.06, 1.33, *looks[0],
                             np.array([[0.0, 0.6, 0.6, 0.0], [2.0, 0.6, -0.5, 0.0], [4.0, 0.2, 0.6, 1.0],
                                       [6.0, 0.7, -0.4, 0.0], [8.0, 0.3, 0.5, 1.0]]))
    b = synth.SynthPathRobot(0.22, 0.18, 0.06, 1.33, *looks[1],
                             np.array([[0.0, -0.6, -0.6, 3.0], [2.0, -0.6, 0.3, 3.0], [3.5, -0.4, -0.2, 2.0],
                                       [5.0, 0.0, -0.7, 2.0], [6.5, -0.5, 0.4, 3.0], [8.0, 0.0, -0.6, 3.0]]))
    gone, red, back, end = 2.0, 2.4, 3.5, 8.0      # robot 1 is out of sight between gone and back
    frames = chain(synth.render_frames(cam, bg, [a, b], 0.0, 0.0, gone, rng),
                   synth.render_frames(cam, bg, [a], 0.0, gone, back, rng),
                   synth.render_frames(cam, bg, [a, b], 0.0, back, end, rng))
    tr = RobotTracker(cal, bg, np.array([r.state(0.0)[0][0] for r in (a, b)]), 0.04, centroid_z=0.03)
    t_prev, on_streak, good, odd = -1.0, [], [], []
    for ts, fr in frames:
        t = ts - cam.clock_offset
        if t - t_prev < 0.5 / cam.fps:
            continue                          # the frame shared by two stretches
        t_prev = t
        if t > red:
            synth._draw_robot(fr, cam, streak_xy, 0.0, streak)
            fr = np.clip(fr * np.array([0.55, 0.6, 1.05]), 0, 255).astype(np.uint8)
        uv = tr.step(fr, 1 / cam.fps)["uv"][1]
        odd.append(tr.light_changed if t > red + 0.1 else not tr.light_changed)
        xy = backproject(cal.theta, uv[None], 0.03, cal.cx, cal.cy)[0, :2] if np.isfinite(uv).all() else np.full(2, np.nan)
        if t > red and np.linalg.norm(xy - streak_xy) < 0.35:
            on_streak.append(round(t, 2))
        if t > back + 1.5:
            good.append(np.linalg.norm(xy - b.state(t)[0][0]) < 0.15)
    assert np.mean(odd) > 0.95                # the light change is one the tracker cannot undo
    assert not on_streak and np.mean(good) > 0.8, (on_streak, np.mean(good))


def test_worker_runs_jobs_side_by_side(tmp_path, monkeypatch):
    """The laptop worker runs several jobs at once, refuses bad ones, and files every job as done."""
    import json
    import threading
    import time as _t
    from roborcv import worker
    live, peak, lock = [0], [0], threading.Lock()

    def fake(job, root, repo, pull_log, timeout_s, workers=None):
        with lock:
            live[0] += 1
            peak[0] = max(peak[0], live[0])
        _t.sleep(0.4)
        with lock:
            live[0] -= 1
        return dict(id=job["id"], exit_code=0)

    monkeypatch.setattr(worker, "run_job", fake)
    (tmp_path / "inbox").mkdir()
    for i in range(3):
        (tmp_path / "inbox" / f"j{i}.json").write_text(json.dumps({"id": f"j{i}", "cmd": "process", "args": ["a", "b"]}))
    (tmp_path / "inbox" / "bad.json").write_text(json.dumps({"id": "bad", "cmd": "rm", "args": []}))
    worker.main(str(tmp_path), poll_s=0.05, once=True, parallel=2)
    assert peak[0] == 2
    assert sorted(f.name for f in (tmp_path / "inbox" / "done").glob("*.json")) == ["bad.json", "j0.json", "j1.json", "j2.json"]
    assert (tmp_path / "outbox" / "rejected_bad.json").exists()


def test_worker_never_runs_a_job_twice(tmp_path, monkeypatch):
    """A second worker started while one is alive does not start; a job a stopped worker had taken is run
    again; a live worker leaves a heartbeat that says it is alive and when it stopped."""
    import json
    import os
    import time as _t
    from roborcv import worker
    ran = []
    monkeypatch.setattr(worker, "run_job", lambda job, *a, **k: ran.append(job["id"]) or dict(id=job["id"], exit_code=0))
    (tmp_path / "inbox" / "running").mkdir(parents=True)
    job = json.dumps({"id": "j0", "cmd": "process", "args": ["a", "b"]})
    (tmp_path / "inbox" / "j0.json").write_text(job)
    (tmp_path / "worker_status.json").write_text(json.dumps({"pid": os.getpid() + 1, "unix": _t.time()}))
    worker.main(str(tmp_path), poll_s=0.05, once=True)
    assert ran == [] and (tmp_path / "inbox" / "j0.json").exists()          # the other worker is alive
    (tmp_path / "worker_status.json").write_text(json.dumps({"pid": os.getpid() + 1, "unix": _t.time() - 60}))
    (tmp_path / "inbox" / "j0.json").replace(tmp_path / "inbox" / "running" / "j0.json")   # taken, never finished
    worker.main(str(tmp_path), poll_s=0.05, once=True)
    assert ran == ["j0"] and (tmp_path / "inbox" / "done" / "j0.json").exists()
    beat = json.loads((tmp_path / "worker_status.json").read_text())
    assert beat["pid"] == os.getpid() and beat["stopped"]


def test_worker_heartbeat_survives_a_locked_status_file(tmp_path, monkeypatch):
    """Windows refuses to replace a file another program has open: the heartbeat retries, then skips."""
    import json
    from pathlib import Path
    from roborcv import worker
    calls = []
    real = Path.replace

    def locked(self, target, fail=[3]):
        calls.append(1)
        if fail[0]:
            fail[0] -= 1
            raise PermissionError("in use")
        return real(self, target)
    monkeypatch.setattr(Path, "replace", locked)
    worker._beat(tmp_path, waiting=1)                       # locked 3 times, then written
    assert len(calls) == 4 and json.loads((tmp_path / "worker_status.json").read_text())["waiting"] == 1
    monkeypatch.setattr(Path, "replace", lambda self, target: (_ for _ in ()).throw(PermissionError("in use")))
    worker._beat(tmp_path, waiting=2)                       # locked throughout: skipped, no error
    assert json.loads((tmp_path / "worker_status.json").read_text())["waiting"] == 1


def test_knocked_camera_is_turned_back_into_one_view():
    """A camera knocked 3 degrees mid-fight: the knock is found and its frames line up with the rest."""
    import cv2
    from roborcv.camera import Calibration, rodrigues, rotation_to_rvec
    from roborcv.pipeline import stabilize
    rng = np.random.default_rng(5)
    cam0 = synth.standard_cameras(FLOOR, 640, 360, rng)[1]
    R0 = rodrigues(cam0.theta[3:6])
    C = -R0.T @ cam0.theta[6:9]
    a = np.radians(3.0)
    R1 = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]) @ R0
    cam1 = synth.SynthCamera("Red", np.r_[cam0.theta[:3], rotation_to_rvec(R1), -R1 @ C], 640, 360)
    bg0, bg1 = synth.render_background(cam0, FLOOR), synth.render_background(cam1, FLOOR)
    noisy = lambda im: np.clip(im + rng.normal(0, 2.0, im.shape), 0, 255).astype(np.uint8)
    samples = [(float(t), noisy(bg0 if t < 15 else bg1)) for t in range(40)]
    cal0 = Calibration("Red", "sim", 640, 360, cam0.theta.copy(), np.eye(9) * 1e-6, FLOOR, 1.0, 20)
    stab, notes = stabilize(samples, cal0)
    assert stab is not None and len(stab.cuts) == 1 and 14 < stab.cuts[0] < 15, notes
    floor = stab.cal.floor_mask(360, 640, 0.1) & stab.seen(5.0, 360, 640)
    before = np.abs(bg0.astype(int) - bg1.astype(int)).max(2)[floor].mean()
    after = np.abs(stab.warp(5.0, bg0).astype(int) - bg1.astype(int)).max(2)[floor].mean()
    assert after < 0.25 * before and after < 3.0, (before, after)


def test_late_knock_is_found_after_the_floor_has_changed():
    """Debris piles up, robots drive about and the light drifts, so a minute in the frame no longer matches
    the first one; a 3 px knock then must still be found where it happens."""
    import cv2
    from roborcv.pipeline import _jumps
    rng = np.random.default_rng(7)
    bg = synth.render_background(synth.standard_cameras(FLOOR, 640, 360, rng)[1], FLOOR).astype(np.float32)
    debris, piled = np.zeros_like(bg), np.zeros(bg.shape[:2], bool)
    g = []
    for t in range(90):
        for _ in range(40):
            x, y = rng.integers(60, 580), rng.integers(60, 300)
            piled[y:y + 2, x:x + 6] = True
            debris[y:y + 2, x:x + 6] = rng.uniform(0, 255, 3)
        im = np.where(piled[..., None], debris, bg) * (1.0 + 0.15 * np.sin(t / 9.0))
        if t >= 70:                     # the knock pans the whole view, floor and debris alike
            im = cv2.warpAffine(im, np.float32([[1, 0, 3.0], [0, 1, 0]]), (640, 360), borderMode=cv2.BORDER_REPLICATE)
        for k in range(2):
            c = (int(320 + 200 * np.sin(t / (5 + k))), int(180 + 100 * np.cos(t / (7 - k))))
            cv2.rectangle(im, (c[0] - 15, c[1] - 15), (c[0] + 15, c[1] + 15), (40, 40, 40), -1)
        im = np.clip(im + rng.normal(0, 2.0, im.shape), 0, 255).astype(np.uint8)
        g.append(np.float32(cv2.cvtColor(cv2.resize(im, (320, 180), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)))
    assert _jumps(g) == [0, 70]


def test_relabelling_uses_stretches_where_one_robot_is_lost():
    """After a scrum one track is lost and the other carries the wrong robot until they swap back:
    the colours of the lone robot alone must correct that stretch."""
    from roborcv.identity import reidentify
    from roborcv.track import SIG_BINS, TrackResult
    t = np.arange(0, 9, 1 / 30)
    F = len(t)
    looks = np.zeros((2, SIG_BINS))
    looks[0, :10], looks[1, 40:50] = 0.1, 0.1
    on = np.zeros(F, int)                            # which robot slot 0 is on (slot 1 holds the other)
    on[(t >= 3.5) & (t < 6.0)] = 1
    rng = np.random.default_rng(1)
    app = np.stack([looks[on], looks[1 - on]], 1) + rng.uniform(0, 0.01, (F, 2, SIG_BINS))
    app /= app.sum(-1, keepdims=True)
    merged = np.zeros((F, 2), bool)
    missing = np.zeros((F, 2), bool)
    merged[(t >= 3.0) & (t < 3.5)] = True
    merged[(t >= 6.0) & (t < 6.5)] = True
    missing[(t >= 3.5) & (t < 6.0), 1] = True
    app[merged | missing] = 0
    uv = np.stack([np.c_[100 + 10 * t, 100 + 0 * t], np.c_[300 + 0 * t, 200 + 5 * t]], 1)
    z2, z = np.zeros((F, 2)), np.zeros(F)
    tr = TrackResult("cam", t, uv, z2 + 400, merged, missing, z2, z2 + 1, np.zeros((F, 2, 2)), z2, z, z, np.zeros((F, 2)),
                     z, 640, 360, app=app)
    i = int(np.argmin(np.abs(t - 5.0)))
    near = lambda h, k: np.abs(h - looks[k] / looks[k].sum()).sum()
    assert near(tr.app[i, 0], 1) < near(tr.app[i, 0], 0)                 # slot 0 holds robot 1 here
    rep = reidentify(tr, ref_window=(0.3, 2.5))
    assert near(tr.app[i, 1], 1) < near(tr.app[i, 1], 0) and tr.missing[i, 0]   # now slot 1 does
    assert max(d["p_wrong"] for d in rep["decisions"]) < 0.05                    # and is sure of it


def test_names_are_uncertain_after_a_long_contact_colour_cannot_check():
    """The relabelling's posterior: a stretch between two well-seen ones is pinned by them, but after a
    long contact with no colour evidence the names could be swapped, and those hits stay out of one
    robot's pooled numbers."""
    from roborcv import store
    from roborcv.identity import _label_posterior
    cost = lambda z: [np.logaddexp(0, -z), np.logaddexp(0, z)]
    p = _label_posterior(np.array([cost(8), cost(0), cost(8)]), np.array([0, 0.02, 0.25]))
    assert p[1] < 0.02
    p = _label_posterior(np.array([cost(8), cost(0)]), np.array([0, 0.25]))
    assert 0.2 < p[1] < 0.3
    con = store.connect(":memory:")
    con.execute("INSERT INTO fights (fight_id, weight_class) VALUES ('f', 12)")
    for hid, p_id in ((1, 0.001), (2, 0.3), (3, None)):
        con.execute("INSERT INTO hits (hit_id, fight_id, t, valid, identity_p) VALUES (?, 'f', 1.0, 1, ?)", (hid, p_id))
        con.execute("INSERT INTO quantities (fight_id, hit_id, robot, slot, name, samples) VALUES ('f', ?, 'larg', 0, 'dv', ?)",
                    (hid, store._blob(np.full(4, float(hid)))))
    got = sorted(float(x[0]) for x in store.pooled_samples(con, "dv", robot="larg"))
    assert got == [1.0, 3.0]                       # the hit whose names may be swapped is left out
    assert len(store.pooled_samples(con, "dv")) == 3


def test_weapon_numbers_pool_only_tones_whose_owner_is_known(tmp_path):
    """A weapon tone's energy losses and spin-ups count for a robot only when the tone is its own with
    enough probability; unresolved losses (upper limits) and other weight classes stay out."""
    from roborcv import store
    con = store.connect(":memory:")
    con.execute("INSERT INTO fights (fight_id, weight_class) VALUES ('f', 12), ('g', 12), ('h', 30)")
    for fid, lab, ke, note in (("f", "A", 0.1, "weapon A"), ("f", "A", 0.5, "weapon A; unresolved: silent"),
                               ("f", "B", 0.2, "weapon B"), ("g", "A", 0.3, "weapon A"), ("h", "A", 0.4, "weapon A")):
        con.execute("INSERT INTO quantities (fight_id, name, p50, notes) VALUES (?, ?, ?, ?)",
                    (fid, f"weapon_{lab}.ke_lost_fraction", ke, note))
    con.execute("INSERT INTO spinups (fight_id, label, t90_p50) VALUES ('f', 'A', 2.5), ('g', 'A', 3.5)")
    csv_path = tmp_path / "owners.csv"
    csv_path.write_text("fight_id,weapon,robot,p\nf,A,larg,0.97\nf,A,supernova,0.02\nf,B,supernova,0.6\n"
                        "g,A,larg,0.5\ng,A,blackrose,0.5\nh,A,larg,0.99\n", encoding="utf-8")
    owners = store.read_owner_probs(csv_path)
    assert owners[("f", "A")] == {"larg": 0.97, "supernova": 0.02}
    pw = store.pooled_weapon(con, owners, min_p=0.9, weight_class=12)
    assert set(pw) == {"larg"}                      # f/B and g/A are not owned at p >= 0.9; h is 30 lb
    assert pw["larg"]["ke_lost_fraction"] == [(0.1, 0.97)]
    assert pw["larg"]["spinup_t90_s"] == [(2.5, 0.97)]
    assert [v for v, _ in store.pooled_weapon(con, owners)["larg"]["ke_lost_fraction"]] == [0.1, 0.4]


def test_witness_column_near_a_low_camera_stays_in_bounds():
    """Columns near a low camera's own plane: overflowed pixel coordinates once made each polygon fill
    take seconds, hanging a fight. Every column is either skipped or lies within reach of the image."""
    from roborcv.camera import Calibration, rodrigues
    from roborcv.witness import COLUMN_TOP_M, column
    cam = synth.standard_cameras(FLOOR, 640, 360, np.random.default_rng(2))[1]
    cal = Calibration("Red", "sim", 640, 360, cam.theta.copy(), np.eye(9) * 1e-6, FLOOR, 1.0, 20)
    R = rodrigues(cal.theta[3:6])
    C = -R.T @ cal.theta[6:9]
    along = R[2, :2] / np.linalg.norm(R[2, :2])                # across the camera plane, on the floor
    for s_ in np.linspace(-1.5, 1.5, 3001):
        hull = column(cal, C[:2] + s_ * along, 0.26, -0.05, COLUMN_TOP_M)
        assert hull is None or np.abs(hull).max() <= 4 * 640


def test_two_high_cameras_find_a_launch():
    """A robot thrown 0.4 m up: the two cameras' rays meet above the floor, and only during the flight."""
    from roborcv.camera import Calibration, project
    from roborcv.pipeline import FightResult, high_lifts
    from roborcv.track import TrackResult
    cams = synth.standard_cameras(FLOOR, 640, 360, np.random.default_rng(4))
    t = np.arange(0, 6, 1 / 60)
    F = len(t)
    fly = (t > 2.0) & (t < 2.0 + 2 * np.sqrt(2 * 0.4 / 9.81))                   # 0.4 m apex
    z0 = 0.03 + np.where(fly, 0.4 - 0.5 * 9.81 * (t - 2.0 - np.sqrt(2 * 0.4 / 9.81)) ** 2, 0.0)
    P = [np.c_[0.3 * np.sin(t), 0.2 * t - 0.6, z0], np.c_[-0.5 + 0 * t, 0.4 + 0 * t, 0.03 + 0 * t]]
    out = FightResult(record=None)
    for cam in (cams[0], cams[1]):
        cal = Calibration(cam.name, "sim", 640, 360, cam.theta.copy(), np.eye(9) * 1e-6, FLOOR, 1.0, 20)
        uv = np.stack([project(cam.theta, P[s], cam.cx, cam.cy) for s in range(2)], 1)
        z2, z = np.zeros((F, 2)), np.zeros(F)
        tr = TrackResult(cam.name, t, uv, z2 + 400, z2.astype(bool), z2.astype(bool), z2, z2 + 1, np.zeros((F, 2, 2)), z2,
                         z, z, np.zeros((F, 2)), z, 640, 360)
        tr.meta["calib"] = cal
        tr.meta["video_lag_s"] = 0.0
        out.tracks[cam.name] = tr
    out.anchor = cams[0].name
    lifts = high_lifts(out)
    assert len(lifts) == 1 and lifts[0][2] == 0 and abs(lifts[0][3] - 0.4) < 0.03, lifts
    assert 2.0 < lifts[0][0] < lifts[0][1] < 2.0 + 2 * np.sqrt(2 * 0.4 / 9.81)
    del out.tracks[cams[1].name].meta["video_lag_s"]       # clocks never matched: rays of two moments
    assert high_lifts(out) == []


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


@pytest.mark.skipif(__import__("os").name == "nt", reason="process groups are POSIX here")
def test_worker_timeout_stops_the_whole_job(tmp_path):
    """A timed-out job's camera processes must not run on, orphaned."""
    import os
    import subprocess
    import sys
    import time
    from roborcv import worker
    pid_file = tmp_path / "child.pid"
    code = ("import subprocess, sys, time; p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)']); "
            f"open({str(pid_file)!r}, 'w').write(str(p.pid)); time.sleep(60)")
    proc = subprocess.Popen([sys.executable, "-c", code], start_new_session=True)
    for _ in range(100):
        if pid_file.exists() and pid_file.read_text():
            break
        time.sleep(0.05)
    child = int(pid_file.read_text())
    worker._kill_tree(proc)
    assert proc.poll() is not None
    for _ in range(60):
        try:
            os.kill(child, 0)
            if open(f"/proc/{child}/status").read().find("State:\tZ") >= 0:
                break                      # killed, waiting to be reaped
        except (ProcessLookupError, FileNotFoundError):
            break
        time.sleep(0.05)
    else:
        raise AssertionError("the job's own child process is still running")


def test_overlay_video_draws_the_tracks(tmp_path):
    """The diagnostic video shows each robot's ring where the robot is, and its CSV has the same
    positions as the truth, frame by frame."""
    import csv
    import av
    from fractions import Fraction
    from roborcv.overlay import render_overlay
    from roborcv.track import RobotTracker, run_tracker
    rng = np.random.default_rng(9)
    cam = synth.standard_cameras(FLOOR, 640, 360, rng)[0]
    cam.fps, cam.clock_offset = 30.0, 0.0
    corners, edges = synth.simulated_clicks(cam, FLOOR, rng)
    cal = calibrate(cam.name, "sim", cam.width, cam.height, FLOOR, corners, edges, height_prior_m=(1.3, 0.15))
    bg = synth.render_background(cam, FLOOR)
    robots = [synth.SynthPathRobot(0.22, 0.18, 0.06, 1.33, top, side, np.array(keys)) for top, side, keys in (
        ((40, 40, 210), (30, 30, 120), [[0.0, -0.6, -0.4, 0.0], [1.5, 0.2, -0.4, 1.0]]),
        ((210, 160, 40), (120, 90, 30), [[0.0, 0.5, 0.5, 3.0], [1.5, -0.2, 0.4, 2.0]]))]
    frames = list(synth.render_frames(cam, bg, robots, 0.0, 0.0, 1.5, rng))     # fight clock, with jitter
    off = 0.01                                                                     # video clock = fight clock + off
    video = tmp_path / "cam.mp4"
    with av.open(str(video), "w") as c:
        st = c.add_stream("libx264", rate=30)
        st.width, st.height, st.pix_fmt, st.time_base = 640, 360, "yuv420p", Fraction(1, 90000)
        for ts, f in frames:
            vf = av.VideoFrame.from_ndarray(f, format="bgr24")
            vf.pts, vf.time_base = int(round((ts + off) * 90000)), Fraction(1, 90000)
            for pkt in st.encode(vf):
                c.mux(pkt)
        for pkt in st.encode():
            c.mux(pkt)
    tr = run_tracker(iter(frames), RobotTracker(cal, bg, np.array([r.state(0.0)[0][0] for r in robots]), 0.04,
                                                centroid_z=0.03), cam.name)
    out = tmp_path / "overlay.mp4"
    info = render_overlay(str(video), off, tr, cal, ("Red", "Blue"), 0.03, 0.13, 0.2, 1.2, out,
                          hits=[(0.7, True, "Red: dv 1.00 [0.50, 1.50] m/s")], events=[("fire", "Red", 0.3, 0.5, 0.9)])
    assert 28 <= info["frames"] <= 32
    rows = list(csv.DictReader(open(info["csv"])))
    errs = [np.linalg.norm(np.array([float(r_[f"{n}_x"]), float(r_[f"{n}_y"])]) - rb.state(float(r_["t"]))[0][0])
            for r_ in rows for n, rb in zip(("Red", "Blue"), robots) if r_[f"{n}_state"] == "clean"]
    assert len(errs) > 50 and np.median(errs) < 0.03
    with av.open(str(out)) as c:
        img = next(c.decode(video=0)).to_ndarray(format="bgr24")
    t0 = float(rows[0]["t"])
    ring = np.c_[np.cos(np.linspace(0, 2 * np.pi, 16)), np.sin(np.linspace(0, 2 * np.pi, 16))] * 0.13
    P = cal.to_image(np.c_[robots[0].state(t0)[0][0] + ring, np.full(16, 0.03)]).astype(int)
    hues = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[P[:, 1], P[:, 0]]
    assert np.mean((np.abs(hues[:, 0].astype(int) - 165) < 12) & (hues[:, 1] > 80)) > 0.4     # the pink ring is drawn there


def test_push_hit_is_measured_at_first_touch():
    """A head-on hit that turns into a 0.6 s shove (the old fit can only call that a push): through the
    contact the impact is found at first touch and both robots' velocity changes are measured."""
    from roborcv.validate import run_contact_trial
    r = run_contact_trial(2, n_draws=300)
    assert r["valid"] and -0.04 < r["gap"][0] <= r["gap"][1] < 0.04
    for q in ("slot0.dv", "slot1.dv"):
        assert abs(r[q]["p50"] - r[q]["truth"]) < 0.25 * r[q]["truth"]


def test_heading_turned_to_the_front_learned_from_driving():
    """The look template's zero is arbitrary: the robot's front comes from how it drives (along its heading,
    mostly forwards), so the heading drawn is where the robot points, not 60 degrees off it. A fifth of the
    driving is a slide at random angles (knocked about), which the peak ignores."""
    from roborcv.camera import Calibration
    from roborcv.pipeline import forward_heading
    from roborcv.track import TrackResult
    cam = synth.standard_cameras(FLOOR, 640, 360, np.random.default_rng(3))[0]
    cal = Calibration("Overhead", "sim", 640, 360, cam.theta.copy(), np.eye(9) * 1e-6, FLOOR, 1.0, 20)
    t = np.arange(0, 20, 1 / 30)
    F = len(t)
    back = (t % 5) > 4                                        # a second of every five in reverse
    ang = np.cumsum(np.where(back, -1.2, 1.2) / 30)           # 1.2 m/s round a 1 m circle
    p0 = np.c_[np.cos(ang), np.sin(ang)]
    heading = ang + np.pi / 2                                 # the front: along the forward travel
    xy = np.stack([p0, np.zeros((F, 2))], 1)
    uv = np.stack([cal.to_image(np.c_[xy[:, s], np.full(F, 0.05)]) for s in range(2)], 1)
    rng = np.random.default_rng(4)
    theta = np.stack([heading + 1.0 + rng.normal(0, 0.1, F), np.zeros(F)], 1)   # template zero 1 rad off
    slid = rng.random(F) < 0.2
    theta[slid, 0] += rng.uniform(-np.pi, np.pi, slid.sum())
    z2, z = np.zeros((F, 2)), np.zeros(F)
    tr = TrackResult("cam", t, uv, z2 + 400, np.zeros((F, 2), bool), np.zeros((F, 2), bool), theta, z2 + 1,
                     np.zeros((F, 2, 2)), z2, z, z, np.zeros((F, 2)), z, 640, 360)
    tr.meta["calib"] = cal
    hf = forward_heading(tr, 0.05)
    assert hf[0]["ok"] and not hf[1]["ok"]                    # the parked robot never drove: no front
    err = np.angle(np.exp(1j * (tr.theta[~slid, 0] - heading[~slid])))
    assert abs(np.median(err)) < 0.05
    # upside down for the second half: another template, on its own zero (2.5 rad off), gets its own turn
    flip = t >= 10
    th2 = theta.copy()
    th2[flip, 0] += 1.5
    tr.theta, tr.look = th2, np.stack([flip.astype(int), np.full(F, -1)], 1)
    hf = forward_heading(tr, 0.05)
    assert hf[0]["ok"] and hf[0]["looks"] == 2
    for side in (~flip, flip):
        err = np.angle(np.exp(1j * (tr.theta[side & ~slid, 0] - heading[side & ~slid])))
        assert abs(np.median(err)) < 0.05


def test_contact_ends_when_one_robot_is_seen_alone_again():
    """Larg thrown out of view at 11.3 s: Supernova is alone and its usual size 0.1 s later, so the contact
    ends there (not when Larg is found again) and only Larg goes unmeasured. A blob twice a robot's size is
    both robots (one on the other): that does not end it."""
    from roborcv.hits import ViewTrack, contact_gap
    t = np.arange(0, 2, 1 / 30)
    g0 = ~((t > 1.0) & (t < 1.1))
    g1 = ~((t > 1.0) & (t < 1.6))
    area = np.full(len(t), 100.0)
    views = [[ViewTrack("oh", None, t, np.zeros((len(t), 2)), g0, area=area)],
             [ViewTrack("oh", None, t, np.zeros((len(t), 2)), g1, area=area)]]
    lo, hi = contact_gap(views, 1.05, prefer="oh")
    assert lo <= 1.0 and abs(hi - 1.1) < 0.04
    area[(t >= 1.1) & (t < 1.3)] = 200.0                     # carrying the other robot: one blob, twice the size
    lo, hi = contact_gap(views, 1.05, prefer="oh")
    assert abs(hi - 1.3) < 0.04


def test_hit_windows_are_saved_for_later_checks(tmp_path):
    """Each hit's gap and every camera's window of both robots go to one npz, keyed by hit time and camera."""
    from types import SimpleNamespace
    from roborcv.export import save_windows
    from roborcv.hits import HitResult, ViewTrack
    cal = SimpleNamespace(width=1920, height=1080)
    t = np.arange(5) / 60
    v = [[ViewTrack(c, cal, t, np.full((5, 2), s + 1.0), np.ones(5, bool), theta=np.full(5, 0.5 * s))
          for c in ("Overhead", "contact")] for s in range(2)]
    res = SimpleNamespace(hits=[dict(t=13.5341, result=HitResult(t_hit=13.5341, gap=(13.45, 13.62)), views=v),
                                dict(t=22.37, result=None)])            # a heard hit has no windows
    save_windows(tmp_path / "w.npz", res)
    z = np.load(tmp_path / "w.npz")
    assert np.allclose(z["13.534.gap"], [13.45, 13.62])
    assert z["13.534.contact.uv"].shape == (5, 2, 2) and np.allclose(z["13.534.contact.uv"][:, 1], 2.0)
    assert z["13.534.Overhead.good"].shape == (5, 2) and list(z["13.534.Overhead.wh"]) == [1920, 1080]
    assert np.allclose(z["13.534.contact.theta"][:, 1], 0.5)
    # every contact the resolver worked through goes too, measured or not, without looking like a hit
    res.contacts = [dict(gap=np.array([20.219, 20.253]), t=t, sizes=np.ones((2, 3)), xy=np.zeros((5, 2, 2)),
                         yaw=np.zeros((5, 2)), ok=np.ones((5, 2), bool))]
    save_windows(tmp_path / "w2.npz", res)
    z = np.load(tmp_path / "w2.npz")
    assert np.allclose(z["contact@20.219.span"], [20.219, 20.253]) and z["contact@20.219.xy"].shape == (5, 2, 2)
    assert sorted(k for k in z.files if k.endswith(".gap")) == ["13.534.gap"]


def test_report_gives_the_reason_a_robot_was_not_measured_not_how_the_hit_was_timed():
    """Flags that say how a hit was measured (through the contact, timed from the audio click) are not
    the reason a robot went unmeasured: the report gives the real reason, or says the robot was not
    tracked cleanly when there is none."""
    from types import SimpleNamespace
    from roborcv.report import fight_text
    rec = SimpleNamespace(names=["A", "B"], weight_class=12, cage=1, win_method="KO", winner_slot=0)
    info = ["measured through the contact, at first touch", "impact time from the audio click: 3.000 s (sd 2 ms)"]
    hits = [dict(t=3.0, result=SimpleNamespace(quantities={}, diagnostics=dict(flags=list(info)))),
            dict(t=5.0, result=SimpleNamespace(quantities={}, diagnostics=dict(flags=["not seen after the contact"] + info)))]
    text = fight_text(SimpleNamespace(record=rec, tracks={}, notes=[], hits=hits, events=[]))
    lines = [l.strip() for l in text.splitlines() if l.strip().startswith(("A:", "B:"))]
    assert lines[0] == "A: not measured (robot not tracked cleanly before and after)", lines
    assert lines[2] == "A: not measured (not seen after the contact)", lines


def test_monte_carlo_velocity_fits_all_draws_at_once_as_one_at_a_time():
    """The Monte Carlo fits every draw in one batch, frames a draw leaves out weighted zero: each draw's
    velocity and variance are what the one-draw fit gives on that draw's frames alone."""
    from roborcv.hits import _segment_fit, _velocity_draws
    rng = np.random.default_rng(3)
    n, D = 12, 30
    t = np.sort(rng.uniform(-0.3, 0.3, n))
    tau = t[None] + rng.normal(0, 0.004, (D, 1))
    P = (np.c_[2.0 * t, -t] + 0.3 * t[:, None] ** 2)[None] + rng.normal(0, 0.01, (D, n, 2))
    P[:, 5] = np.nan                                  # a frame no draw uses
    sig = rng.uniform(0.003, 0.02, n)
    use = (rng.random((D, n)) < 0.6) & np.isfinite(P).all(2)
    use[:, [0, 11]] = True
    tau[:, 5] = np.nan                                # nor does it have a time
    for drift in (0.0, 16.0):
        v, var = _velocity_draws(tau, P, sig, use, drift=drift)
        for d in range(D):
            m = use[d]
            f = _segment_fit(tau[d][m], P[d][m], sig[m], drift=drift)
            assert np.allclose(v[d], f["coef"][1], rtol=1e-8, atol=1e-10)
            assert np.isclose(var[d], f["var_v"], rtol=1e-8)
            if not drift:
                assert np.isclose(var[d], f["cov_unit"][1, 1] * max(1.0, f["chi2"] / max(f["dof"], 1)), rtol=1e-8)


def test_velocity_interval_holds_when_the_acceleration_drifts():
    """A robot's acceleration drifts while it drives (a random walk away from the impact, as measured on
    real 4K windows). Segments fitted with that drift in their covariance hold the true velocity at the
    impact in their 90% intervals about 90% of the time; without it far less often (the fit's own
    residuals cannot see a drift that bends the path smoothly)."""
    from roborcv import synth
    from roborcv.hits import _segment_fit
    rng = np.random.default_rng(11)
    q = 20.0
    t = 0.02 + np.arange(16) / 60                     # the after-hit frames, impact at 0
    inside = {0.0: [], q: []}
    for _ in range(400):
        dp = synth.drift_path(rng, q, q, span=0.4)
        P = np.c_[2.0 * t, -1.0 * t] + np.stack([np.interp(t, dp[:, 0], dp[:, k]) for k in (1, 2)], 1)
        P += rng.normal(0.0, 0.003, P.shape)
        for drift in inside:
            f = _segment_fit(t, P, np.full(len(t), 0.003), drift=drift)
            z = (f["coef"][1] - [2.0, -1.0]) / np.sqrt(f["var_v"])
            inside[drift] += list(np.abs(z) < 1.645)
    assert 0.85 < np.mean(inside[q]) < 0.95, np.mean(inside[q])
    assert np.mean(inside[0.0]) < 0.75, np.mean(inside[0.0])


def test_synthetic_wander_matches_the_measured_one():
    """synth's centroid wander grows with the time between frames as measured on the n batch (one camera,
    per axis: 2.5 mm over 33 ms, 6.3 mm over 0.13 s, 9.8 mm over 0.27 s for 0.45 m robots), and a drift
    path leaves the robot's position and velocity at the hit unchanged."""
    from roborcv import synth
    rng = np.random.default_rng(2)
    w = np.concatenate([synth.centroid_wander(rng, 120, 60.0, synth.WANDER_SD * 0.45) for _ in range(300)], 1)
    w = w.reshape(120, -1)
    for lag, mm in ((2, 2.5), (8, 6.3), (16, 9.8)):
        got = 1000 * np.sqrt(0.5 * np.mean((w[lag:] - w[:-lag]) ** 2))
        assert abs(got - mm) < 0.25 * mm, (lag, got)
    dp = synth.drift_path(rng, 12.0, 16.5)
    k = np.flatnonzero(dp[:, 0] == 0.0)[0]
    assert np.allclose(dp[k, 1:], 0.0) and np.allclose(dp[k + 1, 1:], 0.0, atol=1e-6) and np.allclose(dp[k - 1, 1:], 0.0, atol=1e-6)


def test_heading_reads_a_robot_whose_underside_looks_different():
    """A robot that drives upside down shows a different face: one template fits only one side. With two
    looks every frame gets a heading, each side on its own constant zero, and the side is reported."""
    import cv2
    from roborcv.track import PATCH_N, headings
    rng = np.random.default_rng(5)
    c = (PATCH_N - 1) / 2

    def face(top):
        g = np.zeros((PATCH_N, PATCH_N), np.uint8)
        cv2.rectangle(g, (12, 16), (36, 32), 120, -1)                       # the body, same outline both ways
        if top:
            cv2.rectangle(g, (30, 18), (35, 30), 230, -1)                   # a bright wedge at the front
            cv2.line(g, (14, 18), (26, 18), 40, 2)                          # a dark stripe along one side
        else:
            cv2.circle(g, (17, 24), 3, 240, -1), cv2.circle(g, (25, 28), 2, 30, -1)   # wheels and a hole
            cv2.line(g, (14, 30), (34, 20), 220, 2)
        return g

    F = 400
    true = np.cumsum(rng.normal(0, 0.15, F))
    up = np.arange(F) >= 240                                                 # flipped for the last 160 frames
    P = np.zeros((F, PATCH_N, PATCH_N), np.uint8)
    for i in range(F):
        M = cv2.getRotationMatrix2D((c, c), -np.degrees(true[i]), 1.0)
        M[:, 2] += rng.normal(0, 1.0, 2)
        g = cv2.warpAffine(face(not up[i]), M, (PATCH_N, PATCH_N), flags=cv2.INTER_LINEAR)
        P[i] = np.where(g > 0, np.clip(g + rng.normal(0, 6, g.shape), 1, 255), 0).astype(np.uint8)
    th, conf, look = headings(P, looks=2)
    assert np.mean(look[~up] == look[0]) > 0.95 and np.mean(look[up] != look[0]) > 0.95
    for side in (~up, up):
        ok = side & np.isfinite(th)
        assert ok.sum() > 0.8 * side.sum()
        err = np.angle(np.exp(1j * (th[ok] - true[ok])))
        err = np.angle(np.exp(1j * (err - np.angle(np.mean(np.exp(1j * err))))))
        assert np.degrees(np.std(err)) < 4
    th1, _ = headings(P)                    # one template reads the other side off its own zero, or not at all
    ok = np.isfinite(th1)
    e = np.angle(np.exp(1j * (th1[ok] - true[ok])))
    assert np.degrees(np.sqrt(-2 * np.log(abs(np.mean(np.exp(1j * e)))))) > 20      # circular spread


def test_overlay_fills_a_blurred_fast_robots_heading_from_its_travel():
    """Too blurred to read at speed: the drawing points the robot along its travel, with the front nearest
    the closest heading read. Reversing keeps the front; slow, or more than 1 s from any reading, nothing."""
    from roborcv.overlay import travel_headings
    t = np.arange(0, 4, 1 / 60)
    F = len(t)
    x = np.where(t < 1.5, 1.2 * t, 1.8 - 1.2 * (t - 1.5))              # forward 1.5 s, then reverse
    x = np.where(t > 2.5, x[np.searchsorted(t, 2.5)] - 0.2 * (t - 2.5), x)  # then creeps back at 0.2 m/s
    xy = np.stack([np.c_[x, np.zeros(F)], np.full((F, 2), 3.0)], 1)
    th = np.full((F, 2), np.nan)
    th[[0, 100], 0] = 0.0                                                # read twice, front along +x
    out = travel_headings(t, xy, np.ones((F, 2), bool), th)
    fwd, rev = (t > 0.2) & (t < 1.3), (t > 1.7) & (t < 2.3)
    assert np.allclose(np.cos(out[fwd, 0]), 1, atol=1e-6)               # driving forwards: along travel
    assert np.allclose(np.cos(out[rev, 0]), 1, atol=1e-6)               # reversing: still points at the front
    assert np.isnan(out[t > 2.8, 0]).all()                              # too slow, and over 1 s from a reading
    assert np.isnan(out[:, 1]).all()                                     # never read: no front to keep


def test_hit_after_segment_starts_when_the_robots_part_unless_it_is_a_shove():
    """Robots often stay touching a while with the weapon exchange inside (Larg v Supernova 70.79 s: touch at
    70.70 s, apart at 70.87 s): frames still in contact are not the hit's result, so the after-hit fit starts
    when the boxes part. A contact too long for one impact is a shove after the hit: it starts at first touch."""
    from roborcv.pipeline import after_contact
    t = np.round(np.arange(70.437, 71.11, 1 / 30), 3)
    sep = np.interp(t, [70.437, 70.703, 70.77, 70.87, 71.1], [0.7, 0.015, -0.047, 0.20, 1.4])
    ok = np.ones(len(t), bool)
    ok[(t > 70.79) & (t < 70.85)] = False                         # blurred at the weapon strike: not sure
    hi = after_contact(t, sep, ok, 70.703, 70.67, 70.87)
    assert 70.84 < hi < 70.9
    assert after_contact(t, sep, ok, 70.703, 70.67, 70.87, max_contact_s=0.1) == 70.703      # a shove
    assert after_contact(t, np.where(t > 70.703, -0.01, sep), ok, 70.703, 70.67, 70.95) == 70.95   # never parts


def test_audio_clicks_are_looked_for_up_to_first_touch_not_until_the_robots_part():
    """The audio offset comes from clicks inside every hit's impact window. Larg v Supernova e5 passed the
    gap stretched to the parting instead: the offset's sd went 9 to 17 ms and clicks moved on hits with no
    resolved contact at all (56.09 s: 56.046 to 56.094 s)."""
    from roborcv.pipeline import impact_window, touch_time
    gap, touch = (56.035, 56.123), (56.035, 56.123, 56.056)
    assert impact_window(gap, touch) == (56.035, 56.056)
    assert impact_window((30.087, 30.187), None) == (30.087, 30.187)        # no resolved touch: the gap as is
    m, sd = touch_time(gap, touch)
    assert abs(m - 56.0455) < 1e-9 and abs(sd - 0.021 / np.sqrt(12)) < 1e-9


def test_blob_assignment_never_fails_on_a_blob_neither_robot_may_take():
    """Grandeur v Grim Ripper (nov26pro 12 lb): both high cameras stopped with "cost matrix is infeasible"
    when the only blob cost inf for both tracks. Such a pair is simply not made."""
    from roborcv.track import assign
    inf = np.inf
    assert assign(np.ones((2, 1), bool), np.array([[inf], [inf]])) == []
    assert assign(np.ones((2, 1), bool), np.array([[inf], [0.5]])) == [(1, 0)]
    assert assign(np.array([[True, False], [True, True]]), np.array([[0.2, 0.1], [0.3, 0.9]])) == [(0, 0), (1, 1)]


def test_weapon_loudness_follows_the_robot_that_owns_it():
    """A tone whose level falls 20 dB per decade of one robot's distance to the microphone is weighted
    about 1 on that robot and about 0 on the other, even while the other robot moves too."""
    from roborcv.weapon import WeaponTimeline, loudness_evidence, RATE
    rng = np.random.default_rng(3)
    T = 40.0
    t = np.arange(0, T, 1 / RATE)
    tp = np.arange(0, T, 1 / 60)
    d0 = 2.5 + 1.5 * np.sin(2 * np.pi * tp / 7.0)            # the owner drives toward and away from the mic
    d1 = 3.0 + 1.2 * np.sin(2 * np.pi * tp / 5.3 + 1.0)
    amp = 1.0 / np.interp(t, tp, d0)
    x = sum(amp * np.sin(2 * np.pi * k * 200.0 * t) / k for k in (1, 2, 3)) + 0.02 * rng.normal(size=t.size)
    tf = np.arange(0, T, 0.02)
    tl = WeaponTimeline("A", tf, np.full(tf.size, 200.0), np.full(tf.size, 0.5), np.ones(tf.size), 200.0)
    r = loudness_evidence(x.astype(np.float32), RATE, 0.0, [tl], tp, np.stack([d0, d1], 1))[0]
    w = r["abs"]["w"]
    assert 0.8 < w[0] < 1.2 and abs(w[1]) < 0.2 and r["abs"]["p_slot0"] > 0.95
    assert r["frames"] > 1500 and r["seconds"] >= 35


def test_track_export_keeps_how_each_front_was_decided(tmp_path):
    from roborcv.track import TrackResult
    F = 5
    z2 = np.zeros((F, 2))
    tr = TrackResult("cam", np.arange(F, dtype=float), np.zeros((F, 2, 2)), z2, np.zeros((F, 2), bool),
                     np.zeros((F, 2), bool), z2, z2, z2, z2, z2, z2, np.zeros((F, 2, 2)), np.zeros(F), 640, 360)
    tr.meta["heading_front_info"] = [dict(ok=True, n=46, peak=3.2, front=1.0, front_from="driving at the other robot"),
                                     dict(ok=False, n=4)]
    tr.save(tmp_path / "t.npz")
    back = TrackResult.load(tmp_path / "t.npz").meta["heading_front_info"]
    assert back[0]["front_from"] == "driving at the other robot" and back[0]["peak"] == 3.2 and back[1] == dict(ok=False, n=4)


def test_auto_calibration_is_checked_against_where_the_camera_usually_sits():
    from roborcv.camera import Calibration
    from roborcv.autocal import usual_camera_center
    cam = "Cage-1-Ceiling-High"
    usual = usual_camera_center(cam, skip_key="nhrl_oct26_cage1")
    own = Calibration.load(f"calibrations/nhrl_oct26_cage1/{cam}.yaml").center
    assert np.linalg.norm(own - usual) < 0.3                     # a checked fit sits on the usual mount
    wrong = np.array([-2.44, 2.43, 0.60])                        # an auto fit that passed its own checks
    assert np.linalg.norm(wrong - usual) > 0.6
    assert usual_camera_center("Cage-9-Nowhere-High") is None


def test_worker_runs_fights_at_low_priority(tmp_path, monkeypatch):
    """A job runs below normal priority, so the computer's owner keeps a responsive machine."""
    import os
    import subprocess
    from roborcv import worker
    seen = {}

    class FakeProc:
        def __init__(self, cmd, **kw):
            seen.update(kw, cmd=cmd)

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(worker, "_git", lambda *a: subprocess.CompletedProcess(a, 0, "abc", ""))
    monkeypatch.setattr(worker.subprocess, "Popen", FakeProc)
    worker.run_job({"id": "j0", "cmd": "process", "args": ["a", "b"]}, tmp_path, tmp_path, "", 10)
    if os.name == "nt":
        assert seen["creationflags"] & subprocess.BELOW_NORMAL_PRIORITY_CLASS
    elif worker.shutil.which("nice"):
        assert seen["cmd"][:3] == ["nice", "-n", "10"]


def _synthetic_cage_view(cal, house_bot=True):
    """A cage floor as an overhead camera sees it: grey floor that is unevenly lit, a dark logo in the
    middle of the picture, pink and cyan corner zones, dark surroundings, a house bot against the skirt."""
    H, W = cal.height, cal.width
    L = cal.floor_m[0]
    c = np.array([[-L / 2, -L / 2, 0], [L / 2, -L / 2, 0], [L / 2, L / 2, 0], [-L / 2, L / 2, 0]])

    def px(X):
        return np.round(cal.to_image(np.asarray(X, float))).astype(np.int32)

    floor = np.zeros((H, W), np.uint8)
    cv2.fillPoly(floor, [np.round(cal.floor_polygon_px()).astype(np.int32)], 1)
    y, x = np.mgrid[0:H, 0:W]
    light = 1.25 - 0.5 * (((x - 0.2 * W) / W) ** 2 + ((y - 0.3 * H) / H) ** 2) / 0.65      # 1.25 down to about 0.6
    img = np.full((H, W, 3), 25.0)
    img[floor > 0] = (np.array([150.0, 140.0, 135.0]) * light[..., None])[floor > 0]
    paint = np.zeros((H, W, 3), np.uint8)
    cv2.fillPoly(paint, [px([c[0], c[0] + [0.9, 0, 0], c[0] + [0, 0.9, 0]])], (180, 60, 255))    # pink, c0
    cv2.fillPoly(paint, [px([c[2], c[2] - [1.2, 0, 0], c[2] - [0, 1.2, 0]])], (220, 200, 60))    # cyan, c2
    paint[floor == 0] = 0
    cv2.rectangle(paint, (W // 2 - 90, int(0.6 * H) - 60), (W // 2 + 90, int(0.6 * H) + 60), (120, 60, 40), -1)
    if house_bot:
        cv2.fillPoly(paint, [px([[0.9, -2.75, 0], [3.0, -2.75, 0], [3.0, -1.9, 0], [0.9, -2.2, 0]])],
                     (40, 60, 90))
    img[paint.any(2)] = paint[paint.any(2)]
    return cv2.GaussianBlur(np.clip(img, 0, 255).astype(np.uint8), (0, 0), 1.0)


def test_auto_calibration_copes_with_uneven_light_a_logo_under_the_seed_and_a_house_bot():
    # nhrl_oct25 Cage 1 and nhrl_sep26pro Cage 8 Overhead: one floor colour from a small central patch
    # lost half the floor to the light falling off (a wrong far edge, the camera 0.9 m off its mount)
    # or sat on a logo (no edges at all)
    from roborcv.camera import Calibration, auto_calibrate, floor_corners, floor_region
    true = Calibration.load("calibrations/nhrl_dec26pro_cage1/Cage-1-Overhead-High.yaml")     # sees three edges
    img = _synthetic_cage_view(true)
    floor = floor_region(img, uneven_light=True)[0]
    want = true.floor_mask(true.height, true.width)
    assert (floor & want).sum() / (floor | want).sum() > 0.93
    cal, info = auto_calibrate(img, true.camera, true.cage, true.floor_m, uneven_light=True)
    assert cal is not None, info
    assert info["n_lines"] == 3
    assert np.linalg.norm(cal.center - true.center) < 0.25
    X = floor_corners(*true.floor_m)[[0, 3]]                      # the two corners in view
    assert np.abs(cal.to_image(X) - true.to_image(X)).max() < 3.0


def _look_at(C, target, f_over_w=0.414, W=640, H=360, floor_m=(2.4384, 2.4384), camera="Cage-2-SW-High"):
    from roborcv.camera import Calibration, rotation_to_rvec
    C = np.asarray(C, float)
    fwd = (np.asarray(target, float) - C) / np.linalg.norm(np.asarray(target, float) - C)
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    R = np.array([right, np.cross(fwd, right), fwd])
    th = np.r_[f_over_w * W, -0.045, 0.015, rotation_to_rvec(R), -R @ C]
    return Calibration(camera, "2", W, H, th, np.eye(9) * 1e-6, floor_m, 1.0, 10)


def _render_print(cal, top, skirt_top=220):
    """A camera's view of a cage floor whose print is `top` (a floor_image-style top-down picture). Past
    the floor: the skirt's dark inner face (4 cm), its top (11 cm; light by default, a stronger edge
    than the floor's own), then dark glass."""
    from roborcv.camera import rodrigues
    H, W = cal.height, cal.width
    n = top.shape[0]
    L, Wf = cal.floor_m
    ys, xs = np.mgrid[0:H, 0:W]
    P = backproject(cal.theta, np.c_[xs.ravel() + 0.5, ys.ravel() + 0.5], 0.0, cal.cx, cal.cy)
    ahead = P @ rodrigues(cal.theta[3:6])[2] + cal.theta[8] > 0
    out_by = np.maximum(np.abs(P[:, 0]) - L / 2, np.abs(P[:, 1]) - Wf / 2)
    img = np.full((H * W, 3), 30, np.uint8)
    img[ahead & (out_by > 0) & (out_by < 0.04)] = 15
    img[ahead & (out_by >= 0.04) & (out_by < 0.15)] = skirt_top
    on = ahead & (out_by <= 0)
    j = np.clip(((P[on, 0] + L / 2) / L * n).astype(int), 0, n - 1)
    i = np.clip(((Wf / 2 - P[on, 1]) / Wf * n).astype(int), 0, n - 1)
    img[on] = top[i, j]
    return cv2.GaussianBlur(img.reshape(H, W, 3), (0, 0), 0.8)


def _synthetic_print(n=800, seed=3):
    """Grey floor with pink and cyan corner zones and scattered logos (coloured shapes and white text)."""
    rng = np.random.default_rng(seed)
    top = np.full((n, n, 3), (140, 135, 130), np.uint8)
    cv2.fillPoly(top, [np.array([[0, n], [0, n - 220], [220, n]], np.int32)], (180, 60, 255))     # pink, c0
    cv2.fillPoly(top, [np.array([[n, 0], [n - 220, 0], [n, 220]], np.int32)], (220, 200, 60))     # cyan, c2
    for _ in range(40):
        c = tuple(int(v) for v in rng.integers(40, n - 40, 2))
        col = tuple(int(v) for v in rng.integers(0, 255, 3))
        if rng.random() < 0.5:
            cv2.ellipse(top, c, tuple(int(v) for v in rng.integers(8, 40, 2)), float(rng.uniform(0, 180)), 0, 360, col, -1)
        else:
            cv2.putText(top, "NHRL"[: int(rng.integers(2, 5))], c, cv2.FONT_HERSHEY_SIMPLEX, float(rng.uniform(1, 2.5)),
                        (240, 240, 240), int(rng.integers(3, 7)))
    return top


def test_low_camera_calibrates_from_the_floor_print_through_the_overhead():
    # a low corner camera's floor edges can land on the skirt's top (nhrl_jun26 Cage 2 SW-High: camera put
    # 0.45 m off); the floor print, seen by both it and the Overhead, says where it really is
    from roborcv.camera import calibrate_from_print, floor_image, print_agreement, rotate_world
    top = _synthetic_print()
    over = _look_at([1.1, 0.0, 1.15], [-0.4, 0.0, 0.0], W=1280, H=720, camera="Cage-2-Overhead-High")
    low = _look_at([1.30, -1.32, 0.5], [-0.3, 0.4, 0.0], W=1280, H=720)
    ref_img, img = _render_print(over, top), _render_print(low, top)
    cal, info = calibrate_from_print(img, low.camera, over, ref_img)
    assert cal is not None, info
    assert np.linalg.norm(cal.center - low.center) < 0.08, (cal.center, low.center)
    X = np.c_[np.random.default_rng(0).uniform(-1.2, 1.0, (50, 2)), np.zeros(50)]
    assert np.median(np.linalg.norm(cal.to_image(X) - low.to_image(X), axis=1)) < 2.0
    ref_top = floor_image(over, ref_img)
    assert print_agreement(rotate_world(low, 1), img, *ref_top) < print_agreement(low, img, *ref_top) - 0.3


def test_inner_floor_edge_is_found_past_a_stronger_skirt_top():
    from roborcv.camera import _inner_edge_points
    low = _look_at([1.30, -1.32, 0.5], [-0.3, 0.4, 0.0])
    img = _render_print(low, np.full((800, 800, 3), 140, np.uint8))
    pts = _inner_edge_points(img, low, search_px=30)
    for p in pts[:2]:            # the two edges by the camera's corner, where the skirt is drawn wide enough
        assert len(p) >= 8
        P = low.to_floor(p)
        out_by = np.maximum(np.abs(P[:, 0]), np.abs(P[:, 1])) - 1.2192
        assert np.median(np.abs(out_by)) < 0.02, np.median(out_by)


def test_a_view_whose_floor_runs_into_the_glass_is_fitted_from_its_usual_mount(tmp_path):
    # nhrl_oct26 Cage 2 Overhead: the floor colour runs into the glass on one side, so the floor region
    # finds two edges; checked fits of the same mount, turned and re-fitted to the edges, find it.
    # Cage 5's Overhead has one checked fit of its own, so it borrows the other 3 lb cages' Overheads
    from roborcv.camera import calibrate_from_mount
    from roborcv.autocal import mount_calibrations, usual_camera_center
    import shutil
    from roborcv.autocal import REPO_CALIB_DIR
    small = (2.4384, 2.4384)
    root = tmp_path / "calibrations"        # a fixed set, so later checked fits do not change the test
    for key, cam in (("nhrl_dec25_cage2", "Cage-2"), ("nhrl_dec25_cage6", "Cage-6"), ("nhrl_jun26_cage6", "Cage-6"),
                     ("nhrl_oct26_cage5", "Cage-5"), ("nhrl_oct26_cage6", "Cage-6"), ("nhrl_dec25_cage2", "Cage-2")):
        (root / key).mkdir(parents=True, exist_ok=True)
        for f in (REPO_CALIB_DIR / key).glob(f"{cam}-*.yaml"):
            shutil.copy(f, root / key / f.name)
    starts = mount_calibrations("Cage-5-Overhead-High", "nhrl_jun26_cage5", root=root, floor_m=small)
    assert {"nhrl_dec25_cage2", "nhrl_dec25_cage6", "nhrl_oct26_cage5"} <= {k for k, _ in starts}
    usual = usual_camera_center("Cage-5-Overhead-High", "nhrl_jun26_cage5", root=root, floor_m=small)
    assert np.linalg.norm(usual - [1.1, 0.0, 1.17]) < 0.15
    assert usual_camera_center("Cage-5-Overhead-High", "nhrl_jun26_cage5", root=root) is None   # pooled only with the cage's size
    assert mount_calibrations("Cage-5-Blue-High", root=root, floor_m=small) == []  # low cameras are not pooled
    starts = [s for s in starts if s[0] in ("nhrl_dec25_cage2", "nhrl_dec25_cage6", "nhrl_jun26_cage6",
                                            "nhrl_oct26_cage5", "nhrl_oct26_cage6")]    # keeps the test short
    true = _look_at([0.98, 0.03, 1.06], [-0.5, 0.0, 0.0], f_over_w=0.42, W=1280, H=720, camera="Cage-5-Overhead-High")
    # a dark skirt: this pass snaps to the strongest edge near the start, so a light skirt top pulls it
    img = _render_print(true, np.full((800, 800, 3), (140, 135, 130), np.uint8), skirt_top=15)
    cal, info = calibrate_from_mount(img, true.camera, starts)
    assert cal is not None, info
    # three edges leave the position along the two side edges to the focal prior: about 0.1 m
    assert np.linalg.norm(cal.center - true.center) < 0.15
    far = np.array([[-1.2192, -1.2192, 0], [-1.2192, 1.2192, 0]])   # where the seen edges meet
    assert np.abs(cal.to_image(far) - true.to_image(far)).max() < 4.0

def test_background_median_matches_numpy():
    """The 8-bit sorted median gives the same backgrounds as numpy's median and nanmedian in floats,
    with ties at 255, odd and even counts, and pixels excluded in every frame (plain median there)."""
    import warnings
    from roborcv.track import median_background
    rng = np.random.default_rng(3)
    for n, ch in ((9, 3), (10, 3), (7, 1)):
        shape = (70, 40, ch) if ch > 1 else (70, 40)
        frames = [np.where(rng.random(shape) < 0.2, 255, rng.integers(0, 256, shape)).astype(np.uint8) for _ in range(n)]
        ex = [rng.random((70, 40)) < 0.4 for _ in range(n)]
        for e in ex:
            e[:3, :5] = True                                    # excluded in every frame
        stack = np.stack(frames).astype(np.float32).reshape(n, 70, 40, ch)
        want = np.median(stack, axis=0)
        assert np.array_equal(median_background(frames).reshape(70, 40, ch), np.clip(want + 0.5, 0, 255).astype(np.uint8))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            nan = np.nanmedian(np.where(np.stack(ex)[..., None], np.nan, stack), axis=0)
        nan = np.where(np.isfinite(nan), nan, want)
        got = median_background(frames, exclude=ex).reshape(70, 40, ch)
        assert np.array_equal(got, np.clip(nan + 0.5, 0, 255).astype(np.uint8))


def test_kept_container_gives_the_same_frames(tmp_path):
    """iter_frames(keep=True) seeks in the container it left open: the same frames as a fresh open, in
    any order of windows."""
    import av
    from fractions import Fraction
    from roborcv import media
    video = tmp_path / "v.mp4"
    rng = np.random.default_rng(5)
    with av.open(str(video), "w") as c:
        st = c.add_stream("libx264", rate=30, options={"g": "15"})
        st.width, st.height, st.pix_fmt, st.time_base = 160, 96, "yuv420p", Fraction(1, 30)
        for i in range(120):
            vf = av.VideoFrame.from_ndarray(rng.integers(0, 256, (96, 160, 3), dtype=np.uint8), format="bgr24")
            vf.pts = i
            for pkt in st.encode(vf):
                c.mux(pkt)
        for pkt in st.encode():
            c.mux(pkt)
    wins = [(2.1, 2.6), (0.4, 0.9), (3.0, 3.5), (1.2, 1.4)]
    fresh = [[(t, f.tobytes()) for t, f in media.iter_frames(video, a, b, scale=0.5)] for a, b in wins]
    kept = [[(t, f.tobytes()) for t, f in media.iter_frames(video, a, b, scale=0.5, keep=True)] for a, b in wins]
    assert len(media._KEPT) == 1
    media.close_kept()
    assert not media._KEPT
    assert all(len(f) >= 5 for f in fresh) and kept == fresh




def test_lab_at_pixels_matches_the_whole_frame():
    """Lab worked out at the pixels asked for gives the whole frame's numbers there (every colour, at any
    place in a row), for any number of pixels, none included."""
    from roborcv.track import PixelLab, color_signature, lab_hist
    rng = np.random.default_rng(4)
    img = rng.integers(0, 256, (90, 130, 3), dtype=np.uint8)
    full = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab = PixelLab(img)
    for n in (0, 1, 7, 33, 2000):
        ys, xs = rng.integers(0, 90, n), rng.integers(0, 130, n)
        assert np.array_equal(lab[ys, xs], full[ys, xs])
    pix = np.c_[rng.uniform(-3, 133, 500), rng.uniform(-3, 93, 500)]          # off the edge too: clipped
    assert np.array_equal(color_signature(lab, pix), color_signature(full, pix))
    assert np.array_equal(lab_hist(lab, pix.clip(0, 89)), lab_hist(full, pix.clip(0, 89)))
    allc = np.stack(np.meshgrid(*[np.arange(0, 256, 3)] * 3, indexing="ij"), -1).reshape(-1, 1, 3).astype(np.uint8)
    i = rng.permutation(len(allc))[:5001]
    assert np.array_equal(cv2.cvtColor(allc[i], cv2.COLOR_BGR2LAB), cv2.cvtColor(allc, cv2.COLOR_BGR2LAB)[i])


def test_low_camera_witness_from_kept_foregrounds():
    """The low camera's first pass keeps each frame's foreground and its colours there; the witness pass
    reads those instead of decoding the video again, with the same result as from the frames."""
    from roborcv.camera import Calibration
    from roborcv.synth import look_at_camera
    from roborcv.witness import foregrounds, keep_foreground, kept_foregrounds, watch
    W, H = 640, 360
    sc = look_at_camera("low", [-2.5, -2.4, 0.55], [0.0, 0.0, 0.1], 420.0, -0.05, 0.0, W, H)
    cal = Calibration("low", "test", W, H, sc.theta, np.eye(9) * 1e-8, (4.8768, 4.8768), 0.5, 20)
    rng = np.random.default_rng(6)
    bgs = [(c, np.clip(120 + rng.normal(0, 4, (H, W, 3)), 0, 255).astype(np.uint8)) for c in (10.5, 11.5)]
    path = lambda ta: np.array([[0.9 * np.sin(ta / 1.3), 0.8 * np.cos(ta / 1.9)],
                                [-0.8 * np.cos(ta / 1.7), 0.9 * np.sin(ta / 2.3)]])
    t_f = np.arange(0, 3, 1 / 60)
    fused = (t_f, np.stack([path(ta) for ta in t_f]), np.ones((len(t_f), 2), bool))
    frames = []
    for tf in 10.0 + np.arange(0.0, 2.0, 1 / 30):
        img = bgs[0][1].copy()
        for p, col in zip(path(tf - 10.0), ((40, 60, 200), (200, 160, 40))):
            c = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * 0.15 + p
            uv = cal.to_image(np.r_[np.c_[c, np.zeros(4)], np.c_[c, np.full(4, 0.12)]])
            cv2.fillConvexPoly(img, cv2.convexHull(np.round(uv).astype(np.int32)), col)
        frames.append((tf, np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)))
    kept = [keep_foreground(*x) for x in foregrounds(frames, cal, bgs)]
    a = watch(foregrounds(frames, cal, bgs), cal, bgs, fused, 0.21, 0.14, "low", 0.0, 10.0)
    b = watch(kept_foregrounds(kept), cal, bgs, fused, 0.21, 0.14, "low", 0.0, 10.0)
    assert a.seen.mean() > 0.5 and (a.sig.sum(2) > 0.5).any()
    for k in ("t", "seen", "z_top", "z_bot", "sig", "wall_m"):
        assert np.array_equal(getattr(a, k), getattr(b, k), equal_nan=True), k


def test_weapon_analysis_on_a_thread_matches_step_4():
    """The weapon analysis process_fight starts beside the 4K windows gives step 4's numbers."""
    import pickle
    from concurrent.futures import Future
    from roborcv import audio as audio_mod, weapon as weapon_mod
    from roborcv.pipeline import _weapon_analysis
    sr = 16000
    t = np.arange(0, 30.0, 1 / sr)
    f = np.where(t < 12, 180.0, np.where(t < 13, 120.0, 175.0))          # a weapon losing speed at a hit
    x = (0.3 * np.sin(2 * np.pi * np.cumsum(f) / sr) + 0.01 * np.random.default_rng(1).normal(size=t.size)).astype(np.float32)
    job = Future()
    job.set_result((sr, x, 0.0))
    (sr_, x_, ta), spec, tones, weapons = _weapon_analysis(job, "unused", 0.5, [12.0], 25.0)
    spec0, tones0 = audio_mod.weapon_tones(x, sr, 0.0 - 0.5)
    weapons0 = weapon_mod.analyse(x, sr, 0.0 - 0.5, [12.0], t_to=25.0)
    assert x_ is x and pickle.dumps((spec, tones, weapons)) == pickle.dumps((spec0, tones0, weapons0))


def test_hit_fit_drops_a_stray_position_at_the_contact_edge():
    """Larg v Supernova 45.15 s: the first frame after the contact had Supernova 0.83 m off its path (a blob
    split wrongly as the robots parted), and the after-hit segment extrapolated it to the impact: 9 m/s
    against 0.4. That frame must be left out, and a clean hit must keep every frame."""
    from roborcv.camera import Calibration
    from roborcv.hits import ViewTrack, fit_hit
    rng = np.random.default_rng(7)
    cam = synth.standard_cameras(FLOOR, 1280, 720, rng)[0]
    cal = Calibration(cam.name, "sim", 1280, 720, cam.theta.copy(), np.eye(9) * 1e-6, FLOOR, 1.0, 20)
    t = np.arange(-0.4, 0.4, 1 / 30)
    v0, v1 = np.array([1.0, 0.0]), np.array([-0.5, 1.0])
    xy = [np.where(t[:, None] < 0, np.outer(t, v0), np.outer(t, v1)) + rng.normal(0, 0.005, (len(t), 2))
          for _ in range(2)]
    xy[1] = -xy[1] + [0.3, 0.0]
    first = int(np.flatnonzero(t > 0.03)[0])                      # first frame after the contact
    good = (t < -0.01) | (t > 0.03)

    def fit(stray):
        P = [p.copy() for p in xy]
        if stray:
            P[0][first] += [0.6, -0.5]
        views = [[ViewTrack(cam.name, cal, t, cal.to_image(np.c_[p, np.full(len(t), 0.03)]), good)] for p in P]
        return fit_hit(views, 0.0, (float(t[good & (t < 0)][-1]), float(t[first])), 3, FLOOR, 0.0127,
                       n_draws=300, rng=np.random.default_rng(1))

    clean, hit = fit(False), fit(True)
    assert "spikes" not in clean.diagnostics
    assert hit.diagnostics["spikes"] == {f"slot0:{cam.name}": [round(float(t[first]), 3)]}
    for r in (clean, hit):
        dv = np.array([r.quantities["slot0.dv_x"].median, r.quantities["slot0.dv_y"].median])
        assert np.linalg.norm(dv - (v1 - v0)) < 0.4        # 9.4 m/s off with the stray frame kept


def test_hit_window_clock_offset_from_the_robots_changing_speed():
    """Two cameras' 4K windows of one hit, the second camera's times 20 ms late (its whole-fight sync was
    measured on the 720p proxies): the lag that puts it on the first camera's clock comes from the robots
    changing speed at the hit. Robots that only drive straight on say nothing about it."""
    from roborcv.crosscal import window_lag
    rng = np.random.default_rng(2)
    ta = np.arange(-0.4, 0.4, 1 / 30)
    tb = np.arange(-0.4, 0.4, 1 / 60) + 0.004

    def pos(t, hit=True):
        if not hit:
            return np.stack([np.outer(t, [1.0, 0.5]), np.outer(t, [-1.0, 0.2]) + [0.5, 0.0]], 1)
        a = np.where(t[:, None] < 0, np.outer(t, [2.0, 0.0]), np.outer(t, [-1.5, 1.0]))
        b = np.where(t[:, None] < 0, np.outer(t, [-1.0, 0.0]), np.outer(t, [2.0, -0.5])) + [0.5, 0.0]
        return np.stack([a, b], 1)

    ok_a = np.repeat((np.abs(ta) > 0.05)[:, None], 2, 1)
    ok_b = np.repeat((np.abs(tb) > 0.05)[:, None], 2, 1)
    Pa = pos(ta) + rng.normal(0, 0.01, (len(ta), 2, 2))
    Pb = pos(tb - 0.02) + [0.06, -0.03] + rng.normal(0, 0.01, (len(tb), 2, 2))      # a calibration offset too
    lag, sd = window_lag(ta, Pa, ok_a, tb, Pb, ok_b)
    assert abs(lag + 0.02) < 0.005 and sd < 0.01
    noise = lambda t: rng.normal(0, 0.01, (len(t), 2, 2))
    assert window_lag(ta, pos(ta, False) + noise(ta), ok_a, tb, pos(tb - 0.02, False) + noise(tb), ok_b) is None
    # the pipeline moves the whole camera's hit views by the median over the fight's hits (not the contact
    # frames: see sync_windows)
    from roborcv.camera import Calibration
    from roborcv.hits import ViewTrack
    from roborcv.pipeline import sync_windows
    cams = synth.standard_cameras(FLOOR, 1280, 720, rng)[:2]
    cal = [Calibration(c.name, "sim", 1280, 720, c.theta.copy(), np.eye(9) * 1e-6, FLOOR, 1.0, 20) for c in cams]
    fine = {c.name: {} for c in cams}
    for k, th in enumerate((10.0, 20.0, 30.0)):
        for c, cl, t, P, ok in ((cams[0], cal[0], ta, Pa, ok_a), (cams[1], cal[1], tb, Pb, ok_b)):
            vs = [ViewTrack(c.name, cl, t + th, cl.to_image(np.c_[P[:, s] * 0.5, np.full(len(t), 0.045)]), ok[:, s])
                  for s in range(2)]
            fine[c.name][th] = (vs, dict(t=t + th))
    notes = sync_windows(fine, cams[0].name, 0.045)
    assert "+20 ms" in notes[0]
    v, win = fine[cams[1].name][20.0]
    assert np.allclose(v[0].t, tb + 20.0 - 0.02, atol=0.004) and np.allclose(win["t"], tb + 20.0)
    assert np.allclose(fine[cams[0].name][20.0][0][0].t, ta + 20.0)


def test_hit_window_frames_off_the_whole_fight_track_are_not_used():
    """n038 Kazaa Lite v Black Rose 116.90 s: the overhead window lost Black Rose by the wall and its track
    went to debris, then to Kazaa Lite, while the whole-fight tracks kept her by the wall. Those frames must
    go; frames on the track, of a robot driving fast (the proxies' frame times wander), must stay."""
    from roborcv.pipeline import off_track
    t = np.arange(-0.4, 0.4, 1 / 30)
    true = np.stack([np.c_[-1.8 - 0.1 * t, np.full(len(t), 1.1)], np.c_[-1.2 + 4.0 * t, 0.8 - 0.5 * t]], 1)
    ok = np.ones(len(t), bool)
    own = (t + 0.01, true + 0.02, ok)
    anchor = (t - 0.004, true - [0.05, 0.03], ok)
    win = true.copy()
    win[(t > 0.05) & (t < 0.15), 0] = [-0.3, 0.8]                 # debris
    win[t >= 0.15, 0] = win[t >= 0.15, 1] + 0.05                   # the other robot
    seen = np.ones((len(t), 2), bool)
    off = off_track(t, win, seen, [own, anchor])
    assert np.array_equal(off[:, 0], t > 0.05) and not off[:, 1].any()
    # one reference with the robots swapped there does not overrule the other
    swapped = (own[0], own[1][:, ::-1], ok)
    assert not off_track(t, true, seen, [swapped, anchor]).any()


def test_stray_frame_check_keeps_a_fair_last_frame_of_a_scattered_segment():
    """Larg v Supernova 56.09 s, contact view, after the hit (positions as resolved, m). Larg's last frame
    is 23 cm off the others' extrapolation, but that is an extrapolation of a scattered segment (leverage
    4.4): it stays (dropping it moved Larg's velocity change from 6.8 to 9.7 m/s). Supernova's last frame,
    71 cm off after a 70 ms hole, goes."""
    from roborcv.hits import _spikes
    t0 = 56.1228
    larg = np.array([[56.123, 2.96, 2.30], [56.135, 3.02, 2.31], [56.169, 3.15, 2.31], [56.188, 3.17, 2.37],
                     [56.202, 3.23, 2.35], [56.235, 3.32, 2.39], [56.256, 3.26, 2.45], [56.290, 3.30, 2.46],
                     [56.335, 3.49, 2.39]])
    nova = np.array([[56.123, 2.82, 1.83], [56.135, 2.82, 1.85], [56.156, 2.76, 1.90], [56.169, 2.84, 1.91],
                     [56.188, 2.80, 1.94], [56.202, 2.88, 1.92], [56.235, 2.83, 1.98], [56.302, 3.55, 2.28]])
    assert not _spikes(larg[:, 0], larg[:, 1:], np.ones(len(larg), bool), t0).any()
    assert np.flatnonzero(_spikes(nova[:, 0], nova[:, 1:], np.ones(len(nova), bool), t0)).tolist() == [7]


def test_shove_fit_of_a_hit_found_by_its_sound_is_never_pooled():
    """A sound-found hit fitted as a shove (after-hit segment from first touch) is kept but not valid; one
    whose after-hit segment starts where the robots parted stands."""
    from roborcv.hits import NOT_VALID_NOTE, HitResult
    from roborcv.pipeline import distrust_heard_shove

    def hit():
        qs = {n: Quantity(n, "m/s", np.full(10, 2.0)) for n in ("slot0.dv", "slot1.dv", "impulse")}
        return HitResult(t_hit=5.0, gap=(4.9, 5.1), quantities=qs, diagnostics={"flags": [], "valid": True})
    shove = hit()
    assert distrust_heard_shove(shove, (4.8, 5.0, 5.0))
    assert not shove.diagnostics["valid"]
    assert all(q.notes.startswith(NOT_VALID_NOTE) for q in shove.quantities.values())
    assert len(shove.diagnostics["flags"]) == 1
    parted = hit()
    assert not distrust_heard_shove(parted, (4.8, 5.3, 5.0)) and not distrust_heard_shove(parted, None)
    assert parted.diagnostics["valid"] and not any(q.notes for q in parted.quantities.values())
