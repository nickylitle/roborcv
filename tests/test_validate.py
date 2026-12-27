"""Tests of roborcv/validate.py."""
import numpy as np
import pytest


@pytest.mark.slow
def test_synthetic_hit_interval_contains_truth():
    from roborcv import validate
    r = validate.run_trial(1, n_draws=400)
    for k in ("slot0.dv", "slot1.dv", "slot1.impulse"):
        assert r[k]["p5"] <= r[k]["truth"] <= r[k]["p95"], k


def test_push_hit_is_measured_at_first_touch():
    """A head-on hit that turns into a 0.6 s shove (the old fit can only call that a push): through the
    contact the impact is found at first touch and both robots' velocity changes are measured."""
    from roborcv.validate import run_contact_trial
    r = run_contact_trial(2, n_draws=300)
    assert r["valid"] and -0.04 < r["gap"][0] <= r["gap"][1] < 0.04
    for q in ("slot0.dv", "slot1.dv"):
        assert abs(r[q]["p50"] - r[q]["truth"]) < 0.25 * r[q]["truth"]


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


def test_trials_expect_the_overhead_camera_at_its_own_height(monkeypatch):
    """The 12 lb cage's camera hangs at 2.6 m: a 1.3 m prior would bend the calibration."""
    from roborcv import validate
    seen = []

    class Stop(Exception):
        pass

    def grab(*a, height_prior_m=None, **k):
        seen.append(height_prior_m)
        raise Stop
    monkeypatch.setattr(validate, "calibrate", grab)
    for wc, z in ((3, 1.30), (12, 2.6)):
        with pytest.raises(Stop):
            validate.run_trial(1, weight_class=wc, cameras=["Overhead-High"])
        assert abs(seen[-1][0] - z) < 0.1


def test_contact_trial_survives_a_contact_that_cannot_be_measured(monkeypatch):
    """The resolver writes the reason in the fight's notes: the trial's stand-in for a fight needs them."""
    from roborcv import pipeline, validate
    monkeypatch.setattr(pipeline, "through_contact", lambda views, wins, swaps, gap, out, *a: out.notes.append("why"))
    assert "gap" in validate.run_contact_trial(2, push_s=0.1, width=480, height=270, n_draws=50, window=0.3)


def test_the_nearer_robot_is_drawn_over_the_farther_one():
    from roborcv import synth
    cam = synth.standard_cameras((2.4384, 2.4384), 320, 180)[1]                       # a corner camera, looking along +x +y
    cam.noise_sd = cam.jitter_sd = 0.0
    bg = synth.render_background(cam, (2.4384, 2.4384))
    near, far = (synth.SynthPathRobot(0.22, 0.18, 0.2, 1.33, col, col, np.array([[0.0, p, p, 0.0], [1.0, p, p, 0.0]]))
                 for col, p in (((40, 40, 210), 0.0), ((210, 160, 40), 0.12)))
    shots = [next(iter(synth.render_frames(cam, bg, r, 0.0, 0.1, 0.1, np.random.default_rng(0))))[1]
             for r in ((near, far), (far, near))]
    assert (shots[0] == shots[1]).all()
