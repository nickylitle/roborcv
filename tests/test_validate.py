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
