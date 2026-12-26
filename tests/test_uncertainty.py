"""Tests of roborcv/uncertainty.py."""
import numpy as np

from roborcv.uncertainty import beta_interval, fuse, Quantity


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
