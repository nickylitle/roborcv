"""Tests of roborcv/identity.py."""
import numpy as np
import pytest

from roborcv import synth
from roborcv.camera import calibrate

FLOOR = (2.4384, 2.4384)      # an 8 ft cage, metres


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


def test_reference_looks_end_at_the_first_contact():
    """The robots meet at 1.2 s and the tracker comes out of it with them swapped. The looks to compare with
    must come from before that, not from the whole first three seconds, most of them swapped."""
    from roborcv.identity import reidentify
    from roborcv.track import SIG_BINS, TrackResult
    t = np.arange(0, 8, 1 / 30)
    F = len(t)
    looks = np.zeros((2, SIG_BINS))
    looks[0, :10], looks[1, 40:50] = 0.1, 0.1
    on = (t >= 1.5).astype(int)
    app = np.stack([looks[on], looks[1 - on]], 1) + np.random.default_rng(1).uniform(0, 0.01, (F, 2, SIG_BINS))
    app /= app.sum(-1, keepdims=True)
    merged = np.repeat(((t >= 1.2) & (t < 1.5))[:, None], 2, 1)
    app[merged] = 0
    uv = np.stack([np.c_[100 + 10 * t, 100 + 0 * t], np.c_[300 + 0 * t, 200 + 5 * t]], 1)
    z2, z = np.zeros((F, 2)), np.zeros(F)
    tr = TrackResult("cam", t, uv, z2 + 400, merged, merged & False, z2, z2 + 1, np.zeros((F, 2, 2)), z2, z, z,
                     np.zeros((F, 2)), z, 640, 360, app=app)
    reidentify(tr)
    for s in range(2):
        assert (tr.app[~merged[:, 0], s] @ looks[s] > tr.app[~merged[:, 0], s] @ looks[1 - s]).all()
