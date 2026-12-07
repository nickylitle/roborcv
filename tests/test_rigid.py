"""Rigid-body hit fit: the tracked blob centroid circles the centre of mass when a robot spins."""
import numpy as np
import pytest

from roborcv import synth, validate
from roborcv.camera import calibrate
from roborcv.hits import RIGID_MIN_TURN, ViewTrack, _rigid_fit, fit_hit

FLOOR = (4.8768, 4.8768)
OFFSET = np.array([0.03, 0.01])          # tracked centroid from the centre of mass, robot frame (m)
V_PRE, V_POST = np.array([1.5, 0.2]), np.array([-0.4, 1.0])


def _rot(th):
    c, s = np.cos(th), np.sin(th)
    return np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)


def _views(w_post, seed=5, theta=True, n_cams=1):
    """Two robots seen from above (and, with n_cams=2, from a corner camera that gives no headings);
    robot 0's centroid sits OFFSET from its centre of mass, and it spins at w_post after the hit.
    Returns the views and robot 0's true velocity change."""
    rng = np.random.default_rng(seed)
    t = np.arange(-0.45, 0.45, 1 / 60)
    yaw = 0.7 + np.where(t < 0, 0.3 * t, w_post * t)
    com = np.where((t < 0)[:, None], t[:, None] * V_PRE, t[:, None] * V_POST)
    pA = com + np.einsum("nij,j->ni", _rot(yaw), OFFSET)
    pB = [0.6, 0.1] + np.where((t < 0)[:, None], t[:, None] * [-0.5, 0.0], t[:, None] * [1.2, -0.6])
    good = np.abs(t) > 0.02
    views = [[], []]
    for i, cam in enumerate(synth.standard_cameras(FLOOR, 960, 540, rng, cage="large")[:n_cams]):
        corners, edges = synth.simulated_clicks(cam, FLOOR, rng)
        cal = calibrate(cam.name, "sim", cam.width, cam.height, FLOOR, corners, edges,
                        height_prior_m=(2.6, 0.15) if i == 0 else None)
        for s, (p, th) in enumerate(((pA, yaw + 1.1), (pB, np.zeros_like(t)))):     # a heading's zero is arbitrary
            uv = cal.to_image(np.c_[p, np.full(t.size, 0.05)]) + rng.normal(0, 0.15, (t.size, 2))
            views[s].append(ViewTrack(cam.name, cal, t, uv, good.copy(), sync_sd_s=0.002, px_sd=1.0,
                                      theta=th + rng.normal(0, 0.05, t.size) if theta and i == 0 else None))
    return views, V_POST - V_PRE


def _fit(views, rigid, seed=1):
    return fit_hit(views, 0.0, (-0.02, 0.02), 12, FLOOR, 0.0127, n_draws=400, rng=np.random.default_rng(seed),
                   heights=[0.1, 0.1], rigid=rigid)


def _dv(hr, slot=0):
    q = hr.quantities
    return np.array([q[f"slot{slot}.dv_x"].median, q[f"slot{slot}.dv_y"].median])


def test_spinning_robot_gets_its_centre_of_mass_velocity_change():
    """At 12 rad/s a 3 cm offset moves the centroid at 0.38 m/s around the centre of mass. The plain fit
    takes that for velocity; the rigid-body fit finds the offset and removes it."""
    views, truth = _views(12.0)
    plain, rigid = _fit(views, False), _fit(views, True)
    assert np.linalg.norm(_dv(plain) - truth) > 0.25
    assert np.linalg.norm(_dv(rigid) - truth) < 0.2
    for ax, k in enumerate(("slot0.dv_x", "slot0.dv_y")):
        s = rigid.quantities[k].summary()
        assert abs(s["p50"] - truth[ax]) < 2.5 * s["sd"], (k, s)
    pv = rigid.per_view["slot0"]["views"]["Overhead-High"]
    assert pv["turn_rad"][1] > RIGID_MIN_TURN
    # the heading's zero is arbitrary, so only the offset's length can be compared
    assert abs(np.linalg.norm(pv["offset_m"]) - np.linalg.norm(OFFSET)) < 0.01
    assert "offset_m" not in rigid.per_view["slot1"]["views"]["Overhead-High"]     # robot 1 did not turn


@pytest.mark.parametrize("w_post, theta", [(2.0, True), (12.0, False)])
def test_robot_that_turns_little_or_has_no_heading_keeps_the_plain_fit(w_post, theta):
    views, _ = _views(w_post, theta=theta)
    plain, rigid = _fit(views, False), _fit(views, True)
    assert "offset_m" not in rigid.per_view["slot0"]["views"]["Overhead-High"]
    for k in ("slot0.dv", "slot1.dv", "momentum_ratio"):
        assert np.array_equal(plain.quantities[k].samples, rigid.quantities[k].samples), k


def test_too_few_headings_keep_the_plain_fit():
    views, _ = _views(12.0)
    views[0][0].theta[::3] = np.nan                 # holes are filled by the smooth heading curve
    assert "offset_m" in _fit(views, True).per_view["slot0"]["views"]["Overhead-High"]
    views[0][0].theta[views[0][0].t > 0.1] = np.nan  # heading lost for most of the segment after the hit
    assert "offset_m" not in _fit(views, True).per_view["slot0"]["views"]["Overhead-High"]


def test_camera_without_headings_borrows_the_heading_curve():
    """The corner camera gives no heading, but the robot turns the same in every view: it is fitted as a
    rigid body with the overhead camera's heading curve and its own offset."""
    views, truth = _views(12.0, n_cams=2)
    rigid = _fit(views, True)
    pv = rigid.per_view["slot0"]["views"]
    assert set(rigid.per_view["slot0"]["used"]) == {"Overhead-High", "Red"}
    for cam in ("Overhead-High", "Red"):
        assert abs(np.linalg.norm(pv[cam]["offset_m"]) - np.linalg.norm(OFFSET)) < 0.01, cam
    assert np.linalg.norm(_dv(rigid) - truth) < 0.2 < np.linalg.norm(_dv(_fit(views, False)) - truth)


def test_rigid_fit_error_grows_when_the_turn_cannot_show_the_offset():
    """Half a radian of turn looks the same as a small change of velocity. The fit must then say so:
    the offset stays within its prior and the velocity error is the prior's width times the spin rate."""
    rng = np.random.default_rng(0)
    tau = np.r_[np.arange(-0.3, -0.02, 1 / 60), np.arange(0.03, 0.31, 1 / 60)]
    post, sig, d_sd = tau > 0, np.full(tau.size, 0.002), 0.03
    sd = {}
    for w in (1.7, 30.0):
        th = np.where(post, w * tau, 0.0)
        P = np.outer(tau, [1.0, 0.0]) + np.einsum("nij,j->ni", _rot(th), OFFSET) + rng.normal(0, 0.002, (tau.size, 2))
        f = _rigid_fit(tau, P, sig, th, post, d_sd)
        sd[w] = np.sqrt(np.trace(f["cov"][2:, 2:]) / 2)
        if w == 30.0:
            assert np.linalg.norm(f["d"] - OFFSET) < 0.003 and np.linalg.norm(f["v_post"] - [1.0, 0.0]) < 0.05
    assert 0.5 * d_sd * 1.7 < sd[1.7] < 1.5 * d_sd * 1.7 and sd[30.0] < sd[1.7]


def test_synthetic_robot_can_be_drawn_off_its_centre_of_mass():
    robots, truth = synth.random_hit_scenario(np.random.default_rng(4), FLOOR, 12)
    shifted, truth2 = synth.random_hit_scenario(np.random.default_rng(4), FLOOR, 12, offset_m=0.04, spin=12.0)
    for k in ("slot0.dv", "slot1.impulse", "slot1.speed_post"):     # the motion and its truth are the centre of mass's
        assert truth[k] == truth2[k]
    r = shifted[0]
    assert np.isclose(np.hypot(*r.offset), 0.04) and abs(r.w_post) == 12.0 and robots[0].offset == (0.0, 0.0)
    p, yaw = np.array([0.3, -0.2]), 0.9
    top = synth._box_faces(p, yaw, r)[0][0]
    assert np.allclose(top[:, :2].mean(0), p + _rot(yaw) @ np.asarray(r.offset))


@pytest.mark.slow
def test_rendered_offset_robot_is_measured_at_its_centre_of_mass():
    """End to end at 12 lb: boxes drawn 4 cm off their centres of mass, spinning at 12 rad/s after the hit."""
    kw = dict(width=960, height=540, weight_class=12, n_draws=300, offset_m=0.04, spin=12.0, cameras=["Overhead-High"])
    r = validate.run_trial(3, **kw)
    assert len(r["offsets"]) == 2
    for k in ("slot0.dv", "slot1.dv"):
        assert r[k]["p5"] <= r[k]["truth"] <= r[k]["p95"], (k, r[k])
