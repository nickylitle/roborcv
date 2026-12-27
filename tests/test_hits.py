"""Tests of roborcv/hits/."""
import numpy as np

from roborcv import synth
from roborcv.camera import calibrate

FLOOR = (2.4384, 2.4384)      # an 8 ft cage, metres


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


def test_unresolved_velocity_change_is_an_upper_limit():
    from roborcv.hits import is_resolved
    rng = np.random.default_rng(3)
    noise = rng.normal(0.0, 2.2, (2000, 2))
    assert not is_resolved(noise)                 # |dv| of pure noise still has a median near 2.6 m/s
    assert is_resolved(noise / 2.2 * 1.0 + [4.0, 0.0])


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


def test_spin_counts_in_the_total_energy():
    """The total energy holds the robot's spin; it leaves out a spin this push could not have given (a slipped
    heading) and says when the spin was not measured."""
    from roborcv.camera import calibrate
    from roborcv.hits import ROBOT_SIZE_M, ViewTrack, fit_hit
    rng = np.random.default_rng(4)
    cam = synth.standard_cameras(FLOOR, 1280, 720, rng)[0]
    corners, edges = synth.simulated_clicks(cam, FLOOR, rng)
    cal = calibrate(cam.name, "sim", cam.width, cam.height, FLOOR, corners, edges, height_prior_m=(1.3, 0.15))
    t = np.arange(-0.45, 0.45, 1 / 60)
    good = np.abs(t) > 0.02

    def fit(speed, spin):
        """Robot 0 is pushed to `speed` (m/s) and spun to `spin` (rad/s, None: no heading); robot 1 stands still."""
        views = []
        for x0, v, w in ((-0.3, speed, spin), (0.3, 0.0, None)):
            xy = np.c_[x0 + np.where(t > 0, v * t, 0.0), np.zeros_like(t)]
            uv = cal.to_image(np.c_[xy, np.full(t.size, 0.045)]) + rng.normal(0, 0.3, (t.size, 2))
            th = None if w is None else np.where(t > 0, w * t, 0.0) + rng.normal(0, 0.02, t.size)
            views.append([ViewTrack(cam.name, cal, t, uv, good.copy(), sync_sd_s=0.002, px_sd=1.0, theta=th)])
        return fit_hit(views, 0.0, (-0.02, 0.02), 3, FLOOR, 0.0127, n_draws=1000, rng=rng).quantities

    q = fit(-2.0, 15.0)
    m, (L, W) = 1.36 * 0.985, ROBOT_SIZE_M[3]
    s = q["slot0.ke_rot_delivered"].summary()
    assert s["p5"] <= 0.5 * m * (L * L + W * W) / 12 * 15.0 ** 2 <= s["p95"]
    np.testing.assert_allclose(q["slot0.ke_total_delivered"].samples,
                               q["slot0.ke_trans_delivered"].samples + q["slot0.ke_rot_delivered"].samples)
    assert "+ yaw" in q["slot0.ke_total_delivered"].notes
    for speed, spin, why in ((-0.8, 60.0, "more spin than"), (-2.0, None, "spin not measured"), (-2.0, 0.0, "not resolved")):
        q = fit(speed, spin)
        np.testing.assert_array_equal(q["slot0.ke_total_delivered"].samples, q["slot0.ke_trans_delivered"].samples)
        assert why in q["slot0.ke_total_delivered"].notes
        if spin == 60.0:
            assert q["slot0.ke_rot_delivered"].notes.startswith("not valid")


def test_driving_along_a_wall_is_not_meeting_it():
    """A robot a hand's width from a wall drives along it: a millimetre of position noise towards the wall used to
    end its run there. A robot that does drive into the wall still ends its run at the bounce."""
    from roborcv.hits.segments import _free_runs
    t = np.arange(1, 19) / 60
    run = lambda x: _free_runs(t, np.ones(18, bool), np.c_[x, 1.5 * t - 0.5], -0.01, 0.0, (2.4, 2.4), 0.3)[1].sum()
    assert run(0.95 + 0.001 * (-1.0) ** np.arange(18)) == 18
    assert run(0.8 + 2.0 * t) < 10


def test_two_stray_frames_beside_the_contact_go_and_a_real_turn_stays():
    """Two frames in a row on the wrong thing right after a hit look fair beside each other. A robot that swerves
    hard keeps all its frames."""
    from roborcv.hits import _spikes
    t = np.arange(12) / 60
    P = np.c_[1.0 * t, 0.2 * t] + np.random.default_rng(1).normal(0, 0.003, (12, 2))
    stray = P.copy()
    stray[:2, 1] += 0.4
    assert np.flatnonzero(_spikes(t, stray, np.ones(12, bool), 0.0)).tolist() == [0, 1]
    P[:, 1] += 0.5 * 40.0 * t ** 2             # 4 g sideways
    assert not _spikes(t, P, np.ones(12, bool), 0.0).any()


def test_contact_does_not_end_at_a_robot_still_on_its_way_in():
    """Robot 1 is lost from 0.93 s, both are one blob from 0.99 to 1.11 s: robot 0, in sight until 0.99 s, is not
    "seen alone again" at 0.95 s. The contact then ended before the impact at 1.0 s. Of 99 clear knocks of such a
    robot in stored fights the old contact held about one in six, the new one four in five."""
    from roborcv.hits import ViewTrack, contact_gap
    t = np.arange(0, 2, 1 / 60)
    xy = np.zeros((len(t), 2))
    views = [[ViewTrack("oh", None, t, xy, ~((t > lost) & (t < 1.11)))] for lost in (0.99, 0.93)]
    lo, hi = contact_gap(views, 1.0)
    assert 0.9 < lo <= 0.93 and hi >= 1.1


def test_flight_counts_only_cameras_that_saw_it_rise():
    from roborcv.hits import flight_fit, flight_z
    t, t1 = np.arange(-0.5, 0.8, 1 / 60), np.array([-0.3, -0.2, 0.1, 0.2, 0.3])
    z = np.r_[flight_z(t, 2.2, 0.0), np.zeros(5)]              # the second camera only ever reads the floor
    fl = flight_fit(np.r_[t, t1], z, (-0.02, 0.02), 200, np.random.default_rng(0),
                    cam=np.r_[np.zeros(t.size, int), np.ones(5, int)])
    assert fl["n_cams"] == 1


def test_a_dropped_robot_keeps_the_weapon_speeds():
    """Weapon speeds come from the sound: a robot in the air does not spoil them."""
    from roborcv.hits import HitResult, drop_robot
    from roborcv.uncertainty import Quantity
    hr = HitResult(0.0, (0.0, 0.1), {n: Quantity(n, "-", np.ones(9)) for n in
                                     ("slot0.dv", "slot1.dv", "momentum_ratio", "weapon_A.speed_pre")})
    drop_robot(hr, 0, "airborne")
    assert [n for n, q in hr.quantities.items() if q.notes.startswith("not valid")] == ["slot0.dv", "momentum_ratio"]
