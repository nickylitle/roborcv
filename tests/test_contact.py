"""Both robots through a contact, from all views at once (roborcv.contact). Run: pytest -q tests/test_contact.py

Scenes are 12 lb robots in a 16 ft cage seen at 1920x1080 by cameras placed like the real ones: two
high cameras (41 and 57 degrees off vertical) and one low side camera. Each test prints its numbers
(pytest -s shows them)."""
from functools import lru_cache
from types import SimpleNamespace

import cv2
import numpy as np

from roborcv import synth
from roborcv.camera import Calibration, calibrate
from roborcv.contact import ViewWindow, RobotPrior, resolve_contact
from roborcv.track import foreground

FLOOR = (4.88, 4.88)
W, H = 1920, 1080
RED, GOLD = ((40, 40, 210), (30, 30, 120)), ((210, 160, 40), (120, 90, 30))


@lru_cache(None)
def _cameras():
    """Overhead-High, Ceiling-High (calibrated from simulated clicks) and a low side camera (true
    parameters with a stated spread: its floor corners are out of view)."""
    rng = np.random.default_rng(11)
    cams = [synth.look_at_camera("Overhead-High", [0.2, -2.2, 2.5], [0, 0, 0], 1040, -0.08, 0.01, W, H),
            synth.look_at_camera("Ceiling-High", [2.7, 2.7, 2.4], [0, 0, 0], 1120, -0.06, 0.01, W, H),
            synth.look_at_camera("Red-Low", [-2.9, 0.3, 0.4], [0, 0, 0.1], 1120, -0.05, 0.0, W, H)]
    cals = []
    for cam, offset in zip(cams, (0.0, 0.006, -0.004)):
        cam.clock_offset = offset                      # the views are not synchronised
        if cam.name.endswith("High"):
            corners, edges = synth.simulated_clicks(cam, FLOOR, rng)
            cals.append(calibrate(cam.name, "sim", W, H, FLOOR, corners, edges, height_prior_m=(2.45, 0.15)))
        else:
            cov = np.diag([3.0, 2e-3, 2e-3, 1e-3, 1e-3, 1e-3, 3e-3, 3e-3, 3e-3]) ** 2
            cals.append(Calibration(cam.name, "sim", W, H, cam.theta.copy(), cov, FLOOR, 1.0, 20))
    return cams, cals


def _impact(seed: int, looks, along: float | None = None):
    """Two robots drive into each other; at t = 0 both velocities change at once. Robot 1 is knocked
    away, robot 0 follows more slowly, so the pair stays merged in the picture for a while."""
    rng = np.random.default_rng(seed)
    d = rng.uniform(0, 2 * np.pi) if along is None else along
    u = np.array([np.cos(d), np.sin(d)])
    centre = rng.uniform(-0.5, 0.5, 2)
    away = u * rng.uniform(0.8, 2.5) + rng.normal(0, 0.2, 2)
    robots = []
    for k, sgn in enumerate((-1, 1)):
        L, Wd, h = np.array([0.38, 0.30, 0.12]) * rng.uniform(0.9, 1.1, 3)
        yaw = d + rng.uniform(-0.3, 0.3)
        reach = 0.5 * L * abs(np.cos(yaw - d)) + 0.5 * Wd * abs(np.sin(yaw - d)) + 0.005
        robots.append(synth.SynthRobot(L, Wd, h, 5.4, *looks[k], centre + sgn * u * reach, -sgn * u * rng.uniform(0.8, 2.0),
                                       np.zeros(2), away if k else away * rng.uniform(0.0, 0.8), 0.0, yaw, 0.0,
                                       rng.normal(0, 1.5)))
    return robots


def _push():
    """Two robots touching for the whole window: one shoves the other along a curve while both turn."""
    t = np.linspace(-0.4, 0.4, 9)
    ang = 0.5 + 1.2 * t
    mid = np.stack([0.3 + 0.9 * t, -0.4 + 0.5 * t + 0.6 * t ** 2], 1)
    u = np.stack([np.cos(ang), np.sin(ang)], 1)
    return [synth.SynthPathRobot(0.42, 0.28, 0.12, 5.4, *RED, np.c_[t, mid - 0.215 * u, ang]),
            synth.SynthPathRobot(0.36, 0.26, 0.13, 5.4, *GOLD, np.c_[t, mid + 0.185 * u, ang + 0.1])]


NOISE = np.random.default_rng(5).standard_normal((1300, 2100, 3), np.float32)


def _noise(rng, shape):
    """A random cut of one sheet of sensor noise (drawing fresh noise for every frame is the slow part)."""
    y, x = rng.integers(0, NOISE.shape[0] - shape[0]), rng.integers(0, NOISE.shape[1] - shape[1])
    return NOISE[y:y + shape[0], x:x + shape[1]]


def _views(robots, use=(0, 1), colour=True, seed=0, t0=-0.4, t1=0.4, pad=170):
    """What each camera's hit window gives: foreground masks of a region around the pair (frame minus
    background, as the tracker makes them) and, with colour, a log-likelihood-ratio map from the robots'
    paint. Frames are exposed for 6 ms, noisy, at each camera's own times; the nearer robot hides the
    farther."""
    rng = np.random.default_rng(100 + seed)
    cams, cals = _cameras()
    views = []
    for cam, cal in ((cams[i], cals[i]) for i in use):
        ts, masks, offs, llr = [], [], [], []
        for n in range(int(np.ceil((t0 + cam.clock_offset) * cam.fps)), int((t1 + cam.clock_offset) * cam.fps) + 1):
            t = n / cam.fps + rng.normal(0, cam.jitter_sd) - cam.clock_offset
            uv = cal.to_image(np.concatenate([np.c_[r.state(t, 0.0)[0], [[z]]] for r in robots for z in (0, r.H)]))
            a = np.clip(np.floor(uv.min(0)).astype(int) - pad, 0, None)
            b = np.clip(np.ceil(uv.max(0)).astype(int) + pad, None, (W, H))
            if (b - a).min() < 1.5 * pad:
                continue
            crop = SimpleNamespace(theta=cam.theta, cx=cam.cx - a[0], cy=cam.cy - a[1])
            shape = (b[1] - a[1], b[0] - a[0], 3)
            bg = np.clip(47 + 3 * _noise(rng, shape), 0, 255).astype(np.uint8)
            acc = np.zeros(bg.shape, np.float32)
            for tk in t + (np.arange(3) - 1) * cam.exposure / 3:
                img = bg.copy()
                st = [r.state(tk, 0.0) for r in robots]
                far_first = np.argsort([-np.linalg.norm(np.r_[p[0], r.H / 2] - cal.center) for (p, _), r in zip(st, robots)])
                for i in far_first:
                    synth._draw_robot(img, crop, st[i][0][0], st[i][1][0], robots[i])
                acc += img
            fr = cv2.GaussianBlur(np.clip(acc / 3 + cam.noise_sd * _noise(rng, shape), 0, 255).astype(np.uint8), (0, 0), 0.6)
            ts.append(t)
            masks.append(foreground(fr, bg, None)[0])
            offs.append((int(a[0]), int(a[1])))
            if colour:
                dist = [np.min([((fr.astype(float) - c) ** 2).sum(2) for c in (r.top_bgr, r.side_bgr)], 0) for r in robots]
                llr.append(np.clip((dist[1] - dist[0]) / (2 * 20.0 ** 2), -6, 6))
        views.append(ViewWindow(cal, np.array(ts), masks, offs, llr if colour else None))
    return views


def _priors(robots, seed=0, t0=-0.4):
    """Sizes known to 15%, and where each robot was in a clean frame at the start of the window."""
    rng = np.random.default_rng(200 + seed)
    return tuple(RobotPrior(*(np.array([r.L, r.W, r.H]) * rng.uniform(0.85, 1.15, 3)),
                            r.state(t0, 0.0)[0][0] + rng.normal(0, 0.03, 2), t0=t0) for r in robots)


@lru_cache(None)
def _solved(seed: int, colour: bool):
    robots = _impact(seed, (RED, GOLD) if colour else (RED, RED))
    return robots, resolve_contact(_views(robots, colour=colour, seed=seed), _priors(robots, seed))


def _errors(robots, res):
    """Per robot: position error (n, 2), error in units of its sd (xy_cov + xy_sys + xy_cal),
    and whether the robots are within touching distance (merged in the picture) at each time."""
    truth = [r.state(res["t"], 0.0)[0] for r in robots]
    touching = np.linalg.norm(truth[0] - truth[1], axis=1) < 0.5 * (robots[0].L + robots[1].L) + 0.15
    e = [res["robots"][k]["xy"] - truth[k] for k in range(2)]
    z = [np.sqrt(np.einsum("ni,nij,nj->n", e[k], np.linalg.inv(sum(res["robots"][k][c] for c in ("xy_cov", "xy_sys", "xy_cal"))), e[k]))
         for k in range(2)]
    return np.array(e), np.array(z), touching


def _dv(robot, out, t, lo=0.012, hi=0.2):
    """Velocity change from the per-time positions: a straight line on each side of the impact, by
    least squares weighted with each position's own covariance."""
    b = []
    for side in (-1, 1):
        m = (side * t > lo) & (side * t < hi) & out["ok"]
        w = 1 / np.sqrt(np.trace(out["xy_cov"][m], axis1=1, axis2=2) / 2)
        b.append(np.linalg.lstsq(np.c_[np.ones(m.sum()), t[m]] * w[:, None], out["xy"][m] * w[:, None], rcond=None)[0][1])
    return b[1] - b[0]


def _report(name, d, extra=""):
    print(f"\n{name}: n {d.size}, median {1e3 * np.median(d):.1f} mm, p95 {1e3 * np.percentile(d, 95):.1f} mm, "
          f"max {1e3 * d.max():.1f} mm{extra}")


def test_positions_through_an_impact_from_two_high_cameras():
    d, ok = [], []
    for seed in range(3):
        robots, res = _solved(seed, True)
        e, _, touching = _errors(robots, res)
        assert touching.sum() >= 5 and (res["n_views"][touching] == 2).mean() > 0.8
        d.append(np.linalg.norm(e, axis=2)[:, touching].ravel())
        ok.append(np.array([r["ok"][touching] for r in res["robots"]]).ravel())
        assert np.abs(res["sizes"] / [[r.L, r.W, r.H] for r in robots] - 1).max() < 0.15     # sizes refined, not worsened
    d, ok = np.concatenate(d), np.concatenate(ok)
    _report("impact, colour, 2 high cameras, touching frames", d, f", ok {ok.mean():.2f}")
    assert np.median(d) < 0.006 and np.percentile(d, 95) < 0.015 and d.max() < 0.025
    assert ok.mean() > 0.95


def test_same_colour_robots_are_separated_by_shape_and_geometry():
    d = []
    for seed in range(2):
        robots, res = _solved(seed, False)
        e, _, touching = _errors(robots, res)
        d.append(np.linalg.norm(e, axis=2)[:, touching].ravel())
        assert np.array([r["ok"][touching] for r in res["robots"]]).mean() > 0.95
    d = np.concatenate(d)
    _report("impact, same colour, no colour map, touching frames", d)
    assert np.median(d) < 0.008 and np.percentile(d, 95) < 0.02 and d.max() < 0.03


def test_uncertainties_are_honest():
    """Errors in units of the stated sd (xy_cov + xy_sys + xy_cal), all frames of five windows. For a 2-d error
    half should fall within 1.18 sd and 95% within 2.45; a little cautious is fine, bold is not."""
    z = np.concatenate([_errors(*_solved(seed, colour))[1].ravel() for seed, colour in
                        ((0, True), (1, True), (2, True), (0, False), (1, False))])
    q50, q95 = np.percentile(z, [50, 95])
    print(f"\nerror / sd: n {z.size}, median {q50:.2f} (ideal 1.18), p95 {q95:.2f} (ideal 2.45), "
          f"within 2.45 sd: {(z < 2.45).mean():.3f}")
    assert (z < 2.45).mean() > 0.9
    assert q50 > 0.3 and q95 > 0.9                       # nor uselessly wide


def test_velocity_change_at_the_impact_is_not_smoothed_away():
    """The point of the module: a line fitted through the per-time positions on each side of the impact
    gives each robot's velocity change, with no shrinkage towards zero."""
    err, along, size = [], [], []
    for seed, colour in ((0, True), (1, True), (2, True), (0, False), (1, False)):
        robots, res = _solved(seed, colour)
        for k, r in enumerate(robots):
            true = r.v_post - r.v_pre
            e = _dv(r, res["robots"][k], res["t"]) - true
            err.append(e)
            size.append(np.linalg.norm(true))
            along.append(e @ true / size[-1])
    err, along, size = np.array(err), np.array(along), np.array(size)
    print(f"\nvelocity change: true {size.min():.2f} to {size.max():.2f} m/s; error rms {np.sqrt((err ** 2).sum(1).mean()):.3f} m/s, "
          f"worst {np.linalg.norm(err, axis=1).max():.3f} m/s; along the change: mean {along.mean():+.4f} "
          f"+- {along.std() / np.sqrt(len(along)):.4f} m/s, relative {np.mean(along / size):+.4f}")
    assert np.linalg.norm(err, axis=1).max() < 0.08
    assert abs(along.mean()) < 0.02 and abs(np.mean(along / size)) < 0.02


def test_pushing_pair_with_a_low_camera_added():
    """In contact for the whole window, turning as they go; frames of all three cameras fitted together."""
    robots = _push()
    res = resolve_contact(_views(robots, use=(0, 1, 2)), _priors(robots))
    e, z, touching = _errors(robots, res)
    d = np.linalg.norm(e, axis=2)
    yaw = np.array([(res["robots"][k]["yaw"] - r.state(res["t"])[1] + np.pi / 2) % np.pi - np.pi / 2 for k, r in enumerate(robots)])
    _report("push, 2 high + 1 low camera", d, f", yaw error p95 {np.degrees(np.percentile(np.abs(yaw), 95)):.1f} deg, "
            f"views per time {res['n_views'].mean():.1f}")
    assert touching.all() and res["n_views"].mean() > 2.5
    assert np.median(d) < 0.008 and d.max() < 0.025
    assert np.percentile(np.abs(yaw), 95) < np.radians(5)
    assert (z < 2.45).mean() > 0.9


def test_one_camera_alone_is_usable_and_says_what_it_cannot_see():
    # one high camera: both robots still found through the contact
    robots, both = _solved(0, True)
    one = resolve_contact(_views(robots, use=(0,)), _priors(robots))
    e, z, touching = _errors(robots, one)
    d = np.linalg.norm(e, axis=2)[:, touching]
    _report("impact, colour, Overhead-High alone, touching frames", d, f", within 2.45 sd {(z < 2.45).mean():.2f}")
    assert d.max() < 0.03 and (z < 2.45).mean() > 0.9
    dv = [np.linalg.norm(_dv(r, one["robots"][k], one["t"]) - (r.v_post - r.v_pre)) for k, r in enumerate(robots)]
    assert max(dv) < 0.1

    # one low camera, same-colour robots lined up along its view: the near robot hides the far one's
    # foot, so where the far robot stands along the line of sight is told only by its assumed size.
    # Its position is far less certain there, and not ok; the near robot is still found
    robots = _impact(5, (RED, RED), along=0.1)
    low = resolve_contact(_views(robots, use=(2,), colour=False, seed=5), _priors(robots, 5))
    e, z, touching = _errors(robots, low)
    sd = lambda res, k: np.sqrt(np.trace(sum(res["robots"][k][c] for c in ("xy_cov", "xy_sys", "xy_cal")), axis1=1, axis2=2))
    d = np.linalg.norm(e, axis=2)
    print(f"Red-Low alone, robots in line: near robot median error {1e3 * np.median(d[0, touching]):.0f} mm "
          f"(sd {1e3 * np.median(sd(low, 0)[touching]):.0f}), ok {low['robots'][0]['ok'][touching].mean():.2f}; far robot "
          f"{1e3 * np.median(d[1, touching]):.0f} mm (sd {1e3 * np.median(sd(low, 1)[touching]):.0f}), ok "
          f"{low['robots'][1]['ok'][touching].mean():.2f}; two high cameras sd {1e3 * np.median(sd(both, 1)):.0f} mm")
    assert np.median(sd(low, 1)[touching]) > 3 * np.median(sd(both, 1))
    assert low["robots"][1]["ok"][touching].mean() < 0.2 and low["robots"][0]["ok"][touching].mean() > 0.8
    assert np.median(d[0, touching]) < 0.03
    assert (z[:, touching] < 3.5).all()                  # wrong by centimetres, and it says so


def test_frames_of_unsynchronised_cameras_are_grouped_once():
    """A 60 fps, an offset 60 fps and a 30 fps camera: every frame is used in exactly one group, a
    group never holds two frames of one camera, and its frames lie within 1/120 s of their middle."""
    from roborcv.contact import TOL_S, _groups
    rng = np.random.default_rng(3)
    times = [np.arange(48) / 60 + rng.normal(0, 0.0008, 48), 0.006 + np.arange(48) / 60 + rng.normal(0, 0.0008, 48),
             -0.003 + np.arange(24) / 30]
    views = [ViewWindow(None, t, [], []) for t in times]
    groups = _groups(views, None)
    used = sorted(f for g in groups for f in g)
    assert used == sorted((v, i) for v, t in enumerate(times) for i in range(len(t)))
    for g in groups:
        t = np.array([times[v][i] for v, i in g])
        assert len({v for v, _ in g}) == len(g) and np.abs(t - t.mean()).max() <= TOL_S
    n = np.array([len(g) for g in groups])
    assert (n >= 2).mean() > 0.9 and (n == 3).mean() > 0.4
    # asked for given times instead, each takes the nearest frame of every camera that is close enough
    asked = _groups(views, np.array([0.1, 0.2, 5.0]))
    assert [len(g) for g in asked] == [3, 3]


def test_a_contact_resolved_in_another_process_is_the_same():
    """The pipeline resolves every hit's contact in its own process: the windows and priors must survive
    the trip, and the answer must be the one resolved here."""
    from roborcv.pipeline import run_parallel
    robots, here = _solved(0, True)
    there = run_parallel(resolve_contact, [(_views(robots, colour=True, seed=0), _priors(robots, 0))] * 2)[0]
    assert not isinstance(there, Exception), there
    assert np.allclose(there["t"], here["t"]) and np.allclose(there["robots"][0]["xy"], here["robots"][0]["xy"])
