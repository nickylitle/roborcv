"""Tests of roborcv/track/."""
import cv2
import numpy as np
import pytest

from roborcv import synth
from roborcv.camera import calibrate

FLOOR = (2.4384, 2.4384)      # an 8 ft cage, metres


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


def test_blob_assignment_never_fails_on_a_blob_neither_robot_may_take():
    """Grandeur v Grim Ripper (nov26pro 12 lb): both high cameras stopped with "cost matrix is infeasible"
    when the only blob cost inf for both tracks. Such a pair is simply not made."""
    from roborcv.track import assign
    inf = np.inf
    assert assign(np.ones((2, 1), bool), np.array([[inf], [inf]])) == []
    assert assign(np.ones((2, 1), bool), np.array([[inf], [0.5]])) == [(1, 0)]
    assert assign(np.array([[True, False], [True, True]]), np.array([[0.2, 0.1], [0.3, 0.9]])) == [(0, 0), (1, 1)]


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


def test_a_usual_sized_robot_does_not_take_the_house_bot_when_its_opponent_is_big():
    """One robot is far bigger than usual, so the size limit is raised for the fight. The other one drops out of
    sight, and the house bot, in its colours, drives through that spot: the lost robot's track must not take it."""
    from roborcv.camera import backproject
    from roborcv.track import RobotTracker
    rng = np.random.default_rng(3)
    cam = synth.standard_cameras(FLOOR, 960, 540, rng)[0]
    cam.fps = 30.0
    corners, edges = synth.simulated_clicks(cam, FLOOR, rng)
    cal = calibrate(cam.name, "sim", cam.width, cam.height, FLOOR, corners, edges, height_prior_m=(1.3, 0.15))
    bg = synth.render_background(cam, FLOOR)
    looks = ((40, 40, 210), (30, 30, 120)), ((210, 160, 40), (120, 90, 30))
    big = synth.SynthPathRobot(0.44, 0.40, 0.06, 1.33, *looks[0], np.array([[0, -0.7, -0.7, 0], [2, -0.7, 0.3, 0],
                                                                         [4, -0.6, -0.6, 0], [6, -0.7, 0.4, 0]], float))
    small = synth.SynthPathRobot(0.22, 0.18, 0.06, 1.33, *looks[1], np.array([[0, 0.8, 0.8, 0], [2, 0.6, -0.2, 0]], float))
    house = synth.SynthPathRobot(0.60, 0.50, 0.06, 20.0, *looks[1], np.array([[2, 0.6, -0.2, 0], [4, 0.6, 0.6, 0],
                                                                           [6, 0.5, -0.6, 0]], float))
    tr = RobotTracker(cal, bg, np.array([r.state(0.0)[0][0] for r in (big, small)]), 0.04, centroid_z=0.03)
    tr.max_area_m2 = 0.6                       # what learn_looks makes of an open-framed robot
    seen, took = [], 0
    for robots, t0, t1 in (([big, small], 0.0, 2.0), ([big], 2.0, 2.6), ([big, house], 2.6, 6.0)):
        for ts, fr in synth.render_frames(cam, bg, robots, 0.0, t0, t1, rng):
            o = tr.step(fr, 1 / cam.fps)
            took += bool(t0 > 2.0 and not o["missing"][1])
            xy = backproject(cal.theta, o["uv"][0][None], 0.03, cal.cx, cal.cy)[0, :2]
            seen.append(np.linalg.norm(xy - big.state(ts - cam.clock_offset)[0][0]) < 0.2)
    assert took == 0, took
    assert np.mean(seen) > 0.95                # the big robot itself is followed throughout


def test_heading_of_a_robot_that_always_looks_the_same():
    """Every frame fits the first template equally well, so none is below the median: no second look, no crash."""
    from roborcv.track import PATCH_N, headings
    P = np.zeros((60, PATCH_N, PATCH_N), np.uint8)
    cv2.rectangle(P[0], (12, 16), (36, 32), 120, -1)
    cv2.rectangle(P[0], (30, 18), (35, 30), 230, -1)
    P[:] = P[0]
    th, _, look = headings(P, looks=2)
    assert len(set(look)) == 1 and np.nanstd(th) < 1e-6


def test_swapping_slots_remembers_which_tracker_slot_the_data_came_from(tmp_path):
    from roborcv.track import TrackResult
    F = 5
    z2, z = np.zeros((F, 2)), np.zeros(F)
    tr = TrackResult("cam", np.arange(F, dtype=float), np.zeros((F, 2, 2)), z2, z2 > 0, z2 > 0, z2, z2, np.zeros((F, 2, 2)),
                     z2, z, z, z2, z, 640, 360)
    tr.swap_slots(tr.t >= 3)
    tr.save(tmp_path / "t.npz")
    assert TrackResult.load(tmp_path / "t.npz").source.tolist() == [[0, 1]] * 3 + [[1, 0]] * 2
