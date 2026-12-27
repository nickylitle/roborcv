"""Tests of roborcv/pipeline/."""
import numpy as np
import pytest

from roborcv import synth
from roborcv.camera import calibrate
from roborcv.uncertainty import Quantity

FLOOR = (2.4384, 2.4384)      # an 8 ft cage, metres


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
                        [None, None], 400, seed, None, None, None)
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
        r.quantities = {k: Quantity(k, "m/s", np.ones(4)) for k in ("slot0.dv", "slot0.launch_height", "slot1.dv", "momentum_ratio")}
        return dict(t=t_, result=r)
    near, far = hit(52.7), hit(20.0)
    flag_launches(SimpleNamespace(record=rec, hits=[near, far], events=[Event("launch", 0, 52.4, 57.8, 0.6, [])]))
    d, q = near["result"].diagnostics, near["result"].quantities
    assert d["valid"] and d["dropped_slots"] == [0] and "launch of A" in d["flags"][0]
    assert q["slot0.dv"].notes.startswith(NOT_VALID_NOTE) and q["momentum_ratio"].notes.startswith(NOT_VALID_NOTE)
    assert q["slot0.launch_height"].notes == ""             # the low cameras measured it off the floor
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


def test_knocked_camera_is_turned_back_into_one_view():
    """A camera knocked 3 degrees mid-fight: the knock is found and its frames line up with the rest."""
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


def test_a_hit_takes_the_touch_at_its_own_contact():
    """The robots tap at 0.05 s, part and meet again at 0.30 s, where the tracker lost them: that is this hit's
    touch, and the after-hit part starts where they are apart again."""
    from roborcv.pipeline import pick_touch
    t = np.arange(0, 0.6, 0.05)
    sep = np.array([0.2, 0.0, 0.1, 0.3, 0.2, 0.1, 0.0, -0.01, 0.0, 0.1, 0.2, 0.3])
    ok = np.ones(12, bool)
    np.testing.assert_allclose(pick_touch(t, sep, ok, (0.24, 0.42)), (0.25, 0.45, 0.30))
    np.testing.assert_allclose(pick_touch(t, sep, ok, (0.0, 0.08)), (0.0, 0.10, 0.05))
    assert pick_touch(t, sep + 1, ok, (0.24, 0.42)) is None


def test_relabelling_a_stretch_puts_its_names_in_doubt():
    """The anchor's colour check was 99% sure of names the other cameras then turned round."""
    from types import SimpleNamespace
    from roborcv.pipeline import FightResult, identity_risk, settle_labels
    out = FightResult(None)
    tr = SimpleNamespace(t=np.arange(10) / 60, swap_slots=lambda m: None, uv=None,
                         meta={"identity": {"decisions": [dict(t0=0.0, t1=0.15, p_wrong=0.01), dict(t0=5.0, t1=6.0, p_wrong=0.01)]}})
    out.tracks, out.anchor = {"A": tr}, "A"
    out.votes = {(0.0, 0.15, -1): [2, -1, -1, -1]}
    settle_labels(out)
    assert identity_risk(tr, 0.05) == 0.5 and identity_risk(tr, 5.5) == 0.01


def test_a_lift_belongs_to_the_hit_nearest_its_start():
    from types import SimpleNamespace
    from roborcv.pipeline import FightResult
    from roborcv.pipeline.hitstage import _through_contacts
    out = FightResult(None)
    out.lifts = [(10.7, 10.9, 0, 0.4, [])]
    run = SimpleNamespace(out=out, wc=3, contact=False, z_nom=0.045)
    hit = lambda t: (dict(t=t), [[], []], [], (t, t + 0.05), 0.05, [])
    first, second = _through_contacts(run, [hit(10.0), hit(10.6)])
    assert np.isnan(first[5][0]) and second[5][0] == 0.4


def test_redone_hits_replace_only_what_changed(tmp_path):
    """scripts/redo_hits.py: the robot whose fit changed gets new rows, with marks set after the old fit, and the
    other robot, the weapon speeds and the launch height stay. The old rows are in the backup."""
    import json
    import sys
    from pathlib import Path
    from roborcv import store
    from roborcv.hits import HitResult
    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    import redo_hits
    con = store.connect(tmp_path / "r.sqlite")
    con.execute("INSERT INTO fights (fight_id, slot0_clean, slot1_clean) VALUES ('f', 'a', 'b')")
    con.execute("INSERT INTO hits VALUES (1, 'f', 9.0, 1, '[]', 1, 1, 1, '[]', 0.05, 0.01, '{}')")
    mark = "not valid: launch of a at 9.0 s (p 0.90): airborne, floor-plane fit not valid; "
    for slot, name, notes in ((0, "dv", mark), (0, "launch_height", ""), (1, "dv", ""), (None, "momentum_ratio", ""),
                              (None, "weapon_A.speed_pre", "")):
        con.execute("INSERT INTO quantities (fight_id, hit_id, slot, name, p50, notes) VALUES ('f', 1, ?, ?, 1.0, ?)",
                    (slot, name, notes))
    con.commit()
    hr = HitResult(9.0, (9.0, 9.1), {n: Quantity(n, "-", np.full(30, 2.0)) for n in ("slot0.dv", "slot1.dv", "momentum_ratio")},
                   diagnostics=dict(flags=[], valid=True))
    redo_hits.write(con, *redo_hits.plan(con, [(1, [0], hr, 0.2)]), tmp_path / "bak.sqlite")
    got = {(s, n): (p, x) for s, n, p, x in con.execute("SELECT slot, name, p50, notes FROM quantities")}
    assert {k: v[0] for k, v in got.items()} == {(0, "dv"): 2.0, (0, "launch_height"): 1.0, (1, "dv"): 1.0,
                                                 (None, "momentum_ratio"): 2.0, (None, "weapon_A.speed_pre"): 1.0}
    assert got[0, "dv"][1].startswith(mark.strip("; "))
    valid, flags, contact = con.execute("SELECT valid, flags, contact_s FROM hits").fetchone()
    assert valid == 1 and "launch of a" in json.loads(flags)[0] and contact == 0.2
    bak = store.connect(tmp_path / "bak.sqlite")
    assert bak.execute("SELECT count(*) FROM quantities").fetchone()[0] == 2


def test_hit_found_by_its_sound_stays_near_the_fall(monkeypatch):
    """hit_drop looks for the fall 0.3 s either side of the hit, so a candidate sits within 0.25 s of its fall
    while its window still holds both sides of the contact; where it cannot, the fall stays heard only."""
    from roborcv.pipeline import heard
    falls = [(dict(weapon="A"), 10.1, (10.0, 10.8)), (dict(weapon="A"), 20.02, (20.0, 20.98))]
    monkeypatch.setattr(heard, "heard_falls", lambda *a: falls)
    out = heard.heard_candidates(None, None, 3, 0.045, window=0.6)
    assert [round(c["t"], 3) for c in out] == [10.35]


def test_a_camera_whose_clock_cannot_be_found_is_dropped(monkeypatch):
    """Its frames would be compared with other moments of the fight. It was kept as if its clock were right."""
    from types import SimpleNamespace
    from roborcv import crosscal
    from roborcv.pipeline import FightResult, gate_cameras
    from roborcv.track import TrackResult
    monkeypatch.setattr(crosscal, "sync_offsets", lambda tracks, a, z: ({c: 0.0 if c == a else np.nan for c in tracks}, []))
    rng = np.random.default_rng(4)
    out, t = FightResult(None), np.arange(60) / 60
    for cam in synth.standard_cameras(FLOOR, 640, 360, rng)[:2]:
        corners, edges = synth.simulated_clicks(cam, FLOOR, rng)
        cal = calibrate(cam.name, "sim", 640, 360, FLOOR, corners, edges)
        xy = np.stack([np.c_[t - 0.5, np.full(60, y), np.full(60, 0.04)] for y in (-0.5, 0.5)], 1)
        uv = np.stack([cal.to_image(xy[:, s]) for s in range(2)], 1)
        no = np.zeros((60, 2), bool)
        z = np.zeros((60, 2))
        out.tracks[cam.name] = TrackResult(cam.name, t, uv, z + 1, no, no.copy(), z, z + 1, np.zeros((60, 2, 2)), z, z[:, 0],
                                           z[:, 0], z * np.nan, z[:, 0], 640, 360, meta=dict(calib=cal))
    gate_cameras(out, 0.04)
    assert list(out.tracks) == [out.anchor] and len(out.dropped) == 1
    assert "clock" in out.notes[-1]


def test_headings_from_a_swapped_stretch_get_their_own_turn():
    """The tracker had the robots swapped for a third of the fight. The headings of that stretch were read off
    the other slot's template, whose zero is 2 rad away, so they need their own turn to the front."""
    from roborcv.camera import Calibration
    from roborcv.pipeline import forward_heading
    from roborcv.track import TrackResult
    cam = synth.standard_cameras(FLOOR, 640, 360, np.random.default_rng(3))[0]
    cal = Calibration("Overhead", "sim", 640, 360, cam.theta.copy(), np.eye(9) * 1e-6, FLOOR, 1.0, 20)
    t = np.arange(0, 30, 1 / 30)
    F = len(t)
    ang = 1.2 * t
    front = ang + np.pi / 2                                   # drives round a circle, front first
    uv = np.stack([cal.to_image(np.c_[p, np.full(F, 0.05)]) for p in (np.c_[np.cos(ang), np.sin(ang)], np.zeros((F, 2)))], 1)
    swapped = (t >= 10) & (t < 20)
    theta = np.stack([front + np.where(swapped, 3.0, 1.0), np.zeros(F)], 1)
    z2, z = np.zeros((F, 2)), np.zeros(F)
    tr = TrackResult("cam", t, uv, z2 + 400, z2 > 0, z2 > 0, theta, z2 + 1, np.zeros((F, 2, 2)), z2, z, z, z2 * 1, z, 640, 360,
                     look=np.tile([0, -1], (F, 1)))
    tr.source[swapped] = [1, 0]                               # as reidentify's swap_slots leaves it
    tr.meta["calib"] = cal
    assert forward_heading(tr, 0.05)[0]["ok"]
    err = np.angle(np.exp(1j * (tr.theta[:, 0] - front)))
    assert np.abs(err).max() < 0.05


def test_a_robot_resting_against_a_lost_one_is_not_called_immobile():
    """The tracker loses a robot that stopped, and holds its place. The robot leaning on it is in contact, held
    still by it, just as when both are seen. Once it stands alone, it is immobile."""
    from types import SimpleNamespace
    from roborcv.camera import Calibration
    from roborcv.pipeline.evidence import _track_evidence
    from roborcv.track import TrackResult
    cam = synth.standard_cameras(FLOOR, 640, 360, np.random.default_rng(3))[0]
    cal = Calibration("Overhead", "sim", 640, 360, cam.theta.copy(), np.eye(9) * 1e-6, FLOOR, 1.0, 20)
    t = np.arange(0, 20, 1 / 30)
    F = len(t)
    z2, z = np.zeros((F, 2)), np.zeros(F)

    def still(gap):
        uv = np.stack([cal.to_image(np.c_[np.full(F, x), np.zeros(F), np.full(F, 0.05)]) for x in (0.0, gap)], 1)
        lost = np.stack([t > 1, t < 0], 1)
        uv[lost] = np.nan
        tr = TrackResult("cam", t, uv, z2 + 400, z2 > 0, lost, z2, z2 + 1, np.full((F, 2, 2), np.nan), z2, z, z,
                         np.full((F, 2), np.nan), z, 640, 360, held=lost)
        tr.meta["calib"] = cal
        # hits=None: the drive-side vote (which looks robots up on the wiki) gives up and leaves a note
        out = SimpleNamespace(tracks={"cam": tr}, anchor="cam", hits=None, notes=[])
        run = SimpleNamespace(rec=SimpleNamespace(names=["A", "B"], winner_slot=None, win_method="JD"), out=out, wc=3,
                              floor_m=FLOOR, dur=20.0, z_nom=0.05)
        return {e.slot for e in _track_evidence(run) if e.kind == "immobile"}
    assert still(0.2) == set()
    assert still(1.0) == {0, 1}


def test_a_hit_window_keeps_each_robots_own_size_limit(monkeypatch):
    """The close-up windows took the bigger robot's limit for both, so the smaller one's track could take the
    house bot there. After the names are swapped, each limit follows its robot."""
    from types import SimpleNamespace
    from roborcv.pipeline import windows
    from roborcv.track import TrackResult
    rng = np.random.default_rng(4)
    cam = synth.standard_cameras(FLOOR, 640, 360, rng)[0]
    cal = calibrate(cam.name, "sim", 640, 360, FLOOR, *synth.simulated_clicks(cam, FLOOR, rng))
    t, z = np.arange(60) / 60, np.zeros((60, 2))
    uv = np.stack([cal.to_image(np.tile([0.0, y, 0.04], (60, 1))) for y in (-0.5, 0.5)], 1)
    tr = TrackResult(cam.name, t, uv, z + 1, z > 0, z > 0, z, z + 1, np.zeros((60, 2, 2)), z, z[:, 0], z[:, 0],
                     z * np.nan, z[:, 0], 640, 360,
                     meta=dict(calib=cal, bgs=[(0.5, np.zeros((360, 640, 3), np.uint8))], max_area_m2=1.0,
                               first_areas=[[0.05] * 20, [0.4] * 20]))
    monkeypatch.setattr(windows, "video_info", lambda url: SimpleNamespace(width=640, height=360))
    got = []

    def stop(frames, tracker, *a, **k):
        got.append([tracker._size_limit(s) for s in range(2)])
        raise RuntimeError
    monkeypatch.setattr(windows, "run_tracker", stop)
    src = SimpleNamespace(offset_s=0.0, recording=SimpleNamespace(camera=cam.name))
    for swap in (False, True):
        tr.swap_slots(np.full(60, swap))
        with pytest.raises(RuntimeError):
            windows.fine_views(src, "", tr, 0.5, 12)
    assert got[0][0] < 0.5 and got[0][1] == 1.0
    assert got[1] == got[0][::-1]
