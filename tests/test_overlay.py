"""Tests of roborcv/overlay.py."""
import cv2
import numpy as np

from roborcv import synth
from roborcv.camera import calibrate

FLOOR = (2.4384, 2.4384)      # an 8 ft cage, metres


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


def test_stored_hits_show_each_robots_measured_velocity_change():
    from roborcv import store
    from roborcv.overlay import stored_hits
    con = store.connect(":memory:")
    for hid, slot, notes in ((1, 0, ""), (1, 1, "unresolved"), (2, 0, "not valid: in the air")):
        con.execute("INSERT OR IGNORE INTO hits (hit_id, fight_id, t, valid) VALUES (?, 'f', ?, 1)", (hid, 10.0 * hid))
        con.execute("INSERT INTO quantities (fight_id, hit_id, slot, name, p5, p50, p95, notes) "
                    "VALUES ('f', ?, ?, 'dv', 1.0, 2.0, 3.0, ?)", (hid, slot, notes))
    assert stored_hits(con, "f", ("Red", "Blue")) == [
        (10.0, True, "Red: dv 2.00 [1.00, 3.00] m/s   Blue: dv < 3.00 m/s"),
        (20.0, True, "Red: not valid   Blue: not measured")]
