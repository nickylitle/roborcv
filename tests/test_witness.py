"""Tests of roborcv/witness.py."""
import cv2
import numpy as np

from roborcv import synth

FLOOR = (2.4384, 2.4384)      # an 8 ft cage, metres


def test_low_camera_height_gauge():
    """A low camera finds a robot where the high cameras put it and reads its top and bottom heights,
    on the floor and in the air."""
    import cv2
    from roborcv.camera import Calibration
    from roborcv.synth import look_at_camera
    from roborcv.witness import is_low, measure, pixel_rays
    W, H = 640, 360
    sc = look_at_camera("low", [-2.5, -2.4, 0.55], [0.0, 0.0, 0.1], 420.0, -0.05, 0.0, W, H)
    cal = Calibration("low", "test", W, H, sc.theta, np.eye(9) * 1e-8, (4.8768, 4.8768), 0.5, 20)
    assert is_low(cal)
    rays = pixel_rays(cal, H, W)
    rng = np.random.default_rng(1)
    bg = np.clip(120 + rng.normal(0, 4, (H, W, 3)), 0, 255).astype(np.uint8)
    p, L, Hb = np.array([0.4, 0.3]), 0.30, 0.12
    for z0 in (0.0, 0.35):
        img = bg.copy()
        c = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * L / 2 + p
        X = np.r_[np.c_[c, np.full(4, z0)], np.c_[c, np.full(4, z0 + Hb)]]
        uv = cal.to_image(X)
        cv2.fillConvexPoly(img, cv2.convexHull(np.round(uv).astype(np.int32)), (40, 60, 200))
        fg = np.abs(img.astype(np.int16) - bg.astype(np.int16)).max(2) > 30
        u, v = cal.to_image(np.array([[*p, 0.02]]))[0].astype(int)
        fg[v, u] = True                 # a speck where the robot stood must not hide it in the air
        z_top, z_bot, xs, ys = measure(fg, cal, rays, p, 0.21, 0.14)
        assert abs(z_top - (z0 + Hb)) < 0.05 and abs(z_bot - z0) < 0.05, (z0, z_top, z_bot)


def test_low_camera_synced_from_where_the_robots_are_found():
    """A low camera whose floor motion cannot be matched is put on the anchor's clock by trying every lag
    and keeping the one that finds both robots where the high cameras put them."""
    import cv2
    from roborcv.camera import Calibration
    from roborcv.synth import look_at_camera
    from roborcv.witness import scan_lag
    W, H = 640, 360
    sc = look_at_camera("low", [-2.5, -2.4, 0.55], [0.0, 0.0, 0.1], 420.0, -0.05, 0.0, W, H)
    cal = Calibration("low", "test", W, H, sc.theta, np.eye(9) * 1e-8, (4.8768, 4.8768), 0.5, 20)
    rng = np.random.default_rng(2)
    bg = np.clip(120 + rng.normal(0, 4, (H, W, 3)), 0, 255).astype(np.uint8)
    path = lambda ta: np.array([[0.9 * np.sin(ta / 1.3), 0.8 * np.cos(ta / 1.9)],
                                [-0.8 * np.cos(ta / 1.7), 0.9 * np.sin(ta / 2.3)]])
    t_f = np.arange(0, 60, 1 / 60)
    fused = (t_f, np.stack([path(ta) for ta in t_f]), np.ones((len(t_f), 2), bool))
    lag, offset = 0.93, 10.0
    samples = []
    for tf in offset + np.arange(1.0, 58.0, 1.0):
        img = bg.copy()
        for p in path(tf - offset - lag):        # this camera shows each moment lag seconds late
            c = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * 0.15 + p
            uv = cal.to_image(np.r_[np.c_[c, np.zeros(4)], np.c_[c, np.full(4, 0.12)]])
            cv2.fillConvexPoly(img, cv2.convexHull(np.round(uv).astype(np.int32)), (40, 60, 200))
        samples.append((tf, img))
    found, q = scan_lag(samples, cal, [(offset + 30.0, bg)], fused, 0.21, 0.14, offset)
    assert abs(found - lag) < 0.05 and q >= 1.5, (found, q)


def test_witness_column_near_a_low_camera_stays_in_bounds():
    """Columns near a low camera's own plane: overflowed pixel coordinates once made each polygon fill
    take seconds, hanging a fight. Every column is either skipped or lies within reach of the image."""
    from roborcv.camera import Calibration, rodrigues
    from roborcv.witness import COLUMN_TOP_M, column
    cam = synth.standard_cameras(FLOOR, 640, 360, np.random.default_rng(2))[1]
    cal = Calibration("Red", "sim", 640, 360, cam.theta.copy(), np.eye(9) * 1e-6, FLOOR, 1.0, 20)
    R = rodrigues(cal.theta[3:6])
    C = -R.T @ cal.theta[6:9]
    along = R[2, :2] / np.linalg.norm(R[2, :2])                # across the camera plane, on the floor
    for s_ in np.linspace(-1.5, 1.5, 3001):
        hull = column(cal, C[:2] + s_ * along, 0.26, -0.05, COLUMN_TOP_M)
        assert hull is None or np.abs(hull).max() <= 4 * 640


def test_low_camera_witness_from_kept_foregrounds():
    """The low camera's first pass keeps each frame's foreground and its colours there; the witness pass
    reads those instead of decoding the video again, with the same result as from the frames."""
    from roborcv.camera import Calibration
    from roborcv.synth import look_at_camera
    from roborcv.witness import foregrounds, keep_foreground, kept_foregrounds, watch
    W, H = 640, 360
    sc = look_at_camera("low", [-2.5, -2.4, 0.55], [0.0, 0.0, 0.1], 420.0, -0.05, 0.0, W, H)
    cal = Calibration("low", "test", W, H, sc.theta, np.eye(9) * 1e-8, (4.8768, 4.8768), 0.5, 20)
    rng = np.random.default_rng(6)
    bgs = [(c, np.clip(120 + rng.normal(0, 4, (H, W, 3)), 0, 255).astype(np.uint8)) for c in (10.5, 11.5)]
    path = lambda ta: np.array([[0.9 * np.sin(ta / 1.3), 0.8 * np.cos(ta / 1.9)],
                                [-0.8 * np.cos(ta / 1.7), 0.9 * np.sin(ta / 2.3)]])
    t_f = np.arange(0, 3, 1 / 60)
    fused = (t_f, np.stack([path(ta) for ta in t_f]), np.ones((len(t_f), 2), bool))
    frames = []
    for tf in 10.0 + np.arange(0.0, 2.0, 1 / 30):
        img = bgs[0][1].copy()
        for p, col in zip(path(tf - 10.0), ((40, 60, 200), (200, 160, 40))):
            c = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * 0.15 + p
            uv = cal.to_image(np.r_[np.c_[c, np.zeros(4)], np.c_[c, np.full(4, 0.12)]])
            cv2.fillConvexPoly(img, cv2.convexHull(np.round(uv).astype(np.int32)), col)
        frames.append((tf, np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)))
    kept = [keep_foreground(*x) for x in foregrounds(frames, cal, bgs)]
    a = watch(foregrounds(frames, cal, bgs), cal, bgs, fused, 0.21, 0.14, "low", 0.0, 10.0)
    b = watch(kept_foregrounds(kept), cal, bgs, fused, 0.21, 0.14, "low", 0.0, 10.0)
    assert a.seen.mean() > 0.5 and (a.sig.sum(2) > 0.5).any()
    for k in ("t", "seen", "z_top", "z_bot", "sig", "wall_m"):
        assert np.array_equal(getattr(a, k), getattr(b, k), equal_nan=True), k


def test_what_a_knocked_camera_did_not_see_is_no_robot():
    """A knocked camera's frames are turned back into its old view, black where it saw nothing."""
    from roborcv.synth import look_at_camera
    from roborcv.camera import Calibration
    from roborcv.witness import foregrounds
    W, H = 640, 360
    sc = look_at_camera("low", [-2.5, -2.4, 0.55], [0.0, 0.0, 0.1], 420.0, -0.05, 0.0, W, H)
    cal = Calibration("low", "test", W, H, sc.theta, np.eye(9) * 1e-8, (4.8768, 4.8768), 0.5, 20)
    bg = np.full((H, W, 3), 120, np.uint8)
    seen = np.ones((H, W), bool)
    seen[:, :80] = False
    img = np.where(seen[..., None], bg, 0).astype(np.uint8)
    img[200:220, 300:330] = 250
    (_, fg, _, _), (_, whole, _, _) = foregrounds([(0.0, img), (1.0, img)], cal, [(0.0, bg)],
                                                  seen=lambda t: seen if t < 0.5 else None)
    assert fg.sum() == 600 and whole.sum() == 600 + 80 * H
