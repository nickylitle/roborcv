"""Tests of roborcv/camera/."""
import cv2
import numpy as np

from roborcv import synth
from roborcv.camera import LENS_IPHONE_15_PRO_ULTRAWIDE, backproject, calibrate, project

FLOOR = (2.4384, 2.4384)      # an 8 ft cage, metres


def _cam(seed=0):
    rng = np.random.default_rng(seed)
    return synth.look_at_camera("Red", [-1.5, -1.5, 1.25], [0, 0, 0], 1100, -0.07, 0.01, 1920, 1080), rng


def test_calibration_recovers_floor_points():
    cam, rng = _cam()
    corners, edges = synth.simulated_clicks(cam, FLOOR, rng, sd=1.0)
    cal = calibrate("Red", "sim", cam.width, cam.height, FLOOR, corners, edges)
    pts = np.c_[rng.uniform(-1, 1, (30, 2)), np.zeros(30)]
    uv = project(cam.theta, pts, cam.cx, cam.cy)
    err = np.linalg.norm(cal.to_floor(uv)[:, :2] - pts[:, :2], axis=1)
    assert np.median(err) < 0.01 and cal.rms_px < 2.0


def test_calibration_with_hidden_corner():
    cam, rng = _cam(1)
    corners, edges = synth.simulated_clicks(cam, FLOOR, rng, sd=1.0)
    corners[1] = np.nan                           # out of view: initialised from its two edges
    cal = calibrate("Red", "sim", cam.width, cam.height, FLOOR, corners, edges)
    uv = project(cam.theta, np.array([[0.3, -0.2, 0.0]]), cam.cx, cam.cy)
    assert np.linalg.norm(cal.to_floor(uv)[0, :2] - [0.3, -0.2]) < 0.02


def test_lens_prior_pulls_a_poorly_constrained_camera():
    # straight down from high up: distortion trades against height and focal length, so the fit
    # alone cannot tell the lens (true lens = the iPhone ultra-wide's)
    (k1, _), (k2, _) = LENS_IPHONE_15_PRO_ULTRAWIDE
    big = (4.8768, 4.8768)
    cam = synth.look_at_camera("Overhead", [0.1, -0.05, 4.4], [0, 0, 0], 560, k1, k2, 1280, 720)
    corners, edges = synth.simulated_clicks(cam, big, np.random.default_rng(2), sd=1.5)
    kw = dict(height_prior_m=(4.4, 1.0))
    free = calibrate("Overhead", "sim", 1280, 720, big, corners, edges, **kw)
    held = calibrate("Overhead", "sim", 1280, 720, big, corners, edges, lens_prior=LENS_IPHONE_15_PRO_ULTRAWIDE, **kw)
    assert np.sqrt(free.cov[1, 1]) > 0.05 and abs(free.theta[1] - k1) > 0.05     # free fit: lens unknown
    assert abs(held.theta[1] - k1) < 0.015 and abs(held.theta[2] - k2) < 0.015
    assert np.sqrt(held.cov[1, 1]) < 0.03 and held.rms_px < 1.2 * free.rms_px


def test_lens_prior_barely_moves_a_well_constrained_camera():
    # a corner camera that sees the whole floor in strong perspective, with a lens about two prior sds
    # away from the iPhone's: the data decide, not the prior
    big = (4.8768, 4.8768)
    cam = synth.look_at_camera("Ceiling", [-2.5, -2.45, 2.4], [0.3, 0.3, 0], 490, -0.10, 0.045, 1280, 720)
    rng = np.random.default_rng(1)
    corners, edges = synth.simulated_clicks(cam, big, rng, sd=1.0)
    free = calibrate("Ceiling", "sim", 1280, 720, big, corners, edges)
    held = calibrate("Ceiling", "sim", 1280, 720, big, corners, edges, lens_prior=LENS_IPHONE_15_PRO_ULTRAWIDE)
    uv = project(cam.theta, np.c_[rng.uniform(-2.2, 2.2, (40, 2)), np.zeros(40)], cam.cx, cam.cy)
    assert abs(held.theta[1] - free.theta[1]) < 0.01 and abs(held.theta[1] + 0.10) < 0.02
    assert np.linalg.norm(held.to_floor(uv) - free.to_floor(uv), axis=1).max() < 0.006


def test_backproject_height_plane():
    cam, _ = _cam()
    X = np.array([[0.4, 0.1, 0.05]])
    uv = project(cam.theta, X, cam.cx, cam.cy)
    P = backproject(cam.theta, uv, 0.05, cam.cx, cam.cy)
    assert np.allclose(P, X, atol=1e-6)


def test_auto_calibration_is_checked_against_where_the_camera_usually_sits():
    from roborcv.camera import Calibration
    from roborcv.autocal import usual_camera_center
    cam = "Cage-1-Ceiling-High"
    usual = usual_camera_center(cam, skip_key="nhrl_oct26_cage1")
    own = Calibration.load(f"calibrations/nhrl_oct26_cage1/{cam}.yaml").center
    assert np.linalg.norm(own - usual) < 0.3                     # a checked fit sits on the usual mount
    wrong = np.array([-2.44, 2.43, 0.60])                        # an auto fit that passed its own checks
    assert np.linalg.norm(wrong - usual) > 0.6
    assert usual_camera_center("Cage-9-Nowhere-High") is None


def _synthetic_cage_view(cal, house_bot=True):
    """A cage floor as an overhead camera sees it: grey floor that is unevenly lit, a dark logo in the
    middle of the picture, pink and cyan corner zones, dark surroundings, a house bot against the skirt."""
    H, W = cal.height, cal.width
    L = cal.floor_m[0]
    c = np.array([[-L / 2, -L / 2, 0], [L / 2, -L / 2, 0], [L / 2, L / 2, 0], [-L / 2, L / 2, 0]])

    def px(X):
        return np.round(cal.to_image(np.asarray(X, float))).astype(np.int32)

    floor = np.zeros((H, W), np.uint8)
    cv2.fillPoly(floor, [np.round(cal.floor_polygon_px()).astype(np.int32)], 1)
    y, x = np.mgrid[0:H, 0:W]
    light = 1.25 - 0.5 * (((x - 0.2 * W) / W) ** 2 + ((y - 0.3 * H) / H) ** 2) / 0.65      # 1.25 down to about 0.6
    img = np.full((H, W, 3), 25.0)
    img[floor > 0] = (np.array([150.0, 140.0, 135.0]) * light[..., None])[floor > 0]
    paint = np.zeros((H, W, 3), np.uint8)
    cv2.fillPoly(paint, [px([c[0], c[0] + [0.9, 0, 0], c[0] + [0, 0.9, 0]])], (180, 60, 255))    # pink, c0
    cv2.fillPoly(paint, [px([c[2], c[2] - [1.2, 0, 0], c[2] - [0, 1.2, 0]])], (220, 200, 60))    # cyan, c2
    paint[floor == 0] = 0
    cv2.rectangle(paint, (W // 2 - 90, int(0.6 * H) - 60), (W // 2 + 90, int(0.6 * H) + 60), (120, 60, 40), -1)
    if house_bot:
        cv2.fillPoly(paint, [px([[0.9, -2.75, 0], [3.0, -2.75, 0], [3.0, -1.9, 0], [0.9, -2.2, 0]])],
                     (40, 60, 90))
    img[paint.any(2)] = paint[paint.any(2)]
    return cv2.GaussianBlur(np.clip(img, 0, 255).astype(np.uint8), (0, 0), 1.0)


def test_auto_calibration_copes_with_uneven_light_a_logo_under_the_seed_and_a_house_bot():
    # nhrl_oct25 Cage 1 and nhrl_sep26pro Cage 8 Overhead: one floor colour from a small central patch
    # lost half the floor to the light falling off (a wrong far edge, the camera 0.9 m off its mount)
    # or sat on a logo (no edges at all)
    from roborcv.camera import Calibration, auto_calibrate, floor_corners, floor_region
    true = Calibration.load("calibrations/nhrl_dec26pro_cage1/Cage-1-Overhead-High.yaml")     # sees three edges
    img = _synthetic_cage_view(true)
    floor = floor_region(img, uneven_light=True)[0]
    want = true.floor_mask(true.height, true.width)
    assert (floor & want).sum() / (floor | want).sum() > 0.93
    cal, info = auto_calibrate(img, true.camera, true.cage, true.floor_m, uneven_light=True)
    assert cal is not None, info
    assert info["n_lines"] == 3
    assert np.linalg.norm(cal.center - true.center) < 0.25
    X = floor_corners(*true.floor_m)[[0, 3]]                      # the two corners in view
    assert np.abs(cal.to_image(X) - true.to_image(X)).max() < 3.0


def _look_at(C, target, f_over_w=0.414, W=640, H=360, floor_m=(2.4384, 2.4384), camera="Cage-2-SW-High"):
    from roborcv.camera import Calibration, rotation_to_rvec
    C = np.asarray(C, float)
    fwd = (np.asarray(target, float) - C) / np.linalg.norm(np.asarray(target, float) - C)
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    R = np.array([right, np.cross(fwd, right), fwd])
    th = np.r_[f_over_w * W, -0.045, 0.015, rotation_to_rvec(R), -R @ C]
    return Calibration(camera, "2", W, H, th, np.eye(9) * 1e-6, floor_m, 1.0, 10)


def _render_print(cal, top, skirt_top=220):
    """A camera's view of a cage floor whose print is `top` (a floor_image-style top-down picture). Past
    the floor: the skirt's dark inner face (4 cm), its top (11 cm; light by default, a stronger edge
    than the floor's own), then dark glass."""
    from roborcv.camera import rodrigues
    H, W = cal.height, cal.width
    n = top.shape[0]
    L, Wf = cal.floor_m
    ys, xs = np.mgrid[0:H, 0:W]
    P = backproject(cal.theta, np.c_[xs.ravel() + 0.5, ys.ravel() + 0.5], 0.0, cal.cx, cal.cy)
    ahead = P @ rodrigues(cal.theta[3:6])[2] + cal.theta[8] > 0
    out_by = np.maximum(np.abs(P[:, 0]) - L / 2, np.abs(P[:, 1]) - Wf / 2)
    img = np.full((H * W, 3), 30, np.uint8)
    img[ahead & (out_by > 0) & (out_by < 0.04)] = 15
    img[ahead & (out_by >= 0.04) & (out_by < 0.15)] = skirt_top
    on = ahead & (out_by <= 0)
    j = np.clip(((P[on, 0] + L / 2) / L * n).astype(int), 0, n - 1)
    i = np.clip(((Wf / 2 - P[on, 1]) / Wf * n).astype(int), 0, n - 1)
    img[on] = top[i, j]
    return cv2.GaussianBlur(img.reshape(H, W, 3), (0, 0), 0.8)


def _synthetic_print(n=800, seed=3):
    """Grey floor with pink and cyan corner zones and scattered logos (coloured shapes and white text)."""
    rng = np.random.default_rng(seed)
    top = np.full((n, n, 3), (140, 135, 130), np.uint8)
    cv2.fillPoly(top, [np.array([[0, n], [0, n - 220], [220, n]], np.int32)], (180, 60, 255))     # pink, c0
    cv2.fillPoly(top, [np.array([[n, 0], [n - 220, 0], [n, 220]], np.int32)], (220, 200, 60))     # cyan, c2
    for _ in range(40):
        c = tuple(int(v) for v in rng.integers(40, n - 40, 2))
        col = tuple(int(v) for v in rng.integers(0, 255, 3))
        if rng.random() < 0.5:
            cv2.ellipse(top, c, tuple(int(v) for v in rng.integers(8, 40, 2)), float(rng.uniform(0, 180)), 0, 360, col, -1)
        else:
            cv2.putText(top, "NHRL"[: int(rng.integers(2, 5))], c, cv2.FONT_HERSHEY_SIMPLEX, float(rng.uniform(1, 2.5)),
                        (240, 240, 240), int(rng.integers(3, 7)))
    return top


def test_low_camera_calibrates_from_the_floor_print_through_the_overhead():
    # a low corner camera's floor edges can land on the skirt's top (nhrl_jun26 Cage 2 SW-High: camera put
    # 0.45 m off); the floor print, seen by both it and the Overhead, says where it really is
    from roborcv.camera import calibrate_from_print, floor_image, print_agreement, rotate_world
    top = _synthetic_print()
    over = _look_at([1.1, 0.0, 1.15], [-0.4, 0.0, 0.0], W=1280, H=720, camera="Cage-2-Overhead-High")
    low = _look_at([1.30, -1.32, 0.5], [-0.3, 0.4, 0.0], W=1280, H=720)
    ref_img, img = _render_print(over, top), _render_print(low, top)
    cal, info = calibrate_from_print(img, low.camera, over, ref_img)
    assert cal is not None, info
    assert np.linalg.norm(cal.center - low.center) < 0.08, (cal.center, low.center)
    X = np.c_[np.random.default_rng(0).uniform(-1.2, 1.0, (50, 2)), np.zeros(50)]
    assert np.median(np.linalg.norm(cal.to_image(X) - low.to_image(X), axis=1)) < 2.0
    ref_top = floor_image(over, ref_img)
    assert print_agreement(rotate_world(low, 1), img, *ref_top) < print_agreement(low, img, *ref_top) - 0.3


def test_inner_floor_edge_is_found_past_a_stronger_skirt_top():
    from roborcv.camera import _inner_edge_points
    low = _look_at([1.30, -1.32, 0.5], [-0.3, 0.4, 0.0])
    img = _render_print(low, np.full((800, 800, 3), 140, np.uint8))
    pts = _inner_edge_points(img, low, search_px=30)
    for p in pts[:2]:            # the two edges by the camera's corner, where the skirt is drawn wide enough
        assert len(p) >= 8
        P = low.to_floor(p)
        out_by = np.maximum(np.abs(P[:, 0]), np.abs(P[:, 1])) - 1.2192
        assert np.median(np.abs(out_by)) < 0.02, np.median(out_by)


def test_a_view_whose_floor_runs_into_the_glass_is_fitted_from_its_usual_mount(tmp_path):
    # nhrl_oct26 Cage 2 Overhead: the floor colour runs into the glass on one side, so the floor region
    # finds two edges; checked fits of the same mount, turned and re-fitted to the edges, find it.
    # Cage 5's Overhead has one checked fit of its own, so it borrows the other 3 lb cages' Overheads
    from roborcv.camera import calibrate_from_mount
    from roborcv.autocal import mount_calibrations, usual_camera_center
    import shutil
    from roborcv.autocal import REPO_CALIB_DIR
    small = (2.4384, 2.4384)
    root = tmp_path / "calibrations"        # a fixed set, so later checked fits do not change the test
    for key, cam in (("nhrl_dec25_cage2", "Cage-2"), ("nhrl_dec25_cage6", "Cage-6"), ("nhrl_jun26_cage6", "Cage-6"),
                     ("nhrl_oct26_cage5", "Cage-5"), ("nhrl_oct26_cage6", "Cage-6"), ("nhrl_dec25_cage2", "Cage-2")):
        (root / key).mkdir(parents=True, exist_ok=True)
        for f in (REPO_CALIB_DIR / key).glob(f"{cam}-*.yaml"):
            shutil.copy(f, root / key / f.name)
    starts = mount_calibrations("Cage-5-Overhead-High", "nhrl_jun26_cage5", root=root, floor_m=small)
    assert {"nhrl_dec25_cage2", "nhrl_dec25_cage6", "nhrl_oct26_cage5"} <= {k for k, _ in starts}
    usual = usual_camera_center("Cage-5-Overhead-High", "nhrl_jun26_cage5", root=root, floor_m=small)
    assert np.linalg.norm(usual - [1.1, 0.0, 1.17]) < 0.15
    assert usual_camera_center("Cage-5-Overhead-High", "nhrl_jun26_cage5", root=root) is None   # pooled only with the cage's size
    assert mount_calibrations("Cage-5-Blue-High", root=root, floor_m=small) == []  # low cameras are not pooled
    starts = [s for s in starts if s[0] in ("nhrl_dec25_cage2", "nhrl_dec25_cage6", "nhrl_jun26_cage6",
                                            "nhrl_oct26_cage5", "nhrl_oct26_cage6")]    # keeps the test short
    true = _look_at([0.98, 0.03, 1.06], [-0.5, 0.0, 0.0], f_over_w=0.42, W=1280, H=720, camera="Cage-5-Overhead-High")
    # a dark skirt: this pass snaps to the strongest edge near the start, so a light skirt top pulls it
    img = _render_print(true, np.full((800, 800, 3), (140, 135, 130), np.uint8), skirt_top=15)
    cal, info = calibrate_from_mount(img, true.camera, starts)
    assert cal is not None, info
    # three edges leave the position along the two side edges to the focal prior: about 0.1 m
    assert np.linalg.norm(cal.center - true.center) < 0.15
    far = np.array([[-1.2192, -1.2192, 0], [-1.2192, 1.2192, 0]])   # where the seen edges meet
    assert np.abs(cal.to_image(far) - true.to_image(far)).max() < 4.0


def test_bump_check_follows_the_bent_floor_edge():
    """The lens bends the floor's edges. On a picture this camera really takes, the bump check finds no turn;
    on one taken after a 1 degree turn, it finds that turn."""
    from pathlib import Path
    import cv2
    from roborcv.camera import Calibration, camera_center, floor_corners, refine_from_edges, rodrigues, rotation_to_rvec
    path = Path(__file__).parents[1] / "calibrations/nhrl_dec26pro_cage2/Cage-2-Overhead-High.yaml"
    cal = Calibration.load(path).scaled(640, 360)
    c = floor_corners(*cal.floor_m)

    def picture(cam):
        line = np.concatenate([a + np.linspace(0, 1, 100)[:, None] * (b - a) for a, b in zip(c, np.roll(c, -1, 0))])
        # drawn 8 times bigger and averaged down: fillPoly grows a shape by half a pixel
        img = np.full((8 * 360, 8 * 640, 3), 40, np.uint8)
        cv2.fillPoly(img, [np.round((cam.to_image(line) + 0.5) * 8 - 0.5).astype(np.int32)], (170, 170, 170))
        return cv2.GaussianBlur(cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA), (3, 3), 0)

    _, still = refine_from_edges(cal, picture(cal))
    assert still["rotation_deg"] < 0.05 and still["rms_before_px"] < 0.5, still
    turned = Calibration.load(path).scaled(640, 360)
    R = rodrigues(np.radians([0.6, 0.8, 0.0])) @ rodrigues(cal.theta[3:6])
    turned.theta[3:6], turned.theta[6:9] = rotation_to_rvec(R), -R @ camera_center(cal.theta)
    new, info = refine_from_edges(cal, picture(turned))
    assert new is not None and abs(info["rotation_deg"] - 1.0) < 0.05, info
    assert np.abs(new.to_image(c) - turned.to_image(c)).max() < 0.7


def test_holes_are_filled_on_a_floor_that_runs_off_the_image():
    """Only what the floor encloses is a hole, not the wall on the far side of a floor crossing the picture."""
    from roborcv.camera import floor_region
    img = np.full((360, 640, 3), (60, 30, 20), np.uint8)
    img[100:280] = 150                              # the floor, from the left border to the right
    img[180:200, 300:340] = (20, 20, 200)           # something standing on it
    floor = floor_region(img, seed=(100, 220))[0]
    assert floor[110:270].all() and not floor[:90].any() and not floor[290:].any()


def test_snapped_edge_does_not_move_with_the_mark():
    """The same edge is found wherever between two pixels the mark lies."""
    from roborcv.camera import snap_edge_points
    img = np.full((200, 300), 40, np.uint8)
    img[100:] = 200                                 # the step lies at y = 99.5
    for y in (97.6, 98.0, 98.3, 101.5):
        pts = snap_edge_points(img, (50, y), (250, y))
        assert len(pts) == 8 and np.abs(pts[:, 1] - 99.5).max() < 0.1, (y, pts[:, 1])


def test_refit_keeps_the_pass_that_found_more_edges(monkeypatch):
    """A fit to two edges has the smaller rms because less holds it: a later pass on all four is better."""
    from roborcv.camera import Calibration, fit, resnap_fit
    W, H = 1280, 720
    th = np.array([0.414 * W, -0.045, 0.015, np.pi, 0, 0, 0, 0, 2.3])
    cal = lambda f, rms: Calibration("Cage-5-Overhead-High", "5", W, H, th + np.r_[f, np.zeros(8)], np.eye(9), FLOOR, rms, 40)
    snaps, fits = [], [cal(5.0, 0.2), cal(10.0, 0.3), cal(15.0, 0.4)]

    def snap(img, p0, p1, **k):                     # 28 points an edge: the first pass misses edges 2 and 3
        snaps.append(0)
        return np.zeros((0, 2)) if 56 < len(snaps) <= 112 else np.array([(p0 + p1) / 2])

    monkeypatch.setattr(fit, "snap_edge_points", snap)
    monkeypatch.setattr(fit, "calibrate", lambda *a, **k: fits.pop(0))
    new, info = resnap_fit(np.zeros((H, W, 3), np.uint8), cal(0.0, 1.0))
    assert new.rms_px == 0.3 and info["kept"] is info["iterations"][1], info
