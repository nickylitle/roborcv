"""Synthetic multi-camera fights with known physics, for validating roborcv end to end.

Renders a painted floor, cage walls and two box-shaped robots through realistic camera
models (distortion, unsynchronised clocks, frame-time jitter, rolling shutter, motion blur,
sensor noise). The truth (velocities before and after a hit, masses) is returned alongside,
so bias and interval coverage of every reported quantity can be measured.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .camera import backproject, camera_center, project, rotation_to_rvec, floor_corners

# Measured on the n batch's 4K hit windows (about 95 fights, 12 and 30 lb; overhead against ceiling, robust):
# one camera's centroid wander grows from 2.5 mm over 33 ms to 9.8 mm over 0.27 s, which two first-order
# filters of 0.1 s with an sd of 11 mm match. 11 mm is 2.4% of the robots' typical 0.45 m length.
WANDER_SD = 0.024
WANDER_TAU_S = 0.1
# The robots' acceleration drifts too (hits.ACCEL_DRIFT): q per axis before and after the hit, m/s^2.5
DRIFT_Q = (12.0, 16.5)   # the overhead's, lower than the ceiling's (whose own wander adds to it)


@dataclass
class SynthRobot:
    L: float
    W: float
    H: float
    mass: float
    top_bgr: tuple[int, int, int]
    side_bgr: tuple[int, int, int]
    # motion around the hit (tau = t - t_hit)
    p_hit: np.ndarray
    v_pre: np.ndarray
    a_pre: np.ndarray
    v_post: np.ndarray
    decel: float
    yaw_hit: float
    w_pre: float
    w_post: float
    drift: np.ndarray | None = None    # (K, 3) tau, dx, dy: departure from the smooth motion (drift_path)

    def state(self, t: np.ndarray | float, t_hit: float):
        """True centre (n, 2) in metres and heading (n,) in radians at times t (s), for a hit at
        t_hit."""
        tau = np.atleast_1d(np.asarray(t, float) - t_hit)
        p = np.empty((tau.size, 2))
        yaw = np.empty(tau.size)
        pre = tau < 0
        p[pre] = self.p_hit + np.outer(tau[pre], self.v_pre) + 0.5 * np.outer(tau[pre] ** 2, self.a_pre)
        yaw[pre] = self.yaw_hit + self.w_pre * tau[pre]
        sp = np.linalg.norm(self.v_post)
        u = self.v_post / sp if sp > 0 else np.zeros(2)
        tq = np.minimum(tau[~pre], sp / self.decel if self.decel > 0 else np.inf)
        p[~pre] = self.p_hit + np.outer(tq * sp - 0.5 * self.decel * tq ** 2, u)
        yaw[~pre] = self.yaw_hit + self.w_post * tau[~pre]
        if self.drift is not None:
            p += np.stack([np.interp(tau, self.drift[:, 0], self.drift[:, k]) for k in (1, 2)], 1)
        return p, yaw


def drift_path(rng: np.random.Generator, q_pre: float, q_post: float, span: float = 1.0, dt: float = 0.001) -> np.ndarray:
    """A robot's acceleration drifting as a random walk away from the hit (intensity q, m/s^2.5, per axis;
    hits.ACCEL_DRIFT): its position departs from the smooth path as a twice-integrated random walk that is
    zero, with zero slope, at the hit, so the velocities at the hit (the truth) are unchanged. Returns
    (K, 3) rows of tau, dx, dy for SynthRobot.drift."""
    n = int(round(span / dt))
    out = []
    for sgn, q in ((-1, q_pre), (1, q_post)):
        a = np.cumsum(rng.normal(0.0, q * np.sqrt(dt), (n, 2)), 0)    # acceleration
        x = np.cumsum(np.cumsum(a, 0) * dt, 0) * dt
        out.append(np.c_[sgn * dt * np.arange(1, n + 1), x])
    pre, post = out
    return np.vstack([pre[::-1], [[0.0, 0.0, 0.0]], post])


@dataclass
class SynthCamera:
    name: str
    theta: np.ndarray
    width: int
    height: int
    fps: float = 60.0
    clock_offset: float = 0.0      # camera clock = fight clock + offset (what sync must recover)
    readout: float = 0.0           # signed rolling-shutter readout time (s)
    exposure: float = 0.006
    jitter_sd: float = 0.0008
    noise_sd: float = 2.5

    @property
    def cx(self):
        """Image centre, x (pixels)."""
        return (self.width - 1) / 2

    @property
    def cy(self):
        """Image centre, y (pixels)."""
        return (self.height - 1) / 2


def look_at_camera(name: str, C, target, f: float, k1: float, k2: float, width: int, height: int,
                   roll_deg: float = 0.0, **kw) -> SynthCamera:
    """A synthetic camera at C looking at target (both (3,), metres in the cage frame). f: focal length in
    pixels; k1, k2: lens distortion."""
    C = np.asarray(C, float)
    z = np.asarray(target, float) - C
    z /= np.linalg.norm(z)
    up = np.array([0, 0, 1.0])
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0, 0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    if roll_deg:
        a = np.deg2rad(roll_deg)
        Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        R = Rz @ R
    t = -R @ C
    th = np.r_[f, k1, k2, rotation_to_rvec(R), t]
    return SynthCamera(name, th, width, height, **kw)


def _value_noise(x, y, scale, seed):
    rng = np.random.default_rng(seed)
    g = rng.normal(0, 1, (64, 64))
    gx = (x / scale) % 63
    gy = (y / scale) % 63
    x0, y0 = np.floor(gx).astype(int), np.floor(gy).astype(int)
    fx, fy = gx - x0, gy - y0
    v00, v10 = g[y0, x0], g[y0, x0 + 1]
    v01, v11 = g[y0 + 1, x0], g[y0 + 1, x0 + 1]
    return (v00 * (1 - fx) + v10 * fx) * (1 - fy) + (v01 * (1 - fx) + v11 * fx) * fy


def render_background(cam: SynthCamera, floor_m: tuple[float, float], seed: int = 3) -> np.ndarray:
    """Floor with paint texture and scuffs; walls and posts outside the floor (for features)."""
    L, W = floor_m
    yy, xx = np.mgrid[0:cam.height, 0:cam.width]
    uv = np.stack([xx.ravel(), yy.ravel()], 1).astype(float)
    P = backproject(cam.theta, uv, 0.0, cam.cx, cam.cy)
    X, Y = P[:, 0], P[:, 1]
    on = (np.abs(X) <= L / 2) & (np.abs(Y) <= W / 2) & np.isfinite(X)
    img = np.zeros((cam.height * cam.width, 3), np.float32)
    base = 46 + 6 * _value_noise(X, Y, 0.05, seed) + 3 * _value_noise(X, Y, 0.01, seed + 1)
    scuff = (np.abs(np.sin(X * 37 + Y * 11)) > 0.995) * 18
    fl = base + scuff
    img[on] = np.stack([fl[on] * 1.0, fl[on] * 1.02, fl[on] * 1.05], 1)
    # walls: everything off the floor, bright polycarbonate with dark posts every 0.6 m
    off = ~on
    ang = np.arctan2(np.nan_to_num(Y[off]), np.nan_to_num(X[off]))
    posts = (np.abs(np.sin(ang * 13)) > 0.92) * -70
    wall = 150 + 25 * _value_noise(np.nan_to_num(X[off]) * 3, np.nan_to_num(Y[off]) * 3, 0.2, seed + 2) + posts
    img[off] = np.stack([wall, wall * 0.98, wall * 0.95], 1)
    img = img.reshape(cam.height, cam.width, 3)
    return np.clip(img, 0, 255).astype(np.uint8)


def _box_faces(p, yaw, r: SynthRobot):
    c, s = np.cos(yaw), np.sin(yaw)
    hx, hy = r.L / 2, r.W / 2
    local = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]])
    R2 = np.array([[c, -s], [s, c]])
    xy = local @ R2.T + p
    bot = np.c_[xy, np.zeros(4)]
    top = np.c_[xy, np.full(4, r.H)]
    faces = [(top, r.top_bgr)]
    for i in range(4):
        j = (i + 1) % 4
        faces.append((np.array([bot[i], bot[j], top[j], top[i]]), r.side_bgr))
    # orientation stripe on the front half of the top
    front = np.array([[0.1 * hx, -hy * 0.6], [0.9 * hx, -hy * 0.6], [0.9 * hx, hy * 0.6], [0.1 * hx, hy * 0.6]])
    sxy = front @ R2.T + p
    faces.append((np.c_[sxy, np.full(4, r.H + 1e-4)], tuple(int(min(255, v * 1.6 + 40)) for v in r.top_bgr)))
    return faces


def _draw_robot(img: np.ndarray, cam: SynthCamera, p, yaw, r: SynthRobot) -> None:
    faces = _box_faces(p, yaw, r)
    Rm = cv2.Rodrigues(cam.theta[3:6])[0]
    C = -Rm.T @ cam.theta[6:9]
    order = sorted(range(len(faces)), key=lambda i: -np.linalg.norm(faces[i][0].mean(0) - C))
    # the stripe must be drawn right after the top face
    order = [i for i in order if i != len(faces) - 1] + [len(faces) - 1]
    for i in order:
        poly, col = faces[i]
        dense = []
        for a in range(len(poly)):
            b = (a + 1) % len(poly)
            for s in np.linspace(0, 1, 5, endpoint=False):
                dense.append(poly[a] + s * (poly[b] - poly[a]))
        uv = project(cam.theta, np.array(dense), cam.cx, cam.cy)
        if not np.isfinite(uv).all():
            continue
        cv2.fillPoly(img, [np.round(uv * 16).astype(np.int32)], col, lineType=cv2.LINE_AA, shift=4)


def centroid_wander(rng: np.random.Generator, n: int, fps: float, sd_m: float, tau_s: float = WANDER_TAU_S) -> np.ndarray:
    """(n, 2) slow errors (m) in where one camera sees one robot, frame by frame: white noise through two
    first-order filters of tau_s, which matches how the measured wander grows with the time between frames
    (WANDER_SD), started from its steady state."""
    rho = np.exp(-1.0 / (fps * tau_s))
    gain = np.sqrt((1 + rho) ** 2 / (1 + rho ** 2))     # the filtered wander's sd back to 1
    burn = int(5 * tau_s * fps)
    e = rng.normal(0.0, np.sqrt(1 - rho ** 2), (burn + n, 2))
    x, y, out = rng.normal(0.0, 1.0, 2), np.zeros(2), np.empty((burn + n, 2))
    for i in range(burn + n):
        x = rho * x + e[i]
        y = rho * y + (1 - rho) * x
        out[i] = y
    return sd_m * gain * out[burn:]


def render_frames(cam: SynthCamera, bg: np.ndarray, robots: list[SynthRobot], t_hit: float,
                  t_start: float, t_end: float, rng: np.random.Generator, n_sub: int = 3, wander: float = 0.0):
    """Yield (camera-clock timestamp, frame) for frames whose fight-clock time is in [t_start, t_end].

    wander: sd of a slow error in where this camera sees each robot, as a fraction of the robot's length
    (WANDER_SD; 0 = none). Real blob centroids wander with the robot's look (shadows, its weapon, the side
    it shows): a different wander per camera and robot (centroid_wander)."""
    C = camera_center(cam.theta)[:2]
    n0 = int(np.floor((t_start + cam.clock_offset) * cam.fps))
    n1 = int(np.ceil((t_end + cam.clock_offset) * cam.fps))
    offs = [centroid_wander(rng, n1 - n0 + 1, cam.fps, wander * r.L) if wander else np.zeros((n1 - n0 + 1, 2))
            for r in robots]
    for n in range(n0, n1 + 1):
        off = [o[n - n0] for o in offs]
        ts_cam = n / cam.fps + rng.normal(0, cam.jitter_sd)       # timestamp written in the file
        t_fight = ts_cam - cam.clock_offset                        # true capture start (row 0), fight clock
        acc = np.zeros(bg.shape, np.float32)
        for k in range(n_sub):
            img = bg.copy()
            dt_exp = (k + 0.5) / n_sub * cam.exposure - cam.exposure / 2
            # the farther robot first, so that the nearer one covers it
            for r, o in sorted(zip(robots, off), key=lambda ro: -np.linalg.norm(ro[0].state(t_fight, t_hit)[0][0] - C)):
                p0, _ = r.state(t_fight, t_hit)
                row = project(cam.theta, np.array([[p0[0, 0], p0[0, 1], r.H / 2]]), cam.cx, cam.cy)[0, 1]
                tr = t_fight + (np.clip(row, 0, cam.height) / cam.height) * cam.readout + dt_exp
                p, yaw = r.state(tr, t_hit)
                _draw_robot(img, cam, p[0] + o, yaw[0], r)
            acc += img
        fr = acc / n_sub + rng.normal(0, cam.noise_sd, bg.shape)
        fr = cv2.GaussianBlur(np.clip(fr, 0, 255).astype(np.uint8), (0, 0), 0.6)
        yield ts_cam, fr


def simulated_clicks(cam: SynthCamera, floor_m, rng, sd=1.5, n_edge=5):
    """What a person marking the floor would click: corners (4, 2) and n_edge points along each edge, in
    pixels with sd noise."""
    L, W = floor_m
    corners = project(cam.theta, floor_corners(L, W), cam.cx, cam.cy) + rng.normal(0, sd, (4, 2))
    c = floor_corners(L, W)
    edges = []
    for i in range(4):
        a, b = c[i], c[(i + 1) % 4]
        s = np.linspace(0.12, 0.88, n_edge)
        edges.append(project(cam.theta, a + s[:, None] * (b - a), cam.cx, cam.cy) + rng.normal(0, sd, (n_edge, 2)))
    return corners, edges


def random_hit_scenario(rng: np.random.Generator, floor_m=(2.4384, 2.4384), weight_class: int = 3):
    """Two robots meet near the middle; equal and opposite impulse; returns robots and truth."""
    from .config import class_limit_kg
    lim = class_limit_kg(weight_class)
    mA, mB = lim * rng.uniform(0.95, 1.0, 2)
    size = {3: (0.22, 0.18, 0.06), 12: (0.38, 0.30, 0.10), 30: (0.55, 0.45, 0.14)}[weight_class]
    LA, WA, HA = np.array(size) * rng.uniform(0.85, 1.15, 3)
    LB, WB, HB = np.array(size) * rng.uniform(0.85, 1.15, 3)
    d = rng.uniform(0, 2 * np.pi)
    u = np.array([np.cos(d), np.sin(d)])                 # A -> B direction at contact
    centre = rng.uniform(-0.25, 0.25, 2)
    gap = 0.5 * (max(LA, WA) + max(LB, WB)) * 0.9
    pA = centre - u * gap / 2
    pB = centre + u * gap / 2
    vA_pre = u * rng.uniform(1.0, 4.0) + rng.normal(0, 0.5, 2)
    vB_pre = -u * rng.uniform(0.0, 2.0) + rng.normal(0, 0.3, 2)
    J = rng.uniform(2.0, 10.0) * mB                       # impulse on B, N s
    jdir = u + rng.normal(0, 0.3, 2)
    jdir /= np.linalg.norm(jdir)
    vB_post = vB_pre + J * jdir / mB
    vA_post = vA_pre - J * jdir / mA
    rA = SynthRobot(LA, WA, HA, mA, (40, 40, 210), (30, 30, 120), pA, vA_pre, rng.normal(0, 3, 2), vA_post,
                    rng.uniform(2, 6), rng.uniform(0, np.pi), rng.normal(0, 1), rng.normal(0, 8))
    rB = SynthRobot(LB, WB, HB, mB, (210, 160, 40), (120, 90, 30), pB, vB_pre, rng.normal(0, 3, 2), vB_post,
                    rng.uniform(2, 6), rng.uniform(0, np.pi), rng.normal(0, 1), rng.normal(0, 8))
    truth = {}
    for k, r in enumerate((rA, rB)):
        dv = r.v_post - r.v_pre
        truth[f"slot{k}.dv"] = float(np.linalg.norm(dv))
        truth[f"slot{k}.impulse"] = float(r.mass * np.linalg.norm(dv))
        dv = r.v_post - r.v_pre
        truth[f"slot{k}.ke_trans_delivered"] = float(0.5 * r.mass * (dv @ dv))
        truth[f"slot{k}.speed_pre"] = float(np.linalg.norm(r.v_pre))
        truth[f"slot{k}.speed_post"] = float(np.linalg.norm(r.v_post))
        truth[f"slot{k}.d_yaw_rate"] = float(r.w_post - r.w_pre)
    truth["momentum_ratio"] = 1.0
    return [rA, rB], truth


def random_push_hit_scenario(rng: np.random.Generator, floor_m=(2.4384, 2.4384), weight_class: int = 3,
                             push_s: float = 0.6):
    """Two robots collide and do not part: after the impact they push on together at one velocity
    (a perfectly inelastic hit) for push_s, then separate. The velocity change at the impact is the
    truth; the blobs stay merged for the whole push, so it can only be measured through the contact."""
    from .config import class_limit_kg
    lim = class_limit_kg(weight_class)
    m = lim * rng.uniform(0.95, 1.0, 2)
    size = {3: (0.22, 0.18, 0.06), 12: (0.38, 0.30, 0.10), 30: (0.55, 0.45, 0.14)}[weight_class]
    dims = [np.array(size) * rng.uniform(0.9, 1.1, 3) for _ in range(2)]
    d = rng.uniform(0, 2 * np.pi)
    u = np.array([np.cos(d), np.sin(d)])                 # A -> B at the impact
    yaw = d + rng.normal(0, 0.15)                        # roughly head on: long sides face each other
    gap = 0.5 * (dims[0][0] + dims[1][0]) + 0.005
    c = rng.uniform(-0.2, 0.2, 2)
    p_hit = [c - u * gap / 2, c + u * gap / 2]
    v_pre = [u * rng.uniform(1.5, 3.5) + rng.normal(0, 0.3, 2), -u * rng.uniform(0.0, 1.5) + rng.normal(0, 0.2, 2)]
    v_c = (m[0] * v_pre[0] + m[1] * v_pre[1]) / m.sum()  # momentum shared after an inelastic hit
    out = rng.uniform(0.8, 1.5) * np.array([-u[1], u[0]]) # they part sideways at the end of the push
    robots, truth = [], {}
    looks = ((40, 40, 210), (30, 30, 120)), ((210, 160, 40), (120, 90, 30))
    for k in range(2):
        p_end = p_hit[k] + v_c * push_s
        keys = [[-0.6, *(p_hit[k] - v_pre[k] * 0.6), yaw], [0.0, *p_hit[k], yaw], [push_s, *p_end, yaw],
                [push_s + 0.5, *(p_end + (1 if k else -1) * out * 0.5), yaw]]
        robots.append(SynthPathRobot(*dims[k], float(m[k]), *looks[k], np.array(keys)))
        dv = v_c - v_pre[k]
        truth[f"slot{k}.dv"] = float(np.linalg.norm(dv))
        truth[f"slot{k}.impulse"] = float(m[k] * np.linalg.norm(dv))
        truth[f"slot{k}.speed_pre"] = float(np.linalg.norm(v_pre[k]))
        truth[f"slot{k}.speed_post"] = float(np.linalg.norm(v_c))
    truth["momentum_ratio"] = 1.0
    return robots, truth


def standard_cameras(floor_m=(2.4384, 2.4384), width=1920, height=1080, rng=None, cage="small"):
    """Overhead plus two opposite corner cameras, roughly like an NHRL 3 lb cage."""
    rng = rng or np.random.default_rng(0)
    L = floor_m[0]
    z_over = 1.30 if cage == "small" else 2.6
    f_over = height * 0.92 * z_over / L
    cams = [
        look_at_camera("Overhead-High", [rng.normal(0, 0.03), rng.normal(0, 0.03), z_over], [0, 0, 0], f_over,
                       -0.10, 0.015, width, height, roll_deg=rng.uniform(-3, 3)),
        look_at_camera("Red", [-L * 0.62, -L * 0.62, z_over * 0.95], [0, 0, 0], width * 0.48, -0.06, 0.01,
                       width, height),
        look_at_camera("Blue", [L * 0.62, L * 0.62, z_over * 0.95], [0, 0, 0], width * 0.48, -0.06, 0.01,
                       width, height),
    ]
    for c in cams:
        c.clock_offset = rng.uniform(-0.5, 0.5)
        c.readout = rng.uniform(-0.015, 0.015)
    return cams


@dataclass
class SynthPathRobot:
    """Robot following keyframes (t, x, y, yaw), linear in between: for shoving matches and swaps."""
    L: float
    W: float
    H: float
    mass: float
    top_bgr: tuple[int, int, int]
    side_bgr: tuple[int, int, int]
    keys: np.ndarray            # (K, 4)

    def state(self, t, t_hit=0.0):
        """True centre (n, 2) in metres and heading (n,) in radians at times t (s), between the path's
        key points."""
        t = np.atleast_1d(np.asarray(t, float))
        k = self.keys
        p = np.stack([np.interp(t, k[:, 0], k[:, 1]), np.interp(t, k[:, 0], k[:, 2])], 1)
        return p, np.interp(t, k[:, 0], k[:, 3])


def random_shove_scenario(rng: np.random.Generator, colors: str = "similar", contact_s: float | None = None):
    """Two robots meet, shove together while turning (blobs merged), then break apart in random
    directions: the hardest case for keeping identities. Returns robots, (t_start, t_end), t_split."""
    size = (0.22, 0.18, 0.06)
    T = contact_s if contact_s is not None else rng.uniform(0.4, 1.2)
    c = rng.uniform(-0.3, 0.3, 2)
    d = rng.uniform(0, 2 * np.pi)
    u = np.array([np.cos(d), np.sin(d)])
    gap = 0.20
    if colors == "identical":
        tops = [(55, 55, 55), (55, 55, 55)]
        sides = [(32, 32, 32), (32, 32, 32)]
    elif colors == "similar":
        tops = [(52, 52, 58), (60, 58, 52)]          # two dark grey robots, slightly different tint
        sides = [(30, 30, 34), (34, 33, 30)]
    else:
        tops = [(40, 40, 210), (210, 160, 40)]
        sides = [(30, 30, 120), (120, 90, 30)]
    robots = []
    spin = rng.uniform(-2.5, 2.5)                    # the pair rotates while shoving
    for k, sgn in enumerate((-1, 1)):
        p_meet = c + sgn * u * gap / 2
        p_start = p_meet + sgn * u * rng.uniform(0.4, 0.7)
        keys = [[-0.45, *p_start, rng.uniform(0, np.pi)], [0.0, *p_meet, 0.3]]
        n_sub = 6
        for j in range(1, n_sub + 1):
            tt = T * j / n_sub
            ang = d + spin * tt
            uu = np.array([np.cos(ang), np.sin(ang)])
            drift = u * 0.25 * tt
            keys.append([tt, *(c + drift + sgn * uu * gap / 2), 0.3 + spin * tt])
        out = rng.uniform(0, 2 * np.pi)
        last = np.array(keys[-1][1:3])
        keys.append([T + 0.5, *(last + rng.uniform(0.4, 0.9) * np.array([np.cos(out), np.sin(out)])), keys[-1][3] + 0.5])
        L_, W_, H_ = np.array(size) * rng.uniform(0.9, 1.1, 3)
        robots.append(SynthPathRobot(L_, W_, H_, 1.33, tops[k], sides[k], np.array(keys)))
    return robots, (-0.45, T + 0.5), T
