"""Calibrate without clicks: from the floor's colours, rough marks or the usual mount."""
from __future__ import annotations

from typing import Any

import numpy as np

from .fit import EDGE_POINTS, _point_line_dist, calibrate, plausible_camera, resnap_fit, snap_edge_points
from .model import Calibration, FOCAL_FAMILY, LENS_IPHONE_15_PRO_ULTRAWIDE, height_prior
from .moved import search_rotation


# ---------------------------------------------------------------- automatic floor detection

def floor_region(img: np.ndarray, seed: tuple[int, int] | None = None, tol: float = 22.0,
                 uneven_light: bool = False) -> np.ndarray:
    """Floor-coloured region connected to a seed point: painted grey floor plus the pink and cyan
    corner zones and white logos, bounded by the dark skirt. Holes (robots, debris) are filled.

    The floor's colour is read from a small patch at the seed. uneven_light is for a view where that
    fails: the patch sits on a logo, or the light falls off across the floor so that one colour covers
    only part of it. The colour is then the usual colour of a wide box round the seed, fitted as a
    smooth function of position to the floor found so far, and the floor found again from that. For
    high cameras, where the floor fills the picture: on a low camera's view it takes in the skirt."""
    import cv2
    H, W = img.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(img, (0, 0), 2), cv2.COLOR_BGR2LAB).astype(np.float32)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    if seed is None:
        seed = (W // 2, int(H * 0.6))
    r = (W // 4, H // 4) if uneven_light else (30, 30)
    y0, y1 = max(seed[1] - r[1], 0), min(seed[1] + r[1], H)
    x0, x1 = max(seed[0] - r[0], 0), min(seed[0] + r[0], W)
    ref = np.median(lab[y0:y1, x0:x1].reshape(-1, 3), axis=0)
    gray_floor = np.linalg.norm(lab - ref, axis=2) < tol
    if uneven_light:
        y, x = np.mgrid[0:H, 0:W].astype(np.float32)
        x, y = x / W - 0.5, y / H - 0.5
        A = np.stack([np.ones_like(x), x, y, x * x, x * y, y * y], -1)
        for _ in range(3):
            m = gray_floor[::4, ::4]
            if m.sum() < 100:
                break
            coef = np.linalg.lstsq(A[::4, ::4][m], lab[::4, ::4][m], rcond=None)[0]
            gray_floor = np.linalg.norm(lab - A @ coef, axis=2) < tol
    pink = (hsv[..., 0] > 140) & (hsv[..., 1] > 70) & (hsv[..., 2] > 100)
    cyan = (hsv[..., 0] > 75) & (hsv[..., 0] < 105) & (hsv[..., 1] > 70) & (hsv[..., 2] > 100)
    white = (hsv[..., 1] < 40) & (hsv[..., 2] > 170)
    k5 = np.ones((5, 5), np.uint8)
    zones = cv2.dilate((pink | cyan | white).astype(np.uint8), k5).astype(bool)
    m = (gray_floor | zones).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k5)
    n, lab_, st, _ = cv2.connectedComponentsWithStats(m)
    k = lab_[seed[1], seed[0]]
    if k == 0:
        k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    comp = (lab_ == k).astype(np.uint8)
    # fill the holes: what a flood from outside does not reach. One pixel added all round lets it past a floor
    # that runs off the image
    ff = np.pad(comp, 1)
    cv2.floodFill(ff, np.zeros((H + 4, W + 4), np.uint8), (0, 0), 1)
    comp[ff[1:-1, 1:-1] == 0] = 1
    return comp.astype(bool), pink & comp.astype(bool), cyan & comp.astype(bool)


def _ransac_lines(P: np.ndarray, n_lines: int = 6, thr: float = 2.0, min_inl: int = 60, iters: int = 600,
                  seed: int = 0, min_len: float = 40) -> list[dict]:
    rng = np.random.default_rng(seed)
    P = P.astype(float)
    out = []
    for _ in range(n_lines):
        if len(P) < min_inl:
            break
        best = None
        for _ in range(iters):
            i, j = rng.choice(len(P), 2, replace=False)
            d = P[j] - P[i]
            Ln = np.linalg.norm(d)
            if Ln < max(min_len, 1e-6):
                continue
            nrm = np.array([-d[1], d[0]]) / Ln
            inl = np.abs((P - P[i]) @ nrm) < thr
            if best is None or inl.sum() > best.sum():
                best = inl
        if best is None or best.sum() < min_inl:
            break
        Q = P[best]
        c = Q.mean(0)
        _, _, vt = np.linalg.svd(Q - c)
        dv = vt[0]
        pr = (Q - c) @ dv
        out.append(dict(c=c, d=dv, n=int(best.sum()), p0=c + pr.min() * dv, p1=c + pr.max() * dv))
        P = P[~best]
    return out


def auto_floor_edges(img: np.ndarray, seed: tuple[int, int] | None = None, uneven_light: bool = False) -> dict:
    """Propose floor edges e0..e3 (c_i -> c_i+1) from one frame, using the pink (red, c0) and cyan
    (blue, c2) corner zones to name the corners. Returns edge segments (p0, p1) or None per edge,
    plus diagnostics. A proposal, not a calibration: check the overlay before trusting it."""
    import cv2
    H, W = img.shape[:2]
    floor, pink, cyan = floor_region(img, seed, uneven_light=uneven_light)
    cnts, _ = cv2.findContours(floor.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return dict(edges=[None] * 4, reason="no floor region")
    c = max(cnts, key=cv2.contourArea)[:, 0, :]
    inner = (c[:, 0] > 3) & (c[:, 0] < W - 4) & (c[:, 1] > 3) & (c[:, 1] < H - 4)
    lines = [l for l in _ransac_lines(c[inner]) if np.linalg.norm(l["p1"] - l["p0"]) > 0.12 * min(W, H)]
    # a true floor edge has (almost) all floor on one side of its infinite line; an edge of an object
    # standing on the floor (house bot, logo boundary) has floor on both sides
    fy, fx = np.nonzero(floor[::4, ::4])
    fpts = np.stack([fx * 4, fy * 4], 1).astype(float)
    valid = []
    for l in lines:
        side = (fpts - l["c"]) @ np.array([-l["d"][1], l["d"][0]])
        minority = min((side > 3).mean(), (side < -3).mean())
        l["minority"] = float(minority)
        if minority < 0.03:
            valid.append(l)
    lines = valid
    # drop near-duplicate lines (inner and outer edge of the same skirt)
    keep: list[dict] = []
    for l in sorted(lines, key=lambda x: -x["n"]):
        dup = False
        for k in keep:
            ang = abs(np.dot(l["d"], k["d"]))
            dist = abs((l["c"] - k["c"]) @ np.array([-k["d"][1], k["d"][0]]))
            if ang > 0.985 and dist < 0.06 * min(W, H):
                dup = True
        if not dup:
            keep.append(l)
    # a real floor edge is a crisp straight intensity edge along its whole visible length; a boundary
    # of the colour segmentation (shadow, logo, image border) is not
    for l in keep:
        l["snap_frac"] = len(snap_edge_points(img, l["p0"], l["p1"], n=14, search_px=6)) / 14.0
    # floor edges meet only at corners, at their ends: a line that meets a better supported edge in the
    # middle of its visible stretch is something standing against the skirt (the house bot). Only with
    # uneven_light, so for high cameras: a low camera's far edges meet at a shallow angle and overshoot
    # their corner by a long way.
    def cuts(a, b):
        A_ = np.array([a["p1"] - a["p0"], b["p0"] - b["p1"]]).T
        if abs(np.linalg.det(A_)) < 1e-6:
            return False
        return 0.25 < np.linalg.solve(A_, b["p0"] - a["p0"])[0] < 0.75

    kept = []
    for l in (l for l in keep if l["snap_frac"] >= 0.5):
        if not (uneven_light and any(cuts(k, l) for k in kept)):
            kept.append(l)
    keep = kept[:4]
    if len(keep) < 2:
        return dict(edges=[None] * 4, reason="fewer than 2 floor edges found")
    fc = np.argwhere(floor)[:, ::-1].mean(0)
    keep.sort(key=lambda l: np.arctan2(l["c"][1] - fc[1], l["c"][0] - fc[0]))   # around the floor, screen order
    if len(keep) == 3:
        # the missing edge sits in the widest angular gap: rotate it to between keep[2] and keep[0]
        ang = np.array([np.arctan2(l["c"][1] - fc[1], l["c"][0] - fc[0]) for l in keep])
        gaps = (np.roll(ang, -1) - ang) % (2 * np.pi)
        j = int(np.argmax(gaps))
        keep = keep[j + 1:] + keep[:j + 1]

    def inter(a, b):
        A = np.array([a["d"], -b["d"]]).T
        if abs(np.linalg.det(A)) < 1e-6:
            return None
        s = np.linalg.solve(A, b["c"] - a["c"])
        return a["c"] + s[0] * a["d"]

    # corners between consecutive lines (screen order is clockwise in image coordinates, i.e. y down)
    n = len(keep)
    corners = []
    for i in range(n):
        p = inter(keep[i], keep[(i + 1) % n]) if (n == 4 or i < n - 1) else None
        corners.append(p)
    zones = {}
    dist_to_edge = cv2.distanceTransform(floor.astype(np.uint8), cv2.DIST_L2, 5)
    diag = float(np.hypot(W, H))
    for key, zm in (("c0", pink), ("c2", cyan)):
        z = _corner_zone(zm, dist_to_edge)
        # a corner zone sits in a corner, against two floor edges; pink or cyan graphics elsewhere on
        # the floor (logos, lettering) touch at most one
        if z is not None and sum(_point_line_dist(z, l) < 0.12 * diag for l in keep) >= 2:
            zones[key] = z
    return dict(lines=keep, corner_candidates=corners, zones=zones, floor_centroid=fc, n_lines=n, floor=floor)


def _corner_zone(mask: np.ndarray, dist_to_edge: np.ndarray, min_area: int = 300) -> np.ndarray | None:
    """Centroid of the coloured corner zone: a solid patch touching the floor boundary. Logo lettering
    in the same colour is thin (removed by an opening) and sits away from the edges."""
    import cv2
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    best, score = None, 0.0
    for i in range(1, n):
        a = st[i, cv2.CC_STAT_AREA]
        if a < min_area:
            continue
        near_edge = float(np.mean(dist_to_edge[lab == i] < 12))
        sc = a * (0.1 + near_edge)
        if sc > score:
            best, score = cen[i], sc
    return None if best is None else np.asarray(best, float)


def _name_corners(K: list, lines: list, zones: dict, diag: float) -> int | None:
    """Index a of the corner candidate that is c0 (K[i] = L[i] x L[i+1], clockwise on screen; None if
    unknown). Each visible corner zone votes by its distance to the corner it implies; a zone whose
    corner is off the detected chain is scored by its distance to the known edge through it, plus a
    penalty, so known corners are preferred."""
    best = None
    for a in range(4):
        score, n = 0.0, 0
        for key, off in (("c0", 0), ("c2", 2)):
            if key not in zones:
                continue
            z = zones[key]
            i = (a - off) % 4
            if K[i] is not None:
                d = float(np.linalg.norm(z - K[i]))
            else:
                ds = [_point_line_dist(z, l) for l in (lines[i], lines[(i + 1) % 4]) if l is not None]
                d = (min(ds) if ds else diag) + 0.25 * diag
            score += d
            n += 1
        if n and (best is None or score < best[0]):
            best = (score, a)
    return None if best is None else best[1]


def auto_calibrate(img: np.ndarray, camera: str, cage: str, floor_m: tuple[float, float],
                   height_prior_m: tuple[float, float] | None = None, max_rms_px: float = 3.0,
                   min_iou: float = 0.6, lens_prior=LENS_IPHONE_15_PRO_ULTRAWIDE,
                   uneven_light: bool = False) -> tuple[Calibration | None, dict]:
    """Calibrate a camera from one image with no clicks.

    Needs three or four floor edges (corners may be off-screen) and at least one corner zone (pink =
    red corner c0, cyan = blue corner c2) to name the corners. With three edges the fourth edge is out
    of view; the fit is started from several guesses of where it lies and the best plausible one kept.
    Accepted only if the fit is tight, the camera sits somewhere sensible, and the fitted floor covers
    the floor region found in the image. uneven_light: see floor_region; try it when the plain fit fails."""
    import cv2
    det = auto_floor_edges(img, uneven_light=uneven_light)
    n = det.get("n_lines", 0)
    info = {"n_lines": n, "reason": det.get("reason")}
    if n not in (3, 4):
        info["reason"] = info.get("reason") or f"need 3 or 4 floor edges, found {n}"
        return None, info
    zones = det["zones"]
    if not zones:
        info["reason"] = "no corner zone (pink or cyan) visible to name the corners"
        return None, info
    H, W = img.shape[:2]
    diag = float(np.hypot(W, H))
    lines = list(det["lines"]) + [None] * (4 - n)
    K = [None if k is None else np.asarray(k, float) for k in list(det["corner_candidates"])[:4]]
    K += [None] * (4 - len(K))
    if n == 3:
        K[2] = K[3] = None
    if n == 4 and any(k is None for k in K):
        info["reason"] = "parallel edges in the image"
        return None, info
    a = _name_corners(K, lines, zones, diag)
    if a is None:
        info["reason"] = "could not name the corners"
        return None, info
    # world edge i (c_i -> c_i+1) is screen line L[a - i]
    edge_pts = []
    for i in range(4):
        l = lines[(a - i) % 4]
        edge_pts.append(snap_edge_points(img, l["p0"], l["p1"], n=14, search_px=6) if l is not None
                        else np.zeros((0, 2)))
    if sum(len(e) >= 3 for e in edge_pts) < n:
        info["reason"] = "too few snapped points on an edge"
        return None, info
    if height_prior_m is None:
        height_prior_m = height_prior(camera, floor_m)
    # initial corner guesses in world order c0..c3
    inits = []
    named = [K[(a - i) % 4] for i in range(4)]
    if n == 4:
        inits.append(np.array(named))
    else:
        # the two known corners share the middle edge; the unknown ones lie along the side edges, on
        # the far side from that edge. Try several distances.
        fc = det["floor_centroid"]
        k_known = [i for i in range(4) if named[i] is not None]
        span = float(np.linalg.norm(named[k_known[0]] - named[k_known[1]]))
        for t in (0.7, 1.2, 2.0, 3.5, 6.0):
            guess = [None if x is None else x.copy() for x in named]
            for i in range(4):
                if guess[i] is not None:
                    continue
                # neighbour of i that is known, and the screen line joining them
                for j in ((i - 1) % 4, (i + 1) % 4):
                    if named[j] is not None:
                        e = i if j == (i + 1) % 4 else j            # world edge index between i and j
                        l = lines[(a - e) % 4]
                        d = l["d"] / np.linalg.norm(l["d"])
                        if np.dot(fc - named[j], d) < 0:
                            d = -d
                        guess[i] = named[j] + t * span * d
                        break
            if all(g is not None for g in guess):
                inits.append(np.array(guess))
    corners = np.array([np.full(2, np.nan) if x is None else x for x in named])
    if n == 4:
        corners[:] = np.nan          # edges carry the four-edge fit, as before
    best, last_err = None, None
    for ci in inits:
        try:
            cal = calibrate(camera, cage, W, H, floor_m, corners, edge_pts, height_prior_m=height_prior_m,
                            init_corners=ci, focal_prior=None if n == 4 else (FOCAL_FAMILY * W, 0.15),
                            lens_prior=lens_prior)
        except Exception as e:  # noqa: BLE001
            last_err = e
            continue
        if not plausible_camera(cal, floor_m) or not np.isfinite(cal.rms_px):
            continue
        if best is None or cal.rms_px < best.rms_px:
            best = cal
    if best is None:
        info["reason"] = f"fit failed ({last_err})" if last_err else "no plausible fit"
        return None, info
    info.update(rms_px=best.rms_px, center=best.center.tolist(), corner_named_from=sorted(zones))
    poly = best.floor_mask(H, W)
    fl = det["floor"].astype(bool)
    iou = float((fl & poly).sum() / max((fl | poly).sum(), 1))
    info["floor_iou"] = iou
    if best.rms_px > max_rms_px or iou < min_iou:
        info["reason"] = f"fit rejected (rms {best.rms_px:.2f} px, floor overlap {iou:.2f})"
        return None, info
    return best, info


def calibrate_from_marks(img: np.ndarray, camera: str, cage: str, floor_m: tuple[float, float],
                         marks: dict, height_prior_m: tuple[float, float] | None = None,
                         focal_sd: float = 0.12, refine: bool = True,
                         lens_prior=LENS_IPHONE_15_PRO_ULTRAWIDE) -> tuple["Calibration | None", dict]:
    """Calibrate from rough marks made by looking at the image (by an AI or a person).

    marks = {"edges": [[p0, p1] or None, x4], "corners": [p or None, x4]}: edge i runs from corner c_i
    to c_i+1 (c0 = red/pink corner, counter-clockwise seen from above); p0, p1 bound the visible stretch
    of that floor edge. Corners may be rough guesses, even off-screen. Marks only need to be within
    about 10 px: edge points are snapped to the real intensity edge, corners are used only where an
    adjacent edge is out of view, and to start the fit."""
    H, W = img.shape[:2]
    if marks.get("edges") in (None, "auto"):
        marks = marks_from_corners(marks["corners"], W, H, marks.get("visible"))
    edge_pts, n_vis = [], 0
    for i in range(4):
        e = marks["edges"][i] if i < len(marks.get("edges", [])) else None
        pts = np.zeros((0, 2))
        if e is not None:
            p0, p1 = np.asarray(e[0], float), np.asarray(e[1], float)
            for search in (8, 14):
                pts = snap_edge_points(img, p0, p1, n=16, search_px=search, margin=0.03)
                if len(pts) >= 6:
                    break
        edge_pts.append(pts)
        n_vis += len(pts) >= 3
    info = dict(edge_points=[int(len(e)) for e in edge_pts])
    if n_vis < 2:
        info["reason"] = "fewer than two floor edges could be snapped"
        return None, info
    rough = [None if c is None else np.asarray(c, float) for c in marks.get("corners", [None] * 4)]
    corners = np.full((4, 2), np.nan)
    for i in range(4):
        both = len(edge_pts[(i - 1) % 4]) >= 3 and len(edge_pts[i]) >= 3
        if not both and rough[i] is not None and 0 <= rough[i][0] < W and 0 <= rough[i][1] < H:
            corners[i] = rough[i]           # visible corner whose edges are not both seen
    init = None
    if all(r is not None for r in rough):
        init = np.array(rough)
    if height_prior_m is None:
        height_prior_m = height_prior(camera, floor_m)
    try:
        cal = calibrate(camera, cage, W, H, floor_m, corners, edge_pts, height_prior_m=height_prior_m,
                        click_sd_px=1.0, init_corners=init,
                        focal_prior=(FOCAL_FAMILY * W, focal_sd), lens_prior=lens_prior)
    except Exception as e:  # noqa: BLE001
        info["reason"] = f"fit failed: {e}"
        return None, info
    if refine:
        loose = sum(len(e) >= 6 for e in edge_pts) < n_vis or n_vis < 4
        new, rinfo = resnap_fit(img, cal, height_prior_m=height_prior_m, lens_prior=lens_prior)
        info["resnap"] = rinfo["iterations"]
        if new is not cal and (loose or new.rms_px <= 1.5 * cal.rms_px):
            cal = new
    cal.notes = (cal.notes + " | from marked edges, snapped").strip(" |")
    info.update(rms_px=cal.rms_px, center=cal.center.round(3).tolist(), f=float(cal.theta[0]))
    if not plausible_camera(cal, floor_m):
        info["reason"] = f"implausible camera position {cal.center.round(2).tolist()}"
        return None, info
    return cal, info


def _clip_segment(p0: np.ndarray, p1: np.ndarray, W: int, H: int, margin: float = 6.0):
    """The part of segment p0-p1 inside the image (shrunk by margin), or None."""
    t = np.linspace(0.0, 1.0, 400)
    P = p0[None] + t[:, None] * (p1 - p0)[None]
    inside = (P[:, 0] > margin) & (P[:, 0] < W - margin) & (P[:, 1] > margin) & (P[:, 1] < H - margin)
    if inside.sum() < 20:
        return None
    i = np.flatnonzero(inside)
    return P[i[0]], P[i[-1]]


def marks_from_corners(corners: list, W: int, H: int, visible: list | None = None, inset: float = 0.06) -> dict:
    """Rough edges from rough corners: each edge runs between its two corners (corners may lie
    off-screen, even far off for the corner under a low camera), clipped to the image, and pulled in a
    little at the ends that are real corners in view (where the snap could catch the other edge)."""
    edges = []
    for i in range(4):
        a, b = corners[i], corners[(i + 1) % 4]
        if a is None or b is None or (visible is not None and not visible[i]):
            edges.append(None)
            continue
        a, b = np.asarray(a, float), np.asarray(b, float)
        seg = _clip_segment(a, b, W, H)
        if seg is None:
            edges.append(None)
            continue
        p0, p1 = seg
        d = p1 - p0
        pull = min(inset * float(np.linalg.norm(d)), 25.0) * d / max(float(np.linalg.norm(d)), 1e-9)
        if np.allclose(p0, a, atol=8):
            p0 = p0 + pull
        if np.allclose(p1, b, atol=8):
            p1 = p1 - pull
        edges.append([p0.tolist(), p1.tolist()])
    return dict(edges=edges, corners=corners)


def calibrate_from_mount(img: np.ndarray, camera: str, starts: list, max_rms_px: float = 1.5,
                         min_edges: int = 3) -> tuple[Calibration | None, dict]:
    """Calibrate a camera from checked fits of the same mount at other events (or of the same camera in
    a cage of the same build): each is turned to put the most floor boundary on image edges
    (search_rotation), then re-fitted to the edges it lands on (resnap_fit: focal length, lens and
    position free). For a view whose floor colour runs into the glass beside it, so that the floor
    region finds too few edges. starts: [(name, Calibration)]. Kept: the fit with the lowest rms that
    snaps at least min_edges edges. Good fits come to about 1 px; at nhrl_dec26pro Cage 2 a fit with
    rms 2.3 px had its far edge 45 px inside the floor."""
    best, info = None, dict(starts=len(starts))
    for name, s in starts:
        c = Calibration(camera, s.cage, s.width, s.height, s.theta.copy(), s.cov.copy(), s.floor_m, s.rms_px, s.n_points)
        if (img.shape[1], img.shape[0]) != (c.width, c.height):
            c = c.scaled(img.shape[1], img.shape[0])
        turned, _ = search_rotation(c, img)
        new, r = resnap_fit(img, turned if turned is not None else c,
                            height_prior_m=height_prior(camera, c.floor_m), focal_px=c.theta[0], focal_sd=0.05)
        if "kept" not in r:
            continue
        points = r["kept"]["points"]
        if sum(n >= EDGE_POINTS for n in points) < min_edges or new.rms_px > max_rms_px or not plausible_camera(new, new.floor_m):
            continue
        if best is None or new.rms_px < best.rms_px:
            best = new
            info.update(rms_px=new.rms_px, edge_points=points, center=new.center.round(3).tolist(),
                        start=name)
    if best is None:
        return None, dict(info, reason="no start from the usual mount fits this view's floor edges")
    best.notes = (best.notes + " | from the usual mount, re-fitted to this view's floor edges").strip(" |")
    return best, info


# ---------------------------------------------------------------- interactive clicking (desktop only)

def click_calibration_points(img: np.ndarray, n_edge: int = 4) -> dict[str, Any]:
    """OpenCV window: click 4 corners (red corner first, CCW from above), then points on each edge.

    Keys: left click = add point, n = corner not visible / next edge, u = undo, q = finish.
    Returns pixel lists; a skipped corner is None.
    """
    import cv2
    names = ["c0 (pink/red corner)", "c1 (next corner counterclockwise)", "c2 (cyan/blue corner)", "c3 (last corner)"]
    steps = [f"corner {names[i]}, n = not visible" for i in range(4)] + \
            [f"edge c{i}->c{(i + 1) % 4} ({n_edge} pts, n=next)" for i in range(4)]
    pts: dict[str, list] = {"corners": [], "edges": [[] for _ in range(4)]}
    state = {"step": 0}
    win = "roborcv calibration"
    disp_scale = min(1.0, 1600 / img.shape[1])

    def on_mouse(ev, x, y, *_):
        if ev != cv2.EVENT_LBUTTONDOWN:
            return
        p = (x / disp_scale, y / disp_scale)
        s = state["step"]
        if s < 4:
            pts["corners"].append(p)
            state["step"] += 1
        elif s < 8:
            pts["edges"][s - 4].append(p)

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        vis = cv2.resize(img, None, fx=disp_scale, fy=disp_scale)
        for i, p in enumerate(pts["corners"]):
            if p is None:
                continue
            q = (int(p[0] * disp_scale), int(p[1] * disp_scale))
            cv2.circle(vis, q, 6, (0, 0, 255) if i == 0 else (0, 255, 255), 2)
            cv2.putText(vis, f"c{i}", (q[0] + 8, q[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        for e in pts["edges"]:
            for p in e:
                cv2.circle(vis, (int(p[0] * disp_scale), int(p[1] * disp_scale)), 4, (255, 200, 0), -1)
        s = state["step"]
        msg = steps[s] if s < len(steps) else "done: press q"
        cv2.putText(vis, f"click {msg} | u=undo n=next q=finish", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (255, 255, 255), 2)
        cv2.imshow(win, vis)
        k = cv2.waitKey(30) & 0xFF
        if k == ord("q") and len(pts["corners"]) == 4:
            break
        if k == ord("n") and s < 4:            # corner outside the picture or hidden
            pts["corners"].append(None)
            state["step"] += 1
        elif k == ord("n") and s >= 4:
            state["step"] = min(s + 1, 8)
        if k == ord("u"):
            if s >= 4 and s < 8 and pts["edges"][s - 4]:
                pts["edges"][s - 4].pop()
            elif s <= 4 and pts["corners"]:
                pts["corners"].pop()
                state["step"] = len(pts["corners"])
    cv2.destroyWindow(win)
    return pts
