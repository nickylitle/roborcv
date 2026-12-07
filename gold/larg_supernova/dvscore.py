"""Score an export's hit velocity changes against the hand-checked overhead track.

usage (repo root): python gold/larg_supernova/dvscore.py <export dir> [<export dir> ...]

The reference is each robot's velocity change from oh_gt.npz: straight lines fitted to its floor
positions 0.3 s before and after the contact (contact_s centred on the hit time). It is a reference,
not the truth: it ignores height (an airborne robot projects off its floor spot), walls inside the
0.3 s, and where the impact sits in the contact. Read big misses, not small ones.
Prints, per robot-hit, the final |dv| with its 90% interval and the vector error of each camera's own
fit (* = used), then the share of intervals that hold the reference and the median vector error.
"""
import json
import sys

import numpy as np

from roborcv import config
from roborcv.camera import Calibration, backproject
from roborcv.track import TrackResult

zp = config.league()["priors"]["centroid_height_m"][12]
Z = 0.5 * (zp["low"] + zp["high"])
gt = TrackResult.load("gold/larg_supernova/oh_gt.npz")
cal = Calibration.load("calibrations/nhrl_oct26_cage1/Cage-1-Overhead-High.yaml").scaled(gt.width, gt.height)
G = np.stack([backproject(cal.theta, gt.uv[:, s], Z, cal.cx, cal.cy)[:, :2] for s in range(2)], 1)
OK = ~gt.missing & ~gt.merged & np.isfinite(G).all(2)
num = lambda x: np.nan if x is None else float(x)


def vel(s, a, b):
    k = OK[:, s] & (gt.t >= a) & (gt.t <= b)
    return np.polyfit(gt.t[k], G[k, s], 1)[0] if k.sum() >= 5 and np.ptp(gt.t[k]) > 0.1 else None


for d in (sys.argv[1:] if __name__ == "__main__" else []):
    print("=====", d)
    rows = []
    for h in json.load(open(f"{d}/summary.json"))["hits"]:
        c = h.get("contact_s") or 0.05
        for s in range(2):
            vp, va = vel(s, h["t"] - c / 2 - 0.3, h["t"] - c / 2), vel(s, h["t"] + c / 2, h["t"] + c / 2 + 0.3)
            if vp is None or va is None:
                continue
            g, q = va - vp, h["quantities"]
            fin = np.array([num(q.get(f"slot{s}.dv_x", {}).get("p50")), num(q.get(f"slot{s}.dv_y", {}).get("p50"))])
            lo, hi = num(q.get(f"slot{s}.dv", {}).get("p5")), num(q.get(f"slot{s}.dv", {}).get("p95"))
            pv = h["per_view"].get(f"slot{s}", {})
            views = " ".join(f"{k.replace('Cage-1-', '')}{'*' if k in pv.get('used', []) else ''} "
                             f"{np.linalg.norm(np.subtract(v['dv'], g)):.1f}" for k, v in pv.get("views", {}).items())
            inside = lo <= np.linalg.norm(g) <= hi
            if np.isfinite(lo):
                rows.append((inside, np.linalg.norm(fin - g)))
            print(f"{h['t']:6.2f} {'LS'[s]}  reference {np.linalg.norm(g):4.1f}  final {np.linalg.norm(fin):4.1f} "
                  f"[{lo:4.1f}, {hi:4.1f}] {'in ' if inside else 'OUT'}  error {np.linalg.norm(fin - g):4.1f}  | {views}")
    if rows:
        a = np.array(rows)
        print(f"{len(a)} robot-hits measured: reference inside the 90% interval {a[:, 0].mean():.2f}, "
              f"median vector error {np.median(a[:, 1]):.2f} m/s")
