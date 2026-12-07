"""Accuracy report for a batch of exported fights (results only, no video).

For each job folder (a `process --export` output with summary.json) it counts hits and robot-hits
measured, then pools across the batch:
- interval width of the velocity change, (p95 - p5) / p50;
- camera agreement: for each robot-hit seen by two or more cameras, how far apart the cameras'
  velocity changes are, in units of their combined sd. With honest intervals, 90% of pairs fall
  within 2.15 sd (2-D, chi with 2 dof);
- launches measured in 3-D (flight arcs);
- weapon speed ratios at each hit, from the audio.

Usage: python scripts/batch_report.py OUTBOX_DIR job1 job2 ...
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np

out_dir, jobs = Path(sys.argv[1]), sys.argv[2:]
widths, pairs, flights, weapons = [], [], [], []
for job in jobs:
    S = json.loads((out_dir / job / "summary.json").read_text(encoding="utf-8"))
    n_meas = 0
    for h in S["hits"]:
        q = h["quantities"]
        for s in range(2):
            d = q.get(f"slot{s}.dv") or {}
            notes = d.get("notes") or ""
            if h["valid"] and d.get("p50") and not notes.startswith("not valid") and "unresolved" not in notes:
                n_meas += 1
                widths.append((d["p95"] - d["p5"]) / d["p50"])
            if "flight arc" in notes:
                flights.append((job, round(h["t"], 2), S["fight"][f"slot{s}"], d.get("p50")))
        for slot, dd in (h.get("per_view") or {}).items():
            V = {c: v for c, v in (dd.get("views") or {}).items() if c != "contact" and v.get("dv") is not None}
            for (a, va), (b, vb) in itertools.combinations(V.items(), 2):
                gap = float(np.linalg.norm(np.subtract(va["dv"], vb["dv"])))
                pairs.append((job, h["t"], slot, a, b, gap, gap / np.hypot(va["sd"], vb["sd"])))
        for k, v in q.items():
            if k.startswith("weapon_") and k.endswith("speed_ratio") and v.get("p50") is not None:
                weapons.append((job, h["t"], k, v["p5"], v["p50"], v["p95"], (v.get("notes") or "")[:70]))
    print(f"{job}: {S['fight']['slot0']} v {S['fight']['slot1']}: hits {len(S['hits'])}, robot-hits measured {n_meas}")

if widths:
    W = np.array(widths)
    print(f"\nmeasured robot-hits {len(W)}: interval width (p95-p5)/p50 median {np.median(W):.2f}, "
          f"quartiles {np.round(np.percentile(W, [25, 75]), 2)}")
if pairs:
    gap, z = np.array([p[5] for p in pairs]), np.array([p[6] for p in pairs])
    print(f"camera pairs {len(pairs)}: |dv_a - dv_b| median {np.median(gap):.2f} m/s, in sd units median "
          f"{np.median(z):.2f}; share within 2.15 sd (should be 0.90): {np.mean(z < 2.15):.2f}")
    for p in sorted(pairs, key=lambda p: -p[6])[:8]:
        print(f"   worst: {p[0]} {p[1]:.2f} s {p[2]} {p[3]} v {p[4]}: {p[5]:.2f} m/s apart ({p[6]:.1f} sd)")
print("launches measured in 3-D (job, t, robot, dv p50):", flights)
print("weapon speed ratios (speed after / before):")
for w in weapons:
    print(f"   {w[0]} {w[1]:.2f} s {w[2]} {w[4]:.2f} [{w[3]:.2f}, {w[5]:.2f}] {w[6]}")
