"""One drive side down, from robot motion, across every processed fight (results only, no video).

Scans an outbox of `process --export` folders, keeps the newest export of each fight, runs
roborcv/driveside.py on each robot and writes roborcv_data/stats/drive_side.csv (a row per robot per
fight: intervals with one side down, first lost, recovered, share of the fight). Then prints, per
weight class, how often a side goes down, comes back, and whether the robot still won.

Usage (repo root): python scripts/drive_side.py [OUTBOX_DIR] [OUT_CSV]
"""
import sys
from pathlib import Path

import numpy as np

from roborcv.driveside import pool

args = sys.argv[1:]
outbox = args[0] if args else Path.home() / "roborcv_work" / "outbox"
out_csv = args[1] if len(args) > 1 else Path("roborcv_data/stats/drive_side.csv")
rows = pool(outbox, out_csv)
print(f"{'weight':>6} {'judged':>6} {'side down':>10} {'came back':>10} {'down s p50':>10} {'still won':>10}")
for w in sorted({r["weight"] for r in rows}):
    j = [r for r in rows if r["weight"] == w and r["judged"]]
    d = [r for r in j if r["n_down"]]
    back = sum(np.isfinite(r["recovered_s"]) for r in d)
    won = [r["won"] for r in d if r["won"] is not None]
    med = np.median([r["down_s"] for r in d]) if d else np.nan
    print(f"{w:>6} {len(j):>6} {len(d):>10} {back:>10} {med:>10.0f} {f'{sum(won)}/{len(won)}':>10}")
print(f"\nwrote {out_csv}")
