"""Driving-style statistics across every processed fight (results only, no video).

Scans an outbox of `process --export` folders, keeps the newest export of each fight, and writes
roborcv_data/stats/driving.csv (a row per robot per fight) and driving_hits.csv (a row per robot per
valid hit), then prints winners against losers and weapon families. Metrics: roborcv/behaviour.py.

Usage (repo root): python scripts/driving_stats.py [OUTBOX_DIR] [OUT_DIR] [--window A B]
--window A B measures only seconds A to B of each fight (e.g. 0 30 for the opening, before damage
builds up) and writes driving_A_B.csv and driving_hits_A_B.csv instead.
"""
import sys
from pathlib import Path

import numpy as np

from roborcv.behaviour import pool, summary_text

args, window, suffix = sys.argv[1:], (0.0, np.inf), ""
if "--window" in args:
    i = args.index("--window")
    window = (float(args[i + 1]), float(args[i + 2]))
    suffix = f"_{args[i + 1]}_{args[i + 2]}"
    args = args[:i] + args[i + 3:]
outbox = args[0] if args else Path.home() / "roborcv_work" / "outbox"
out_dir = args[1] if len(args) > 1 else Path("roborcv_data/stats")
rows, hit_rows = pool(outbox, out_dir, window=window, suffix=suffix)
print(summary_text(rows, hit_rows))
print(f"\nwrote {Path(out_dir) / f'driving{suffix}.csv'} and {Path(out_dir) / f'driving_hits{suffix}.csv'}")
