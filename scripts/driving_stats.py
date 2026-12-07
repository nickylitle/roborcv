"""Driving-style statistics across every processed fight (results only, no video).

Scans an outbox of `process --export` folders, keeps the newest export of each fight, and writes
roborcv_data/stats/driving.csv (a row per robot per fight) and driving_hits.csv (a row per robot per
valid hit), then prints winners against losers and weapon families. Metrics: roborcv/behaviour.py.

Usage (repo root): python scripts/driving_stats.py [OUTBOX_DIR] [OUT_DIR]
"""
import sys
from pathlib import Path

from roborcv.behaviour import pool, summary_text

outbox = sys.argv[1] if len(sys.argv) > 1 else Path.home() / "roborcv_work" / "outbox"
out_dir = sys.argv[2] if len(sys.argv) > 2 else Path("roborcv_data/stats")
rows, hit_rows = pool(outbox, out_dir)
print(summary_text(rows, hit_rows))
print(f"\nwrote {Path(out_dir) / 'driving.csv'} and {Path(out_dir) / 'driving_hits.csv'}")
