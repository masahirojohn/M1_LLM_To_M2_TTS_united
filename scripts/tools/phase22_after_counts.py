#!/usr/bin/env python3
import csv
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sid = sys.argv[1]
text = (ROOT / "logs" / f"{sid}.log").read_text(encoding="utf-8", errors="replace")
keys = [
    "mouth_hold_extend",
    "REBUFFERING",
    "AUDIO_BEFORE_M0",
    "ENQUEUE_BLOCKED",
    "clear_queue",
    "SSOT_WAIT",
    "SSOT_CATCHUP",
    "IDLE_BG",
    "hang_used=True",
    "png_verified=False",
    "automatic_activity_detection.disabled=True",
    "hol_gap=",
]
for k in keys:
    print(f"{k}: {text.count(k)}")
# AUDIO_BEFORE that actually enqueued? ENQUEUE_BLOCKED pairing
print("m0_worker pool n=2 lines:", text.count("[m0_pool][turn_ready]"))
rss = ROOT / "logs" / f"{sid}_rss.csv"
if rss.exists():
    rows = list(csv.DictReader(rss.open(encoding="utf-8")))
    by = defaultdict(list)
    for r in rows:
        by[r["name"]].append(float(r["rss_mb"]))
    for k, xs in sorted(by.items()):
        print(f"RSS {k}: n={len(xs)} min={min(xs):.1f} p50={st.median(xs):.1f} max={max(xs):.1f}")
else:
    print("RSS: missing")
