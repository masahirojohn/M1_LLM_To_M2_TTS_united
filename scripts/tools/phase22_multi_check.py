#!/usr/bin/env python3
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sid = sys.argv[1]
t = (ROOT / "logs" / f"{sid}.log").read_text(encoding="utf-8", errors="replace")
for pat in (
    "clear_queue",
    "clear_queue_sent",
    "marker_only",
    "no_clear_queue",
    "generation_complete",
    "AUDIO_BEFORE_M0",
    "ENQUEUE_BLOCKED",
    "SSOT_WAIT",
    "SSOT_CATCHUP",
    "automatic_activity_detection.disabled=True",
):
    print(f"{pat}: {t.count(pat)}")
print("--- clear/gen lines ---")
for line in t.splitlines():
    if "clear_queue" in line or "generation_complete" in line or "talkover" in line.lower():
        print(line[:240])
reb = []
for line in t.splitlines():
    if "[audio_chunk_player_persistent][REBUFFERING]" in line:
        reb.append(line[:200])
print(f"REB event lines: {len(reb)}")
for x in reb[:12]:
    print(x)
