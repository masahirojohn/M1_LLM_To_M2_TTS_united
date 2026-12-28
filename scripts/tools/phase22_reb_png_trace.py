#!/usr/bin/env python3
"""Trace REB / pending / png / coverage around sporadic dropout windows."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main(sid: str) -> None:
    log = (ROOT / "logs" / f"{sid}.log").read_text(encoding="utf-8", errors="replace")
    synth = ROOT / "logs" / f"{sid}_synth.log"
    texts = [("main", log)]
    if synth.exists():
        texts.append(("synth", synth.read_text(encoding="utf-8", errors="replace")))

    for label, text in texts:
        print(f"\n==== {label} ====")
        # player responses with state transitions
        pending_low = []
        reb_events = []
        for line in text.splitlines():
            if "__AUDIO_PLAYER_RESPONSE__" not in line and "PLAYOUT" not in line and "[sync][virtualcam]" not in line:
                # also m0 coverage
                if any(
                    k in line
                    for k in (
                        "m0_tail",
                        "AUDIO_BEFORE",
                        "ENQUEUE_BLOCKED",
                        "png_verified=False",
                        "coverage",
                        "SSOT_",
                        "IDLE_BG",
                        "rendered_end",
                        "REBUFFERING",
                        "UNDERRUN",
                    )
                ):
                    if "pipeline_chunk] pipeline_seq=" in line and "png_verified=True" in line:
                        continue
                    print(line[:260])
                continue
            if "__AUDIO_PLAYER_RESPONSE__" in line:
                m = re.search(r"\{.*\}", line)
                if not m:
                    continue
                try:
                    j = json.loads(m.group(0))
                except Exception:
                    continue
                st = j.get("state")
                pms = float(j.get("pending_ms") or 0)
                plm = float(j.get("player_local_ms") or 0)
                if st == "REBUFFERING" or pms < 80:
                    pending_low.append((plm, pms, st, j.get("chunk"), j.get("queue_size")))
                if st == "REBUFFERING":
                    reb_events.append((plm, pms, j.get("chunk"), j.get("rebuffer_count")))
        print(f"pending_low/REB-ish events: {len(pending_low)}")
        # unique by player_local_ms bucket
        seen = set()
        for e in pending_low:
            b = int(e[0] // 40)
            if b in seen:
                continue
            seen.add(b)
            print(f"  t={e[0]:.0f} pending_ms={e[1]:.1f} state={e[2]} chunk={e[3]} qsize={e[4]}")
        print(f"REB events unique: {len(reb_events)}")
        for e in reb_events[:40]:
            print(f"  reb t={e[0]:.0f} pending={e[1]:.1f} chunk={e[2]} reb_count={e[3]}")

    # Mouth freeze runs (same mouth_id while high rms) — visual "stuck lip" proxy
    root = ROOT / "out/obs_realtime_session_loop" / sid
    stj = root / "turn_001/01_audio_stream_bridge/stream_mouth/mouth_streamer.json"
    if stj.exists():
        dbg = json.loads(stj.read_text(encoding="utf-8")).get("debug_frames") or []
        print("\n==== frozen mouth_id runs (same id, rms>0.01, len>=5) ====")
        run = 1
        best = []
        for i in range(1, len(dbg)):
            a, b = dbg[i - 1], dbg[i]
            same = int(a.get("mouth_id") or 0) == int(b.get("mouth_id") or 0)
            rms = float((b.get("meta") or {}).get("rms") or 0)
            if same and rms > 0.01:
                run += 1
            else:
                if run >= 5:
                    t0 = float(dbg[i - run].get("t_ms") or 0)
                    t1 = float(dbg[i - 1].get("t_ms") or 0)
                    mid = int(dbg[i - 1].get("mouth_id") or 0)
                    best.append((run, t0, t1, mid))
                run = 1
        best.sort(reverse=True)
        for r in best[:20]:
            print(f"  run={r[0]} t={r[1]:.0f}-{r[2]:.0f} mouth_id={r[3]} dur~{(r[2]-r[1]+40):.0f}ms")

    # Compare player audio length vs mouth
    pcm_root = root / "turn_001/01_audio_stream_bridge/pcm_stream_chunks"
    if pcm_root.exists():
        n = 0
        for p in pcm_root.glob("chunk_*.pcm"):
            n += p.stat().st_size
        print(f"\npcm bytes={n} dur_s={n/2/24000:.2f}")


if __name__ == "__main__":
    import sys

    main(sys.argv[1] if len(sys.argv) > 1 else "sess_phase10_step2_subj_20260731_145030")
