#!/usr/bin/env python3
import json
import re
from pathlib import Path

root = Path("out/obs_realtime_session_loop/sess_phase11_subj_20260731_133246")
for turn in sorted(root.glob("turn_*")):
    streamer = turn / "01_audio_stream_bridge/stream_mouth/mouth_streamer.json"
    mouth = turn / "01_audio_stream_bridge/stream_mouth/mouth.json"
    if streamer.exists():
        st = json.loads(streamer.read_text(encoding="utf-8"))
        dbg = st.get("debug_frames") or []
        n = len(dbg)
        nz = sum(1 for d in dbg if int(d.get("mouth_id") or 0) != 0)
        vad1 = sum(1 for d in dbg if int((d.get("meta") or {}).get("vad_active") or 0) == 1)
        rms_hi = sum(1 for d in dbg if float((d.get("meta") or {}).get("rms") or 0) > 0.01)
        tmax = max((float(d.get("t_ms") or 0) for d in dbg), default=0)
        chg = sum(
            1
            for a, b in zip(dbg, dbg[1:])
            if int(a.get("mouth_id") or 0) != int(b.get("mouth_id") or 0)
        )
        print(
            f"{turn.name}: frames={n} tmax_ms={tmax:.0f} nz={nz} ({100*nz/n if n else 0:.0f}%) "
            f"vad1={vad1} rms>0.01={rms_hi} changes={chg} "
            f"causal={(st.get('meta') or {}).get('formant_causal_emit')}"
        )
    elif mouth.exists():
        frames = json.loads(mouth.read_text(encoding="utf-8")).get("frames") or []
        nz = sum(1 for f in frames if int(f.get("mouth_id") or 0) != 0)
        print(f"{turn.name}: mouth.json frames={len(frames)} nz={nz}")
    else:
        print(f"{turn.name}: NO mouth")

# phase11 log markers
t = Path("logs/sess_phase11_subj_20260731_133246.log").read_text(encoding="utf-8", errors="replace")
print("\nphase11 log marker counts:")
for pat in [
    "pipeline_chunk",
    "AUDIO_BEFORE",
    "ENQUEUE_BLOCKED",
    "REBUFFERING",
    "clear_queue",
    "turn_ready",
    "fast_inmemory",
    "pool n=",
    "hang_used=True",
    "SSOT_WAIT",
    "mic_vad",
    "ActivityStart",
    "activity_start",
]:
    print(f"  {pat}: {t.count(pat)}")
print("session_id lines:")
for i, l in enumerate(t.splitlines()[:80]):
    if "session_id" in l or "pipeline" in l or "ENABLED" in l or "pool" in l:
        print(i + 1, l[:220])

# REB with nearby player_local
t2 = Path("logs/sess_phase10_step2_subj_20260731_134138.log").read_text(encoding="utf-8", errors="replace")
lines = t2.splitlines()
print("\nlong REB + nearby player_local_ms:")
for i, l in enumerate(lines):
    if "[REBUFFERING]" in l and "audio_chunk_player" in l:
        local = None
        for j in range(i, min(i + 8, len(lines))):
            m = re.search(r"player_local_ms\": ([0-9.]+)|player_local_ms=([0-9.]+)", lines[j])
            if m:
                local = m.group(1) or m.group(2)
                break
        print(f"  line {i+1}: local_ms={local} | {l[l.find('[REBUFFERING]'):l.find('[REBUFFERING]')+80]}")
