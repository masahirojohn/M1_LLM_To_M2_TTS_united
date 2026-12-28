from pathlib import Path

# Extract M0 pipeline helpers from stash step1 (lines 1121-1712) into a clean UTF-8 block
src = Path(r"C:\dev\M1_LLM_To_M2_TTS_united\_phase2_stash_extract\step1.py")
text = src.read_text(encoding="utf-8", errors="replace")
lines = text.splitlines(True)

# Find start/end by markers
start = None
end = None
for i, line in enumerate(lines):
    if line.startswith("_M0_PIPELINE_HANG_TIMEOUT_MS"):
        start = i
    if start is not None and line.startswith("def _watch_stream_mouth_and_render_m0"):
        end = i
        break
assert start is not None and end is not None, (start, end)
block = "".join(lines[start:end])
out = Path(r"C:\dev\M1_LLM_To_M2_TTS_united\_phase2_stash_extract\m0_pipeline_helpers.py")
out.write_text(block, encoding="utf-8")
print(f"extracted lines {start+1}-{end} -> {out} ({len(block)} chars)")

# Also extract playback state helpers used by enqueue timeline
need = []
for name in [
    "def _make_audio_playback_state_ref",
    "def _snapshot_audio_playback_state",
    "def _persist_audio_playback_state_file",
    "def _update_audio_playback_state_ref",
    "def _refresh_audio_playback_state_ref",
]:
    for i, line in enumerate(lines):
        if line.startswith(name):
            # find next top-level def
            j = i + 1
            while j < len(lines) and not (lines[j].startswith("def ") or lines[j].startswith("async def ") or lines[j].startswith("class ")):
                j += 1
            # include until next def at column 0
            k = i + 1
            while k < len(lines):
                if lines[k].startswith("def ") or lines[k].startswith("async def ") or lines[k].startswith("class "):
                    break
                k += 1
            need.append("".join(lines[i:k]))
            break
out2 = Path(r"C:\dev\M1_LLM_To_M2_TTS_united\_phase2_stash_extract\playback_state_helpers.py")
out2.write_text("\n".join(need), encoding="utf-8")
print(f"playback helpers -> {out2} ({out2.stat().st_size} bytes)")
