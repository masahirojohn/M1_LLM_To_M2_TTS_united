from pathlib import Path

p = Path(r"C:\dev\M1_LLM_To_M2_TTS_united\scripts\live_runtime\run_mic_input_obs_realtime_session_loop.py")
text = p.read_text(encoding="utf-8")

old = """    try:
        with audio_response_pcm.open(\"ab\") as audio_f:
            # Keep legacy file handle only for non-pipeline path.
            if bool(pipeline_sync):
                pipeline_io_ref[\"audio_f\"] = audio_f

            while not stop_event.is_set():"""

new = """    audio_f_legacy = None
    try:
        audio_f_legacy = audio_response_pcm.open(\"ab\")
        if bool(pipeline_sync):
            pipeline_io_ref[\"audio_f\"] = audio_f_legacy

        while not stop_event.is_set():"""

if old not in text:
    raise SystemExit("open block not found")
text = text.replace(old, new, 1)

# The body still has one extra indent level from former `with` block.
# Dedent one level for the former-with body until the matching finally.
# Safer approach: leave extra indent (invalid). Need to dedent.

lines = text.splitlines(True)
# Find the while line we just wrote and dedent until finally at try level.
start = None
for i, line in enumerate(lines):
    if line.startswith("        while not stop_event.is_set():") and i > 0 and "audio_f_legacy" in "".join(lines[max(0,i-10):i]):
        start = i
        break
if start is None:
    raise SystemExit("while start not found")

# Dedent lines that currently have at least 12 spaces (former with body used 12+)
# until we hit `    finally:` at column 4.
end = None
for j in range(start, len(lines)):
    if lines[j].startswith("    finally:"):
        end = j
        break
if end is None:
    raise SystemExit("finally not found")

for k in range(start, end):
    if lines[k].startswith("            "):  # 12 spaces
        lines[k] = lines[k][4:]
    elif lines[k].startswith("\n") or lines[k].strip() == "":
        pass

text = "".join(lines)

text = text.replace(
    "audio_f.write(audio)\n                            audio_f.flush()",
    "audio_f_legacy.write(audio)\n                            audio_f_legacy.flush()",
    1,
)

old_finally = """            turn_state.pop(\"pipeline_enqueue_order\", None)
            turn_state.pop(\"pipeline_enqueue_queue_ref\", None)
            turn_state.pop(\"mouth_frames_async_event\", None)



def _start_virtualcam("""

new_finally = """            turn_state.pop(\"pipeline_enqueue_order\", None)
            turn_state.pop(\"pipeline_enqueue_queue_ref\", None)
            turn_state.pop(\"mouth_frames_async_event\", None)

        try:
            af = pipeline_io_ref.get(\"audio_f\")
            if af is not None:
                af.close()
                pipeline_io_ref[\"audio_f\"] = None
        except Exception:
            pass
        try:
            if audio_f_legacy is not None and pipeline_io_ref.get(\"audio_f\") is not audio_f_legacy:
                audio_f_legacy.close()
        except Exception:
            pass


def _start_virtualcam("""

if old_finally not in text:
    raise SystemExit("finally tail not found")
text = text.replace(old_finally, new_finally, 1)

p.write_text(text, encoding="utf-8")
print("OK")
