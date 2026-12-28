#!/usr/bin/env python3
"""Query zoom MME indexes by name and print the current session command.

Does not start the session. Does not write indexes to a file.
"""
from __future__ import annotations

import sys
from pathlib import Path

_LIVE = Path(__file__).resolve().parent
if str(_LIVE) not in sys.path:
    sys.path.insert(0, str(_LIVE))

from audio_device_name_query import (  # noqa: E402
    AudioRouteResolveError,
    resolve_audio_route_profile,
)

# Current operator command. Only $cableIn / $micIn values are substituted.
_COMMAND_TEMPLATE = r"""$ts = Get-Date -Format "yyyyMMdd_HHmmss"
$session_id = "sess_discord_5min_en_subj_$ts"
$log = "C:\dev\M1_LLM_To_M2_TTS_united\logs\$session_id.log"
$py = "C:\dev\M1_LLM_To_M2_TTS_united\.venv\Scripts\python.exe"
$cableIn = {cable_in}
$micIn = {mic_in}
Set-Location C:\dev\M1_LLM_To_M2_TTS_gemini_live_1
& $py `
  C:\dev\M1_LLM_To_M2_TTS_gemini_live_1\scripts\live_runtime\run_mic_input_obs_realtime_session_loop.py `
  --session_id $session_id `
  --model gemini-live-1 `
  --m1_repo_root C:\dev\M1_LLM_To_M2_TTS_united `
  --m3_repo_root C:\dev\M3_Live_API_1_english `
  --m0_repo_root C:\dev\M0_session_renderer_final_1_english `
  --m35_repo_root C:\dev\M3.5_final `
  --prompt_dir C:\dev\M1_LLM_To_M2_TTS_united\configs\prompts_en_rage2 `
  --bg_video C:\dev\M3.5_final\in\with1_1.mp4 `
  --pose_json C:\dev\M0_session_renderer_final_1_english\timelines\pose\pose_timeline_final_with1_4.json `
  --turns 4 `
  --battle_wall_clock_min 5 `
  --battle_wall_clock_override_s 180 `
  --gap_s 1.0 `
  --idle_utterance_s 1 `
  --turn_first_audio_timeout_s 60.0 `
  --mic_send_max_s 25.0 `
  --mic_input_device $micIn `
  --audio_device $cableIn `
  --inline_emo_tag_mode `
  --output_audio_transcription `
  --stream_mouth_gt_glob data/knn_db/en_10files.phoneme_gt.f1f2.json `
  --stream_mouth_m0_chunk_len_ms 120 `
  --audio_player_initial_buffer_ms 300 `
  --audio_player_rebuffer_target_ms 240 `
  --mic_vad_end_enabled `
  --mic_vad_rms_threshold 0.010 `
  --mic_vad_end_rms_threshold 0.020 `
  --mic_vad_min_voice_ms 240 `
  --mic_vad_silence_ms 350 `
  --mic_vad_min_listen_ms 800 `
  --battle_talkover_cut_in_on_interrupt `
  --battle_interrupt_file_immediate_send `
  --battle_interrupt_file C:\dev\M1_LLM_To_M2_TTS_united\in\battle_interrupt_live.txt `
  --battle_interrupt_file_poll_s 0.05 `
  --battle_control_file C:\dev\M1_LLM_To_M2_TTS_united\in\battle_control_live.txt `
  --battle_control_file_poll_s 0.05 `
  --event_runtime_file C:\dev\M1_LLM_To_M2_TTS_united\in\event_runtime_live.txt `
  --event_runtime_file_poll_s 0.05 `
  --event_catalog_json C:\dev\M1_LLM_To_M2_TTS_united\in\event_catalog.json `
  --bg_override_file C:\dev\M1_LLM_To_M2_TTS_united\in\bg_override_live.txt `
  --no-fast_inmemory `
  --m0_worker_n 2 `
  --clean `
  --clean_fg `
  *>&1 | Tee-Object -FilePath $log
Write-Host "SESSION=$session_id LOG=$log CABLE_IN=$cableIn MIC_IN=$micIn WALL=5min MODEL=gemini-live-1"
"""


def main() -> int:
    try:
        resolved = resolve_audio_route_profile("zoom")
    except AudioRouteResolveError as exc:
        print(exc.format_refuse(), flush=True)
        return 2

    cable_in = int(resolved.output.index)
    mic_in = int(resolved.input.index)
    print(
        f"CABLE_IN={cable_in} NAME={resolved.output.name}",
        flush=True,
    )
    print(
        f"MIC_IN={mic_in} NAME={resolved.input.name}",
        flush=True,
    )
    print(flush=True)
    print(
        _COMMAND_TEMPLATE.format(cable_in=cable_in, mic_in=mic_in),
        end="",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
