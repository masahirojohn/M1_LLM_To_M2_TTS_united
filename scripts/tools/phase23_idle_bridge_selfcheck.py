#!/usr/bin/env python3
"""Offline selfcheck: idle seam burst under handshake before real alloc (Phase23)."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "live_runtime"))

import run_mic_input_obs_realtime_session_loop as sl  # noqa: E402


async def _run() -> None:
    stop = asyncio.Event()
    ai_started = asyncio.Event()
    seam_ready = asyncio.Event()
    seam_ready.set()
    turn_state: dict = {
        "pipeline_enqueue_queue_ref": asyncio.Queue(),
        "pipeline_inflight_sem": asyncio.Semaphore(6),
        "pipeline_io_ref": {},
        "m0_pipeline_ref": None,
        "pipeline_active_tasks_ref": [],
        "pipeline_next_seq": 0,
        "pipeline_playback_chunk_idx": 0,
        "audio_playback_accept_epoch": 0,
        "playback_state_file": None,
        "audio_playback_state_ref": {
            "lock": __import__("threading").Lock(),
            "pending_ms": 80.0,
        },
        "idle_silent_seam_ready": seam_ready,
        "idle_silent_enqueue_n": 0,
    }

    created: list[int] = []

    async def fake_process(**kwargs):
        created.append(int(kwargs["pipeline_seq"]))
        await asyncio.sleep(0.002)

    pending_box = {"ms": 320.0}  # above effective_target (max(200,300))

    def snap(_ts):
        return (float(pending_box["ms"]), "PLAYING", 300)

    with patch.object(sl, "_process_pipeline_chunk_task", fake_process), patch.object(
        sl, "_read_player_buffer_snapshot", snap
    ):
        idle_task = asyncio.create_task(
            sl._idle_silent_pcm_loop(
                stop_event=stop,
                ai_audio_started_event=ai_started,
                turn_state=turn_state,
                pcm_stream_chunks_dir=ROOT / "tmp",
                audio_response_pcm=ROOT / "tmp" / "a.pcm",
                mouth_streamer=SimpleNamespace(),
                mouth_streamer_json=ROOT / "tmp" / "ms.json",
                mouth_raw_json=ROOT / "tmp" / "mr.json",
                mouth_json=ROOT / "tmp" / "m.json",
                knn_script=ROOT / "tmp" / "k.py",
                gt_glob="*.json",
                step_ms=40,
                mouth_obj_ref=None,
                knn_inmemory=False,
                m0_inmemory=False,
                fast_inmemory=False,
                interval_ms=40,
                pending_target_ms=200,
            )
        )
        # Above effective target → mostly sleep; few/no injects.
        await asyncio.sleep(0.12)
        before = len(created)
        pending_box["ms"] = 80.0  # shallow at seam

        # Mirror receive_loop handshake.
        seam_ready.clear()
        ai_started.set()
        await asyncio.wait_for(seam_ready.wait(), timeout=1.0)
        after_burst = len(created)
        await asyncio.wait_for(idle_task, timeout=2.0)
        after_stop = len(created)

    burst = after_burst - before
    assert before <= 2, f"pre-seam flood: before={before}"
    assert burst == 8, f"expected fixed burst=8, got {burst}"
    assert after_stop == after_burst, "idle continued after seam stop"
    assert seam_ready.is_set(), "seam gate not released"
    print(
        "PASS idle seam burst:",
        f"before_ai={before}",
        f"burst={burst}",
        f"total={after_stop}",
    )


if __name__ == "__main__":
    asyncio.run(_run())
