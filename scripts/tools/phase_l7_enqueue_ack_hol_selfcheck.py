#!/usr/bin/env python3
"""L7 221248-type: m0_done chunks must enqueue while player ACK readline hangs.

221248 t38: last enqueue_done/play chunk_idx=26 / player_local_ms=170785.125,
then m0_done to chunk_idx=133. seq=27 entered _enqueue_one (enqueue_ms=12027.2,
order_wait_ms=0.1, png_verified) with no enqueue_done until turn teardown.
Not L4 cond.wait (catchup=0 / already_m0_done). Not default to_thread pool
(L6 dedicated executor already on). Cause: 1-thread enqueue executor blocked
in _send_audio_chunk stdout.readline ACK wait.
"""
from __future__ import annotations

import asyncio
import inspect
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys_path_live = ROOT / "scripts" / "live_runtime"

import sys

sys.path.insert(0, str(sys_path_live))

import run_mic_input_obs_realtime_session_loop as sl  # noqa: E402
import run_mic_input_obs_realtime_step1 as step1  # noqa: E402


def _item(seq: int, pcm_dir: Path) -> sl._PipelineEnqueueItem:
    job = SimpleNamespace(
        playback_chunk_idx=seq,
        event_drop=False,
        is_idle_silent=False,
        step_ms=40,
        mouth_obj_ref=None,
        pcm_stream_chunks_dir=pcm_dir,
    )
    now = time.perf_counter()
    return sl._PipelineEnqueueItem(
        pipeline_seq=seq,
        job=job,
        effective_playback=b"\x00\x01" * 480,
        enqueue_blocked=False,
        enqueue_timeline_end_ms=0,
        emitted=1,
        knn_ms=1.0,
        m0_ms=1.0,
        m0_chunks=1,
        hang_used=False,
        png_verified=True,
        frames_n=1,
        m0_last_cid=0,
        m0_last_global=0,
        t_pipeline0=now,
        stage_knn_done_ms=1.0,
        stage_m0_done_ms=1.0,
        t_enqueued=now,
    )


class _FakeStdin:
    def write(self, data: str) -> int:
        return len(data)

    def flush(self) -> None:
        return None


class _HungStdout:
    def __init__(self, hang: threading.Event) -> None:
        self._hang = hang

    def readline(self) -> str:
        self._hang.wait(timeout=8.0)
        return ""


def _turn_state(pcm_dir: Path, hang: threading.Event) -> dict:
    proc = SimpleNamespace(stdin=_FakeStdin(), stdout=_HungStdout(hang))
    return {
        "m0_pipeline_ref": None,
        "pipeline_interrupt_min_seq": 0,
        "audio_player_proc": proc,
        "ai_audio_output_device": "23",
        "audio_playback_state_ref": step1._make_audio_playback_state_ref(),
    }


async def _run_dispatcher(pcm_dir: Path, hang: threading.Event) -> None:
    q: asyncio.Queue = asyncio.Queue()
    stop = asyncio.Event()
    turn_state = _turn_state(pcm_dir, hang)
    order = sl._ensure_pipeline_enqueue_order(turn_state)
    order["expected_seq"] = 26
    order["expected_push_seq"] = 26
    for seq in (26, 27, 28):
        await q.put(_item(seq, pcm_dir))
    await q.put(None)
    await sl._pipeline_enqueue_dispatcher_loop(
        enqueue_queue=q,
        stop_event=stop,
        turn_state=turn_state,
    )


async def _before_ack_readline_hol() -> int:
    """221248 Before: send waits stdout.readline; 27+ cannot enqueue."""
    hang = threading.Event()
    done: list[int] = []
    acks_left = {"n": 1}

    def _old_send(
        *,
        audio_player_proc,
        pcm,
        chunk_id,
        audio_device,
        single_chunk=False,
        audio_playback_state_ref=None,
    ) -> None:
        print(f"[realtime_step1] queued audio chunk idx={chunk_id}", flush=True)
        if acks_left["n"] > 0:
            acks_left["n"] -= 1
            return
        hang.wait(timeout=8.0)

    with tempfile.TemporaryDirectory() as td:
        pcm_dir = Path(td)
        with patch.object(sl, "_send_audio_chunk", side_effect=_old_send):
            real = sl._enqueue_playback_audio_sync

            def _wrap(*, job, turn_state, effective_playback) -> None:
                real(
                    job=job,
                    turn_state=turn_state,
                    effective_playback=effective_playback,
                )
                done.append(int(job.playback_chunk_idx))

            with patch.object(sl, "_enqueue_playback_audio_sync", side_effect=_wrap):
                try:
                    await asyncio.wait_for(
                        _run_dispatcher(pcm_dir, hang),
                        timeout=0.7,
                    )
                except asyncio.TimeoutError:
                    pass
    hang.set()
    return len(done)


async def _after_write_only_send() -> int:
    """After: production send writes stdin only; hung stdout must not HOL 27+."""
    hang = threading.Event()
    done: list[int] = []
    with tempfile.TemporaryDirectory() as td:
        pcm_dir = Path(td)
        real = sl._enqueue_playback_audio_sync

        def _wrap(*, job, turn_state, effective_playback) -> None:
            real(
                job=job,
                turn_state=turn_state,
                effective_playback=effective_playback,
            )
            done.append(int(job.playback_chunk_idx))

        with patch.object(sl, "_enqueue_playback_audio_sync", side_effect=_wrap):
            try:
                await asyncio.wait_for(
                    _run_dispatcher(pcm_dir, hang),
                    timeout=2.0,
                )
            except asyncio.TimeoutError:
                pass
    hang.set()
    return len(done)


def _source_ok() -> tuple[bool, str]:
    step_src = inspect.getsource(step1._send_audio_chunk)
    loop_src = (
        Path(__file__).resolve().parents[1]
        / "live_runtime"
        / "run_mic_input_obs_realtime_session_loop.py"
    ).read_text(encoding="utf-8")
    step_file = (
        Path(__file__).resolve().parents[1]
        / "live_runtime"
        / "run_mic_input_obs_realtime_step1.py"
    ).read_text(encoding="utf-8")
    send_no_readline = "stdout.readline" not in step_src
    pump = "_audio_player_stdout_pump" in step_file
    executor_one = (
        "_PIPELINE_ENQUEUE_EXECUTOR = ThreadPoolExecutor(\n    max_workers=1,"
        in loop_src
    )
    already = "already_m0_done" in loop_src
    if send_no_readline and pump and executor_one and already:
        return True, "ok"
    return (
        False,
        f"send_no_readline={int(send_no_readline)} pump={int(pump)} "
        f"executor_one={int(executor_one)} already_m0_done={int(already)}",
    )


async def _amain() -> int:
    before_n = await _before_ack_readline_hol()
    after_n = await _after_write_only_send()
    src_ok, src_detail = _source_ok()
    print(
        f"[l7][before] ack_readline_hol enqueued={before_n} "
        f"(221248 HOL if 1: chunk26 ACK then 27+ stuck)"
    )
    print(
        f"[l7][after] write_only_send_hung_stdout enqueued={after_n} "
        f"src={src_detail}"
    )
    if before_n != 1:
        print("[l7][WARN] before did not HOL at chunk26; still require after=3")
    if after_n != 3 or not src_ok:
        print("[l7] FAIL: m0_done chunk27-class still cannot enqueue under ACK hang")
        return 1
    print(
        "[l7] PASS: 221248-type HOL closed "
        "(m0_done 27+ enqueues while player ACK readline would hang; executor=1)"
    )
    return 0


def main() -> int:
    return asyncio.run(_amain())


if __name__ == "__main__":
    raise SystemExit(main())
