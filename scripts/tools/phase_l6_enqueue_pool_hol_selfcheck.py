#!/usr/bin/env python3
"""L6 211304-type: m0_done chunks must enqueue while KNN/M0 fill default to_thread pool.

211304 t27: enqueue_done only chunk0/1, last play chunk=37 / player_local_ms=105756.625,
then m0_done to chunk_idx=111. Not L4 cond.wait (already_m0_done skipped catchup;
seq=2 entered _enqueue_one with enqueue_ms=13787 and never queued/play until turn cancel).
Cause: arrival-order enqueue shared the default executor with inflight M0/KNN.
"""
from __future__ import annotations

import asyncio
import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "live_runtime"))

import run_mic_input_obs_realtime_session_loop as sl  # noqa: E402


def _pool_size() -> int:
    return min(32, (os.cpu_count() or 4) + 4)


def _item(seq: int) -> sl._PipelineEnqueueItem:
    job = SimpleNamespace(
        playback_chunk_idx=seq,
        event_drop=False,
        is_idle_silent=False,
        step_ms=40,
        mouth_obj_ref=None,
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


async def _occupy_default_pool(hold: threading.Event, n: int) -> list[asyncio.Task]:
    n_entered = {"n": 0}
    lock = threading.Lock()

    def _block() -> None:
        with lock:
            n_entered["n"] += 1
        hold.wait(timeout=8.0)

    tasks = [
        asyncio.create_task(asyncio.to_thread(_block), name=f"l6_hold_{i}")
        for i in range(n)
    ]
    deadline = time.monotonic() + 3.0
    while n_entered["n"] < n and time.monotonic() < deadline:
        await asyncio.sleep(0.01)
    if n_entered["n"] < n:
        hold.set()
        raise RuntimeError(f"default pool occupy failed entered={n_entered['n']} want={n}")
    return tasks


async def _before_default_tothread(n_pool: int) -> int:
    """211304 Before: enqueue via default to_thread while M0-like work fills the pool."""
    hold = threading.Event()
    blockers = await _occupy_default_pool(hold, n_pool)
    done: list[int] = []

    def _work(seq: int) -> None:
        done.append(seq)

    async def _dispatch() -> None:
        for seq in (0, 1, 2):
            await asyncio.to_thread(_work, seq)

    try:
        await asyncio.wait_for(_dispatch(), timeout=0.45)
    except asyncio.TimeoutError:
        pass
    hold.set()
    await asyncio.wait(blockers, timeout=2.0)
    return len(done)


async def _after_dispatcher(n_pool: int) -> int:
    """After: production arrival-order dispatcher enqueues m0_done on dedicated pool."""
    hold = threading.Event()
    blockers = await _occupy_default_pool(hold, n_pool)
    enqueued: list[int] = []

    def _fake_enqueue(*, job, turn_state, effective_playback) -> None:
        enqueued.append(int(job.playback_chunk_idx))

    q: asyncio.Queue = asyncio.Queue()
    stop = asyncio.Event()
    turn_state: dict = {
        "m0_pipeline_ref": None,
        "pipeline_interrupt_min_seq": 0,
    }
    sl._ensure_pipeline_enqueue_order(turn_state)

    for seq in (0, 1, 2):
        await q.put(_item(seq))
    await q.put(None)

    try:
        with patch.object(sl, "_enqueue_playback_audio_sync", side_effect=_fake_enqueue):
            await asyncio.wait_for(
                sl._pipeline_enqueue_dispatcher_loop(
                    enqueue_queue=q,
                    stop_event=stop,
                    turn_state=turn_state,
                ),
                timeout=2.0,
            )
    finally:
        hold.set()
        await asyncio.wait(blockers, timeout=2.0)
    return len(enqueued)


def _source_uses_dedicated_executor() -> bool:
    src = (
        Path(__file__).resolve().parents[1]
        / "live_runtime"
        / "run_mic_input_obs_realtime_session_loop.py"
    ).read_text(encoding="utf-8")
    return (
        "_PIPELINE_ENQUEUE_EXECUTOR" in src
        and "asyncio.to_thread(\n                        _enqueue_playback_audio_sync"
        not in src
    )


async def _amain() -> int:
    n_pool = _pool_size()
    before_n = await _before_default_tothread(n_pool)
    after_n = await _after_dispatcher(n_pool)
    dedicated = _source_uses_dedicated_executor()
    print(
        f"[l6][before] default_to_thread_while_pool_full enqueued={before_n} "
        f"(211304 HOL if 0)"
    )
    print(
        f"[l6][after] dispatcher_dedicated_executor enqueued={after_n} "
        f"dedicated_src={int(dedicated)}"
    )
    if before_n != 0:
        print("[l6][WARN] before did not HOL (pool larger than occupy); still require after=3")
    if after_n != 3 or not dedicated:
        print("[l6] FAIL: m0_done chunks still cannot enqueue under pool fill")
        return 1
    print("[l6] PASS: 211304-type HOL closed (m0_done still enqueues while default pool full)")
    return 0


def main() -> int:
    return asyncio.run(_amain())


if __name__ == "__main__":
    raise SystemExit(main())
