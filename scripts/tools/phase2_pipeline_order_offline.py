#!/usr/bin/env python3
"""Offline Phase2 ordering exercise (no Live API).

Simulates 図A:
- chunks start in parallel
- within chunk: knn → m0 → enqueue_ready
- dispatcher enqueues strictly by chunk_idx / pipeline_seq

Writes a synthetic log and runs verify_pipeline_logs.
"""
from __future__ import annotations

import asyncio
import io
import sys
import time
from dataclasses import dataclass
from pathlib import Path

_TOOLS = Path(__file__).resolve().parent
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))

import verify_pipeline_logs  # noqa: E402


@dataclass
class _Item:
    pipeline_seq: int
    chunk_idx: int
    knn_ms: float
    m0_ms: float
    t0: float
    stage_knn: float
    stage_m0: float


async def _chunk_task(
    *,
    pipeline_seq: int,
    chunk_idx: int,
    knn_delay: float,
    m0_delay: float,
    push_gate: asyncio.Lock,
    expected_push: list[int],
    enqueue_q: asyncio.Queue,
    log: list[str],
) -> None:
    t0 = time.perf_counter()
    log.append(
        f"[sync][pipeline_chunk][start] pipeline_seq={pipeline_seq} chunk_idx={chunk_idx}"
    )

    # Ordered KNN push gate (same idea as pipeline push turn).
    while True:
        async with push_gate:
            if expected_push[0] == pipeline_seq:
                await asyncio.sleep(knn_delay)
                knn_ms = (time.perf_counter() - t0) * 1000.0
                log.append(
                    f"[sync][pipeline_chunk][knn_done] chunk_idx={chunk_idx} "
                    f"emitted=1 knn_ms={knn_ms:.1f} frames_n=1"
                )
                expected_push[0] = pipeline_seq + 1
                stage_knn = (time.perf_counter() - t0) * 1000.0
                break
        await asyncio.sleep(0.001)

    await asyncio.sleep(m0_delay)
    m0_ms = (time.perf_counter() - t0) * 1000.0 - knn_ms
    stage_m0 = (time.perf_counter() - t0) * 1000.0
    log.append(
        f"[sync][pipeline_chunk][m0_done] chunk_idx={chunk_idx} "
        f"m0_ms={m0_ms:.1f} m0_chunks=1 png_verified=True"
    )

    await enqueue_q.put(
        _Item(
            pipeline_seq=pipeline_seq,
            chunk_idx=chunk_idx,
            knn_ms=knn_ms,
            m0_ms=m0_ms,
            t0=t0,
            stage_knn=stage_knn,
            stage_m0=stage_m0,
        )
    )


async def _dispatcher(
    *,
    enqueue_q: asyncio.Queue,
    n: int,
    log: list[str],
) -> None:
    expected = 0
    done = 0
    pending: dict[int, _Item] = {}
    while done < n:
        item = await enqueue_q.get()
        pending[item.pipeline_seq] = item
        while expected in pending:
            it = pending.pop(expected)
            enqueue_ms = 0.5
            total_ms = (time.perf_counter() - it.t0) * 1000.0
            queue_wait_ms = max(0.0, total_ms - it.knn_ms - it.m0_ms - enqueue_ms)
            log.append(
                f"[sync][pipeline_chunk] pipeline_seq={it.pipeline_seq} "
                f"chunk_idx={it.chunk_idx} emitted=1 "
                f"knn_ms={it.knn_ms:.1f} m0_ms={it.m0_ms:.1f} m0_chunks=1 "
                f"enqueue_ms={enqueue_ms:.1f} queue_wait_ms={queue_wait_ms:.1f} "
                f"total_ms={total_ms:.1f} "
                f"stage_knn_done_ms={it.stage_knn:.1f} "
                f"stage_m0_done_ms={it.stage_m0:.1f} "
                f"hang_used=False png_verified=True"
            )
            expected += 1
            done += 1


async def _run() -> Path:
    # Deliberately make later chunks finish M0 sooner to prove enqueue order.
    # seq0: slow M0; seq1: fast M0; seq2: medium
    specs = [
        (0, 0, 0.01, 0.08),
        (1, 1, 0.01, 0.01),
        (2, 2, 0.01, 0.03),
        (3, 3, 0.01, 0.02),
    ]
    log: list[str] = ["[sync][pipeline][ENABLED] m0_hang_timeout_ms=3000 fast_inmemory=False"]
    push_gate = asyncio.Lock()
    expected_push = [0]
    enqueue_q: asyncio.Queue = asyncio.Queue()

    disp = asyncio.create_task(_dispatcher(enqueue_q=enqueue_q, n=len(specs), log=log))
    tasks = [
        asyncio.create_task(
            _chunk_task(
                pipeline_seq=seq,
                chunk_idx=cid,
                knn_delay=knn_d,
                m0_delay=m0_d,
                push_gate=push_gate,
                expected_push=expected_push,
                enqueue_q=enqueue_q,
                log=log,
            )
        )
        for seq, cid, knn_d, m0_d in specs
    ]
    await asyncio.gather(*tasks)
    await disp

    out = Path("logs") / "phase2_offline_pipeline_order.log"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(log) + "\n", encoding="utf-8")
    return out


def main() -> int:
    out = asyncio.run(_run())
    print(f"wrote {out}")
    # Also demonstrate a FAIL case is detectable: inject AUDIO_BEFORE_M0 into a copy.
    rc = verify_pipeline_logs._check(out)
    if rc != 0:
        print("offline ordering exercise FAILED verifier")
        return rc

    # Negative control: verifier must fail on AUDIO_BEFORE_M0
    bad = out.with_name("phase2_offline_pipeline_order_bad.log")
    bad.write_text(
        out.read_text(encoding="utf-8")
        + "[sync][pipeline_chunk][AUDIO_BEFORE_M0] chunk_idx=1\n",
        encoding="utf-8",
    )
    old_stdout = sys.stdout
    sys.stdout = io.StringIO()
    bad_rc = verify_pipeline_logs._check(bad)
    sys.stdout = old_stdout
    if bad_rc == 0:
        print("negative control failed: AUDIO_BEFORE_M0 should FAIL")
        return 1
    print("negative control OK (AUDIO_BEFORE_M0 → FAIL)")
    print("OFFLINE_ORDERING: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
