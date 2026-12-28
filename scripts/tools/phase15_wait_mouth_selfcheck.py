#!/usr/bin/env python3
"""Phase 15 offline: wait_mouth clear-before-wait race selfcheck."""
from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "live_runtime"))

from run_mic_input_obs_realtime_step1 import _mouth_obj_covers_until_ms  # noqa: E402


async def _legacy_clear_before_wait(ev: asyncio.Event, timeout_s: float = 0.05) -> float:
    t0 = time.perf_counter()
    ev.clear()
    try:
        await asyncio.wait_for(ev.wait(), timeout=timeout_s)
    except asyncio.TimeoutError:
        pass
    return (time.perf_counter() - t0) * 1000.0


async def _phase15_wait(
    *,
    ev: asyncio.Event,
    mouth_ref: dict,
    need_ms: int,
    step_ms: int = 40,
    timeout_s: float = 0.05,
) -> float:
    t0 = time.perf_counter()
    deadline = time.perf_counter() + timeout_s
    while True:
        if _mouth_obj_covers_until_ms(mouth_ref, need_ms, step_ms):
            return (time.perf_counter() - t0) * 1000.0
        remaining = deadline - time.perf_counter()
        if remaining <= 0:
            return (time.perf_counter() - t0) * 1000.0
        if ev.is_set():
            ev.clear()
            continue
        try:
            await asyncio.wait_for(ev.wait(), timeout=remaining)
        except asyncio.TimeoutError:
            return (time.perf_counter() - t0) * 1000.0
        if ev.is_set():
            ev.clear()


async def main() -> int:
    # Case: mouth already ready + event already set (classic clear-before-wait burn).
    mouth = {"obj": {"frames": [{"t_ms": i * 40} for i in range(0, 6)]}}
    need = 200  # 160+40 gate with last=200? last frame t=200 for range(0,6)->0..200
    # frames t=0,40,80,120,160,200 → last=200; 200+40>=240? need 200 → 200+40>=200 yes
    need = 200
    assert _mouth_obj_covers_until_ms(mouth, need, 40)

    ev = asyncio.Event()
    ev.set()
    legacy_ms = await _legacy_clear_before_wait(ev, timeout_s=0.05)
    ev2 = asyncio.Event()
    ev2.set()
    new_ms = await _phase15_wait(ev=ev2, mouth_ref=mouth, need_ms=need, timeout_s=0.05)

    print(f"legacy_clear_before_wait_ms={legacy_ms:.1f}")
    print(f"phase15_precheck_ms={new_ms:.1f}")
    if legacy_ms < 40.0:
        print("FAIL expected legacy to burn ~50ms when signal already pending")
        return 1
    if new_ms > 5.0:
        print("FAIL expected phase15 path to return immediately when mouth ready")
        return 1
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
