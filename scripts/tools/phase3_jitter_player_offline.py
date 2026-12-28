#!/usr/bin/env python3
"""Phase 3 offline checks for data-amount jitter / start_fallback / underrun.

Does not use Live API. Drives dev_audio_chunk_player_persistent via stdin JSON.
"""
from __future__ import annotations

import argparse
import array
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path


RESPONSE_PREFIX = "__AUDIO_PLAYER_RESPONSE__ "


def _write_pcm_chunk(path: Path, *, sr: int, ms: int, amp: int = 800) -> None:
    n = int(sr * ms / 1000)
    # Simple low-amplitude square-ish PCM so device has non-zero samples.
    samples = array.array("h", [amp if (i // 48) % 2 == 0 else -amp for i in range(n)])
    path.write_bytes(samples.tobytes())


def _read_until_ready(proc: subprocess.Popen, log_lines: list[str]) -> None:
    assert proc.stdout is not None
    while True:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("player closed before READY")
        line = line.rstrip()
        log_lines.append(line)
        print(line, flush=True)
        if "[audio_chunk_player_persistent][READY]" in line:
            return


def _play_chunk(
    proc: subprocess.Popen,
    pcm: Path,
    *,
    chunk_id: int,
    log_lines: list[str],
) -> dict:
    assert proc.stdin is not None and proc.stdout is not None
    req = {
        "cmd": "play",
        "pcm": str(pcm),
        "sr": 24000,
        "chunk_ms": 40,
        "start_chunk": 0,
        "single_chunk": True,
    }
    proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
    proc.stdin.flush()

    while True:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("player stdout closed")
        line = line.rstrip()
        log_lines.append(line)
        print(line, flush=True)
        if line.startswith(RESPONSE_PREFIX):
            return json.loads(line[len(RESPONSE_PREFIX) :])


def _quit(proc: subprocess.Popen) -> None:
    assert proc.stdin is not None
    try:
        proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
        proc.stdin.flush()
    except Exception:
        pass
    try:
        proc.wait(timeout=5)
    except Exception:
        proc.kill()


def _start_player(
    *,
    py: str,
    script: Path,
    device: str | None,
    initial_buffer_ms: int,
    start_fallback_ms: int,
    rebuffer_target_ms: int,
    log_lines: list[str],
    min_start_pcm_ms: int = 20,
) -> subprocess.Popen:
    cmd = [
        py,
        str(script),
        "--sr",
        "24000",
        "--chunk_ms",
        "40",
        "--initial_buffer_ms",
        str(int(initial_buffer_ms)),
        "--start_fallback_ms",
        str(int(start_fallback_ms)),
        "--rebuffer_target_ms",
        str(int(rebuffer_target_ms)),
        "--min_start_pcm_ms",
        str(int(min_start_pcm_ms)),
    ]
    if device is not None:
        cmd.extend(["--device", str(device)])

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    _read_until_ready(proc, log_lines)
    return proc


def test_initial_buffer_ready(
    *,
    py: str,
    script: Path,
    device: str | None,
    tmp: Path,
) -> None:
    print("\n=== TEST A: initial_buffer_ready (data-amount) ===", flush=True)
    log_lines: list[str] = []
    proc = _start_player(
        py=py,
        script=script,
        device=device,
        initial_buffer_ms=300,
        start_fallback_ms=5000,
        rebuffer_target_ms=240,
        log_lines=log_lines,
    )
    try:
        pcm = tmp / "chunk40.pcm"
        _write_pcm_chunk(pcm, sr=24000, ms=40)
        started = False
        for i in range(20):
            res = _play_chunk(proc, pcm, chunk_id=i, log_lines=log_lines)
            if any("PLAYOUT_START" in ln and "initial_buffer_ready" in ln for ln in log_lines):
                started = True
                pending_ms = float(res.get("pending_ms") or 0.0)
                print(
                    f"[testA][OK] PLAYOUT_START reason=initial_buffer_ready "
                    f"after_chunks={i + 1} pending_ms={pending_ms}",
                    flush=True,
                )
                break
        if not started:
            raise AssertionError("PLAYOUT_START initial_buffer_ready not observed")
        if not any("start_fallback_ms=5000" in ln for ln in log_lines):
            raise AssertionError("start_fallback_ms not logged distinctly")
        if not any("initial_buffer_ms=300" in ln for ln in log_lines):
            raise AssertionError("initial_buffer_ms not logged")
    finally:
        _quit(proc)


def test_start_fallback(
    *,
    py: str,
    script: Path,
    device: str | None,
    tmp: Path,
) -> None:
    print("\n=== TEST B: start_fallback force start ===", flush=True)
    log_lines: list[str] = []
    proc = _start_player(
        py=py,
        script=script,
        device=device,
        initial_buffer_ms=800,
        start_fallback_ms=400,
        rebuffer_target_ms=240,
        log_lines=log_lines,
    )
    try:
        pcm = tmp / "chunk80.pcm"
        _write_pcm_chunk(pcm, sr=24000, ms=80)
        # Only ~80ms queued; below 800ms target → fallback should fire.
        _play_chunk(proc, pcm, chunk_id=0, log_lines=log_lines)
        deadline = time.monotonic() + 2.5
        while time.monotonic() < deadline:
            # Probe get_status to keep reading stdout for callback logs.
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(json.dumps({"cmd": "get_status"}) + "\n")
            proc.stdin.flush()
            while True:
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError("player closed")
                line = line.rstrip()
                log_lines.append(line)
                print(line, flush=True)
                if line.startswith(RESPONSE_PREFIX):
                    break
            if any("PLAYOUT_START" in ln and "start_fallback" in ln for ln in log_lines):
                print("[testB][OK] PLAYOUT_START reason=start_fallback", flush=True)
                return
            time.sleep(0.05)
        raise AssertionError("PLAYOUT_START start_fallback not observed")
    finally:
        _quit(proc)


def test_continuous_no_underrun(
    *,
    py: str,
    script: Path,
    device: str | None,
    tmp: Path,
    duration_s: float,
) -> None:
    print("\n=== TEST C: continuous playback underrun ===", flush=True)
    log_lines: list[str] = []
    proc = _start_player(
        py=py,
        script=script,
        device=device,
        initial_buffer_ms=300,
        start_fallback_ms=1000,
        rebuffer_target_ms=240,
        log_lines=log_lines,
    )
    try:
        pcm = tmp / "chunk40c.pcm"
        _write_pcm_chunk(pcm, sr=24000, ms=40)
        t0 = time.monotonic()
        i = 0
        # Feed slightly faster than realtime to keep buffer healthy.
        while time.monotonic() - t0 < duration_s:
            _play_chunk(proc, pcm, chunk_id=i, log_lines=log_lines)
            i += 1
            time.sleep(0.030)
        # Drain remaining playback briefly.
        time.sleep(0.5)
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(json.dumps({"cmd": "get_status"}) + "\n")
        proc.stdin.flush()
        res = None
        while True:
            line = proc.stdout.readline()
            if not line:
                break
            line = line.rstrip()
            log_lines.append(line)
            print(line, flush=True)
            if line.startswith(RESPONSE_PREFIX):
                res = json.loads(line[len(RESPONSE_PREFIX) :])
                break

        underrun_logs = [
            ln
            for ln in log_lines
            if "[UNDERRUN]" in ln or "reason=active_playback_depleted" in ln
        ]
        count = int((res or {}).get("active_playback_underrun_count") or 0)
        print(
            f"[testC] chunks={i} active_playback_underrun_count={count} "
            f"underrun_log_lines={len(underrun_logs)}",
            flush=True,
        )
        if count != 0 or underrun_logs:
            raise AssertionError(
                f"underrun detected count={count} logs={underrun_logs[:5]}"
            )
        print("[testC][OK] continuous playback underrun=0", flush=True)
    finally:
        _quit(proc)


def test_tiny_pcm_no_false_fallback(
    *,
    py: str,
    script: Path,
    device: str | None,
    tmp: Path,
) -> None:
    """Hotfix: samples=1 must not arm start_fallback; real PCM → initial_buffer_ready."""
    print("\n=== TEST D: tiny PCM must not false-trigger start_fallback ===", flush=True)
    log_lines: list[str] = []
    proc = _start_player(
        py=py,
        script=script,
        device=device,
        initial_buffer_ms=300,
        start_fallback_ms=400,
        rebuffer_target_ms=240,
        min_start_pcm_ms=20,
        log_lines=log_lines,
    )
    try:
        tiny = tmp / "tiny1.pcm"
        # 1 sample @ 24kHz ≈ 0.042ms (production failure mode).
        tiny.write_bytes((1).to_bytes(2, byteorder="little", signed=True))
        res = _play_chunk(proc, tiny, chunk_id=0, log_lines=log_lines)
        if not res.get("dropped_tiny_pcm"):
            raise AssertionError("expected dropped_tiny_pcm for samples=1")
        if not any("TINY_PCM_DROP" in ln for ln in log_lines):
            raise AssertionError("TINY_PCM_DROP log missing")

        # Wait past start_fallback_ms; must remain BUFFERING (no false PLAYOUT_START).
        deadline = time.monotonic() + 0.9
        while time.monotonic() < deadline:
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(json.dumps({"cmd": "get_status"}) + "\n")
            proc.stdin.flush()
            while True:
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError("player closed")
                line = line.rstrip()
                log_lines.append(line)
                print(line, flush=True)
                if line.startswith(RESPONSE_PREFIX):
                    body = json.loads(line[len(RESPONSE_PREFIX) :])
                    if body.get("state") != "BUFFERING":
                        raise AssertionError(
                            f"expected BUFFERING after tiny wait, got {body.get('state')}"
                        )
                    break
            time.sleep(0.05)

        if any("PLAYOUT_START" in ln for ln in log_lines):
            raise AssertionError("false PLAYOUT_START after tiny PCM")

        pcm = tmp / "chunk40d.pcm"
        _write_pcm_chunk(pcm, sr=24000, ms=40)
        started = False
        for i in range(20):
            _play_chunk(proc, pcm, chunk_id=i + 1, log_lines=log_lines)
            if any(
                "PLAYOUT_START" in ln and "initial_buffer_ready" in ln
                for ln in log_lines
            ):
                started = True
                break
        if not started:
            raise AssertionError("expected initial_buffer_ready after real PCM")
        if any("reason=start_fallback" in ln for ln in log_lines):
            raise AssertionError("start_fallback must not appear in tiny→real path")
        print("[testD][OK] tiny dropped; PLAYOUT_START initial_buffer_ready", flush=True)
    finally:
        _quit(proc)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--m1_repo_root",
        default=str(Path(__file__).resolve().parents[2]),
    )
    ap.add_argument("--device", default=None, help="Output device id/name (optional).")
    ap.add_argument("--duration_s", type=float, default=3.0)
    args = ap.parse_args()

    root = Path(args.m1_repo_root).resolve()
    script = root / "scripts" / "live_runtime" / "dev_audio_chunk_player_persistent.py"
    py = sys.executable

    with tempfile.TemporaryDirectory(prefix="phase3_jitter_") as td:
        tmp = Path(td)
        test_initial_buffer_ready(py=py, script=script, device=args.device, tmp=tmp)
        test_start_fallback(py=py, script=script, device=args.device, tmp=tmp)
        test_continuous_no_underrun(
            py=py,
            script=script,
            device=args.device,
            tmp=tmp,
            duration_s=float(args.duration_s),
        )
        test_tiny_pcm_no_false_fallback(
            py=py, script=script, device=args.device, tmp=tmp
        )

    print("\n[phase3_jitter_player_offline][PASS]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
