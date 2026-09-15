#!/usr/bin/env python3
"""Phase W1: wall-clock 5/10 + flag/tail. Fixtures only. No Live."""
from __future__ import annotations

import asyncio
import io
import json
import sys
import tempfile
import time
from contextlib import redirect_stdout
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_LIVE = _ROOT / "scripts" / "live_runtime"
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_LIVE) not in sys.path:
    sys.path.insert(0, str(_LIVE))

from battle_wall_clock import (  # noqa: E402
    ALLOWED_WALL_CLOCK_MINUTES,
    LAST_MINUTE_LEAD_S,
    battle_wall_clock_flag_task,
    last_minute_elapsed_s,
    new_wall_clock_expired_flag,
    parse_battle_wall_clock_file,
    resolve_battle_wall_clock_s,
    should_stop_new_turn,
    wall_clock_minutes_or_raise,
    write_battle_wall_clock_file,
)
from scripts.live_runtime.battle_runtime_admin_api import (  # noqa: E402
    write_battle_wall_clock,
    write_interrupt_unless_playing,
)


def _check_admin_ui() -> None:
    admin = (_LIVE / "admin_control_panel.py").read_text(encoding="utf-8")
    assert 'options=["5分", "10分"]' in admin
    assert "write_battle_wall_clock(" in admin
    assert "3分" in admin and "カスタムは出さない" in admin
    assert 'options=["3分"' not in admin
    assert "カスタム尺" not in admin
    assert 'st.button("バトル開始"' not in admin
    assert "連続バトル" not in admin
    assert "st.number_input" not in admin
    assert "asyncio.run" not in admin
    assert "write_interrupt_unless_playing(" in admin
    assert 'st.button("今すぐ割り込め"' in admin
    assert "audio_route_profile" in admin
    assert "_maybe_user_voice_talkover_cut_in" not in admin
    assert "last_minute_control.txt" in admin
    assert "write_last_minute_prompt_file(" in admin
    assert "この画面は置き場だけ" in admin
    print("[selfcheck][ok] admin 5/10 only; no 3/custom/start/Live", flush=True)


def _check_session_loop_keep() -> None:
    loop = (_LIVE / "run_mic_input_obs_realtime_session_loop.py").read_text(
        encoding="utf-8"
    )
    assert "asyncio.create_task(" in loop
    assert "battle_wall_clock_flag_task(" in loop
    assert "[battle_wall_clock][stop_new_turn]" in loop
    assert "--battle_wall_clock_min" in loop
    assert "--battle_wall_clock_override_s" in loop
    assert "choices=(5, 10)" in loop
    assert "def _maybe_user_voice_talkover_cut_in" in loop
    assert "battle_talkover_cut_in_on_interrupt" in loop
    assert "bind_audio_route_or_refuse" in loop
    assert "--audio_route_profile" in loop
    assert "generation_complete = 入力終了マーカーのみ。" in loop
    assert "no_clear_queue" in loop
    assert 'path="turn_begin"' in loop
    assert 'path="first_audio_wait"' in loop
    assert "wall_clock_abort_event" in loop
    assert "new_wall_clock_expired_flag" in loop
    assert "[mic_send][WALL_CLOCK_STOP]" in loop
    assert "[battle_wall_clock][tail_wait]" in loop
    assert "on_last_minute=" in loop
    assert "resolve_last_minute_control_text(" in loop
    assert '"type": "control"' in loop
    assert "last_minute_text" in loop
    sleep_n = loop.count("asyncio.sleep(")
    assert sleep_n == 22, f"session_loop asyncio.sleep count changed: {sleep_n}"
    assert "await asyncio.sleep" not in loop.split("def _arm_wall_clock_if_needed")[1].split(
        "if bool(args.reconnect_per_turn):"
    )[0]
    clock_src = (_LIVE / "battle_wall_clock.py").read_text(encoding="utf-8")
    assert "asyncio.wait_for" not in clock_src
    assert "threading.Thread" in clock_src
    assert "stop_thread.wait(" in clock_src
    assert "[battle_wall_clock][last_minute]" in clock_src
    assert "LAST_MINUTE_LEAD_S = 60.0" in clock_src
    print(
        "[selfcheck][ok] session_loop flag/task wired; sleep count=22; G1/Q1/talkover keep",
        flush=True,
    )


def _check_resolve() -> None:
    assert ALLOWED_WALL_CLOCK_MINUTES == frozenset({5, 10})
    assert resolve_battle_wall_clock_s(cli_minutes=5) == (300.0, "cli_min")
    assert resolve_battle_wall_clock_s(cli_minutes=10) == (600.0, "cli_min")
    assert resolve_battle_wall_clock_s(file_minutes=5) == (300.0, "file_min")
    s, src = resolve_battle_wall_clock_s(cli_minutes=10, override_s=2.5)
    assert (s, src) == (2.5, "override_s")
    assert resolve_battle_wall_clock_s() == (None, "off")
    assert LAST_MINUTE_LEAD_S == 60.0
    assert last_minute_elapsed_s(300.0) == 240.0
    assert last_minute_elapsed_s(600.0) == 540.0
    assert last_minute_elapsed_s(2.5) is None
    try:
        wall_clock_minutes_or_raise(3)
        raise AssertionError("3 minutes must be rejected")
    except ValueError:
        pass
    try:
        resolve_battle_wall_clock_s(cli_minutes=3)
        raise AssertionError("cli 3 must be rejected")
    except ValueError:
        pass
    print("[selfcheck][ok] resolve 5/10; override_s; reject 3", flush=True)


def _check_file_roundtrip(td: Path) -> None:
    path = td / "battle_wall_clock_live.txt"
    payload = write_battle_wall_clock(wall_clock_file=path, minutes=5)
    assert payload["minutes"] == 5
    assert parse_battle_wall_clock_file(path) == 5
    write_battle_wall_clock_file(path=path, minutes=10)
    assert parse_battle_wall_clock_file(path) == 10
    path.write_text('{"minutes": 3}', encoding="utf-8")
    assert parse_battle_wall_clock_file(path) is None
    path.write_text("custom", encoding="utf-8")
    assert parse_battle_wall_clock_file(path) is None
    try:
        write_battle_wall_clock(wall_clock_file=path, minutes=3)
        raise AssertionError("write 3 must fail")
    except ValueError:
        pass
    print("[selfcheck][ok] file 5/10; 3/custom ignored", flush=True)


def _check_g1_untouched(td: Path) -> None:
    playing = td / "playback_state.json"
    playing.write_text(
        json.dumps({"ok": True, "state": "PLAYING", "played_samples": 1}),
        encoding="utf-8",
    )
    interrupt = td / "battle_interrupt_live.txt"
    interrupt.write_text("SENTINEL_UNCHANGED", encoding="utf-8")
    result = write_interrupt_unless_playing(
        interrupt_file=interrupt,
        playback_state_file=playing,
        text="今すぐ割り込め",
        priority="battle",
        expire_sec=60.0,
    )
    assert result["discarded"] is True
    assert interrupt.read_text(encoding="utf-8") == "SENTINEL_UNCHANGED"
    print("[selfcheck][ok] G1 PLAYING discard still holds", flush=True)


async def _fixture_flag_then_tail() -> str:
    """Short override: flag during current line, then existing tail, no new turn."""
    expired = new_wall_clock_expired_flag()
    stop = asyncio.Event()
    buf = io.StringIO()
    started: list[int] = []
    finished: list[int] = []
    clear_queue_calls = 0

    async def fake_current_line_then_tail(i: int) -> None:
        started.append(i)
        print(f"[fixture][turn_begin] i={i}", flush=True)
        await asyncio.sleep(0.25)
        print(f"[fixture][line_playing] i={i}", flush=True)
        while not expired.is_set():
            await asyncio.sleep(0.02)
        print(
            "[fixture][tail_wait]",
            f"i={i}",
            "reason=existing_tail_after_flag",
            "cut_mid_line=0",
            "clear_queue=0",
            flush=True,
        )
        await asyncio.sleep(0.08)
        finished.append(i)
        print(f"[fixture][turn_end] i={i} tail_done=1", flush=True)

    with redirect_stdout(buf):
        timer = asyncio.create_task(
            battle_wall_clock_flag_task(
                duration_s=0.20,
                expired_event=expired,
                stop_event=stop,
            )
        )
        for i in range(8):
            if should_stop_new_turn(expired):
                print(
                    "[battle_wall_clock][stop_new_turn]",
                    f"i={i}",
                    "path=fixture",
                    "source=override_s",
                    flush=True,
                )
                break
            await fake_current_line_then_tail(i)
        stop.set()
        await timer

    text = buf.getvalue()
    assert "[battle_wall_clock][armed]" in text
    assert "[battle_wall_clock][flag]" in text
    assert "expired=1" in text
    assert "[battle_wall_clock][stop_new_turn]" in text
    assert "[fixture][tail_wait]" in text
    assert "cut_mid_line=0" in text
    assert "clear_queue=0" in text
    assert started == [0]
    assert finished == [0]
    assert clear_queue_calls == 0
    print("[selfcheck][ok] flag then tail; no mid-cut; no new turn", flush=True)
    return text


async def _fixture_flag_while_blocked() -> str:
    """Flag must fire at deadline while the event loop is sync-blocked mid-turn."""
    expired = new_wall_clock_expired_flag()
    stop = asyncio.Event()
    buf = io.StringIO()
    started: list[int] = []
    finished: list[int] = []
    clear_queue_calls = 0

    async def blocked_mid_turn(i: int) -> None:
        started.append(i)
        print(f"[fixture][turn_begin] i={i} blocked=1", flush=True)
        t0 = time.monotonic()
        while time.monotonic() - t0 < 0.55:
            time.sleep(0.05)
        print("[fixture][block_released]", flush=True)
        if should_stop_new_turn(expired):
            print(
                "[fixture][tail_wait]",
                f"i={i}",
                "reason=existing_tail_after_flag",
                "cut_mid_line=0",
                "clear_queue=0",
                flush=True,
            )
            await asyncio.sleep(0.05)
            print(
                "[battle_wall_clock][stop_new_turn]",
                f"i={i}",
                "path=blocked_mid_turn",
                "source=override_s",
                flush=True,
            )
        finished.append(i)
        print(f"[fixture][turn_end] i={i} tail_done=1", flush=True)

    with redirect_stdout(buf):
        timer = asyncio.create_task(
            battle_wall_clock_flag_task(
                duration_s=0.15,
                expired_event=expired,
                stop_event=stop,
            )
        )
        await asyncio.sleep(0)
        for i in range(8):
            if should_stop_new_turn(expired):
                print(
                    "[battle_wall_clock][stop_new_turn]",
                    f"i={i}",
                    "path=fixture_blocked",
                    "source=override_s",
                    flush=True,
                )
                break
            await blocked_mid_turn(i)
        stop.set()
        await timer

    text = buf.getvalue()
    assert "[battle_wall_clock][armed]" in text
    assert "[battle_wall_clock][flag]" in text
    assert "expired=1" in text
    assert text.index("[battle_wall_clock][flag]") < text.index(
        "[fixture][block_released]"
    )
    assert "[battle_wall_clock][stop_new_turn]" in text
    assert "[fixture][tail_wait]" in text
    assert "cut_mid_line=0" in text
    assert "clear_queue=0" in text
    assert started == [0]
    assert finished == [0]
    assert clear_queue_calls == 0
    print(
        "[selfcheck][ok] flag during blocked mid-turn; then stop_new_turn/tail",
        flush=True,
    )
    return text


def main() -> int:
    _check_admin_ui()
    _check_session_loop_keep()
    _check_resolve()
    with tempfile.TemporaryDirectory() as raw:
        td = Path(raw)
        _check_file_roundtrip(td)
        _check_g1_untouched(td)
    fixture_log = asyncio.run(_fixture_flag_then_tail())
    blocked_log = asyncio.run(_fixture_flag_while_blocked())
    out = _ROOT / "logs" / "_w1_wall_clock_selfcheck.log"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        fixture_log + "\n--- blocked ---\n" + blocked_log,
        encoding="utf-8",
    )
    print(f"[selfcheck][ok] fixture_log={out}", flush=True)
    print("[selfcheck][ok] phase_w1hf fixtures", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
