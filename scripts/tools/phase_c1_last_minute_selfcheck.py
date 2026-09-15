#!/usr/bin/env python3
"""Phase C1: remaining-1-minute battle_control once. Fixtures only. No Live."""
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
    LAST_MINUTE_LEAD_S,
    battle_wall_clock_flag_task,
    last_minute_elapsed_s,
    new_wall_clock_expired_flag,
)
from prompt_dir_runtime_texts import (  # noqa: E402
    LAST_MINUTE_CONTROL_FILE,
    resolve_last_minute_control_text,
)
from scripts.live_runtime.battle_runtime_admin_api import (  # noqa: E402
    write_interrupt_unless_playing,
    write_last_minute_control,
    write_last_minute_prompt_file,
)

_EN_FINAL_BLOW = (
    "When victory is near, adopt a cold, inevitable tone like Thanos from "
    "Avengers, say \"I am inevitable,\" and completely crush the opponent "
    "while ignoring their excuses."
)
_EN_KEEP_TALKING = "Keep talking until you are interrupted."
_JP_ED = (
    "「今日は来てくれてありがとう」「そろそろお時間だね」などの"
    "締めトークに自然に移行してください。"
)


def _check_source_keep() -> None:
    loop = (_LIVE / "run_mic_input_obs_realtime_session_loop.py").read_text(
        encoding="utf-8"
    )
    clock = (_LIVE / "battle_wall_clock.py").read_text(encoding="utf-8")
    admin = (_LIVE / "admin_control_panel.py").read_text(encoding="utf-8")
    texts = (_LIVE / "prompt_dir_runtime_texts.py").read_text(encoding="utf-8")
    assert "resolve_last_minute_control_text(" in loop
    assert "on_last_minute=" in loop
    assert '"type": "control"' in loop
    assert "last_minute_text" in loop
    assert "[battle_control][activate]" in loop
    assert "[battle_control][file_ready]" in loop
    assert "--battle_interrupt_file" in loop
    assert "--battle_control_file" in loop
    assert "battle_interrupt_live.txt" in admin
    assert "battle_control_live.txt" in admin
    sleep_n = loop.count("asyncio.sleep(")
    assert sleep_n == 22, f"session_loop asyncio.sleep count changed: {sleep_n}"
    arm = loop.split("def _arm_wall_clock_if_needed")[1].split(
        "if bool(args.reconnect_per_turn):"
    )[0]
    assert "await asyncio.sleep" not in arm
    assert "time.sleep" not in arm
    assert "asyncio.wait_for" not in clock
    assert "threading.Thread" in clock
    assert "name=\"battle_wall_clock\"" in clock or "name='battle_wall_clock'" in clock
    assert LAST_MINUTE_LEAD_S == 60.0
    assert "LAST_MINUTE_LEAD_S = 60.0" in clock
    assert "if language" not in loop.lower()
    assert "if language" not in clock.lower()
    assert "if language" not in texts.lower()
    assert "if lang" not in texts
    assert "write_last_minute_prompt_file(" in admin
    assert "この画面は置き場だけ" in admin
    assert "asyncio.run" not in admin
    assert "連続バトル" not in admin
    print("[selfcheck][ok] W1hf thread last_minute; no session_loop sleep", flush=True)


def _check_elapsed_marks() -> None:
    assert last_minute_elapsed_s(300.0) == 240.0
    assert last_minute_elapsed_s(600.0) == 540.0
    assert last_minute_elapsed_s(2.5) is None
    assert last_minute_elapsed_s(60.0) is None
    mark = last_minute_elapsed_s(0.40, lead_s=0.12)
    assert mark is not None and abs(mark - 0.28) < 1e-9
    print("[selfcheck][ok] 5min→240s; short override skips last_minute", flush=True)


def _check_prompt_files() -> None:
    jp = _ROOT / "configs" / "prompts" / LAST_MINUTE_CONTROL_FILE
    en_battle = _ROOT / "configs" / "prompts_en_battle" / LAST_MINUTE_CONTROL_FILE
    en = _ROOT / "configs" / "prompts_en" / LAST_MINUTE_CONTROL_FILE
    en_dur = _ROOT / "configs" / "prompts_en_dur" / LAST_MINUTE_CONTROL_FILE
    battle_src = (_ROOT / "configs" / "prompts_en_battle" / "30_battle_prompt.txt").read_text(
        encoding="utf-8"
    )
    jp_src = (_ROOT / "configs" / "system_prompt_m1.txt").read_text(encoding="utf-8")
    en_text = en_battle.read_text(encoding="utf-8")
    jp_text = jp.read_text(encoding="utf-8").strip()
    assert _EN_FINAL_BLOW in battle_src
    assert _EN_KEEP_TALKING in battle_src
    assert _EN_FINAL_BLOW in en_text
    assert _EN_KEEP_TALKING in en_text
    assert "[System: Phase: Last 1 Minute]" in en_text
    assert en.read_text(encoding="utf-8") == en_text
    assert en_dur.read_text(encoding="utf-8") == en_text
    assert jp_text == _JP_ED
    assert _JP_ED in jp_src
    assert resolve_last_minute_control_text(en_battle.parent) == en_text.strip()
    assert resolve_last_minute_control_text(jp.parent) == _JP_ED
    print("[selfcheck][ok] prompt_dir last_minute_control.txt; no invented copy", flush=True)


def _check_admin_place_only(td: Path) -> None:
    td.mkdir(parents=True, exist_ok=True)
    prompt_dir = td / "prompts"
    control = td / "battle_control_live.txt"
    interrupt = td / "battle_interrupt_live.txt"
    interrupt.write_text("SENTINEL_INTERRUPT", encoding="utf-8")
    control.write_text("SENTINEL_CONTROL", encoding="utf-8")
    saved = write_last_minute_prompt_file(
        prompt_dir=prompt_dir,
        text=_EN_FINAL_BLOW,
    )
    assert Path(saved["path"]).is_file()
    assert control.read_text(encoding="utf-8") == "SENTINEL_CONTROL"
    assert interrupt.read_text(encoding="utf-8") == "SENTINEL_INTERRUPT"
    payload = write_last_minute_control(
        control_file=control,
        prompt_dir=prompt_dir,
    )
    assert payload is not None
    assert payload["type"] == "control"
    assert _EN_FINAL_BLOW in str(payload.get("text", ""))
    written = json.loads(control.read_text(encoding="utf-8"))
    assert written["type"] == "control"
    assert written["text"] == payload["text"]
    assert interrupt.read_text(encoding="utf-8") == "SENTINEL_INTERRUPT"
    print("[selfcheck][ok] admin place != control write; interrupt untouched", flush=True)


def _check_g1_untouched(td: Path) -> None:
    td.mkdir(parents=True, exist_ok=True)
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


async def _fixture_once_before_flag(td: Path) -> str:
    """Override-scale: last_minute once before flag; no second write."""
    td.mkdir(parents=True, exist_ok=True)
    control = td / "battle_control_live.txt"
    interrupt = td / "battle_interrupt_live.txt"
    prompt_dir = td / "prompt_dir"
    interrupt.write_text("SENTINEL_INTERRUPT", encoding="utf-8")
    write_last_minute_prompt_file(prompt_dir=prompt_dir, text=_EN_FINAL_BLOW)
    writes: list[float] = []
    expired = new_wall_clock_expired_flag()
    stop = asyncio.Event()
    buf = io.StringIO()

    def _on_last_minute() -> None:
        payload = write_last_minute_control(
            control_file=control,
            prompt_dir=prompt_dir,
        )
        assert payload is not None
        writes.append(time.monotonic())

    with redirect_stdout(buf):
        timer = asyncio.create_task(
            battle_wall_clock_flag_task(
                duration_s=0.40,
                expired_event=expired,
                stop_event=stop,
                on_last_minute=_on_last_minute,
                last_minute_lead_s=0.12,
            )
        )
        await asyncio.sleep(0.70)
        assert len(writes) == 1, f"expected 1 write, got {len(writes)}"
        stop.set()
        await timer

    text = buf.getvalue()
    assert "[battle_wall_clock][armed]" in text
    assert "last_minute_s=" in text and "last_minute_s=skip" not in text
    assert "[battle_wall_clock][last_minute]" in text
    assert "once=1" in text
    assert "[battle_wall_clock][flag]" in text
    assert text.index("[battle_wall_clock][last_minute]") < text.index(
        "[battle_wall_clock][flag]"
    )
    assert text.count("[battle_wall_clock][last_minute]") == 1
    assert len(writes) == 1
    payload = json.loads(control.read_text(encoding="utf-8"))
    assert payload["type"] == "control"
    assert payload["text"] == _EN_FINAL_BLOW
    assert interrupt.read_text(encoding="utf-8") == "SENTINEL_INTERRUPT"
    print(
        "[selfcheck][ok] last_minute once before flag; activate payload written",
        flush=True,
    )
    return text


def main() -> int:
    _check_source_keep()
    _check_elapsed_marks()
    _check_prompt_files()
    with tempfile.TemporaryDirectory() as raw:
        td = Path(raw)
        _check_admin_place_only(td / "place")
        _check_g1_untouched(td / "g1")
        fixture_log = asyncio.run(_fixture_once_before_flag(td / "fx"))
    out = _ROOT / "logs" / "_c1_last_minute_selfcheck.log"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(fixture_log, encoding="utf-8")
    print(f"[selfcheck][ok] fixture_log={out}", flush=True)
    print("[selfcheck][ok] phase_c1 fixtures", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
