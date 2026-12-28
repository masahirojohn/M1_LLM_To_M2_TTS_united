#!/usr/bin/env python3
"""Activity-path hold: idle-first control is sent once later. No Live."""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_LIVE = _ROOT / "scripts" / "live_runtime"
if str(_LIVE) not in sys.path:
    sys.path.insert(0, str(_LIVE))

from battle_control_activity import next_activity_path_outbound  # noqa: E402


def _step(
    held: str,
    *,
    idle: bool,
    control: str = "",
    interrupt: str = "",
    immediate: bool = False,
    clear: bool = False,
) -> tuple[str, str, str]:
    if clear:
        held = ""
    return next_activity_path_outbound(
        idle_utterance_fired=idle,
        interrupt_text=interrupt,
        control_text=control,
        held_control=held,
        interrupt_already_immediate=immediate,
    )


def _control_sends(trace: list[tuple[str, str, str]]) -> list[str]:
    return [text for kind, text, _held in trace if kind == "control"]


def main() -> None:
    text = "Ask about the silence."
    last_minute = "Say the match is almost over."

    # Idle already sent, then a later path that can send: exactly one.
    held = ""
    trace: list[tuple[str, str, str]] = []
    kind, sent, held = _step(held, idle=True, control=text)
    trace.append((kind, sent, held))
    kind, sent, held = _step(held, idle=True)
    trace.append((kind, sent, held))
    kind, sent, held = _step(held, idle=False)
    trace.append((kind, sent, held))
    kind, sent, held = _step(held, idle=False)
    trace.append((kind, sent, held))
    kind, sent, held = _step(held, idle=False)
    trace.append((kind, sent, held))
    assert trace[0][0] == "none" and trace[0][2] == text
    assert trace[1][0] == "none" and trace[1][2] == text
    assert _control_sends(trace) == [text]
    assert trace[-1][2] == ""

    # Same text activated again from the file is a new one-shot.
    kind, sent, held = _step(held, idle=False, control=text)
    assert kind == "control" and sent == text and held == ""
    kind, sent, held = _step(held, idle=False)
    assert kind == "none" and sent == "" and held == ""

    # Idle has not sent yet: send on this path (turn=38). No later repeat.
    kind, sent, held = _step("", idle=False, control=text)
    assert kind == "control" and sent == text and held == ""
    kind, sent, held = _step(held, idle=False)
    assert kind == "none"

    # Interrupt on the same turn wins. That control is not queued.
    kind, sent, held = _step("", idle=False, control=text, interrupt="Cut in.")
    assert kind == "interrupt" and sent == "Cut in." and held == ""
    kind, sent, held = _step(held, idle=False)
    assert kind == "none"

    # Idle plus interrupt: do not send control, and do not hold it.
    kind, sent, held = _step("", idle=True, control=text, interrupt="Cut in.")
    assert kind == "none" and held == ""

    # Held control waits through an interrupt turn, then sends once.
    kind, sent, held = _step("", idle=True, control=text)
    assert kind == "none" and held == text
    kind, sent, held = _step(held, idle=False, interrupt="Cut in.")
    assert kind == "interrupt" and held == text
    kind, sent, held = _step(held, idle=False)
    assert kind == "control" and sent == text and held == ""
    kind, sent, held = _step(held, idle=False)
    assert kind == "none"

    # Immediate interrupt still does not also send control.
    kind, sent, held = _step(
        "",
        idle=False,
        control=text,
        interrupt="Cut in.",
        immediate=True,
    )
    assert kind == "interrupt_already_immediate" and held == ""

    # Last-minute text uses the same control slot: idle hold, then one send.
    kind, sent, held = _step("", idle=True, control=last_minute)
    assert kind == "none" and held == last_minute
    kind, sent, held = _step(held, idle=False)
    assert kind == "control" and sent == last_minute and held == ""

    # Clear drops an unsent hold.
    kind, sent, held = _step("", idle=True, control=text)
    assert held == text
    kind, sent, held = _step(held, idle=False, clear=True)
    assert kind == "none" and held == ""

    loop = (
        _LIVE / "run_mic_input_obs_realtime_session_loop.py"
    ).read_text(encoding="utf-8")
    start = loop.index("[battle_control][activity_path_hold]")
    end = loop.index(
        "# debug only: legacy response_trigger",
        start,
    )
    block = loop[start:end]
    assert "await session.send_realtime_input(text=control_prompt)" in block
    assert "[battle_control][activity_path_sent]" in block
    assert "clear_queue" not in block
    assert "_clear_audio_player_queue" not in block
    assert "_apply_user_interrupt_clear" not in block
    assert "resolve_last_minute_control_text(" in loop
    assert 'battle_control_lines.append(\n                        {"type": "control", "text": last_minute_text},' in loop or (
        '{"type": "control", "text": last_minute_text}' in loop
    )

    print(
        "[selfcheck][ok] idle-first control sends once later; "
        "no clear_queue on that path",
        flush=True,
    )


if __name__ == "__main__":
    main()
