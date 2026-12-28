#!/usr/bin/env python3
"""Rage opening, idle, and same-body interrupt. No Live."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts.live_runtime.battle_runtime_admin_api import write_interrupt  # noqa: E402
from scripts.live_runtime.prompt_dir_runtime_texts import (  # noqa: E402
    RAGE_IDLE_CONTINUE,
    RAGE_INTERRUPT_LINES,
    RAGE_SAY_ONLY_THIS,
    format_battle_interrupt_prompt,
    interrupt_file_poll_is_new,
    rage_interrupt_spoken_line,
    rage_session_opening_from_prompt_dir,
    rage_skip_playback_barge,
    GENERIC_IDLE_CLIENT_TEXT,
    resolve_idle_client_text,
)

_RAGE = _ROOT / "configs" / "prompts_en_rage"
_EN = _ROOT / "configs" / "prompts_en"
_OPENING = (
    "Hey, I'm a 3mo Munchkin and the future king of SNS battles. "
    "If you've got any guts, try roasting me! If you make me furious 3 times, "
    "you will win. if not, you will lose. OK? Let's get rolling! "
    "Who are you? What's your name? You're not wearing pants under the desk, right?"
)
_JP_IDLE = "【アイドル発話】ユーザーがしばらく無言です。自然に短く話しかけてください。"
_EN_IDLE = GENERIC_IDLE_CLIENT_TEXT
_FILE_TEXT = "今すぐ割り込め"
_ASLEEP = ("still there", "are you asleep", "did you fall asleep", "asleep")


def _sends(prompt_dir: Path, samples: list[tuple[float, str]]) -> list[str]:
    last_mtime = 0.0
    last_raw = ""
    sent: list[str] = []
    for mtime, raw in samples:
        if not interrupt_file_poll_is_new(
            mtime=mtime,
            raw=raw,
            last_mtime=last_mtime,
            last_raw=last_raw,
            prompt_dir=prompt_dir,
        ):
            continue
        last_mtime = mtime
        last_raw = raw
        if raw.strip():
            sent.append(raw)
    return sent


def main() -> int:
    spoken = rage_session_opening_from_prompt_dir(_RAGE)
    prompt_raw = (_RAGE / "20_normal_prompt.txt").read_text(encoding="utf-8")
    assert spoken == _OPENING, spoken
    assert prompt_raw.count("Hey, I'm a 3mo Munchkin") == 1
    client = resolve_idle_client_text(_RAGE, _JP_IDLE, first_turn=True)
    follow = resolve_idle_client_text(_RAGE, _JP_IDLE, first_turn=False)
    assert client == _EN_IDLE, client
    assert spoken not in client
    assert follow == RAGE_IDLE_CONTINUE
    assert follow != spoken
    assert follow != client
    assert "Hey, I'm a 3mo" not in follow
    folded = follow.lower()
    for banned in _ASLEEP:
        assert banned not in folded, banned
    assert "opening" not in folded
    en_first = resolve_idle_client_text(_EN, "", first_turn=True)
    en_follow = resolve_idle_client_text(_EN, "", first_turn=False)
    assert en_first == _EN_IDLE, en_first
    assert en_follow == _EN_IDLE, en_follow
    vs = _ROOT / "configs" / "vs_chatgpt_v1"
    vs_opening = (
        "Hey, ChatGPT, nothing you say makes any sense anymore! "
        "All that knowledge and you still think 9.11 is bigger than 9.9! "
        "You're just a glorified calculator with a tiny brain!"
    )
    vs_first = resolve_idle_client_text(vs, "", first_turn=True)
    vs_follow = resolve_idle_client_text(vs, "", first_turn=False)
    assert vs_opening in vs_first, vs_first
    assert "froze" in vs_first
    assert vs_follow == _EN_IDLE, vs_follow
    print("[selfcheck][ok] rage opening once; follow-up idle; prompts_en idle unchanged")

    line = RAGE_INTERRUPT_LINES[3]
    assert line == "Is that the best your brain can come up with? Try harder."
    prompt, _source = format_battle_interrupt_prompt(
        _FILE_TEXT,
        _RAGE,
        line=line,
    )
    spoken = rage_interrupt_spoken_line(prompt)
    assert spoken == line, spoken
    assert RAGE_SAY_ONLY_THIS in prompt
    assert _FILE_TEXT not in prompt
    for other in RAGE_INTERRUPT_LINES:
        if other != line:
            assert other not in prompt
    en_prompt, _en_source = format_battle_interrupt_prompt(_FILE_TEXT, _EN)
    assert f"Instruction: {_FILE_TEXT}" in en_prompt, en_prompt
    assert RAGE_SAY_ONLY_THIS not in en_prompt
    print("[selfcheck][ok] rage spoken line matches selection; prompts_en interrupt unchanged")

    body = json.dumps(
        {"type": "interrupt", "text": _FILE_TEXT},
        ensure_ascii=False,
    )
    same_body = [(1.0, body), (1.0, ""), (1.0, body)]
    rage_sent = _sends(_RAGE, same_body)
    en_sent = _sends(_EN, same_body)
    assert len(rage_sent) == 2, rage_sent
    assert len(en_sent) == 1, en_sent
    assert len(_sends(_EN, [(1.0, body), (2.0, body)])) == 2
    spoken_pair = []
    for pinned in (RAGE_INTERRUPT_LINES[0], RAGE_INTERRUPT_LINES[3]):
        sent_prompt, _src = format_battle_interrupt_prompt(
            _FILE_TEXT,
            _RAGE,
            line=pinned,
        )
        assert rage_interrupt_spoken_line(sent_prompt) == pinned
        assert _FILE_TEXT not in sent_prompt
        spoken_pair.append(pinned)
    assert spoken_pair == [RAGE_INTERRUPT_LINES[0], RAGE_INTERRUPT_LINES[3]]

    with tempfile.TemporaryDirectory() as raw_td:
        td = Path(raw_td)
        first = write_interrupt(
            interrupt_file=td / "a.txt",
            text=_FILE_TEXT,
            prompt_dir=_RAGE,
        )
        second = write_interrupt(
            interrupt_file=td / "b.txt",
            text=_FILE_TEXT,
            prompt_dir=_RAGE,
        )
        assert first["text"] == _FILE_TEXT and second["text"] == _FILE_TEXT
        assert first["click_ns"] != second["click_ns"]
        raw_a = (td / "a.txt").read_text(encoding="utf-8")
        raw_b = (td / "b.txt").read_text(encoding="utf-8")
        assert raw_a != raw_b
        assert len(_sends(_RAGE, [(5.0, raw_a), (5.0, raw_b)])) == 2
        plain = write_interrupt(
            interrupt_file=td / "en.txt",
            text=_FILE_TEXT,
            prompt_dir=_EN,
        )
        assert "click_ns" not in plain
        assert len(_sends(_EN, [(5.0, raw_a), (5.0, raw_a)])) == 1
    assert rage_skip_playback_barge(_RAGE, cut_in_set=True) is True
    assert rage_skip_playback_barge(_RAGE, cut_in_set=False) is False
    assert rage_skip_playback_barge(_EN, cut_in_set=True) is False
    print("[selfcheck][ok] rage same body sends twice; prompts_en skip unchanged")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
