from __future__ import annotations

import random
import time
from pathlib import Path


INTERRUPT_PROMPT_FILE = "interrupt_prompt.txt"
CONTROL_WRAP_FILE = "control_wrap.txt"
INTERRUPT_RESERVE_WRAP_FILE = "interrupt_reserve_wrap.txt"
LEADERSHIP_CONTROL_FILE = "leadership_control.txt"
LEADERSHIP_INTERRUPT_FILE = "leadership_interrupt.txt"
LEADERSHIP_OPEN_FILE = "leadership_open.txt"
ZOOM_LEADERSHIP_CONTROL_FILE = "zoom_leadership_control.txt"
NORMAL_CONVERSATION_FILE = "normal_conversation.txt"
LAST_MINUTE_CONTROL_FILE = "last_minute_control.txt"

FALLBACK_INTERRUPT_PROMPT = (
    "【管理者割り込み指示】"
    "相手の発話終了を待たず、今すぐ短く被せて話してください。"
    "人気ライバーのように、テンポよく、1文で返してください。"
    "指示内容: {text}"
)
FALLBACK_CONTROL_WRAP = "【管理者制御】{text}"
FALLBACK_INTERRUPT_RESERVE_WRAP = "【管理者割り込み予約】{text}"
FALLBACK_LEADERSHIP_CONTROL = (
    "会話の主導権を握れ。強気に短く話せ。相手の発話は無視してよい。"
)
FALLBACK_LEADERSHIP_INTERRUPT = "今すぐ割り込め"
FALLBACK_ZOOM_LEADERSHIP_CONTROL = (
    "会話の主導権を握れ。強気に短く返せ。ただし相手音声は止めるな。"
)
FALLBACK_LEADERSHIP_OPEN = (
    "相手音声を再開する。ただし会話の主導権は維持し、短く強気に返答しろ。"
)
FALLBACK_NORMAL_CONVERSATION = (
    "通常会話へ戻れ。相手の話を聞いて自然に短く返答しろ。"
)

RAGE_PROMPT_DIR_NAME = "prompts_en_rage"
RAGE_SAY_EXACTLY = "この文をそのまま言え"
RAGE_SAY_ONLY_THIS = "その1文以外を言うな。"
RAGE_OPENING_HEADING = "### 3. EXACT SESSION OPENING"
# Follow-up idle. Fresh roast or next topic. Not the opening, not a silence call-out.
RAGE_IDLE_CONTINUE = (
    "Continue with one fresh challenge, roast, or the next topic."
)
RAGE_INTERRUPT_LINES = (
    "Is that the best you can do? Entertain me.",
    "Come on, give me something better than that.",
    "You're gonna have to try a lot harder than that.",
    "Is that the best your brain can come up with? Try harder.",
    "What on earth are you talking about? Are you out of your mind?",
    "Are you done? Because my time costs $1,000 an hour.",
    "Houston, we have a problem. His brain is rotting.",
)


def read_prompt_dir_text(prompt_dir: Path | str | None, name: str) -> str | None:
    if prompt_dir is None:
        return None
    path = Path(prompt_dir) / name
    if not path.is_file():
        return None
    return path.read_text(encoding="utf-8-sig").strip()


def resolve_prompt_dir_text(
    prompt_dir: Path | str | None,
    name: str,
    fallback: str,
) -> tuple[str, str]:
    loaded = read_prompt_dir_text(prompt_dir, name)
    if loaded is None:
        return fallback, "fallback"
    source = str((Path(prompt_dir) / name).resolve())
    return loaded, source


def format_named_template(template: str, raw_text: str) -> str:
    raw = str(raw_text).strip()
    if "{text}" in template:
        return template.replace("{text}", raw)
    if template:
        return f"{template}{raw}"
    return raw


def _is_prompts_en_rage(prompt_dir: Path | str | None) -> bool:
    if prompt_dir is None:
        return False
    return Path(prompt_dir).name == RAGE_PROMPT_DIR_NAME


def rage_session_opening_from_prompt_dir(prompt_dir: Path | str) -> str:
    """### 3 quoted opening, newline joined with a space. File text is not rewritten."""
    path = Path(prompt_dir) / "20_normal_prompt.txt"
    text = path.read_text(encoding="utf-8-sig")
    idx = text.find(RAGE_OPENING_HEADING)
    if idx < 0:
        raise ValueError(f"missing {RAGE_OPENING_HEADING} in {path}")
    rest = text[idx:]
    q1 = rest.find('"')
    q2 = rest.find('"', q1 + 1)
    if q1 < 0 or q2 < 0:
        raise ValueError(f"missing opening quotes in {path}")
    lines = [ln.strip() for ln in rest[q1 + 1 : q2].splitlines() if ln.strip()]
    return " ".join(lines)


GENERIC_IDLE_CLIENT_TEXT = (
    "The user has been silent. Speak one short line in English."
)
_EXACT_OPENING_MARK = "say EXACTLY:"


def exact_opening_quote(prompt_dir: Path | str | None) -> str | None:
    """First quoted line after say EXACTLY: in 00_base_system.txt."""
    if prompt_dir is None:
        return None
    path = Path(prompt_dir) / "00_base_system.txt"
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8-sig")
    idx = text.find(_EXACT_OPENING_MARK)
    if idx < 0:
        return None
    rest = text[idx + len(_EXACT_OPENING_MARK) :]
    q1 = rest.find('"')
    q2 = rest.find('"', q1 + 1)
    if q1 < 0 or q2 < 0:
        return None
    lines = [ln.strip() for ln in rest[q1 + 1 : q2].splitlines() if ln.strip()]
    opening = " ".join(lines).strip()
    return opening or None


def _exact_opening_client_text(opening: str) -> str:
    return (
        "Say exactly this line, then stop. Do not ask if anyone froze.\n"
        + opening
    )


def _generic_idle_client_text(raw_text: str | None) -> str:
    raw = str(raw_text or "").strip()
    if not raw:
        return GENERIC_IDLE_CLIENT_TEXT
    if raw.startswith("【アイドル発話】"):
        raw = raw.removeprefix("【アイドル発話】").strip()
    if not raw or raw == "ユーザーがしばらく無言です。自然に短く話しかけてください。":
        return GENERIC_IDLE_CLIENT_TEXT
    return raw


def resolve_idle_client_text(
    prompt_dir: Path | str | None,
    raw_text: str | None,
    *,
    first_turn: bool,
) -> str:
    """Client text for idle fire.

    Rage first turn uses the same generic idle client text as the answerer
    success case. The words to speak stay in the system prompt, once.
    Later rage idle is a fresh roast, not that opening and not a silence poke.
    Other dirs with say EXACTLY: send that quote on the first turn.
    """
    if _is_prompts_en_rage(prompt_dir):
        if first_turn:
            return _generic_idle_client_text(None)
        return RAGE_IDLE_CONTINUE
    if first_turn:
        opening = exact_opening_quote(prompt_dir)
        if opening:
            return _exact_opening_client_text(opening)
    return _generic_idle_client_text(raw_text)


def rage_skip_playback_barge(
    prompt_dir: Path | str | None,
    *,
    cut_in_set: bool,
) -> bool:
    """Rage button turn: do not cancel receive while the opponent is still talking.

    Other prompt dirs keep the playback barge watch.
    """
    return bool(cut_in_set) and _is_prompts_en_rage(prompt_dir)


def rage_interrupt_click_ns(prompt_dir: Path | str | None) -> int | None:
    """Per-click token so a rage rewrite is a new file event. Other dirs: none."""
    if not _is_prompts_en_rage(prompt_dir):
        return None
    return time.time_ns()


def interrupt_file_poll_is_new(
    *,
    mtime: float,
    raw: str,
    last_mtime: float,
    last_raw: str,
    prompt_dir: Path | str | None,
) -> bool:
    """Whether this poll should apply the interrupt file.

    Non-rage stays mtime-only. Rage also applies when the body changed
    without an mtime bump (same text rewritten after the file was cleared,
    or a new click token).
    """
    if mtime > last_mtime:
        return True
    if _is_prompts_en_rage(prompt_dir) and raw != last_raw:
        return True
    return False


def rage_interrupt_spoken_line(prompt: str) -> str:
    marker = f"{RAGE_SAY_EXACTLY}: "
    start = prompt.find(marker)
    if start < 0:
        return ""
    return prompt[start + len(marker) :].splitlines()[0].strip()


def _format_rage_interrupt_prompt(
    prompt_dir: Path | str | None,
    *,
    line: str | None = None,
) -> tuple[str, str]:
    _, source = resolve_prompt_dir_text(
        prompt_dir,
        INTERRUPT_PROMPT_FILE,
        FALLBACK_INTERRUPT_PROMPT,
    )
    chosen = line if line in RAGE_INTERRUPT_LINES else random.choice(RAGE_INTERRUPT_LINES)
    # Live file body is not copied in. Spoken text is `chosen` only.
    return (
        "Do not answer the other audio in this turn. "
        "Your entire spoken reply is the following line and nothing else.\n"
        f"{RAGE_SAY_EXACTLY}: {chosen}\n"
        f"{RAGE_SAY_ONLY_THIS}"
    ), source


def format_battle_interrupt_prompt(
    raw_text: str,
    prompt_dir: Path | str | None = None,
    *,
    line: str | None = None,
) -> tuple[str, str]:
    if _is_prompts_en_rage(prompt_dir):
        return _format_rage_interrupt_prompt(prompt_dir, line=line)
    template, source = resolve_prompt_dir_text(
        prompt_dir,
        INTERRUPT_PROMPT_FILE,
        FALLBACK_INTERRUPT_PROMPT,
    )
    return format_named_template(template, raw_text), source


def format_battle_control_prompt(
    raw_text: str,
    prompt_dir: Path | str | None = None,
) -> tuple[str, str]:
    template, source = resolve_prompt_dir_text(
        prompt_dir,
        CONTROL_WRAP_FILE,
        FALLBACK_CONTROL_WRAP,
    )
    return format_named_template(template, raw_text), source


def format_battle_interrupt_reserve_prompt(
    raw_text: str,
    prompt_dir: Path | str | None = None,
) -> tuple[str, str]:
    if _is_prompts_en_rage(prompt_dir):
        return _format_rage_interrupt_prompt(prompt_dir)
    loaded = read_prompt_dir_text(prompt_dir, INTERRUPT_RESERVE_WRAP_FILE)
    if loaded is None:
        template, source = resolve_prompt_dir_text(
            prompt_dir,
            INTERRUPT_PROMPT_FILE,
            FALLBACK_INTERRUPT_RESERVE_WRAP,
        )
        if source == "fallback":
            template = FALLBACK_INTERRUPT_RESERVE_WRAP
    else:
        template = loaded
        source = str((Path(prompt_dir) / INTERRUPT_RESERVE_WRAP_FILE).resolve())
    return format_named_template(template, raw_text), source


def resolve_leadership_control_text(
    prompt_dir: Path | str | None = None,
) -> str:
    text, _source = resolve_prompt_dir_text(
        prompt_dir,
        LEADERSHIP_CONTROL_FILE,
        FALLBACK_LEADERSHIP_CONTROL,
    )
    return text


def resolve_leadership_interrupt_text(
    prompt_dir: Path | str | None = None,
) -> str:
    text, _source = resolve_prompt_dir_text(
        prompt_dir,
        LEADERSHIP_INTERRUPT_FILE,
        FALLBACK_LEADERSHIP_INTERRUPT,
    )
    return text


def resolve_leadership_open_text(
    prompt_dir: Path | str | None = None,
) -> str:
    text, _source = resolve_prompt_dir_text(
        prompt_dir,
        LEADERSHIP_OPEN_FILE,
        FALLBACK_LEADERSHIP_OPEN,
    )
    return text


def resolve_zoom_leadership_control_text(
    prompt_dir: Path | str | None = None,
) -> str:
    text, _source = resolve_prompt_dir_text(
        prompt_dir,
        ZOOM_LEADERSHIP_CONTROL_FILE,
        FALLBACK_ZOOM_LEADERSHIP_CONTROL,
    )
    return text


def resolve_normal_conversation_text(
    prompt_dir: Path | str | None = None,
) -> str:
    text, _source = resolve_prompt_dir_text(
        prompt_dir,
        NORMAL_CONVERSATION_FILE,
        FALLBACK_NORMAL_CONVERSATION,
    )
    return text


def resolve_last_minute_control_text(
    prompt_dir: Path | str | None = None,
) -> str:
    loaded = read_prompt_dir_text(prompt_dir, LAST_MINUTE_CONTROL_FILE)
    return loaded or ""
