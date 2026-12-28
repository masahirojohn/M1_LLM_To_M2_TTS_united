"""Battle control text on the activity path after idle already sent."""

from __future__ import annotations


def next_activity_path_outbound(
    *,
    idle_utterance_fired: bool,
    interrupt_text: str,
    control_text: str,
    held_control: str,
    interrupt_already_immediate: bool,
) -> tuple[str, str, str]:
    """Choose the one activity-path send for this turn.

    Returns ``(kind, text, held_after)``.

    ``kind`` is ``none``, ``interrupt``, ``interrupt_already_immediate``,
    or ``control``. ``held_after`` is control text still waiting for a later
    activity path that can send.

    A path can send when this turn's idle utterance has not already sent.
    Interrupt on that path still wins, and the held control stays for the
    next path that can send it. A new file activate replaces an unsent hold
    only when interrupt is not on that same turn. After a control send,
    ``held_after`` is empty so the same text is not repeated every turn.
    """
    interrupt_text = str(interrupt_text or "").strip()
    control_text = str(control_text or "").strip()
    held_control = str(held_control or "").strip()

    if idle_utterance_fired:
        held_after = held_control
        if control_text and not interrupt_text:
            held_after = control_text
        return "none", "", held_after

    if interrupt_text:
        kind = (
            "interrupt_already_immediate"
            if interrupt_already_immediate
            else "interrupt"
        )
        return kind, interrupt_text, held_control

    if control_text:
        return "control", control_text, ""

    if held_control:
        return "control", held_control, ""

    return "none", "", ""
