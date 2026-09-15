"""Phase W1/W1hf: wall-clock battle length. Timer is a thread; flag only."""
from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path
from typing import Any, Callable

ALLOWED_WALL_CLOCK_MINUTES = frozenset({5, 10})
DEFAULT_WALL_CLOCK_FILE_NAME = "battle_wall_clock_live.txt"
LAST_MINUTE_LEAD_S = 60.0


def wall_clock_minutes_or_raise(minutes: Any) -> int:
    try:
        value = int(minutes)
    except (TypeError, ValueError) as e:
        raise ValueError(f"invalid battle wall-clock minutes: {minutes!r}") from e
    if value not in ALLOWED_WALL_CLOCK_MINUTES:
        raise ValueError(
            f"battle wall-clock minutes must be 5 or 10, got {value}"
        )
    return value


def resolve_battle_wall_clock_s(
    *,
    cli_minutes: int | None = None,
    file_minutes: int | None = None,
    override_s: float | None = None,
) -> tuple[float | None, str]:
    """Return (duration_s, source). Developer override_s wins. None = off."""
    if override_s is not None:
        seconds = float(override_s)
        if seconds <= 0:
            raise ValueError(
                f"battle_wall_clock_override_s must be > 0, got {seconds}"
            )
        return seconds, "override_s"
    if cli_minutes is not None:
        minutes = wall_clock_minutes_or_raise(cli_minutes)
        return float(minutes) * 60.0, "cli_min"
    if file_minutes is not None:
        minutes = wall_clock_minutes_or_raise(file_minutes)
        return float(minutes) * 60.0, "file_min"
    return None, "off"


def last_minute_elapsed_s(
    duration_s: float,
    *,
    lead_s: float = LAST_MINUTE_LEAD_S,
) -> float | None:
    """Elapsed seconds for remaining-1-minute mark. None = skip (duration <= lead)."""
    seconds = float(duration_s)
    lead = float(lead_s)
    if seconds <= 0:
        raise ValueError(f"wall-clock duration_s must be > 0, got {seconds}")
    if lead < 0:
        raise ValueError(f"last_minute lead_s must be >= 0, got {lead}")
    mark = seconds - lead
    if mark <= 0:
        return None
    return mark


def parse_battle_wall_clock_file(path: Path | str | None) -> int | None:
    """Read 5|10 from JSON or plain text. Missing/invalid → None (off)."""
    if path is None:
        return None
    file_path = Path(path)
    if not file_path.is_file():
        return None
    try:
        raw = file_path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not raw:
        return None
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        obj = None
    minutes_raw: Any
    if isinstance(obj, dict):
        minutes_raw = obj.get("minutes", obj.get("min"))
    elif isinstance(obj, (int, float)):
        minutes_raw = obj
    else:
        minutes_raw = raw
    try:
        return wall_clock_minutes_or_raise(minutes_raw)
    except ValueError:
        return None


def write_battle_wall_clock_file(
    *,
    path: Path | str,
    minutes: int,
) -> dict[str, Any]:
    value = wall_clock_minutes_or_raise(minutes)
    payload = {
        "type": "wall_clock",
        "minutes": value,
    }
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    file_path.write_text(
        json.dumps(payload, ensure_ascii=False),
        encoding="utf-8",
    )
    return payload


def new_wall_clock_expired_flag() -> threading.Event:
    """Thread-safe flag. Visible even while the asyncio loop is blocked."""
    return threading.Event()


async def battle_wall_clock_flag_task(
    *,
    duration_s: float,
    expired_event: Any,
    stop_event: asyncio.Event,
    on_last_minute: Callable[[], None] | None = None,
    last_minute_lead_s: float = LAST_MINUTE_LEAD_S,
) -> None:
    """Separate thread. time.monotonic deadline → flag. Not same-loop timeout."""
    seconds = float(duration_s)
    if seconds <= 0:
        raise ValueError(f"wall-clock duration_s must be > 0, got {seconds}")
    start_mono = time.monotonic()
    deadline_mono = start_mono + seconds
    last_mark_s = last_minute_elapsed_s(
        seconds,
        lead_s=float(last_minute_lead_s),
    )
    last_minute_mono = (
        start_mono + float(last_mark_s) if last_mark_s is not None else None
    )
    print(
        "[battle_wall_clock][armed]",
        f"duration_s={seconds:.3f}",
        f"last_minute_s={last_mark_s if last_mark_s is not None else 'skip'}",
        f"lead_s={float(last_minute_lead_s):.3f}",
        f"start_mono={start_mono:.3f}",
        f"deadline_mono={deadline_mono:.3f}",
        flush=True,
    )
    stop_thread = threading.Event()

    def _disarm() -> None:
        print(
            "[battle_wall_clock][disarmed]",
            f"elapsed_s={time.monotonic() - start_mono:.3f}",
            flush=True,
        )

    def _timer() -> None:
        if last_minute_mono is not None:
            remaining_last = last_minute_mono - time.monotonic()
            if remaining_last > 0 and stop_thread.wait(timeout=remaining_last):
                _disarm()
                return
            if stop_thread.is_set() or stop_event.is_set():
                if not expired_event.is_set():
                    _disarm()
                return
            print(
                "[battle_wall_clock][last_minute]",
                "once=1",
                f"elapsed_s={time.monotonic() - start_mono:.3f}",
                f"mono={time.monotonic():.3f}",
                flush=True,
            )
            if on_last_minute is not None:
                try:
                    on_last_minute()
                except BaseException as e:
                    print(
                        "[battle_wall_clock][last_minute][warn]",
                        f"{type(e).__name__}: {e}",
                        flush=True,
                    )

        remaining = deadline_mono - time.monotonic()
        if remaining > 0 and stop_thread.wait(timeout=remaining):
            _disarm()
            return
        if stop_thread.is_set() or stop_event.is_set():
            if not expired_event.is_set():
                _disarm()
            return
        expired_event.set()
        print(
            "[battle_wall_clock][flag]",
            "expired=1",
            f"elapsed_s={time.monotonic() - start_mono:.3f}",
            f"mono={time.monotonic():.3f}",
            flush=True,
        )

    thread = threading.Thread(
        target=_timer,
        name="battle_wall_clock",
        daemon=True,
    )
    thread.start()
    try:
        await stop_event.wait()
    finally:
        stop_thread.set()
        thread.join(timeout=2.0)


def should_stop_new_turn(expired_event: Any | None) -> bool:
    return expired_event is not None and expired_event.is_set()
