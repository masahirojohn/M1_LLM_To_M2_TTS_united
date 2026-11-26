from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

try:
    from scripts.live_runtime.prompt_dir_runtime_texts import (
        FALLBACK_LEADERSHIP_CONTROL,
        FALLBACK_LEADERSHIP_INTERRUPT,
        FALLBACK_LEADERSHIP_OPEN,
        FALLBACK_NORMAL_CONVERSATION,
        FALLBACK_ZOOM_LEADERSHIP_CONTROL,
        LAST_MINUTE_CONTROL_FILE,
        resolve_last_minute_control_text,
        resolve_leadership_control_text,
        rage_interrupt_click_ns,
        resolve_leadership_interrupt_text,
        resolve_leadership_open_text,
        resolve_normal_conversation_text,
        resolve_zoom_leadership_control_text,
    )
except ImportError:
    from prompt_dir_runtime_texts import (
        FALLBACK_LEADERSHIP_CONTROL,
        FALLBACK_LEADERSHIP_INTERRUPT,
        FALLBACK_LEADERSHIP_OPEN,
        FALLBACK_NORMAL_CONVERSATION,
        FALLBACK_ZOOM_LEADERSHIP_CONTROL,
        LAST_MINUTE_CONTROL_FILE,
        rage_interrupt_click_ns,
        resolve_last_minute_control_text,
        resolve_leadership_control_text,
        resolve_leadership_interrupt_text,
        resolve_leadership_open_text,
        resolve_normal_conversation_text,
        resolve_zoom_leadership_control_text,
    )
from scripts.live_runtime.battle_wall_clock import (
    write_battle_wall_clock_file,
)
from scripts.live_runtime.obs_runtime_control import (
    DEFAULT_ATEFURI_LIVE_FILE,
    DEFAULT_CONFIG_FILE as DEFAULT_OBS_CONFIG_FILE,
    DEFAULT_LOCAL_CONFIG_FILE as DEFAULT_OBS_LOCAL_CONFIG_FILE,
    is_atefuri_enabled,
    list_catalog_items,
    load_obs_config,
    parse_ws_settings,
    probe_connection,
    set_atefuri_zoom,
    set_background_image,
    set_bgm_media,
    set_smith_effect,
    write_atefuri_live_enabled,
)


DEFAULT_ROOT = Path(r"C:\dev\M1_LLM_To_M2_TTS_united")
DEFAULT_CONTROL_FILE = DEFAULT_ROOT / "in" / "battle_control_live.txt"
DEFAULT_INTERRUPT_FILE = DEFAULT_ROOT / "in" / "battle_interrupt_live.txt"
DEFAULT_EVENT_FILE = DEFAULT_ROOT / "in" / "event_runtime_live.txt"
DEFAULT_EVENT_CATALOG_FILE = DEFAULT_ROOT / "in" / "event_catalog.json"
DEFAULT_VAD_PROFILE_FILE = DEFAULT_ROOT / "in" / "vad_profile_live.txt"
DEFAULT_WALL_CLOCK_FILE = DEFAULT_ROOT / "in" / "battle_wall_clock_live.txt"
DEFAULT_PLAYBACK_STATE_SESSIONS_ROOT = (
    DEFAULT_ROOT / "out" / "obs_realtime_session_loop"
)
PLAYER_PLAYBACK_STATE_PLAYING = "PLAYING"
# Player publishes ~20ms. Age beyond this = leftover PLAYING, not live cat.
PLAYBACK_STATE_STALE_MS = 2000.0
_MOUTH_CLOSED_TAIL_FRAMES = 8
_MOUTH_RELATIVE = Path("01_audio_stream_bridge") / "stream_mouth" / "mouth.json"

EVENT_CATALOG_MAX = 30

VAD_PROFILE_ALLOWED_SILENCE_MS = frozenset({250, 350})


DEFAULT_LEADERSHIP_CONTROL_TEXT = FALLBACK_LEADERSHIP_CONTROL
DEFAULT_LEADERSHIP_INTERRUPT_TEXT = FALLBACK_LEADERSHIP_INTERRUPT
DEFAULT_ZOOM_LEADERSHIP_CONTROL_TEXT = FALLBACK_ZOOM_LEADERSHIP_CONTROL
DEFAULT_LEADERSHIP_OPEN_TEXT = FALLBACK_LEADERSHIP_OPEN
DEFAULT_NORMAL_CONVERSATION_TEXT = FALLBACK_NORMAL_CONVERSATION


def write_json(path: Path | str, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False),
        encoding="utf-8",
    )


def read_text_file(path: Path | str) -> str:
    path = Path(path)
    if not path.exists():
        return "(not found)"
    return path.read_text(encoding="utf-8")


def write_interrupt(
    *,
    interrupt_file: Path | str = DEFAULT_INTERRUPT_FILE,
    text: str | None = None,
    priority: str = "battle",
    expire_sec: float = 60.0,
    prompt_dir: Path | str | None = None,
) -> dict[str, Any]:
    if text is None:
        text = resolve_leadership_interrupt_text(prompt_dir)
    payload = {
        "type": "interrupt",
        "priority": str(priority),
        "text": str(text),
        "expire_sec": float(expire_sec),
    }
    click_ns = rage_interrupt_click_ns(prompt_dir)
    if click_ns is not None:
        payload["click_ns"] = click_ns

    write_json(interrupt_file, payload)

    return payload


def resolve_playback_state_file(
    *,
    playback_state_file: Path | str | None = None,
    sessions_root: Path | str | None = None,
) -> Path | None:
    """Return an existing player playback_state.json, or None.

    Explicit path wins. Otherwise newest */sync/playback_state.json under
    out/obs_realtime_session_loop. Does not invent a clock.
    """
    if playback_state_file is not None:
        text = str(playback_state_file).strip()
        if text:
            return Path(text)
    root = Path(sessions_root or DEFAULT_PLAYBACK_STATE_SESSIONS_ROOT)
    if not root.is_dir():
        return None
    candidates = [
        path
        for path in root.glob("*/sync/playback_state.json")
        if path.is_file()
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda path: path.stat().st_mtime)


def read_player_playback_state(
    playback_state_file: Path | str | None,
) -> dict[str, Any] | None:
    """Read player playback_state.json. None if missing or unreadable."""
    if playback_state_file is None:
        return None
    path = Path(playback_state_file)
    if not path.is_file():
        return None
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(obj, dict):
        return None
    return obj


def _playback_state_age_ms(path: Path | None) -> float | None:
    if path is None:
        return None
    try:
        return max(0.0, (time.time() - path.stat().st_mtime) * 1000.0)
    except OSError:
        return None


def _session_root_from_playback_state(path: Path | None) -> Path | None:
    if path is None:
        return None
    resolved = Path(path)
    if resolved.name != "playback_state.json" or resolved.parent.name != "sync":
        return None
    return resolved.parent.parent


def _latest_mouth_json(session_root: Path) -> Path | None:
    matches = [
        path
        for path in session_root.glob(f"turn_*/{_MOUTH_RELATIVE.as_posix()}")
        if path.is_file()
    ]
    if not matches:
        return None
    return max(matches, key=lambda path: path.stat().st_mtime)


def _mouth_tail_is_closed(mouth_path: Path) -> bool:
    try:
        obj = json.loads(mouth_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    if not isinstance(obj, dict):
        return False
    frames = obj.get("frames") or obj.get("timeline") or []
    if not isinstance(frames, list) or not frames:
        return False
    tail = frames[-_MOUTH_CLOSED_TAIL_FRAMES:]
    if not tail:
        return False
    for raw in tail:
        if not isinstance(raw, dict):
            return False
        try:
            mouth_id = int(raw.get("mouth_id", 0) or 0)
            vad_active = int(raw.get("vad_active", 0) or 0)
        except (TypeError, ValueError):
            return False
        if mouth_id != 0 or vad_active != 0:
            return False
    return True


def classify_player_playback_gate(
    payload: dict[str, Any] | None,
    state_path: Path | None,
) -> tuple[bool, str]:
    """Return (confirmed_playing, state_label).

    Confirmed PLAYING = live cat speech. Stale leftover PLAYING and
    idle-silent closed-mouth PLAYING are not confirmed (allow write).
    """
    if payload is None:
        if state_path is None or not Path(state_path).is_file():
            return False, "MISSING"
        return False, "UNREADABLE"
    state = str(payload.get("state", "") or "") or "UNKNOWN"
    if state != PLAYER_PLAYBACK_STATE_PLAYING:
        return False, state

    if "pending_ms" in payload:
        try:
            pending_ms = float(payload.get("pending_ms") or 0.0)
        except (TypeError, ValueError):
            pass
        else:
            if pending_ms <= 0.0:
                return False, "PLAYING_STALE"

    age_ms = _playback_state_age_ms(Path(state_path) if state_path is not None else None)
    if age_ms is not None and age_ms > PLAYBACK_STATE_STALE_MS:
        return False, "PLAYING_STALE"

    session_root = _session_root_from_playback_state(
        Path(state_path) if state_path is not None else None
    )
    if session_root is not None:
        mouth_path = _latest_mouth_json(session_root)
        if mouth_path is not None and _mouth_tail_is_closed(mouth_path):
            return False, "PLAYING_STALE"

    return True, PLAYER_PLAYBACK_STATE_PLAYING


def is_player_playback_playing(
    playback_state_file: Path | str | None,
) -> bool:
    """True only when existing player state is confirmed live PLAYING."""
    path = Path(playback_state_file) if playback_state_file is not None else None
    payload = read_player_playback_state(path)
    confirmed, _label = classify_player_playback_gate(payload, path)
    return confirmed


def write_interrupt_unless_playing(
    *,
    interrupt_file: Path | str = DEFAULT_INTERRUPT_FILE,
    playback_state_file: Path | str | None = None,
    text: str | None = None,
    priority: str = "battle",
    expire_sec: float = 60.0,
    prompt_dir: Path | str | None = None,
    sessions_root: Path | str | None = None,
) -> dict[str, Any]:
    """Admin 「今すぐ割り込め」only. Confirmed PLAYING → no write."""
    state_path = resolve_playback_state_file(
        playback_state_file=playback_state_file,
        sessions_root=sessions_root,
    )
    payload = read_player_playback_state(state_path)
    confirmed, state = classify_player_playback_gate(payload, state_path)

    if confirmed:
        print(
            "[admin][interrupt_discard]",
            f"state={state}",
            f"playback_state={state_path}",
            f"interrupt_file={interrupt_file}",
            flush=True,
        )
        return {
            "discarded": True,
            "state": state,
            "playback_state_file": str(state_path) if state_path is not None else "",
        }

    written = write_interrupt(
        interrupt_file=interrupt_file,
        text=text,
        priority=priority,
        expire_sec=expire_sec,
        prompt_dir=prompt_dir,
    )
    print(
        "[admin][interrupt_write]",
        f"state={state}",
        f"playback_state={state_path}",
        f"interrupt_file={interrupt_file}",
        flush=True,
    )
    return {
        "discarded": False,
        "state": state,
        "playback_state_file": str(state_path) if state_path is not None else "",
        "payload": written,
    }


def load_event_catalog(
    *,
    catalog_file: Path | str = DEFAULT_EVENT_CATALOG_FILE,
    max_items: int = EVENT_CATALOG_MAX,
) -> list[dict[str, Any]]:
    """Read event_catalog.json for admin dropdown. Cap at max_items. No padding."""
    path = Path(catalog_file)
    if not path.exists():
        return []

    try:
        obj = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return []

    if not isinstance(obj, dict):
        return []

    cap = max(0, int(max_items))
    out: list[dict[str, Any]] = []
    for raw_id, item in obj.items():
        event_id = str(raw_id or "").strip()
        if not event_id or not isinstance(item, dict):
            continue
        out.append(
            {
                "id": event_id,
                "event_mode": str(item.get("event_mode") or ""),
                "bg_video": str(item.get("bg_video") or ""),
                "audio": bool(item.get("audio", False)),
            }
        )
        if len(out) >= cap:
            break
    return out


def write_event(
    *,
    event_file: Path | str = DEFAULT_EVENT_FILE,
    event_id: str = "evt_001",
) -> dict[str, Any]:
    event_id = str(event_id or "").strip()

    if not event_id:
        raise ValueError("event_id is empty")

    payload = {
        "type": "event",
        "event_id": event_id,
    }

    write_json(event_file, payload)

    return payload


def write_vad_profile(
    *,
    vad_profile_file: Path | str = DEFAULT_VAD_PROFILE_FILE,
    silence_ms: int,
) -> dict[str, Any]:
    """Write mic_vad_silence_ms profile for R2 file-watch (plain 250|350 one line)."""
    try:
        value = int(silence_ms)
    except (TypeError, ValueError) as e:
        raise ValueError(f"invalid vad_profile silence_ms: {silence_ms!r}") from e

    if value not in VAD_PROFILE_ALLOWED_SILENCE_MS:
        raise ValueError(
            f"vad_profile silence_ms must be one of "
            f"{sorted(VAD_PROFILE_ALLOWED_SILENCE_MS)}, got {value}"
        )

    path = Path(vad_profile_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    # R2 watch: plain integer one line (same as existing in/vad_profile_live.txt)
    path.write_text(f"{value}\n", encoding="utf-8")

    return {
        "type": "vad_profile",
        "mic_vad_silence_ms": value,
        "path": str(path),
    }


def write_battle_wall_clock(
    *,
    wall_clock_file: Path | str = DEFAULT_WALL_CLOCK_FILE,
    minutes: int,
) -> dict[str, Any]:
    """Third-party 5/10 only. No 3-minute or custom length."""
    return write_battle_wall_clock_file(path=wall_clock_file, minutes=minutes)


def write_control(
    *,
    control_file: Path | str = DEFAULT_CONTROL_FILE,
    text: str = "",
    mic_gate: str = "",
    action: str = "set",
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "type": "control",
    }

    action = str(action or "set").strip().lower()

    if action == "clear":
        payload["action"] = "clear"
    else:
        payload["text"] = str(text)

    mic_gate = str(mic_gate or "").strip().lower()

    if mic_gate in ("mute", "open"):
        payload["mic_gate"] = mic_gate

    write_json(control_file, payload)

    return payload


def write_last_minute_prompt_file(
    *,
    prompt_dir: Path | str,
    text: str,
) -> dict[str, Any]:
    """Admin 置き場 only. Does not write battle_control_live.txt."""
    path = Path(prompt_dir) / LAST_MINUTE_CONTROL_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    body = str(text or "").strip()
    path.write_text(body + ("\n" if body else ""), encoding="utf-8")
    return {
        "type": "last_minute_prompt",
        "path": str(path),
        "text": body,
    }


def write_last_minute_control(
    *,
    control_file: Path | str = DEFAULT_CONTROL_FILE,
    prompt_dir: Path | str | None = None,
    text: str | None = None,
) -> dict[str, Any] | None:
    """Existing battle_control write. Interrupt file is not touched."""
    if text is None:
        text = resolve_last_minute_control_text(prompt_dir)
    body = str(text or "").strip()
    if not body:
        return None
    return write_control(
        control_file=control_file,
        text=body,
    )


def write_mic_gate(
    *,
    control_file: Path | str = DEFAULT_CONTROL_FILE,
    mic_gate: str,
    text: str | None = None,
) -> dict[str, Any]:
    mic_gate = str(mic_gate or "").strip().lower()

    if mic_gate not in ("mute", "open"):
        raise ValueError(f"invalid mic_gate: {mic_gate}")

    if text is None:
        if mic_gate == "mute":
            text = "相手音声を停止する。"
        else:
            text = "相手音声を再開する。"

    return write_control(
        control_file=control_file,
        text=str(text),
        mic_gate=mic_gate,
    )


def clear_control(
    *,
    control_file: Path | str = DEFAULT_CONTROL_FILE,
) -> dict[str, Any]:
    return write_control(
        control_file=control_file,
        action="clear",
    )


def write_leadership_start(
    *,
    control_file: Path | str = DEFAULT_CONTROL_FILE,
    interrupt_file: Path | str = DEFAULT_INTERRUPT_FILE,
    control_text: str | None = None,
    interrupt_text: str | None = None,
    priority: str = "battle",
    expire_sec: float = 60.0,
    prompt_dir: Path | str | None = None,
) -> dict[str, Any]:
    if control_text is None:
        control_text = resolve_leadership_control_text(prompt_dir)
    if interrupt_text is None:
        interrupt_text = resolve_leadership_interrupt_text(prompt_dir)
    control_payload = write_control(
        control_file=control_file,
        text=control_text,
        mic_gate="mute",
    )

    interrupt_payload = write_interrupt(
        interrupt_file=interrupt_file,
        text=interrupt_text,
        priority=priority,
        expire_sec=expire_sec,
        prompt_dir=prompt_dir,
    )

    return {
        "control": control_payload,
        "interrupt": interrupt_payload,
    }


def write_zoom_leadership_start(
    *,
    control_file: Path | str = DEFAULT_CONTROL_FILE,
    control_text: str | None = None,
    prompt_dir: Path | str | None = None,
) -> dict[str, Any]:
    if control_text is None:
        control_text = resolve_zoom_leadership_control_text(prompt_dir)
    return write_control(
        control_file=control_file,
        text=control_text,
    )


def write_leadership_open(
    *,
    control_file: Path | str = DEFAULT_CONTROL_FILE,
    text: str | None = None,
    prompt_dir: Path | str | None = None,
) -> dict[str, Any]:
    if text is None:
        text = resolve_leadership_open_text(prompt_dir)
    return write_control(
        control_file=control_file,
        text=text,
        mic_gate="open",
    )


def write_normal_conversation(
    *,
    control_file: Path | str = DEFAULT_CONTROL_FILE,
    text: str | None = None,
    prompt_dir: Path | str | None = None,
) -> dict[str, Any]:
    if text is None:
        text = resolve_normal_conversation_text(prompt_dir)
    return write_control(
        control_file=control_file,
        text=text,
        mic_gate="open",
    )


def read_status(
    *,
    control_file: Path | str = DEFAULT_CONTROL_FILE,
    interrupt_file: Path | str = DEFAULT_INTERRUPT_FILE,
    event_file: Path | str = DEFAULT_EVENT_FILE,
    vad_profile_file: Path | str = DEFAULT_VAD_PROFILE_FILE,
) -> dict[str, str]:
    return {
        "control": read_text_file(control_file),
        "interrupt": read_text_file(interrupt_file),
        "event": read_text_file(event_file),
        "vad_profile": read_text_file(vad_profile_file),
    }


def read_obs_admin_state(
    *,
    obs_config_file: Path | str = DEFAULT_OBS_CONFIG_FILE,
    obs_local_config_file: Path | str | None = DEFAULT_OBS_LOCAL_CONFIG_FILE,
) -> dict[str, Any]:
    """Load OBS catalog + connection probe for admin UI (never raises)."""
    try:
        cfg = load_obs_config(obs_config_file, obs_local_config_file)
        backgrounds = list_catalog_items(cfg, "backgrounds")
        bgm = list_catalog_items(cfg, "bgm")
        sources = cfg.get("sources") or {}
        ws = cfg.get("websocket") or {}
        settings = parse_ws_settings(cfg)
        atefuri = {
            "enabled": is_atefuri_enabled(
                config_file=obs_config_file,
                local_config_file=obs_local_config_file,
            ),
            "enabled_default": settings.atefuri_enabled_default,
            "normal_source": settings.atefuri_normal,
            "zoom_source": settings.atefuri_zoom,
            "scene": settings.atefuri_scene,
            "live_file": str(DEFAULT_ATEFURI_LIVE_FILE),
        }
        smith = {
            "clone_sources": list(settings.smith_clone_sources),
            "audio_source": settings.smith_audio_source,
            "filter_name": settings.smith_filter_name,
            "scene": settings.smith_scene,
        }
        config_error = ""
    except Exception as e:
        backgrounds = []
        bgm = []
        sources = {}
        ws = {}
        atefuri = {
            "enabled": True,
            "enabled_default": True,
            "normal_source": "",
            "zoom_source": "",
            "scene": "",
            "live_file": str(DEFAULT_ATEFURI_LIVE_FILE),
        }
        smith = {
            "clone_sources": [],
            "audio_source": "",
            "filter_name": "",
            "scene": "",
        }
        config_error = f"{type(e).__name__}: {e}"

    probe = probe_connection(
        config_file=obs_config_file,
        local_config_file=obs_local_config_file,
    )
    return {
        "backgrounds": backgrounds,
        "bgm": bgm,
        "sources": sources,
        "websocket": {
            "host": ws.get("host", ""),
            "port": ws.get("port", ""),
            # never expose password to UI status
            "password_set": bool(str(ws.get("password") or "")),
        },
        "probe": probe,
        "config_error": config_error,
        "config_file": str(obs_config_file),
        "atefuri": atefuri,
        "smith": smith,
    }


def write_obs_background(
    *,
    item_id: str,
    obs_config_file: Path | str = DEFAULT_OBS_CONFIG_FILE,
    obs_local_config_file: Path | str | None = DEFAULT_OBS_LOCAL_CONFIG_FILE,
) -> dict[str, Any]:
    return set_background_image(
        item_id=item_id,
        config_file=obs_config_file,
        local_config_file=obs_local_config_file,
    )


def write_obs_bgm(
    *,
    item_id: str,
    obs_config_file: Path | str = DEFAULT_OBS_CONFIG_FILE,
    obs_local_config_file: Path | str | None = DEFAULT_OBS_LOCAL_CONFIG_FILE,
) -> dict[str, Any]:
    return set_bgm_media(
        item_id=item_id,
        config_file=obs_config_file,
        local_config_file=obs_local_config_file,
    )


def write_atefuri_enabled(
    *,
    enabled: bool,
    live_file: Path | str = DEFAULT_ATEFURI_LIVE_FILE,
    restore_when_off: bool = True,
    obs_config_file: Path | str = DEFAULT_OBS_CONFIG_FILE,
    obs_local_config_file: Path | str | None = DEFAULT_OBS_LOCAL_CONFIG_FILE,
) -> dict[str, Any]:
    """Admin toggle. OFF also restores normal source visibility (best-effort)."""
    live = write_atefuri_live_enabled(bool(enabled), live_file=live_file)
    restore: dict[str, Any] | None = None
    if restore_when_off and not bool(enabled):
        restore = set_atefuri_zoom(
            zoomed=False,
            config_file=obs_config_file,
            local_config_file=obs_local_config_file,
        )
    return {"live": live, "restore": restore}


def write_atefuri_zoom(
    *,
    zoomed: bool,
    obs_config_file: Path | str = DEFAULT_OBS_CONFIG_FILE,
    obs_local_config_file: Path | str | None = DEFAULT_OBS_LOCAL_CONFIG_FILE,
) -> dict[str, Any]:
    return set_atefuri_zoom(
        zoomed=zoomed,
        config_file=obs_config_file,
        local_config_file=obs_local_config_file,
    )


def write_smith_effect(
    *,
    active: bool,
    obs_config_file: Path | str = DEFAULT_OBS_CONFIG_FILE,
    obs_local_config_file: Path | str | None = DEFAULT_OBS_LOCAL_CONFIG_FILE,
) -> dict[str, Any]:
    """Admin smith start/reset. Visibility + filter only. Never raises."""
    return set_smith_effect(
        active=active,
        config_file=obs_config_file,
        local_config_file=obs_local_config_file,
    )
