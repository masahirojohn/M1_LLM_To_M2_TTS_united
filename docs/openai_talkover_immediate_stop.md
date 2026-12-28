PCM が既に届いていても、この塊は `cancel_in_progress_response` と `_apply_user_interrupt_clear` に落ちる。

```python
    # Button audio before its own PCM stays on the existing hold.
    # Commit, idle, chase, and slow all stop below, including PCM that
    # has already reached the player. The caller commits this opponent PCM.
    if (
        source in ("mic_voice", "playback_watch")
        and _is_openai_realtime_session(session)
        and bool(getattr(session, "_response_create_sent", False))
    ):
        started_fn = getattr(session, "output_audio_started", None)
        audio_started = bool(started_fn()) if callable(started_fn) else False
        if not audio_started:
            origin = str(getattr(session, "_response_origin", "") or "")
            epoch = int(getattr(session, "_response_epoch", 0) or 0)
            if origin == "button":
                if int(turn_state.get("no_audio_cancel_hold_epoch", -2)) != epoch:
                    turn_state["no_audio_cancel_hold_epoch"] = epoch
                    print(
                        "[battle_talkover][no_audio_hold]",
                        f"source={source}",
                        "clear_queue=0",
                        "cancel=0",
                        extra,
                        flush=True,
                    )
                return False
    if source in ("mic_voice", "playback_watch"):
        note = getattr(session, "_note_opponent_started", None)
        if callable(note):
            note()
    print(
        "[battle_talkover][barge_in]",
        f"source={source}",
        extra,
        flush=True,
    )
    if source in ("mic_voice", "playback_watch") and _is_openai_realtime_session(
        session
    ):
        await session.cancel_in_progress_response()
    await _apply_user_interrupt_clear(
        audio_player_proc=audio_player_proc,
        turn_state=turn_state,
        reason="talkover_cut_in",
    )
    return True
```
