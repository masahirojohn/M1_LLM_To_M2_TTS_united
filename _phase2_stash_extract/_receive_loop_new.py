async def _receive_loop(
    *,
    session: Any,
    stop_event: asyncio.Event,
    pcm_stream_chunks_dir: Path,
    audio_response_pcm: Path,
    mouth_streamer: MouthStreamerOC,
    mouth_streamer_json: Path,
    mouth_raw_json: Path,
    mouth_json: Path,
    knn_script: Path,
    gt_glob: str,
    step_ms: int,
    turn_state: dict[str, Any],
    mouth_updated_event: Event,
    drop_initial_audio_ms: int = 0,
    debug_receive: bool = False,
    debug_receive_raw: bool = False,
    pipeline_sync: bool = True,
    mouth_obj_ref: dict[str, Any] | None = None,
    knn_inmemory: bool = False,
    m0_inmemory: bool = False,
    fast_inmemory: bool = False,
    skip_archive_pcm: bool = False,
) -> None:
    audio_response_pcm.parent.mkdir(parents=True, exist_ok=True)
    pcm_stream_chunks_dir.mkdir(parents=True, exist_ok=True)

    audio_chunk_idx = 0
    playback_chunk_idx = 0
    drop_initial_audio_bytes_remaining = max(
        0,
        int(round(24000 * 2 * int(drop_initial_audio_ms) / 1000.0)),
    )

    pipeline_io_ref: dict[str, Any] = {
        "ctx_id": "turn",
        "audio_f": None,
        "file_io_lock": Lock(),
    }
    pipeline_enqueue_queue: asyncio.Queue | None = None
    pipeline_enqueue_dispatcher_task: asyncio.Task | None = None
    pipeline_inflight_sem: asyncio.Semaphore | None = None
    pipeline_seq = 0
    pipeline_active_tasks: list[asyncio.Task[None]] = []
    m0_pipeline_ref = turn_state.get("m0_pipeline_ref")

    if bool(pipeline_sync):
        turn_state["pipeline_inflight"] = 0
        turn_state["mouth_updated_event"] = mouth_updated_event
        turn_state["mouth_frames_async_event"] = asyncio.Event()
        _ensure_pipeline_enqueue_order(turn_state)
        pipeline_enqueue_queue = asyncio.Queue()
        turn_state["pipeline_enqueue_queue_ref"] = pipeline_enqueue_queue
        pipeline_inflight_sem = asyncio.Semaphore(_PIPELINE_MAX_INFLIGHT)
        pipeline_enqueue_dispatcher_task = asyncio.create_task(
            _pipeline_enqueue_dispatcher_loop(
                enqueue_queue=pipeline_enqueue_queue,
                stop_event=stop_event,
                turn_state=turn_state,
            ),
            name="pipeline_enqueue_dispatcher",
        )
        print(
            "[sync][pipeline][ENABLED]",
            f"m0_hang_timeout_ms={int(_M0_PIPELINE_HANG_TIMEOUT_MS)}",
            f"fast_inmemory={bool(fast_inmemory)}",
            flush=True,
        )

    audio_f_legacy = None
    try:
        audio_f_legacy = audio_response_pcm.open("ab")
        if bool(pipeline_sync):
            pipeline_io_ref["audio_f"] = audio_f_legacy

        while not stop_event.is_set():
            got_any = False

            try:
                async for msg in session.receive():
                    if stop_event.is_set():
                        break

                    got_any = True

                    if debug_receive_raw:
                        raw_count = int(turn_state.get("debug_receive_raw_count", 0))
                        if raw_count < 5:
                            print(
                                "[debug][receive_raw]\n"
                                + _dump_live_msg_raw(msg, limit_chars=2500),
                                flush=True,
                            )
                            turn_state["debug_receive_raw_count"] = raw_count + 1

                    audio = _extract_audio_bytes(msg)
                    calls = _extract_tool_calls(msg)

                    text_value = None
                    try:
                        server_content = getattr(msg, "server_content", None)
                        if server_content is not None:
                            model_turn = getattr(server_content, "model_turn", None)
                            if model_turn is not None:
                                parts = getattr(model_turn, "parts", None) or []
                                for p in parts:
                                    t = getattr(p, "text", None)
                                    if t:
                                        text_value = str(t)
                                        break
                    except Exception:
                        pass

                    if debug_receive and text_value:
                        print(f"[debug][text_chunk] {text_value[:120]}", flush=True)

                    transcription_text = None
                    try:
                        server_content = getattr(msg, "server_content", None)
                        if server_content is not None:
                            output_transcription = getattr(
                                server_content,
                                "output_transcription",
                                None,
                            )
                            if output_transcription is not None:
                                transcription_text = getattr(
                                    output_transcription, "text", None
                                )
                    except Exception:
                        pass

                    if transcription_text:
                        print(
                            f"[transcription][output] {str(transcription_text)[:160]}",
                            flush=True,
                        )

                        accum = str(turn_state.get("transcription_accum") or "")
                        accum += str(transcription_text)
                        turn_state["transcription_accum"] = accum

                        seen_tags = list(turn_state.get("live_emo_seen_tags") or [])
                        emo_ids = _extract_emo_ids_from_transcription(accum)

                        new_emo_ids: list[str] = []
                        for live_emo_id in emo_ids:
                            if live_emo_id in seen_tags:
                                continue
                            seen_tags.append(live_emo_id)
                            new_emo_ids.append(live_emo_id)

                        base_t_ms = 0
                        if turn_state.get("turn_start_perf") is not None:
                            base_t_ms = int(
                                round(
                                    (
                                        time.perf_counter()
                                        - float(turn_state["turn_start_perf"])
                                    )
                                    * 1000.0
                                )
                            )

                        virtual_emo_interval_ms = 400
                        for local_i, live_emo_id in enumerate(new_emo_ids):
                            live_emo_id = _normalize_emo_id(live_emo_id)
                            turn_state["live_emo_id"] = live_emo_id

                            t_ms = int(base_t_ms + local_i * virtual_emo_interval_ms)

                            events = list(turn_state.get("live_emo_events") or [])
                            events.append(
                                {
                                    "t_ms": t_ms,
                                    "emo_id": live_emo_id,
                                    "source": "output_transcription_virtual_offset",
                                    "base_t_ms": int(base_t_ms),
                                    "virtual_offset_ms": int(
                                        local_i * virtual_emo_interval_ms
                                    ),
                                }
                            )
                            turn_state["live_emo_events"] = events

                            print(
                                f"[transcription][emo_id] "
                                f"active_turn={turn_state.get('active_turn')} "
                                f"emo_id={live_emo_id} "
                                f"t_ms={t_ms} "
                                f"base_t_ms={base_t_ms} "
                                f"virtual_offset_ms={local_i * virtual_emo_interval_ms} "
                                f"n={len(events)}",
                                flush=True,
                            )

                        turn_state["live_emo_seen_tags"] = seen_tags

                    if debug_receive:
                        print(
                            f"[debug][receive_msg] "
                            f"active_turn={turn_state.get('active_turn')} "
                            f"has_audio={audio is not None} "
                            f"audio_bytes={len(audio) if audio else 0} "
                            f"tool_calls_n={len(calls)}",
                            flush=True,
                        )

                    if audio:
                        now = time.perf_counter()
                        turn_state["last_audio_perf"] = now

                        active_turn = turn_state.get("active_turn")
                        audio_chunk_idx_log = int(
                            turn_state.get("audio_chunk_idx_log", 0)
                        )

                        sec_from_turn = None
                        if turn_state.get("turn_start_perf") is not None:
                            sec_from_turn = now - float(turn_state["turn_start_perf"])

                        sec_s = (
                            f"{sec_from_turn:.3f}"
                            if sec_from_turn is not None
                            else "None"
                        )
                        print(
                            "[perf][session_audio_chunk] "
                            f"idx={audio_chunk_idx_log} "
                            f"active_turn={active_turn} "
                            f"sec_from_turn={sec_s}",
                            flush=True,
                        )

                        turn_state["audio_chunk_idx_log"] = audio_chunk_idx_log + 1

                        if (
                            active_turn is not None
                            and turn_state.get("first_audio_sec") is None
                        ):
                            first_audio = now - float(turn_state["turn_start_perf"])
                            turn_state["first_audio_sec"] = first_audio
                            print(
                                f"[perf][turn{active_turn}_first_response_audio_chunk_sec] "
                                f"{first_audio:.3f}",
                                flush=True,
                            )

                        playback_audio = audio
                        if drop_initial_audio_bytes_remaining > 0:
                            if len(playback_audio) <= drop_initial_audio_bytes_remaining:
                                drop_initial_audio_bytes_remaining -= len(
                                    playback_audio
                                )
                                playback_audio = b""
                            else:
                                playback_audio = playback_audio[
                                    drop_initial_audio_bytes_remaining:
                                ]
                                drop_initial_audio_bytes_remaining = 0

                        if (
                            bool(pipeline_sync)
                            and pipeline_enqueue_queue is not None
                            and pipeline_inflight_sem is not None
                        ):
                            # 図A: PCM到着で非同期フォーク。KNN+M0はタスク内、enqueueはdispatcher。
                            job = _AudioPipelineJob(
                                ctx_id="turn",
                                playback_chunk_idx=int(playback_chunk_idx),
                                playback_epoch=int(
                                    turn_state.get(
                                        "audio_playback_accept_epoch",
                                        _AUDIO_PLAYBACK_EPOCH_GAP,
                                    )
                                ),
                                audio=audio,
                                playback_audio=playback_audio,
                                pcm_stream_chunks_dir=pcm_stream_chunks_dir,
                                audio_response_pcm=audio_response_pcm,
                                mouth_streamer=mouth_streamer,
                                mouth_streamer_json=mouth_streamer_json,
                                mouth_raw_json=mouth_raw_json,
                                mouth_json=mouth_json,
                                knn_script=knn_script,
                                gt_glob=gt_glob,
                                step_ms=int(step_ms),
                                knn_inmemory=bool(knn_inmemory),
                                m0_inmemory=bool(m0_inmemory),
                                mouth_obj_ref=mouth_obj_ref,
                                fast_inmemory=bool(fast_inmemory),
                                skip_archive_pcm=bool(skip_archive_pcm),
                            )
                            if playback_audio:
                                playback_chunk_idx += 1
                            audio_chunk_idx += 1
                            task = asyncio.create_task(
                                _process_pipeline_chunk_task(
                                    job=job,
                                    pipeline_seq=int(pipeline_seq),
                                    m0_pipeline_ref=m0_pipeline_ref,
                                    enqueue_queue=pipeline_enqueue_queue,
                                    turn_state=turn_state,
                                    pipeline_io_ref=pipeline_io_ref,
                                    inflight_sem=pipeline_inflight_sem,
                                    stop_event=stop_event,
                                ),
                                name=f"pipeline_chunk_{pipeline_seq}",
                            )
                            pipeline_active_tasks.append(task)
                            pipeline_active_tasks[:] = [
                                t for t in pipeline_active_tasks if not t.done()
                            ]
                            pipeline_seq += 1
                        else:
                            # Legacy Phase10 file-watch path (pipeline_sync=False).
                            if audio_f_legacy is not None:
                                audio_f_legacy.write(audio)
                                audio_f_legacy.flush()

                            if playback_audio:
                                chunk_path = (
                                    pcm_stream_chunks_dir
                                    / f"chunk_{playback_chunk_idx:06d}.pcm"
                                )
                                chunk_path.write_bytes(playback_audio)
                                playback_chunk_idx += 1

                            audio_chunk_idx += 1

                            emitted = mouth_streamer.push_pcm16_mono(
                                audio, input_sr=24000
                            )
                            mouth_streamer.flush()

                            raw_obj = _project_streamer_to_raw(mouth_streamer_json)
                            mouth_raw_json.write_text(
                                json.dumps(raw_obj, ensure_ascii=False, indent=2),
                                encoding="utf-8",
                            )

                            if emitted > 0:
                                if not turn_state.get(
                                    "first_mouth_json_logged", False
                                ):
                                    active_turn = turn_state.get("active_turn")
                                    if active_turn is not None:
                                        dt = time.perf_counter() - float(
                                            turn_state["turn_start_perf"]
                                        )
                                        print(
                                            "[perf][session_first_stream_mouth_json_written_from_turn_start_sec] "
                                            f"{dt:.3f}",
                                            flush=True,
                                        )
                                        turn_state["first_mouth_json_logged"] = True

                                _run_knn_in_process(
                                    knn_script=knn_script,
                                    raw_json=mouth_raw_json,
                                    out_json=mouth_json,
                                    gt_glob=gt_glob,
                                    step_ms=step_ms,
                                )
                                mouth_updated_event.set()

                    for call in calls:
                        print(f"[tool_call] {call}", flush=True)
                        try:
                            await _send_tool_response_for_call(
                                session=session,
                                call=call,
                            )
                        except BaseException as e:
                            print(
                                f"[tool_response][WARN] {type(e).__name__}: {e}",
                                flush=True,
                            )

            except Exception as e:
                import traceback

                print(
                    "[session_loop][receive_loop][EXCEPTION]",
                    f"type={type(e).__name__}",
                    f"detail={e}",
                    flush=True,
                )
                traceback.print_exc()

            print(
                "[session_loop][receive_loop][END]",
                f"active_turn={turn_state.get('active_turn')}",
                f"audio_chunks={turn_state.get('audio_chunk_idx_log')}",
                f"got_any={got_any}",
                f"stop_event={stop_event.is_set()}",
                flush=True,
            )

            print(
                "[session_loop][receive_loop] receive() ended; restart",
                flush=True,
            )
            await asyncio.sleep(0.05)

            if not got_any:
                await asyncio.sleep(0.1)
    finally:
        if bool(pipeline_sync):
            pending = [t for t in pipeline_active_tasks if not t.done()]
            if pending:
                try:
                    await asyncio.wait_for(
                        asyncio.gather(*pending, return_exceptions=True),
                        timeout=30.0,
                    )
                except asyncio.TimeoutError:
                    for t in pending:
                        t.cancel()

            if pipeline_enqueue_queue is not None:
                pipeline_enqueue_queue.put_nowait(None)
            if pipeline_enqueue_dispatcher_task is not None:
                try:
                    await asyncio.wait_for(
                        pipeline_enqueue_dispatcher_task, timeout=10.0
                    )
                except asyncio.TimeoutError:
                    pipeline_enqueue_dispatcher_task.cancel()

            turn_state.pop("pipeline_enqueue_order", None)
            turn_state.pop("pipeline_enqueue_queue_ref", None)
            turn_state.pop("mouth_frames_async_event", None)

        # Close archive PCM only after pipeline tasks + dispatcher drain.
        try:
            af = pipeline_io_ref.get("audio_f")
            if af is not None:
                af.close()
                pipeline_io_ref["audio_f"] = None
        except Exception:
            pass
        try:
            if (
                audio_f_legacy is not None
                and pipeline_io_ref.get("audio_f") is not audio_f_legacy
            ):
                audio_f_legacy.close()
        except Exception:
            pass

