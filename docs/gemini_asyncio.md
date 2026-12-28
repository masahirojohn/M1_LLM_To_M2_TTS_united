# gemini_asyncio.md — _receive_loop の asyncio パイプライン抜粋

> ソース: `scripts/live_runtime/run_mic_input_obs_realtime_session_loop.py`
> 作成目的: `_receive_loop` 内の `asyncio.create_task(_run_pipeline_chunk_gated(...))` 周辺の抜粋
> ソースファイル自体は未変更

## (1) _receive_loop 内 — パイプライン asyncio 初期化（dispatcher create_task）

### lines 4945-4963

```python
    pipeline_io_ref: dict[str, Any] = {
        "ctx_id": None,
        "audio_f": None,
        "lock": Lock(),
    }
    turn_state["pipeline_inflight"] = 0
    _ensure_pipeline_enqueue_order(turn_state)
    pipeline_enqueue_queue: asyncio.Queue = asyncio.Queue()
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
    pipeline_seq = 0
```

## (2) 音声チャンク到着 → pipeline job 構築 → asyncio.create_task(_run_pipeline_chunk_gated(...))

### lines 5562-5665

```python
                        playback_audio = audio

                        drop_response_index = (
                            _server_vad_get_response_index(
                                turn_state
                            )
                            if bool(server_vad_mode)
                            else 1
                        )
                        apply_drop = (
                            drop_initial_audio_bytes_remaining > 0
                            and (
                                not bool(server_vad_mode)
                                or drop_response_index == 1
                            )
                        )

                        if apply_drop:
                            if len(playback_audio) <= drop_initial_audio_bytes_remaining:
                                drop_initial_audio_bytes_remaining -= len(playback_audio)
                                playback_audio = b""
                            else:
                                playback_audio = playback_audio[drop_initial_audio_bytes_remaining:]
                                drop_initial_audio_bytes_remaining = 0

                        if (
                            playback_audio
                            and len(playback_audio) < _MIN_PLAYBACK_BYTES
                        ):
                            playback_audio = b""

                        playback_chunk_idx_for_job = playback_chunk_idx

                        if playback_audio:
                            playback_chunk_idx += 1

                        audio_chunk_idx += 1

                        if bool(server_vad_mode):
                            playback_epoch = int(
                                turn_state.get(
                                    "audio_playback_accept_epoch",
                                    _AUDIO_PLAYBACK_EPOCH_GAP,
                                )
                            )
                        else:
                            playback_epoch = 1

                        pipeline_seq_for_job = pipeline_seq
                        pipeline_seq += 1

                        pipeline_job = _AudioPipelineJob(
                            ctx_id=current_ctx_id,
                            playback_chunk_idx=playback_chunk_idx_for_job,
                            playback_epoch=playback_epoch,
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
                            step_ms=step_ms,
                            knn_inmemory=knn_inmemory_active,
                            m0_inmemory=m0_inmemory_active,
                            mouth_obj_ref=mouth_obj_ref_active,
                            fast_inmemory=fast_inmemory_active,
                            skip_archive_pcm=skip_archive_pcm_active,
                        )

                        m0_pipeline_ref_for_job = (
                            _get_m0_pipeline_ref()
                            if bool(m0_inmemory_active)
                            else None
                        )
                        asyncio.create_task(
                            _run_pipeline_chunk_gated(
                                job=pipeline_job,
                                pipeline_seq=int(pipeline_seq_for_job),
                                turn_state=turn_state,
                                pipeline_io_ref=pipeline_io_ref,
                                m0_pipeline_ref=m0_pipeline_ref_for_job,
                                inflight_sem=pipeline_inflight_sem,
                            ),
                            name=(
                                f"pipeline_chunk_"
                                f"{int(pipeline_seq_for_job)}"
                            ),
                        )

                        inflight = int(
                            turn_state.get("pipeline_inflight", 0)
                        )
                        if inflight >= _AUDIO_FAST_BACKLOG_WARN_DEPTH:
                            print(
                                "[sync][pipeline][BACKLOG]",
                                f"depth={inflight}",
                                f"pipeline_seq={pipeline_seq_for_job}",
                                f"chunk_idx={playback_chunk_idx_for_job}",
                                flush=True,
                            )
```

## (3) _receive_loop 終了時 — pipeline drain / dispatcher 停止

### lines 5980-5994

```python
        await _wait_pipeline_drain(
            turn_state,
            label="receive_loop_shutdown",
            timeout_s=30.0,
        )
        pipeline_enqueue_queue.put_nowait(None)
        try:
            await asyncio.wait_for(
                pipeline_enqueue_dispatcher_task,
                timeout=5.0,
            )
        except asyncio.TimeoutError:
            pipeline_enqueue_dispatcher_task.cancel()
        turn_state.pop("pipeline_enqueue_order", None)
        turn_state.pop("pipeline_enqueue_queue_ref", None)
```
