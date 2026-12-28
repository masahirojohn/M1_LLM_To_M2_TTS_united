# gemini4.md — run_mic_input_obs_realtime_session_loop.py 抜粋

> ソース: `scripts/live_runtime/run_mic_input_obs_realtime_session_loop.py`
> 作成目的: P0対策（queue_wait_ms 可視化・境界 m0_skipped 解消）用コード抜粋
> ソースファイル自体は未変更

## ① _process_pipeline_chunk_task

### lines 4309-4480

```python
async def _process_pipeline_chunk_task(
    *,
    job: _AudioPipelineJob,
    pipeline_seq: int,
    m0_pipeline_ref: dict[str, Any] | None,
    enqueue_queue: asyncio.Queue,
    turn_state: dict[str, Any],
    pipeline_io_ref: dict[str, Any],
    inflight_sem: asyncio.Semaphore,
    stop_event: asyncio.Event,
) -> None:
    """
    【図Aパイプライン】チャンク到着ごとに動的に生成され非同期並列で走行するタスク。
    重い推論（KNN/M0）はロック外で完全並列走行させ、スループットを最大化する。
    """
    await inflight_sem.acquire()
    _pipeline_inflight_inc(turn_state)

    try:
        t_pipeline0 = time.perf_counter()
        emitted = 0
        frames_n = 0
        knn_ms = 0.0
        effective_playback = b""
        enqueue_timeline_end_ms = 0
        m0_ms = 0.0
        hang_used = False
        m0_chunks = 0
        m0_last_cid = -1
        m0_last_global = -1
        png_verified = True
        enqueue_blocked = False

        # KNNフェーズの順序担保待ち合わせ
        await _await_pipeline_push_turn(turn_state, int(pipeline_seq))
        await asyncio.sleep(0)

        try:
            # KNN推論フェーズ（重いCPU処理はto_threadで並列実行。巨大ロックはかけない）
            push_knn_result = await asyncio.to_thread(
                _process_audio_chunk_push_knn_sync,
                job=job,
                turn_state=turn_state,
                pipeline_io_ref=pipeline_io_ref,
            )
        finally:
            # 次のタスクの待機を即座に解除
            await _advance_pipeline_push_turn(turn_state, int(pipeline_seq))

        await asyncio.sleep(0)

        emitted = int(push_knn_result.get("emitted", 0))
        frames_n = int(push_knn_result.get("frames_n", 0))
        knn_ms = float(push_knn_result.get("knn_ms", 0.0))
        effective_playback = push_knn_result.get("effective_playback") or b""
        enqueue_timeline_end_ms = int(
            push_knn_result.get("enqueue_timeline_end_ms", 0)
        )

        # M0推論フェーズ（こちらも完全に並列で実行。内部のトランスポートは個別ロックで担保）
        if (
            bool(job.m0_inmemory)
            and m0_pipeline_ref is not None
            and job.mouth_obj_ref is not None
        ):
            await asyncio.sleep(0)
            m0_result = await asyncio.to_thread(
                _process_audio_chunk_m0_sync,
                job=job,
                turn_state=turn_state,
                m0_pipeline_ref=m0_pipeline_ref,
                effective_playback=effective_playback,
                m0_max_chunks=1,
                m0_until_t1_cap=False,
            )
            await asyncio.sleep(0)

            m0_ms = float(m0_result.get("m0_ms", 0.0))
            hang_used = bool(m0_result.get("hang_used", False))
            m0_chunks = int(m0_result.get("m0_chunks", 0))
            m0_last_cid = int(m0_result.get("m0_last_cid", -1))
            m0_last_global = int(m0_result.get("m0_last_global", -1))
            png_verified = bool(m0_result.get("png_verified", True))
            enqueue_blocked = bool(m0_result.get("enqueue_blocked", False))
            enqueue_timeline_end_ms = int(
                m0_result.get("enqueue_timeline_end_ms", 0)
            )

            if m0_chunks == 0 and effective_playback:
                enqueue_blocked = True
        elif effective_playback and bool(job.m0_inmemory):
            enqueue_blocked = True
            png_verified = False

        # 正常終了時は連続エラーカウンタをリセット
        turn_state["pipeline_continuous_errors"] = 0

        # 再生ディスパッチャへ引き渡し
        item = _PipelineEnqueueItem(
            pipeline_seq=int(pipeline_seq),
            job=job,
            effective_playback=effective_playback,
            enqueue_blocked=bool(enqueue_blocked),
            enqueue_timeline_end_ms=int(enqueue_timeline_end_ms),
            emitted=int(emitted),
            knn_ms=float(knn_ms),
            m0_ms=float(m0_ms),
            m0_chunks=int(m0_chunks),
            hang_used=bool(hang_used),
            png_verified=bool(png_verified),
            frames_n=int(frames_n),
            m0_last_cid=int(m0_last_cid),
            m0_last_global=int(m0_last_global),
            t_pipeline0=float(t_pipeline0),
        )
        enqueue_queue.put_nowait(item)

    except BaseException as e:
        # エラーカウントのインクリメントとFail-Fastガード
        err_cnt = turn_state.get("pipeline_continuous_errors", 0) + 1
        turn_state["pipeline_continuous_errors"] = err_cnt

        _safe_log_print(
            "[sync][pipeline_worker][ERROR]",
            f"type={type(e).__name__}",
            f"detail={e}",
            f"pipeline_seq={int(pipeline_seq)}",
            f"continuous_errors={err_cnt}",
            flush=True,
        )

        if err_cnt >= 3:
            _safe_log_print(
                "[sync][pipeline][FATAL]",
                "Pipeline crashed continuously. Aborting turn to prevent silent failures.",
                flush=True,
            )
            stop_event.set()
            stop_event_ref = turn_state.get("stop_event_ref")
            if hasattr(stop_event_ref, "set"):
                stop_event_ref.set()

        order = turn_state.get("pipeline_enqueue_order")
        if isinstance(order, dict):
            try:
                if int(order.get("expected_push_seq", 0)) == int(pipeline_seq):
                    await _advance_pipeline_push_turn(turn_state, int(pipeline_seq))
            except BaseException:
                pass

        # 後続タスクのスタック防止用ダミーアイテム
        item = _PipelineEnqueueItem(
            pipeline_seq=int(pipeline_seq),
            job=job,
            effective_playback=b"",
            enqueue_blocked=True,
            enqueue_timeline_end_ms=0,
            emitted=0,
            knn_ms=0.0,
            m0_ms=0.0,
            m0_chunks=0,
            hang_used=False,
            png_verified=False,
            frames_n=0,
            m0_last_cid=-1,
            m0_last_global=-1,
            t_pipeline0=time.perf_counter(),
        )
        enqueue_queue.put_nowait(item)
    finally:
        _pipeline_inflight_dec(turn_state)
        inflight_sem.release()
```

## ② _process_audio_chunk_m0_sync

### lines 4696-4745

```python
def _process_audio_chunk_m0_sync(
    *,
    job: _AudioPipelineJob,
    turn_state: dict[str, Any],
    m0_pipeline_ref: dict[str, Any],
    effective_playback: bytes,
    m0_max_chunks: int = 1,
    m0_until_t1_cap: bool = False,
) -> dict[str, Any]:
    playback_ref = turn_state.get("audio_playback_state_ref")
    until_t1_ms: int | None = None
    enqueue_timeline_end_ms = 0
    if effective_playback:
        enqueue_timeline_end_ms = int(
            _m0_pipeline_enqueue_timeline_end_ms(
                playback_ref,
                effective_playback,
            )
        )
        if bool(m0_until_t1_cap):
            until_t1_ms = int(enqueue_timeline_end_ms)

    m0_result = _m0_pipeline_advance_sync(
        m0_pipeline_ref=m0_pipeline_ref,
        mouth_obj_ref=job.mouth_obj_ref,
        audio_playback_state_ref=playback_ref,
        live_emo_id_getter=turn_state.get("live_emo_id_getter"),
        live_emo_events_getter=turn_state.get("live_emo_events_getter"),
        hang_timeout_ms=int(_M0_PIPELINE_HANG_TIMEOUT_MS),
        max_chunks=int(m0_max_chunks),
        until_t1_ms=until_t1_ms,
    )

    m0_chunks_rendered = int(m0_result.get("chunks_rendered", 0))
    png_verified = bool(m0_result.get("png_verified", True))
    enqueue_blocked = bool(effective_playback and not png_verified)
    if effective_playback and m0_chunks_rendered <= 0:
        enqueue_blocked = True
        png_verified = False

    return {
        "m0_ms": float(m0_result.get("m0_ms_total", 0.0)),
        "hang_used": bool(m0_result.get("hang_used", False)),
        "m0_chunks": int(m0_result.get("chunks_rendered", 0)),
        "m0_last_cid": int(m0_result.get("last_cid", -1)),
        "m0_last_global": int(m0_result.get("last_global_frame1", -1)),
        "png_verified": bool(png_verified),
        "enqueue_blocked": bool(enqueue_blocked),
        "enqueue_timeline_end_ms": int(enqueue_timeline_end_ms),
    }
```

## ③ _pipeline_enqueue_dispatcher_loop

### lines 4483-4567

```python
async def _pipeline_enqueue_dispatcher_loop(
    *,
    enqueue_queue: asyncio.Queue,
    stop_event: asyncio.Event,
    turn_state: dict[str, Any],
) -> None:
    """pipeline_seq 順に player enqueue。直列化された出力を追記順序通りに再生器へ供給する。"""
    while not stop_event.is_set():
        try:
            item = await asyncio.wait_for(
                enqueue_queue.get(),
                timeout=0.05,
            )
        except asyncio.TimeoutError:
            continue

        if item is None:
            enqueue_queue.task_done()
            break

        order = _ensure_pipeline_enqueue_order(turn_state)
        t_wait0 = time.perf_counter()
        while int(order["expected_seq"]) != int(item.pipeline_seq):
            await asyncio.sleep(0.01)
        wait_ms = (time.perf_counter() - t_wait0) * 1000.0

        if wait_ms >= 1.0:
            print(
                "[sync][enqueue_order]",
                f"pipeline_seq={int(item.pipeline_seq)}",
                f"chunk_idx={int(item.job.playback_chunk_idx)}",
                f"wait_ms={wait_ms:.1f}",
                flush=True,
            )

        t_enqueue0 = time.perf_counter()
        try:
            if (
                item.effective_playback
                and bool(turn_state.get("audio_direct_enqueue"))
                and not item.enqueue_blocked
            ):
                await asyncio.to_thread(
                    _enqueue_playback_audio_sync,
                    job=item.job,
                    turn_state=turn_state,
                    effective_playback=item.effective_playback,
                )
            elif item.effective_playback and item.enqueue_blocked:
                reason = "png_missing"
                if int(item.m0_chunks) <= 0 and bool(item.job.m0_inmemory):
                    reason = "m0_skipped"
                print(
                    "[sync][pipeline_chunk][ENQUEUE_BLOCKED]",
                    f"chunk_idx={int(item.job.playback_chunk_idx)}",
                    f"pipeline_seq={int(item.pipeline_seq)}",
                    f"reason={reason}",
                    f"enqueue_timeline_end_ms={int(item.enqueue_timeline_end_ms)}",
                    flush=True,
                )
        finally:
            async with order["lock"]:
                if int(order["expected_seq"]) == int(item.pipeline_seq):
                    order["expected_seq"] = int(item.pipeline_seq) + 1
            enqueue_ms = (time.perf_counter() - t_enqueue0) * 1000.0
            total_ms = (time.perf_counter() - item.t_pipeline0) * 1000.0
            _log_pipeline_chunk_result(
                job=item.job,
                pipeline_seq=int(item.pipeline_seq),
                emitted=int(item.emitted),
                knn_ms=float(item.knn_ms),
                m0_ms=float(item.m0_ms),
                m0_chunks=int(item.m0_chunks),
                enqueue_ms=float(enqueue_ms),
                total_ms=float(total_ms),
                hang_used=bool(item.hang_used),
                png_verified=bool(item.png_verified),
                frames_n=int(item.frames_n),
                enqueue_timeline_end_ms=int(item.enqueue_timeline_end_ms),
                m0_last_cid=int(item.m0_last_cid),
                m0_last_global=int(item.m0_last_global),
                turn_state=turn_state,
            )
            enqueue_queue.task_done()

```
