# gemini3.md — run_mic_input_obs_realtime_session_loop.py 抜粋

> ソース: `scripts/live_runtime/run_mic_input_obs_realtime_session_loop.py`
> 作成目的: Fix-1（pipeline_io_ref ロック型不一致）・図A パイプライン修正用コード抜粋
> ソースファイル自体は未変更

> 注: `_process_audio_chunk_push_knn_sync` は session_loop.py に存在。step1.py には同名関数なし。初期化では `asyncio.Lock()`、ctx 切替では `Lock()`（threading）が混在。

## ① pipeline_io_ref 上書き定義・セッション初期化

pipeline_io_ref = { ... } と ctx_ready 周辺

### lines 4935-4961

```python
    pipeline_io_ref: dict[str, Any] = {
        "ctx_id": None,
        "audio_f": None,
        "lock": asyncio.Lock(),
    }
    turn_state["pipeline_inflight"] = 0
    _ensure_pipeline_enqueue_order(turn_state)

    # 再生用ディスパッチャ用のキュー（旧worker_queueは廃止）
    pipeline_enqueue_queue: asyncio.Queue = asyncio.Queue()
    turn_state["pipeline_enqueue_queue_ref"] = pipeline_enqueue_queue
    turn_state["pipeline_worker_queue_ref"] = None

    # インフライト制御セマフォ
    pipeline_inflight_sem = asyncio.Semaphore(_PIPELINE_MAX_INFLIGHT)

    # 順序制御再生ディスパッチャ・ループを起動
    pipeline_enqueue_dispatcher_task = asyncio.create_task(
        _pipeline_enqueue_dispatcher_loop(
            enqueue_queue=pipeline_enqueue_queue,
            stop_event=stop_event,
            turn_state=turn_state,
        ),
        name="pipeline_enqueue_dispatcher",
    )
    pipeline_seq = 0
    pipeline_active_tasks: list[asyncio.Task[None]] = []
```

### lines 5285-5303

```python
                                pipeline_io_ref = {
                                    "ctx_id": None,
                                    "audio_f": None,
                                    "lock": Lock(),
                                }
                                pipeline_seq = 0

                                audio_chunk_idx = 0
                                playback_chunk_idx = 0
                                drop_initial_audio_bytes_remaining = max(
                                    0,
                                    int(round(24000 * 2 * int(ctx.get("drop_initial_audio_ms", 0)) / 1000.0)),
                                )
                                fast_inmemory_active = bool(
                                    turn_state.get("fast_inmemory", False)
                                )
                                skip_archive_pcm_active = bool(
                                    turn_state.get("skip_archive_pcm", False)
                                )
```

### lines 7300-7332

```python
                if bool(args.persistent_receive_loop):
                    turn_state["receive_paused"] = False
                    _set_receive_ctx(
                        turn_state=turn_state,
                        ctx_id=f"turn_{turn_no:03d}",
                        pcm_stream_chunks_dir=pcm_stream_chunks_dir,
                        audio_response_pcm=audio_response_pcm,
                        mouth_streamer=mouth_streamer,
                        mouth_streamer_json=mouth_streamer_json,
                        mouth_raw_json=mouth_raw_json,
                        mouth_json=mouth_json,
                        mouth_updated_event=mouth_updated_event,
                        mouth_update_queue=mouth_update_queue_current,
                        mouth_obj_ref=mouth_obj_ref_current,
                        knn_inmemory=bool(args.knn_inmemory),
                        m0_inmemory=(
                            bool(args.knn_inmemory) and bool(args.m0_inmemory)
                        ),
                        m0_pipeline_ref=m0_pipeline_ref_current,
                        drop_initial_audio_ms=(
                            int(args.drop_initial_audio_ms)
                            if bool(args.inline_emo_tag_mode)
                            else 0
                        ),
                    )

                    recv_task = None

                    print(
                        "[persistent_receive][ctx_ready]",
                        f"turn={turn_no}",
                        flush=True,
                    )
```

### lines 7588-7601

```python
                    turn_state["receive_paused"] = False
                    print(
                        "[persistent_receive][RESUME_AFTER_MIC]",
                        f"turn={turn_no}",
                        flush=True,
                    )

                    recv_task = None

                    print(
                        "[persistent_receive][ctx_ready]",
                        f"turn={turn_no}",
                        flush=True,
                    )
```

## ② _process_pipeline_chunk_task 全体

並列タスク関数（TypeError 発生箇所）

### lines 4309-4460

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
) -> None:
    """
    【図Aパイプライン】チャンクの到着ごとに動的に生成され非同期並列で走行するタスク。
    KNN/M0の重い推論処理の直前でグローバルロックによる排他制御を行い、競合を防ぎつつスループットを最大化する。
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

        # KNNおよびM0のグローバルロック競合回避のため、既存のpipeline_io_ref["lock"]で厳密に直列化
        async with pipeline_io_ref["lock"]:
            try:
                push_knn_result = await asyncio.to_thread(
                    _process_audio_chunk_push_knn_sync,
                    job=job,
                    turn_state=turn_state,
                    pipeline_io_ref=pipeline_io_ref,
                )
            finally:
                await _advance_pipeline_push_turn(
                    turn_state,
                    int(pipeline_seq),
                )
            await asyncio.sleep(0)

            emitted = int(push_knn_result.get("emitted", 0))
            frames_n = int(push_knn_result.get("frames_n", 0))
            knn_ms = float(push_knn_result.get("knn_ms", 0.0))
            effective_playback = push_knn_result.get("effective_playback") or b""
            enqueue_timeline_end_ms = int(
                push_knn_result.get("enqueue_timeline_end_ms", 0)
            )

            # M0推論フェーズ：同一のグローバルロック内で安全に並列スループットを最大化しつつ推論実行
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

        # 再生ディスパッチャへ安全に引き渡し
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
        _safe_log_print(
            "[sync][pipeline_worker][ERROR]",
            f"type={type(e).__name__}",
            f"detail={e}",
            f"pipeline_seq={int(pipeline_seq)}",
            f"chunk_idx={int(job.playback_chunk_idx)}",
            flush=True,
        )
        order = turn_state.get("pipeline_enqueue_order")
        if isinstance(order, dict):
            try:
                if int(order.get("expected_push_seq", 0)) == int(pipeline_seq):
                    await _advance_pipeline_push_turn(turn_state, int(pipeline_seq))
            except BaseException:
                pass
        # スタック防止のためのフォールバックダミーアイテム投入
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

## ③ _pipeline_enqueue_dispatcher_loop 全体

pipeline_seq 順 enqueue ディスパッチャ

### lines 4463-4546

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

## ④ _process_audio_chunk_push_knn_sync 全体

isinstance(io_lock, Lock) 等のロック処理（session_loop.py に存在）

### lines 4591-4674

```python
def _process_audio_chunk_push_knn_sync(
    *,
    job: _AudioPipelineJob,
    turn_state: dict[str, Any],
    pipeline_io_ref: dict[str, Any],
) -> dict[str, Any]:
    t_knn0 = time.perf_counter()
    frames_n = 0
    emitted = 0
    knn_ms = 0.0
    effective_playback = job.playback_audio
    enqueue_timeline_end_ms = 0

    io_lock = pipeline_io_ref.get("lock")
    if io_lock is not None and isinstance(io_lock, Lock):
        with io_lock:
            audio_f = _ensure_pipeline_audio_file(
                job=job,
                pipeline_io_ref=pipeline_io_ref,
            )

            if audio_f is not None and not bool(job.skip_archive_pcm):
                audio_f.write(job.audio)
                audio_f.flush()

            if effective_playback and not bool(job.skip_archive_pcm):
                chunk_path = (
                    job.pcm_stream_chunks_dir
                    / f"chunk_{job.playback_chunk_idx:06d}.pcm"
                )
                chunk_path.write_bytes(effective_playback)
    else:
        audio_f = _ensure_pipeline_audio_file(
            job=job,
            pipeline_io_ref=pipeline_io_ref,
        )

        if audio_f is not None and not bool(job.skip_archive_pcm):
            audio_f.write(job.audio)
            audio_f.flush()

        if effective_playback and not bool(job.skip_archive_pcm):
            chunk_path = (
                job.pcm_stream_chunks_dir
                / f"chunk_{job.playback_chunk_idx:06d}.pcm"
            )
            chunk_path.write_bytes(effective_playback)

    emitted = job.mouth_streamer.push_pcm16_mono(
        job.audio,
        input_sr=24000,
    )
    if not bool(job.fast_inmemory):
        job.mouth_streamer.flush()

    raw_obj: dict[str, Any] | None = None
    if int(emitted) > 0:
        if bool(job.fast_inmemory):
            raw_obj = _project_streamer_obj_to_raw(job.mouth_streamer)
        else:
            raw_obj = _project_streamer_to_raw(job.mouth_streamer_json)

        frames_n = _process_audio_chunk_knn_sync(
            raw_obj=raw_obj,
            job=job,
            turn_state=turn_state,
        )
        knn_ms = (time.perf_counter() - t_knn0) * 1000.0

    playback_ref = turn_state.get("audio_playback_state_ref")
    if effective_playback:
        until_t1_ms = _m0_pipeline_enqueue_timeline_end_ms(
            playback_ref,
            effective_playback,
        )
        enqueue_timeline_end_ms = int(until_t1_ms)

    return {
        "emitted": int(emitted),
        "frames_n": int(frames_n),
        "knn_ms": float(knn_ms),
        "effective_playback": effective_playback,
        "enqueue_timeline_end_ms": int(enqueue_timeline_end_ms),
    }
```
