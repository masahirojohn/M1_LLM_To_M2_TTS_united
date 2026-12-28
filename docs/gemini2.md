# gemini2.md — run_mic_input_obs_realtime_session_loop.py 抜粋

> ソース: `scripts/live_runtime/run_mic_input_obs_realtime_session_loop.py`
> 作成目的: 図A（到着ごと create_task）への再構築・clear_queue 除去用コード抜粋
> ソースファイル自体は未変更

> 注: `clear_queue_sent` および `[sync][tail_drain]` ログ文字列は本ファイルではなく import 元の `run_mic_input_obs_realtime_step1.py` 内 `_clear_audio_player_queue` に存在。本ファイルでは `_clear_audio_player_queue(..., wait_tail_drain=True)` として呼び出している。

## ① パイプライン・初期化・ライフサイクル

pipeline_io_ref / pipeline_worker_queue / pipeline_worker_task 起動・終了

### lines 791-849

```python
def _pipeline_inflight_inc(turn_state: dict[str, Any]) -> int:
    n = int(turn_state.get("pipeline_inflight", 0)) + 1
    turn_state["pipeline_inflight"] = n
    return n


def _pipeline_inflight_dec(turn_state: dict[str, Any]) -> int:
    n = max(0, int(turn_state.get("pipeline_inflight", 0)) - 1)
    turn_state["pipeline_inflight"] = n
    return n


async def _wait_pipeline_drain(
    turn_state: dict[str, Any],
    *,
    label: str,
    timeout_s: float = 60.0,
) -> bool:
    inflight = int(turn_state.get("pipeline_inflight", 0))
    enqueue_queue = turn_state.get("pipeline_enqueue_queue_ref")
    qsize = int(enqueue_queue.qsize()) if enqueue_queue is not None else 0
    if inflight <= 0 and qsize <= 0:
        return True

    print(
        "[sync][pipeline][DRAIN_WAIT]",
        f"label={label}",
        f"inflight={inflight}",
        f"enqueue_queue={qsize}",
        flush=True,
    )
    t0 = time.perf_counter()
    while True:
        inflight = int(turn_state.get("pipeline_inflight", 0))
        qsize = int(enqueue_queue.qsize()) if enqueue_queue is not None else 0
        if inflight <= 0 and qsize <= 0:
            if enqueue_queue is not None:
                try:
                    await asyncio.wait_for(enqueue_queue.join(), timeout=1.0)
                except asyncio.TimeoutError:
                    pass
            print(
                "[sync][pipeline][DRAIN_OK]",
                f"label={label}",
                f"wait_ms={(time.perf_counter() - t0) * 1000.0:.1f}",
                flush=True,
            )
            return True
        if time.perf_counter() - t0 > float(timeout_s):
            print(
                "[sync][pipeline][DRAIN_TIMEOUT]",
                f"label={label}",
                f"inflight={inflight}",
                f"enqueue_queue={qsize}",
                f"timeout_s={float(timeout_s):.1f}",
                flush=True,
            )
            return False
        await asyncio.sleep(0.05)
```

### lines 4079-4125

```python
_AUDIO_FAST_BACKLOG_WARN_DEPTH = 3
_PIPELINE_MAX_INFLIGHT = 6
_MIN_PLAYBACK_SAMPLES = 960  # 40ms @ 24kHz mono int16
_MIN_PLAYBACK_BYTES = _MIN_PLAYBACK_SAMPLES * 2
_AUDIO_PLAYBACK_EPOCH_GAP = -1


@dataclass
class _AudioPipelineJob:
    ctx_id: str | None
    playback_chunk_idx: int
    playback_epoch: int
    audio: bytes
    playback_audio: bytes
    pcm_stream_chunks_dir: Path
    audio_response_pcm: Path
    mouth_streamer: MouthStreamerOC
    mouth_streamer_json: Path
    mouth_raw_json: Path
    mouth_json: Path
    knn_script: Path
    gt_glob: str
    step_ms: int
    knn_inmemory: bool
    m0_inmemory: bool
    mouth_obj_ref: dict[str, Any] | None
    fast_inmemory: bool
    skip_archive_pcm: bool


@dataclass
class _PipelineEnqueueItem:
    pipeline_seq: int
    job: _AudioPipelineJob
    effective_playback: bytes
    enqueue_blocked: bool
    enqueue_timeline_end_ms: int
    emitted: int
    knn_ms: float
    m0_ms: float
    m0_chunks: int
    hang_used: bool
    png_verified: bool
    frames_n: int
    m0_last_cid: int
    m0_last_global: int
    t_pipeline0: float
```

### lines 4965-5005

```python
    pipeline_io_ref: dict[str, Any] = {
        "ctx_id": None,
        "audio_f": None,
        "lock": Lock(),
    }
    turn_state["pipeline_inflight"] = 0
    _ensure_pipeline_enqueue_order(turn_state)

    # 新設するパイプライン入力用のキューと再生用ディスパッチャ用のキュー
    pipeline_enqueue_queue: asyncio.Queue = asyncio.Queue()
    turn_state["pipeline_enqueue_queue_ref"] = pipeline_enqueue_queue

    pipeline_worker_queue: asyncio.Queue = asyncio.Queue()
    turn_state["pipeline_worker_queue_ref"] = pipeline_worker_queue

    # 既存のインフライト制御セマフォ
    pipeline_inflight_sem = asyncio.Semaphore(_PIPELINE_MAX_INFLIGHT)

    # 単一のパイプライン・ワーカー・ループを起動（KNN->M0を直列実行）
    pipeline_worker_task = asyncio.create_task(
        _pipeline_worker_loop(
            worker_queue=pipeline_worker_queue,
            enqueue_queue=pipeline_enqueue_queue,
            stop_event=stop_event,
            turn_state=turn_state,
            pipeline_io_ref=pipeline_io_ref,
            inflight_sem=pipeline_inflight_sem,
        ),
        name="pipeline_worker",
    )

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
```

### lines 5329-5347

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

### lines 6009-6047

```python
    finally:
        # 受信ループ終了時のクリーンアップとDrain
        await _wait_pipeline_drain(
            turn_state,
            label="receive_loop_shutdown",
            timeout_s=30.0,
        )

        # 各キューに終了シグナル(None)を投入
        pipeline_worker_queue.put_nowait(None)
        pipeline_enqueue_queue.put_nowait(None)

        try:
            await asyncio.wait_for(
                pipeline_worker_task,
                timeout=5.0,
            )
        except asyncio.TimeoutError:
            pipeline_worker_task.cancel()

        try:
            await asyncio.wait_for(
                pipeline_enqueue_dispatcher_task,
                timeout=5.0,
            )
        except asyncio.TimeoutError:
            pipeline_enqueue_dispatcher_task.cancel()

        turn_state.pop("pipeline_enqueue_order", None)
        turn_state.pop("pipeline_enqueue_queue_ref", None)
        turn_state.pop("pipeline_worker_queue_ref", None)

        audio_f = pipeline_io_ref.get("audio_f")
        if audio_f is not None:
            try:
                await asyncio.to_thread(audio_f.close)
            except Exception:
                pass
            pipeline_io_ref["audio_f"] = None
```

## ② 受信ループ (_receive_loop) 内のチャンク投入

pipeline_worker_queue.put_nowait — キューへのプッシュ箇所

### lines 5604-5695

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
                        # バーストによる複数create_taskを完全廃止し、単一ワーカーキューへPushのみ行う
                        pipeline_worker_queue.put_nowait((pipeline_job, int(pipeline_seq_for_job), m0_pipeline_ref_for_job))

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

## ③ ワーカーおよびディスパッチャー関数一式

_pipeline_worker_loop / _pipeline_enqueue_dispatcher_loop と順序制御ヘルパー

### lines 4290-4576

```python
def _ensure_pipeline_enqueue_order(turn_state: dict[str, Any]) -> dict[str, Any]:
    order = turn_state.get("pipeline_enqueue_order")
    if order is None:
        order = {
            "expected_push_seq": 0,
            "expected_seq": 0,
            "lock": asyncio.Lock(),
        }
        turn_state["pipeline_enqueue_order"] = order
    else:
        order.setdefault("expected_push_seq", 0)
        order.setdefault("expected_seq", 0)
        order.setdefault("lock", asyncio.Lock())
    return order


async def _await_pipeline_push_turn(
    turn_state: dict[str, Any],
    pipeline_seq: int,
) -> None:
    order = _ensure_pipeline_enqueue_order(turn_state)
    while int(order["expected_push_seq"]) != int(pipeline_seq):
        await asyncio.sleep(0.01)


async def _advance_pipeline_push_turn(
    turn_state: dict[str, Any],
    pipeline_seq: int,
) -> None:
    order = _ensure_pipeline_enqueue_order(turn_state)
    async with order["lock"]:
        if int(order["expected_push_seq"]) == int(pipeline_seq):
            order["expected_push_seq"] = int(pipeline_seq) + 1


async def _pipeline_worker_loop(
    *,
    worker_queue: asyncio.Queue,
    enqueue_queue: asyncio.Queue,
    stop_event: asyncio.Event,
    turn_state: dict[str, Any],
    pipeline_io_ref: dict[str, Any],
    inflight_sem: asyncio.Semaphore,
) -> None:
    """
    到着したすべてのチャンクの重い処理（KNN -> M0）を完全に1本ずつ直列実行する単一ワーカー。
    受信ループや他チャンクを一切ブロックせず、オーバーラップ順序を維持してディスパッチャへ供給する。
    """
    while not stop_event.is_set():
        try:
            job_pack = await asyncio.wait_for(
                worker_queue.get(),
                timeout=0.05,
            )
        except asyncio.TimeoutError:
            continue

        if job_pack is None:
            worker_queue.task_done()
            break

        job, pipeline_seq, m0_pipeline_ref = job_pack

        # セマフォの獲得とインフライトのカウントアップ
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

            # KNNフェーズの順序担保待ち合わせと実行
            await _await_pipeline_push_turn(turn_state, int(pipeline_seq))
            await asyncio.sleep(0)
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

            # M0フェーズ：グローバルロック競合を回避するためここで直列に実行される
            if (
                bool(job.m0_inmemory)
                and m0_pipeline_ref is not None
                and job.mouth_obj_ref is not None
            ):
                await asyncio.sleep(0)
                # P0: m0_until_t1_cap=False を徹底し、空振りとm0_ms=0量産を破壊する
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

                # M0未生成かつ再生PCMがある場合はブロック扱いとする
                if m0_chunks == 0 and effective_playback:
                    enqueue_blocked = True
            elif effective_playback and bool(job.m0_inmemory):
                enqueue_blocked = True
                png_verified = False

            # 再生ディスパッチャへジョブを転送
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
            # エラー時もスタック防止のためダミーアイテムを投入して進める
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
            worker_queue.task_done()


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

## ④ レスポンス境界・Server VAD 処理

clear_queue / reset_m0_chunks / wait_tail_drain / 境界制御

### lines 852-864

```python
def _server_vad_finalize_response_state(
    *,
    turn_state: dict[str, Any],
    reason: str,
    now_perf: float,
) -> dict[str, Any]:
    response_index = _server_vad_get_response_index(turn_state)

    _close_audio_playback_epoch(
        turn_state,
        response_index=int(response_index),
        source=str(reason),
    )
```

### lines 2632-2645

```python
def _close_audio_playback_epoch(
    turn_state: dict[str, Any],
    *,
    response_index: int,
    source: str,
) -> None:
    turn_state["audio_playback_accept_epoch"] = _AUDIO_PLAYBACK_EPOCH_GAP
    print(
        "[audio_player][playback_epoch_close]",
        f"response={int(response_index)}",
        f"accept_epoch={_AUDIO_PLAYBACK_EPOCH_GAP}",
        f"source={source}",
        flush=True,
    )
```

### lines 2709-2791

```python
def _sync_response_boundary_playback(
    *,
    turn_state: dict[str, Any],
    response_index: int,
    player_response: dict[str, Any] | None,
    reset_m0_chunks: bool = True,
) -> None:
    ref = turn_state.get("audio_playback_state_ref")
    if ref is None:
        return

    step_ms = int(turn_state.get("step_ms", 40))
    mouth_frame_start = int(
        turn_state.get("server_vad_response_mouth_frame_start", 0)
    )
    playback_origin_ms = int(mouth_frame_start * step_ms)

    played_samples = 0
    if player_response is not None:
        played_samples = int(
            player_response.get("played_samples", 0)
        )
        _update_audio_playback_state_ref(ref, player_response)
    else:
        with ref["lock"]:
            played_samples = int(ref.get("played_samples", 0))

    _sync_set_response_playback_origin(
        ref,
        playback_origin_ms=playback_origin_ms,
        response_index=int(response_index),
        played_samples=played_samples,
        reset_m0_chunks=bool(reset_m0_chunks),
    )


async def _maybe_preemptive_clear_audio_player_gap(
    turn_state: dict[str, Any],
    *,
    response_index: int,
    source: str,
) -> None:
    response_count = int(
        turn_state.get("server_vad_response_count", 0)
    )
    response_target = int(
        turn_state.get("server_vad_response_target", 1)
    )

    if response_count >= response_target:
        return

    audio_player_proc = turn_state.get("audio_player_proc")
    if audio_player_proc is None:
        print(
            "[audio_player][gap_preemptive_rebuffer_skip]",
            "proc=None",
            f"response={response_index}",
            f"source={source}",
            flush=True,
        )
        return

    cleared = await asyncio.to_thread(
        _clear_audio_player_queue,
        audio_player_proc=audio_player_proc,
        audio_playback_state_ref=turn_state.get(
            "audio_playback_state_ref"
        ),
        wait_tail_drain=True,
        drain_label=(
            f"gap_preemptive_r{int(response_index)}_{source}"
        ),
    )
    print(
        "[audio_player][gap_preemptive_rebuffer]",
        f"response={response_index}",
        f"source={source}",
        f"count={response_count}",
        f"target={response_target}",
        f"cleared={cleared is not None}",
        flush=True,
    )
```

### lines 1870-2019

```python
            # --- [ADD Phase10 Server VAD Step3A.2] ---
            # turn_completeが届かない場合でも、
            # 最後のAI音声chunkから一定時間無通信なら、
            # 現応答の終了としてmic reopenを予約する。
            if (
                server_vad_turn_state is not None
                and mic_gate_ref is not None
            ):
                response_active = bool(
                    server_vad_turn_state.get(
                        "server_vad_ai_response_active",
                        False,
                    )
                )

                response_already_counted = bool(
                    server_vad_turn_state.get(
                        "server_vad_response_counted_for_current_audio",
                        False,
                    )
                )

                reopen_pending = bool(
                    server_vad_turn_state.get(
                        "server_vad_mic_reopen_pending",
                        False,
                    )
                )

                last_audio_perf = server_vad_turn_state.get(
                    "last_audio_perf"
                )

                if (
                    response_active
                    and not response_already_counted
                    and not reopen_pending
                    and last_audio_perf is not None
                ):
                    audio_idle_s = (
                        now_perf - float(last_audio_perf)
                    )

                    if audio_idle_s >= float(
                        server_vad_audio_idle_end_s
                    ):
                        pipeline_inflight = int(
                            server_vad_turn_state.get(
                                "pipeline_inflight",
                                0,
                            )
                        )
                        # ワーカー内の待機ジョブや処理中のジョブ合計数を正確に取得
                        worker_queue_ref = server_vad_turn_state.get("pipeline_worker_queue_ref")
                        enqueue_queue_ref = server_vad_turn_state.get("pipeline_enqueue_queue_ref")

                        w_qsize = worker_queue_ref.qsize() if worker_queue_ref is not None else 0
                        e_qsize = enqueue_queue_ref.qsize() if enqueue_queue_ref is not None else 0

                        total_backlog_inflight = pipeline_inflight + w_qsize + e_qsize

                        # インフライト判定をバックログ全体を考慮した形に連携・適正化
                        if total_backlog_inflight > 0:
                            print(
                                "[sync][pipeline][IDLE_DEFER]",
                                f"inflight={total_backlog_inflight}",
                                f"audio_idle_s={audio_idle_s:.3f}",
                                flush=True,
                            )
                        else:
                            response_count = int(
                                server_vad_turn_state.get(
                                    "server_vad_response_count",
                                    0,
                                )
                            ) + 1

                            response_index = (
                                _server_vad_get_response_index(
                                    server_vad_turn_state
                                )
                            )

                            server_vad_turn_state[
                                "server_vad_response_count"
                            ] = response_count
                            server_vad_turn_state[
                                "server_vad_response_counted_for_current_audio"
                            ] = True
                            server_vad_turn_state[
                                "server_vad_ai_response_active"
                            ] = False

                            _server_vad_finalize_response_state(
                                turn_state=server_vad_turn_state,
                                reason="audio_idle_fallback",
                                now_perf=now_perf,
                            )

                            reopen_delay_s = 1.0
                            reopen_at = (
                                time.perf_counter()
                                + reopen_delay_s
                            )

                            mic_gate_ref["value"] = "mute"

                            server_vad_turn_state[
                                "server_vad_mic_reopen_pending"
                            ] = True
                            server_vad_turn_state[
                                "server_vad_mic_reopen_at"
                            ] = reopen_at

                            print(
                                "[server_vad][AUDIO_IDLE_RESPONSE_END_FALLBACK]",
                                f"response={response_index}",
                                f"audio_idle_s={audio_idle_s:.3f}",

                                f"idle_threshold_s="
                                f"{float(server_vad_audio_idle_end_s):.3f}",
                                f"count={response_count}",
                                f"target="
                                f"{int(server_vad_turn_state.get('server_vad_response_target', 1))}",
                                flush=True,
                            )

                            print(
                                "[server_vad][RESPONSE_COUNT]",
                                f"count={response_count}",
                                f"target="
                                f"{int(server_vad_turn_state.get('server_vad_response_target', 1))}",
                                "source=audio_idle_fallback",
                                flush=True,
                            )

                            print(
                                "[server_vad][MIC_REOPEN_SCHEDULED]",
                                "reason=audio_idle_fallback",
                                f"active_turn="
                                f"{server_vad_turn_state.get('active_turn')}",
                                f"delay_s={reopen_delay_s:.3f}",
                                flush=True,
                            )

                            await _maybe_preemptive_clear_audio_player_gap(
                                server_vad_turn_state,
                                response_index=int(response_index),
                                source="audio_idle_fallback",
                            )
```

### lines 5353-5439

```python
                        # --- [ADD Phase10 Server VAD Step2] ---
                        if (
                            bool(server_vad_mode)
                            and server_vad_mic_gate_ref is not None
                            and not bool(
                                turn_state.get(
                                    "server_vad_ai_response_active",
                                    False,
                                )
                            )
                        ):
                            response_index = (
                                _server_vad_begin_response_state(
                                    turn_state=turn_state,
                                    now_perf=now,
                                    source="first_audio_chunk",
                                )
                            )

                            if response_index >= 2:
                                drop_initial_audio_bytes_remaining = 0
                                audio_player_proc = turn_state.get(
                                    "audio_player_proc"
                                )
                                clear_res = await asyncio.to_thread(
                                    _clear_audio_player_queue,
                                    audio_player_proc=audio_player_proc,
                                    audio_playback_state_ref=turn_state.get(
                                        "audio_playback_state_ref"
                                    ),
                                    wait_tail_drain=True,
                                    drain_label=(
                                        "response_boundary_r"
                                        f"{int(response_index)}"
                                    ),
                                )
                                _sync_response_boundary_playback(
                                    turn_state=turn_state,
                                    response_index=int(response_index),
                                    player_response=clear_res,
                                )
                                print(
                                    "[audio_player]"
                                    "[response_boundary_rebuffer]",
                                    f"response={response_index}",
                                    f"cleared={clear_res is not None}",
                                    flush=True,
                                )
                                if (
                                    bool(m0_inmemory_active)
                                    and isinstance(
                                        m0_pipeline_ref_active,
                                        dict,
                                    )
                                    and mouth_obj_ref_active is not None
                                ):
                                    await asyncio.to_thread(
                                        _m0_pipeline_burst_at_boundary_sync,
                                        m0_pipeline_ref=m0_pipeline_ref_active,
                                        mouth_obj_ref=mouth_obj_ref_active,
                                        audio_playback_state_ref=turn_state.get(
                                            "audio_playback_state_ref"
                                        ),
                                        live_emo_id_getter=turn_state.get(
                                            "live_emo_id_getter"
                                        ),
                                        live_emo_events_getter=turn_state.get(
                                            "live_emo_events_getter"
                                        ),
                                        response_index=int(response_index),
                                        hang_timeout_ms=int(_M0_PIPELINE_HANG_TIMEOUT_MS),
                                    )
                            elif response_index == 1:
                                audio_player_proc = turn_state.get(
                                    "audio_player_proc"
                                )
                                if audio_player_proc is not None:
                                    status_res = await asyncio.to_thread(
                                        _get_audio_player_status,
                                        audio_player_proc=audio_player_proc,
                                    )
                                    _sync_response_boundary_playback(
                                        turn_state=turn_state,
                                        response_index=1,
                                        player_response=status_res,
                                        reset_m0_chunks=False,
                                    )
```

### lines 5747-5866

```python
                    if (
                        bool(server_vad_mode)
                        and response_end_reason is not None
                    ):
                        response_already_counted = bool(
                            turn_state.get(
                                "server_vad_response_counted_for_current_audio",
                                False,
                            )
                        )

                        if not response_already_counted:
                            response_count = int(
                                turn_state.get(
                                    "server_vad_response_count",
                                    0,
                                )
                            ) + 1

                            turn_state[
                                "server_vad_response_count"
                            ] = response_count
                            turn_state[
                                "server_vad_response_counted_for_current_audio"
                            ] = True

                            print(
                                "[server_vad][RESPONSE_COUNT]",
                                f"count={response_count}",
                                f"target="
                                f"{int(turn_state.get('server_vad_response_target', 1))}",
                                f"source={response_end_reason}",
                                flush=True,
                            )

                        else:
                            print(
                                "[server_vad][RESPONSE_COUNT_DUPLICATE_IGNORED]",
                                f"reason={response_end_reason}",
                                f"count="
                                f"{int(turn_state.get('server_vad_response_count', 0))}",
                                flush=True,
                            )

                        response_index = (
                            _server_vad_get_response_index(
                                turn_state
                            )
                        )

                        if not response_already_counted:
                            await _wait_pipeline_drain(
                                turn_state,
                                label=(
                                    f"response_end_{response_end_reason}"
                                ),
                            )
                            _server_vad_finalize_response_state(
                                turn_state=turn_state,
                                reason=response_end_reason,
                                now_perf=time.perf_counter(),
                            )

                        print(
                            "[server_vad][AI_RESPONSE_END]",
                            f"response={response_index}",
                            f"reason={response_end_reason}",
                            f"active_turn={turn_state.get('active_turn')}",
                            f"response_count="
                            f"{int(turn_state.get('server_vad_response_count', 0))}",
                            f"already_counted={response_already_counted}",
                            f"auto_mic_muted="
                            f"{bool(turn_state.get('server_vad_auto_mic_muted', False))}",
                            flush=True,
                        )


                        if (
                            server_vad_mic_gate_ref is not None
                            and bool(
                                turn_state.get(
                                    "server_vad_auto_mic_muted",
                                    False,
                                )
                            )
                            and not bool(
                                turn_state.get(
                                    "server_vad_mic_reopen_pending",
                                    False,
                                )
                            )
                        ):
                            reopen_delay_s = 1.0
                            reopen_at = (
                                time.perf_counter()
                                + reopen_delay_s
                            )

                            server_vad_mic_gate_ref["value"] = "mute"

                            turn_state[
                                "server_vad_mic_reopen_pending"
                            ] = True
                            turn_state[
                                "server_vad_mic_reopen_at"
                            ] = reopen_at

                            print(
                                "[server_vad][MIC_REOPEN_SCHEDULED]",
                                f"reason={response_end_reason}",
                                f"active_turn={turn_state.get('active_turn')}",
                                f"delay_s={reopen_delay_s:.3f}",
                                flush=True,
                            )

                            await _maybe_preemptive_clear_audio_player_gap(
                                turn_state,
                                response_index=int(response_index),
                                source=str(response_end_reason),
                            )
```
