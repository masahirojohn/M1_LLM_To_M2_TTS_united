# gemini5.md — run_mic_input_obs_realtime_session_loop.py 抜粋

> ソース: `scripts/live_runtime/run_mic_input_obs_realtime_session_loop.py`
> 作成目的: P0対策（queue_wait_ms 可視化・境界 m0_skipped 解消）用コード抜粋
> ソースファイル自体は未変更

> 注: 現行コードに `_pipeline_worker_loop` は存在しない。到着ごとの非同期タスクは `_process_pipeline_chunk_task` が担う。

## ① パイプライン・キュー・セマフォ — グローバル定数・dataclass・inflight/queue ヘルパー・初期化・終了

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

### lines 4063-4109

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

### lines 4274-4306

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
```

### lines 4985-5013

```python
    pipeline_io_ref: dict[str, Any] = {
        "ctx_id": None,
        "audio_f": None,
        "lock": asyncio.Lock(),
        "file_io_lock": Lock(),
    }
    turn_state["pipeline_inflight"] = 0
    turn_state["stop_event_ref"] = stop_event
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

### lines 6032-6067

```python
    finally:
        # 受信ループ終了時のクリーンアップとDrain
        await _wait_pipeline_drain(
            turn_state,
            label="receive_loop_shutdown",
            timeout_s=30.0,
        )

        # 稼働中のアクティブタスクの完了を待機、または安全にキャンセル
        if pipeline_active_tasks:
            pending_tasks = [t for t in pipeline_active_tasks if not t.done()]
            if pending_tasks:
                try:
                    await asyncio.wait_for(
                        asyncio.gather(*pending_tasks, return_exceptions=True),
                        timeout=5.0,
                    )
                except asyncio.TimeoutError:
                    for t in pending_tasks:
                        if not t.done():
                            t.cancel()

        # ディスパッチャキューに終了シグナルを投入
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
        turn_state.pop("pipeline_worker_queue_ref", None)
```

## ② パイプライン worker / dispatcher

注: `_pipeline_worker_loop` は未存在。図A 相当の `_process_pipeline_chunk_task` を含む。

### lines 4309-4456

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
            await _advance_pipeline_push_turn(turn_state, int(pipeline_seq))

        await asyncio.sleep(0)
        emitted = int(push_knn_result.get("emitted", 0))
        frames_n = int(push_knn_result.get("frames_n", 0))
        knn_ms = float(push_knn_result.get("knn_ms", 0.0))
        effective_playback = push_knn_result.get("effective_playback") or b""
        enqueue_timeline_end_ms = int(push_knn_result.get("enqueue_timeline_end_ms", 0))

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
            enqueue_timeline_end_ms = int(m0_result.get("enqueue_timeline_end_ms", 0))

            # 【第1段階修正】M0の枚数不足やタイムライン判定の成否にかかわらず、
            # 音声（effective_playback）が存在するなら絶対にエンキューをブロック（遮断）しない。
            if m0_chunks == 0 and effective_playback:
                enqueue_blocked = False
        elif effective_playback and bool(job.m0_inmemory):
            enqueue_blocked = False
            png_verified = False

        turn_state["pipeline_continuous_errors"] = 0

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

### lines 4457-4572

```python
async def _pipeline_enqueue_dispatcher_loop(
    *,
    enqueue_queue: asyncio.Queue,
    stop_event: asyncio.Event,
    turn_state: dict[str, Any],
) -> None:
    while not stop_event.is_set():
        try:
            item = await asyncio.wait_for(enqueue_queue.get(), timeout=0.05)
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
                print(
                    "[sync][pipeline_chunk][ENQUEUE_BLOCKED]",
                    f"chunk_idx={int(item.job.playback_chunk_idx)}",
                    f"pipeline_seq={int(item.pipeline_seq)}",
                    f"enqueue_timeline_end_ms={int(item.enqueue_timeline_end_ms)}",
                    flush=True,
                )
        finally:
            async with order["lock"]:
                if int(order["expected_seq"]) == int(item.pipeline_seq):
                    order["expected_seq"] = int(item.pipeline_seq) + 1
            enqueue_ms = (time.perf_counter() - t_enqueue0) * 1000.0
            total_ms = (time.perf_counter() - item.t_pipeline0) * 1000.0

            # 【第1段階】純粋なキュー滞留時間を算出
            queue_wait_ms = total_ms - float(item.knn_ms) - float(item.m0_ms) - enqueue_ms
            if queue_wait_ms < 0.0:
                queue_wait_ms = 0.0

            # メトリクスを常に標準出力へ焼き付ける
            print(
                "[sync][pipeline_chunk][metrics]",
                f"pipeline_seq={int(item.pipeline_seq)}",
                f"chunk_idx={int(item.job.playback_chunk_idx)}",
                f"knn_ms={item.knn_ms:.1f}",
                f"m0_ms={item.m0_ms:.1f}",
                f"enqueue_ms={enqueue_ms:.1f}",
                f"queue_wait_ms={queue_wait_ms:.1f}",
                f"total_ms={total_ms:.1f}",
                flush=True,
            )

            try:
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
                    queue_wait_ms=float(queue_wait_ms),
                )
            except TypeError:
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

## ③ _send_mic_once — Server VAD / Idle 周辺（関数全体）

### lines 1676-2390

```python
async def _send_mic_once(

    *,
    session: Any,
    duration_s: float,
    input_sr: int,
    chunk_ms: int,
    device: int | str | None = None,
    stop_event: asyncio.Event | None = None,
    mic_gate_ref: dict[str, str] | None = None,

    # --- [ADD Phase10 STEP3] user speech VAD end ---
    mic_vad_end_enabled: bool = False,
    mic_vad_rms_threshold: float = 0.015,
    mic_vad_end_rms_threshold: float | None = None,
    mic_vad_min_voice_ms: int = 200,
    mic_vad_silence_ms: int = 700,
    mic_vad_min_listen_ms: int = 800,
    mic_vad_debug: bool = False,

    # --- [ADD Phase10 STEP3.5] noise gate ---
    mic_noise_gate_enabled: bool = False,
    mic_noise_gate_threshold: float | None = None,

    # --- [ADD Phase10 Server VAD Step2.2 / Step3A / Step3A.2] ---
    server_vad_turn_state: dict[str, Any] | None = None,
    server_vad_response_target: int = 0,
    server_vad_audio_idle_end_s: float = 1.5,
) -> int:

    try:
        import numpy as np
        import sounddevice as sd
    except Exception as e:
        raise RuntimeError("sounddevice / numpy required") from e

    block_samples = int(input_sr * chunk_ms / 1000.0)
    total_blocks = max(1, int((duration_s * 1000.0) / chunk_ms))

    # --- [ADD Phase10 Server VAD Step3A.1] ---
    # PCM16 monoなので、1sample=2bytes。
    silence_chunk_bytes = b"\x00" * (block_samples * 2)

    # callbackの一時停止を検出する待機時間。
    # 40ms chunkの5倍を基本とし、最低200ms待つ。
    mic_chunk_wait_timeout_s = max(
        0.2,
        float(chunk_ms) / 1000.0 * 5.0,
    )

    duration_limit_s = max(
        0.001,
        float(duration_s),
    )

    # --- [ADD Phase10 STEP3] VAD counters ---
    # chunk時間は input_sr / block_samples から実測計算する
    actual_chunk_ms = (
        block_samples / float(input_sr) * 1000.0
        if input_sr > 0
        else float(chunk_ms)
    )

    min_voice_blocks = max(
        1,
        int(round(float(mic_vad_min_voice_ms) / actual_chunk_ms)),
    )

    silence_blocks_limit = max(
        1,
        int(round(float(mic_vad_silence_ms) / actual_chunk_ms)),
    )

    min_listen_blocks = max(
        1,
        int(round(float(mic_vad_min_listen_ms) / actual_chunk_ms)),
    )

    voice_blocks = 0
    silence_blocks = 0
    has_spoken = False

    vad_start_threshold = float(mic_vad_rms_threshold)
    vad_end_threshold = (
        float(mic_vad_end_rms_threshold)
        if mic_vad_end_rms_threshold is not None
        else vad_start_threshold
    )

    if mic_vad_debug:
        print(
            "[mic_vad][INIT]",
            f"chunk_ms={actual_chunk_ms:.2f}",
            f"voice_blocks={min_voice_blocks}",
            f"silence_blocks={silence_blocks_limit}",
            f"min_listen_blocks={min_listen_blocks}",
            f"start_threshold={vad_start_threshold:.5f}",
            f"end_threshold={vad_end_threshold:.5f}",
            flush=True,
        )

    q: asyncio.Queue[bytes] = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def callback(indata: Any, frames: int, time_info: Any, status: Any) -> None:
        x = indata[:, 0]
        x = np.clip(x, -1.0, 1.0)
        pcm = (x * 32767.0).astype(np.int16).tobytes()
        loop.call_soon_threadsafe(q.put_nowait, pcm)

    sent_bytes = 0
    t0 = time.perf_counter()

    # --- [ADD Phase10 Server VAD Step2] ---
    last_logged_mic_gate_state: str | None = None

    print(
        "[mic_send][BEGIN]",
        f"duration_s={float(duration_s):.3f}",
        f"chunk_ms={int(chunk_ms)}",
        f"device={device}",
        flush=True,
    )

    input_device = device
    if input_device is not None:
        try:
            input_device = int(input_device)
        except (TypeError, ValueError):
            input_device = str(input_device)

    with sd.InputStream(
        samplerate=int(input_sr),
        channels=1,
        dtype="float32",
        blocksize=block_samples,
        callback=callback,
        device=input_device,
    ):
        i = 0

        while True:
            now_perf = time.perf_counter()
            elapsed_s = now_perf - t0

            # --- [ADD Phase10 Server VAD Step3A.1] ---
            source_timeout_fallback = False

            # --- [RESTORE Server VAD Step3B.2A] ---
            if (
                server_vad_turn_state is not None
                and mic_gate_ref is not None
                and bool(
                    server_vad_turn_state.get(
                        "server_vad_mic_reopen_pending",
                        False,
                    )
                )
            ):
                reopen_at = server_vad_turn_state.get(
                    "server_vad_mic_reopen_at"
                )

                if (
                    reopen_at is not None
                    and now_perf >= float(reopen_at)
                ):
                    current_gate = str(
                        mic_gate_ref.get(
                            "value",
                            "open",
                        )
                    ).strip().lower()

                    if current_gate == "mute":
                        mic_gate_ref["value"] = "open"

                    server_vad_turn_state[
                        "server_vad_mic_reopen_pending"
                    ] = False
                    server_vad_turn_state[
                        "server_vad_mic_reopen_at"
                    ] = None
                    server_vad_turn_state[
                        "server_vad_auto_mic_muted"
                    ] = False

                    print(
                        "[server_vad][MIC_GATE_OPEN_AFTER_GRACE]",
                        f"elapsed_s={elapsed_s:.3f}",
                        f"previous_state={current_gate}",
                        flush=True,
                    )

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

            # --- [ADD Phase10 Server VAD Step3A] ---
            if (
                server_vad_turn_state is not None
                and int(server_vad_response_target) > 0
            ):
                response_count = int(
                    server_vad_turn_state.get(
                        "server_vad_response_count",
                        0,
                    )
                )

                response_active = bool(
                    server_vad_turn_state.get(
                        "server_vad_ai_response_active",
                        False,
                    )
                )

                reopen_pending = bool(
                    server_vad_turn_state.get(
                        "server_vad_mic_reopen_pending",
                        False,
                    )
                )

                if (
                    response_count >= int(server_vad_response_target)
                    and not response_active
                    and not reopen_pending
                ):
                    print(
                        "[server_vad][RESPONSE_TARGET_REACHED]",
                        f"count={response_count}",
                        f"target={int(server_vad_response_target)}",
                        f"elapsed_s={elapsed_s:.3f}",
                        f"chunk_index={i}",
                        flush=True,
                    )
                    break

            if elapsed_s >= duration_limit_s:
                print(
                    "[mic_send][DURATION_LIMIT]",
                    f"elapsed_s={elapsed_s:.3f}",
                    f"duration_limit_s={duration_limit_s:.3f}",
                    f"chunk_index={i}",
                    flush=True,
                )
                break

            if stop_event is not None and stop_event.is_set():
                print(
                    "[mic_send][CUT_IN_STOP]",
                    f"i={i}",
                    f"elapsed_s={time.perf_counter() - t0:.3f}",
                    flush=True,
                )
                break

            try:
                chunk = await asyncio.wait_for(
                    q.get(),
                    timeout=mic_chunk_wait_timeout_s,
                )

            except asyncio.TimeoutError:
                current_gate_state = (
                    str(
                        mic_gate_ref.get("value", "open")
                    ).strip().lower()
                    if mic_gate_ref is not None
                    else "open"
                )

                if current_gate_state == "mute":
                    reopen_pending = bool(
                        server_vad_turn_state is not None
                        and server_vad_turn_state.get(
                            "server_vad_mic_reopen_pending",
                            False,
                        )
                    )

                    reopen_remaining_s: float | None = None

                    if (
                        reopen_pending
                        and server_vad_turn_state is not None
                    ):
                        reopen_at = server_vad_turn_state.get(
                            "server_vad_mic_reopen_at"
                        )

                        if reopen_at is not None:
                            reopen_remaining_s = max(
                                0.0,
                                float(reopen_at)
                                - time.perf_counter(),
                            )

                    print(
                        "[mic_send][MUTED_SOURCE_TIMEOUT_FALLBACK]",
                        f"i={i}",
                        f"bytes={len(silence_chunk_bytes)}",
                        f"wait_timeout_s={mic_chunk_wait_timeout_s:.3f}",
                        f"elapsed_s={time.perf_counter() - t0:.3f}",
                        f"reopen_pending={reopen_pending}",
                        (
                            f"reopen_remaining_s="
                            f"{reopen_remaining_s:.3f}"
                            if reopen_remaining_s is not None
                            else "reopen_remaining_s=None"
                        ),
                        flush=True,
                    )

                    # callbackから入力が来なくても、
                    # Live APIのaudio streamを終了させない。
                    #
                    # この後の共通送信処理へ進み、
                    # 無音PCMをsend_realtime_inputする。
                    source_timeout_fallback = True
                    chunk = silence_chunk_bytes

                else:
                    print(
                        f"[session_loop][WARN] mic chunk timeout "
                        f"i={i} total_blocks={total_blocks}; "
                        f"gate={current_gate_state}; "
                        f"stop sending mic audio",
                        flush=True,
                    )
                    break

            # --- [ADD Phase10 STEP3] mic VAD end detection ---
            if mic_vad_end_enabled:
                samples = np.frombuffer(chunk, dtype=np.int16)

                if samples.size > 0:
                    rms = float(
                        np.sqrt(
                            np.mean(
                                (samples.astype(np.float32) / 32768.0) ** 2
                            )
                        )
                    )
                else:
                    rms = 0.0

                if not has_spoken:
                    is_start_voice = rms >= vad_start_threshold

                    if is_start_voice:
                        voice_blocks += 1

                        if voice_blocks >= min_voice_blocks:
                            has_spoken = True
                            silence_blocks = 0

                            if mic_vad_debug:
                                print(
                                    "[mic_vad][VOICE_START]",
                                    f"i={i}",
                                    f"rms={rms:.5f}",
                                    f"start_threshold={vad_start_threshold:.5f}",
                                    flush=True,
                                )
                    else:
                        voice_blocks = 0

                else:
                    is_end_voice = rms >= vad_end_threshold

                    if is_end_voice:
                        if mic_vad_debug and silence_blocks > 0:
                            print(
                                "[mic_vad][SILENCE_RESET]",
                                f"i={i}",
                                f"rms={rms:.5f}",
                                f"end_threshold={vad_end_threshold:.5f}",
                                f"silence_blocks={silence_blocks}/{silence_blocks_limit}",
                                flush=True,
                            )

                        silence_blocks = 0
                    else:
                        silence_blocks += 1

                        if mic_vad_debug and (
                            silence_blocks == 1
                            or silence_blocks % 5 == 0
                            or silence_blocks >= silence_blocks_limit
                        ):
                            print(
                                "[mic_vad][SILENCE]",
                                f"i={i}",
                                f"rms={rms:.5f}",
                                f"end_threshold={vad_end_threshold:.5f}",
                                f"silence_blocks={silence_blocks}/{silence_blocks_limit}",
                                f"min_listen_ok={i >= min_listen_blocks}",
                                flush=True,
                            )

                    if (
                        i >= min_listen_blocks
                        and silence_blocks >= silence_blocks_limit
                    ):
                        if mic_vad_debug:
                            print(
                                "[mic_vad][END]",
                                f"i={i}",
                                f"rms={rms:.5f}",
                                f"end_threshold={vad_end_threshold:.5f}",
                                flush=True,
                            )

                        break

            if stop_event is not None and stop_event.is_set():
                print(
                    "[mic_send][CUT_IN_STOP_BEFORE_SEND]",
                    f"i={i}",
                    f"elapsed_s={time.perf_counter() - t0:.3f}",
                    flush=True,
                )
                break

            mic_gate_state = (
                str(mic_gate_ref.get("value", "open")).strip().lower()
                if mic_gate_ref is not None
                else "open"
            )

            gate_state_changed = (
                mic_gate_state != last_logged_mic_gate_state
            )

            if gate_state_changed:
                print(
                    "[mic_send][GATE_STATE]",
                    f"i={i}",
                    f"state={mic_gate_state}",
                    f"elapsed_s={time.perf_counter() - t0:.3f}",
                    flush=True,
                )
                last_logged_mic_gate_state = mic_gate_state

            # --- [CHANGE Phase10 Server VAD Step2.3] ---
            # Live API側のaudio streamを途切れさせない。
            #
            # open:
            #   実マイクPCMを送信
            #
            # mute:
            #   同じbyte数の無音PCMを40ms周期で送信
            send_chunk = chunk

            if mic_gate_state == "mute":
                send_chunk = b"\x00" * len(chunk)

                if gate_state_changed or i % 25 == 0:
                    print(
                        "[mic_send][SILENCE_CHUNK]",
                        f"i={i}",
                        f"bytes={len(send_chunk)}",
                        f"elapsed_s={time.perf_counter() - t0:.3f}",
                        flush=True,
                    )

            # --- [ADD Phase10 STEP3.5] noise gate before sending to Live API ---
            if (
                mic_noise_gate_enabled
                and mic_gate_state != "mute"
            ):
                gate_threshold = (
                    float(mic_noise_gate_threshold)
                    if mic_noise_gate_threshold is not None
                    else float(mic_vad_rms_threshold)
                )

                samples_for_gate = np.frombuffer(
                    chunk,
                    dtype=np.int16,
                )

                if samples_for_gate.size > 0:
                    gate_rms = float(
                        np.sqrt(
                            np.mean(
                                (
                                    samples_for_gate.astype(np.float32)
                                    / 32768.0
                                ) ** 2
                            )
                        )
                    )
                else:
                    gate_rms = 0.0

                if gate_rms < gate_threshold:
                    send_chunk = b"\x00" * len(chunk)

                    if mic_vad_debug and i % 25 == 0:
                        print(
                            "[mic_noise_gate][ZERO]",
                            f"i={i}",
                            f"rms={gate_rms:.5f}",
                            f"thr={gate_threshold:.5f}",
                            flush=True,
                        )

            await _live_api_send_with_diagnostics(
                operation="mic_pcm_send",
                send_coro=session.send_realtime_input(
                    audio=types.Blob(
                        data=send_chunk,
                        mime_type=f"audio/pcm;rate={int(input_sr)}",
                    )
                ),
                context={
                    "chunk_index": i,
                    "bytes": len(send_chunk),
                    "input_sr": int(input_sr),
                    "elapsed_s": round(time.perf_counter() - t0, 6),
                    "mic_gate_state": mic_gate_state,
                    "payload_type": (
                        "silence_source_timeout"
                        if source_timeout_fallback
                        else (
                            "silence"
                            if mic_gate_state == "mute"
                            else "mic"
                        )
                    ),
                },
                # PCMは失敗時だけLIVE_API_SEND_ERRORを出す。
                log_begin=False,
                log_success=False,
            )
            sent_bytes += len(send_chunk)



            if source_timeout_fallback:
                payload_type = "silence_source_timeout"
            elif mic_gate_state == "mute":
                payload_type = "silence"
            else:
                payload_type = "mic"

            print(
                "[mic_send][CHUNK]",
                f"i={i}",
                f"bytes={len(send_chunk)}",
                f"payload={payload_type}",
                f"elapsed_s={time.perf_counter() - t0:.3f}",
                flush=True,
            )

            i += 1

    print(
        "[mic_send][DONE]",
        f"sent_bytes={sent_bytes}",
        f"elapsed_s={time.perf_counter() - t0:.3f}",
        flush=True,
    )

    return sent_bytes
```
