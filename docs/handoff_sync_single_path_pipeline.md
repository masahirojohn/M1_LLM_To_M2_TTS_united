# 引き継ぎ — 同期一本道パイプライン refactor（2026-07-20）

> **本丸**: fast/slow 非同期分離を廃止し、**PCM → push → KNN（同期）→ M0（同期・完了待ち）→ player enqueue** の一本道に置き換える。  
> **S1 Pass 目標**: server VAD target=4、`--no-fast_inmemory` で R4 全長リップシンクフリーズなし + 主観 OK。

---

## 0. 開発の絶対原則（必読）

リポジトリルート **`.cursorrules`** を必ず読む（6 節: ジッターバッファー / **同期一本道** / receive 非同期 / tail / **audio_ms SSOT** / パイプライン連鎖）。

**設計の核心**

```
PCM 到着 → push → KNN（同期）→ M0 描画（同期・完了待ち）→ player enqueue
```

- **fast_worker / slow_worker による非同期分離は禁止**（廃止対象）
- **player enqueue は KNN/M0 の後**のみ
- `generation_complete` = 入力終了マーカーのみ。**clear_queue / ループ停止 / tail_drain 禁止**
- SSOT 不変: `played_samples` → `player_local_ms` / `audio_ms` = 共通 ID

**スタック対策（唯一の例外バイパス）**

- M0 完了待ち **タイムアウト ~40ms**
- 正常時: KNN/M0 は数 ms〜十数 ms
- 異常時: `mouth_closed` ダミー付与 → **音声だけ player enqueue**（音声ブチ切り防止）

---

## 1. 背景 — なぜ log パッチではなく refactor か

### 現象（S1: server VAD target=4, `--no-fast_inmemory`）

| ログ | 主観 |
|------|------|
| **155534** | R1–R4 Pass（P0 のみ）— ベースライン |
| 163126 | P1-A 後 R4 悪化 |
| **213323** | P1-A revert 後、R1–R3 + R4 前半 OK、**R4 途中（player_local≈1640ms〜）フリーズ** |
| **223356** | mouth_stall / tail_drain 計測追加後、R1–R3 OK、**R4 音声 OK・口形フリーズ** |

### 213323 の構造的原因（Layer 1 = audio_ms 照合失敗）

```
[knn_inmemory] frames=320  ← 最後の mouth 更新
mouth_frames_n=320 固定のまま player_local_ms=1640 → 3860+ へ進行
rendered_chunk 11→31、target_chunk 17→34、supply_gap 400→560ms
[AI_GENERATION_COMPLETE] response=4  （この後も player は jitter から再生継続）
```

- **音声（player）** は jitter バッファーから再生継続 → audio_ms ID は進む
- **mouth（KNN）** は frame=320 で更新停止 → audio_ms=T の mouth が存在しない
- **M0** は stale mouth で PNG 描画 → 口形変化なし
- **virtualcam** は supply_gap 拡大 → SSOT 照合失敗

### 223356 で判明した追加事実（分析修正）

- 「KNN が 2330ms で止まった」は **誤り**。R4 終了時点で cumulative mouth frames ≈354（~4560ms 相当）は存在。
- 真因は **パイプライン順序**: player が KNN/M0 より先に enqueue され、`generation_complete` 後に mouth 更新が止まる一方 player は jitter tail を再生。
- M0 が遅いのではなく **M0 PNG / virtualcam が audio_ms に追従できていない**（supply_gap ~760ms、target_chunk vs rendered_chunk gap ~7）。

### 結論

extend / tail_drain / generation_complete 後 drain は **対症療法**。`.cursorrules` §2 の **同期一本道** で根本解決する。

---

## 2. 現行コード — 廃止・変更対象

### 2.1 fast/slow 非同期分離（廃止対象）

| シンボル | ファイル | 行目（目安） | 役割 |
|----------|----------|--------------|------|
| `_process_audio_fast_queue_worker` | `run_mic_input_obs_realtime_session_loop.py` | ~4321 | push + **player 先行 enqueue** |
| `_process_audio_slow_queue_worker` | 同上 | ~4282 | KNN incremental（別 queue） |
| `_process_audio_chunk_fast_sync` | 同上 | ~4140 | push_pcm / archive |
| `_process_audio_chunk_slow_sync` | 同上 | ~4180 | KNN |
| `audio_fast_queue` / `audio_slow_queue` | 同上 | ~4558 | 2 本 queue |
| fast worker 内 `audio_direct_enqueue` | 同上 | ~4414–4462 | **KNN 前に player へ PCM 送信** ← 根本原因 |

**現行フロー（問題）**

```
_receive_loop → audio_fast_queue → fast: push + player enqueue（即）
                              ↘ slow_queue → slow: KNN（遅延・非同期）
step1 別スレッド: mouth_update_queue → M0（さらに遅延）
```

### 2.2 generation_complete / tail_drain（削除・無効化）

| シンボル | 行目（目安） | 扱い |
|----------|--------------|------|
| `_mouth_tail_drain_after_generation_complete` | ~2533 | **削除 or 無効化** |
| `_extend_mouth_for_player_tail_sync` | ~2596 呼び出し | **削除**（extend パッチ禁止） |
| `AI_GENERATION_COMPLETE` → `create_task(tail_drain)` | ~5247 | **ログのみ**に変更 |

### 2.3 M0 描画（step1 — 一本道へ統合）

| シンボル | ファイル | 行目（目安） |
|----------|----------|--------------|
| `_watch_stream_mouth_and_render_m0` | `run_mic_input_obs_realtime_step1.py` | ~1096 |
| `_run_m0_one_chunk` | 同上 | ~169 |
| `mouth_update_queue` 経由の非同期 M0 | session_loop + step1 | 一本道内同期呼び出しへ |

M0 は **KNN 直後・同一 chunk スコープ**で描画完了を待つ（40ms タイムアウト付き）。

### 2.4 維持するもの

- Phase 4.5 **audio_ms gate**（M0 先走り禁止）
- **response 境界** `playback_origin_ms` / `response_playback_base_samples` 更新
- virtualcam **audio_ms SSOT** 表示
- 計測ログ（Pass 確認用）: `[sync][mouth_stall]`, `[sync][virtualcam][SSOT_FAIL]`, `target_frame` / `displayed_frame`
- P0-A/B（tail clear 禁止、buffering 中 M0 供給継続）

---

## 3. 実装タスク（優先順）

### Step 1 — 一本道パイプライン関数

1. `_process_audio_chunk_pipeline_sync(job)` を新設（または fast/slow を統合）
   - push_pcm16_mono
   - KNN incremental（同期）
   - M0 1 chunk 描画（同期、完了待ち max 40ms）
   - 成功 or タイムアウト後 → player enqueue
2. `_receive_loop` から PCM 到着ごとに **直接** 上記を `asyncio.to_thread` で呼ぶ（queue 廃止）
3. `[sync][pipeline_chunk]` ログ: chunk_idx, knn_ms, m0_ms, enqueue_ms, timeout_used

### Step 2 — 廃止

1. fast/slow queue + worker 削除
2. `_mouth_tail_drain_after_generation_complete` 削除
3. `_extend_mouth_for_player_tail_sync` 削除
4. `generation_complete` ハンドラから side effect 除去（ログ + turn_state マーカーのみ）

### Step 3 — response 境界

- KNN / mouth_streamer を response ごとに不必要に reset しない
- `playback_origin_ms` + `response_playback_base_samples` のみ更新
- mouth index gap があればここで修正（一本道 Pass 後に検証）

### Step 4 — M0 タイムアウト安全網

```python
# 疑似コード
m0_ok = wait_m0_chunk(timeout_ms=40)
if not m0_ok:
    attach_mouth_closed_dummy(chunk_audio_ms_range)
    log("[sync][pipeline_chunk][M0_TIMEOUT]")
enqueue_player(pcm)  # 必ず実行
```

### Step 5 — S1 再確認

- 下記 §5 コマンド固定
- Pass 条件:
  - R4 全長で lip-sync フリーズなし
  - `[sync][mouth_stall]` なし（または <200ms）
  - `[sync][virtualcam][SSOT_FAIL]` / supply_gap 異常なし
  - 主観 OK
- 2 回連続 Pass → Phase 5b I/O 削減再開

---

## 4. Git / ロールバック

| 項目 | 値 |
|------|-----|
| ブランチ | `snapshot/realtime-expr-streaming-lowlatency` |
| **refactor 前チェックポイント** | **`1f4802a`** — "Checkpoint before sync single-path pipeline refactor." |
| ベース（Phase 4 KNN） | `bebfe86` |

```powershell
git checkout 1f4802a -- scripts/live_runtime/run_mic_input_obs_realtime_session_loop.py
# 必要に応じて step1 等も
```

---

## 5. S1 テストコマンド（固定）

```powershell
$OutputEncoding = [System.Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
Set-Location C:\dev\M1_LLM_To_M2_TTS_united

$ts = Get-Date -Format "yyyyMMdd_HHmmss"
$session_id = "sess_server_vad_step3a1_timeout_fallback_$ts"
$log = "C:\dev\M1_LLM_To_M2_TTS_united\logs\server_vad_step3a1_timeout_fallback_$ts.log"

& C:\dev\M1_LLM_To_M2_TTS_united\.venv\Scripts\python.exe `
  scripts/live_runtime/run_mic_input_obs_realtime_session_loop.py `
  --session_id $session_id `
  --m1_repo_root C:\dev\M1_LLM_To_M2_TTS_united `
  --m3_repo_root C:\dev\M3_Live_API_1_united `
  --m0_repo_root C:\dev\M0_session_renderer_final_1 `
  --m35_repo_root C:\dev\M3.5_final `
  --pose_json C:\dev\M0_session_renderer_final_1\timelines\pose\pose_timeline_final_with1_4.json `
  --bg_video C:\dev\M3.5_final\in\with1.mp4 `
  --bg_playlist_json C:\dev\M3.5_final\out\playlist_5min_with1_loop.json `
  --turns 1 `
  --server_vad_mode `
  --server_vad_response_target 4 `
  --server_vad_audio_idle_end_s 1.5 `
  --live_vad_silence_duration_ms 900 `
  --mic_send_max_s 60.0 `
  --turn_first_audio_timeout_s 60.0 `
  --turn_idle_wait_s 2.0 `
  --mic_input_device 1 `
  --audio_device 19 `
  --persistent_receive_loop `
  --inline_emo_tag_mode `
  --stream_mouth_m0_chunk_len_ms 120 `
  --drop_initial_audio_ms 40 `
  --audio_player_initial_buffer_ms 300 `
  --audio_player_rebuffer_target_ms 240 `
  --no-fast_inmemory `
  --clean `
  --clean_fg `
  *>&1 | Tee-Object -FilePath $log
```

**Pass grep:**

```powershell
Select-String $log -Pattern "pipeline_chunk|mouth_stall|SSOT_FAIL|supply_gap|AI_GENERATION_COMPLETE|completed="
```

**R4 フリーズ確認:**

```powershell
Select-String $log -Pattern "response=4" | Select-String "mouth_stall|SSOT_FAIL|supply_gap"
```

---

## 6. 主要ファイル

| ファイル | 役割 |
|----------|------|
| `scripts/live_runtime/run_mic_input_obs_realtime_session_loop.py` | `_receive_loop` / PCM 処理 / player enqueue — **主変更** |
| `scripts/live_runtime/run_mic_input_obs_realtime_step1.py` | M0 描画 / audio_ms gate — 一本道統合 |
| `scripts/live_runtime/run_virtualcam_persistent.py` | virtualcam SSOT 表示 / 計測ログ |
| `scripts/live_runtime/dev_audio_chunk_player_persistent.py` | player / played_samples SSOT |
| `.cursorrules` | 絶対原則（§2 同期一本道） |
| `docs/streaming_design_notes.md` | §5 Sync SSOT |
| `docs/handoff_sync_layer1_mouth_stall.md` | 213323/223356 調査ログ分析（参考） |

---

## 7. 禁止事項（`.cursorrules` 要約）

- fast/slow 非同期分離の新設・復活
- player を KNN/M0 より先に enqueue
- `generation_complete` による clear_queue / ループ停止
- extend / tail_drain パッチでの対症療法（§2 Pass 前の新規追加）
- M0 停止・同期式変更・player_buffering 連動停止で症状を隠す
- supply_gap / fallback を許容仕様として扱う

---

## 8. 新チャット用プロンプト（コピペ）

```
@.cursorrules @docs/handoff_sync_single_path_pipeline.md @docs/streaming_design_notes.md
@scripts/live_runtime/run_mic_input_obs_realtime_session_loop.py
@scripts/live_runtime/run_mic_input_obs_realtime_step1.py
@scripts/live_runtime/run_virtualcam_persistent.py

【引き継ぎ】server VAD 常時接続で R4 途中リップシンクフリーズ。213323/223356 分析済。
根本原因: fast/slow 非同期分離で player が KNN/M0 より先に enqueue。generation_complete 後 mouth 更新停止 + player jitter tail 再生の非同期。

【絶対原則】.cursorrules §2 同期一本道:
PCM → push → KNN（同期）→ M0（同期・40ms timeout）→ player enqueue
fast/slow 廃止。generation_complete = マーカーのみ。extend/tail_drain 禁止。

【Git】refactor 前チェックポイント: 1f4802a（ブランチ snapshot/realtime-expr-streaming-lowlatency）

【実装タスク】
1. fast/slow queue + worker 削除、一本道 _process_audio_chunk_pipeline_sync 新設
2. KNN → M0（完了待ち）→ player enqueue の順序を chunk 単位で保証
3. M0 40ms timeout → mouth_closed ダミー + 音声 enqueue（安全網）
4. _mouth_tail_drain / extend 削除、generation_complete side effect 除去
5. [sync][pipeline_chunk] ログ追加
6. S1 再テスト（target=4, --no-fast_inmemory）— R4 全長 Pass

【Pass 条件】R4 全長 lip-sync フリーズなし、mouth_stall/SSOT_FAIL なし、主観 OK

【参考ログ】155534 Pass / 213323 R4@1640ms freeze / 223356 R4 audio OK lip freeze
```

---

## 9. 関連ドキュメント

- `docs/handoff_sync_layer1_mouth_stall.md` — Layer 1 調査（213323 詳細 grep）
- `docs/handoff_phase5_streaming.md` — Phase 5 全体
- `docs/streaming_design_notes.md` — 設計ノート §5 Sync SSOT
