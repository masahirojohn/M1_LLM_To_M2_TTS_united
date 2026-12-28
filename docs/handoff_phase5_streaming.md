# 引き継ぎ用サマリー（計画改訂版 — 2026-07-18）

> **最重要**: 次の主作業は **Phase 5 I/O 削減ではない**。**audio 再生位置（audio_ms）を SSOT とした M0 同期ゲート** と **response 境界での mouth / M0 / player 整合** が本丸（以下 **Phase 4.5 / Sync SSOT**）。  
> Phase 5a（インメモリ queue 通知）等は **無駄ではない** — Sync SSOT Pass 後に Phase 5b/c を再開する。

---

## 0. エグゼクティブサマリー（計画改訂）

| 項目 | 旧計画（撤回） | 新計画（必須） |
|------|----------------|----------------|
| 次の主作業 | Phase 5 I/O 削減優先 | **Phase 4.5: audio_ms SSOT 同期** |
| Pass 基準 | `REBUFFERING=0`, `FAST_BACKLOG≤5` | 上記 **+ R1–R4 主観で音声・口形両方 OK** |
| jitter buffer | パイプライン短縮後に調整 | **M0 が再生位置を参照する前提が整ってから**意味を持つ |
| 増分 KNN | 完了・維持 | **処理単位は増分のまま**。タイムライン整合は別問題 |
| Phase 5a 実装 | 次フェーズ | **維持**（poll 廃止は Sync 実装の土台になる） |

**ベースライン再評価**:

- ログ `230555`: 論理指標 Pass だが、**主観リップシンクは未検証前提で Pass 扱いしていた**
- ログ `170456`（5a ON + `--no-fast_inmemory`）: 論理 Pass、**主観 Fail**（R2 音声なし感、R3 口形遅れ、R4 口形フリーズ）
- **230555 を「口形同期 OK」のベースラインとして使わない**

---

## 1. なぜこうなったか（正直な整理 — ユーザー未確認の設計ドリフト）

ユーザーが「audio_ms = SSOT」を大前提として開発していた一方、**streaming 経路では実装・一部設計 doc がそれを満たしていなかった**。

### 1.1 ユーザーが確認・承認していない変更点

| 項目 | ユーザーの大前提 | 現行 streaming 実装 |
|------|------------------|---------------------|
| M0 描画トリガ | **audio 再生位置（audio_ms）** | `rendered_chunks` 番号順 + mouth frames 供給待ち |
| 同期 SSOT | audio_ms | M0 は `played_samples` / audio_ms **未参照** |
| response 境界 | mouth / player / M0 が整合 | **player のみ** `clear_queue` + rebuffer。mouth_streamer / mouth_obj / M0 chunk index は **ターン内累積** |
| 設計 doc | audio_ms SSOT（オフライン E2E） | `live_runtime_realtime_design.md` に「リアルタイム中は**時間経過** SSOT」と記載 — **streaming で audio_ms ゲートを実装していない** |

参照: `run_mic_input_obs_realtime_step1.py` L883–975（`needed_frames` / `rendered_chunks` のみ）

### 1.2 なぜ Phase 5 I/O 優先が提案されたか（反省点）

1. **Pass 判定がログ指標偏重** — `REBUFFERING=0`, `completed=4`, `FAST_BACKLOG` のみ。主観リップシンクを S1 必須条件にしていなかった  
2. **Phase 2.2 の成功＝音声パイプライン修復** と **口形同期修復** を同一視した  
3. **増分 KNN 成功**（delta-only, knn_sec≈0）を「multi-response lip sync 安定」と誤ラベル（コミットメッセージ含む）  
4. `streaming_design_notes.md` §2「jitter で動画と完全同期」が、**M0 側の再生位置ゲートなし**のまま残っていた  
5. R1 単独ではたまたま見え方が合い、**R2+ で構造欠陥が顕在化** — 170456 で初めて主観 Fail がはっきりした

**結論**: 意図的な仕様変更ではなく、**最適化フェーズで同期アーキテクチャの検証が抜けた**。ユーザー追及前に「同期が難しい構造」と明示すべきだった。

---

## 2. 現行アーキテクチャの構造的問題（170456 で確認）

### 2.1 三本の独立パイプライン

```
Audio player:  PCM enqueue → jitter buffer → played_samples（response 境界で clear）
Mouth/KNN:     PCM → mouth_streamer（ターン累積）→ 増分 KNN → mouth_obj（merge 累積）
M0/virtualcam: chunk 番号順描画 → PNG → 25fps 消費 → 尽きたら HOLD_LAST_FG
```

**同期ゲートが存在しない** → R2+ で口形のみ動く / 音声のみ / フリーズが構造的に起きうる。

### 2.2 増分 KNN は正しいが、タイムラインは別

- **KNN 処理**: `raw_frames[prev_n:]` の delta のみ — **方針通り** ✅  
- **mouth_obj**: `merged_frames = prev + delta` — ターン内 **単調増加 timeline**  
- **player**: gap で `clear_queue` — **再生タイムラインはリセット/ジャンプ**  
→ **「増分で計算」と「再生位置と一致した mouth 表示」は別問題**

### 2.3 R4 フリーズの正しい説明（「20秒遅れ」説は誤り）

- M0 chunk 111 完了後、次 chunk に必要な frames 待ち + 新 PCM 未到着 → **約6秒 PNG 供給停止** → `HOLD_LAST_FG`  
- 同時に R4 音声は player 経路で再生 → **音声 OK・口形固定**  
- emo `t_ms=33697`（wall clock）と mouth `t_ms≈13440`（PCM 累積）を比較した「20秒遅れ」は **時間軸混同** — 撤回済み

---

## 3. 改訂後フェーズ計画

### Phase 0–4 ✅（維持 — ただし「口形同期 Pass」ではない）

| Phase | 内容 | 状態 |
|-------|------|------|
| 0–2.2 | 受信非ブロック、jitter player、response_boundary rebuffer、epoch | ✅ |
| 4a–4d | インメモリ KNN、増分 delta | ✅ `bebfe86` |

### Phase 5a ⚠️ 実装済・未 Pass（Sync 前でも土台として維持）

| 施策 | 内容 | 状態 |
|------|------|------|
| 5a | `mouth_update_queue`、M0 poll 廃止 | ✅ 実装済 |
| 5b | streamer インメモリ、`play_bytes` | ⚠️ `play_bytes` は問題あり |
| 5c | perf / turn_summary | ✅ ログ追加済 |

**5a の価値**: Sync SSOT 実装時も mouth 通知 queue はそのまま使える。**無駄ではない**。

### **Phase 4.5 — Sync SSOT（次の本丸・ブロッカー）**

#### 4.5-A: audio 再生位置を SSOT に M0 描画をゲート

**目的**: 「今スピーカーから鳴っている audio_ms に対応する mouth frames だけ」を M0 が描く。

**実装方針（案）**:

1. プレイヤから **`played_samples`（または `played_ms`）** を session_loop / M0 watcher に渡す  
   - `dev_audio_chunk_player_persistent.py` の `play` 応答 JSON に既に `played_samples`, `pending_ms`, `playout_started_at` あり  
   - 定期 poll または enqueue 応答ごとに `audio_playback_state_ref` を更新  
2. M0 watcher で `rendered_chunks` 直進をやめ、**描画対象 ms を計算**:

   ```
   target_play_ms = played_ms + lip_lead_ms   # lip_lead ≈ jitter 補正（初期 300ms 付近を param 化）
   target_chunk_id = floor(target_play_ms / chunk_len_ms)
   ```

3. `target_chunk_id > rendered_chunks` のときだけ次 chunk を描画（**早描き禁止**）  
4. `target_chunk_id < rendered_chunks`（player が gap clear で巻き戻った等）→ **M0 / virtualcam index を resync**

**ログ追加（必須）**:

```
[sync][audio_ms_gate] played_ms=... target_chunk=... rendered_chunk=... mouth_frames_n=...
[sync][audio_ms_gate] wait reason=mouth_not_ready|ahead_of_playback
```

#### 4.5-B: response 境界での mouth / M0 / player 整合

**目的**: player の `clear_queue` / epoch と mouth / M0 の timeline を **同じ原点** に揃える。

**実装方針（案 — 要最小 diff で試す）**:

| 境界イベント | player（現状） | mouth / M0（追加） |
|--------------|----------------|---------------------|
| response N 開始 | `clear_queue` + 300ms rebuffer | `playback_origin_ms` を **`played_samples` ベースで更新** |
| gap 終了 | epoch open | mouth_streamer **はリセットしない**（増分維持）が、**M0 が参照する slice origin を player に合わせる** |
| M0 chunk index | ターン通し `cid` | **`response_local_ms` または `playback_aligned_ms` で slice** |

**選択肢（新チャットで最小実装から）**:

- **案1（推奨・第一試行）**: mouth timeline はターン累積のまま、M0 の slice 開始 ms を `played_ms_at_response_start` オフセットで合わせる  
- **案2**: response ごとに `mouth_obj_local` を切り、KNN delta を local timeline に載せ替え（変更量大）  
- **案3**: gap clear を mouth 側にもミラー（mouth 未使用分を discard）— player と厳密一致

**禁止**: Sync Pass 前に jitter ms だけ触って誤魔化すこと。

#### 4.5-C: virtualcam `HOLD_LAST_FG` 方針

- Sync ゲート後も PNG 未到着は起きうる  
- **idle mouth**（最終口形保持 + 微動）か、**BG のみに落とさず last_fg 保持**（現状）を明示的に選択  
- Pass 基準: inter-response 無音中に **5秒級フリーズが主観 NG**

### Phase 5b/c 📋 Sync SSOT Pass **後**に再開

| 施策 | 条件 |
|------|------|
| 5b streamer インメモリ | Sync Pass 後 |
| 5b `play_bytes` | **廃止 or enqueue 専用スレッド分離**（151955/170456 教訓） |
| 5c jitter 調整 | Sync + 計測後のみ |
| 6–8 FFmpeg 等 | 従来通り保留 |

---

## 4. 成功基準（改訂）

### S1 — Sync SSOT Pass（新・最優先）

```powershell
# target=4, --audio_device 19, --clean_fg, --bg_playlist_json 必須
# 5b play_bytes は OFF（--no-fast_inmemory）でまず Sync  alone を Pass
```

| 区分 | 条件 |
|------|------|
| 論理 | `completed=4`, `REBUFFERING=0`, `playback_epoch_drop=0` |
| **主観（必須）** | R1–R4 **音声・口形とも**違和感なし |
| ログ | `[sync][audio_ms_gate]` で `ahead_of_playback` が R2+ で連続しない |
| フリーズ | R4 で `HOLD_LAST_FG` **>1s が主観 NG**（初期目安） |

### 旧 Phase 5 成功基準（Sync Pass 後のみ適用）

- `FAST_BACKLOG max ≤ 5`
- M1→M0 端到端 ≤150ms（計測後）

---

## 5. ファイルと修正箇所

| ファイル | Phase 4.5 で触る箇所 |
|----------|----------------------|
| `run_mic_input_obs_realtime_step1.py` | `_watch_stream_mouth_and_render_m0`: **audio_ms ゲート**、`rendered_chunks` ロジック置換 |
| `run_mic_input_obs_realtime_session_loop.py` | `audio_playback_state_ref`、`playback_origin_ms`、response 境界 hook、M0 へ state 渡し |
| `dev_audio_chunk_player_persistent.py` | 必要なら `status` コマンド or 応答 JSON の定期取得（原則 Phase 1 完成を活かす） |
| `run_virtualcam_persistent.py` | HOLD 方針（4.5-C） |
| `docs/streaming_design_notes.md` | **audio_ms SSOT を streaming でも明記**（「時間経過 SSOT」記述を修正） |
| `docs/live_runtime_realtime_design.md` | 同上 — v0/v1 混同を解消 |

### 現行データフロー（問題箇所に ⚠️）

```
Live API audio
  → audio_fast_queue
  → Fast worker: mouth_streamer（累積）+ play enqueue
  → Slow worker: 増分 KNN → mouth_obj_ref（merge 累積）
  → M0: chunk 番号順 ⚠️ 再生位置未参照
  → virtualcam: PNG 消費 ⚠️ 尽きたら HOLD
  → Audio player: jitter + clear_queue ⚠️ mouth と非連動
```

---

## 6. 検証ログ一覧

| ログ | 設定 | 判定 |
|------|------|------|
| `230555` | Phase 4 のみ | 論理 Pass — **口形同期ベースラインとして不適** |
| `151955` | 5 全 ON + play_bytes | 論理 Pass 寄り、主観 Fail |
| **`170456`** | 5a ON + `--no-fast_inmemory` | **Sync 欠陥の決定的証拠**（主観 Fail） |

170456 grep:

```powershell
Select-String -Path $log -Pattern "HOLD_LAST_FG|PLAYOUT_START|cleared_samples|m0_chunk_done|turn_summary"
```

---

## 7. Git 状態（2026-07-18 時点）

- ベースコミット: `bebfe86`（Phase 4）
- Phase 5a/b/c 変更: **未コミット**（session_loop, step1, dev_audio_chunk_player 等）
- ブランチ: `snapshot/realtime-expr-streaming-lowlatency`

---

## 8. 新チャット用プロンプト（コピペ）

```
@docs/handoff_phase5_streaming.md @docs/streaming_design_notes.md
@run_mic_input_obs_realtime_session_loop.py @run_mic_input_obs_realtime_step1.py
@dev_audio_chunk_player_persistent.py

【計画改訂】次の本丸は Phase 5 I/O ではなく Phase 4.5 Sync SSOT:
1. audio 再生位置（played_samples / audio_ms）を SSOT に M0 描画をゲート
2. response 境界で mouth / M0 / player の timeline 整合
3. S1 主観 Pass（R1–R4 音声+口形）を必須条件に

背景:
- ユーザー大前提: audio_ms SSOT。streaming M0 は chunk 番号順で再生位置未参照 — 設計ドリフト
- 170456: 5a ON + --no-fast_inmemory、論理 Pass だが R2 音声感/R3 遅れ/R4 口形フリーズ
- Phase 5a（mouth_update_queue）は実装済・維持。5b play_bytes は Sync Pass まで触らない/廃止方向
- 増分 KNN は正しい。問題は M0 ゲートと response 境界整合

最初のアクション:
- step1 の rendered_chunks 直進を audio_ms ゲートに置換（案 4.5-A）
- session_loop に audio_playback_state_ref + response 境界 origin 更新（案 4.5-B）
- S1 再テスト（target=4, audio_device=19, clean_fg, bg_playlist_json, --no-fast_inmemory）

Pass: 論理 + 主観。Sync Pass 後に Phase 5b I/O 再開。
```

---

## 9. 標準 S1 テストコマンド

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

---

**結論**: **Sync SSOT（Phase 4.5）がブロッカー**。Phase 5 インメモリ化は Sync Pass 後に再開。230555 の論理 Pass を口形同期 OK とみなさない。
