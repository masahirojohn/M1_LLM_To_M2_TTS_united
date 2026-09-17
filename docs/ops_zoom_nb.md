# Zoom 手順（Z2b のみ / Zoom+NB）

抜き出し元: `docs/PROGRESS.md` の Phase Z2b・⑤ OS・Phase D2。  
**矛盾したら PROGRESS を正とする。** このファイルは新規設計ではない。  
`docs/ops_zoom_third_party.md` は再発行しない。D1（`docs/ops_third_party.md`）は別物。混ぜるな。

対象は **2 系統**。配線→起動順→Zoom 設定→再クエリ→コマンドまで **最初から分ける。混ぜるな。**

1. **Z2b のみ**（NVIDIA Broadcast なし）
2. **Zoom+NB**（Z2b の入に Broadcast を挟む。出は触らない）

コード変更・図A変更・B/O 再開はしない。

---

# 1. Z2b のみ

既存 Keep。Broadcast を挟まない。

## 1.1 配線

```text
[出]
  M1 --audio_device     → CABLE Input
  Zoom Microphone       → CABLE Output

[入]
  Zoom Speaker          → Voicemeeter Input (VAIO)     NEVER CABLE Input
  Banana: VAIO strip    → B1 のみ。CABLE を Hardware In に足さない
  M1 --mic_input_device → Voicemeeter Out B1           NEVER CABLE Output
```

- Banana = `voicemeeterpro.exe`（Standard は使わない）
- 主導権の mute + interrupt は Zoom では使わない

| 役割 | この機の一例 | 禁止 |
| --- | ---: | --- |
| CABLE Input（AI 出） | **23** | 旧 6 を決め打ちしない |
| Voicemeeter Out B1（M1 mic） | **9** | CABLE Output を mic にしない |
| CABLE Output（Zoom Mic） | **8** | `--mic_input_device` にしない |
| Voicemeeter Input VAIO（Zoom Speaker） | **19** | Speaker を 23 / VAIO3(14) にしない |
| USB mic | 1 | ローカル検証のみ |
| ヘッドホン | 15 | 任意モニター |

上表の番号は **この機の一例**。23 / 9 を SSOT にしない。

## 1.2 起動順

1. **Voicemeeter Banana を起動して開いたまま**（`voicemeeterpro.exe`）。
2. Banana: 中央 VIRTUAL INPUTS の左（`Voicemeeter VAIO` / Voicemeeter Input）だけ **B1 点灯**。B2 / A2 / A3 はオフ。**CABLE を Hardware In に足さない。**
3. 必要なら A1 = ヘッドホン（遠隔モニター）。USB mic へ戻さない。
4. M1 セッションを起動する（下のコマンド）。ログに `[virtualcam_persistent][OK] device=Unity Video Capture` が出るまで待つ。
5. Zoom を開き、毎回 Mic / Speaker / カメラを確認する。先に Zoom を開いているならカメラをオフ→オン。

## 1.3 Zoom 設定

| 項目 | 値 |
| --- | --- |
| Microphone | **CABLE Output** |
| Speaker | **Voicemeeter Input (VAIO)** |
| カメラ | **Unity Video Capture**（`virtualcam OK` のあと） |

使わない Speaker: CABLE Input / システムと同じ / VAIO3 / AUX / In 1–5。

## 1.4 再クエリ

コマンドは次（`docs/ops_zoom_third_party.md` と同形）。

```powershell
& C:\dev\M1_LLM_To_M2_TTS_united\.venv\Scripts\python.exe -c "import sounddevice as sd; print(sd.query_devices())"
```

MME 行で名前を照合し、`$cableIn`（CABLE Input）と `$micIn`（Voicemeeter Out B1）を置き換える。

取り直す時 = 入れ直し・再起動・USB・Banana 起動順変更。  
毎回ではない。毎回必須としない。

## 1.5 現行 JP Zoom コマンド（Z2b 同形）

番号は **この機の一例**（23 / 9）。SSOT にしない。取り直したときは名前照合して埋める。

```powershell
$ts = Get-Date -Format "yyyyMMdd_HHmmss"
$session_id = "sess_z2b_jp_subj_$ts"
$log = "C:\dev\M1_LLM_To_M2_TTS_united\logs\$session_id.log"
$py = "C:\dev\M1_LLM_To_M2_TTS_united\.venv\Scripts\python.exe"
$cableIn = 23
$micIn = 9
Set-Location C:\dev\M1_LLM_To_M2_TTS_united
& $py `
  scripts/live_runtime/run_mic_input_obs_realtime_session_loop.py `
  --session_id $session_id `
  --m1_repo_root C:\dev\M1_LLM_To_M2_TTS_united `
  --m3_repo_root C:\dev\M3_Live_API_1_united `
  --m0_repo_root C:\dev\M0_session_renderer_final_1 `
  --m35_repo_root C:\dev\M3.5_final `
  --prompt_dir C:\dev\M1_LLM_To_M2_TTS_united\configs\prompts `
  --pose_json C:\dev\M0_session_renderer_final_1\timelines\pose\pose_timeline_final_with1_4.json `
  --bg_video C:\dev\M3.5_final\in\with1.mp4 `
  --turns 4 `
  --gap_s 1.0 `
  --turn_idle_wait_s 2.5 `
  --turn_first_audio_timeout_s 60.0 `
  --mic_send_max_s 25.0 `
  --mic_input_device $micIn `
  --audio_device $cableIn `
  --inline_emo_tag_mode `
  --stream_mouth_m0_chunk_len_ms 120 `
  --audio_player_initial_buffer_ms 300 `
  --audio_player_rebuffer_target_ms 240 `
  --mic_vad_end_enabled `
  --mic_vad_rms_threshold 0.010 `
  --mic_vad_end_rms_threshold 0.020 `
  --mic_vad_min_voice_ms 240 `
  --mic_vad_silence_ms 350 `
  --mic_vad_min_listen_ms 800 `
  --battle_talkover_cut_in_on_interrupt `
  --battle_interrupt_file_immediate_send `
  --battle_interrupt_file C:\dev\M1_LLM_To_M2_TTS_united\in\battle_interrupt_live.txt `
  --battle_interrupt_file_poll_s 0.05 `
  --battle_control_file C:\dev\M1_LLM_To_M2_TTS_united\in\battle_control_live.txt `
  --battle_control_file_poll_s 0.05 `
  --event_runtime_file C:\dev\M1_LLM_To_M2_TTS_united\in\event_runtime_live.txt `
  --event_runtime_file_poll_s 0.05 `
  --event_catalog_json C:\dev\M1_LLM_To_M2_TTS_united\in\event_catalog.json `
  --bg_override_file C:\dev\M1_LLM_To_M2_TTS_united\in\bg_override_live.txt `
  --no-fast_inmemory `
  --m0_worker_n 2 `
  --clean `
  --clean_fg `
  *>&1 | Tee-Object -FilePath $log
Write-Host "SESSION=$session_id LOG=$log CABLE_IN=$cableIn MIC_IN=$micIn"
```

起動後チェック: 遠隔発話で `has_spoken=True` と `input_audio_ms>0`。idle 連発かつ 0ms は Zoom Speaker が CABLE Input になっていないか確認する。

禁止（Z2b）:

- CABLE Output を `--mic_input_device` にする（AI 声が戻る）
- Zoom Speaker = CABLE Input（遠隔声が USB / B1 に乗らず idle になる）
- 主導権 mute + interrupt（Zoom では使わない）
- session_loop で PCM ミックスする
- 部屋スピーカー拾い
- Voicemeeter Standard

## 1.6 EN（任意・同じ配線）

配線と Banana / Zoom 設定は JP と同じ。起動差分だけ:

- `--m3_repo_root C:\dev\M3_Live_API_1_english`
- `--m0_repo_root C:\dev\M0_session_renderer_final_1_english`
- `--prompt_dir C:\dev\M1_LLM_To_M2_TTS_united\configs\prompts_en`
- `--output_audio_transcription`
- `--stream_mouth_gt_glob data/knn_db/en_10files.phoneme_gt.f1f2.json`

pose / bg / m35 は JP 絶対パスのまま。`if language` は書かない。

---

# 2. Zoom+NB

Z2b の **入** に NVIDIA Broadcast を挟む。出は触るな。  
`--audio_route_profile zoom` を使うな（入名前は今も `Voicemeeter Out B1`。NB を解決しない）。

品質凍結: 方式2・図A・N=2・`--no-fast_inmemory`・jitter 300/240・silence 350。

## 2.1 配線

挿入点 Keep:

```text
[出・触るな]
  M1 --audio_device     → CABLE Input
  Zoom Microphone       → CABLE Output

[入]
  Zoom Speaker          → Voicemeeter Input (VAIO)     NEVER CABLE Input
  Banana: VAIO strip    → B1 のみ。CABLE を Hardware In に足さない
  Voicemeeter Out B1    → NVIDIA Broadcast 入力
  M1 --mic_input_device → マイク (NVIDIA Broadcast)    開発者上書き
```

- Banana = `voicemeeterpro.exe`（Standard は使わない）
- Broadcast 入力 = **Voicemeeter Out B1**
- Zoom Mic / Speaker / Cam は Z2b と同じ
- 主導権の mute + interrupt は Zoom では使わない
- `--audio_route_profile zoom` の入名前は今も `Voicemeeter Out B1`（この系統では使わない）

| 役割 | 照合する名前 | 禁止 |
| --- | --- | --- |
| CABLE Input（AI 出） | CABLE Input | 出は触るな |
| M1 mic（開発者） | **マイク (NVIDIA Broadcast)** 相当 | `Voicemeeter Out B1` をこの系統の `--mic_input_device` にしない |
| CABLE Output（Zoom Mic） | CABLE Output | `--mic_input_device` にしない |
| Voicemeeter Input VAIO（Zoom Speaker） | Voicemeeter Input (VAIO) | Speaker を CABLE Input にしない |
| Broadcast 入力 | Voicemeeter Out B1 | CABLE を Hardware In に足さない |

番号はファイルに焼かない。165851 の 11 / 25 は **この機の一例**。SSOT にしない。

## 2.2 起動順

1. **Voicemeeter Banana を起動して開いたまま**（`voicemeeterpro.exe`）。
2. Banana: 中央 VIRTUAL INPUTS の左（`Voicemeeter VAIO` / Voicemeeter Input）だけ **B1 点灯**。B2 / A2 / A3 はオフ。**CABLE を Hardware In に足さない。**
3. **NVIDIA Broadcast を起動して開いたまま。** 入力 = Voicemeeter Out B1。
4. 必要なら A1 = ヘッドホン（遠隔モニター）。USB mic へ戻さない。
5. M1 セッションを起動する（下のコマンド。`--mic_input_device` は Broadcast。`--audio_route_profile zoom` は付けない）。ログに `[virtualcam_persistent][OK] device=Unity Video Capture` が出るまで待つ。
6. Zoom を開き、毎回 Mic / Speaker / カメラを確認する。先に Zoom を開いているならカメラをオフ→オン。

## 2.3 Zoom 設定

Z2b と同じ（出側・Zoom 側は触るな）。

| 項目 | 値 |
| --- | --- |
| Microphone | **CABLE Output** |
| Speaker | **Voicemeeter Input (VAIO)** |
| カメラ | **Unity Video Capture**（`virtualcam OK` のあと） |

使わない Speaker: CABLE Input / システムと同じ / VAIO3 / AUX / In 1–5。

## 2.4 再クエリ

コマンドは Z2b と同じ（`docs/ops_zoom_third_party.md` と同形）。

```powershell
& C:\dev\M1_LLM_To_M2_TTS_united\.venv\Scripts\python.exe -c "import sounddevice as sd; print(sd.query_devices())"
```

MME 行で名前を照合する。

- `$cableIn` = **CABLE Input**（出。触るな）
- `$micIn` = **マイク (NVIDIA Broadcast)** 相当。番号をこのファイルに焼くな

取り直す時 = 入れ直し・再起動・USB・Banana / Broadcast 起動順変更。  
毎回ではない。毎回必須としない。

## 2.5 現行 JP Zoom+NB コマンド

`$micIn` は再クエリした「マイク (NVIDIA Broadcast)」相当の MME index。名前で照合してから代入する。  
165851 の 11 / 25 はこの機の一例。SSOT にしない。コマンドへ焼き込まない。  
`--audio_route_profile zoom` を付けるな。

```powershell
$ts = Get-Date -Format "yyyyMMdd_HHmmss"
$session_id = "sess_zoom_nb_jp_subj_$ts"
$log = "C:\dev\M1_LLM_To_M2_TTS_united\logs\$session_id.log"
$py = "C:\dev\M1_LLM_To_M2_TTS_united\.venv\Scripts\python.exe"
# 再クエリ後、名前照合して代入。番号をこのファイルの SSOT にしない。
$cableIn =  # CABLE Input（出。触るな）
$micIn =    # マイク (NVIDIA Broadcast) 相当。Voicemeeter Out B1 ではない
Set-Location C:\dev\M1_LLM_To_M2_TTS_united
& $py `
  scripts/live_runtime/run_mic_input_obs_realtime_session_loop.py `
  --session_id $session_id `
  --m1_repo_root C:\dev\M1_LLM_To_M2_TTS_united `
  --m3_repo_root C:\dev\M3_Live_API_1_united `
  --m0_repo_root C:\dev\M0_session_renderer_final_1 `
  --m35_repo_root C:\dev\M3.5_final `
  --prompt_dir C:\dev\M1_LLM_To_M2_TTS_united\configs\prompts `
  --pose_json C:\dev\M0_session_renderer_final_1\timelines\pose\pose_timeline_final_with1_4.json `
  --bg_video C:\dev\M3.5_final\in\with1.mp4 `
  --turns 4 `
  --gap_s 1.0 `
  --turn_idle_wait_s 2.5 `
  --turn_first_audio_timeout_s 60.0 `
  --mic_send_max_s 25.0 `
  --mic_input_device $micIn `
  --audio_device $cableIn `
  --inline_emo_tag_mode `
  --stream_mouth_m0_chunk_len_ms 120 `
  --audio_player_initial_buffer_ms 300 `
  --audio_player_rebuffer_target_ms 240 `
  --mic_vad_end_enabled `
  --mic_vad_rms_threshold 0.010 `
  --mic_vad_end_rms_threshold 0.020 `
  --mic_vad_min_voice_ms 240 `
  --mic_vad_silence_ms 350 `
  --mic_vad_min_listen_ms 800 `
  --battle_talkover_cut_in_on_interrupt `
  --battle_interrupt_file_immediate_send `
  --battle_interrupt_file C:\dev\M1_LLM_To_M2_TTS_united\in\battle_interrupt_live.txt `
  --battle_interrupt_file_poll_s 0.05 `
  --battle_control_file C:\dev\M1_LLM_To_M2_TTS_united\in\battle_control_live.txt `
  --battle_control_file_poll_s 0.05 `
  --event_runtime_file C:\dev\M1_LLM_To_M2_TTS_united\in\event_runtime_live.txt `
  --event_runtime_file_poll_s 0.05 `
  --event_catalog_json C:\dev\M1_LLM_To_M2_TTS_united\in\event_catalog.json `
  --bg_override_file C:\dev\M1_LLM_To_M2_TTS_united\in\bg_override_live.txt `
  --no-fast_inmemory `
  --m0_worker_n 2 `
  --clean `
  --clean_fg `
  *>&1 | Tee-Object -FilePath $log
Write-Host "SESSION=$session_id LOG=$log CABLE_IN=$cableIn MIC_IN=$micIn"
```

起動後チェック: 遠隔発話で `has_spoken=True` と `input_audio_ms>0`。idle 連発かつ 0ms は Zoom Speaker が CABLE Input になっていないか確認する。

禁止（Zoom+NB）:

- `--audio_route_profile zoom`（入名前は B1 のまま。NB を解決しない）
- 出を変える（CABLE Input を触るな）
- CABLE Output を `--mic_input_device` にする
- Zoom Speaker = CABLE Input
- CABLE を Hardware In に足す
- 主導権 mute + interrupt（Zoom では使わない）
- session_loop で PCM ミックスする
- 部屋スピーカー拾い
- Voicemeeter Standard
- 11 / 25 を SSOT にしてコマンドへ焼き込む

## 2.6 EN（任意・同じ配線）

配線と Banana / Broadcast / Zoom 設定は JP と同じ。起動差分だけ:

- `--m3_repo_root C:\dev\M3_Live_API_1_english`
- `--m0_repo_root C:\dev\M0_session_renderer_final_1_english`
- `--prompt_dir C:\dev\M1_LLM_To_M2_TTS_united\configs\prompts_en`
- `--output_audio_transcription`
- `--stream_mouth_gt_glob data/knn_db/en_10files.phoneme_gt.f1f2.json`

pose / bg / m35 は JP 絶対パスのまま。`if language` は書かない。

---

# 壁時計

運用メモ。上の Z2b / Zoom+NB 本文（配線・起動順・コマンド）とは別軸。新仕様ではない。

`in/battle_wall_clock_live.txt` が残ると `--turns` は無効。今は `minutes=5` で武装しうる。

4ターンで切るなら、起動前にそのファイルを空にするか消す。運用ファイル。git に入れるな。

5/10 分を付ける:

- 管理画面「バトル尺を反映」
- または `--battle_wall_clock_min` 5|10

管理画面はマストではない。CLI でも足りる。

優先（既存）: override 秒 > CLI 5|10 > ファイル > オフ

`--battle_wall_clock_override_s` は開発者のみ。第三者 UI に出すな。3分は出さない。第三者 UI は 5/10 分だけ。

壁時計と `prompt_dir`（en_normal / en_battle）と Zoom/NB 配線は別軸。混ぜるな。
