# 第三者向け 主要コマンド＋事前準備

抜き出し元: `docs/PROGRESS.md`（申し送り・Zoom 運用・EN-LIVE1 必須差分・P1・E1/E1b Keep）と `docs/ops_zoom_third_party.md`（Banana / Zoom 配線 / JP Zoom コマンド / EN 起動差分）。  
**矛盾したら PROGRESS を正とする。** このファイルは新規設計ではない。フラグ・手順の発明はしない。

対象: 第三者がこの機で **JP ローカル / JP Zoom / EN 通常 / EN battle / イベント投入** を取り違えないこと。  
Zoom 配線と JP Zoom コマンドの全文は `docs/ops_zoom_third_party.md` を見る（ここへコピーしない）。

コード変更・図A変更・B/O 再開はしない。

---

## 1. 事前準備

- この機は **AI / OBS 専用**。人間は Zoom / SNS にこの機から参加しない。
- Voicemeeter は **Banana**（`voicemeeterpro.exe`）。**Standard は使わない。**
- USB mic はローカル検証のみ。`mic=1` だけなら Banana 不要。本番の会話入力は遠隔の相手声。
- 毎回 Banana を使うなら、先に **Banana を起動して開いたまま**。
- `--audio_device` / `--mic_input_device` は **再クエリ**（番号の永久決め打ち禁止）。

再クエリ（`docs/ops_zoom_third_party.md` のコピー）:

```powershell
& C:\dev\M1_LLM_To_M2_TTS_united\.venv\Scripts\python.exe -c "import sounddevice as sd; print(sd.query_devices())"
```

MME 行で名前を照合する。ops_zoom の 23 / 9 / 8 / 19 は Banana 導入後スナップショットの一例。旧 CABLE Input=6 は使わない。

| 用途 | `--m3_repo_root` | `--m0_repo_root` |
| --- | --- | --- |
| JP | `C:\dev\M3_Live_API_1_united` | `C:\dev\M0_session_renderer_final_1` |
| EN | `C:\dev\M3_Live_API_1_english` | `C:\dev\M0_session_renderer_final_1_english` |

M1 は同一リポ `C:\dev\M1_LLM_To_M2_TTS_united`。切替は `--m3_repo_root` / `--m0_repo_root`。`if language` は使わない。

起動後、ログに `[virtualcam_persistent][OK] device=Unity Video Capture` が出るまで待つ。Zoom カメラはそれ以降。

---

## 2. 共通 Keep フラグ

運用ベース（壊したら Fail）:

| 項目 | 値 |
| --- | --- |
| 方式2 | クライアント VAD（`automatic_activity_detection=False`＋ローカル RMS＋`activity_start` / `activity_end`） |
| N | `--m0_worker_n 2` |
| inmemory | `--no-fast_inmemory` |
| jitter | `--audio_player_initial_buffer_ms 300` / `--audio_player_rebuffer_target_ms 240` |
| silence | `--mic_vad_silence_ms 350` |

JP Zoom コマンド本体のその他フラグは `docs/ops_zoom_third_party.md` の合格コマンドをそのまま使う（旧 VAD フルコマンドは復元しない）。

---

## 3. JP ローカルと JP Zoom

### JP ローカル（USB mic）

- `--mic_input_device` = USB mic（再クエリ。ローカル検証）。Banana 任意。
- `--audio_device` = ローカル再生デバイス（再クエリ。CABLE Input ではない）。
- `--m3_repo_root` / `--m0_repo_root` は上表の JP。
- `--prompt_dir C:\dev\M1_LLM_To_M2_TTS_united\configs\prompts`
- 共通 Keep は §2。

コマンド本体は `docs/ops_zoom_third_party.md` の「現行 JP Zoom コマンド」と同形。差し替えるのは device 番号（USB mic / ローカル再生）だけ。ops_zoom の `$cableIn=23` / `$micIn=9` をローカルに転用しない。

### JP Zoom

配線（Banana / Zoom Mic=CABLE Output / Speaker=VAIO / Cam=Unity Video Capture）と JP Zoom コマンド全文は **`docs/ops_zoom_third_party.md`**。ここへコピーしない。

主導権 mute+interrupt は Zoom では使わない。

---

## 4. EN Live

配線と Banana / Zoom 設定は JP Zoom と同じ（`docs/ops_zoom_third_party.md`）。起動差分だけ（同ファイルおよび PROGRESS EN-LIVE1 / P1 のコピー）:

必須3フラグ:

- `--prompt_dir C:\dev\M1_LLM_To_M2_TTS_united\configs\prompts_en`  
  または `--prompt_dir C:\dev\M1_LLM_To_M2_TTS_united\configs\prompts_en_battle`
- `--output_audio_transcription`
- `--stream_mouth_gt_glob data/knn_db/en_10files.phoneme_gt.f1f2.json`

リポ:

- `--m3_repo_root C:\dev\M3_Live_API_1_english`
- `--m0_repo_root C:\dev\M0_session_renderer_final_1_english`

`--m35_repo_root` と BGV の mp4 は言語で分けない。mp4 は `C:\dev\M3.5_final\in\`。`--pose_json` は EN では `C:\dev\M0_session_renderer_final_1_english\timelines\pose\` の絶対パス。口スプライトは M0 EN。

| `--prompt_dir` | 用途 |
| --- | --- |
| `configs/prompts_en` | 通常（20あり・30空。1〜2文） |
| `configs/prompts_en_battle` | バトル（20空・30=Studio。さえぎられるまで） |

`prompts_en_dur` は本番にしない。JP `configs/prompts` は上書きしない。同じ dir に 20 と 30 の長さ方針を両方書かない。

ローカル EN は JP ローカルと同じく USB mic + ローカル再生（再クエリ）。Zoom EN は ops_zoom の配線のまま、上の起動差分だけ足す。

---

## 5. イベント

- 管理画面は catalog **プルダウン**から投入。決め打ちボタンはない。
- catalog SSOT = M1 `in/event_catalog.json`。**M3.5 `in/` はスキャンしない。**
- 現行 2 件: `evt_001` / `evt_voice_001`。最大 10。実ファイルの無い id を足さない。
- 投入先は既存 `event_runtime_live.txt`（VirtualCam 挿入）。OBS「背景」静止画/BGM とは別。VirtualCam 内 BGV（猫の体）は切替対象外。
- 追加イベントは **25fps**。尺を duration / 音に合わせる。60fps 長尺は別 Phase。
- イベント中は頭から順再生（sequential_from_0）。open 直後は frame0。B3/B7 はイベント中使わない。
- イベント中の Live 声は出さない（override 中の Live PCM は drop。Hold しない）。イベント wav（`evt_voice_001`）は潰さない。

---

## 6. 禁止

- 主導権 mute+interrupt を Zoom で使う
- CABLE を Banana Hardware In に足す
- CABLE Output を `--mic_input_device` にする（AI 声が戻る）
- `prompts_en_dur` を本番起動に使う
- device 番号の永久決め打ち（旧 CABLE Input=6 を含む）
- session_loop で PCM ミックスする
- 二重 Live、旧 VAD フルコマンド復元、Voicemeeter Standard
- Zoom Speaker = CABLE Input

---

## 7. Discord を OBS に映す（ビデオありの2人だけ）

M1 の描画・音声・パイプラインは変えない。参加者フィルタは M1 に足さない。映すのはビデオ通話の2人だけ（AI猫と、ビデオを出している相手）。画面の上と下に1人ずつ。ビデオオフで音声だけの参加者は、OBS の画面に入れない。

Discord の通話表示では、右上の三点メニューで **Show Non-Video Participants** を外すと、音声だけの参加者はその表示から消える（通話の音声には残る。公式: Video & Screenshare Updates）。

1. Discord の通話をポップアウトし、別ウィンドウにする。
2. 三点メニューで Show Non-Video Participants を外す。残るタイルはビデオありの2人（AI猫と、ビデオを出している相手）だけにする。1人だけのフォーカスと Hide Members は使わない（もう1人のビデオも隠れる）。
3. OBS はウィンドウ取り込みで、その2人の領域だけを取る。1人をキャンバスの上、もう1人を下に置く。
4. ビデオオフのタイルが同じ画面に残っているときは、そのウィンドウを OBS に取り込まない。

実運用:

- OBS のプロファイルは新規作成しない。既存プロファイルのまま使う。
- シーンコレクションも、今回は新規作成していない。切り替えない。
- シーン一覧で「discord」を選び、録画をクリックするだけ。
- 「discord」シーンの中身は、Discord のポップアウトをウィンドウキャプチャで 2 個置く。名前は「上」と「下」。同じポップアウトを両方のウィンドウにする。Alt を押したまま縁をドラッグして、上は AI 猫のタイルだけ、下はビデオを出している相手のタイルだけ残す。上をキャンバスの上半分、下を下半分に置く。ディスプレイキャプチャは足さない。「上」「下」は残す。
- 同じシーンに音声ソースを 2 つ置く。プロファイルもシーンコレクションも増やさない。
- 名前「猫の声」。ソースは音声入力キャプチャ。装置はマイク (Voicemod)。CABLE Output、マイク (NVIDIA Broadcast)、Windows の既定は選ばない。
- 名前「相手の声」。まずアプリケーション音声キャプチャで、対象は Discord。メーターが動かないときだけ、音声出力キャプチャで Voicemeeter Input (VB-Audio Voicemeeter VAIO) を選ぶ。Speakers (NVIDIA Broadcast)、スピーカー (2- USB PnP Audio Device)、Dummy Output / Voicemod、CABLE Input は選ばない。テストで両方の声が入った録画は、この Voicemeeter Input である。
- 両方の音声モニタリングはモニターオフ。ミキサーの「猫の声」と「相手の声」はミュートしない。グローバルのデスクトップ音声とマイクがミキサーにあるときは、この録画ではミュートする。このプロファイルでは未割り当てで、録画には入らない。
- 相手の録音が AI猫より小さいときは、ミキサーの「相手の声」だけを上げる。通話の再生音量ではない。Discord のスピーカーと M1 の音量は動かさない。今は「相手の声」を 0 dB から +6 dB にしてある。「猫の声」は 0 dB のまま。
- M1 の起動コマンドは変えない。Unity Video Capture が出てから Discord のカメラをそれにする手順も従来どおり。OBS は Discord の窓に加えて、この 2 つの音声ソースを録画する。M1 のコマンドには入らない。

Voicemod の手順は §9。M3.5 の BGV 差し替え・ループは、この節ではしない。

---

## 8. BGV（1本と、ランダムループ）

実運用の基本は EN。`--m0_repo_root C:\dev\M0_session_renderer_final_1_english`。BGV の mp4 は `C:\dev\M3.5_final\in\` のまま。言語では分けない。pose の EN パスは english リポ。JP の原本は残す。固定順の3本ループは撤回。device 番号は再クエリ。ops_zoom の合格コマンド全文は写さない。動作確認の起動はしない。

尺は pose.json の最終 `t_ms`。サンプル間隔は 40ms。動画の長さは別に取らない。`05052` の最終 `t_ms` は 26960。`040124` は 35760。動画と pose は組。混ぜない。

1本は、`--bg_video` と `--pose_json` を組で1本だけ渡す。

- `--bg_video C:\dev\M3.5_final\in\with1.mp4` `--pose_json C:\dev\M0_session_renderer_final_1_english\timelines\pose\pose_timeline_final_with1_4.json`
- `--bg_video C:\dev\M3.5_final\in\05052.mp4` `--pose_json C:\dev\M0_session_renderer_final_1_english\timelines\pose\pose_timeline_05052.json`
- `--bg_video C:\dev\M3.5_final\in\040124.mp4` `--pose_json C:\dev\M0_session_renderer_final_1_english\timelines\pose\pose_timeline_040124.json`

複数本は固定順にしない。素材は `with1.mp4`、`05052.mp4`、`040124.mp4`。各動画は頭から再生する。終わるか、バッチと同じ滞在の抽選（30秒・3分・5分。中心は3分）で次へ移る。次の素材は直前と違うものを乱数で選ぶ。pose はその動画の組で、先頭の `t_ms` から。最後まで行ったあとも同じ抽選を続ける。本番の `audio_ms` を歩行 BG の通し番号へ付け替えない。複数本の起動フラグは足さない。

実運用は BGV 1本のループである。複数本は起動しない。1本は上の組を1つだけ渡す。今のコードのまま使える。組が1つのとき `bg_walk` の active は false で、歩行ループは起動しない。pending は組が2つ未満では置かない。1本の `--loop_bg` は末尾で先頭へ戻る。

複数本のランダムループは将来の宿題である。未 Pass、未 Keep、未コミット。差分は消さない。idle silent 再開の2関数と一緒に Keep しない。本線の「種1の idle silent 再開」は閉じない。

できている（未 Pass・未 Keep・未コミット）:

- 1本指定は残る。複数本の歩行は組が2つ以上のときだけ動く。
- 決定は期限で pending。適用（`open=from_0`、pose の原点、`bg_active`、switch）は、その pose を焼くチャンクの直前。`133008` と `141902` の先頭 bake は pose 0。open は switch の後。
- 複数本で末尾を超えたとき、0 へ戻さず最後のフレームに留まる。virtualcam の末尾止めは `bg_walk_epoch > 0` のときだけである。`141902` の末尾到達は留まっている。

できていない（宿題。当面直さない）:

- 相手ターン中に体だけ進んで顔が止まること。`133008` の epoch 2 は BUFFERING で、shown_fg=1757、pose=866 のまま体が進み、再開の最初は pose 867 / bg 11（delta=-856）。epoch 3 はマイク送信のまま REBUFFERING で、shown_fg=3136、pose=1386 のまま `display_bg_idx` が進む。直前 enqueue から次 enqueue まで約 10.7 秒。`141902` の先頭 pose 0 と末尾で留まっていることは、この固着の修正ではない。
- `133008` の主観にある、リップシンクと BGV のズレ、音切れ。
- 先行通知は採用しない。

バッチの `build_bg_playlist`（M3.5 の `bg_scheduler.py`）は、動画の時間割りだけで、クリップごとの `pose_json` は持たない。live の実運用（1本）には繋がない。別プレイヤーは作らない。フラグ名は新規に発明しない。

---

## 9. Voicemod（Windows と Discord）

製品は Voicemod（https://www.voicemod.net/）。通った耳は `sess_discord_5min_en_subj_20261001_153913`。Pass / Keep ではない。この節の配線は次だけである。

- Voicemod の Input device は CABLE Output。
- hear my voice はオフ。
- Windows の録音の既定はマイク (NVIDIA Broadcast)。マイク / Voicemod は準備完了のまま、既定にはしない。無効にもしない。
- 再生の Dummy Output / Voicemod は既定にしない。
- Discord の入力はマイク / Voicemod。出力は Voicemeeter Input (VAIO)。
- M1 の `--audio_device` は CABLE Input。`--mic_input_device` はマイク (NVIDIA Broadcast)。
- デバイス番号は再クエリ。リテラルは焼かない。
- BGV は1本。

### Voicemod

1. Voicemod を開く。
2. Settings を開く。
3. Input device の一覧で **CABLE Output (VB-Audio Virtual Cable)** をクリックする。人間のマイクはクリックしない。マイク (NVIDIA Broadcast) はクリックしない。
4. Output device の一覧で **スピーカー (2- USB PnP Audio Device)** をクリックする。ヘッドホンはクリックしない。次へが出たら押す。
5. hear my voice を見る。オンならクリックしてオフにする。オフならクリックしない。

### Windows の録音

サウンドの録音タブを開く。

1. 録音タブのままにする。
2. 上の行がマイク、下の行が NVIDIA Broadcast の行を1回クリックする。
3. 既定値に設定をクリックする。
4. 緑のチェックと「既定のデバイス」がその行に付いたことを確認する。
5. OK。

マイク / Voicemod の行は準備完了のままにする。無効をクリックしない。右クリックの Enable は押さない。既定値に設定を、マイク / Voicemod にも CABLE Output にも押さない。

### Windows の再生

1. サウンドの再生タブを開く。
2. Dummy Output / Voicemod の行を見る。
3. その行に緑のチェックと「既定のデバイス」が無いことを確認する。
4. 付いているときは、その行の既定値に設定は押さない。Speakers (NVIDIA Broadcast) の行を1回クリックし、既定値に設定をクリックする。緑のチェックが Speakers (NVIDIA Broadcast) に付いたことを確認する。
5. 付いていないときは、既定値に設定をクリックしない。
6. OK。

### Discord

ユーザー設定の「音声」を開く。

1. マイクの一覧を開く。
2. **マイク (Voicemod)** をクリックする。Windowsデフォルトはクリックしない。CABLE Output はクリックしない。マイク (NVIDIA Broadcast) はクリックしない。
3. スピーカーの一覧を開く。
4. **Voicemeeter Input (VB-Audio Voicemeeter VAIO)** をクリックする。Voicemeeter In 1、In 4、In 5 はクリックしない。Speakers (NVIDIA Broadcast)、スピーカー (2- USB PnP Audio Device)、Dummy Output / Voicemod、CABLE Input はクリックしない。
5. 同じ画面の「プロフィールを入力」で **スタジオ** をクリックする。表記は「処理なしのオープンマイクで、そのままの音声になります」。音声の分離は選ばない。

### M1 の番号

起動のたびに再クエリする。番号はこのファイルに書かない。`$cableIn =` を空のまま渡さない。

```powershell
& C:\dev\M1_LLM_To_M2_TTS_united\.venv\Scripts\python.exe -c "import sounddevice as sd; print(sd.query_devices())"
```

ホストが `MME` の行だけを使う。`(N in, 0 out)` は録音、`(0 in, N out)` は再生である。

- `--mic_input_device` は、録音側で名前が **マイク (NVIDIA Broadcast)** の行。
- `--audio_device` は、再生側で名前が **スピーカー (VB-Audio Virtual Cable)** の行。日本語の一覧に CABLE Input という文字は出ない。この再生側が CABLE Input である。
- CABLE Output は録音側である。Voicemod の Input device であり、`--audio_device` にも `--mic_input_device` にも渡さない。
- マイク (Voicemod) は Discord の入力である。M1 の `--mic_input_device` には渡さない。

BGV は1本だけ渡す。153913 で通った組は `--bg_video C:\dev\M3.5_final\in\with1.mp4` と `--pose_json C:\dev\M0_session_renderer_final_1_english\timelines\pose\pose_timeline_final_with1_4.json`。複数本の引数は付けない。`--audio_player_rebuffer_target_ms` は 240。`--audio_route_profile zoom` は付けない。

### 今後の課題

直さない。

- 153913 の主観。顔の上下が激しいとき、BGV とリップシンク顔の位置がずれる。with1_1 はそのテストであり、直ったとは書かない。
- 顔の固着は未修正。turn 23 は REBUFFERING で shown_fg=3197、pose_idx=229 のまま display_bg_idx が進む。主観で目立たなかったことは修正ではない。
- 割り込みボタンは主観で2回、ファイルに届いたのは1回。turn 23、相手発話中、消したチャンクは 0。AI の再生キューは切っていない。
