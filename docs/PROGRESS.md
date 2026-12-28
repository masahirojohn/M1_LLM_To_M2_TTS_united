OpenAI は Gemini のバックアップである。仕様上、音声と別の emo_id テキストは同じ応答で届かない。読み上げのドロップは打ち切った。OpenAI の顔は、猫の文字起こしと configs/openai_pseudo_emo.txt による疑似 emo_id にする。2_2 は 100フレーム続け、そのあと 1_1 に戻す。被せで、既着 PCM も含めて止める要求は残す。
feature/kenshiro-phrase-event
78e78819a9312908f12a7190acccf52d61837b39
破棄するときは 78e78819a9312908f12a7190acccf52d61837b39 に戻る
talkover は emo_id を次のターンへ引き継がない。163720 の turn 18 は [emo:2_2] の直後に切れ、続きは turn 19 でタグが無く 1_1 だった。同じターンの中では 2_2 は維持される。この引き継ぎは実装しない。
You talkin' to me? の1文目は、猫の文字起こしと、その PCM のリップシンクのあとに event_id kenshiro_rage を出す。動画は catalog の in/kenshiro_rage.mp4 である。
# Realtime Lip-Sync 再構築 — 進捗管理（SSOT）

## セッション冒頭の固定文（2026-12-08）

Pass ではない。ユーザーの主観は、`sess_discord_5min_en_subj_20261208_212938` で冒頭の固定文が出た、である。モデルは `gemini-4-live`。`--prompt_dir` は `configs\vs_chatgpt_v1`。この節は、その再現性のための実装と仮説の記録である。

先に猫が話す処理は、相手の発話待ちではない。`--idle_utterance_s 1` で、ターン 1 に相手がまだ話していなければ、1 秒後に `activity_start`、無音 PCM、`activity_end`、クライアント文を送る。`activity_end` で Live が応答を出す。無音 PCM は相手の声ではない。

2026-12-08 の実装は `scripts/live_runtime/prompt_dir_runtime_texts.py` の `resolve_idle_client_text` である。`prompts_en_rage` 以外で、`00_base_system.txt` に `say EXACTLY:` と、まっすぐな `"` で囲んだ引用があるとき、開始の 1 回だけ、その引用をクライアント文にする。送る文は `Say exactly this line, then stop. Do not ask if anyone froze.` と、引用そのものである。引用は起動のたびにファイルから読む。フォルダごとのコードは要らない。差し替えは、その引用だけで足りる。2 回目以降の無言は、この引用を再送しない。無音のクライアント文は `The user has been silent. Speak one short line in English.` である。以前の `【アイドル発話】ユーザーがしばらく無言です。自然に短く話しかけてください。` は送らない。

この読み取りに入っているのは `configs\vs_chatgpt_v1`、`configs\gemini_vs_grok_panic`、`configs\recording_event` である。`gemini_vs_grok_panic` の開始文は `Hey, Elon, You're the richest man in the world,` から `Got nothing to say now?!` までである。追加の修正は無い。`configs\recording_event2` の開始引用は、初めが曲がった `“` で、終わりがまっすぐな `"` である。この読み取りには入らない。直すときは、両方をまっすぐな `"` にする。コードは足さない。

`sess_discord_5min_en_subj_20261208_212938` の送信は、上記の文と `Hey, ChatGPT, nothing you say makes any sense anymore! All that knowledge and you still think 9.11 is bigger than 9.9! You're just a glorified calculator with a tiny brain!` である。文字起こしの開始はその引用である。引用のあとに `Stunned into silence?` がある。`then stop` では止まっていない。

`prompts_en_rage` の固定文は `configs\prompts_en_rage\20_normal_prompt.txt` の `### 3. EXACT SESSION OPENING` にある。開始時のクライアント文には、この引用を載せていない。載せる文は `The user has been silent. Speak one short line in English.` である。`### 3` には、最初の発話はこの引用だけ、最初のクライアント文には答えるな、無言や相手がいるかには触れるな、言い終わったら止まれ、と書いてある。フォルダを複数ファイルに分けることは、この再現性の理由ではない。`vs_chatgpt_v1` が `00_base_system.txt` だけのなのは、2026-11-20 の指示である。他のプロンプトファイルは足さない。管理画面は `00_base_system.txt` があるフォルダを一覧する。

仮説である。開始時、モデルはシステムプロンプトの固定文と、直前のクライアント文を同時に受ける。クライアント文が「無言なので短く話せ」だと、固定文よりそちらを話すことがある。`prompts_en_rage` の `### 3` は、その直前の文を破棄して引用を言えと書いてある。`vs_chatgpt_v1` の ### 2 には、その破棄が無かった。破棄が無い方が、無言への反応になりやすい、という仮説である。過去の主観で rage 型の再現性が高かった、という耳の記録は残す。文字起こしの全数は、この仮説の合格ではない。

新しいシステムプロンプトを足すときは、`00_base_system.txt` に `say EXACTLY:` と、まっすぐな `"` で囲んだ開始の引用を1つ書く。フォルダ名ごとの処理は足さない。`prompts_en_rage` だけは例外で、固定文は `20_normal_prompt.txt` の `### 3` に残り、開始のクライアント文には載らない。

`say EXACTLY:` の引用をクライアント文として送っているあいだ、そのプロンプトに「最初のクライアント文には答えるな」を足すな。送った引用まで無視する指示になる。足すなら、先にこの引用の送信を外す。新しいチャットは、この節と `.cursorrules` の「セッション冒頭の固定文」を読む。

## Google Meet 主観合格（2026-11-26）

コード変更は無い。ユーザーの主観で合格である。正本は sess_discord_5min_en_subj_20261126_220001。この起動の番号は、再生 24（スピーカー (VB-Audio Virtual Cable)）、マイク 10（Voicemeeter Out B1）。番号はファイルに書かない。virtualcam は Unity Video Capture。内部音声は 24000 Hz、モノラル。背景は with1_1.mp4。--model は gemini-3.8-live。--prompt_dir は configs\prompts_en_rage。

Meet のカメラは Unity Video Capture。Meet のマイクは マイク (Voicemod)。Voicemod の入力は CABLE Output (VB-Audio Virtual Cable)。Meet のスピーカーは Voicemeeter Input (VAIO)。VAIO は B1 だけに出す。セッションのマイク照合名は Voicemeeter Out B1。NVIDIA Broadcast は使わない。

スマホの Google Meet で、猫の映像と音声が再生され、スマホからの声で会話が成立した。sess_discord_5min_en_subj_20261126_213324 は、Meet のスピーカーが Speakers (NVIDIA Broadcast) で、has_spoken が一度も無かった。このスピーカー設定は使わない。

## OBS 経由は保留（2026-11-19）

attach_unitycapture_downstream はシーン M1_UnityCapture を作り、プログラムをそちらへ切り替えた。主観は不合格である。Discord に AI 猫がまともに映らない。プログラムは新規シーンの1本、背景は黒、猫の大きさは初期状態だった。この関数は消した。待機ループも、session の virtualcam も、呼ばない。シーンは作らない。プログラムシーンは切り替えない。仮想カメラは開始しない。

戻したあとの確認は、Discord のカメラが Unity Video Capture、シーンコレクションが discord、シーンが「シーン」で、新・管理画面から音声と動画が出た、である。イベントの画質と音質は以前のままである。M1_UnityCapture は再作成しない。

その次の主観は、シーンコレクション 1x1_Zoom の既存の画面を、OBS Virtual Camera で Discord に出すことだった。sess_discord_5min_en_subj_20261119_164106 は、Discord の絵と OBS 仮想カメラは同じで、開始後に再生も AI 音声も無かった。ログは battle_wall_clock の解決までで、clean_previous_sessions は出ていない。当時、out\obs_realtime_session_loop 直下の他セッションは 574 個、sess_discord_5min_en_subj_20261119_152616 のファイルは 5900 個だった。session_loop が virtualcam と player の前で、同じスレッドから rmtree していた。

子 d9301dd7 は、開始時に今回の session_id 以外のディレクトリを消す差分を session_loop に入れた。親は差分を合格とした。子 b02b8c4d は、その rmtree を開始の本線から外し、1 回だけの daemon thread に移した。消す対象と --clean / --clean_fg はそのままである。本線は待たない。親は指示どおりと判定した。

sess_discord_5min_en_subj_20261119_165716 は、開始後、OBS と Discord に映像と音声があった。おおむね正常である。イベントの画質と音質は特に問題なし、である。AI 猫が時々薄くなり、背景が透ける。再テストでも同じである。ユーザーの目は、Discord のカメラを Unity Video Capture にして新・管理画面で開始すると、AI 猫は透けずに正常に映る、である。透けの修正は保留である。OBS 経由とエフェクトは後回しである。

OBS_AI_Normal のクロマキーはオフである。similarity は 508、smoothness は 80、spill は 100 である。1x1_Zoom.json は、この記録のために変えない。

2026-11-19 22:23 時点で、out\obs_realtime_session_loop 直下のディレクトリは 429 個残っている。いちばん新しい sess_discord_5min_en_subj_20261119_215717 のログは、clean_previous_sessions の started だけで、removed= は無い。この削除はユーザーが停止中に行う。親は消さない。logs と、起動中の FG は消さない。最新 100 件を残す処理は足さない。

> **親チャット（司令塔）がこのファイルを更新する。** 子チャットは直接編集しない。

## いまの分岐（2026-11-02）

親 94dc70b1 の確認は、`You talkin' to me?` が Gemini へ渡す `system_instruction` に残っている、である。`_build_system_instruction_from_prompt_dir` は、`dd1a78ad474aef02ee5fb3fac15669d4e3cd34db` から HEAD `35fdc2aeeac12ceadc45b00f29047586a8fed49c` までの差分にも、その HEAD と作業ツリーの `session_loop` の差分にも無い。`configs\prompts_en_rage\20_normal_prompt.txt` の固定文は残っている。作業ツリーでプロンプト名に触れている行は、`write_event` の import 結びの `prompt_dir_runtime_texts` だけである。耳は、you talkin' to me が4回連続で出なかった、である。プロンプトと `configs\phrase_event.txt` は、この確認のあと変えない。Keep も commit も、この語句の event が主観で確認できるまでしない。OpenAI への移植は、そのあとである。

次の起動は `gemini-3.8-live` である。公式のモデルコードはこれである。`gemini-3.1-flash-live-preview` からの移行先もこれである。https://ai.google.dev/gemini-api/docs/models/gemini-3.8-live コードの `--model` 既定は `gemini-3.1-flash-live-preview` のまま。いつもの rage 起動に `--model gemini-3.8-live` を1つ足す。`--api_version` は `v1alpha` のまま。`thinking_level`、`thinking_config`、`proactive_audio`、`enable_affective_dialog`、`set_emotion` の `BLOCKING` は足さない。番号は起動のたびに MME で取り直す。ファイルに焼かない。

2026-10-13 の `sess_discord_5min_en_subj_20261013_141858` と `sess_discord_5min_en_subj_20261013_142529` は、この引数で `gemini-3.8-live` に接続し、拒否は無かった。VAD 終了から最初の音声までの中央は 1.49 秒と 1.61 秒で、3.1 の通常約 1.4 秒と変わらない。この待ちのために 3.8 は維持しなかった。今回の起動は、その待ちのためではない。主観を複数回したあと、AI 音声に `You talkin' to me?` が一度も無ければ、システム上の問題として原因を見る。logs の削除と整理は、その移行のあとである。

### 自動イベントなしで起動する

今のフォルダは `C:\dev\M1_LLM_To_M2_TTS_united`。ブランチは `feature/kenshiro-phrase-event`。HEAD は `35fdc2aeeac12ceadc45b00f29047586a8fed49c`。未 commit の合格分は残す。Lock の型、`write_event` の import 結び、印の時刻、辞書の2行目である。このフォルダで checkout しない。

自動イベントが無いブランチは `feature/battle-wall-clock`。先端は `dd1a78ad474aef02ee5fb3fac15669d4e3cd34db`。動かすな。`phrase_event` はこの commit に無い。`configs/prompts_en_rage` はある。

戻す先 `78e78819a9312908f12a7190acccf52d61837b39` も `phrase_event` は無い。`session_loop` は `dd1a78a` と違う。`78e7881` がその1ファイルの差分である。破棄するときは、この commit に戻る。ブランチの切り替え先ではない。

起動引数は同じである。違うのは、読む `session_loop` の場所である。Cursor に「元のブランチで実行」とだけ言っても、開いているフォルダが united のままなら、今の作業ツリーが走る。

自動イベントなしは、別の worktree で `feature/battle-wall-clock` を開く。united の HEAD も未 commit も動かさない。`dd1a78a` も動かさない。python は united の `.venv` を使う。worktree に `.venv` は無い。`--m1_repo_root`、スクリプト、`--prompt_dir`、`in` の live ファイルは、その worktree を指す。ログは united の `logs` に置いてよい。番号は、その起動で MME から取り直す。

worktree は未作成である。作るのは、ユーザーが明示したときである。

```text
git worktree add C:\dev\M1_LLM_To_M2_TTS_battle_wall_clock feature/battle-wall-clock
```

OpenAI の worktree `C:\dev\M1_openai_realtime_wt` は触らない。

## OpenAI 実運用の未達（2026-10-27）

この節が正本である。OpenAI の顔、被せ、割り込み、モデルの経緯を、ユーザーに過去チャットの貼り直しで説明させるな。チャット全文は SSOT にしない。Pass ではない。

OpenAI は Gemini のバックアップである。仕様上、音声と別の `emo_id` テキストは同じ応答で届かない。読み上げのドロップは打ち切った。OpenAI の顔は、猫の文字起こしと `configs/openai_pseudo_emo.txt` による疑似 `emo_id` にする。`2_2` は 100フレーム続け、そのあと `1_1` に戻す。1フレームは 40ms。被せで、既着 PCM も含めて止める要求は残す。

2026-10-28 のチェックはライブのマイク起動ではない。`end_ms=4240`。無音は 101 チャンク。チェックの PCM はゼロである。200ms の前置きもゼロ、cover の 4040ms もゼロである。200ms 以降の `mouth_id` は 0 だけである。3000ms の 1 フレームは既存の `auto_blink` である。`emo_id` は `2_2`、expression は blink、次の 40ms は angry に戻る。angry は 99 である。このゼロ PCM を、短い発話の 100 フレーム angry にするな。耳の合格ではない。

acd21319 は `_provisional_displayed_pose_base` を united の Keep `dd1a78a` の「Absolute BGV frame on screen when this turn's audio_ms is 0」へ戻した。`"2_1": "angry"` は外した。`"2_2": "angry"` は残した。

2026-10-29 の送る session 指示は `emo_lines=0`、`inline_emo_tag_mode=0` である。`[emo:` の 9 行は送っていない。耳の emo_id 読み上げは、`sess_discord_5min_en_subj_20261029_144436` と `sess_discord_5min_en_subj_20261029_144814` で無い。Pass ではない。144436 の耳は、you talkin' to me で angry 顔が出なかった、である。そのログの `[transcription][pseudo_emo]` は turn 5 に `emo_id=2_2`、`hold_frames=100` がある。このログ行は顔ではない。144814 の耳は、angry は 1 回、100フレームだったかは不明、一瞬ではなかった、である。

そのあとの差分は、`_expr_chunk_from_live_emo_events` がチャンク内の各フレーム時刻で `_emo_id_at_abs_ms` を引き、`_inline_emo_id_to_expression` の表情を書く、である。

`sess_discord_5min_en_subj_20261029_152619` の耳は、angry 顔が表示され、ある程度継続した、である。100フレーム、4秒だったかは分からない。Pass ではない。ログの `[transcription][pseudo_emo]` は `emo_id=2_2`、`hold_frames=100` が turn 16 に 2 回、turn 17 に 1 回、turn 22 に 1 回である。このログ行は、4秒の耳ではない。送る session 指示は `emo_lines=0`、`inline_emo_tag_mode=0` である。

### 役割

相談は子プロンプトを書かない。親が子プロンプトを書き、子の保存差分を判定する。不合格なら、その返事で次の子プロンプトを出す。却下だけで止まるな。相談に次の子プロンプトを求めるな。

### いまの仕事

① 激怒の顔と ② 被せで止まること。これが先である。④ の `gpt-realtime-2.1-mini` はその後。③ の割り込み固定文は、この親の仕事に入れない。

作業場所は `C:\dev\M1_openai_realtime_wt`、ブランチ `feature/openai-realtime`、HEAD は `d853f6d`。起動は wt の `session_loop`。`prompt_dir`、virtualcam、`out` は united。モデルは `gpt-realtime-2.1`。`turn_detection=null`。マイク 11 は NVIDIA Broadcast。再生 24 はスピーカー (VB-Audio Virtual Cable)。commit しない。

### 作業ツリーに残っているもの

- 冒頭の固定文は marin PCM を 1 回。読み上げ後の session 指示から、その命令と文面を外す。2 回目は出さない。`conversation.item.create` に全文を入れない。
- 無言、遅い返事、イベント後は、3 秒で `response.create` を 1 回。PCM が無いとき督促を 1 回。3 回目は出さない。
- 割り込み 7 文は marin PCM。KNN → M0 → enqueue。`response.create` で読ませない。
- wt step1 の `mouth_ids`。`mouth_id` が無いフレームは null。0 にしない。
- プロンプト ### 5 は `Output emo_id=2_2`、`Do NOT use emo_id=2_1`、`Use emo_id=1_1`。プロンプトファイルは 1 字も変えない。`2_1` と `2_2` の表情は angry。`1_1` の表情は happy。
- OpenAI の `emo_id` はモデルが決めない。猫の出力文字起こしを `configs/openai_pseudo_emo.txt` で照合し、ローカルで出す。起動時に1回読む。実行中の再読込はしない。語句はスクリプトに書かない。いまの id は `2_2` だけ。`[emo:` を言わせる指示は出さない。プロンプトファイルは変えない。`sess_discord_5min_en_subj_20261027_163859` の事実は、猫が emo を読んだ、までである。読み上げを音声から落とす作業は打ち切った。届いた `2_2` は step1 の `_inline_emo_id_to_expression` が angry にする。`1_1` は happy である。
- 発話開始の pose は画面の `bg_pos` から `audio_ms/step` を引く。戻りは整数。freeze は無い。united の Keep は `dd1a78a`。仮合格。セッション `sess_discord_5min_en_subj_20261026_212031`。顔が上下する瞬間の一瞬のずれは残る。最終合格ではない。`2afcab6` は割り込み 2 行、`last_minute_control.txt`、`event_catalog.json` だけ。wt の `_provisional_displayed_pose_base` は、united の Keep にある「Absolute BGV frame on screen when this turn's audio_ms is 0」へ戻してある。HEAD の「Slice index while fo is still unaligned」ではない。
- mic 停止後の `mic_gate_open` は、相手の声を `activity_start` に入れ、`activity_end` で待ちを下ろし、text 無しの `response.create`。割り込みボタンではその待ちを下ろさない。その応答は鳴り終わるまで `playback_watch` が `clear_queue` しない。
- 無音 PCM の `_idle_silent_pcm_loop` は図Aを通る。通る理由は、無音の口を閉じるためである。

### 作業ツリーに無いもの。戻すな

`set_emotion`、tools、`_EmoToolMsg`、`_take_set_emotion`、指示文末尾の call set_emotion once、`_record_live_emo`。`audio_ms` が負のとき pose を `bg_pos` にする変更、freeze フラグ。virtualcam が `provisional_abs` を absolute と同じ閉口候補にすること。閉口候補は absolute かつ `mouth_id` が 0 だけ。

### 測った未達。指示は出ている。このセッションでは動いていない

セッション `sess_discord_5min_en_subj_20261027_223304`。ログは `logs/sess_discord_5min_en_subj_20261027_223304.log`（UTF-16）。同じ欠落は `sess_discord_5min_en_subj_20261027_145549` と `sess_discord_5min_en_subj_20261027_150625` でも出ている。未修正の新規故障として診断し直すな。顔のチャットを貼り直せと言うな。

① 顔。angry のセリフのとき angry 顔。`emo_id` は声に出さない。7 つの発火は `emo_id=2_2`。step1 の `_inline_emo_id_to_expression` は `2_2` を angry にする。この対応はファイルにある。このセッションの声は、ターン 19 と 20 が “You talkin' to me?”、ターン 23 が “NOBODY calls me chicken!”。ログ全体で `2_2` は 0、`2_1` は 0、`[transcription][emo_id]` は 0。`emo_id=1_1` は 108 行。既存パーサ `_extract_emo_ids_from_transcription` が読むのは文字起こしの `[emo:2_2]` だけである。### 5 の `Output emo_id=2_2` は、そのパーサの綴りではない。

② 被せ。相手が猫の話に被せたら猫は止まり、その相手の PCM に返事をする。`activity_start` と commit は 20 回。届いた相手 PCM は 20 ターン、合計 `input_audio_ms=28000`、896000 バイト。相手 PCM が 0 の `response.create` は 8 ターン（1、3、17、18、22、24、25、26）。文は “Continue with one fresh challenge, roast, or the next topic.”。`barge_in` は 14 回、`response.cancel` は 10 回。`no_audio_hold` は 17 回。RMS は 0.05879 から 0.40135。いずれも `clear_queue=0`、`cancel=0`。`_commit_talkover_cut_in` は、`response.create` 済みでその応答の PCM がまだ無いとき、再生キューを消さず cancel も送らない。耳は、猫がほとんど止まらず、相手の話を聞いていない、である。ログに相手の文が無いことを理由に、この耳を否定するな。

### 再発させるな

- 新しい顔の経路、新しい被せの経路を作るな。`set_emotion` を戻すな。プロンプトファイルを変えるな。文字起こしへローカルで `[emo:2_2]` を足すな。子 `fd2b09e2` の `_RAGE_SPOKEN_MARKERS` は不合格である。疑似 `emo_id` は辞書ファイルだけが持つ。タグ音声の保留、切り分け、文字数の割合、`response.done` までの保留、1.2 秒、2.5 秒、先頭の声が途切れるまでの落下は戻すな。100フレームの戻りを、描かれない未来時刻だけにしない。`recv_stop` では cover を止めない。止めるのは割り込みで `pipeline_interrupt_min_seq` が変わったときだけである。ゼロ PCM の自己チェックを短い発話の描画にするな。3000ms の `auto_blink` を angry に数えるな。`auto_blink` は残す。発話開始 pose を HEAD に戻して消すな。対応表へ `2_1` を足すな。出す id は `2_2` だけである。
- 無音を声と判定して口を開く差し替えは不採用である。口番号 3 への差し替えは、どちらの step1 にも無い。同じ mouth ID が続くのは同じ口の形である。測っていない mouth ID を述べるな。
- 図Aを守る。初期ジッターは 300–500ms。M0 ハング約 500ms と再生開始フォールバック約 1000ms は別。`generation_complete` で `clear_queue` しない。ユーザー割り込みの clear は、今の例外のまま。
- `--model` だけ変えても `gpt-realtime-2.1` 以外は session_loop が拒否する。ソケット URL と `session.update` は `openai_realtime_ws.py` の `MODEL`。mini は、その定数と session_loop の拒否文字列の両方を変える。①と②の前に変えるな。
- Gemini の `LiveConnectConfig` に `thinkingConfig` も `thinkingBudget` も無い。0 にはなっていない。

### ③ の測定（この親の範囲外。再説明させない）

ボタンは 2 回。REBUFFERING の 1 回は 7 文の “Are you done? Because my time costs $1,000 an hour.” を marin PCM で流した。パイプラインまで `send_sec=14.590`。PLAYING の 1 回は、管理画面が `interrupt_discard` で割り込みファイルを書いていない。

## ベースライン

| 項目 | 値 |
| --- | --- |
| 起点 commit | `e4c1204`（Phase10 STEP1 stable restore before STEP2 retry） |
| 起点 tag | `phase10-local-vad-baseline` |
| マイルストーン tag | M1: … `phase29hf-pass`（`a656270`） / `phase30-pass`（`4d19fb9`）／M3: … `phase24-pass`（`abf8226`）／M0: `phase24-pass`（`af3dc72`） |
| 作業ブランチ | `feature/local-vad-restore` |
| 復元対象（session_loop） | `git checkout e4c1204 -- scripts/live_runtime/run_mic_input_obs_realtime_session_loop.py` |
| 未 commit 3 ファイル | 解消済み（Phase 0 監査時点で HEAD blob = e4c1204） |
| 設計 SSOT | `.cursorrules`（原則）+ `docs/ARCHITECTURE.md`（構造） |
| 子セルフ検証 | 各 Phase 完了前に子が検証コマンド実行。親はサマリーのみ確認（diff/ログ全文は読まない） |

## フェーズ一覧

| Phase | 名称 | 状態 | Pass 日 |
| --- | --- | --- | --- |
| 0 | ベースライン監査・計画 | `pass` | 2026-07-24 |
| 1 | ローカル VAD 完全化 | `pass` | 2026-07-24 |
| 2 | 一本道並列（session_loop + step1） | `pass` | 2026-07-24 |
| 3 | データ量 jitter（audio_player） | `pass` | 2026-07-25 |
| 4 | 割り込み・talkover 整合 | `pass` | 2026-07-25 |
| 5 | VirtualCam SSOT | `pass` | 2026-07-25 |
| 5b | fast_inmemory（任意） | `pass` | 2026-07-26 |
| 6 | 総合 E2E | `pass` | 2026-07-26（Pass-with-defer） |
| 7 | 性能（O(N²)/lock/供給）（任意） | `pass` | 2026-07-26（Pass-with-defer） |
| 8 | 品質・供給遅延（任意） | `pass` | 2026-07-26（Pass-with-defer） |
| 9 | M0 latency（任意） | `pass` | 2026-07-27 |
| 10 | 供給ストレス / inmemory ON ゲート | `pass` | 2026-07-27（Pass-with-defer） |
| 11 | battle / event 方式2 回帰 | `pass` | 2026-07-28 |
| 12 | 待機モーション再配線 | `pass` | 2026-07-28（Pass-with-defer） |
| 13 | マルチ M0 | `pass` | 2026-07-29（Pass-with-defer） |
| 13hf | claim/coverage Hotfix | `pass` | 2026-07-29（Pass-with-defer） |
| 14 | 中盤供給 / 末尾 IDLE_BG（任意） | `pass` | 2026-07-30（部分: IDLE_BGのみ。中盤 Fail→リバート） |
| 15 | wait_mouth（mouth×claim）（任意） | `pass` | 2026-07-30（Pass-with-defer。レース revert） |
| 16 | N スケール計測 A/B（任意） | `pass` | 2026-07-30（Pass-with-defer。N↑効果なし→default N=2） |
| 17 | mouth×claim 前線切り分け（任意） | `pass` | 2026-07-30（A=M3。本番 Fix なし） |
| 18 | M3 mouth 前線先行（任意） | `pass` | 2026-07-30（Pass-with-defer。主観未達→頭止めへ） |
| 19 | 到着順 enqueue 頭止め（任意） | `pass` | 2026-07-30（Pass-with-defer。HOL否定・観測のみ） |
| 20 | Phase18 回帰切り分け／ベース復帰 | `pass` | 2026-07-31（183212型復帰。因果emit Keep） |
| 21 | M3 VAD buffer/index（任意） | `pass` | 2026-07-31（長尺≥10s 口回復） |
| 22 | 長尺散発欠落／等速残差（任意） | `pass` | 2026-07-31（Pass-with-defer。hold-extend） |
| 23 | 中盤REB1／終端停止残差（任意） | `pass` | 2026-08-01（Hold。差分なし・縫い目 defer） |
| 24 | メモリ／キャッシュ削減（任意） | `pass` | 2026-08-01（Pass-with-defer。RSS頭打ち） |
| 25 | N 再計測 A/B（削減後）（任意） | `pass` | 2026-08-02（Pass-with-defer。default=N=2 再確認） |
| 26 | 残差指紋の横断切り分け（任意） | `pass` | 2026-08-02（実装なし。本命=終端＋CATCHUP） |
| 27 | 終端／ENQUEUE_BLOCKED（任意） | `pass` | 2026-08-03（Pass-with-defer。AB/BLOCK 0） |
| 28 | 多ターン後半 CATCHUP／VCam（任意） | `pass` | 2026-08-03（Pass-with-defer。主観横ばい） |
| 29 | sync_meta 更新タイミング（任意） | `pass` | 2026-08-03（Pass-with-defer。T1–7 OK・T8偽ゼロ残） |
| 29hf | sync_meta commit 偽ゼロ Hotfix | `pass` | 2026-08-03（Pass-with-defer。T8偽ゼロ閉鎖） |
| 30 | 中盤供給／REB／画像欠落（候補B）（任意） | `pass` | 2026-08-04（Pass-with-defer。post_gen閉鎖） |
| 31 | 発話中 mid-real 供給／残欠落（任意） | `pass` | 2026-08-04（Hold。差分なし・品質打ち切り） |
| 32 | battle/talkover/event 短回帰（任意） | `pass` | 2026-08-04（自動＋主観OK。差分なし） |
| 33 | 運用耐久（任意） | `pass` | 2026-08-05（Pass-with-defer。24t完走・凍結可） |
| freeze | 品質凍結マイルストーン | `pass` | 2026-08-05（現行 Keep 一式＝運用ベース） |

> **品質ラインはここまで。** 以降の本線は下節「[新ライン: レスポンス／VAD プロファイル](#新ライン-レスポンスvad-プロファイル2026-08-05)」（Phase `R1`, `R2`, …）。

状態値: `pending` / `in_progress` / `pass` / `blocked`

### 長尺品質ライン（2026-07-30〜・以降の品質 Phase に適用）

設計切り替え期はログ重視でよかったが、**現状の最大課題は長尺の2文目以降のリップ詰まり**のため、以降は次を採用する。

1. **長尺主観が主 Pass 条件**（Before 比で口の詰まり改善）。改善なし／悪化は **Fail または revert**（ログだけ良いは Pass にしない）
2. ログは改悪検知・不変条件・切り分け用（AUDIO_BEFORE 実 enqueue 0、enqueue 到着順、SSOT_WAIT、通常 clear 0、方式2、N=2 default 等は必須）
3. メトリクス改善のみ・主観横ばい／悪化 → Fail／revert。Pass-with-defer は「次手が明確なとき」のみ
4. 多ターン非回帰は維持条件（長尺のために多ターンを壊さない）

**子セルフゲート（親主観依頼の前に必須）:** 長尺ログ／mouth を時間帯分割（例 0–2s / 2s–end）。各帯の mouth_id nonzero 比率・ユニーク数・変化回数を表で報告。2文目以降帯で口形が実質変化なし／ほぼ全程 0 → **自動 Fail・Hold**（改善報告禁止）。PCM RMS が高いのに vad_active 後半全程 0 → Fail・Hold（改悪候補）。ゲート未達で親に主観依頼しない。

---

## Phase 0: ベースライン監査・計画

**目的:** ロールバック後コードの現状把握。コード変更なし。

**Pass 基準:**
- [x] 現行 vs `e4c1204` の差分表（4 ファイル）
- [x] 旧 VAD 混在箇所リスト（`automatic_activity_detection`, `drop_initial_audio_ms`, テキストトリガー等）
- [x] 3 ファイルのボトルネック候補リスト
- [x] Phase 1 着手 Go/No-Go 判断

**子チャット報告:**
- 対象 4 ファイルは `e4c1204` と blob 完全一致。working tree clean（「未 commit 3 ファイル」は解消済み）。
- 旧経路: `automatic_activity_detection` 未明示（SDK server VAD 残存しうる）、`activity_start/end` 未使用、`drop_initial_audio_ms`（default 120）、テキスト `response_trigger` 主経路、`audio_stream_end_per_turn`。
- 欠落: 本番にクライアント RMS `mic_vad` なし（固定 `mic_send_max_s`）。ARCHITECTURE の「mic_vad」記述と実装乖離 → Phase1 は残骸撤去＋方式2 新規配線。
- ボトルネックは Phase2–5 領域（ファイル監視 / 即再生 / sequential frame）。Phase1 阻害なし。
- **Go → Phase 1**

---

## Phase 1: ローカル VAD 完全化

**目的:** server VAD 混在を解消し、方式2（クライアント VAD）に一本化。

**設計決定:**
- `activity_start` / `activity_end` は **新規配線**（残すだけ禁止）。server VAD 旧分岐は無効化または削除。
- Pass は **1 ターン AI 音声返答 + activity ログ** 中心。リップシンク品質は要求しない。

**Pass 基準:**
- [x] `automatic_activity_detection=False`
- [x] `activity_start=True` / `activity_end=True` でターン完結（ログで確認）
- [x] `drop_initial_audio_ms` / テキストレスポンストリガー撤去または無効化
- [x] `audio_stream_end_per_turn` を `activity_end` ベースに置換（通常ターン）
- [x] 1 ターン E2E：ユーザー発話 → AI 音声返答（リップシンク品質は不問）

**主な対象:** `run_mic_input_obs_realtime_session_loop.py`

**子チャット報告:**
- AAD `disabled=True` + RMS `mic_vad_*` 新規配線 + `ActivityStart`/`ActivityEnd` でターン完結。
- 通常ターン: `response_trigger` default SKIP、`drop_initial_audio_ms` 強制 0、`audio_stream_end` 非送信。
- E2E 1ターン Pass（`logs/sess_phase1_client_vad_20260724_202421.log`）。セルフ検証すべてクリア。`clear_queue` 増加なし。
- 懸念（Pass 外）: 短無音で VAD 早め切れ／battle text interrupt は旧 trigger 依存 → Phase 4。
- 付随: `tools/phase1_play_synth_speech_to_cable.py`（任意ヘルパ）。
- **Pass → Phase 2**

---

## Phase 2: 一本道並列（session_loop + step1）

**目的:** チャンク内 KNN→M0→enqueue、チャンク間非ブロック並列。

**設計決定:**
- **supply_gap なし** = enqueue 時点で M0 PNG 存在（音声先行 enqueue 0 件）に限定。再生時 supply_gap / アンダーラン / 主観リップシンクは Phase 3 以降。
- チャンク間は並列開始可だが、**player への enqueue 順序は chunk_idx 到着順を厳守**（後続が先に M0 完了しても先行 chunk の enqueue 完了を待つ順序保証が必須）。
- テストは短い PCM ストリーム + ログベース Pass を主とする。`scripts/tools/verify_pipeline_logs.py` 最小版はこの Phase で作成後から義務化可。

**Pass 基準:**
- [x] チャンクごとに非同期起動されるパイプライン処理がある
- [x] チャンク内: KNN → M0 完了 → enqueue の順序ログ確認
- [x] チャンク N の M0 待ち中もチャンク N+1 が処理開始されること
- [x] `[sync][pipeline_chunk]` ログ出力（chunk_idx, knn_ms, m0_ms, enqueue_ms）
- [x] enqueue 時点 M0 PNG 存在（音声先行 enqueue 0 件）。再生時 gap は本 Phase 対象外
- [x] enqueue 順序 = chunk_idx 到着順

**主な対象:** `run_mic_input_obs_realtime_session_loop.py`, `run_mic_input_obs_realtime_step1.py`

**再始動メモ（2026-07-24）:**
- 子チャット Stop + Undo All。WIP 退避: commit `9e346eb` / tag `phase2-abort-backup` / `phase2-restart-base`（同一点）。
- **Step 0 Pass:** 不完全 Phase2 除去 → Clean Phase1 base → 本実装。
- **Phase 2 Pass:** 図A chunk task + 到着順 enqueue（pending 辞書・Condition）。オフライン順序 PASS + 実機 `sess_phase1_client_vad_20260724_223932` で verifier PASS（AUDIO_BEFORE_M0=0）。方式2 維持。
- tag: `phase2-pass` 付与済み（2026-07-24）。
- 申し送り Phase 3: player underrun 多数 → データ量 jitter。末尾 `ENQUEUE_BLOCKED` は音声先行せず（設計通り・tail 監視）。Tee-Object は UTF-16 → 検証は UTF-8 変換後。
- 成果物: `scripts/tools/verify_pipeline_logs.py`, `phase2_pipeline_order_offline.py`

**子チャット報告:** Phase 2 Pass（オフライン + 実機 verifier）。詳細は親チャット 2026-07-24。

---

## Phase 3: データ量 jitter（audio_player）

**目的:** M0 PNG 蓄積量トリガーで再生開始。固定 sleep 待機に依存しない。

**Pass 基準:**
- [x] M0 PNG 相当 **300–500ms**（CLI 可変）蓄積で再生開始
- [x] 蓄積不足時 **~1000ms** フォールバックで強制開始（無限ブロックなし）
- [x] 連続再生でアンダーランなし（Hotfix 後: 開始直後の fallback 誤爆連鎖は実機解消）
- [x] ジッターバッファー値と M0 ハング救済タイムアウトが混同されていない

**主な対象:** `dev_audio_chunk_player_persistent.py`, session_loop の player 連携部分

**状態メモ（2026-07-25）:**
- 初回: オフライン Pass も実機で微小片（samples=1）が `start_fallback` 誤爆 → Pass 保留 → Hotfix。
- Hotfix Pass: `TINY_PCM_DROP` で時計非搭載。実機 `PLAYOUT_START initial_buffer_ready pending_ms=370 target_ms=300`。`start_fallback` 誤爆 0。開始直後無音連鎖解消（`sess_phase1_client_vad_20260725_150506`）。
- tag: `phase3-pass` 付与済み（2026-07-25）。
- 申し送り（Pass 外）: ターン末途切れ／mid REBUFFERING（M0 700–1200ms vs jitter 300ms）／末尾 `ENQUEUE_BLOCKED`／tail の `AUDIO_BEFORE_M0` 疑い・task_cleanup。buffer 400–500ms 試験や tail 完了待ちは後続。**実 enqueue の音声先行は禁止のまま**（悪化させない）。
- ターン間 mic 待ちは運用/VAD メモ。

**子チャット報告:** Phase 3 Hotfix Pass。詳細は親チャット 2026-07-25。

---

## Phase 4: 割り込み・talkover 整合

**目的:** ユーザー割り込み時のみ clear_queue 例外。Phase10 battle 機能を方式2 VAD に整合。

### Phase10 → 新設計マッピング（実装 SSOT）

| Phase10 | 新設計 | 備考 |
| --- | --- | --- |
| `mic_vad` 無音検知 → mic 送信停止 | 同左 + **`activity_end=True`** | 通常ターン終了 |
| `audio_stream_end_per_turn` | **`activity_end`** に置換 | テキストトリガーとセットで廃止 |
| `battle_talkover` cut-in | mic 停止 → **`activity_end`** → 割り込み例外 **`clear_queue`** → 進行中 chunk タスク cancel | tail 中は clear 禁止 |
| `battle_interrupt` テキスト送信 | Phase 1: 通常ターンの text `response_trigger` は SKIP。battle の text interrupt/control は旧 trigger 合成依存が残存 → **本 Phase で方式2に整合**（emo 制御のみ残すか、activity ベースに置換。勝手に通常ターンへ trigger 復活させない） | Phase 1 懸念の清算 |
| `drop_initial_audio_ms` | **撤去済み**（強制 0） | Phase 1 確認済み |

**Pass 基準:**
- [x] 通常ターン: tail drain 前に clear_queue しない
- [x] ユーザー割り込み時のみ clear_queue + 描画キュークリア
- [x] talkover cut-in 後、新ターンが正常開始
- [x] `generation_complete` 前後で clear_queue しない

**主な対象:** `run_mic_input_obs_realtime_session_loop.py`, `dev_audio_chunk_player_persistent.py`

**詳細実装仕様:** Phase 3 Pass 済み。下記を遵守。
- 通常ターンは tail drain 完了まで `clear_queue` 禁止。
- 割り込み例外のみ clear（player + 描画キュー）+ 進行中 chunk タスク cancel。
- Phase 3 申し送りの mid REBUFFERING / 末尾途切れを「clear で隠す」のは禁止。
- tail の `AUDIO_BEFORE_M0` / `ENQUEUE_BLOCKED` を、音声先行 enqueue 許容で解消しない。

**子チャット報告:**
- 実機 `sess_phase4_talkover_20260725_155517`（talkover cut-in + interrupt file immediate）。
- 通常 clear 0／talkover のみ `clear_queue_sent` + draw_queue_cleared + chunk_tasks_cancelled=6。
- その後 turn=2..4 正常（ACTIVITY×4, SKIP×4）。`generation_complete` は marker_only no_clear_queue×4。
- 方式2 / 図A / Phase3 jitter 保護。clear で REBUFFERING を隠していない。
- 申し送り: cleared_samples=0（投入タイミング）／口先行→Phase5／mid REBUFFERING 継続。
- tag: `phase4-pass` 付与済み（2026-07-25）。
- **Pass → Phase 5**

---

## Phase 5: VirtualCam SSOT

**目的:** 表示 frame = 再生中 audio_ms。

**Pass 基準:**
- [x] virtualcam が player の audio_ms と同期
- [x] 口形ズレ・古い frame 残留なし
- [x] `audio_ms` と無関係な sequential frame 消費なし

**主な対象:** `run_virtualcam_persistent.py`, session_loop M0/描画連携

**子チャット報告:**
- `playback_state.json`（player_local_ms）公開 + virtualcam が audio_ms 照合。`sequential_idx=disabled`。連番/glob 消費廃止。
- 証拠: `sess_phase5_virtualcam_ssot_20260725_174249`（`[sync][virtualcam]`、audio_ms→frame）。主観追加: `sess_phase1_client_vad_20260725_220657`（4 turns、フリーズ/古い口形なし）。
- 方式2/図A/Phase3/Phase4 保護。Keep All 済み。tag: `phase5-pass` 付与済み（2026-07-25）。
- 申し送り: mid REBUFFERING/UNDERRUN 残（供給遅延・Phase3 申し送り）。clear で隠していない。step1 単体 virtualcam は未配線（session_loop 本線のみ）。
- **Pass → Phase 6**（5b は Phase 6 の `--no-fast_inmemory` Pass 後）

---

## Phase 5b: fast_inmemory（任意）

**前提:** Phase 5 Pass かつ Phase 6 が `--no-fast_inmemory` で Pass（本プロジェクトは Pass-with-defer 済み）。

**スコープ決定（2026-07-26）: 案 C 相当**
- **Phase 5b = `--fast_inmemory` ON Pass のみ**（`.cursorrules` §6 に一致）
- O(N²) / m0_lock / 供給遅延の Fix は **含めない** → **Phase 7**
- 理由: O(N²) は `--no-fast_inmemory` でも発生。inmemory と性能を同一 Phase にすると Pass/Fail が混線する

**Pass 基準:**
- [x] `--fast_inmemory` ON で Phase 6 相当テスト Pass（多ターン厳しい場合は原因記録＋親へ defer 可否）
- [x] 既存分岐構造を破壊していない（ON/OFF 両方報告）
- [x] m0_ms 分解・図A・VirtualCam audio_ms が ON でも維持

**子チャット報告:**
- ON: flush 省略＋streamer raw 投影、`knn_inmemory`（full rescan・O(N²) Fix なし）、`skip_archive_pcm`（write-on-demand）。証拠 `[fast_inmemory][ENABLED]`。
- ON ログ `sess_phase5b_inmemory_on_20260726_153931` turns=4 OK。OFF `..._154051` 非破壊。
- 図A 実 enqueue 先行 0 / VCam audio_ms / 分解ログ維持 / 通常 clear 0。性能 Fix なし。
- Phase 6 defer 残（REBUFFERING / ENQUEUE_BLOCKED / knn early→late / m0_lock）→ Phase 7。Keep All 済み。
- 主観 `sess_phase1_client_vad_20260726_154941`: ON で音声+口形。詰まりは defer 同系。
- tag: `phase5b-pass` 付与済み（2026-07-26）。
- **Pass → Phase 7 任意**

---

## Phase 6: 総合 E2E

**設計決定（2026-07-26 開始前申し送り）:**
- **m0_ms 分解ログ**を追加し、遅延の内訳を観測可能にする（Fix 目的ではない）。
- O(N²) 全件再スキャンは調査済み既知ボトルネック。Phase 6 では **観測のみ**。Fix は **Phase 7**（旧「5b+」表記を訂正）。
- 疑い（Phase5 ログ: chunk 増に伴い m0_ms/knn_ms 増大）: A) 毎チャンク全履歴 KNN 再実行、B) step1 の timeline 全件スキャン系。
- 多ターン Fail 時は原因記録＋ **defer 可**。無理な Hotfix で Pass しない。
- テストは `--no-fast_inmemory`。

**Pass 基準:**
- [x] 連続多ターン会話 Pass（Fail 時は原因記録＋defer 可。無理な Hotfix 禁止）→ **defer**（完走だが REBUFFERING/UNDERRUN/末尾ガード）
- [x] 割り込み + talkover Pass
- [x] tail drain 完了ログ確認（通常 clear=0 で確認。明示 tail_drain ログは未実装）
- [x] 主要メトリクス（queue_wait_ms, total_ms、および m0_ms 分解）を報告。許容外は隠さず記録

**子チャット報告:**
- m0_ms 分解キー追加（wait_mouth / lock / slice / disk / req_send / png_wait / verify / other）。helper: `phase6_metrics_summary.py`。
- 多ターン: 論理完走×4 だが Fail+defer（REBUFFERING/UNDERRUN、末尾 AUDIO_BEFORE_M0 ガード発火も enqueue 阻止）。Hotfix なし。
- talkover Pass。通常 clear=0。VirtualCam audio_ms。`--no-fast_inmemory`。
- 観測: knn_ms chunk 増で増大（疑い A）。m0_slice 軽微。m0_lock_ms + png_wait が支配的。
- 主観追加 `sess_phase1_client_vad_20260726_150119`: turn1 first_audio timeout、turn2–4 音声+口形。Keep All 済み。tag: `phase6-pass`。
- **Pass-with-defer → 任意で Phase 5b（inmemory）または Phase 7（性能）**

---

## Phase 7: 性能（O(N²) / lock / 供給）（任意）

**前提:** Phase 6 Pass（Pass-with-defer 可）。Phase 5b（inmemory）とは独立。順序はどちら先行でもよい。

**目的:** Phase 6 で defer した供給・計算量ボトルネックを、不変条件を壊さず改善する。

**対象テーマ（優先順は子が計測で決めてよい）:**
1. O(N²) 疑い A: knn_ms が chunk 増で増大（毎チャンク全履歴 KNN 再実行）→ incremental 等
2. m0_lock_ms: 並列 chunk 間の M0 lock 待ち
3. 供給遅延: REBUFFERING/UNDERRUN / 末尾 ENQUEUE_BLOCKED（音声先行 enqueue や clear 隠蔽で直さない）
4. turn1 first_audio timeout（起動遅延）監視・必要なら最小修正

**Pass 基準:**
- [x] knn_ms の chunk 増に対する単調悪化が改善（early vs late の比または傾きを報告）→ offline/live 改善確認
- [x] m0_ms 分解で lock/png_wait 等の改善または説明可能なトレードオフ → 構造は defer、トレードオフ説明済み
- [x] 多ターンで REBUFFERING/UNDERRUN が改善、または残存理由が計測で説明可能 → OFF REBUFFERING 10→6。残は defer
- [x] 図A / 方式2 / Sync SSOT / jitter / 割り込み例外 / fast_inmemory 分岐を壊していない
- [x] AUDIO_BEFORE_M0 実 enqueue 0（ガード発火は許容）
- [x] 改善が難しい項目は原因記録＋ defer 可

**子チャット報告:**
- knn: GTキャッシュ＋delta-only incremental（維持）。
- Hold 原因: exact PNG 欠落時の `idle_hold` 固着 → Hotfix `SSOT_CATCHUP`（audio_ms 以下の最新 PNG。未来 frame なし）。
- Hotfix After OFF `sess_phase1_client_vad_20260726_180003`: SSOT_WAIT 57→**0**、固着 35→**0**、CATCHUP=41。knn 23→40（1.8×、Phase6 2.9×より良）。主観大幅改善。
- defer: m0_lock/png_wait、残 REBUFFERING/軽い途切れ、ON 短確認未実施。
- tag: `phase7-pass` 付与済み（2026-07-26）。
- **Pass-with-defer → Phase 8（品質・供給遅延）任意**

---

## Phase 8: 品質・供給遅延（任意）

**前提:** Phase 0–7 完了（アーキテクチャ目的は達成）。本 Phase は **主観品質・供給遅延** の改善（M1 側）。

**スコープ決定（2026-07-26）:**
- 主対象: `run_mic_input_obs_realtime_step1.py`（疑い B: timeline 全件スキャン系）、**m0_lock 低減（M1 の lock 粒度・冗長呼び出しのみ）**、供給遅延（REBUFFERING/UNDERRUN）
- 主テスト: **`--no-fast_inmemory`**（本番優先）。fast_inmemory 分岐は維持・破壊禁止。ON は任意の短確認のみ
- 図A / Sync SSOT / 方式2 / jitter / 割り込み例外 / Phase7 knn incremental・SSOT_CATCHUP を壊さない
- 無理な Hotfix 禁止（音声先行 enqueue / clear 隠蔽 / 正常 M0 短タイムアウト打ち切り）
- **対象外:** M0 リポ修正・pose_transform 軽量化・FG PNG 往復削減・フル画像キャッシュ・Worker プール／マルチ M0 → **Phase 9（M0 latency）へ予約**
- **m0_lock:** 単一 Worker のままでは png_wait 起因の待ちは残りうる。計測で「lock ≈ png_wait」と判明したら Phase 9 へ defer 可（Pass-with-defer 可）

**Pass 基準:**
- [x] **主観改善** または REBUFFERING/UNDERRUN 明確改善 → 主観やや改善（`224337`）。REBUFFERING 6→14 は未達・Phase9
- [x] m0_lock_ms 改善または Phase 9 defer → M1 lock 粒度（queue_wait 153→0.7）+ png_wait 支配で Phase9 defer
- [x] 疑い B を閉じた → 非支配 + bisect
- [x] 図A / Sync SSOT / 方式2 / Phase7 成果維持（SSOT_WAIT=0、AUDIO_BEFORE 実 enqueue 0）
- [x] png_wait＝実レンダー支配 → Phase 9 へ defer（Pass-with-defer 可）

**子チャット報告:**
- step1: timeline slice bisect（疑い B 非支配で閉鎖）。`worker_owner` で slice/disk/png_wait 中に state lock 解放、covered peer 早期 return→enqueue。
- Cable `222230` / 実mic `224337`。queue_wait 大幅改善。REBUFFERING 未改善（png_wait≫jitter）。
- M0 リポ未編集。Worker プール・短タイムアウトなし。
- **Pass-with-defer（2026-07-26）。Keep All 可。Phase 9 = M0 latency（png_wait）。**
- tag: `phase8-pass` 付与済み（2026-07-26）。

---

## Phase 9: M0 latency（任意）

**前提:** Phase 8 Pass-with-defer。M1 側の疑い B / lock 粒度は完了。残る本丸は **単一 M0 Worker の実レンダー時間（png_wait）**。

**スコープ:**
- 主対象リポ: `C:\dev\M0_session_renderer_final_1`（render / runner / persistent worker 等。子が読んで特定）
- M1（`session_loop` / `step1` / player / virtualcam）は **計測・配線の最小変更のみ可**。図A / Sync SSOT / 方式2 / Phase7–8 成果を壊す再設計は禁止
- テーマ候補（計測で優先度決定）: 幾何変換コスト、FG PNG 往復、不要な再レンダー、キャッシュ（フル画像プリロードは費用対効果を計測してから）、Worker 内最適化。**プロセスプール／マルチ M0 は設計影響大のため、やるなら根拠＋親エスカレーション必須**
- 主テスト: M1 経由 E2E **`--no-fast_inmemory`**。Before 比較: Phase8 `sess_phase1_client_vad_20260726_224337`（または同等 OFF）
- **FG PNG:** ディスク経由をやめる変更は VirtualCam（または同等受け口）とセット。M0 単独で dump を切って Pass しない
- **非本命:** realtime は `write_mp4=False` のため ffmpeg mux 除去は主効果になりにくい
- **計測ファースト:** `m0_frame` を load/resize/transform/paste/imwrite 等に分解してから最大項を切る

**禁止:**
- 音声先行 enqueue / clear 隠蔽 / 正常 M0 短タイムアウト打ち切り
- Phase 8 と同一 Pass に混ぜない（本 Phase は M0 latency）
- M1 の knn incremental / SSOT_CATCHUP / worker_owner lock yield を不用意に巻き戻さない
- `affine_points` の無断有効化、根拠なしフルプリロード必須化

**Pass 基準:**
- [x] png_wait（または同等の M0 応答待ち）が Before 比で明確改善（p50/p90 等）
- [x] REBUFFERING/UNDERRUN **または** 主観（後半途切れ・口形詰まり）が Phase8 比で改善
- [x] M1 不変条件維持（図A、AUDIO_BEFORE_M0 実 enqueue 0、SSOT_WAIT 回帰なし、通常 clear 0、方式2）
- [x] lock≈png_wait 構造の説明が Before/After で更新されている（lock 影が png 短縮に追随するか）
- [x] 改善困難な項目は原因記録＋ defer 可（無理な Hotfix / 無断マルチ M0 で Pass しない）

**子チャット報告:**
- 計測分解: paste≈11 / hook≈9 / transform≈5 → blit・raw BGRA（VirtualCam セット）・近零 early-out。
- M0: `render_core` / `m0_runner`（`fg_format=bgra`）。M1 配線: virtualcam `.bgra`＋step1。図A/VAD/jitter 未変更。
- After: m0_frame p50≈9.5ms、png_wait p90 658→~380–392、REBUFFERING 14→3。Cable `135832`＋実mic `141053` 主観ほぼ正常。
- lock 影は残るが絶対値追随。マルチ M0 なし。残 REBUFFERING=3 / 末尾 ENQUEUE_BLOCKED は軽微。
- **Pass（2026-07-27）。Keep All 可。**
- 次ライン: Phase 10（供給ストレス / inmemory ON ゲート）→ 11/12 は予約

---

## Phase 10: 供給ストレス / inmemory ON ゲート

**前提:** Phase 0–9 完了。目的は **マルチプロセス実装ではなく要否判断のための定量データ**。

**注意:** 旧「Phase10 STEP1」ベースライン（tag `phase10-local-vad-baseline`）とは別物。本 Phase は新規の供給ストレステスト。

**スコープ決定（2026-07-27）:**
- 順序固定: **(1) `--fast_inmemory` ON 同ボリューム再ベース → (2) 長文（縦）→ (3) 多ターン耐久（横）**
- 比較軸: Phase9 OFF（例: `sess_phase1_client_vad_20260727_141053`）を残す。ON は M1 I/O 層（`png_wait` ゼロ前提にしない）
- 負荷再現: Live の「文数」は保証されない → `voice_s` / 固定シナリオ等で負荷を再現可能にする
- **禁止:** マルチ M0 実装、音声先行 enqueue、clear 隠蔽、図A/方式2/SSOT 破壊。無理な Hotfix で Pass しない

**Pass 基準:**
- [x] **Step1（ON 同ボリューム）:** Phase9 と同程度の負荷で `--fast_inmemory` ON。disk/queue_wait/後半 lock ドミノの改善または説明。不変条件維持
- [x] **Step2（長文・縦）:** REBUFFERING/UNDERRUN・png_wait/m0_ms の単調悪化を報告 → **マルチ M0 Go/No-Go を子が提案、親が承認**（実装は含めない）
- [x] **Step3（多ターン・横）:** 目安 10 ターンでターン間蓄積なし（または蓄積理由を記録）。マルチ判断とは分離可
- [x] 全 Step で不変条件維持（AUDIO_BEFORE_M0 実 enqueue 0、SSOT_WAIT 回帰なし、通常 clear 0、方式2、図A）

**子チャット報告:**
- 本番 `live_runtime/` コード変更なし。計測ヘルパ `tools/phase10_*` のみ。
- Step1 ON: knn/queue_wait/lock は P9 OFF 並み〜改善。png_wait は残（別レイヤ）。不変条件 OK。主観も概ね正常・末尾途切れ軽微。
- Step2: knn/m0/lock 単調悪化、後半描画停滞→AUDIO_BEFORE_M0 block（enqueue せず）。Live 長尺再現は弱いが固定台本で縦飽和は定量化。
- Step3: turns=10、ターン間 queue_wait 蓄積なし。
- 子マルチ提案: Conditional。**親確定（2026-07-27）: 将来 Go（運用で AI 2–3文以上想定）・今は未着手。実装順は Phase11→12→13。**
- **Pass-with-defer。Keep All 可（計測ヘルパ）。**
- tag: `phase10-pass`（commit `7cd325e`）付与済み（2026-07-28）。

**運用判断（親）:**
- マルチ M0 実装は本 Phase に含めない → **Phase 13（予約）**
- 次: Phase 11（battle/event）→ Phase 12（待機モーション）→ Phase 13（マルチ M0）

---

## Phase 11: battle / event 方式2 回帰

**前提:** Phase 10 Pass。単一 Worker のまま機能・SSOT・割り込みを固める（マルチより先）。

**参照:** `docs/battle_runtime_talkover_ops.md` / `docs/event_runtime_ops.md`
**想定:** Phase4 talkover は一部済み。本番の主導権・event 動画・battle 経路を方式2（activity_start/end、通常 clear 禁止）で通し確認・必要最小修正。

**Pass 基準（骨子）:**
- [x] battle / talkover / interrupt が方式2 で通し Pass（通常ターン clear 0、割り込み時のみ clear）
- [x] event 動画経路が現行パイプラインで破綻しない
- [x] 図A / Sync SSOT / jitter / Phase9–10 成果を壊さない
- [x] マルチ M0 を導入しない

**子チャット報告:**
- 本番 `live_runtime/` 差分なし。回帰ヘルパ `tools/_phase11_feeder_*.py` のみ（任意）。
- talkover: `sess_phase11_talkover_20260728_134631` — clear=talkover のみ→turn2–4、gen_complete marker_only。
- event: `sess_phase11_event_20260728_134748` — override→restore、clear reason=event_runtime、SSOT OK。
- 主観 UI: `sess_phase11_subj_20260728_144019` — 割り込み×2＋evt_001、音声・口形破綻なし。主導権は未実施（API 1007 教訓でスキップ→後続可）。
- 申し送り: ops docs が旧 soft cut-in のまま（親が更新可）。event clear は player のみで chunk cancel なし（今回破綻なし）。
- **Pass（2026-07-28）。Keep All 可（任意ヘルパ）。次=Phase 12。**
- tag: `phase11-pass`（commit `0a140da`）付与済み（2026-07-28）。

---

## Phase 12: 待機モーション再配線

**前提:** Phase 11 Pass。単一 Worker のまま。

**目的:** 旧 Phase10 STEP2 idle silent PCM 相当を方式2 に再配線し、相手発話中／待機中に BGV が止まったままになる問題を解消する。

**スコープ:**
- 待機モーション（無音 PCM または同等）の再生・停止と Sync SSOT / jitter / VAD 境界の整合
- 主テスト: `--no-fast_inmemory` 優先。方式2維持
- **禁止:** マルチ M0、音声先行 enqueue、clear 隠蔽、図A 破壊

**Pass 基準（骨子）:**
- [x] 待機中に BGV／待機モーションが意図どおり動く（相手発話中の固着解消または仕様どおりの挙動をログ＋主観で説明）
- [x] ターン開始／割り込み／event と衝突しない（idle 解除が正しい）
- [x] Sync SSOT（audio_ms）を壊さない。通常 clear 0
- [x] 方式2 / 図A / Phase11 battle・event を回帰させない

**子チャット報告:**
- idle silent PCM を図A（KNN→M0→enqueue）＋ just-in-time。VirtualCam は非 PLAYING 時も BG＋last FG（`IDLE_BG_ADVANCE`）。
- ログ: idle2 / talkover。主観: `212320`（待機中 M0+BGV）、`213108`（talkover/event 整合）。通常 clear 0、AUDIO_BEFORE 0、SSOT_WAIT 0。
- defer: 待機中に稀に FG 抜け（単一 M0 vs idle 40ms）。致命ではない → 間隔緩和 or Phase13。
- **Pass-with-defer（2026-07-28）。Keep All 可。次=Phase 13。**
- tag: `phase12-pass`（commit `ce903b9`）付与済み（2026-07-28）。

---

## Phase 13: マルチ M0

**前提:** Phase 12 Pass-with-defer。要否は Phase10 で **将来 Go** 確定。単一 Worker の縦飽和・idle 供給を容量で緩和する。

**ハード目安（2026-07-28）:** 開発機 CPU **6コア**。default **N=2**（CLI 可変）。**6コア全振り禁止**。N 増加は計測根拠付き。初期上限目安 **3〜4**（例: cores-2）。メモリ（Worker×スプライトキャッシュ）を報告。

**最重要（Pass 上位制約）:**
1. マルチ化で単一 Worker より遅くなる経路を作らない（重いコピー／シリアライズ／ディスク往復の増加を避ける）
2. メモリ枯渇させない（N 増加時の RSS を Before/After で報告）

**必須原則:** 常駐プール（ターン毎 spawn 禁止）／VAD ターンに合わせ Worker flush・リセット／親死亡で子が残らない teardown（talkover cancel 整合）／巨大フレームコピー回避（共有メモリは任意）／図A＋enqueue 到着順／参考 RR→並べ替え構成は必須採用しない（chunk/job ディスパッチ可）

**目的:** 単一 M0 Worker 瓶颈を、不変条件を壊さず並列化（または同等の容量拡張）で緩和する。

**Pass 基準（骨子）:**
- [x] 長尺／高 chunk 負荷で png_wait・m0_lock・REBUFFERING（または idle FG 抜け）が単一比で改善 → lock max / late m0 / REB・多ターン CATCHUP は改善。**長尺主観リップは未達**
- [x] 単一比で悪化する経路がない（レイテンシ／I/O／RSS）→ メトリクス上は非回帰。主観口は N=2 長尺で悪化寄り → Hotfix
- [x] 図A / 方式2 / SSOT / idle・talkover 骨格維持
- [x] 常駐プール・ターンリセット・親死亡 teardown
- [x] 残件 defer 可

**子チャット報告:**
- 常駐プール N=2（clamp 1..4）、chunk claim、watermark、TCP reset、parent_pid teardown。N=1 フォールバック。
- A/B: lock/REB/CATCHUP 改善。長尺 N=2 主観は口フリーズ・IDLE_BG 増（N=1 より悪化寄り）。多ターンはメトリクス改善・主観「もう一息」。
- **Pass-with-defer（2026-07-29）。Keep All 可。N=3〜4 即スケール保留。**
- tag: `phase13-pass`（M1 commit `7d314af`）付与済み。M0 連携 commit `142aa82`（reset / parent_pid、M0 側 tag なし）。
- 残件: IDLE_BG／FG 供給／SSOT_CATCHUP。**実装 Hotfix の前に分析専用子で N1/N2 切り分け** → 親が Hotfix/Phase14 を発行。

---

## Phase 13 分析（実装なし・ゲート）

**目的:** 長尺 N=1 vs N=2 から FG 供給不足の主因レイヤを特定し、N増 Go/No-Go と Hotfix 対象を提案する。コード変更禁止。

**子チャット報告（受理 2026-07-29）:**
- N=2 は両 Worker 実効並列。lock / late m0 / CATCHUP は改善。
- 長尺主観悪化の主因: **末尾 claim/coverage 停止 → `rendered_end` 固定 → AUDIO_BEFORE 増 → REBUFFERING → IDLE_BG 連打**（N2 IDLE_BG 5→13、AUDIO_BEFORE 2→18）。
- **N増: 保留**。次手: Phase13 Hotfix（先に claim/coverage、その後必要なら IDLE_BG 表示）。表示だけで供給穴を隠さない。

---

## Phase 13 Hotfix: claim/coverage → IDLE_BG

**前提:** Phase13 Keep All / `phase13-pass` 済み。分析受理済み。
**順序:** (1) 末尾 claim/coverage 停止の修正 (2) 必要なら IDLE_BG 表示。供給穴を表示で隠さない。
**禁止:** 音声先行 enqueue、N=3〜4、clear／短タイムアウト隠蔽、6コア全振り。

**Pass 基準:**
- [x] 長尺 N2: AUDIO_BEFORE 大幅減、`rendered_end` 不当固定の解消（18→1、claims 114→149、rendered ~17880）
- [x] 修正順序遵守（claim 先、IDLE_BG 表示未実施）
- [x] 実 enqueue 先行 0 / 通常 clear 0 / SSOT_WAIT 0 / プール非破壊
- [ ] 長尺主観口フリーズ完全解消 → **未達・defer**（多ターン≒2文は実用レベル）

**子チャット報告:**
- mouth_ready を t_ms ベースに。coverage wait を stop_event 即打ち切り廃止＋ inflight 一時解放＋ dispatcher catch-up。
- After 長尺 `180454` / 多ターン `180926`。多ターン主観ほぼ正常・CATCHUP 119→1。
- defer: 長尺 2–3文目フリーズ感（中盤 REB）、末尾 m0_tail_uncovered + IDLE_BG ~180ms、表示順2、微 AUDIO_BEFORE。
- **Pass-with-defer（2026-07-29）。Keep All 可。N↑保留。残件→Phase 14（新子）。**
- tag: `phase13-hotfix`（commit `d1a881b`）付与済み（2026-07-29）。

---

## Phase 14: 中盤供給 / 末尾 IDLE_BG（任意）

**前提:** Phase13 Hotfix Pass-with-defer。N=2 維持。N=3〜4 は無断ではしない（計測オプション・親エスカレーション）。
**目的:** 長尺中盤 REBUFFERING／口フリーズ残差と、末尾短ギャップ IDLE_BG 連打を改善する。
**運用目安:** 〜2文/ターンは N=2 で実務可。長尺 4–5文は残差あり。

**任意分析（受理 2026-07-29）:** 長尺 `180454`、中盤 player≈2.5–7.6s。
- 全 REB で **player == rendered_end（gap=0）** → coverage 穴ではなく **pending 枯渇**
- inflight 6–7 常時 → N=2 稼働だが完了が再生に負け
- 中盤 m0: **lock≈48% / wait_mouth≈41% / png_wait≈9%**。claim 欠番なし
- **主因:** M0 前進スループット負け（残差本体は `m0_lock_ms`＝cond/pool 待ち、次いで wait_mouth）
- 供給リードしばしば 40–80ms（rebuffer_target=240 未満）→ underrun

**修正順（確定）:** (1) 中盤＝lock/cond・mouth 待ちの最小改善 (2) 末尾 IDLE_BG。表示で中盤を隠さない。

**Pass 基準（骨子）:**
- [ ] 長尺 N2 中盤の口フリーズ／REBUFFERING が `180454` 比で改善、または主因を計測で閉じる → **Fail**（主観未改善。REB 15→12 微減のみ。lock↓／wait_mouth↑＝付け替え）
- [x] 末尾 IDLE_BG 同一 audio_ms 連打が改善（11→0）— **部分達成**
- [x] 不変条件維持（AUDIO_BEFORE/SSOT/clear）。無断 N↑なし
- [x] 多ターン: Turn2以降非回帰寄り。Turn1 無音は API/session（Phase14 劣化にしない）

**子チャット報告:**
- 実装: cond 即 return＋常時 inflight 解放＋ catch-up sleep／virtualcam IDLE_BG。
- After 長尺 `223938` / 多ターン `224458`。
- **親判定 2026-07-29: 中盤 Fail。方針 (A) — 中盤差分をリバートし IDLE_BG のみ残す。Keep All はリバート後。N↑しない。**
- 次ライン（wait_mouth 本体 or N=3 計測）は **新親チャット**へ。

**子チャット報告（リバート後・受理）:**
- step1 / session_loop → `d1a881b`（phase13-hotfix）へ復帰。
- virtualcam のみ Phase14 IDLE_BG 残存。
- **Keep All 可（virtualcam のみ）。** 中盤は Fail のまま。Phase14 部分成果＝末尾 IDLE_BG。
- tag: `phase14-idle-bg`（commit `cf8ec05`）付与済み（2026-07-30）。

---

## Phase 15: wait_mouth（mouth 準備 × M0 claim）（任意）

**前提:** Phase14 (A) 完了。作業ベース = tag `phase14-idle-bg`（`cf8ec05`）。中盤リバート済み・IDLE_BG のみ残存。**Phase14 中盤再実装・リバートやり直しは禁止。**

**目的:** 長尺中盤の残差本体である **`wait_mouth`（mouth 準備と M0 claim の噛み合わせ）** を改善する。N↑より先。

**運用目安（継続）:** N=2 で 〜2文/ターンは実務可。長尺中盤 REBUFFERING／口フリーズが残課題。

**スコープ:**
- 主対象: mouth 準備タイミングと M0 claim／coverage 待ちの噛み合わせ（`wait_mouth` 支配の削減または説明可能な閉鎖）
- 主テスト: **`--no-fast_inmemory`・N=2**。多ターン非回帰は短確認
- Before 比較:
  - Hotfix 後長尺 N2: `logs/sess_phase10_step2_subj_20260729_180454`（中盤残差の基準）
  - Phase14 Fail（反面教師）: `logs/sess_phase10_step2_subj_20260729_223938`（lock↓／wait_mouth↑＝付け替え失敗。同型禁止）
- **任意・後段（親承認後のみ）:** N=3 計測 A/B。default 据え置き・6コア全振り禁止。無断 N↑禁止
- Phase14 IDLE_BG（virtualcam）は維持・破壊禁止

**禁止（継続）:**
- 音声先行 enqueue / clear 隠蔽 / 正常 M0 短タイムアウト打ち切り / 固定 sleep で隠す
- 旧 fast_worker/slow_worker 分離の復活
- 図A・方式2・Sync SSOT・jitter・idle silent・talkover/event の破壊
- lock↔wait_mouth の付け替えだけで「改善」と称すること（total／供給リードも見る）
- 6コア全振り／根拠なし N 拡大／default N 変更

**Pass 基準（骨子）:**
- [x] 長尺 N2 で中盤 REBUFFERING／口フリーズが Before（`180454`）比で改善、**または** wait_mouth を計測で閉じた上で次手段を提案 → **後者**（主観未達・計測閉鎖）
- [x] wait_mouth 改善が lock への付け替えだけで終わっていない → レース単体は付け替え型ではないが **効果なし**。coalesce は付け替え＋悪化で破棄
- [x] 不変条件概ね維持（SSOT_WAIT=0、通常 clear 0、到着順、方式2、N=2／N=1）。AUDIO_BEFORE 末尾微増は尾部残差
- [x] 無断 N↑なし。残件 defer

**子チャット報告（受理 2026-07-30）:**
- 仮説レース（mouth event clear→wait 空待ち）修正を試行。オフラインで空待ち減は確認。実機長尺は効き痕跡 0。
- coalesce 試行は lock↓／wait↑（Phase14 同型）→破棄。
- 主観 `sess_phase10_step2_subj_20260730_131822`: 2文目途中〜末尾口フリーズ。REB 15→15、wait/lock/m0 横ばい。**改善なし**。
- IDLE_BG=0 は Phase14 維持。

**親判定（2026-07-30）:**
- **Pass-with-defer**（主観未達で閉じる。wait_mouth 小修正では天井超え不可と計測閉鎖）。
- **Keep All: レース修正は revert**（効き無し。「正しさのみ」も残さない。ベースを `phase14-idle-bg` に戻す）。
- coalesce／cond 付け替え系は再禁止。
- 次: **Phase 16 = N スケール計測 A/B**（N↑本線解禁。default は計測完了まで N=2 据え置き）。

---

## Phase 16: N スケール計測 A/B（任意）

**前提:** Phase15 Pass-with-defer。作業ベース = tag `phase14-idle-bg`（`cf8ec05`）相当（Phase15 レース差分は revert 済み想定）。プールの N 可変は既存。**図A破壊・default N 無断変更禁止。**

**目的:** 長尺中盤の供給負けが **N 増加で緩和されるか** を同一台本で定量 A/B し、default 変更の Go/No-Go を親に提案する。**本 Phase は計測が主。default を N=3/4 に上げる実装判断は親が A/B 後に行う。**

**スコープ:**
- 同一長尺台本・`--no-fast_inmemory` で **N=2（基準）→ N=3 → N=4**
- 既存プール CLI の N 指定を使う。必要なら CLI 上限を **4 まで**許可（6コア全振り禁止は維持）
- 見る指標: 中盤 REBUFFERING／供給リード／wait_mouth・lock・m0 p50／主観口フリーズ／RSS（Worker×キャッシュ）
- Before 比較: Phase13hf 長尺 `logs/sess_phase10_step2_subj_20260729_180454` および本 Phase の N=2 再計測
- OBS GPU 割り当ては運用メモとして可（必須 Pass 条件にしない）

**禁止（継続）:**
- 音声先行 enqueue／clear 隠蔽／正常 M0 短タイムアウト／固定 sleep
- coalesce／cond 付け替え再燃、旧 fast/slow 分離
- 図A・方式2・SSOT・jitter・idle／talkover／event・Phase14 IDLE_BG 破壊
- **計測完了前に default N を変えない**
- 6コア全振り（N>4 や全コア占有）禁止

**Pass 基準（骨子）:**
- [x] N=2/3/4 の同一台本表（REB・供給リード・wait/lock/m0・主観・RSS）を報告
- [x] default 据え置きのまま。N↑の Go/No-Go を親へ提案 → **No-Go（default=N=2 維持）**
- [x] 不変条件維持
- [x] 無理な Hotfix なし（計測＋主観閉鎖）

**子チャット報告（受理 2026-07-30）:**
- Phase15 レース revert 済。本番コード差分なし。計測ヘルパ `phase16_n_scale_probe.py` のみ。
- 長尺ストレス N=2/3/4: REB・wait/lock/m0・供給リードは横ばい。Worker 均等稼働（遊休ではない）。RSS は N にほぼ線形。
- 主観長尺 N=4 `sess_phase10_step2_subj_20260730_140150`（Before 同等尺）: 2文目途中〜末尾口フリーズ・**改善なし**（REB 15→15）。
- CLI 上限 1..4 既存のまま。default 未変更。

**親判定（2026-07-30）:**
- **Pass-with-defer**。N↑では中盤供給負けは閉じない（計測＋主観で閉鎖）。
- **default = N=2 維持**（N=3 推奨せず。N=4 は CLI 上限のみ）。N スケールは本線から外す。
- Keep All 可（計測ヘルパのみ）。
- tag: `phase16-pass`（commit `6fc6507`、ヘルパ `phase16_n_scale_probe.py`）付与済み（2026-07-30）。
- 次: **Phase 17 = mouth×claim 前線切り分け**（先に計測。実装は親承認後）。

---

## Phase 17: mouth×claim 前線切り分け（任意・分析優先）

**前提:** Phase16 Pass-with-defer。作業ベース = `phase14-idle-bg`（`cf8ec05`）相当。default **N=2**。N↑は本線外。

**目的:** 長尺中盤の供給負けが **「口（mouth/KNN）が本当に遅い」** のか **「口はあるのに claim 側で待たされている」** のかを計測で切り分け、次の実装対象（M3 or M1）を親に提案する。

**スコープ（本 Phase = 切り分けが主）:**
- 長尺中盤で時系列比較: mouth 最新 `t_ms` vs claim が欲しい `until_ms` vs `knn_ms` / `wait_mouth`（必要なら供給リード・player audio_ms）
- 判定ルール（親確定）:
  - **口が本当に遅い**（mouth 前線が claim/再生に追いつかない）→ M3（mouth_streamer / KNN）分析・改善を次候補
  - **口はあるのに待たされている**（mouth は先行／十分だが wait_mouth や claim が進まない）→ M1 の mouth↔claim 前進を次候補
- 主テスト: `--no-fast_inmemory`・N=2。Before 尺または実務近い長尺でよい
- 観測用の最小ログ／計測ヘルパは可。**本番の挙動変更・「改善」実装は親が切り分け受理後に別指示**（本 Phase で勝手に Fix しない）
- OBS→GPU は任意運用メモ（N↑の代替にしない・Pass 必須条件にしない）

**禁止（継続）:**
- 音声先行 enqueue／clear 隠蔽／短タイムアウト／固定 sleep／後続遅れをジッタで隠す
- coalesce／cond 付け替え、旧 fast/slow、無断 N↑、default N 変更、6コア全振り
- 図A・到着順 enqueue・方式2・SSOT・Phase14 IDLE_BG 破壊

**Pass 基準（骨子）:**
- [x] 中盤帯の mouth vs claim vs knn/wait の表または時系列要約
- [x] **A（M3）** を根拠付きで提案（B 未検出）
- [x] 不変条件維持（本番 Fix なし・計測ヘルパ＋観測ログのみ）
- [x] 次 Phase 実装スコープ案を親承認待ちと明記

**子チャット報告（受理 2026-07-30）:**
- ヘルパ `phase17_mouth_claim_frontier_probe.py`＋観測 `mouth_claim_frontier`（挙動非変更）。
- 中盤: knn 完了時 mouth は until に対し常時 ~80ms、claim_t1 に対し 80–160ms 遅れ。claim_ahead（B）=0。
- knn_ms は軽い → ボトルネックは streamer／窓／emit の口タイムライン供給。
- vs player は薄い先行＋時々負。high_wait はすべて claim_behind。

**親判定（2026-07-30）:**
- **Pass**。切り分け **A（M3）** 確定。本線は M3 mouth 前線先行。
- 「M1 緩める」はゲート定義の設計論のみ可。口形捨て／mouth_closed 埋めで wait を消すのは禁止。
- Keep All 可（ヘルパ＋観測ログ）。任意長尺で frontier 再確認は Phase18 で可。
- tag: `phase17-pass`（commit `93f0820`）付与済み（2026-07-30）。
- 次: **Phase 18 = M3 mouth 前線先行**。

---

## Phase 18: M3 mouth 前線先行（任意）

**前提:** Phase17 Pass。作業ベース = tag `phase17-pass`（`93f0820`）。default **N=2**。N↑本線外。

**目的:** mouth_streamer／formant 窓／KNN emit が PCM／claim より **2–4 frame（約 80–160ms）先行**できるよう、計測→最小改善する。**本物 KNN 口形のまま**前倒し（口形品質を捨てない）。目標: knn 時点で `claim_gap≤0` 比率↑、中盤 `wait_mouth`↓、長尺中盤口フリーズ改善。

**スコープ:**
- 主対象: M3（mouth_streamer / formant 窓 / KNN emit）。M1 は観測・配線の最小のみ（図A・ゲートの口形要件を捨てない）
- 主テスト: `--no-fast_inmemory`・N=2。Before: `180454`／Phase16 N2。frontier ログで gap を再確認可
- 順序: **計測で遅れ箇所を特定 → 最小改善 → Before 比**
- **本 Phase では頭止め修正・M0 使い方見直し・N 再計測に手を出さない**（結果報告で分岐提案のみ）

**Phase18 の結果で分岐（次 Phase・親が発行。子は実装しない）:**
1. mouth 前線は改善したが **なお等速 enqueue が崩れる** → 到着順 enqueue 頭止め（先行 chunk 停滞）を計測→最小修正（図Aの順序は維持）
2. mouth は揃うのに **M0／png_wait 支配** → M0 側（既存 N=2 プールの使い方含む）
3. それでも長尺だけ不足 → N は **再計測オプション**（default は安易に上げない。Phase16 結論を尊重）

**当面やらない（全 Phase 共通の継続禁止）:**
- ジッタ延長で中盤隠し、付け替え系、口形品質捨て、6コア全振り

**禁止（継続＋本 Phase 強調）:**
- 初期ジッター延長で中盤 REB を「直した」ことにする（初期ジッタは開始前のみ）
- 直列補給負けモデルで設計する／口形一致を捨てる／mouth_closed 埋めで wait_mouth を消す
- 根拠なし N↑、coalesce／付け替え、音声先行 enqueue、clear 隠蔽、短タイムアウト
- 図A・到着順 enqueue・方式2・SSOT・Phase14 IDLE_BG 破壊
- `.cursorrules` §2 時間軸図・誤解禁止に反する説明で Pass しない

**Pass 基準（骨子）:**
- [x] knn 時点の mouth vs until/claim_gap が Before 比で改善 → **until−mouth_cov 常時0、claim_gap≤0 ~33%、wait_mouth↓**
- [x] 中盤 wait_mouth↓、または主観改善 → wait↓は達成。**主観中盤口フリーズは未達** → Pass-with-defer
- [x] 不変条件維持
- [x] 付け替え・ジッタ隠蔽・口形捨てでないこと
- [x] 分岐提案 → **1 頭止め**

**子チャット報告（受理 2026-07-30）:**
- M3: formant 未来半窓待ち（+120ms）が構造遅れの主因。**step 完了で因果 emit**＋窓をバッファへクランプ（本物 KNN。口形捨てなし）。
- Keep: `mouth_streamer_oc.py` のみ。M3 無関係 dirty（knn timeline）は除外。M1 は selfcheck ヘルパのみ。
- 主観 `sess_phase10_step2_subj_20260730_183212`: 音声正常・**2–3文目〜末尾口フリーズ**。M3 効果は維持（cov gap=0、wait≈21）。REB=3 がフリーズ開始と一致。until≥12s で **queue_wait p50≈509**、enqueue_order pending 多発 → 口は揃ったのに等速 enqueue 崩れ。

**親判定（2026-07-30）:**
- **Pass-with-defer**。M3 前線先行は計測 Pass。主観 Fail を正式受理（M3 Keep は維持・主因ではない）。
- Keep: M3 `mouth_streamer_oc.py` 因果 emit。tag: `phase18-pass`（M3 commit `0bfd8bb`、repo `M3_Live_API_1_united`）付与済み（2026-07-30）。
- 次本線: **Phase 19 = 到着順 enqueue 頭止め**（計測→最小修正。図Aの順序は維持）。
- 分岐 2（M0）／3（N再計測）は頭止め否定後まで後回し。
- ジッタ延長・付け替え・口形捨て・N↑で隠さない。

---

## Phase 19: 到着順 enqueue 頭止め（任意）

**前提:** Phase18 Pass-with-defer。作業ベース = M1 `phase17-pass`（`93f0820`）＋ M3 `phase18-pass`（`0bfd8bb`、因果 emit）。default **N=2**。mouth 前線は揃っている前提。

**目的:** 口が揃った後も中盤で等速 enqueue が崩れる主因として、**到着順 enqueue の頭止め（先行 chunk 停滞で後続完了分が player に届かない）** を計測し、図Aの順序を維持したまま最小修正する。

**スコープ:**
- 主対象: M1 の到着順 enqueue／dispatcher／先行 chunk 待ち（頭止めの観測と最小緩和）。順序保証（chunk_idx 到着順）は壊さない
- 主テスト: `--no-fast_inmemory`・N=2。Before: Phase18 主観 `183212`／メトリクス `180805`。M3 Keep は維持・巻き戻さない
- 順序: **計測で頭止めを確認 → 最小修正 → Before 比（queue_wait／pending／REB／主観）**
- M0／N↑は本 Phase の主対象外（頭止め否定後に親が分岐）

**禁止（継続）:**
- ジッタ延長で中盤隠し、付け替え、口形捨て、音声先行 enqueue、clear 隠蔽、短タイムアウト
- 到着順の破棄（後続を先行 chunk より先に player へ出すこと）
- 根拠なし N↑、6コア全振り、図A・方式2・SSOT・Phase14 IDLE_BG・Phase18 M3 成果の破壊
- `PROGRESS.md` 編集（親のみ）

**Pass 基準（骨子）:**
- [x] 頭止めが Before 比で計測改善、または主因を計測で閉じる → **閉じた（主因ではない）**
- [ ] 中盤 REB／主観口フリーズ改善 → **未達**（挙動修正は悪化で破棄）
- [x] enqueue 到着順維持・不変条件 OK
- [x] ジッタ／口形捨て／付け替えで隠していない

**子チャット報告（受理 2026-07-30）:**
- `order_wait≈0`／`push_wait≈queue_wait` → dispatcher HOL ではない。late qw の本体は直列 KNN（push_turn）待ち。
- 挙動修正2案（push-before-acquire／release-around-push）は悪化 → 破棄。Keep = 観測フィールドのみ。
- その後の長尺主観は改悪方向（1文目からフリーズ／全程閉じ口の例あり）。多ターン≈2文は完走 → VAD常時死にではない。

**親判定（2026-07-30）:**
- **Pass-with-defer**（分岐1＝HOL 仮説の閉鎖）。Keep = 観測のみ。挙動差分は残さない。
- **次は分岐2（M0）に進まない。** 先に長尺品質のベース復帰（Phase18 回帰切り分け）。
- VAD 新 Phase を本線にしない（改悪のマッチポンプ禁止）。VAD 全程0はベース復帰後に再発するときだけ独立対応。
- 以降の品質 Phase は「長尺品質ライン」＋子セルフゲートを適用。

---

## Phase 20: Phase18 回帰切り分け／ベース復帰

**前提:** Phase19 Pass-with-defer。フルロールバック（Phase0／マルチ前）はしない。作業は **ピンポイント**: Phase18 M3 因果 emit の bisect／revert／副作用最小修正。

**目的:** 長尺主観を **「1文目リップOK・2文目途中フリーズ」**（Phase18 Keep 直後〜`183212` 型）まで復帰させる。1文目からフリーズ／全程閉じ口の改悪を止める。

**スコープ:**
- 第一候補: M3 `phase18-pass`（`0bfd8bb`）因果 emit の bisect／revert／副作用最小修正
- M1 Phase19 観測は可。Phase19 挙動修正は再投入禁止
- 復帰確認: 長尺主観＋子セルフゲート。多ターン非回帰の短確認
- 復帰後に残る中盤フリーズは次本線（M0／等速）。N↑後回し
- VAD 全程0は本線化しない（復帰後再発時のみ）

**禁止:**
- ジッタ延長・付け替え・口形捨て・音声先行・clear 隠蔽・短タイムアウト・N↑・6全振り
- フルロールバック、VAD 新 Phase としての前進扱い
- ゲート未達での「改善報告」／親への主観依頼
- `PROGRESS.md` 編集

**Pass 基準（骨子）— 長尺品質ライン適用:**
- [x] 長尺主観が「1文目OK・2文目途中フリーズ」まで復帰 → **`134138` で到達**（全程閉じ口改悪ではない）
- [x] 子セルフゲート通過（6–10s 変化あり。10s 以降の死は残差として次へ）
- [x] 不変条件維持。多ターン非回帰 OK（`133246`）
- [x] 復帰手段明記 → **コード変更なし（因果 emit Keep）。Phase18 は改悪主因否定**

**子チャット報告（受理 2026-07-31）:**
- bisect: 因果 emit ON≈OFF（同一 PCM）→ Phase18 は全程閉じ口改悪の主因ではない。revert 益なし → Keep。
- 改悪 `223210`/`190747`: 10s まで無音→以降に音声集中＋高 RMS・vad≈0。
- 主観追記: 多ターン `133246` OK。長尺 `134138` = 183212 型復帰（1文目終わり頃から口フリーズ。last nonzero≈10.2s）。
- 残差仮説: **`max_buffer_s=10` トリム後も EnergyVAD が絶対 step でスライス → 以降 vad_active=0 固定**（多ターンは短いので出ない）。

**親判定（2026-07-31）:**
- **Pass**（復帰目標達成）。Phase18 因果 emit **Keep 維持**（revert しない）。
- 次本線: **Phase 21 = M3 VAD buffer/index 最小修正**（マッチポンプの「VAD新Phase化」ではない。復帰確認後の残差本丸）。
- M0／N↑は後回し。ジッタ延長で隠さない。

---

## Phase 21: M3 VAD buffer/index（任意）

**前提:** Phase20 Pass。作業ベース = M1 現行＋ M3 `phase18-pass`（因果 emit Keep）。default **N=2**。長尺品質ライン＋子セルフゲート適用。

**目的:** `max_buffer_s=10` トリムと EnergyVAD の絶対 step スライスが噛み合い、**音声があるのに vad_active=0 → 閉じ口**になる問題を最小修正する。長尺で 10s 以降／2文目以降の口フリーズを Before（`134138`／`183212`）比で改善する。

**スコープ:**
- 主対象: M3（VAD バッファ／index／トリム後の step 整合）。M1 は観測・配線の最小のみ
- 主テスト: 長尺 N=2・`--no-fast_inmemory`。多ターン短確認（非回帰）
- Before: `logs/sess_phase10_step2_subj_20260731_134138`（復帰後残差）／`183212`
- 順序: 仮説確認（トリム後 index）→ 最小修正 → セルフゲート → 長尺主観

**禁止:**
- ジッタ延長・付け替え・口形捨て・音声先行・clear 隠蔽・短タイムアウト・N↑・6全振り
- 図A・方式2・SSOT・Phase18 因果 emit の無断破壊
- ゲート未達での改善報告／親主観依頼
- `PROGRESS.md` 編集
- 「VAD新Phase」として Phase20 改悪をすり替える説明（本 Phase は復帰後残差の本丸）

**Pass 基準（骨子）— 長尺品質ライン:**
- [x] 長尺主観で 2文目以降／10s 以降の口フリーズが Before 比で改善 → **大幅改善**（`145030`）
- [x] セルフゲート: 高 RMS 帯で vad/mouth 回復（10–20s nz 2.4%→98%）
- [x] 多ターン非回帰（`145500`）。不変条件維持
- [x] トリム後も相対 index で VAD 追従する説明と一致

**子チャット報告（受理 2026-07-31）:**
- 仮説再現→ VAD スライスをトリム後バッファ相対 index に修正（emit 側と同型）。
- After `144410`／主観 `145030`: ≥10s 口死は閉鎖。5–6文目まで基本維持。散発欠落は残差。
- Phase18 因果 emit Keep。M1 本番差分なし。knn dirty 除外。

**親判定（2026-07-31）:**
- **Pass**（長尺品質ライン主条件達成）。Keep = M3 `mouth_streamer_oc.py` の VAD 相対 index のみ。
- tag: `phase21-pass`（M3 commit `02dd1aa`）付与済み（2026-07-31）。
- 残件 defer: 長尺散発 PNG 欠落／多ターン末の軽い切れ → **Phase22（任意）**。M0／N↑はなお後回し可。
- メモリは未評価のまま並行観測可（本線差し替えなし）。

---

## Phase 22: 長尺散発欠落／等速残差（任意）

**前提:** Phase21 Pass。M3 VAD 崖は閉鎖。作業ベース = M3 `phase21-pass`（`02dd1aa`）＋因果 emit Keep。M1 は現行（Phase19 観測のみ可）。default **N=2**。長尺品質ライン＋子セルフゲート適用。

**目的:** VAD 口死とは別の残差—長尺の**散発欠落**（ところどころ口／PNG 抜け）、等速 enqueue／REB 残、多ターン末の軽い切れ—を計測で切り分け、最小改善する。主観悪化は Fail・revert。

**スコープ:**
- Before: Phase21 主観 `logs/sess_phase10_step2_subj_20260731_145030`（大幅改善済み・散発欠落残）／多ターン `145500`
- 主テスト: 長尺 N=2・`--no-fast_inmemory`。多ターン短確認（非回帰）
- 切り分け優先: 散発欠落が mouth／M0 png／enqueue／VirtualCam のどこか → 最小修正は該当層のみ
- 並行観測（本線化しない）: RSS 時系列・可能なら qsize。単調悪化が主因指紋なら親へメモリ Phase 提案のみ
- M3 VAD／因果 emit は巻き戻さない。N↑は安易に本線化しない（Phase16 結論）

**禁止:**
- ジッタ延長・付け替え・口形捨て・音声先行 enqueue・clear 隠蔽・短タイムアウト・frame drop 間引き・先制 gc.collect
- 図A・到着順・方式2・SSOT・Phase14 IDLE_BG・Phase18/21 M3 成果の破壊
- ゲート未達での改善報告／親主観依頼
- `PROGRESS.md` 編集

**Pass 基準（骨子）— 長尺品質ライン:**
- [x] 長尺主観で散発欠落／途切れが Before（`145030`）比で改善 → **大幅改善**（局在化した残差のみ）
- [x] セルフゲート通過（VAD 崖再発なし）
- [x] 多ターン非回帰。不変条件維持
- [x] 切り分けと修正層一致 → 等速崩れ（claim 120ms vs until ~40ms → wait_mouth）に step1 最小修正

**子チャット報告（受理 2026-07-31）:**
- mouth/VAD 穴・中盤 png_verified 多発は否定。主因＝ claim 窓が playback until を跨ぐ wait_mouth スパイク→pending 枯渇 REB。
- step1: until クランプ mouth ゲート＋render 専用 hold-extend（last mouth_id、`mouth_closed` ではない）。
- 主観 `230158`: 最後まで音声＋リップ基本維持。2文目途中一瞬フリーズ＋終端間際停止。REB 5→2、wait_mouth≈0。
- 多ターン `230719` 非回帰。RSS 単調悪化の主因指紋なし。M3 未変更。session_loop 観測 dirty は Keep 外。

**親判定（2026-07-31）:**
- **Pass-with-defer**。散発「ところどころ」型から局在残差へ。Keep = M1 step1 のみ（hold-extend 承認）。
- tag: `phase22-pass`（M1 commit `a26efcf`、step1 のみ）付与済み（2026-07-31）。session_loop・M3 未含。
- M3 Phase18/21 Keep。Phase19 session_loop 観測は Keep に含めない。
- 残件 → **Phase23（任意）**: 中盤 REB1回＋終端停止。ジッタ延長で隠さない。

---

## Phase 23: 中盤 REB1／終端停止残差（任意）

**前提:** Phase22 Pass-with-defer。作業ベース = M1 `phase22-pass`（`a26efcf`、step1 hold-extend）＋ M3 `phase21-pass`（`02dd1aa`）。default **N=2**。長尺品質ライン＋子セルフゲート適用。

**目的:** Phase22 後に局在した残差—(1) 長尺中盤の一瞬フリーズ（REB 1回級）(2) 終端間際の音声・リップ停止—を計測で切り分け、最小改善する。主観悪化は Fail・revert。

**スコープ:**
- Before: Phase22 主観 `logs/sess_phase10_step2_subj_20260731_230158`（REB@~2.5s/~9.9s＋終端≈18.9s）／多ターン `230719`
- 主テスト: 長尺 N=2・`--no-fast_inmemory`。多ターン短確認（非回帰）
- 切り分け: 中盤 REB と終端停止は同一原因か別か。層は mouth／M0／enqueue／player／tail のいずれか1つに絞る
- Phase22 hold-extend は維持が原則。副作用（sticky）が主因なら縮小は可（口形捨て・closed 埋めは禁止）
- M3 VAD／因果 emit・到着順・N↑安易本線化は禁止。RSS 並行観測可（本線差し替えなし）

**禁止:**
- ジッタ延長・付け替え・口形捨て・音声先行 enqueue・clear 隠蔽・短タイムアウト・frame drop・先制 gc.collect
- 図A・方式2・SSOT・Phase18/21/22 成果の無断破壊
- ゲート未達での改善報告／親主観依頼
- `PROGRESS.md` 編集

**Pass 基準（骨子）— 長尺品質ライン:**
- [ ] 長尺主観で中盤一瞬フリーズおよび／または終端停止が Before（`230158`）比で改善 → **未達（改善候補なし）**
- [x] 切り分け実施 → 中盤と終端は別因。縫い目試行はトレードオフで不採用
- [x] 本番差分なし（`phase22-pass` 復帰）。悪化を残していない

**子チャット報告（受理 2026-08-01）:**
- 中盤 REB@~2.5s＝idle 浅バッファ、@~9.9s＝idle→real 縫い目（STOP_ON_REAL_AUDIO）。終端＝push_wait／tail（別件）。
- 縫い目修正2案は改悪または REB残＋AUDIO_BEFORE → 破棄。hold-extend 未縮小。M3 未変更。
- 主観依頼なし。多ターン未実施。

**親判定（2026-08-01）:**
- **Hold**（Keep All 不可・本番差分なし）。縫い目の「許容定義決め」は今はやらない（仕上げ論点・低優先）。
- 終端／縫い目／idle 浅バッファは既知メモとして defer。
- Phase21/22 Keep（M3 VAD・step1 hold-extend）維持。
- 次本線: **Phase 24 = メモリ／キャッシュ削減**（運用耐久・長尺化備え。残 REB1 の特効薬扱いしない）。その後 N=2/3/4 再計測（default 据え置き）。

---

## Phase 24: メモリ／キャッシュ削減（任意）

**前提:** Phase23 Hold。作業ベース = M1 `phase22-pass`（`a26efcf`）＋ M3 `phase21-pass`（`02dd1aa`）。default **N=2**。長尺品質ライン＋子セルフゲート適用。

**目的:** 数十分配信／長尺化に備えた **運用耐久**のため、メモリ／キャッシュを計測→削減する。Phase22 時点で RSS 単調悪化が主因指紋ではなかったため、**中盤 REB1 の特効薬扱いをしない**。品質非回帰が必須。

**スコープ:**
- 計測ファースト: 長尺（および可能なら耐久）で親／M0 Worker の RSS 時系列、可能なら主要 Queue qsize、既存 wait/lock/png/queue/push/order_wait
- 削減候補（計測で優先度決定）: M0 スプライト／フレームキャッシュ、ターン境界 flush、不要な保持・コピー、履歴肥大など
- 主テスト: 長尺 N=2・`--no-fast_inmemory`＋品質セルフゲート。可能なら多ターン連続または長時間耐久
- Before 品質: `230158`／Phase22 水準を非回帰基準とする
- その後（別 Phase）: N=2/3/4 再計測（default 据え置き）。本 Phase では N↑しない

**禁止:**
- frame drop／deque 間引き、先制 gc.collect を改善手段にする
- ジッタ延長・付け替え・口形捨て・音声先行 enqueue・clear 隠蔽・短タイムアウト
- 図A・方式2・SSOT・Phase18/21/22 Keep の破壊
- 根拠なし N↑、6コア全振り
- ゲート未達での「品質改善」主張、`PROGRESS.md` 編集

**Pass 基準（骨子）:**
- [x] 長尺 RSS 時系列（削減前後）→ 親 **頭打ち**（+8–9MB 級）。M0 は有界プラトー
- [x] 長尺品質非回帰（`165233` 正常。ゲート OK）
- [x] 耐久: 12t A/B で親頭打ち・品質ほぼ同帯（明確な Phase24 回帰なし）。28t 悪化は今回再現せず→ばらつき／尺要因メモ
- [x] 不変条件維持。残 REB／縫い目／終端は主 Pass にしていない

**子チャット報告（受理 2026-08-01）:**
- 最大項: MouthStreamer 全履歴 flush→disk 再読込。削減: M3 compact flush／M1 in-mem KNN＋flush 間引き＋finalize／M0 turn reset 実 flush。
- 主観最終: 長尺 `165233` OK。12t A vs B2 ほぼ同帯（回帰なし）。残るターン末フリーズ／CATCHUP は baseline にもあり次線。
- 旧B `214408` は stash 未復帰走行→归因無効・破棄。

**親判定（2026-08-01）:**
- **Pass-with-defer**。メモリ目的達成寄り。Keep All 可（**M1 + M3 + M0** の Phase24 削減のみ）。
- tag `phase24-pass` 付与済み: M1 `2510f1c` / M3 `abf8226` / M0 `af3dc72`（2026-08-01）。push 未実施。
- 孤児 `m0_persistent_worker` のホスト掃除は **運用として可**（品質 Fix 手段にしない。先制 gc.collect 禁止は維持）。
- 次: **Phase25 = 削減後 N=2/3/4 再計測**（default 据え置き・親承認後発行）。縫い目／終端はなお defer。

---

## Phase 25: N 再計測 A/B（削減後）（任意）

**前提:** Phase24 Pass-with-defer。作業ベース = M1/M3/M0 各 `phase24-pass`（`2510f1c` / `abf8226` / `af3dc72`）＋品質 Keep（hold-extend／VAD／因果 emit）。**default N=2 据え置き**（計測完了まで変更禁止）。長尺品質ライン＋子セルフゲート適用。

**目的:** メモリ削減後ベースで **N=2（基準）→ N=3 → N=4** を同一条件再計測し、RSS／品質／供給指標を更新したうえで、default 変更の Go/No-Go を親に提案する。Phase16（N↑だけでは中盤を解かない）を尊重しつつ、削減後の前提を更新する。**本 Phase は計測が主。無断で default を変えない。**

**スコープ:**
- 同一長尺台本・`--no-fast_inmemory` で N=2/3/4（各1本以上。可能なら主観も）
- 見る指標: 中盤〜後半の主観口、REB、供給リード、wait_mouth/lock/png/m0、queue/push/order_wait、**RSS（親＋M0 Worker、子プロセス込み）**
- Before 参照: Phase16（N↑効果なし）／Phase24 品質（`165233`・12t B2）
- CLI 上限 1..4 既存のまま。6コア全振り禁止
- 縫い目／終端／残 REB1 は観測メモ可。本 Phase の「N で直す」対象にしない
- 本番の挙動「改善」実装は原則不要（計測ヘルパのみ可）

**禁止:**
- **計測完了前に default N を変えること**
- ジッタ延長・付け替え・口形捨て・音声先行・clear 隠蔽・短タイムアウト・frame drop・先制 gc
- 図A・方式2・SSOT・Phase21/22/24 Keep の破壊
- N>4／6コア全振り、`PROGRESS.md` 編集
- ゲート未達での「N↑で改善」主張

**Pass 基準（骨子）:**
- [x] N=2/3/4 の同一条件比較表（長尺＋多ターン主観）
- [x] default 据え置き。親へ Go/No-Go → **No-Go（default=N=2 維持）**
- [x] 不変条件維持。Phase24 RSS 頭打ちは N↑で破綻しないが線形増
- [x] 無理な Hotfix なし（計測ヘルパのみ）

**子チャット報告（受理 2026-08-02）:**
- 長尺≈20s: REB・mid wait/lock/m0 は N 横ばい。RSS 線形（302→355→417）。ゲートは全通過だが N↑優位なし。
- 多ターン8t主観: N=2 やや悪化感（1回）、N=3 主観微差「少し良い」だが REB は非改善、N=4 は REB 明確悪化。
- Phase16 結論を削減後でも再確認: N↑で中盤/後半口問題は閉じない。品質改善は Phase18/21/22 Keep 側。

**親判定（2026-08-02）:**
- **Pass-with-defer**。計測＋主観で閉鎖。
- **default = N=2 維持（No-Go）**。N=3 非推奨。N=4 は CLI 上限のみ。
- **N=2 vs N=3 微差の再テストは不要**（親希望なし）。
- Keep All 可（計測ヘルパのみ。本番／default 未変更）。tag `phase25-pass` は任意・必須ではない。
- 基本線は一通り閉鎖（VAD／口前線／hold-extend／メモリ／N=2 再確認）。
- 次: **Phase26 = 残差指紋の横断切り分けのみ（実装なし）** → 最多指紋へ最小修正（見込み順: 終端 → 多ターン後半 ※同型なら合流 → 縫い目は最後）。縫い目許容定義 Phase は作らない。N↑・ジッタ延長・frame drop は再開しない。

---

## Phase 26: 残差指紋の横断切り分け（任意・分析のみ）

**前提:** Phase25 Pass-with-defer。作業ベース = 各 `phase24-pass`（品質 Keep: VAD／因果 emit／hold-extend）。default **N=2**。長尺品質ライン＋子セルフゲート適用。

**目的:** ターン後半の散発フリーズ／画像欠落（ばらつきあり）について、既知残差ラベルを横断して **指紋を切り分けるだけ**。実装・「改善」Fix はしない。

**切り分け対象（例）:**
- idle→real 縫い目（STOP_ON_REAL_AUDIO 等）
- 中盤 REB（数件級）
- 終端停止／末尾 ENQUEUE_BLOCKED・push_wait
- 多ターン後半フリーズ／SSOT_CATCHUP スパイク
- その他（口 nz 落ち・png 欠・queue/push 等）

**スコープ:**
- 既存ログ＋必要なら N=2・`--no-fast_inmemory` の長尺／多ターン再計測（観測のみ）
- 出力: 症状×指紋×層の表、最多指紋、次最小修正の優先順提案（親承認待ち）
- **実装なし。** 本番差分を残さない

**修正見込み順（親確定・実装は次 Phase）:**
1. 終端
2. 多ターン後半（終端と同型なら合流）
3. 縫い目は最後（許容定義専用 Phase は作らない）

**禁止:**
- 実装 Fix、N↑、ジッタ延長、frame drop、付け替え、口形捨て、音声先行 enqueue
- 縫い目「許容定義」Phase の新設・本線化
- `PROGRESS.md` 編集、ゲート未達での改善主張

**Pass 基準（骨子）:**
- [x] 残差ラベル横断の指紋表（長尺10＋多ターン10）
- [x] 最多指紋と層を根拠付きで特定
- [x] 次最小修正の優先順を親承認待ちで提案（実装しない）
- [x] 本番差分なし（観測ヘルパのみ）

**子チャット報告（受理 2026-08-02）:**
- セッションヒット最多は縫い目だが、現残差の重症度本命は **終端 BLOCKED/AUDIO_BEFORE** ＋ **多ターン後半 CATCHUP（virtualcam）**。
- BLOCKED ≡ AUDIO_BEFORE（同数）。hang_used=0。長尺 keep は終端 push スパイク減衰・CATCHUP=0。
- 多ターン後半: BLOCKED は終端と同型で合流可。CATCHUP は別層。

**親判定（2026-08-02）:**
- **Pass**。Keep＝観測ヘルパのみ可。
- 多ターン後半は **2チケット分離**: **Phase27=終端/BLOCKED → Phase28=CATCHUP/virtualcam**（1 Phase 混在禁止）。
- `push_wait`／`order_wait` 分解ログは **Phase27 の観測として最小復元可**（別 Phase 不要）。
- 縫い目許容定義 Phase は作らない。縫い目 Fix は最後。N↑・ジッタ・frame drop 再開しない。

---

## Phase 27: 終端／ENQUEUE_BLOCKED（任意）

**前提:** Phase26 Pass。作業ベース = 各 `phase24-pass`＋品質 Keep。default **N=2**。長尺品質ライン＋子セルフゲート適用。

**目的:** `FP_TAIL_PUSH_BLOCK`（ターン末 `ENQUEUE_BLOCKED` / `AUDIO_BEFORE_M0` ガード経路）を計測→最小修正し、長尺間欠および多ターン末の途切れ／ガード発火を Before 比で改善する。**CATCHUP／virtualcam は触らない**（Phase28）。

**スコープ:**
- 主対象: enqueue／tail 層。必要なら `push_wait`／`order_wait` 観測の最小復元
- Before: 多ターン `140224`（AB/BLOCK=5）／長尺 keep `165233`（BLOCK=0 のこともある＝間欠）
- 主テスト: N=2・`--no-fast_inmemory`。長尺＋多ターン短確認
- Phase28（CATCHUP）と混在させない

**禁止:**
- virtualcam CATCHUP「直し」を本 Phase に混ぜる
- ジッタ延長・付け替え・口形捨て・音声先行 enqueue・clear 隠蔽・短タイムアウト・frame drop・N↑
- 縫い目本線化、`PROGRESS.md` 編集、ゲート未達での改善主張
- Phase18/21/22/24 Keep の破壊

**Pass 基準（骨子）— 長尺品質ライン:**
- [x] 終端 BLOCKED・AUDIO_BEFORE 発火減 → **multi/long とも 0**（hold-extend 後 enqueue）
- [x] セルフゲート通過。CATCHUP を本 Phase 成果にしない
- [x] 多ターン非回帰・不変条件維持
- [x] 主観: 終端途切れ型は改善。前半ターン末の口詰まり残 → Phase28

**子チャット報告（受理 2026-08-03）:**
- push/order 観測復元＋ターン末 hold-extend（音声先行なし）。AB/BLOCK 5→0。
- 親主観 `135918`（N=2）: T1–4 末口詰まり残、T5 以降概ね正常。CATCHUP 1028→659（観測のみ）。
- 終端追加 Hotfix なし。N=4 `134914` は参考のみ。

**親判定（2026-08-03）:**
- **Pass-with-defer**。Keep All 可（観測復元＋終端 hold-extend）。
- tag: `phase27-pass`（M1 commit `dff3e62`）付与済み（2026-08-03）。
- 次: **Phase28 = CATCHUP／VirtualCam**（`FP_MULTI_LATE_CATCHUP`）。終端と混在させない。
- 縫い目本線化・N↑・ジッタ・frame drop 再開なし。

---

## Phase 28: 多ターン後半 CATCHUP／VirtualCam（任意）

**前提:** Phase27 Pass-with-defer。作業ベース = M1 `phase27-pass`（`dff3e62`）＋各 `phase24-pass` 品質 Keep。default **N=2**。長尺品質ライン＋子セルフゲート適用。

**目的:** `FP_MULTI_LATE_CATCHUP`（virtualcam SSOT_CATCHUP 後半スパイク）を計測→最小修正し、多ターン前半〜後半のターン末口詰まり／画像欠落を Before 比で改善する。**終端 BLOCKED 経路・enqueue 追加直しはしない**（Phase27 済み）。

**スコープ:**
- 主対象: virtualcam／Sync SSOT 表示側（CATCHUP の原因層）
- Before: 多ターン `logs/sess_phase11_subj_20260803_135918`（Phase27 After・CATCHUP≈659、T1–4 詰まり）／更に旧 `140224`（CATCHUP≈1028）も参照可
- 主テスト: 多ターン N=2・`--no-fast_inmemory`（本丸）。長尺は非回帰短確認
- audio_ms 照合を壊さない。sequential frame 消費を復活させない

**禁止:**
- 終端 hold-extend の巻き戻し／enqueue 音声先行で CATCHUP を隠す
- ジッタ延長・付け替え・口形捨て・clear 隠蔽・短タイムアウト・frame drop・N↑
- 縫い目本線化、`PROGRESS.md` 編集、ゲート未達での改善主張
- Phase18/21/22/24/27 Keep の破壊

**Pass 基準（骨子）— 長尺品質ライン:**
- [ ] 多ターン主観でターン末口詰まり／画像欠が Before（`135918`）比で改善 → **横ばい（悪化なし・明確改善なし）**
- [x] CATCHUP 主因（ターン境界 sticky）を計測で特定し VCam defer を入れた。件数改善は親主観ランでは未再現 → Pass-with-defer
- [x] AB/BLOCK=0 維持。長尺非回帰
- [x] Phase27 非破壊

**子チャット報告（受理 2026-08-03）:**
- 主因: 新 `frame_offset` 適用中に旧ターン PCM が残る → 誤照合で旧 FG sticky。
- VCam: sync_meta 採用 defer（`SSOT_META_DEFER`）＋欠番スキップ。enqueue／終端未変更。
- 子 After `142439`: CATCHUP 659→508・gap 縮小。親主観 `144546`: CATCHUP=986・体感横ばい（計測≠主観）。長尺 `145147` 非回帰 OK。

**親判定（2026-08-03）:**
- **Pass-with-defer**。Keep All 可（VCam META_DEFER）。主観クリアは未達。
- tag: `phase28-pass`（M1 commit `d71afcf`、virtualcam のみ）付与済み（2026-08-03）。
- 次本線: **Phase29 = 候補 A**（session_loop で sync_meta の frame_offset／base 更新を旧キュー排水後 or 新ターン初回 enqueue 時へ）。表示 SSOT の根。
- 候補 B（ターン末供給遅れ）は A の後、または A 否定後。1 Phase 混在禁止。
- 縫い目・N↑・ジッタ・frame drop 再開なし。

---

## Phase 29: sync_meta 更新タイミング（任意）

**前提:** Phase28 Pass-with-defer。作業ベース = M1 `phase28-pass`（`d71afcf`、VCam META_DEFER）＋ `phase27-pass`（終端 hold-extend）。default **N=2**。長尺品質ライン＋子セルフゲート適用。

**目的:** sync_meta の `frame_offset`／base 更新を **旧キュー排水後、または新ターン初回 enqueue 時** にずらし、旧 PCM 再生中の新 offset 誤適用を根から防ぐ。多ターン T 末口詰まりを Before（`135918`／`144546`）比で改善する。

**スコープ:**
- 主対象: session_loop の sync_meta 書き込みタイミング（表示 SSOT の根）
- Phase28 VCam defer は維持（両立可）。enqueue 音声先行・終端 hold-extend 巻き戻し禁止
- Before: `144546`（P28 主観横ばい）／`135918`（P27 After）
- 主テスト: 多ターン N=2・`--no-fast_inmemory`。長尺非回帰短確認
- 候補 B（供給遅れ）は実装しない（観測メモ可）

**禁止:**
- VCam／enqueue／終端の広い同時改修（本 Phase は sync_meta タイミング）
- ジッタ延長・付け替え・口形捨て・音声先行・clear 隠蔽・短タイムアウト・frame drop・N↑
- sequential frame 復活、`PROGRESS.md` 編集、ゲート未達での改善主張

**Pass 基準（骨子）— 長尺品質ライン:**
- [x] 多ターン主観で T 末詰まりが Before 比で改善 → **全体改善**（T4/T5一瞬・T8のみ残）
- [x] ターン境界 sticky／誤 META が計測で改善 → **T1–T7 CATCHUP=0**。T8 は偽ゼロ commit 残
- [x] AB/BLOCK=0・Phase27/28 Keep 維持・長尺非回帰（早期終了は API 側・改悪ではない）
- [x] フル Pass 保留 → Pass-with-defer＋狭い Hotfix

**子チャット報告（受理 2026-08-03）:**
- sync_meta を初回 enqueue 直前 commit（`played+pending`）。子 After CATCHUP 986→2。
- 親主観 `175711`: 全体改善。T1–7 境界 CATCHUP=0。T8 のみ `base_played_samples=0` 偽ゼロ commit → 巨大 audio_ms CATCHUP。
- 長尺 `180308`: 品質非回帰。90s 未達は generation_complete 早期（Before 同型）。

**親判定（2026-08-03）:**
- **Pass-with-defer**。Keep All 可（候補 A＝enqueue 時 commit）。
- tag: `phase29-pass`（M1 commit `6a35cd7`、session_loop のみ）付与済み（2026-08-03）。T8 偽ゼロ Hotfix は次。
- 次: **Phase29 Hotfix**（狭い）— commit 時 `played==0` かつ直前ターンで再生が進んでいたら再読込／playback_ref 優先／commit 拒否して再試行。
- 候補 B・ジッタ・N↑は Hotfix 後。縫い目本線化なし。

---

## Phase 29 Hotfix: sync_meta commit 偽ゼロ

**前提:** Phase29 Pass-with-defer。作業ベース = M1 `phase29-pass`（`6a35cd7`）＋ `phase28-pass`／`phase27-pass`。default **N=2**。

**目的:** ターン跨ぎ commit で `playback_state` が一時的に `played_samples=0`（空ファイル／レース）を読んで `base=0` のまま新 `frame_offset` を載せる不具合を潰す。T8 型の境界 CATCHUP／sticky を防ぐ。

**スコープ:**
- session_loop の sync_meta commit 読み取りのみ（最小）
- 候補 A の意図（排水後／初回 enqueue 時）は維持
- Before: `logs/sess_phase11_subj_20260803_175711`（T8 偽ゼロ）
- 主テスト: 多ターン N=2（8ターン以上推奨）。長尺非回帰短確認

**禁止:**
- 候補 B 本線化、ジッタ延長、N↑、frame drop、音声先行、Phase27/28 巻き戻し
- `PROGRESS.md` 編集、ゲート未達でのフル Pass 主張

**Pass 基準:**
- [x] 多ターンで `base_played_samples=0` の誤 commit が再発しない → T2–T8 すべて非ゼロ。T8 型消滅
- [x] 最終ターン型 CATCHUP／sticky が Before（`175711` T8）比で改善 → CATCHUP 全ターン 0
- [x] T1–7 境界 CATCHUP=0 を回帰させない
- [x] AB/BLOCK=0・Phase27–29 Keep 維持。主観で偽ゼロ型フリーズは解消（残は欠落寄り＝候補 B）

**子チャット報告（受理 2026-08-03）:**
- commit 読み取り堅牢化＋ last-good seed＋偽ゼロ時 COMMIT_DEFER。候補 A 維持。
- 親主観 `213604`: 全体まずまず。軽い詰まり＋画像欠落残（劇的改善ではない）。偽ゼロ型は閉鎖。
- 長尺 `214228`: 正常・一瞬欠落×2。リップフリーズなし。

**親判定（2026-08-03）:**
- **Pass-with-defer**。Keep All 可。sync_meta 偽ゼロ系は再オープンしない。
- tag: `phase29hf-pass`（M1 commit `a656270`、session_loop のみ）付与済み（2026-08-03）。
- 次本線: **Phase30 = 候補 B**（中盤 REB／供給／画像欠落）。Phase27–29hf Keep 維持。

---

## Phase 30: 中盤供給／REB／画像欠落（候補 B）（任意）

**前提:** Phase29hf Pass-with-defer。作業ベース = M1 `phase29hf-pass`（`a656270`）＋ `phase28-pass`／`phase27-pass`。default **N=2**。長尺品質ライン＋子セルフゲート適用。

**目的:** ターン中盤〜ターン末の **供給遅れ／REB／画像欠落**（候補 B）を計測で切り分け、最小改善する。主観の軽いリップ詰まり・欠落を Before（`213604`／`214228`）比で改善する。

**スコープ:**
- 主対象: M0／hold-extend 帯／pending・queue／供給リード等（表示 META 偽ゼロではない）
- Before: 多ターン `logs/sess_phase11_subj_20260803_213604`／長尺 `214228`
- 主テスト: 多ターン＋長尺 N=2・`--no-fast_inmemory`
- sync_meta 偽ゼロ／VCam META_DEFER／終端 BLOCKED は再設計しない（回帰させない）
- 縫い目は本線にしない（最後）。N↑・ジッタ延長禁止

**禁止:**
- sync_meta 偽ゼロ系の再オープン、ジッタ延長、N↑、frame drop、音声先行、口形捨て
- Phase27–29hf Keep の破壊、`PROGRESS.md` 編集
- ゲート未達での改善報告

**Pass 基準（骨子）— 長尺品質ライン:**
- [x] 多ターン／長尺主観で中盤詰まり・画像欠落が Before 比で改善 → **全体改善**（T2/T6 末の軽残差のみ）
- [x] REB／供給: post_gen REB 3→0、wait_mouth max 大幅減。idle 浅い REB は未着手（件数増あり・本線外）
- [x] CATCHUP 境界 sticky・AB/BLOCK=0 非回帰
- [x] 不変条件・セルフゲート維持

**子チャット報告（受理 2026-08-04）:**
- `generation_complete` で短短落なら即 live hold-extend（`clear_queue` 非触）。META／偽ゼロ未着手。
- 親主観 multi `140212`: 全体改善。T2/T6 末のみ軽詰まり。長尺有効 `142929`: 悪くない・欠落×2・口フリーズなし。無効ラン `140913` 除外。

**親判定（2026-08-04）:**
- **Pass-with-defer**。Keep All 可（gen_complete 早期 mouth hold-extend）。
- tag: `phase30-pass`（M1 commit `4d19fb9`、session_loop のみ）付与済み（2026-08-04）。
- Phase27–29hf 非破壊。偽ゼロ系再オープンなし。
- 残件 defer: idle 浅い REB／mid-real 供給ギャップ／散発画像欠落。縫い目本線化・N↑・ジッタ延長はしない。
- 次: **Phase31 = 発話中 mid-real 供給／残欠落のみ**（idle／縫い目は本線外）。効き薄なら品質実装打ち切り→運用耐久へ。

---

## Phase 31: 発話中 mid-real 供給／残欠落（任意）

**前提:** Phase30 Pass-with-defer。作業ベース = M1 `phase30-pass`（`4d19fb9`）＋ Phase27–29hf Keep。default **N=2**。長尺品質ライン＋子セルフゲート適用。

**目的:** 発話中（real PCM）の **mid-real 供給ギャップ／散発画像欠落／軽いターン末詰まり**（例: T2/T6）を計測→最小改善する。idle 浅いバッファ REB・縫い目は本線外。

**スコープ:**
- Before: 多ターン `logs/sess_phase11_subj_20260804_140212`／長尺 `142929`
- 主テスト: 多ターン＋長尺 N=2・`--no-fast_inmemory`
- 層候補: mid-real pending／M0 供給ペース／hold 帯（post_gen は Phase30 済み・再設計しない）
- **効き薄判定:** 主観・REB が Before 比で明確改善しない → Pass-with-defer または Hold で品質実装を打ち切り、次は運用耐久（親発行）。無理に縫い目／N↑へ逃げない

**禁止:**
- idle／縫い目本線化、N↑、ジッタ延長、frame drop、音声先行、偽ゼロ系再オープン
- Phase27–30 Keep 破壊、`PROGRESS.md` 編集
- ゲート未達での改善報告

**Pass 基準（骨子）— 長尺品質ライン:**
- [x] 効き薄を計測で示して打ち切り提案 → **真 mid-real REB=0・供給崩壊なし。修正なしで Hold**
- [x] mid-real 指標の説明（既閉鎖）
- [x] AB/BLOCK=0・CATCHUP 境界・post_gen 維持（未改変）
- [x] idle REB を「直した」ことにしていない

**子チャット報告（受理 2026-08-04）:**
- mid-real REB（PLAYING・pl≥200）=0。pending 浅底も実発話中 0。一層の最小修正なし。
- 残は主観の軽い末詰まり／散発欠落のみ（単一レバーなし）。N↑禁止済み。

**親判定（2026-08-04）:**
- **Hold**（コード差分なし・`phase30-pass` 据え置き）。品質実装打ち切り。Keep 新規なし。
- Phase27–30 Keep 維持。親主観再依頼不要。
- 次: **Phase32 = battle/talkover/interrupt/event 短回帰**（品質新規 Fix なし）。その後 **運用耐久**。品質凍結マイルストーンは耐久後。
- やらない: mid-real 追加 Phase、idle／縫い目本線化、N↑、ジッタ、音声先行、口形捨て。

---

## Phase 32: battle / talkover / event 短回帰（任意）

**前提:** Phase31 Hold。作業ベース = M1 `phase30-pass`（`4d19fb9`）＋ Phase27–29hf Keep（同一ツリー）。default **N=2**。方式2維持。

**目的:** Phase27–30 積み上げ後に、battle／talkover／interrupt／event 経路が方式2・clear 例外・割り込み整合で非回帰であることを短確認する。**品質の新規 Fix はしない。**

**スコープ:**
- 参照: `docs/battle_runtime_talkover_ops.md` / `docs/event_runtime_ops.md`（ops が古い場合は実装・ログ優先）
- 主テスト: talkover cut-in、必要なら interrupt file、event 動画経路。`--no-fast_inmemory`・N=2
- 壊れていれば **最小修正のみ**（回帰修復）。長尺品質チューニング・縫い目／idle REB 本線化はしない
- Before 参照: Phase11 talkover/event 実績（方式2通し）

**禁止:**
- 品質新規改善、N↑、ジッタ延長、frame drop、音声先行、偽ゼロ再オープン
- idle／縫い目本線化、`PROGRESS.md` 編集
- 通常ターンでの clear 乱用（割り込み例外以外）

**Pass 基準（骨子）:**
- [x] talkover: 割り込み時のみ clear＋新ターン正常。通常 clear 0
- [x] event: 経路破綻なし。図A／SSOT 維持
- [x] 方式2維持。Phase27–30 Keep 非破壊
- [x] 回帰修復以外の品質 Fix なし（差分なし）

**子チャット報告（受理 2026-08-04）:**
- 自動短回帰 talkover／event OK。主観 `224606`（admin 割込×2＋evt_001）: 音声・リップ基本正常、割込・event 正常。
- clear=talkover×2＋event×1 のみ。AB/BLOCK/SSOT_WAIT/CATCHUP=0。本番差分なし。

**親判定（2026-08-04）:**
- **Pass**。Keep All 可（差分なし）。tag 任意・必須ではない。
- 次: **Phase33 = 運用耐久**（数十分／多ターン連続。RSS・孤児 Worker・品質非回帰監視）。
- 耐久後に問題なければ品質凍結マイルストーン。N↑・ジッタ・frame drop・偽ゼロ再オープン禁止。

---

## Phase 33: 運用耐久（任意）

**前提:** Phase32 Pass。作業ベース = M1 `phase30-pass`（`4d19fb9`）＋ Phase27–29hf Keep。default **N=2**。品質新規 Fix は原則しない。

**目的:** 数十分または多ターン連続で運用耐久を確認する。RSS 頭打ち（Phase24）、孤児 M0 Worker なし、品質が長尺品質ラインから大きく崩れないことを示す。

**スコープ:**
- 主テスト: 多ターン連続（目安 20–40t 以上）および／または長時間セッション。`--no-fast_inmemory`・N=2
- 観測: 親＋M0 RSS 時系列、孤児 Worker、AB/BLOCK、通常 clear、方式2、粗い主観（致命フリーズの有無）
- 壊れていれば最小修復のみ。品質チューニング・縫い目／idle／N↑本線化はしない
- Phase24 RSS サンプラ等の再利用可

**禁止:**
- N↑、ジッタ延長、frame drop、音声先行、口形捨て、偽ゼロ再オープン
- 品質新規チューニング、`PROGRESS.md` 編集
- 通常 clear 乱用

**Pass 基準（骨子）:**
- [x] 耐久ラン完走 → 親主観 24t 完走（`150656`）。子先行の API 1008 は環境依存
- [x] RSS 頭打ち／プラトー（親・M0）
- [x] 孤児 M0 なし（親終了連動で十分）
- [x] 致命的全体破綻なし。AB/BLOCK=0・通常 clear 0・方式2。局所フリーズは凍結後監視
- [x] 品質新規 Fix なし

**子チャット報告（受理 2026-08-05）:**
- 単一接続で API 1008 落ちあり → reconnect_per_turn で 24t 成功も記録。
- 親主観 `150656`: 24t 正常完走・reconnect なしでも可。T3–4／T10–12 に局所フリーズ（長尺後半残差＝Phase31 打ち切りと同型）。
- RSS 頭打ち・孤児なし・CATCHUP=0・偽ゼロ非再発。

**親判定（2026-08-05）:**
- **Pass-with-defer**。Keep All 可（コード差分なし）。
- **品質凍結マイルストーン**を宣言（下記）。局所フリーズは凍結後の監視／将来品質 Phase。縫い目・N↑・ジッタに戻さない。
- 運用: 多ターンで reconnect_per_turn は **必須ではない**（本ラン実証）。API 1008 時の退避として可。コード default 変更はしない。
- RSS サンプラ残骸のホスト掃除は運用として可。

---

## 品質凍結マイルストーン（2026-08-05）

**運用ベース（現行 Keep 一式）:**
| 層 | tag / commit | 内容 |
| --- | --- | --- |
| M1 | `phase30-pass`（`4d19fb9`）＋ `phase29hf-pass`（`a656270`）＋ `phase29-pass`／`phase28-pass`／`phase27-pass` | hold-extend／sync_meta／VCam META_DEFER／偽ゼロ対策 等 |
| M3 | `phase24-pass`（`abf8226`）＋ `phase21-pass`／`phase18-pass` | compact flush／VAD 相対 index／因果 emit |
| M0 | `phase24-pass`（`af3dc72`） | turn reset 実 flush 等 |
| 運用 | default **N=2**・`--no-fast_inmemory` 優先・方式2 | reconnect_per_turn は API 1008 退避（必須ではない） |

**凍結後もやらない（再開禁止）:** N↑本線化、ジッタ延長で中盤隠し、frame drop、音声先行 enqueue、口形捨て、偽ゼロ系の不用意な再設計、idle／縫い目の品質本線化。

**凍結後の監視（将来 Phase 候補・品質本線には戻さない）:** 長尺後半の局所口フリーズ（m0_ms 上昇相関）、境界 CATCHUP、累積 rebuffer、API 1008。

**役割転換（2026-08-05〜）:** リップ品質の追加チューニングは原則しない。以降の本線は **プロダクト／運用機能**（下節「新ライン」）。品質 Phase 番号（0–33 / freeze）はクローズ済み履歴として維持する。

---

## 新ライン: レスポンス／VAD プロファイル（2026-08-05〜）

> **進捗ファイル方針:** 別ファイルは作らない。本節＋下表で R ラインを管理する（親のみ編集。子は直接編集しない）。
> リップ再構築（Phase0–33／freeze）とは **番号空間を分離**（`R1`, `R2`, …）。品質チューニング・縫い目・N↑・ジッタ隠しには戻らない。

### 前提（実装 SSOT）

| 項目 | 内容 |
| --- | --- |
| 方式 | 方式2（`automatic_activity_detection=False`＋ローカル RMS VAD＋`activity_start`/`activity_end`） |
| VAD 実装 | **RMS `mic_vad_*` CLI**（Silero/WebRTC 一般論に引きずられない） |
| 体感「話し終わり〜反応」 | クライアント silence 待ち＋API `end→first_pcm`。合計の過半は API（R1 計測） |
| 関連 CLI（例） | `--mic_vad_end_enabled` / `--mic_vad_silence_ms` / `--mic_vad_min_voice_ms`（240）/ `--mic_vad_min_listen_ms`（800）／RMS 閾値類 |
| 運用ベース継承 | default **N=2**・`--no-fast_inmemory` 優先・図A・品質凍結 Keep 一式 |
| レスポンス運用ベース | 通常 **350**／攻め腕 **250**（管理画面 `vad_profile_live.txt`）。commit `eb26a9c` / tag `phase-r2-pass` |
| レスポンス本線 | **クローズ**（2026-08-06）。API `end→first` 短縮はバックログ（当面不要） |

### R フェーズ一覧（レスポンス／VAD・クローズ）

| Phase | 名称 | 状態 | Pass 日 |
| --- | --- | --- | --- |
| R1 | レスポンス遅延計測＋silence A/B＋短回帰 | `pass` | 2026-08-06 |
| R1b | silence 攻め腕短検証（250 vs 350） | `pass` | 2026-08-06（分岐 A） |
| R2 | runtime ファイル切替（350／250） | `pass` | 2026-08-06（Pass-with-defer: UI→R2b） |
| R2b | 管理画面→`vad_profile_live.txt` 書込 | `pass` | 2026-08-06 |

### プロファイル（確定・運用中）

| プロファイル | `mic_vad_silence_ms` | 用途 | 状態 |
| --- | ---: | --- | --- |
| 通常 | **350** | 日常運用 | 確定 |
| 攻め腕（バトル） | **250** | 反応優先 | 確定 |

### プロダクト本線（続き）

| Phase | 名称 | 状態 | Pass 日 |
| --- | --- | --- | --- |
| I1 | 無言→AI アイドル発話（会話後） | `pass` | 2026-08-09（Pass-with-defer: 初手→I1b） |
| I1b | 初手無言（セッション開始時の口火） | `pass` | 2026-08-09（候補A） |
| B1 | BGV 時計特定（調査のみ） | `pass` | 2026-08-09 |
| B2 | BGV↔audio_ms ズレ定量＋方式選択材料 | `pass` | 2026-08-09 |
| B3 | PLAYING 中 `played_audio_ms→BG frame` 実装 | `pass` | 2026-08-09（Pass-with-followup→B3hf） |
| B3hf | BG 固着／playback_state 読取競合 Hotfix | `pass` | 2026-08-10（Pass-with-followup→B3hf2） |
| B3hf2 | Turn 先頭 bg_pos 固着／境界スナップショット | `pass` | 2026-08-10 |
| B4 | T2 残ズレ：pose／幾何切り分け（分析のみ） | `pass` | 2026-08-10（主因 **B**） |
| B5 | pose スライス時計を BGV 継続 index へ結ぶ | `pass` | 2026-08-11（主観 Fail・方式 Keep→B5hf） |
| B5hf | pose_base snapshot／missing→0 Hotfix | `pass` | 2026-08-11（Pass-with-defer→B5hf2） |
| B5hf2 | ターン境界の誤 pose_base freeze | `pass` | 2026-08-11（Bライン **Pass-with-defer**・運用 Keep） |
| B6 | 合成瞬間 display_bg↔pose Δ（調査のみ） | `pass` | 2026-08-23（仮説2厚い・方式C採用） |
| B7 | 境で進んだ BG を pose/M0 と同じ枚へ（方式C） | `pass` | 2026-08-24（Pass-with-defer。② クローズ） |
| （defer） | 起動 BUFFERING idle Δ／EN turn_local 窓／貼り位置／口−音 | — | 第二手法なし。Colab・貼り・口−音は開かない |
| O1 | OBS WebSocket＋管理画面＋背景静止画/BGM切替 | `pass` | 2026-08-12（flat local Hotfix Keep） |
| O2 | 当てフリ（OBS事前配置ソースの見せ消し） | `pass` | 2026-08-13 |
| O3 | エージェントスミス＋音声フィルタ | `pass` | 2026-08-14 |
| （後続可） | スミス増殖加速（順次表示・delay短縮） | — | 管理画面側のみ。session_loop sleep 禁止 |
| X1 | blink 頻度（emo_id 分岐・M3生成） | `pass` | 2026-08-15（Pass-with-defer→X1b Live） |
| X1b | Live expression に blink 挿入配線 | `pass` | 2026-08-15 |
| X1c | Live 既定 blink 5000→3000 | `pass` | 2026-09-18（Pass-with-note。3s 採用。M3 5000 defer。Keep All 実施） |
| F1 | M0 FG 黒縁除去（unpremultiply 試行） | `pass` | 2026-08-15（Fail→Revert。blit Keep） |
| F1s | 現行スプライトで合成主観（黒縁まだ問題か） | `pass` | 2026-08-16（**A**＝目立たない→F1クローズ） |
| （任意後日） | きれいスプライト資産更新 | — | 必須ではない。差替時は位置・25fps・4ch 短確認。**JP 本線に混ぜない** |
| （本線移管） | 英語版 Realtime | → EN-RT | **RT+LIVE1 クローズ済（2026-08-19）**。番号は `EN-RT0/1/2`＋`EN-LIVE1`。JP リポ現状維持 |
| （本線） | 英語検証／配信 | → EN-DUR / Z | **Z2b Pass（2026-08-22）**。遠隔受信=Banana。EN 短確認は任意。**main マージ済（2026-08-25）** |
| V1 | Live 声 prebuilt 固定（Aoede） | `pass` | 2026-08-26（Pass-with-note。Kore 名は Keep 不可） |
| P1 | EN 本番システムプロンプト差し替え＋テスト | `pass` | 2026-08-27（Pass-with-note。口 barge-in＝既存 talkover） |
| P1b | EN battle システムプロンプト差し替え | `pass` | 2026-09-10（Pass-with-note。device 再クエリ後成立） |
| L1 | 長話口閉じ計測（実装なし） | `pass` | 2026-09-10（Pass-with-note。定番3否定。残り=VC audio_ms=0 seam） |
| L2 | 長話口閉じの表示 clock 最小修正 | `pass` | 2026-09-11（Pass-with-note。seam A 消滅。負の audio_ms で前ターン FG 連続） |
| E1 | イベント動画 catalog 最大10＋管理画面プルダウン | `pass` | 2026-08-27（Pass-with-defer。完了ゲート→E1b） |
| E1b | イベント完了まで Live PCM drop ゲート | `pass` | 2026-08-28（Pass-with-note。override 壁時計1枚/スロット） |
| Q1 | 起動時デバイス名前再クエリ | `pass` | 2026-09-12（Pass-with-note。名前解決＋起動前 bind。Live 主観は Gate にしない） |
| G1 | 管理画面「今すぐ割り込め」PLAYING ゲート | `pass` | 2026-09-12（Pass-with-note。PLAYING 破棄。2回目未達閉鎖は 2026-09-21 覆す→G1hf。`main` FF 済） |
| W1 | 壁時計バトル尺（5/10分） | `fail` | 2026-09-13（主観 Fail。武装のみ。[flag] なし。W1hfへ） |
| W1hf | 壁時計フラグ発火／ターン途中消費 | `pass` | 2026-09-13（Pass-with-note。スレッド期限＋途中消費。5分 Live は Gate 外） |
| L3 | 204044 口・音停止の計測（実装なし） | `pass` | 2026-09-13（Pass-with-note。両方＝t30 onset A → 直後 B） |
| L4 | 204044 B（enqueue / player 停止） | `pass` | 2026-09-13（Pass-with-note。dispatcher 再入 wait 回避＋callback 非 print。A は残） |
| L5 | 204044 A（VC player_local_ms 凍結） | `pass` | 2026-09-14（Pass-with-note。COMMIT スナップを時計にしない。B は L4 のまま） |
| L6 | 211304 B 再発（enqueue / play 停止） | `pass` | 2026-09-14（Pass-with-note。到着順 enqueue を default to_thread から外す。L4 cond.wait 残ではない） |
| L7 | 221248 B 再発（enqueue / play 停止） | `pass` | 2026-09-14（Pass-with-note。enqueue の ACK readline を専用 executor から外す。executor 1本は残す） |
| C1 | ④定型追記（残り1分で既存 control 1回） | `pass` | 2026-09-15（Pass-with-note。W1hf スレッドで duration-60 に既存 control 1回。5分確認=`220333` Pass） |
| OS5 | ⑤相手 BGM を mic に入れない（NVIDIA OS） | `pass` | 2026-09-16（Pass-with-note。コードなし。耳 Pass。Q1 エイリアスは出さない） |
| D2 | Zoom 手順の Z2b / Zoom+NB 分離 docs | `pass` | 2026-09-16（Pass-with-note。`docs/ops_zoom_nb.md` のみ。ops_zoom 非触。Keep All 実施） |
| P1c | EN 通常（en_normal）コラボ prompt 差し替え | `pass` | 2026-09-17（Pass-with-note。prompt のみ。SHA256 一致。30 空。Keep All 実施。10分 Gate にしない） |
| D3 | 壁時計運用メモ（ops_zoom_nb #壁時計） | `pass` | 2026-09-17（Pass-with-note。ops_zoom_nb #壁時計のみ。ops_zoom 非触。Keep All 実施） |
| X1c | Live 既定 blink 5000→3000 | `pass` | 2026-09-18（Pass-with-note。3s 採用。正本=`135020`。M3 5000 defer。Keep All 実施） |
| Z3 | Discord 会話（OS5/Z2b 配線のまま。コードなし） | `pass` | 2026-09-19（Pass-with-note。耳 Pass。正本=`225459`。コードなし。Keep All 実施。docs 新ファイルはこの Phase に入れない） |
| Voizard | 出側 OS（player→Voizard→CABLE Input。コードなし） | `in_progress` | —（2026-09-20 保留。公式サンプル未聴取。Keep しない。Pass/捨ては今決めない。耳待ちを続けるな。子なし） |
| E1c | イベント投入後の Live 切断（API 1007）計測 | `pass` | 2026-09-21（Pass-with-note。実装なし。切断=mute 中 `activity_end` `sent_bytes=0`。Keep All 実施） |
| E1d | mute 中は VAD が activity_start/end を送らない | `pass` | 2026-09-21（Pass-with-note。mute continue を VAD 前へ。Keep All 実施）。2026-09-22 確認4本 4/4 完走。1007 なし |
| G1hf | 「今すぐ割り込め」偽 PLAYING／1回限り | `pass` | 2026-09-22（Pass-with-note。stale PLAYING は投入。本物 PLAYING discard は残す。Keep All 実施）。ゲート確認4本 Pass-with-note（投入後無音は別件） |
| G1m | 割り込み投入→反映の計測（実装なし） | `pass` | 2026-09-23（Pass-with-note。sent 19。主因=システム。ゲート否定。Keep All 実施） |
| L8 | 待機顔固着（BUFFERING＋last FG） | `pass` | 2026-09-23（Pass-with-note。種2の表示選択。種1の秒は残る。Keep All `5878c0e` / `phase-l8-pass`。Fail に戻すな） |
| L8種1 | 種1の歩行先に閉口 FG があるか | `pass` | 2026-09-23（Pass-with-note。Hold。閉口一致 1123/4143。コードなし。L8 は pass のまま） |
| 割り込み実装 | G1m のシステム主因（PLAYING に乗らない） | `pass` | 2026-09-24（Pass-with-note。Hold。復帰条件は 0。供給の空きは一箇所に寄らない。コードなし。`phase-int-pass` は Pass に数えない） |
| 種1既存絵 | 種1の19秒。既存 BGV／閉口 FG が使えるか | `pass` | 2026-09-24（Pass-with-note。Hold。BGV 1枚は使えない。閉口 FG 0/1582。コードなし。19秒は残る） |

### Bライン申し送り（2026-08-25・main マージ済）

- 運用 Keep: 方式 A／pose=BGV 絶対 index／B3hf2 sync／方式C（境スナップ）／IDLE_BG_ADVANCE／`[B6_DELTA]`（tag `phase-b7-pass` = `813c641`。main FF 済）
- **今の本線 = 種1の idle silent 再開。** 種1既存絵は Pass-with-note（Hold。コードなし。`a01fbd5` / `phase-l8t1b-pass`）。割り込み実装は Pass-with-note（Hold。コードなし。`9ad1157` / `phase-intb-pass`）。`phase-int-pass` は Pass に数えない。evt_voice と Voizard は開かない。再バッファ目標 240ms は変えない。種1は放置確定にしない。L8 は pass のまま（Fail に戻すな）。種2 Keep は維持（`5878c0e` / `phase-l8-pass`。記録=`c15dfa7`。剥がすな）。L8種1 Keep は維持（`1050b6b` / `phase-l8t1-pass`。記録=`b1e30eb`。剥がすな）。G1m 計測 Keep は維持（`2f7b321` / `phase-g1m-pass`。sent 19。主因=システム。ゲート否定。コードなし）。1123/4143 は改善量ではない。種1の19秒級は現ビルドに残る。既存絵（BGV 素顔・閉口 FG 焼き）は閉じた。今開かない: 歩行 BG への pose 向け直し、PCM 無し描画、evt_voice、Voizard、G1hf ゲートの改変。E1d=`f08305b` / G1hf=`2623a38`。二重 Keep するな。tag し直すな。作業点=`feature/battle-wall-clock`。着手記録=`b4e25f8`（祖先。戻すな）。誤クローズの記録=`2bb707a` と `912315d`（Pass に数えない）。新ブランチ禁止。main FF しない（W1hf/L3–L8/C1/OS5/D2/P1c/D3/X1c/Z3/E1c/E1d/G1hf/G1m と D1 は載せない。L8 / L8種1 / 割り込み実装 / 種1既存絵も今は載せない）。ops_zoom 非触。docs 新ファイルこの Phase に入れない。Discord 5分を新しい Gate にするな。主観テストは依頼しない。
- rage 固定割り込み文 Keep: `configs/prompts_en_rage` の固定5文から1つを選んで送る。210634 が使った rage の prompt_dir の初手・後続文（`resolve_idle_client_text` と opening）と、転写ログの表示エンコードも含む。`_idle_silent_pcm_loop` ではない。rage 全体の品質は Pass にしない。再生開始は含まない。ログ=`sess_discord_5min_en_subj_20261014_210634`。turn 24 は `activity_end` reason=`cut_in` から `first_audio` まで 1751ms（Is that the best you can do? Entertain me.）。turn 41 は 1498ms（You're gonna have to try a lot harder than that.）。turn 19 と turn 37 は同じ時計の起点が無く Fail にしない。本線は種1の idle silent 再開のまま。種1は閉じない。L8 は pass。種2 Keep（`5878c0e` / `phase-l8-pass`）は剥がさない。tag `rage-interrupt-fixedline-keep`。main FF しない
- **残件（今実装するな。チャット要約で新 SSOT を作るな）:**
  - 順: Z3（Keep 済）→ Voizard（保留。指名まで再開するな）→ E1c（Keep 済）→ E1d（Keep 済＋確認4/4）→ G1hf（Keep 済＋ゲート確認）→ G1m（Keep 済）→ L8（Keep 済。種2）→ L8種1（Keep 済。Hold）→ 割り込み実装（Keep 済。Hold。復帰条件は壊れていない）→ 種1既存絵（Keep 済。Hold。コードなし）→ **種1の idle silent 再開**
  - 割り込み実装: 2 は 0。1 秒以上の供給空きは 7 で一箇所に寄らない。コードなし。240ms は変えていない。ターン境界の数本は種1の穴と同形だが、種1は閉じない
  - 別実施（Phase 化するな。Gate にしない）: Zoom 10分／evt_voice 音つぶれ（今回の主訴ではない。今開くな）
  - 後回し: 強制終了（tail 飛ばし。W1hf の flag+tail とは別。1007 を強制終了 Phase にするな）／last_minute 時刻可変／③連続（切断 vs 維持は未決）／⑥ AEC／D1 マージ／Q1 の NB 名前エイリアス／M3 生成パス blink 5000 揃え／YouTube／TikTok 別 I/O
  - 記録のみ（Phase にするな）: en_normal の until interrupted は `prompts_en` の 20 だけ（P1c §5 と矛盾。今やらない）。「通常会話へ戻す」は主導権中ゲートではない（control＋mic_gate=open。prompt_dir 不変）
  - 残し: ペースダウン新実装はしない。既存「通常会話へ戻す」は control 1回。prompt_dir ホットスワップではない
  - 10分 Live は任意。Gate にしない。今の子に入れない
- Z3 Keep: Discord 会話バス＝OS5/Z2b のまま。出＝CABLE Input、Discord 入力＝CABLE Output、Discord 出力＝VAIO→B1→Broadcast→開発者 `--mic_input_device`。Cam＝Unity Video Capture。この機 Discord で猫映像+口は見えるが AI 声は聞こえないのは正常（AI は Discord 入力。自分のマイクは再生されない）。スマホ側で声+口+会話成立。正本=`sess_z3_en_subj_20260919_225459`。turn3/4 `has_spoken=True`（880ms / 480ms）。turn1/2 idle は Fail にしない。コード差分なし。docs 新ファイルなし。**main 未マージ**
- X1c Keep: Live `_DEFAULT_BLINK_INTERVAL_MS` 5000→3000。`9_1`/`9_2` は 3000 のまま。分岐残。グリッドは `dict.fromkeys` で二重ヒットなし。挿入は X1b の再生 `audio_ms` 3s 格子（誰の発話かは見ていない。待機・相手ターンでも格子に乗れば入る）。正本=`sess_os5_en_subj_20260918_135020`。`134154` は Fail にしない。M3 生成パス 5000 は defer。**main 未マージ**
- OS5 Keep: 挿入点＝Zoom Speaker→VAIO→Banana B1→NVIDIA Broadcast→開発者 `--mic_input_device`。出＝CABLE Input。Zoom Mic＝CABLE Output。`--audio_route_profile zoom` の入名前は今も `Voicemeeter Out B1`。番号はメモリのみ（165851 の 11/25 は一例。焼くな）。耳正本=`sess_os5_en_subj_20260916_165851`
- C1 Keep: 発火は既存 W1hf `_timer` が同じ `stop_thread.wait` で先に `duration_s-60`（5分なら 240s）へ `[last_minute]`、その後 `[flag]`。書き先は既存 `battle_control_live.txt` に `{"type":"control","text":...}` を1回。interrupt 非触。定型=`last_minute_control.txt`（prompt_dir 横。`if language` なし）。admin は置き場だけ。override 60s 未満は last_minute skip。主証拠は `phase_c1_last_minute_selfcheck.py`（5分 Live ではない）
- L7 Keep: t38 は chunk26 で `enqueue_done`/play 切れ（最後 play `player_local_ms=170785.125`）。chunk27 は `m0_done`+png 済みで dispatcher に入り（`order_wait_ms=0.1`）`enqueue_ms=12027.2` だが `enqueue_done` なし。専用 1本が `_send_audio_chunk` の ACK `readline` 待ちで占有。その後 `m0_done` は chunk_idx=133 まで。**L4 `cond.wait` 残ではない**（catchup 0 / already_m0_done）。default `to_thread` でもない。1本で足りる。修正＝到着順 enqueue の player 送信は stdin write のみ、stdout ACK は pump スレッド。`max_workers=1` 据え置き。主証拠は 221248 同型 ACK HOL（L6 selfcheck / burst 40 ではない）
- L6 Keep: t27 は chunk1 で `enqueue_done`/play 切れ。chunk2 は `m0_done`+png 済みで dispatcher は enqueue に入ったが、default `to_thread` が KNN/M0 で埋まって queued/play せず、その後 `m0_done` は chunk_idx=111 まで継続。**L4 `cond.wait` 残ではない**（catchup 0、`already_m0_done` 経路）。修正＝到着順 dispatcher の player enqueue を default `to_thread` 共有から外し、専用 executor 1本。主証拠は 211304 同型 HOL（burst 40 ではない）
- L5 Keep: t30 `COMMIT_ON_FIRST_ENQUEUE` adopt 後、VC が last-good／state_file の COMMIT スナップを時計にし、同時刻の play JSON を捨てて `audio_ms=0` / `shown_fg=fo` に張った。修正＝VC は COMMIT スナップ last-good を時計にしない。player は play 時に生きた `player_local_ms` を state_file へ出す（callback 非触）。L2 式維持。A の 204044 形は **211304 になし**
- L4 Keep: t30 B は chunk11 で `enqueue_done`/`play` 切れ、chunk12+ は `m0_done` 済みだが dispatcher が `cond.wait` 再入で enqueue に入らない。修正＝到着順 dispatcher は `m0_done`+png 済み chunk を M0 catchup wait せず enqueue。player callback は stdout 直 print しない。図A（KNN→M0→enqueue）維持。A は **L5 で閉鎖**。211304 の B 再発は **L6**（default `to_thread` HOL。`cond.wait` 残ではない）
- L3 Keep: 204044 t30 は **両方**。onset は **A**（player JSON は +3s 進むが VC `audio_ms=0` / `shown_fg=fo=3318`。VC `player_local_ms` が COMMIT 99670.5 で凍結。前半に負の `audio_ms` あり＝L2 の 0クランプ再発ではない）。直後 chunk11 以降は **B**（`enqueue_done` と play 応答が止まり、PLAYING のまま +213s）。定番3否定。141259 と別指紋。次に測る1項目（未着手）: t30 chunk12+ の `m0_done` 後に player play／state_file が1回でも更新されたか
- W1hf Keep: 期限はスレッド。`[flag]` は同一ループ `wait_for` に依存しない。途中消費は `turn_begin` / `first_audio_wait` / mic abort。drain は既存 tail 待ちのみ。鳴っている途中切り禁止。同期ハング中の抜けはループ復帰後（L1 は対象外）
- W1 Keep: 第三者 UI は 5/10 分だけ。短尺 `--battle_wall_clock_override_s` は開発者のみ。`in/battle_wall_clock_live.txt` は運用ファイル（git に入れるな）
- E1c Keep: Discord 5分4本。切断=`135913`/`213146`。完走=`171212`/`211525`。最有力＝mute 中に既存 VAD が `activity_start`/`activity_end` を送り PCM は `mic_gate=mute` で送らない → `sent_bytes=0` の空ターン → 次ターン mute のまま 1007。否定＝Live enqueue 漏れ／interrupt sent／cp932／play_wav／二重同時／`evt_001` 単体。強制終了 Phase にしない。Discord 5分は Gate にしない。Keep All 済（`098324b` / `phase-e1c-pass`）。**main 未マージ**
- E1d Keep: mute 中は `_send_mic_once` が VAD より先に mute `continue`。`activity_start` は mute 全程で出ない。既存 `_emit_activity_end` は `activity_started` 必須のまま（新設なし）。unmute 後は方式2 VAD。Keep All 済（`f08305b` / `phase-e1d-pass`）。**確認4本（2026-09-22）:** `204831`/`210404`/`230358`/`231910`（`204625` は数えない）。修正前 2/4 → 今回 4/4 完走。イベント後 1007 なし。Discord 5分は Gate ではない。**main 未マージ**
- G1hf Keep: 「今すぐ割り込め」ゲートのみ。確定 PLAYING（新鮮＋`pending_ms`>0 または無し＋開き口／mouth 無し）は discard。stale（mtime>2s / 明示 `pending_ms`≤0 / 最新 mouth 末尾 `mouth_id=0` かつ `vad_active=0`）は `PLAYING_STALE` で投入。同一セッション2回目以降も書く。`write_interrupt` 本体非触。主導権非ゲート。Keep All 済（`2623a38` / `phase-g1hf-pass`）。**ゲート確認4本（2026-09-22）:** 自分ターン discard／相手ターン投入。Keep を剥がすな。再実装するな。投入後無音は **G1m**（ゲートの外）。**main 未マージ**
- G1m Keep: 既存4本 sent 19（`204625` は数えない）。file→sent 32–196ms。Live PCM 18／なし 1。PLAYING 到達 16／非到達 3。速い 3（play 1.6–3.0s）／遅い 13（play 4.3–38.6s。Live は大半 0.55–3.9s）／無音 3（全部 `231910`）。疑い順＝**システム主**（sent 後 Live PCM は来るが BUFFERING 継続、または `clear_queue:talkover_cut_in`／`event_runtime` 再 clear のあと再生が乗らない）。Live 次（明確遅延は #5 の 12.3s のみ。無しは #6 の窓 1.9s）。ゲート／送信は否定。即時 `turn_first_audio_detected` は残骸（時計は近傍 `resp_timing first_audio`）。コードなし。Keep All 済（`2f7b321` / `phase-g1m-pass`）。**main 未マージ**
- G1 Keep: 「今すぐ割り込め」だけ。`playback_state` が PLAYING 確定なら `write_interrupt` しない（ファイル未更新＋破棄表示）。IDLE / BUFFERING / REBUFFERING / UNKNOWN / 無し・読めないは投入。主導権／Zoom主導権／talkover 非対象。`write_interrupt` 本体未改変。`main` FF 済（`1dd3c3e` / `phase-g1-pass`）
- G1 持ち越し「2回目クリック未達」の **閉鎖は 2026-09-21 ユーザー訂正で覆す**。G1hf Keep All 済（`2623a38` / `phase-g1hf-pass`）。残す＝この機の猫が本当に PLAYING の discard。直した＝stale PLAYING（mtime>2s / `pending_ms`≤0 / 閉じ口 mouth 末尾）は投入。同一セッション2回目以降も書く。二重 Live 未実施。**main 未マージ**
- Q1 Keep: 第三者経路は `--audio_route_profile`（`zoom` / `local_usb`）のみ。起動のたびに MME 名前解決。番号はメモリのみ。0件/曖昧/B1無しは起動拒否。CLI `--audio_device` / `--mic_input_device` は開発者上書き。admin は読み取り専用。ops_zoom の番号スナップショットは再発行しない。`main` FF 済（`99b4011` / `phase-q1-pass`）
- L2 Keep: VC `audio_ms = player_local_ms − base_ms`（0 クランプしない）。負の `audio_ms` は offset より前の既存 FG に連続マップ。全体オフセットでも catch-up 先出しでもない。`run_virtualcam_persistent.py` のみ runtime。`main` FF 済（`523f7f6` / `phase-l2-pass`）
- L1 Keep: 長話口閉じ指紋は **A**（PLAYING＋pending 秒単位。VC だけ `audio_ms=0` / `shown_fg=frame_offset`）。再発は長ターン開始 seam（主観の「同ターン再発」は idle 連続）。定番3（wait_mouth / order_wait HOL / M0 N）は長話主因ではない。141259 のバースト HOL・中盤 REB は長話と別指紋。`phase-l1-pass` = `a222313`
- E1b Keep: override 中 Live PCM は dispatcher `_enqueue_one` で drop（Hold しない。play_wav 非経由）。override 映像は壁時計1枚/スロット（cam catch-up 禁止）。`_open_later` duration 維持
- E1 Keep: catalog プルダウン（最大10・既存2件・決め打ちボタンなし）。イベント中 sequential_from_0（B3/B7 不使用）。open 直後 frame0 seek。復帰は古い pose lock を捨てる。SSOT=M1 `in/event_catalog.json`（M3.5 `in/` スキャンしない）
- 運用メモ: 追加イベントは 25fps・尺を duration/音に合わせる。60fps 長尺はスロー/途中 restore の可能性（別 Phase）
- P1 Keep: `--prompt_dir` 2系統（`prompts_en`＝20あり30空 / `prompts_en_battle`＝20空・30=trash_talk）。interrupt/leadership は今の prompt_dir 横。JP fallback。口 barge-in＝既存 talkover `clear_queue`（mute は切らない）。二重 InputStream は監視。`main` FF 済（`f117d51` / `phase-p1-pass`）
- P1b Keep: battle `00` 許可 emo は `1_1` / `1_2` / `2_1` / `2_2` / `3_1` / `9_1` のみ。`2_0` surprise 禁止。YAML は今フェーズ未変更。`main` FF 済（`34458fb` / `phase-p1b-pass`）
- V1 Keep: 本番声 = `speech_config` prebuilt **Aoede**（両分岐）。camelCase wire（`t_live_speech_config`）。`--voice_name` CLI なし。JP/EN 同一接続。Kore 名は Keep しない。`main` FF 済（`b4f7d5c` / `phase-v1-pass`）
- ②（BGV顔Y vs M0顔Y）は B7 Pass で閉じた。B8／第二手法は出さない
- 定常 PLAYING・高速上下: Δ 中央0 最大1。EN PLAYING 最大275は消えた
- defer: 起動 BUFFERING の idle境最大（115/116）／EN ターン境最大131（turn_local→absolute 窓）。主観の顔Yは JP/EN とも解消
- 開かない: 貼り位置／口−音／pose 先送り／IDLE 廃止／`audio_ms` オフセット／pose.json／Colab／多BGV
- JP+EN。代表 BGV 1本。常時「表示枚目=pose枚目」
- **VirtualCam 内 BGV（猫の体・合成用動画）≠ OBS「背景」**。OBS 制御は VirtualCam BGV を切替対象にしない

### 次本線希望順（②以降は出さない）

| # | 内容 | 状態 |
| --- | --- | --- |
| 0 | 本マージ（B7 ベース） | **済**（2026-08-25。`phase-b7-pass` / `813c641` を `main` FF。本 PROGRESS 追記も FF） |
| 1 | Live 声の女性一本化（LiveConnectConfig の speech_config／女性 prebuilt。prompt だけではない） | **V1 Pass-with-note**（2026-08-26）。Keep=**Aoede**＋camelCase wire。`main` FF 済（`b4f7d5c` / `phase-v1-pass`） |
| 2 | EN 本番システムプロンプト差し替え＋テスト（prompt_dir。20/30 役割維持。割り込み／主導権定型の英語化） | **P1 Pass-with-note**（2026-08-27）。`main` FF 済（`f117d51` / `phase-p1-pass`） |
| 3 | イベント動画 catalog 最大10＋管理画面プルダウン | **E1 Pass-with-defer**＋**E1b Pass-with-note**。`main` FF 済（2026-08-28。`e37893a` / `phase-e1b-pass`） |
| 4 | 第三者向け「主要コマンド＋事前準備」docs（PROGRESS・ops_zoom・合格コマンドから抜く。チャット全文の要約にしない。ops_zoom は再発行しない） | **D1 Pass**（2026-08-28）。`docs/ops_third_party.md` / tag `phase-d1-pass`。ブランチ `feature/ops-third-party`。**main 未マージ** |
| P1b | EN battle システムプロンプト差し替え（trash_talk 分割。コードなし） | **Pass-with-note**（2026-09-10）。`main` FF 済（`34458fb` / `phase-p1b-pass`） |
| L1 | 長話口閉じ計測（実装なし） | **Pass-with-note**（2026-09-10）。`main` FF 済（`a222313` / `phase-l1-pass`） |
| L2 | 長話口閉じの表示 clock 最小修正 | **Pass-with-note**（2026-09-11）。`main` FF 済（`523f7f6` / `phase-l2-pass`） |
| Q1 | 起動時デバイス名前再クエリ（番号をファイルに焼かない） | **Pass-with-note**（2026-09-12）。`main` FF 済（`f8b76a1`→`99b4011` / `phase-q1-pass`）。D1 は入れていない |
| G1 | 管理画面「今すぐ割り込め」PLAYING ゲート（口 talkover は触らない） | **Pass-with-note**（2026-09-12）。`main` FF 済（`03915ea`→`1dd3c3e` / `phase-g1-pass`）。2回目未達の閉鎖は 2026-09-21 覆す → **G1hf Keep 済**。D1 は入れていない |
| W1 | 壁時計バトル尺（第三者は 5/10分だけ） | **Fail**（2026-09-13）。`sess_en_live1_subj_20260913_204044`。武装のみ。[flag] なし。Keep All しない |
| W1hf | 壁時計フラグ発火／ターン途中消費 | **Pass-with-note**（2026-09-13）。`feature/battle-wall-clock` `07ed9fd` / `phase-w1hf-pass`。Keep All 済。**main 未マージ** |
| L3 | 204044 口・音停止の計測（実装なし） | **Pass-with-note**（2026-09-13）。両方＝t30 onset A → 直後 B。コード差分なし。main 未マージ |
| L4 | 204044 B（enqueue / player 停止） | **Pass-with-note**（2026-09-13）。同一ブランチ。Keep All 済（`88ad91e` / `phase-l4-pass`）。A は L5 で閉鎖。**main 未マージ** |
| L5 | 204044 A（VC player_local_ms 凍結） | **Pass-with-note**（2026-09-14）。同一ブランチ。Keep All 済（`919cfc8` / `phase-l5-pass`）。A の 204044 形は 211304 になし。**main 未マージ** |
| L6 | 211304 B 再発（enqueue / play 停止） | **Pass-with-note**（2026-09-14）。同一ブランチ。Keep All 済（`c4fc08f` / `phase-l6-pass`）。L4 Keep 残。A / L5 / VC 非触。5分 `221248` は B 再発で Fail → **L7**。**main 未マージ** |
| L7 | 221248 B 再発（enqueue / play 停止） | **Pass-with-note**（2026-09-14）。同一ブランチ。Keep All 済（`dcbb565` / `phase-l7-pass`）。L6 executor 1本は残す。5分 `135255` Pass（A/B なし・自動終了）。**main 未マージ** |
| C1 | ④定型追記（残り1分で既存 control 1回） | **Pass-with-note**（2026-09-15）。同一ブランチ。Keep All 済（`abe18f8` / `phase-c1-pass`）。5分確認=`220333` Pass。③/D1 マージ/10分 Gate は出さない。**main 未マージ** |
| OS5 | ⑤相手 BGM を mic に入れない（NVIDIA OS） | **Pass-with-note**（2026-09-16）。コードなし。耳 Pass。挿入点＝B1 の後→NVIDIA→開発者 `--mic_input_device`。Q1 エイリアス／⑥／ops_zoom 再発行は出さない。**main 未マージ** |
| D2 | Zoom 手順の Z2b / Zoom+NB 分離 docs | **Pass-with-note**（2026-09-16）。同一ブランチ。`docs/ops_zoom_nb.md` のみ。ops_zoom 非触。Keep All 済（`6f2acae` / `phase-d2-pass`）。**main 未マージ** |
| P1c | EN 通常（en_normal）コラボ prompt 差し替え | **Pass-with-note**（2026-09-17）。同一ブランチ。`_collab_source.md` SHA256 一致。10=§5以外 / 20=§5のみ / 30空 / 00現行。Keep All 済（`2e93fa6` / `phase-p1c-pass`）。10分 Gate にしない。**main 未マージ** |
| D3 | 壁時計運用メモ（ops_zoom_nb #壁時計のみ） | **Pass-with-note**（2026-09-17）。同一ブランチ。`docs/ops_zoom_nb.md` #壁時計のみ。ops_zoom 非触。コードなし。Keep All 済（`1a99061` / `phase-d3-pass`）。**main 未マージ** |
| X1c | Live 既定 blink 5000→3000 | **Pass-with-note**（2026-09-18）。同一ブランチ。3s 採用。正本=`sess_os5_en_subj_20260918_135020`。`134154` は Fail にしない。M3 生成パス 5000 は defer。Keep All 済（`371bf79` / `phase-x1c-pass`）。**main 未マージ** |
| Z3 | Discord 会話（OS5/Z2b 配線のまま。コードなし） | **Pass-with-note**（2026-09-19）。耳正本=`sess_z3_en_subj_20260919_225459`。スマホ側で AI 声＋口＋会話成立。この機 Discord の AI 無音は正常。コードなし。docs 新ファイルなし。Keep All 済（`e23d19e` / `phase-z3-pass`）。**main 未マージ** |
| Voizard | 出側 OS（player→Voizard→CABLE Input） | **in_progress**（2026-09-19 着手。2026-09-20 保留。公式サンプル未聴取。Keep しない。Pass/捨ては今決めない。耳待ちを続けるな） |
| E1c | イベント投入後の Live 切断（API 1007）計測 | **Pass-with-note**（2026-09-21）。実装なし。切断2=`135913`/`213146`。完走2=`171212`/`211525`。最有力＝mute 中に既存 VAD が空 `activity_end`（`sent_bytes=0`）。Keep All 済（`098324b` / `phase-e1c-pass`。PROGRESS のみ）。**main 未マージ** |
| E1d | mute 中は VAD が activity_start/end を送らない | **Pass-with-note**（2026-09-21）。mute `continue` を VAD 前へ。unmute 後は方式2。`activity_end` 新設なし。Keep All 済（`f08305b` / `phase-e1d-pass`）。**確認 Pass（2026-09-22。4/4 完走。1007 なし。正本=`204831`/`210404`/`230358`/`231910`）**。**main 未マージ** |
| G1hf | 「今すぐ割り込め」偽 PLAYING／1回限り | **Pass-with-note**（2026-09-22）。同一ブランチ。stale PLAYING は投入。本物 PLAYING discard は残す。Keep All 済（`2623a38` / `phase-g1hf-pass`）。**ゲート確認 Pass-with-note（2026-09-22。discard/投入は耳どおり。投入後無音は別件）**。**main 未マージ** |
| G1m | 割り込み投入→反映の計測（実装なし） | **Pass-with-note**（2026-09-23）。sent 19。主因=システム（BUFFERING／再 clear 後に再生が乗らない）。ゲート否定。Keep All 済（`2f7b321` / `phase-g1m-pass`。PROGRESS のみ）。**main 未マージ** |
| L8 | 待機顔固着（BUFFERING＋last FG） | **Pass-with-note**（2026-09-23）。種2が件数で支配（51本/160s。種1は25本/164s）。非 PLAYING かつ seq BG のとき、凍結 index より新しい absolute pose の FG があればそれを表示。音声時計は動かさない。種1の代表は pose 一致が無く表示は変わらない。Keep All 済（`5878c0e` / `phase-l8-pass`。記録=`c15dfa7`）。**Fail に戻すな。main 未マージ** |
| L8種1 | 種1の歩行先に閉口 FG があるか | **Pass-with-note**（2026-09-23）。Hold。閉口かつ pose 一致は 1123/4143。過半を覆う区間は 25本中 4本で短い。代表 `210404` turn 8 は 53/477。表示も閉口 FG の追加もなし。指紋は idle silent の STOP と、歩行中に `m0_chunk_done` / `B6_POSE_BAKE` が無いところで止まる。Keep All 済（`1050b6b` / `phase-l8t1-pass`。PROGRESS のみ）。L8 は pass のまま。**main 未マージ** |
| 割り込み実装 | G1m のシステム主因（PLAYING に乗らない） | **Pass-with-note**（2026-09-24）。Hold。コードなし。復帰条件（pending≥240ms なのに REBUFFERING）は 0。供給が 1 秒以上空くのは 7。一箇所に寄らない。240ms は未変更。種1は未触・放置確定にしない。`phase-int-pass` は Pass に数えない。Keep All 済（`9ad1157` / `phase-intb-pass`。PROGRESS のみ）。**main 未マージ** |
| 種1既存絵 | 種1の19秒。既存 BGV／閉口 FG が使えるか | **Pass-with-note**（2026-09-24）。Hold。コードなし。BGV 1枚（`with1.mp4` f100）は緑幕と landmark で FG 無し顔に使えない。閉口 FG 専用セットは 0/1582。sprites `mouth_close` 33 bin は角度 atlas で pose と 1:1 ではない。19秒は残る。放置確定にしない。Keep All 済（`a01fbd5` / `phase-l8t1b-pass`。PROGRESS のみ）。**main 未マージ** |

出さない: 二重 Live 自己対戦。B8／貼り／口−音／Colab／N↑／ジッタ延長／session_loop ミックス／DSP／Speex。D1 の main マージ。ops_zoom 全文再発行。口 talkover ゲート。主導権 mute+interrupt を Zoom/Discord で使うこと。③連続。⑥ AEC。E1d に G1 を混ぜること。G1hf に E1d を混ぜること。G1m に E1d/G1hf を混ぜること。L8 に G1m の割り込み遅延修正を混ぜること。L8 で IDLE_BG_ADVANCE を止めること。L8 で REBUFFERING を短くすること。CATCHUP 1本のために sync を変えること。G1hf 再実装。虐殺短文化。番号永久決め打ち。Q1 に voizard/discord プロファイル。YouTube／TikTok 別 I/O。OBS Discord ソース。20 改稿。M3 blink 5000 揃え。10分 Gate。main FF。コードで Voizard を救うこと。主導権改変で 1007 を触ること。session_loop sleep / M0停止ゲートで 1007 を隠すこと。activity_end 新設。Live 切断を足すこと。上下動の少ない BGV を固着の代用にすること。B 再開。

### OBS 音声ルーティング（親定義・子へ固定）

**AI 音声**は現行 player→PC 再生デバイスのまま OBS が音声ソースとして拾う。**BGM**は OBS メディアソースのみを WebSocket で切替し、AI PCM／VirtualCam／M0 に混ぜない。

### Zoom 運用（Z1 出＋Z2b 入・2026-08-22）

この機は **AI/OBS 専用**。人間は Zoom/SNS にこの機から参加しない。USB mic はローカル検証のみ（`mic=1` だけなら Banana 不要）。本番会話入力は遠隔の相手声。当面 Zoom。本線は YouTube / TikTok（音声ゲストなら同じ「受信再生 → 仮想 mic → `--mic_input_device`」）。コメント／text interrupt のみなら音声受信バスは本番必須ではない。

**毎回:** 先に **Voicemeeter Banana** を起動して開いたまま（`voicemeeterpro.exe`。Standard は使わない）。Zoom の Mic/Speaker を確認。主導権 mute+interrupt は Zoom では使わない。

**Banana:** 中央 VIRTUAL INPUTS 左（`Voicemeeter VAIO` / Voicemeeter Input）だけ **B1 点灯**。B2/A2/A3 オフ。CABLE を Hardware In に足さない。A1=ヘッドホンは遠隔モニター任意。USB mic を B1 に足してよいが Gate には使わない。

**Zoom:** Microphone = **CABLE Output**。Speaker = **Voicemeeter Input (VAIO)**。禁止: CABLE Input / システムと同じ / VAIO3 / AUX / In 1–5。カメラ = **Unity Video Capture**（`[virtualcam_persistent][OK]` のあと）。

**M1:** `--audio_device` / `--mic_input_device` は **再クエリ**（決め打ち禁止）。この機の導入後スナップショット: CABLE Input **23** / Voicemeeter Out B1 **9** / CABLE Output **8**（mic 禁止）/ VAIO **19**。旧 CABLE Input=6 は Banana 後に `Voicemeeter Out A4` へずれた。CABLE Output を mic にしない。

**やらない:** session_loop ミックス、ジッタ延長、B/O 再開、`prompts_en_dur`、部屋スピーカー拾い。

遅延は継続観察（Gate にしない）。

第三者向け抜き出し（SSOT は本節）: `docs/ops_zoom_third_party.md`

### ⑤ OS（NVIDIA・コードなし・2026-09-16 Pass-with-note）

ユーザー番号「④相手音声抽出」＝この⑤。PROGRESS ④は C1（済み）。混ぜるな。⑥（Speex／逆位相／「AECしてから NVIDIA」）は出さない。当面 Zoom。ops_zoom は再発行しない。

**挿入点（Z2b の上にロック）:**

```text
[出・触るな]  M1 --audio_device → CABLE Input → Zoom Mic=CABLE Output
[入・Z2b維持] Zoom Speaker → VAIO → Banana VAIO strip B1 のみ（CABLE を Hardware In に足すな）
[入・⑤]      Voicemeeter Out B1 → NVIDIA Broadcast → M1 --mic_input_device（開発者上書き）
```

- Banana=`voicemeeterpro.exe`。Zoom Speaker=VAIO / Cam=Unity Video Capture。主導権 mute+interrupt は Zoom では使わない
- `--audio_route_profile zoom` は変えていない。第三者経路の Zoom 入名前は今も `Voicemeeter Out B1`
- この回の M1 入は開発者 `--mic_input_device`＝`マイク (NVIDIA Broadcast)`。出＝CABLE Input。番号は再クエリのみ（この回 11 / 25。ファイルに焼くな）
- Q1 名前エイリアスは **今出さない**（指名待ち。番号は焼くな）

**短聴取（2026-09-16）:**
- 正本=`sess_os5_en_subj_20260916_165851`（`165529` も同配線）。`--audio_route_profile zoom` 未使用
- 耳 **Pass**。遠隔声: `has_spoken=True` かつ `input_audio_ms>0`（例 turn2=760 / turn3=2400）。BGM だけ: turn4 `has_spoken=False` `input_audio_ms=0` `end_reason=no_speech`（25s）。主観＝相手の声→AI返信あり、BGMだけ→AI音声なし
- Z2b 非破壊。mic≠CABLE Output。出＝CABLE Input
- Fail にしない: `--turns 4` で止まらず Ctrl+C（両本とも turn14 手前で切断。`[OK]` / `[flag]` なし）。原因＝`in/battle_wall_clock_live.txt` が `minutes=5` のまま `source=file_min duration_s=300` で武装。強制終了 Phase にしない
- I1 idle（`idle_fired=True` / `input_audio_ms=0`）は BGM-as-speech ではない。⑤ Fail にしない

### Phase D2: Zoom 手順の Z2b / Zoom+NB 分離 docs

**目的:** `docs/ops_zoom_nb.md` を新設し、Z2b のみ と Zoom+NB を最初からコマンドまで分ける。`docs/ops_zoom_third_party.md` は触るな。コードなし。

**作業ブランチ:** `feature/battle-wall-clock` のまま。新ブランチ禁止。D1（`feature/ops-third-party`）は載せるな。main FF するな。

**確定事実（覆すな）:**
- ⑤ OS は閉じた。Pass-with-note。耳=`165851`。コードなし。Q1 エイリアスは出していない
- NB 挿入点 Keep: Zoom Speaker→VAIO→Banana B1→Broadcast→開発者 `--mic_input_device`。出＝CABLE Input。Zoom Mic＝CABLE Output / Speaker＝VAIO
- `--audio_route_profile zoom` の入名前は今も `Voicemeeter Out B1`
- 番号スナップショットは「この機の一例」。11/25 を SSOT にしない。ファイルに焼くな
- 再クエリは毎回ではない。入れ直し・再起動・USB・Banana/Broadcast 起動順変更時
- `in/battle_wall_clock_live.txt` が残ると `--turns` は無効、と1行。強制終了は書くな
- D1 ≠ D2。D1 は `docs/ops_third_party.md`（main 未マージのまま）

**スコープ（子）:**
1. 新ファイル `docs/ops_zoom_nb.md` のみ
2. 最初から **Z2b のみ** と **Zoom+NB** を分ける（配線→起動順→Zoom 設定→再クエリ→コマンド）
3. 品質凍結フラグは既存（方式2・図A・N=2・`--no-fast_inmemory`・jitter 300/240・silence 350）
4. JP コマンド＋ EN 差分（ops_zoom の EN 節と同型。`if language` 禁止）

**スコープ外（D2 禁止）:**
- `docs/ops_zoom_third_party.md` の編集・再発行
- Python / session_loop / Q1 エイリアス / Voizard PCM / ⑥ AEC
- 強制終了の手順化、③連続、D1 マージ、10分 Gate、main FF
- connect の SYSTEM 差し替え、text trigger 復活、session_loop ミックス
- 虐殺短文化、番号永久決め打ち、`--audio_route_profile zoom` の名前変更
- `docs/PROGRESS.md` 編集。commit / tag / Keep All（親がやる）
- `in/*.txt`・logs を git に入れるな

**Pass 基準:**
- [x] 新ファイルのみ。ops_zoom 差分なし
- [x] Z2b のみ と Zoom+NB が最初からコマンドまで分離
- [x] 挿入点 Keep。zoom 入名前は B1 のまま
- [x] 再クエリ「いつ取り直すか」あり。毎回必須と書かない
- [x] 番号は一例と明記。11/25 を SSOT にしない
- [x] 壁時計ファイルが残ると `--turns` 無効、の1行。強制終了は書かない
- [x] 親向けサマリーのみ

**親判定（2026-09-16）:**
- **Pass-with-note。** `docs/ops_zoom_nb.md` のみ。ops_zoom / D1 / コード 非触
- Fail にしない: 品質凍結の散文が NB 節のみ（Z2b コマンドにも jitter/N=2/`--no-fast_inmemory`/silence 350 はある）。NB コマンドの `$cableIn`/`$micIn` が空（焼き込み禁止どおり）
- 出さない: Q1 エイリアス、⑥、強制終了、③、en_normal、Voizard、D1 マージ、ops_zoom 再発行、main FF
- Keep All（commit / tag `phase-d2-pass`）は **親が実施済**（`6f2acae`）。子はしない。`in/*.txt`・logs・prompts 運用差分は入れない。**main 未マージ**
- 次本線=なし。指名待ち（次候補＝en_normal。添付パスはユーザーが指名） → **D3**（2026-09-17 着手。壁時計運用メモ）

### Phase D3: 壁時計運用メモ（ops_zoom_nb #壁時計）

**目的:** `docs/ops_zoom_nb.md` の「# 壁時計」だけを厚くする。既存事実の運用メモ。新仕様にしない。`docs/ops_zoom_third_party.md` は触るな。コードなし。

**作業ブランチ:** `feature/battle-wall-clock` のまま。新ブランチ禁止。D1 は載せるな。main FF するな。

**確定事実（覆すな。要約して新仕様にするな）:**
- `in/battle_wall_clock_live.txt` が残ると `--turns` は無効（今は `minutes=5` で武装しうる）
- 4ターンで切るなら起動前にそのファイルを空にするか消す。git に入れるな
- 5/10 は管理画面「バトル尺を反映」または `--battle_wall_clock_min` 5|10。管理画面はマストではない
- 優先: override 秒 > CLI 5|10 > ファイル > オフ
- `--battle_wall_clock_override_s` は開発者のみ。第三者 UI に出すな。3分は出さない
- 壁時計と `prompt_dir`（en_normal / en_battle）と Zoom/NB 配線は別軸
- W1 Keep: 第三者 UI は 5/10 分だけ。短尺 override は開発者のみ。運用ファイルは git に入れない
- D2 Keep: 壁時計ファイルが残ると `--turns` 無効、の1行は既にある。厚くするだけ。Z2b / Zoom+NB 本文は触るな

**スコープ（子）:**
1. `docs/ops_zoom_nb.md` の「# 壁時計」だけを厚くする
2. 上の事実を運用メモとして書く（新フラグ・新優先順位を発明するな）
3. 親向けサマリーのみ

**スコープ外（D3 禁止）:**
- `docs/ops_zoom_third_party.md` の編集・再発行
- Python / session_loop / Q1 エイリアス / 番号焼き
- 強制終了 Phase、blink（X1c）、Voizard、③、20 改稿
- D1 マージ、10分 Gate、main FF
- `docs/PROGRESS.md` 編集。commit / tag / Keep All（親がやる）
- `in/*.txt`・logs を git に入れるな

**Pass 基準:**
- [x] 「# 壁時計」だけが厚い。Z2b / Zoom+NB 本文に新規仕様を足していない
- [x] ops_zoom 差分なし。コード差分なし
- [x] ファイル残置で `--turns` 無効、4t なら空/削除、5/10 の付け方、優先順位、override は開発者のみ、3分なし、別軸、が書いてある
- [x] 強制終了手順を書いていない
- [x] 親向けサマリーのみ

**子報告要約（2026-09-17）:**
- `docs/ops_zoom_nb.md` 末尾「# 壁時計」のみ（+18/−1）
- ファイル残置で `--turns` 無効（`minutes=5` 武装しうる）／4t なら空または削除（git に入れるな）／5/10 は管理画面または CLI／管理画面マストではない／優先 override>CLI>file>off／override は開発者のみ・3分なし／別軸
- ops_zoom / Python / session_loop / Z2b・Zoom+NB 本文 非触。強制終了手順なし

**親判定（2026-09-17）:**
- **Pass-with-note。** 既存事実の運用メモ。新仕様ではない。ops_zoom / コード 非触
- Fail にしない: 作業ツリーの JP `last_minute_control.txt` / `in/*.txt` 汚れ（D3 対象外。Keep に入れない）
- 出さない: 強制終了、Q1 エイリアス、番号焼き、ops_zoom 再発行、③、20 改稿、main FF
- Keep All（`docs/ops_zoom_nb.md` ＋ PROGRESS。tag `phase-d3-pass`）は **親が実施済**（`1a99061`）。子はしない。`in/*.txt`・logs は入れない。**main 未マージ**
- 次本線=**X1c**（Live 既定 blink 5000→3000）

### Phase X1c: Live 既定 blink 5000→3000

**目的:** Live 既定 blink 間隔を 5000→3000。`9_1`/`9_2` は 3000 のまま。分岐は残す。コード最小。3s vs 5s はユーザー主観（3s 採用）。

**作業ブランチ:** `feature/battle-wall-clock` のまま。新ブランチ禁止。D1 は載せるな。main FF するな。

**確定事実（覆すな）:**
- X1/X1b Keep: `9_1`/`9_2`=3000、それ以外=5000。Live 到達点=`scripts/live_runtime/run_mic_input_obs_realtime_step1.py` の `_insert_live_auto_blinks`
- X1c Keep: 既定 `_DEFAULT_BLINK_INTERVAL_MS` 5000→3000。sleepy `_SLEEPY_BLINK_INTERVAL_MS` 3000 のまま。**値が同じでも分岐を潰すな**
- グリッド二重ヒット禁止（既定と sleepy が同値でも blink を二重に入れるな）。実装=`dict.fromkeys`＋break
- 挿入は X1b の再生 `audio_ms` 3s 格子。誰の発話かは見ていない。待機・相手ターンでも格子に乗れば入る
- 図A / 口形 / N=2 / ジッタ / M0 非触
- M3 生成パス（JP/EN `build_session_expression_timeline_from_chunks.py` の `DEFAULT_BLINK_INTERVAL_MS=5000`）は **今揃えない**（Live Keep と別）
- F1 / B 再開するな
- 5s に戻すな

**スコープ（子）:**
1. Live 既定 `_DEFAULT_BLINK_INTERVAL_MS` を 5000→3000
2. `9_1`/`9_2` 分岐は残す。同値でも潰さない。グリッド二重ヒットなし
3. 親向けサマリーのみ

**スコープ外（X1c 禁止）:**
- M3 生成パスの 5000、F1、B、N↑、ジッタ延長、M0、session_loop 改変
- Voizard、20 改稿、ops_zoom、強制終了、③
- `docs/PROGRESS.md` 編集。commit / tag / Keep All（親がやる）
- `in/*.txt`・logs を git に入れるな

**Pass 基準（コード試験。主観 Gate ではない。Keep はユーザー判定後）:**
- [x] Live 既定 interval=3000。`9_1`/`9_2`=3000。分岐残
- [x] グリッド二重ヒットなし
- [x] 図A / 口形 / N / ジッタ / M0 / M3 生成パス 非触
- [x] 親向けサマリーのみ。M3 5000 は未変更と明記
- [x] ユーザーが「3s 採用」（2026-09-18）

**子報告要約（2026-09-18）:**
- `scripts/live_runtime/run_mic_input_obs_realtime_step1.py` のみ。`_DEFAULT_BLINK_INTERVAL_MS` 5000→3000。`_SLEEPY_BLINK_INTERVAL_MS` 3000 のまま。分岐残。`dict.fromkeys`＋break で二重ヒットなし
- M3 生成パス `DEFAULT_BLINK_INTERVAL_MS=5000` 未変更。図A / 口形 / N / ジッタ / M0 / session_loop 非触
- 正本主観 `sess_os5_en_subj_20260918_135020`（壁時計 off。T1/T2=3000+6000、T3=3000、T4なし。主観で数回確認）。`134154` は主観見えず（ログは `interval_ms=3000` が14回。壁時計 `minutes=5` で `--turns` 無効＋talkover）

**親判定（2026-09-18）:**
- **Pass-with-note。** 3s 採用。5s に戻すな
- 理想とやや違うが、待機中・相手ターン中も再生 `audio_ms` が 3s 格子なら入るのは採用（X1b どおり。誰の発話かは見ていない）
- Fail にしない: `134154`（主観見えず。壁時計残置＋talkover）
- M3 JP/EN の `DEFAULT_BLINK_INTERVAL_MS=5000` は今揃えない（Live Keep と別。この通で M3 子を出すな）
- 出さない: Voizard、20 改稿、③、main FF
- Keep All（`scripts/live_runtime/run_mic_input_obs_realtime_step1.py` ＋ PROGRESS。tag `phase-x1c-pass`）は **親が実施済**（`371bf79`）。子はしない。`in/*.txt`・logs・JP last_minute・M3 リポは入れない。**main 未マージ**
- 次本線=なし。次候補＝Voizard OS（指名待ち。この通で出さない） → **Z3**（2026-09-18 着手。Discord 会話。コードなし。耳待ち。子なし）

### Phase Z3: Discord 会話（コードなし）

**目的:** Zoom と同じ会話バスを Discord で通す。相手の声を M1 が聞き、AI 声＋口を Discord 相手に返す。AI 猫の一人トークを Discord に流す用途ではない。コードなし。子なし。耳 Pass。

**作業ブランチ:** `feature/battle-wall-clock` のまま。新ブランチ禁止。docs 新ファイルはこの Phase に入れない。ops_zoom 非触。

**確定事実（覆すな）:**
- 配線は OS5/Z2b のまま。出は触るな
- 出: M1 `--audio_device` → CABLE Input → Discord 入力 = CABLE Output
- 入: Discord 出力 → VAIO → Banana B1 のみ → Broadcast → 開発者 `--mic_input_device`
- Cam: **Unity Video Capture**（`virtualcam OK` のあと。Z1 Keep。OBS VirtualCam 決め打ちは誤り）
- CABLE を Hardware In に足すな。Speaker を CABLE Input にするな。`--audio_route_profile zoom` は付けるな
- この機から人間は Discord に出ない。主導権 mute+interrupt は Discord でも使わない
- Zoom と Discord を同時に会話バスにしない（両方 Speaker=VAIO だと B1 で混ざる）。Z3 中は Zoom を閉じる
- OBS に Discord ソース／プロファイル／シーンコレクションは作るな
- コマンドは現行 EN Zoom+NB（必須3・english リポ・`prompt_dir=prompts_en`・`--no-fast_inmemory`・N=2）。Zoom アプリの代わりに Discord。番号は再クエリ
- Discord 入力のノイズ抑制 / AGC は切る（CABLE 上の AI 声を削らない）
- 壁時計ファイルが残ると `--turns` 無効（D3）。4ターンなら起動前に空/削除。git に入れるな
- Q1 に discord プロファイルを足すな

**スコープ:** ユーザー耳。親は Discord 設定＋既存 EN コマンドを渡す。子プロンプトなし。コード差分なし。

**スコープ外（Z3 禁止）:**
- Voizard、YouTube、TikTok 別 I/O、⑥ AEC、Q1 discord プロファイル
- ops_zoom 再発行、session_loop / PCM ミックス、OBS Discord ソース、画格変更
- 20 改稿、M3 blink、main FF、docs 新ファイル
- Keep All / commit / tag（親。コードなし。docs 新ファイルは入れない）

**Pass 基準:**
- [x] Discord 相手に AI 声＋口
- [x] 遠隔声で `has_spoken` と返信
- [x] 図A非破壊。コード差分なし
- Fail にしない: Discord タイルの 1:1 レターボックス。短文。この機 Discord で AI 声が聞こえないこと（入力経路のため正常）。turn1/2 idle

**親判定（2026-09-19）:**
- **Pass-with-note。** 耳正本=`sess_z3_en_subj_20260919_225459`。virtualcam=`Unity Video Capture`。壁時計 off。prompt_dir=`prompts_en`。N=2。`--no-fast_inmemory`。方式2
- スマホ側: AI 声＋リップシンク＋双方会話成立
- この機 Discord: 猫表示＋口あり、AI 声なし＝正常（AI は Discord 入力＝CABLE Output。自分のマイクは再生されない）
- ログ: turn3 `has_spoken=True` `input_audio_ms=880`、turn4 `has_spoken=True` `input_audio_ms=480`。turn1/2 idle は Fail にしない
- 出さない: Voizard、YouTube、TikTok、⑥、Q1 discord プロファイル、ops_zoom 再発行、OBS Discord ソース、docs 新ファイル、main FF
- Keep All（PROGRESS のみ。tag `phase-z3-pass`）は **親が実施済**（`e23d19e`）。コードなし。`in/*.txt`・logs は入れない。**main 未マージ**
- 次本線=**Voizard**（2026-09-19 着手。2026-09-20 保留。本線なしに戻す）

### Phase Voizard: 出側 OS（コードなし）

**目的:** M1 player の出だけを Voizard（製品名 **Vozard**）へ挟み、変換後を既存 CABLE に戻す。入（OS5/Z2b/Z3）は触らない。コードなし。子なし。耳 Pass。ダメなら捨て（Keep しない。コードで救うな）。

**作業ブランチ:** `feature/battle-wall-clock` のまま。HEAD=`5c996e9`。新ブランチ禁止。docs 新ファイルはこの Phase に入れない。ops_zoom 非触。手順は親がユーザーへ番号付きで渡す。

**確定事実（覆すな）:**
- Voizard = 出側だけ。player→Voizard→CABLE Input
- 出（今回だけ触る）: M1 `--audio_device` → Voizard が聞く再生デバイス → Voizard 出力 = CABLE Input → Zoom/Discord 入力 = CABLE Output
- 入（触るな）: Zoom/Discord 出力 → VAIO → Banana B1 のみ → Broadcast → 開発者 `--mic_input_device`
- Cam: **Unity Video Capture**（`virtualcam OK` のあと。OBS VirtualCam 決め打ちは誤り）
- NB / Banana / Zoom・Discord Mic を混ぜるな。CABLE を Hardware In に足すな。Windows スピーカーを CABLE Input にするな。`--audio_route_profile zoom` は付けるな
- この機から人間は Zoom/Discord に出ない。主導権 mute+interrupt は Zoom/Discord では使わない
- Zoom と Discord を同時に会話バスにしない
- コマンドは現行 EN Zoom+NB（必須3・english リポ・`prompt_dir=prompts_en`・`--no-fast_inmemory`・N=2）。差し替えは再クエリした `--audio_device` だけ（Voizard が聞く再生デバイス。CABLE Input 直指定から外れる）。`--mic_input_device` は `マイク (NVIDIA Broadcast)` 相当のまま。番号は再クエリ。焼くな
- 壁時計ファイルが残ると `--turns` 無効（D3）。短耳なら起動前に空/削除。git に入れるな
- Q1 に voizard/discord プロファイルを足すな。session_loop ミックスするな

**スコープ:** 親は PROGRESS 定義＋ユーザー手順。子プロンプトなし。コード差分なし。Keep All はしない（今決めない）。

**状態（2026-09-20）:** **保留。** 公式サンプル未聴取。耳待ちを続けるな。本線なしに戻す。`in_progress` のまま置く。Pass / 捨てを今決めない。Keep しない。Discord 5分／Zoom 10分／割り込み／イベントは Voizard なしの Keep 配線で別実施（Gate にしない。この Phase に混ぜるな）。

**スコープ外（Voizard 禁止）:**
- 子、コード、PCM ミックス、⑥ AEC、N↑、ジッタ延長
- ops_zoom 再発行、OBS Discord ソース、YouTube/TikTok、20 改稿、M3 blink、main FF、docs 新ファイル
- 10分 Gate、Discord 5分、割り込み、主導権、イベント投入をこの試験に混ぜること
- Zoom/Discord Mic を Vozard Microphone に変えること（会話バスを崩す）
- Keep All / commit / tag（親。耳のあと。今しない）

**Pass 基準:**
- [ ] 遠隔（Zoom または Discord 相手）に AI 声＋口
- [ ] 入は非破壊（遠隔声で返信）
- [ ] 図A非破壊。コード差分なし
- Fail にしない: 1:1 レターボックス。短文。この機 Zoom/Discord で AI 声が聞こえないこと（入力経路のため正常）
- Gate にしない: Discord 5分、Zoom 10分、割り込み、主導権、イベント投入

**ダメなら捨て:** Keep しない。`--audio_device` を CABLE Input に戻す（この機 2026-09-19 クエリの一例は MME `25`。焼くな）。コードを足して救うな。

### Phase E1c: イベント投入後の Live 切断（API 1007）計測

**目的:** Discord 5分4本のうち、イベント投入後に Live が API 1007 で落ちた2本の指紋を、完走2本と差で確定する。実装しない。強制終了 Phase にしない。

**作業ブランチ:** `feature/battle-wall-clock` のまま。HEAD=`5c996e9`。新ブランチ禁止。docs 新ファイルこの Phase に入れない。ops_zoom 非触。Voizard を本線に戻すな。

**確定事実（覆すな）:**
- Voizard は保留（Keep しない。ダメなら捨てのまま）
- Discord 5分×4（`cli_min=300`。mic=10 / audio=23。EN Zoom+NB 必須3。N=2。`--no-fast_inmemory`）。Gate にしない
- 強制終了2: `sess_discord_5min_en_subj_20260921_135913`（`evt_001` のあと）、`20260921_213146`（`evt_001`→`evt_voice_001` のあと）
- 完走2: `20260921_171212` / `20260921_211525`（`[flag] elapsed_s=300` + `[OK]`）
- 切断指紋は両本とも `[session_loop][receive_loop][EXCEPTION] type=APIError detail=1007 None. Precondition check failed.`／websockets 1007
- Phase11: 主導権は API 1007 教訓でスキップ。1007 を主導権改変で触るな。主導権 mute+interrupt は Zoom/Discord で使うな
- 同一機の二重 Live は出すな。今回4本の開始は重なっていない（1007 を二重同時のせいだけにするな）
- E1b Keep: override 中 Live PCM は dispatcher drop。play_wav（`evt_voice`）は drop 非対象。cam catch-up 禁止。`_open_later` duration 維持。初手は `activity_end` / Live 切断を足すな
- G1 Keep: 「今すぐ割り込め」は PLAYING 確定なら discard（仕様）。2回目未達は閉鎖。G1hf は出すな。口 talkover は G1 で触るな
- 顔上下（B）は出さない。虐殺短文化するな

**スコープ（子）:**
1. 対象ログ4本（`logs/sess_discord_5min_en_subj_20260921_*.log`）
2. evt trigger / mic_gate / clear_queue / play_wav / drop_on|off / mic_gate_open / bg_restore と 1007 の前後だけ指紋化
3. 完走2本との差（イベント中の Live enqueue、interrupt sent、UnicodeEncodeError cp932 は殺因か）を1枚に。疑い順まで
4. 親向けサマリーのみ。実装するな

**スコープ外（E1c 禁止）:**
- 実装、図A改変、session_loop ミックス、PCM 経路の新設、Hold-flush、session_loop sleep、ジッタ延長、N↑、M0停止ゲート、音声先行 enqueue
- 主導権改変、talkover ゲート、G1hf、二重 Live、Voizard、顔上下、10分、YouTube/TikTok
- evt_voice 音つぶれ（完走2本の主観。E1b 回帰の別件。今の子にしない）
- 割り込みの PLAYING discard 切り分け（G1 仕様。今の子にしない）
- `docs/PROGRESS.md` 編集。commit / tag / Keep All（親がやる）
- `in/*.txt`・logs を git に入れるな。docs 新ファイル

**Pass 基準（計測。実装 Gate ではない）:**
- [x] 4本の evt／gate／drop／1007 前後が表になっている
- [x] 完走 vs 切断の差が1枚。疑い順がある
- [x] 実装差分なし。図A非破壊
- Fail にしない: Discord 5分そのものを Gate にすること。evt_voice 音つぶれ。G1 PLAYING discard
- 強制終了 Phase にしない

**子報告要約（2026-09-21）:**
- 切断 `135913`（evt_001 のみ）／`213146`（evt_001 生存、evt_voice で死）。完走 `171212`／`211525`（`[flag] elapsed_s=300` + `[OK]`）
- 開始非重複。1007 は二重 Live のせいだけではない
- 否定: Live enqueue 漏れ、interrupt sent、cp932、play_wav、evt_001 単体、図A / ジッタ / N
- 最有力: mute 中も client VAD が `activity_start`/`activity_end` を送り、PCM は `mic_gate=mute` で送らない → `sent_bytes=0` の空ターン。そのあと mute のまま次ターンで 1007
- E1b Keep（初手に activity_end を足すな）と一致。足りないのではなく、既存 VAD が mute 中に end を撃っている

**親判定（2026-09-21）:**
- **Pass-with-note。** 計測完了。実装なし。コード差分なし
- 強制終了 Phase にしない。session_loop sleep / ジッタ延長 / N↑ / M0停止ゲートで隠すな
- 1007 を主導権改変で触るな。G1hf 出さない
- Fail にしない: Discord 5分 Gate、evt_voice 音つぶれ、G1 PLAYING discard
- 出さない: 実装子（mute 中 VAD の空 end 修正は **E1d**）、Voizard、10分、YouTube/TikTok
- Keep All（PROGRESS のみ。tag `phase-e1c-pass`）は **親が実施済**（`098324b`）。コードなし。`in/*.txt`・logs・`_e1c_fingerprint.py` は入れない。docs 新ファイルなし。**main 未マージ**
- 次本線=**E1d**（mute 中は VAD が activity_start/end を送らない。コード最小。G1 混ぜるな）

### Phase E1d: mute 中は VAD が activity_start/end を送らない

**目的:** mute 中は client VAD が `activity_start` / `activity_end` を Live に送らない（PCM も送っていないので空ターン `sent_bytes=0` を作るな）。unmute 後の通常 VAD は残す。コード最小。

**作業ブランチ:** `feature/battle-wall-clock` のまま。新ブランチ禁止。D1 は載せるな。main FF するな。docs 新ファイルこの Phase に入れない。ops_zoom 非触。Voizard を本線に戻すな。

**確定事実（覆すな）:**
- E1c Keep: 切断2は mute 中に既存 VAD が `activity_end` `sent_bytes=0`。完走2は 1007 なし。Live enqueue 漏れ・interrupt sent・cp932・play_wav・二重同時・`evt_001` 単体は殺因ではない
- E1b Keep: drop は残す。play_wav は drop 非対象。**初手に activity_end / Live 切断を足すな**（足りないのではなく、mute 中に既存 VAD が end している）
- 到達点は既存 VAD／`mic_gate` 経路のみ（`run_mic_input_obs_realtime_session_loop.py` の `_emit_activity_start` / `_emit_activity_end` と mute `continue`）。**Keep:** mute `continue` を VAD より前へ。unmute 後の方式2は残す
- 強制終了 Phase にしない。Discord 5分は Gate にしない。短確認は Gate にしない（ユーザー耳。今の子に Live 5分を入れない）
- 主導権 mute+interrupt は Zoom/Discord で使うな。主導権改変で 1007 を触るな

**スコープ（子）:**
1. mute 中は `activity_start` / `activity_end` を Live に送らない
2. unmute 後の通常 VAD（方式2）は残す
3. 親向けサマリーのみ。Live 5分を Gate にしない

**スコープ外（E1d 禁止）:**
- 図A、E1b drop、play_wav、`_receive_loop` 停止、session_loop sleep、ジッタ、N、M0停止ゲート、音声先行 enqueue、Hold-flush、talkover、G1
- `activity_end` の新設、Live 切断を足すこと
- G1hf、evt_voice 音つぶれ、Voizard、顔上下、10分
- `docs/PROGRESS.md` 編集。commit / tag / Keep All（親がやる）
- `in/*.txt`・logs を git に入れるな

**Pass 基準（コード試験。短確認は Gate ではない。Keep は親）:**
- [x] mute 中に `activity_start` / `activity_end` を送らない（空 `sent_bytes=0` ターンを mute で作らない）
- [x] unmute 後の通常 VAD は残る
- [x] E1b drop / play_wav / 図A / N=2 / ジッタ / M0 / talkover / G1 非触
- [x] `activity_end` 新設なし。Live 切断追加なし
- [x] 親向けサマリーのみ。Live 5分は未実施と明記

**子報告要約（2026-09-21）:**
- 差分1ファイル: `run_mic_input_obs_realtime_session_loop.py`。`_send_mic_once` の mute `continue` を client VAD（`_emit_activity_start` / silence → `activity_end`）より前へ
- mute 全程は VAD に入らず `continue`。start は出ない。既存 `_emit_activity_end` は `activity_started` 必須のままなので mute 全程では end も出ない
- unmute 後は方式2（RMS start → PCM → silence `activity_end`）
- 非触: 図A / E1b drop / play_wav / `_receive_loop` / ジッタ / N / M0 / talkover / G1
- Live 5分は未実施

**親判定（2026-09-21）:**
- **Pass-with-note。** コード最小。到達点どおり mute を VAD 前へ。`activity_end` 新設なし。Live 切断追加なし
- Fail にしない: 当時 Live 5分未実施（Gate ではない）。短確認
- 出さない: G1 混ぜ、図A改変、session_loop sleep、N↑、ジッタ延長、強制終了 Phase
- Keep All（`session_loop`＋PROGRESS。tag `phase-e1d-pass`）は **親が実施済**（`f08305b`）。`in/*.txt`・logs は入れない。docs 新ファイルなし。**main 未マージ**
- 次本線=**G1hf**（本物 PLAYING discard は残す。偽 PLAYING／1回限り。E1d 混ぜるな）

**実機確認（2026-09-22。Keep し直すな。tag し直すな）:**
- **確認 Pass（4/4）。** 正本=`sess_discord_5min_en_subj_20260922_204831` / `210404` / `230358` / `231910`（`204625` は数えない）
- 修正前 2/4 完走 → 今回 4/4 が 5 分完走。イベント後の API 1007 切断なし
- Discord 5分を新しい Gate にするな。強制終了 Phase にするな。receive_loop の cp932 は 1007 ではない（E1c で殺因否定。今やらない）

### Phase G1hf: 「今すぐ割り込め」偽 PLAYING／1回限り

**目的:** この機の猫が本当に PLAYING のときの「今すぐ割り込め」discard は残す。相手ターンなのに PLAYING discard する偽状態と、同一セッションで割り込みが1回しか成功しないことを直す。

**作業ブランチ:** `feature/battle-wall-clock` のまま。新ブランチ禁止。D1 は載せるな。main FF するな。docs 新ファイルこの Phase に入れない。ops_zoom 非触。E1d を混ぜるな。Voizard を本線に戻すな。

**確定事実（覆すな）:**
- G1 Keep: 「今すぐ割り込め」だけ。本物 PLAYING 確定なら discard（仕様。残す）。IDLE / BUFFERING / REBUFFERING / UNKNOWN / 無し・読めないは投入
- ユーザー訂正（2026-09-21）: G1「2回目未達は閉鎖／G1hf 出すな」を覆す
- 直す必須: 間違いなく相手ターン中（割り込み投入できるタイミング）なのに管理画面が PLAYING discard して書けないこと
- 直す必須: 同一セッションで割り込みが1回しか成功しないこと
- 疑い: `playback_state` の偽 PLAYING（stale）
- `write_interrupt` 本体を別経路にしない。到達は `write_interrupt_unless_playing`（`battle_runtime_admin_api.py`）と admin「今すぐ割り込め」
- 二重 Live で再現するな（M1 1本＋人間）。自己対戦禁止
- E1d Keep: mute 中は VAD が activity を送らない。G1hf に E1d を混ぜるな
- 主導権／Zoom主導権／talkover は触るな。虐殺短文化するな
- 強制終了 Phase にしない。Discord 5分／Zoom 10分は Gate にしない

**スコープ（子）:**
1. 「今すぐ割り込め」だけ
2. 偽 PLAYING（stale）で discard しているなら、相手ターンで投入できるようにする
3. 同一セッション2回目以降も投入できるようにする
4. 本物 PLAYING discard は残す
5. 親向けサマリーのみ。二重 Live 自己対戦はするな。Live 5分を Gate にしない

**スコープ外（G1hf 禁止）:**
- E1d、talkover、主導権、`write_interrupt` 本体の別経路化
- 図A、player、M0、session_loop sleep、ジッタ、N、音声先行 enqueue、Hold-flush
- 二重 Live、Voizard、evt_voice 音つぶれ、顔上下、10分
- `docs/PROGRESS.md` 編集。commit / tag / Keep All（親がやる）
- `in/*.txt`・logs を git に入れるな

**Pass 基準（コード試験。二重 Live は Gate ではない。Keep は親）:**
- [x] 本物 PLAYING discard は残る
- [x] 相手ターン中は discard せず投入できる
- [x] 同一セッション2回目以降も投入できる
- [x] talkover / 主導権 / E1d / 図A 非触
- [x] 親向けサマリーのみ。二重 Live 未実施と明記

**子報告要約（2026-09-22）:**
- 差分3: `battle_runtime_admin_api.py`（ゲートのみ。`write_interrupt` 本体は従来経路）／`admin_control_panel.py`（「今すぐ割り込め」だけ。成功ログに state）／`phase_g1_admin_interrupt_gate_selfcheck.py`（既存 G1 + G1hf fixture）
- 本物 PLAYING discard 残：新鮮な `state=PLAYING`（開き口／mouth 無し G1 fixture）はファイル未更新＋`[admin][interrupt_discard]`＋UI 破棄。既存 G1 selfcheck PASS
- stale 定義（いずれも確定 PLAYING ではない → `write_interrupt`。label=`PLAYING_STALE`）: ファイル mtime>2s／`pending_ms` 明示 ≤0／同一セッション最新 `mouth.json` 末尾が `mouth_id=0` かつ `vad_active=0`
- IDLE / BUFFERING / REBUFFERING / UNKNOWN / 無し・読めないは従来投入
- 同一セッション2回目以降: stale／閉じ口 PLAYING でも毎回書く。IDLE 連続2回も毎回（`IDLE_1ST` / `IDLE_2ND`）
- 非触: E1d / talkover / 主導権・Zoom主導権 / 図A / player / session_loop mic
- 二重 Live 未実施。コード試験のみ

**親判定（2026-09-22）:**
- **Pass-with-note。** 本物 PLAYING discard は残す。stale は投入。`write_interrupt` 本体は別経路にしていない。主導権は非ゲート
- Fail にしない: 二重 Live 未実施（Gate ではない）。コード試験のみ
- 出さない: E1d 混ぜ、talkover ゲート、主導権改変、図A、虐殺短文化、Voizard、evt_voice、顔上下
- Keep All（3ファイル＋PROGRESS。tag `phase-g1hf-pass`）は **親が実施済**（`2623a38`）。`in/*.txt`・logs は入れない。docs 新ファイルなし。**main 未マージ**
- 今の本線=なし。次候補＝evt_voice 音つぶれ／顔上下／Voizard（指名待ち。この通で子は出さない。Voizard は保留のまま）

**ゲート実機確認（2026-09-22。Keep し直すな。再実装するな）:**
- **ゲート確認 Pass-with-note。** 4本で自分ターンは discard、相手ターンは投入。Keep を剥がすな
- 残＝ゲートの外。書いたあとに Live がすぐ話さない／無音。4本目 `231910` で複数（声なし複数・声あり1回）。G1hf の未書き込みではない
- 待機中の顔固着 1〜2割は **次チケット L8**（G1m のあと。計測→修正。放置するな。顔上下 B ではない。B 再開するな。上下動の少ない BGV 追加は固着の代用にするな）
- evt_voice 音つぶれは今回の主訴ではない。今開くな。Voizard は保留
- 次本線=**G1m**（割り込み投入→反映の計測。実装なし。ゲート/G1hf を触るな。E1d 混ぜるな）

### Phase G1m: 割り込み投入→反映の計測（実装なし）

**目的:** 「今すぐ割り込め」投入から反映までの時間を、無音も音声ありも含め全件表にする。Live API 待ちか、こちらのシステム（ゲート／送信／talkover 後の再生）かを疑い順まで。実装しない。ゲートは触るな。

**作業ブランチ:** `feature/battle-wall-clock` のまま。新ブランチ禁止。D1 は載せるな。main FF するな。docs 新ファイルこの Phase に入れない。ops_zoom 非触。E1d/G1hf を混ぜるな。Voizard を本線に戻すな。L8 は今出さない。

**確定事実（覆すな）:**
- 正本4本のみ（`204625` は数えない）: `sess_discord_5min_en_subj_20260922_204831` / `210404` / `230358` / `231910`
- E1d 確認 Pass（4/4 完走。1007 なし）。Keep=`f08305b` / `phase-e1d-pass`。二重 Keep するな
- G1hf ゲート確認 Pass-with-note（自分ターン discard／相手ターン投入。write 済み）。Keep=`2623a38` / `phase-g1hf-pass`。ゲートを触るな。再実装するな
- 新規 Discord 5分は Gate にしない。二重 Live するな
- 顔固着は **次チケット L8**（G1m Pass 後。今の子に入れるな。放置するな。B 再開ではない）
- evt_voice 音つぶれは今回の主訴ではない。今開くな。Voizard は保留
- 主導権 mute+interrupt は Zoom/Discord で使うな

**スコープ（子）:**
1. 4本の「今すぐ割り込め」投入を全件（sent 19 前後。無音も音声ありも）
2. 区間: `file_immediate` / `send_begin` / `sent` → `turn_first_audio_detected` → player PLAYING（または無音のまま次 interrupt）
3. 各件: session / turn / sent→first_audio_ms（無ければなし） / その間の player state（BUFFERING 継続か） / 次 sent までの秒
4. まとめ1枚: 速い群／遅い群／無音群。Live（sent 後 first_audio が遅い・無い）か システム（sent 後すぐ first_audio なのに BUFFERING／無音、または clear_queue 後に再生が乗らない）か
5. 親向けサマリーのみ。実装するな

**スコープ外（G1m 禁止）:**
- G1hf ゲート改変、`write_interrupt` 別経路、E1d、図A、talkover 本体の作り直し
- ジッタ延長、N↑、新規 5分 Live、二重 Live、主導権
- Voizard、evt_voice 音つぶれ、顔上下 B、待機顔固着の実装（L8。今の子に入れるな）
- `docs/PROGRESS.md` 編集。commit / tag / Keep All（親がやる）
- `in/*.txt`・logs を git に入れるな。docs 新ファイル

**Pass 基準（計測。実装 Gate ではない。Keep は親）:**
- [x] 全投入が表になっている（無音も音声ありも）
- [x] Live vs システムの疑い順が1枚
- [x] コード差分なし
- Fail にしない: 新規 5分未実施。クリック OS 時刻がログに無いこと（file 以降で足りる）

**子報告要約（2026-09-23）:**
- sent 19（204831=4 / 210404=4 / 230358=2 / 231910=9）。`204625` は数えない。Live PCM 18／なし 1。PLAYING 16／非到達 3
- file→sent 32–196ms。即時 `turn_first_audio_detected`（5–244ms、14/19）は残骸。時計は近傍 `resp_timing first_audio`
- 速い 3: live 1.1–1.4s、PLAYING 1.6 / 1.9 / 3.0s。遅い 13: Live 大半 0.55–3.9s、PLAYING 4.3–38.6s（Live 自体が遅いのは 231910#5 の 12.3s のみ）。無音 3: 全部 231910（#2 live 885ms で PLAYING なし＋event_runtime clear。#6 live なし・窓 1.9s。#9 live 823ms、clear 後 PLAYING なし）
- 疑い順: システム主（sent 後 Live PCM は来るが BUFFERING 継続、または talkover／event 再 clear のあと再生が乗らない）。Live 次。ゲート／送信否定
- コード差分なし。新規 5分未実施。L8 未着手

**親判定（2026-09-23）:**
- **Pass-with-note。** 全件表＋疑い順。実装なし
- Fail にしない: 新規 5分未実施。クリック OS 時刻なし（file 以降で足りる）
- 出さない: ゲート改変、E1d 混ぜ、talkover 本体作り直し、ジッタ延長、N↑、G1m の遅延を L8 に混ぜること
- Keep All（PROGRESS のみ。tag `phase-g1m-pass`）は **親が実施済**（`2f7b321`）。`in/*.txt`・logs は入れない。docs 新ファイルなし。**main 未マージ**
- 次本線=**L8**（待機顔固着。計測採用。Pass/Keep しない。閉じない）

### Phase L8: 待機顔固着（BUFFERING＋last FG）

**目的:** 相手ターンの待機中に顔が追随せず固まること（1〜2割）を計測し、指紋が取れたら最小修正する。体（待機 BG）だけ進んで口の顔が止まる寄り。顔上下 B ではない。

**作業ブランチ:** `feature/battle-wall-clock` のまま。新ブランチ禁止。D1 は載せるな。main FF するな。docs 新ファイルこの Phase に入れない。ops_zoom 非触。G1m の割り込み遅延修正を混ぜるな。E1d/G1hf を混ぜるな。Voizard を本線に戻すな。起点=`bb5693d`。手渡し=`bcef4e4`（戻すな）。

**確定事実（覆すな）:**
- G1m Keep: 割り込み後の無音／遅延の主因はシステム（BUFFERING／再 clear 後に再生が乗らない）。ゲート否定。L8 にその遅延修正を混ぜるな
- 固着＝非 PLAYING（主に REBUFFERING / `active_playback_depleted`）で待機 BG だけ進み、last FG と pose と `audio_ms` が固定。割り込み直後に限らない。顔上下 B（縦移動の Y ずれ）ではない
- 計測採用（2026-09-23。子 38b9f4cf。コードなし。新規5分未実施）。固着 81。うち barge / `clear_queue` から 2.5s 以内は 24。1s 以上: REBUFFERING 46/47 がこの固着。BUFFERING 36/109。壁時計 300s に対しセッションあたり約 67–73s（`210404` だけ約 131s）
- 代表: `210404` 21:05:19 が 19.3s（REBUFFERING、`shown_fg=1052`、pose 170 固定、BG 170→646、`audio_ms=6800` のまま、turn 8）。`210404` 21:05:45 が 15.2s。`230358` 23:05:08 が 9.2s。`204831` 20:51:06 が 6.9s。`231910` 23:20:23 が 5.9s。BUFFERING 例: `231910` 23:22:07 が 11.1s（`clear_queue:talkover_cut_in` 後）
- idle silent の PLAYING（1s 以上 28 本）は固着 0。例外 1 本だけ: `231910` 23:22:22、3.3s、PLAYING、`shown_fg=3611` のまま `audio_ms` 15167→18617、BG 307→386（`bg_mode=audio`）。`SSOT_CATCHUP` で target は進み displayed は fallback。talkover 直後。G1m の残骸 `first_audio` とは別。この 1 本のために sync は触るな
- 子の Hold 理由は不採用。体を止める（IDLE_BG_ADVANCE 廃止）のは B7 Keep に反する。REBUFFERING を短くするのは表示規則を変えず、G1m の割り込み遅延修正と混ざる。どちらも L8 に入れるな
- 顔を進める経路は Phase 12 の idle silent PCM（図A: KNN→M0→enqueue。PLAYING を保って口を進める）。実音声開始後は STOP_ON_REAL_AUDIO。非 PLAYING は Phase 14 が last FG を固定する。ここが穴
- B 再開するな。上下動の少ない BGV 追加は Y ずれの運用策であり、固着の代用にするな
- 既存4本を主に使う（`204831`/`210404`/`230358`/`231910`。`204625` は数えない）。新規 5分は Gate にしない。主観テストは依頼しない
- 方式2＋図A＋Sync SSOT。N=2。`--no-fast_inmemory`
- 二種（子 38b9f4cf。固着 81。末尾の +1〜2 フレームは区間本体に数えない）。種1＝idle silent 停止かつ shown_fg を超える新しい FG が無い: 25本/164s。種2＝より新しい FG index があるのに表示は凍結 index: 51本/160s。支配は件数の種2。秒数はほぼ同着。種0（区間開始時に idle silent がまだ動く）は 5本/16.5s（起動時 REBUFFERING と既知の CATCHUP 1本）
- 種1の代表 `210404` 21:05:19（19.3s）は、歩行先に idle の待機顔 pose が 0/477。種1全体でも 4143 サンプル中 30。新しい顔生成はしない
- 種2の代表 `231910` 23:20:14（5.2s、BUFFERING、`shown_fg=1132`、開始時最大 FG 1304）。種2のうち今の BG pose に一致するより新しい FG は 4259 サンプル中 1817。一致が無いサンプルは Phase 14 の凍結のまま
- 最小修正: `scripts/live_runtime/run_virtualcam_persistent.py`。非 PLAYING かつ `b3_bg_mode=seq` かつ `--idle_hold` のとき、凍結 `target_frame` より新しい absolute pose の FG が今の `bg_pos` に既にあればそのファイルを出す。PLAYING 分岐と `SSOT_CATCHUP` は非触。音声時計は動かさない。BG の順次再生は維持

**スコープ（実施済）:**
1. 既存4本の固着区間を種1と種2に分けた。支配は件数の種2
2. 種2は表示選択だけ。BG の順次再生は維持。新しい顔生成はしていない

**スコープ外（L8 禁止）:**
- G1m の割り込み→PLAYING 遅延の修正、G1hf ゲート、E1d、talkover 本体作り直し
- 図A、ジッタ延長、N↑、音声先行 enqueue、B 再開、低上下 BGV 差し替え
- IDLE_BG_ADVANCE 廃止、REBUFFERING 短縮、sync 変更（CATCHUP の 1 本を含む）
- 二重 Live、Voizard、evt_voice 音つぶれ
- `docs/PROGRESS.md` 編集。commit / tag / Keep All（親がやる）
- `in/*.txt`・logs を git に入れるな

**Pass 基準:**
- [x] 固着区間の指紋が表になっている（採用。Hold 理由は不採用）
- [x] 固着区間が二種に分かれ、支配種が表になっている（件数は種2。秒数はほぼ同着）
- [x] 種2の表示選択だけ（`run_virtualcam_persistent.py`）。種1は pose 一致の FG がほぼ無く、新しい顔は足していない
- [x] B / 低上下 BGV 代用をしていない。IDLE_BG_ADVANCE を止めていない。sync を変えていない
- [x] G1hf / E1d / 図A 非触
- [x] 親向けサマリーのみ。新規 5分未実施（Gate にしない）

**親判定（2026-09-23）:**
- **Pass-with-note。** 支配は件数の種2。表示選択は非 PLAYING の seq BG に限る。PLAYING と CATCHUP は非触
- 残る種1（164s。代表 19.3s）は Fail にしない。歩行先に既存の待機顔がほぼ無い。新しい顔生成も、体を止めることも、REBUFFERING 短縮も、この Phase に入れない
- Fail にしない: 新規 5分未実施。主観テスト未実施。秒数が種1とほぼ同着であること
- Keep All（`run_virtualcam_persistent.py`＋PROGRESS。tag `phase-l8-pass`）は **親が実施済**（`5878c0e`）。`in/*.txt`・logs は入れない。docs 新ファイルなし。**main 未マージ**
- 今の本線=なし。L8種1 は Hold で閉じた。evt_voice は開かない。Voizard は保留

### L8種1: 種1の歩行先に閉口 FG があるか

**目的:** 本番 PCM でそのターンの idle silent が止まったあと、player が REBUFFERING のあいだ BG だけ進み last FG が残る区間に、すでに描いてある閉口 FG を出せるか計測する。開いた口は使わない。

**作業ブランチ:** `feature/battle-wall-clock` のまま。HEAD 起点=`c15dfa7`。新ブランチ禁止。L8 を Fail に戻すな。種2 Keep（`5878c0e` / `phase-l8-pass`）を剥がすな。main FF するな。docs 新ファイルこの Phase に入れない。ops_zoom 非触。G1m の割り込み遅延を実装するな。evt_voice を開くな。Voizard を本線に戻すな。

**確定事実（覆すな）:**
- 主語はこちらの AI と player。相手の発話開始ではない
- ターン開始後、Live の本番 PCM が届くまで idle silent は PLAYING を保ち、その区間の顔は進む（固着 0）
- 本番 PCM が届くと、そのターンの idle silent は STOP_ON_REAL_AUDIO で止まる。そのあと再生キューが空になると REBUFFERING（`active_playback_depleted`）。スピーカーは無音、`audio_ms` は停止、BG だけ順次進み、新しい FG が無いので last FG が残る
- 代表: `210404` turn 8、21:05:19、19.3秒、`shown_fg=1052`、pose 170、BG 170→646、`audio_ms=6800` のまま。歩行先の待機顔は 0/477
- 種1全体は 25本 / 164秒。既存4本（`204831` / `210404` / `230358` / `231910`。`204625` は数えない）
- L8 種2 Keep は維持。より新しい FG を出す表示は残す。この Phase は閉口（index が古くても、その pose に一致するもの）
- 方式2＋図A＋Sync SSOT。N=2。`--no-fast_inmemory`
- 閉口かつ absolute pose 一致かつ `mouth_id=0`（index は `shown_fg` より古くても数える）: `204831` 163/447、`210404` 350/1800、`230358` 281/1183、`231910` 329/713。合計 1123/4143。過半の歩行を覆う区間は 25本中 4本で短い
- 代表 `210404` turn 8 の閉口一致は 53/477。その 1 枚は pose 179 の FG 179（`mouth_id=0`、`shown_fg=1052` より古い）
- 支配的ではない。非 PLAYING の表示差し替えは置いていない
- 足す側: 代表の REBUFFERING 開始から次ターンまで `m0_chunk_done` も `B6_POSE_BAKE` も無い。idle silent は `[idle_silent_pcm][STOP]` 済み。次の描画は turn 9 の既存 M0。`_ensure_pose_base_frame`（`run_mic_input_obs_realtime_step1.py`）が pending のとき `bg_pos=644` を見るが、直後の absolute 凍結は `pose_base_frame=0`。pose を歩行 BG へ向け直すのは pose 時計の変更。PCM 無しの描画は新しい顔生成器。実装箇所の手前で Hold。コード差分なし

**スコープ（実施済）:**
1. 種1の歩行サンプルで、閉口かつ pose 一致の既存 FG を表にした
2. 支配的ではないので表示は置いていない。足す側は実装箇所の手前で Hold。新しい顔生成器は足していない

**スコープ外（禁止）:**
- IDLE_BG_ADVANCE を止めること、REBUFFERING を短くすること、G1m の割り込み→PLAYING 短縮
- G1hf、E1d、talkover 本体、図A、ジッタ延長、N↑、音声先行 enqueue
- B 再開、低上下 BGV、sync 変更、種2 Keep の剥がし
- 新規5分を Gate にすること、主観テストの依頼
- `docs/PROGRESS.md` 編集。commit / tag / Keep All（親がやる）
- `in/*.txt`・logs を git に入れるな。docs 新ファイル。ops_zoom

**Pass 基準:**
- [x] 種1の歩行先について、閉口 FG の pose 一致が表になっている（1123/4143。代表 53/477）
- [x] 支配的ではないので表示は置いていない。足す側は実装箇所の手前で Hold
- [x] 開いた口の使い回しなし。新しい顔生成器なし。コード差分なし
- [x] L8 は pass のまま。種2 Keep 非剥がし。G1hf / E1d / 図A / sync / IDLE_BG_ADVANCE 非触
- [x] 親向けサマリーのみ。新規 5分未実施（Gate にしない）

**親判定（2026-09-23）:**
- **Pass-with-note。Hold。** コードなし。1123/4143 は種1の歩行位置のうち閉口 pose 一致の割合（約27%）。改善量ではない。代表 `210404` turn 8 は 53/477 で、一致は pose 179 の 1 枚。使い回しの表示差し替えはしない。19秒級は現ビルドに残る
- Fail にしない: 1123/4143 がゼロではないこと。新規 5分未実施。主観テスト未実施
- 今開かない: 歩行中の BG へ pose を向け直すこと（`audio_ms` の付け替え）。PCM 無しの描画（新しい顔生成器）。種1の本修正は、主観で長い固着が残っていることを確認してから、既存 idle silent／M0 に限った別チケット
- L8 は pass のまま。種2 Keep（`5878c0e` / `phase-l8-pass`。記録=`c15dfa7`）は剥がさない。二重 Keep するな
- Keep All（PROGRESS のみ。tag `phase-l8t1-pass`）は **親が実施済**（`1050b6b`。記録=`b1e30eb`）。`in/*.txt`・logs は入れない。docs 新ファイルなし。**main 未マージ**
- 今の本線=割り込み実装（L8種1 は閉じたまま）。evt_voice と Voizard は開かない

### 割り込み実装: G1m のシステム主因（PLAYING に乗らない）

**目的:** 「今すぐ割り込め」の sent のあと、Live の本番 PCM は来るのに player が PLAYING にならないことを、既存ログで二分し、支配側の箇所だけ直す。

**作業ブランチ:** `feature/battle-wall-clock` のまま。照合: PROGRESS 旧記載の HEAD=`b1e30eb` は L8種1 記録。実 HEAD=`9037bab`（その上。戻すな）。新ブランチ禁止。main FF するな。L8 を Fail に戻すな。種2 Keep（`5878c0e` / `phase-l8-pass`。記録=`c15dfa7`）と L8種1 Keep（`1050b6b` / `phase-l8t1-pass`）と G1m 計測 Keep（`2f7b321` / `phase-g1m-pass`）を剥がすな。evt_voice を開くな。Voizard を本線に戻すな。docs 新ファイルこの Phase に入れない。ops_zoom 非触。

**確定事実（覆すな）:**
- 主因はシステム。ゲートと送信は否定済み。file→sent は 32–196ms
- 遅い 13: Live は大半 0.55–3.9s なのに PLAYING は 4.3–38.6s。速い 3（play 1.6–3.0s）は基準
- 無音 3 は全部 `231910`。#2 は live のあと `event_runtime` の再 clear で PLAYING なし。#6 は live なし・窓 1.9s。#9 は live のあと clear で PLAYING なし
- 即時 `turn_first_audio_detected` は残骸。時計は近傍 `resp_timing first_audio`。次 sent はクリック間隔であり、次の AI 音声ではない
- 既存4本のみ（`204831` / `210404` / `230358` / `231910`。`204625` は数えない。sent 19）
- 種1の19秒級は現ビルドに残る。この Phase は触るな。放置確定にもするな
- 方式2＋図A＋Sync SSOT。N=2。`--no-fast_inmemory`
- 遅い 13 は (1) 0、(2) 0。最初の PLAYING 入場（`PLAYOUT_START` を含む）は live からおおむね 1 秒以内。G1m の 4.3–38.6s は、その入場のあと `active_playback_depleted` してからの `[PLAYING] rebuffer_target_ready`。G1m の秒は剥がさない
- 代表（遅い）: `210404` の 1 本目。live 3.3s、enqueue はその 0.2s 後、PLAYING は live から 0.7s。live から 12.3s で `REBUFFERING`
- 無音 3: (2) は `231910` #2 のみ。live 0.885s、PLAYING はその 0.8s 後。live から 10.5s で `clear_queue:event_runtime`（`evt_001`、3 秒、音声なし）と `live_pcm_drop`。次の PLAYING は live から 20.6s。支配ではない。イベント中の drop は外さない
- #6: `first_audio` なし。次 sent まで 1.9s（G1m の窓どおり）
- #9: live 0.823s。player JSON は 0.3s 後に PLAYING、5.6s 後に quit。G1m の「clear で PLAYING なし」は計測 Keep のまま残す。この Phase はプロセス quit を直さない
- 最初のチャンクの `order_wait` は 0.1ms 前後。頭止めではない
- 再バッファ目標の初期値は 240ms。初期ジッタとは別。この値を変えるな。再バッファを短くするな。ジッタを延ばすな
- 分類訂正は採用（2026-09-24。子 9cf4c6b9。コードなし）。Pass ではない。`2bb707a` / `phase-int-pass` は誤クローズであり Pass に数えない
- 無音は混ぜない。`231910` #2 は `event_runtime` clear の別件。#6 は窓 1.9s。#9 は quit。`live_pcm_drop` は外さない
- 表（2026-09-24。子 8384a03e。遅い 13 のみ。コードなし）。2（pending が 240ms 以上なのに REBUFFERING）は 0。240ms を跨いだ `play()` はその場で `PLAYING` / `pending_ms=240–520`。復帰条件は壊れていない
- 1（目標未満のまま、枯渇から次 enqueue まで 1 秒以上）は 7。残り 6 は 1 秒未満で 240ms を跨ぐ。代表 `210404` #1 は 5.9 秒、enqueue 6、pending 0→200 のあと 240 で復帰。最後の本番は chunk 31。次の 6 本は次ターンの idle。`pipeline_inflight=0` / `order_wait=0`。同形は `204831` #3、`230358` #1、`230358` #2、`231910` #4。種1の穴と同形なのでこの Phase は触らない。種1は放置確定にしない
- 寄らない: `210404` #2 は同一ターン chunk 6→7 が約 1.0 秒。`231910` #3 は同一ターンで約 5.7 秒空いたあと chunk 20/21 で 520ms 復帰

**スコープ（実施済）:**
1. 遅い 13 の枯渇から復帰までを表にした
2. 復帰条件は 0。供給の空きは一箇所に寄らないので Hold。コードなし

**スコープ外（禁止）:**
- ゲート、`write_interrupt`、E1d、talkover 本体、図A
- 種1の19秒（放置確定にもするな）、IDLE_BG_ADVANCE、pose 時計、PCM 無し描画、sync
- 無音を混ぜること。`live_pcm_drop` を外すこと
- 再バッファ目標 240ms の変更、ジッタ延長、N↑、音声先行 enqueue
- 新規5分、主観テスト
- `docs/PROGRESS.md` 編集。commit / tag / Keep All（親がやる）
- `in/*.txt`・logs を git に入れるな

**Pass 基準:**
- [x] 遅い 13 は (1)(2) ではない、という分類訂正（先の誤 Pass ではない）
- [x] 枯渇から `rebuffer_target_ready` までの `pending_ms` と `enqueue_done` 本数が表になっている
- [x] 一箇所に寄らないので Hold。コード差分なし
- [x] 240ms を変えていない。無音を混ぜていない。種1を触っていない
- [x] 親向けサマリーのみ。新規 5分未実施（Gate にしない）

**親判定（2026-09-24）:**
- **Pass-with-note。Hold。** コードなし。復帰条件は壊れていない。供給が空く 7 本は一箇所に寄らない
- ターン境界の 5 本（`210404` #1、`204831` #3、`230358` #1、`230358` #2、`231910` #4）は種1の枯渇後の穴と同形。種1は閉じない。放置確定にしない。この Phase では触らない
- `2bb707a` / `phase-int-pass` は依然 Pass に数えない。今回の Keep は別 tag
- L8 は pass のまま。種2 / L8種1 / G1m の Keep は剥がさない
- Keep All（PROGRESS のみ。tag `phase-intb-pass`）は **親が実施済**（`9ad1157`）。`in/*.txt`・logs は入れない。docs 新ファイルなし。**main 未マージ**
- 今の本線=種1の idle silent 再開。evt_voice と Voizard は開かない。再バッファは短くしない

### 種1既存絵: 既存 BGV／閉口 FG が種1の19秒に使えるか

**目的:** 待機中に体だけ進み last FG が残る区間で、すでにディスクにある絵だけで顔を出せるか見る。無ければ焼かない。推測実装しない。

**作業ブランチ:** `feature/battle-wall-clock` のまま。HEAD 起点=`f52469e`。新ブランチ禁止。main FF するな。L8 を Fail に戻すな。種2 Keep（`5878c0e` / `phase-l8-pass`。記録=`c15dfa7`）と L8種1 Keep（`1050b6b` / `phase-l8t1-pass`。記録=`b1e30eb`）を剥がすな。`phase-int-pass` は Pass に数えない。

**確定事実（覆すな。子 ebbd6b1c。コードなし）:**
- BGV の1枚（`with1.mp4` の f100）は緑幕と landmark。FG を外した顔としては使えない。last FG を外す修正はしない
- BGV の絶対 pose は 1582。対応する閉口 FG の専用セットは 0/1582。焼かない
- sprites の `mouth_close` 33 bin は角度の atlas で、pose と 1:1 ではない。代用にしない
- 19秒は現ビルドに残る。放置確定にしない
- 1123/4143 は改善量ではない。使い回し表示はしない

**親判定（2026-09-24）:**
- **Pass-with-note。Hold。** コードなし。既存の絵はどちらも無い
- L8 は pass のまま。種2 / L8種1 / 割り込み（`9ad1157` / `phase-intb-pass`）の Keep は剥がさない
- Keep All（PROGRESS のみ。`a01fbd5` / `phase-l8t1b-pass`）は **親が実施**。`in/*.txt`・logs は入れない。docs 新ファイルなし。**main 未マージ**
- 今の本線=種1の idle silent 再開（既存ループのみ。本番が終わって inflight 0 の穴）。evt_voice と Voizard は開かない

### 記録のみ（Phase にするな）

- en_normal で until interrupted にするなら `prompts_en` の 20 だけ（30 空のまま。10/00 非触。再起動）。P1c の §5 と矛盾するので今やらない。
- 「通常会話へ戻す」は主導権中ゲートではない。いつでも control＋`mic_gate=open`。`prompt_dir` は変わらない。いちばん効くのは主導権奪取のあと。OPEN は unmute して主導権維持。Zoom では主導権 mute+interrupt を使うな。
- 作業点=`feature/battle-wall-clock`。種1既存絵=`a01fbd5` / `phase-l8t1b-pass`。idle silent 再開の差分は `run_mic_input_obs_realtime_session_loop.py` の `_idle_silent_pcm_loop` のみ。未コミット。未Keep。`run_virtualcam_persistent.py` の未コミット差分は本線の成果ではない。消すな。commit に入れるな
- 主観（Discord 5分。Gate にしない。2026-09-24）: 2回目 session=`sess_discord_5min_en_subj_20260924_214215`。1回目はログ無し。3回目は主観のみ。待機中の顔固着は、この範囲では出ていない。`214215` では `RESUME_AFTER_REAL` が3回（うち elapsed 13.3秒が1回）。19秒級は将来課題。解決済みにしない。割り込みボタンは `214215` で3回送信され、いずれも直前に `clear_queue` reason=`talkover_cut_in`。原因追いは再開しない
- 新しい現象（経過観察。1回だけでは断定しない。同じ傾向が続くときだけ原因究明）: FG が無く BGV の顔がむき出しになること、と音の詰まり。2回目と3回目。3回目は、自分のターンの終了間際から、相手ターンの最初に寄っていた。リップシンクの途中（PLAYING で本番が鳴っているあいだ）に無音を player へ積むことは、第一仮説にしない。無音を積むのは本番枯渇後の REBUFFERING から
- 今開かない: 多BGV（3本ループ）。M3.5 に機能がある前提でも、むき出しの観察が終わるまでコマンドを変えない。Voicemod（Voizard は保留のまま戻さない。Voicemod は別製品の耳テスト。観察中に出側へ挟まない）。OBS への Discord 録画は人間テストの前の準備（M1 の描画は変えない。OBS Discord ソースをパイプライン改修として開かない）。evt_voice、240ms 変更、main FF、N↑、ジッタ延長
- 2026-09-25: 未コミットの virtualcam 差分は、非 PLAYING（BUFFERING / REBUFFERING）で最後の FG を残す動作を、顔を外して BGV を出す動作に変えていた。種1既存絵（`a01fbd5` / `phase-l8t1b-pass`）で禁止した「last FG を外す」変更。主観は `sess_discord_5min_en_subj_20260925_141521` と `_142616`。両方ともイベント投入で 5 分完走。顔の固着は無し。待機中の BGV むき出しが非常に多い。`shown_fg=-1` は BUFFERING と REBUFFERING だけ。PLAYING は 0。`141521` は BUFFERING 177、REBUFFERING 146、`RESUME_AFTER_REAL` 3。`142616` は BUFFERING 154、REBUFFERING 165、`RESUME_AFTER_REAL` 2。virtualcam の未コミット path1（非 PLAYING で last FG を外す）は作業ツリーから戻した。idle silent 再開は未コミットのまま。未 Keep
- 主観（Gate にしない。2026-09-25）: `sess_discord_5min_en_subj_20260925_145546`。5分1本。イベント完走。BGV の顔のむき出しはほぼ無し。顔の固着は無し。一瞬止まったかもしれないが 1 秒未満。他に目立った点は無し。ログ: `shown_fg=-1` は 0（`141521` は 323、`142616` は 319）。`RESUME_AFTER_REAL` は 5。`STOP_ON_REAL_AUDIO` は 43。再開差分が入った実行である。割り込み送信は 3。原因追いは再開しない。再開差分の Keep はユーザーが指名するまでしない
- ①の手順を ops_third_party.md に足した。②③は未着手。idle silent 再開は未コミットのまま
- §7 に discord シーンの実運用を追記した。②③は未着手
- ③はファイル配置と差し替え手順。3本ループは session_loop に引数が無ければ Hold。実装なし。idle silent 再開は未コミット
- EN の pose を english リポへ複製。固定順3本は撤回。複数本はランダムループ。1本指定も残す。実装は未着手
- 2026-09-29: 複数本 BGV のランダムループは当面の実運用に使わない。将来の宿題。実運用は BGV 1本のループ。未 Pass、未 Keep、未コミット。差分は消さない。idle silent 再開の2関数と一緒に Keep しない。本線の「種1の idle silent 再開」は閉じない。できている: 1本指定は残る。複数本の歩行は組が2つ以上のときだけ動き、組が1つのとき `bg_walk` の active は false で歩行ループは起動しない。pending は組が2つ未満では置かない。決定は期限で pending。適用（`open=from_0`、pose の原点、`bg_active`、switch）は、その pose を焼くチャンクの直前。`133008` と `141902` の先頭 bake は pose 0。open は switch の後。複数本で末尾を超えたとき 0 へ戻さず最後のフレームに留まる（末尾止めは `bg_walk_epoch > 0` のときだけ）。`141902` の末尾到達は留まっている。1本の `--loop_bg` は末尾で先頭へ戻る。複数本の起動フラグは足さない。できていない（宿題。当面直さない）: 相手ターン中に体だけ進んで顔が止まること。`133008` の epoch 2（BUFFERING。shown_fg=1757、pose=866 のまま体が進み、再開は pose 867 / bg 11、delta=-856）と epoch 3（マイク送信のまま REBUFFERING。shown_fg=3136、pose=1386 のまま `display_bg_idx` が進む。enqueue 間隔約 10.7 秒）。`141902` の先頭 pose 0 と末尾で留まっていることは、この固着の修正ではない。`133008` の主観にあるリップシンクと BGV のズレ、音切れ。先行通知は採用しない。直す子は出さない

### 当面の非本線（今は実装させない）

- API `end→first` 短縮
- pose 先送り／IDLE_BG_ADVANCE 廃止／`audio_ms` オフセット／pose.json 先修正／多BGV／Colab pose
- 貼り位置／口−音／起動 BUFFERING idle Δ／EN turn_local 窓（B7 defer。第二手法禁止）
- Phase12 系の idle silent PCM／縫い目の品質本線化
- 英語版 CTC（EN-RT3。当面やらない）
- EN-DB1 / 欠 view
- Zoom 運営マニュアル再発行（`docs/ops_zoom_third_party.md` 済み）
- スミス増殖加速（任意）
- 当てフリの Python scale／座標拡大
- Slack トリガ本番化
- B全面再オープン／リップ品質本線化
- ⑥ AEC（Speex／逆位相／「AECしてから NVIDIA」）。session_loop ミックス／DSP
- 再生中 mic の新 barge-in 経路／二重 InputStream 本線化／主導権を Zoom で使う
- P1b 観察の Live first PCM 遅延／`audio_ms=0` 口閉じ。**バースト専用処理は新設しない**
- L1 指紋 A（seam の VC `audio_ms=0`）は **L2 で閉じた**。N↑・ジッタ延長・虐殺短文化・バースト専用は出さない
- 141259 のバースト HOL／中盤 REB（L2 対象外のまま）
- L2 観察の 1 回目 BG/FG 顔上下ずれ（既知。B 再開しない）

### 全プロダクト Phase 共通禁止（子）

- `docs/PROGRESS.md` 無断編集、凍結 Keep 破壊、N↑、ジッタ延長で症状隠し、frame drop、音声先行 enqueue、口形捨て
- リップ品質・縫い目・Silero 再設計・API end→first 本線化
- VAD 350/250 プロファイルと talkover／割り込みの破壊

---

## Phase R1: レスポンス遅延計測＋silence A/B＋短回帰

**目的:** 「話し終わり〜サーバ反応」の間の内訳をログで確定し、`mic_vad_silence_ms` 短縮が支配的かを Before/After で示す。低遅延／通常プロファイルの候補値を短回帰付きで提案する。**管理画面切替は R2（本 Phase では実装しない）。**

**スコープ:**
1. **計測（推測禁止）:** 話し終わり → `activity_end` 送信 → 先着 AI PCM／`first_audio`（既存ログ名に合わせる）までの時間を分解。既存ログがあれば活用、不足なら最小の計測ログ追加のみ
2. **A/B:** 通常（例 silence 600）vs 低遅延（例 300–400）。`silence` が支配的かを数値で示す
3. **短回帰:** talkover／短発話で早期切断・言いよどみ誤終了が悪化しないこと。方式2・図A・凍結 Keep 非破壊

**スコープ外（R1 禁止）:**
- 管理画面／HTTP／control ファイルによるランタイム切替（→ R2）
- アイドル発話、BGV ズレ、OBS 制御
- リップ品質チューニング、N↑、ジッタ延長、frame drop、音声先行 enqueue

**Pass 基準:**
- [x] 間の内訳表（区間定義＋ms）。どの区間が支配的か一文で結論
- [x] Before（silence≈600）/ After（低遅延候補）の同一条件比較。`mic_vad_silence_ms` 支配の可否を数値で示す
- [x] 低遅延・通常プロファイル案（silence と必要なら関連 `mic_vad_*` の推奨値）→ **親判定で 350 固定に更新（下記）**
- [x] talkover／短発話の短回帰 OK（早期切断・誤終了の悪化なし、または許容条件を親承認用に明記）
- [x] 方式2・図A・凍結 Keep・N=2・`--no-fast_inmemory` 非破壊（破壊差分なし／親承認可能な最小差分のみ）
- [x] 親向けサマリーのみ（diff/ログ全文貼付禁止）。次 Phase（R2）への提案 3 行以内

**主な対象（子が特定）:** `run_mic_input_obs_realtime_session_loop.py` 周辺の `mic_vad_*` / `activity_end` / first_audio 計測。計測ヘルパは `tools/` 可。

**設計メモ:**
- 実装 SSOT は RMS `mic_vad_*`。外部 VAD ライブラリ前提の再設計はしない
- Keep: `[resp_timing]` 計測ログ＋ `tools/_phase_r1_parse_resp_timing.py`（挙動・default CLI 不変）

**子報告要約（2026-08-06）:**
- 自動 A/B（n=3）: silence待ち 617→374（Δ−243）。合計過半は API `end→first_pcm`。短発話・talkover sil=350 悪化なし。
- 主観 A/B（n=6）: silence待ち 616→377（Δ−239）。合計 1675→1546（Δ−129、API 揺らぎで埋もれ）。体感は「少し早いかも」程度。品質非破壊。
- Keep: `session_loop` の `[resp_timing]`＋ parse／ハーネス任意。

**親判定（2026-08-06）:**
- **Pass。** 計測目的達成。プロファイル案を更新:
  - **不採用:** 通常=600／低遅延=350 の二値切替（体感差小・無駄）
  - **運用ベース候補:** **silence=350 固定**（min_voice=240, min_listen=800, rms 現行）
  - **R2（600/350 切替）保留**
  - **次=R1b:** 攻め腕 silence 200–250 vs 350（短回帰＋主観）。OKかつ体感差明確→切替を 350/200–250 に再定義して R2。NG／体感差なし→切替なし・350 固定でレスポンス本線クローズ
  - API `end→first` 短縮は今はやらない（別トラック）

---

## Phase R1b: silence 攻め腕短検証（200–250 vs 350）

**目的:** バトル用の攻め腕として silence **200–250** が使えるかだけを短く検証する。運用ベースは **350**。管理画面実装はしない。

**スコープ:**
1. A/B: silence **350（基準）** vs **200 または 250（攻め腕・どちらか一方を先に）**。他 `mic_vad_*` 固定
2. 計測: 既存 `[resp_timing]` で silence待ち／end→first／合計（新規ログ原則不要）
3. 短回帰: 短発話＋talkover（言いよどみ誤終了・早期切断）
4. 主観: ユーザー実機 1 本（体感差が明確か／悪化なしか）

**スコープ外:**
- R2 管理画面実装、API `end→first` 短縮、Silero 等の VAD 再設計
- リップ品質・N↑・ジッタ隠し・600 への復帰提案

**Pass 分岐（親が判定）:**
- **A:** 短回帰 OK かつ主観で体感差が明確 → プロファイルを「通常=350／攻め腕=採用値」に再定義 → R2 Go
- **B:** 早期切断・誤終了 NG、または体感差なし → **350 固定のみ**。R2 なしでレスポンス本線クローズ可
- default CLI 変更は親承認後のみ（R1b では起動フラグ比較に留める）

**Pass 基準（報告）:**
- [x] 内訳表（350 vs 攻め腕）
- [x] 短発話・talkover 短回帰
- [x] 主観 1 本の結論（明確差／差なし／悪化）
- [x] 推奨: 採用値 or 捨てて 350 のみ
- [x] 非破壊確認

**子報告要約（2026-08-06）:**
- 自動: silence待ち 376→254（Δ−122）。短発話・talkover@250 OK。コード差分なし。200 未実施。
- 主観@250: 「全体的にかなり速くなった。満足レベル」。早期切断訴えなし。silence待ち avg 258ms。
- 系列: silence待ち 600=616 / 350=377 / 250=258。合計は API 揺らぎありつつ 250 で主観満足。

**親判定（2026-08-06）:**
- **Pass・分岐 A。** 通常=350／攻め腕=250。200 不要。次=**R2**（管理画面切替）。default CLI 変更は R2 設計時に親承認。

---

## Phase R2: 管理画面から VAD プロファイル切替（350／250）

**目的:** コマンド再起動なしで `mic_vad_silence_ms` を **通常=350／攻め腕=250** に切替できること。永続化・デフォルト・安全弁を含む。

**スコープ:**
1. 切替手段を提案→親承認後に実装（ファイル／HTTP／既存 control 等。別プロセス管理画面想定）
2. 出せる値は当面 **350 と 250 のみ**（極端値禁止の安全弁）
3. 永続化・起動時デフォルト（推奨 default=350。CLI 上書きとの優先順位を明記）
4. 切替確認: `[resp_timing]` の silence待ち≈設定値
5. 方式2・図A・凍結 Keep・N=2・`--no-fast_inmemory` 非破壊。本線ロジック変更は最小（フラグ差替え相当）

**スコープ外:**
- API `end→first` 短縮、Silero 再設計、リップ品質、200 追加、600 復活
- アイドル発話、BGV ズレ、OBS 制御

**Pass 基準:**
- [x] 手段の設計メモ（親承認済み）＋実装
- [x] 350↔250 を再起動なしで切替できる
- [x] 永続化・default・安全弁（許可値以外拒否）
- [x] 切替後 `[resp_timing]` で silence待ち≈設定値を確認
- [x] 短回帰（短発話 or talkover どちらか最小）非破壊
- [x] 親向けサマリーのみ
- [ ] 管理画面 UI から書込 → **defer R2b**

**設計決定（2026-08-06 親 Go）:**
- 手段: 既存 battle/event と同型の **ファイル watch**（例 `in/vad_profile_live.txt`）。HTTP 新設なし（管理画面は当該ファイルを書くだけ）
- 許可値: **350 / 250 のみ**。他は拒否＋現状維持
- 永続: 同ファイルで可（`out/runtime/vad_profile.json` は任意・二重化しないなら不要）
- 起動初期値: **CLI 明示 > 永続ファイル > default 350**
- runtime: 起動後は **control ファイルが常に上書き可**（CLI は初期値のみ。管理画面切替が本旨のためロックしない）
- 切替確認: `[resp_timing]` silence待ち≈設定値

**子報告要約（2026-08-06）:**
- `in/vad_profile_live.txt` watch。default 350。reject＋現状維持。CLI 初期のみ／runtime file 上書き。
- Live: set 350→250、silence待ち 372→256。短回帰 OK。selfcheck OK。
- Keep: `session_loop`＋`in/vad_profile_live.txt`＋R2 tools／ハーネス。

**親判定（2026-08-06）:**
- **Pass-with-defer。** runtime 切替は完了。管理画面 UI 書込は **R2b**。
- Keep All 可（R2 runtime）。commit/tag は R2b 後でも可（今すぐなら R2 分のみでも可）。

---

## Phase R2b: 管理画面→`vad_profile_live.txt` 書込

**目的:** 既存 Streamlit 管理画面から 通常=350／攻め腕=250 を押し、`in/vad_profile_live.txt` へ書くだけ。HTTP 新設なし。session_loop 本線は触らない（R2 済み）。

**主な対象:**
- `scripts/live_runtime/admin_control_panel.py`
- `scripts/live_runtime/battle_runtime_admin_api.py`（`write_*` と同型の `write_vad_profile`）
- 既定パス: `in/vad_profile_live.txt`（R2 と一致）

**スコープ:**
1. UI: 「通常 350」「攻め腕 250」ボタン（または同等）。許可値以外は出さない
2. API: ファイル書込ヘルパ（battle/event 同型）
3. 確認: 画面操作→ファイル内容→（可能なら）既存 Live で `[vad_profile][set]`／`[resp_timing]`。Live 再計測は最小で可
4. 不安定なら攻め腕 UI を捨て 350 固定に戻してよい（親へ報告）

**スコープ外:** session_loop 再設計、API end→first、リップ品質、HTTP サーバ新設、200/600 追加

**Pass 基準:**
- [x] 管理画面から 350/250 をファイルに書ける
- [x] 書込形式が R2 watch と互換（session_loop が受理）
- [x] 最小動作確認（ファイル or Live 1 切替）
- [x] 親向けサマリーのみ

**子報告要約（2026-08-06）:**
- `write_vad_profile`＋ Streamlit ボタン（通常350／攻め腕250）。形式 `250\n`/`350\n`。HTTP・session_loop 非変更。
- Live 主観: UI→file→`[vad_profile][set] 350→250` 確認。silence待ち turn1≈379 → turn3/4≈254–258。主観「turn3以降早い」。攻め腕 UI 維持。

**親判定（2026-08-06）:**
- **Pass。** レスポンス／VAD プロファイル本線（R1→R1b→R2→R2b）クローズ。
- 運用: 通常=350／攻め腕=250（管理画面）。起動 CLI を 350 固定にする必要なし。
- 次本線: **I1 アイドル発話**（2026-08-09）。API `end→first`／BGV／OBS は後続。

---

## Phase I1: 無言→AI アイドル発話

**目的:** ユーザー無言が数秒続いたら AI が自ら発話を開始する。  
**Phase12 idle silent PCM（待機モーション／無音 PCM）とは別機能。** 混同・改修しない。

**スコープ:**
1. **調査（先）:** 既存のターン境界・`activity_start/end`・client content 送信・`turn_idle_wait_s`・battle/event との関係を洗い、トリガー手段を **5 行以内で親に提案**（承認前に本実装しない）
2. **実装（親 Go 後）:** 無言タイマー（CLI 可変・初期案 5–8s）満了 → AI 発話開始。発話中／ユーザー発話中／talkover 中は発火しない
3. **衝突回避:** talkover／割り込み／VAD 350・250 プロファイルを壊さない。ユーザー発話でタイマーリセット／キャンセル
4. **観測:** 発火ログ（例 `[idle_utterance][fire]`）＋ first_audio まで。短回帰（通常ターン＋talkover 1 本）

**スコープ外:**
- Phase12 `idle_silent_pcm` の品質・縫い目チューニング
- API `end→first` 短縮、Silero 再設計、リップ品質、BGV ズレ、OBS 制御
- 管理画面への idle タイマー UI（必要なら後続。I1 は CLI＋動作で可）

**Pass 基準:**
- [x] 設計提案が親承認済み
- [x] 無言 N 秒後に AI 発話が始まる（ログ＋主観または自動）— **会話成立後**
- [x] ユーザー発話／talkover で誤発火しない・割り込み可能
- [x] VAD 350/250・方式2・図A・N=2・`--no-fast_inmemory`・品質凍結 Keep 非破壊
- [x] Phase12 idle silent と混同した改修がない
- [x] 親向けサマリーのみ
- [ ] セッション初手無言 → **defer I1b**（実運用で必要）

**設計決定（2026-08-09 親 Go）:**
- トリガー: **client text**（会話後パス）。server VAD なし。Phase12 `idle_silent_pcm` 非改修
- 計時: `--idle_utterance_s`。cooldown 1s。`turn_idle_wait_s` とは別

**子報告要約（2026-08-09）:**
- 会話後無言: fire→first_audio OK。talkover 短回帰 OK。初手 text のみは `audio_chunks=0`（activity 未追加・報告どおり）
- 主観（idle=3s）: 発話↔AI↔無言↔idle AI を複数回確認。誤発火なし。運用は **3s が妥当**（6s は長い）

**親判定（2026-08-09）:**
- **Pass-with-defer。** Keep: I1 実装。**`--idle_utterance_s` default を 3.0 に変更**（I1 Keep に含む／I1b 着手時に同時で可）
- 初手無言（相手が最初に話さない→AI が口火）は **I1b**（SNS バトル実運用のため必須）
- commit/tag は I1b 後まとめで可（今すぐ I1 のみでも可）

---

## Phase I1b: 初手無言（セッション開始時の口火）

**目的:** セッション開始後、ユーザーが一度も話さないまま無言タイマー満了したときも AI が音声で口火を切る。会話後パス（I1）は維持。

**背景:** text のみでは Live が初手で黙る場合あり（実測）。activity 全面偽装は禁止だが、**初手専用の最小手段**は親承認のうえ検討可（server VAD 復活は禁止）。

**スコープ:**
1. 先に手段を 5 行で親提案（承認前に本実装しない）
   - 既知: 会話後は text のみで OK。初手は text のみ NG
   - 候補例: 初手のみ `activity_start`→text→`activity_end`（ユーザー音声なし）。他手段があれば優先検討
2. 親 Go 後実装。発火条件: セッション内にユーザー発話（または prior turn）がまだ無い＋無言タイマー満了
3. 会話後パスは I1 のまま（余計な activity を付けない）
4. `--idle_utterance_s` default **3.0**（未反映なら同時変更）
5. 短回帰: 初手 idle→first_audio／通常ユーザー発話ターン／talkover。VAD 350/250・図A・方式2 非破壊。Phase12 非改修

**スコープ外:** BGV、OBS、API end→first、リップ品質、server VAD、idle silent 品質

**Pass 基準:**
- [x] 設計が親承認済み
- [x] 初手無言で fire→first_audio
- [x] 会話後パス非回帰
- [x] talkover／通常ターン非破壊
- [x] default idle=3.0
- [x] 親向けサマリーのみ

**設計決定（2026-08-09 親 Go）:**
- 会話後: text のみ（I1）。activity を付けない
- 初手 v1（Fail・Revert 済）: `activity_start`→text→`activity_end`（PCM なし）→ Live 沈黙
- 初手 v2 **採用（候補A）:** 初手のみ `activity_start` → silent PCM ×`min_voice_blocks` → `activity_end` → text
- 会話後パスへ silent PCM／activity を漏らさない。server VAD／response_trigger／Phase12 改修禁止
- `--idle_utterance_s` default=3.0

**子報告要約（2026-08-09）:**
- 初手: `first_turn_prime=1` → silent×6 → end → text → first_audio / chunks=13
- 会話後: `first_turn_prime=0` / text のみ → first_audio 非回帰。talkover OK
- 主観 4t: T1/T2 無言→AI OK、T3–T4 発話後→AI OK

**親判定（2026-08-09）:**
- **Pass。** Keep = I1 + I1b 候補A。commit `bb0ef93` / tag `phase-i1-pass`。アイドル発話本線クローズ。
- 次本線: **B1 BGV 時計特定（調査のみ）**。OBS／API end→first は後続。

---

## Phase B1: BGV 時計特定（調査のみ・実装禁止）

**目的:** BGV↔M0 FG の顔位置・サイズ・向きが徐々にズレる問題について、**まず BGV が今どの時計で進んでいるかを実コード／実ログで一つに確定する。** 修正実装はしない。

**前提:**
- 音声↔M0 は `played_audio_ms` SSOT で同期済
- ズレは BGV↔M0 FG。ターン開始でリセット想定
- 資料: ユーザー手元「新チャット引継ぎ資料（ローカル版 BGV・M0同期ズレ解消）」＋本節

**スコープ（調査のみ）:**
1. 実コードで BGV 進行時計を **必ず一つに確定**（推測禁止）  
   候補: `wall` / `chunk local` / `playlist absolute` / `played_audio_ms`／他なら明記
2. 根拠: ファイル・関数名・式・（可能なら）ログ引用パス。`bg_frame_idx` / `bg_start_ms` / playlist の関係を表にする
3. M0（`played_audio_ms` 系）との差・ズレが蓄積しうる理由
4. 修正方針案のみ（実装・diff 禁止）。資料の同期候補は未決のまま列挙可  
   - played_audio_ms→bg_frame_idx 直接  
   - BGV 側 hold/drop（**口／FG frame drop ではない**。BGV 側の可否は時計確定後に親判断）  
   - 微小速度補正

**スコープ外（B1 禁止）:**
- いかなる同期修正の実装・「300ms ずらせば直る」決め打ち
- 口形 frame drop、音声先行 enqueue、ジッタ延長で隠し、リップ品質本線化、N↑、Silero
- OBS 制御、API end→first、VAD／アイドル発話の再設計
- Phase12 idle silent 品質チューニング

**参照起点（子が実在パスを特定）:**
- M1: `run_mic_input_obs_realtime_session_loop.py` / audio_chunk_player（`played_audio_ms`・ジッタ）
- M0: `tools/run_chunk.py` / `render_core.py`（pose/mouth/expr `t_ms`）
- M3.5: `m3_5/bg_scheduler.py` / `compositor_direct.py` / `run_virtualcam_persistent.py` 等（`bg_frame_idx`・`bg_start_ms`・playlist）

**Pass 基準:**
- [x] BGV 時計を一つに確定（根拠付き）
- [x] M0 時計との差分説明（なぜ徐々ズレうるか）
- [x] 修正方針案（未決列挙可・採用は親）。実装なし
- [x] 親向けサマリーのみ（diff/ログ全文禁止）

**子報告要約（2026-08-09）:**
- Live BGV 時計 = **virtualcam FPS 順次デコード**（毎ループ `cap.read()` → `sleep_until_next_frame`）。`played_*` 非参照。wall ペース。
- FG = `played_audio_ms` → `target_frame`。`bg_frame_idx`/`bg_start_ms`/playlist は Live 未配線（M3.5 offline のみ）。
- 蓄積点: `IDLE_BG_ADVANCE` で非 PLAYING 中も BG 進行・FG 停止。ターン開始は FG sync_meta 更新のみで BG `VideoCapture` はリセットしない。
- コード変更なし。

**親判定（2026-08-09）:**
- **Pass。** 時計確定を受理。
- **IDLE_BG_ADVANCE は単純廃止しない**（Phase12/14 意図的 Keep。待機 BGV 固着の再発リスク）。
- 次=**B2**: ズレ定量→方式選択材料。PLAYING 中は `played_audio_ms→BG frame` 寄せを第一候補として検討。M3.5 playlist 丸ごと移植禁止。実装修正は B3（親承認後）。

---

## Phase B2: BGV↔audio_ms ズレ定量＋方式選択材料

**目的:** Live 本線で「BG 暗黙 frame」と `audio_ms` の同時系列を最小観測し、REBUFFERING／ターン境界での Δ 蓄積を定量する。方式は親が決める。**本格同期修正の実装はしない**（観測ログのみ可）。

**前提（B1 確定）:**
- BG = virtualcam FPS 順次（wall ペース）。FG = `played_audio_ms`
- `IDLE_BG_ADVANCE` 単純廃止禁止（待機中 BGV 維持が Keep）
- M3.5 offline `BgScheduler`/playlist の Live 丸ごと移植禁止

**スコープ:**
1. 挙動不変の最小観測ログ（例: 同時刻の `audio_ms`／推定 BG frame or read 回数／player state）
2. REBUFFERING・ターン境界・定常 PLAYING での Δ(bg, audio_ms) 定量表
3. 方式比較材料（実装せず提案のみ）:
   - **第一候補方向:** PLAYING 中 `played_audio_ms → BG frame` 寄せ
   - BGV 側 hold/drop（口／FG drop ではない。IDLE_BG_ADVANCE との共存設計を含める）
   - 微小速度補正
4. 親が B3 方式を選べる結論（推奨1つ＋棄却理由）

**スコープ外:**
- 同期本実装、300ms 決め打ち、口形捨て、ジッタ延長隠し、N↑、リップ品質、OBS、API end→first
- IDLE_BG_ADVANCE の無条件削除、playlist 移植

**Pass 基準:**
- [x] Δ 定量表（区間・条件付き）
- [x] 方式比較と推奨（親決定用）。本実装なし
- [x] IDLE_BG_ADVANCE／待機 BGV への影響を明記
- [x] 親向けサマリーのみ

**子報告要約（2026-08-09）:**
- 主因: 非 PLAYING 中 IDLE_BG_ADVANCE で BG 進行＋ターンで BG 非リセット。定常 PLAYING は共進で Δ≈0。
- 推奨 A: PLAYING 中のみ `played_audio_ms→BG frame`。IDLE_BG_ADVANCE 維持。速度補正は主手段棄却。
- Keep: 観測 `[B2_OBS]`＋`phase_b2_bg_delta_quant.py`（挙動変更なし）。

**親判定（2026-08-09）:**
- **Pass。** 方式 **A を採用** → B3 実装 Go。
- IDLE_BG_ADVANCE 維持。playlist／微小速度補正は入れない。hold/drop は A の実装手段として可。

---

## Phase B3: PLAYING 中 `played_audio_ms→BG frame` 実装

**目的:** PLAYING 中だけ BG を `played_audio_ms`（＋必要なら loop）で決め、REB／ターン復帰で audio に再ロックする。非 PLAYING は現行 `IDLE_BG_ADVANCE` 維持。

**方式（親確定）:**
- PLAYING: `played_audio_ms → BG frame`（loop 可）
- 非 PLAYING: 順次 `cap.read()` 継続（IDLE_BG_ADVANCE Keep）
- 禁止: playlist 移植、速度補正を主手段、口／FG drop、ジッタ延長隠し、300ms 決め打ち、IDLE_BG_ADVANCE 廃止

**スコープ:**
1. `run_virtualcam_persistent.py` に最小実装
2. REB／ターン復帰で audio に再ロック（持ち越し Δ を切る）
3. 既存 `[B2_OBS]` または同等で Before/After Δ 改善を示す
4. 短回帰: 待機 BGV が固着しない／方式2・図A・N=2・`--no-fast_inmemory`・品質凍結 Keep 非破壊
5. 主観またはログで顔位置ズレ改善（可能な範囲）

**Pass 基準:**
- [x] PLAYING 中 BG が audio_ms に追従（ログ根拠）
- [x] 非 PLAYING で IDLE_BG_ADVANCE 維持（待機固着なし）
- [x] REB／ターン後の持ち越し Δ が改善
- [x] 短回帰・Keep 非破壊
- [x] 親向けサマリーのみ

**子報告要約（2026-08-09）:**
- 方式 A: PLAYING=`audio→BG`（相対ロック＋seek）、非 PLAYING=順次／IDLE_BG_ADVANCE。`[B3_BG_RELOCK]`。
- selfcheck PASS。持ち越し Δ 切断を確認。talkover API 本線は未／割り込み主観で非破壊。
- 主観: 全体は顔位置適合改善。Turn2 で上下ズレ時間帯あり → `bg_mode=audio` なのに `bg_pos` 固定（FG/audio 進行）をログで説明可能。

**親判定（2026-08-09）:**
- **Pass-with-followup。** Keep = B3 本体。
- 次=**B3hf**: playback_state 単一読取で BG/FG 共通化、UNKNOWN 時 a_ms 固着防止、必要なら seek 実フレーム検証。pose.json 切り分けは Hotfix 後の再主観。
- UTF-16 ログは定量ツール側の追従を任意（本線外でも可）。

---

## Phase B3hf: BG 固着／playback_state 読取競合 Hotfix

**目的:** PLAYING 中に `bg_mode=audio` なのに `bg_pos` が固まり FG だけ進む区間を潰す。方式 A・IDLE_BG_ADVANCE は維持。

**疑い（主観ログ根拠）:**
- Turn2: RELOCK 後〜REB 前まで `bg_pos` 固定・`audio_ms` 進行 → 読取競合／UNKNOWN 固着／seek 失敗が第一候補
- pose.json 単独より B3 実装側を先に直す

**スコープ:**
1. playback_state（または同等）の **単一読取**で BG/FG が同じ `audio_ms` を使う
2. UNKNOWN 瞬断時の `a_ms` 固着防止（誤って BG を止め続けない）
3. 必要なら seek 後の実フレーム検証（失敗時のフォールバックをログ付きで）
4. Before/After: 同型主観または `[B2_OBS]` で `bg_mode=audio` 中の `bg_pos` 停滞区間が消える／短縮
5. IDLE_BG_ADVANCE・方式2・図A・品質凍結 Keep 非破壊

**スコープ外:** playlist、速度補正主手段、口／FG drop、ジッタ延長、pose 本線化、OBS

**Pass 基準:**
- [x] 固着メカニズムを特定または有力仮説を閉じる（ログ根拠）
- [x] Hotfix 実装＋`bg_pos` 停滞の改善根拠 — **T1 audio 中停滞は解消。T2 先頭停滞は残**
- [x] 非 PLAYING／IDLE_BG_ADVANCE 非破壊
- [x] 親向けサマリー（再主観依頼の要否を明記）

**子報告要約（2026-08-10）:**
- 原因: playback_state 二重読取。BG が None/UNKNOWN で a_ms を RELOCK 値に固着、FG だけ再読取で進行。
- Fix: 1 tick 1 スナップショット＋last-good PLAYING／seek 検証。selfcheck stall 解消。
- 主観: T1 停滞消えた。T2 先頭は `bg_mode=audio` で bg_pos 固定が残（≈2.4–3.4s）。SEEK_FAIL=0。待ち時間ズレは境界別件の示唆。

**親判定（2026-08-10）:**
- **Pass-with-followup。** Keep = B3hf（二重読取閉鎖は有効）。Fail にはしない。
- 次=**B3hf2**: sync_meta も含め BG/FG resolve 1回／診断ログ（a_ms_bg/desired/bg_pos/a_ms_fg）／T2 先頭固着閉鎖。pose 切り分けはその後。待ち時間（T1→T2 seq なし PLAYING のまま）は同 Phase で切り分けメモ可・本線は T2 先頭固着。

---

## Phase B3hf2: Turn 先頭 bg_pos 固着／境界スナップショット

**目的:** Turn 開始直後に `bg_mode=audio` なのに `bg_pos` が数秒固定する残件を閉じる。B3hf の 1-tick snapshot は維持。

**スコープ:**
1. `playback_state` だけでなく **sync_meta も BG/FG 単一スナップショット**（resolve 1回）
2. 診断ログ: `a_ms_bg` / `desired` / `bg_pos` / `a_ms_fg`（または同等）を併記し分岐を閉じる
3. T2 先頭固着の Before/After（実ログまたは再現ハーネス）
4. T1→T2 待ちで PLAYING のまま `reason=turn` RELOCK する場合の影響を切り分けメモ（本線は先頭固着。別チケット化してよい）
5. IDLE_BG_ADVANCE・方式 A・品質凍結 Keep 非破壊

**スコープ外:** playlist、速度補正主手段、口／FG drop、ジッタ延長、IDLE 廃止、OBS、pose 本線化（切り分けは Hotfix 後）

**Pass 基準:**
- [x] T2（または同型）先頭の bg_pos 停滞が解消／大幅短縮（ログ根拠）
- [x] 診断ログで原因分岐が閉じている
- [x] 短回帰・IDLE_BG_ADVANCE 非破壊
- [x] 再主観要否を明記

**子報告要約（2026-08-10）:**
- 主因: `lock_audio_ms=0` falsy（`or a_ms` で毎 tick 潰れ → desired=lock_bg 固定）。`is not None` で修正。
- sync_meta adopt→resolve 1回共用。`[B3hf2_SNAP]`。selfcheck stall 解消。B3/B3hf selfcheck PASS。
- 主観: T2 先頭固着クローズ（SNAP一致・追従）。**T2 上下ズレは残**（同期分岐型ではない）。待ち時間ズレは本測未再現→バックログ。

**親判定（2026-08-10）:**
- **Pass。** Keep = B3hf2。BGV runtime 同期本線（B1–B3hf2）クローズ可。
- 次=**B4** pose／幾何切り分け（分析のみ）。OBS は B4 で A（または runtime でない）確認後に着手可（Colab 完了待ち不要）。

---

## Phase B4: T2 残ズレ — pose／幾何切り分け（分析のみ）

**目的:** 残る T2 上下ズレについて、主因を **A/B/C の一つに確定**する。実装修正・Colab 改修はしない。

**前提:**
- BGV runtime 同期（方式 A＋二重読取＋falsy-0）は閉じた前提
- 対象主観ログ例: `sess_phase11_subj_20260810_215344`（残ズレ帯）
- 待ち時間 reason=turn RELOCK ズレはバックログ（本線外）

**スコープ（分析のみ）:**
1. 残ズレ帯の `audio_ms`／`bg_pos` と、当該 BGV フレーム顔位置 vs M0／`pose.json` を照合
2. 主因を次の **一つ**に確定:
   - **A)** `pose.json`（ETL 資産）ずれ
   - **B)** M0 適用／幾何変換側
   - **C)** なお runtime 残
3. 根拠表（ファイル・フレーム・数値）。推測で実装提案しない
4. A 確定時: 後続は資産再生成→差替検証（本 Phase ではやらない）。B/C なら親が次手再定義

**スコープ外:**
- 実装修正、Colab スクリプト改善（別途進行・Cursor 本線外）
- playlist／速度補正／口 FG drop／ジッタ／IDLE 廃止、OBS 実装（B4 判定後）

**Pass 基準:**
- [x] A/B/C を一つに確定（根拠付き）
- [x] 残ズレ帯の照合表
- [x] 次手提案 3 行（実装しない）
- [x] コード変更なしが原則

**子報告要約（2026-08-10）:**
- **B 確定**（M0 適用／pose インデックス）。A 否定（pose[i]↔BGV i 整合）。C 否定（B3hf2 sync 維持）。
- T2: BGV=`bg_pos=274+audio/40` なのに M0 は turn ローカル `pose[audio/40]`。`p_use.ty−p_bg.ty` absmean≈41.5。

**親判定（2026-08-10）:**
- **Pass（分析）。** 主因 B。
- 次=**B5** pose 適用修正。資産再生成は本因対応にしない。OBS は **B5 後**。待ち時間 RELOCK ズレはバックログ。

---

## Phase B5: pose スライス時計を BGV 継続 index へ結ぶ

**目的:** turn ローカル `t_ms=0` 起点の pose 適用をやめ、表示中 BGV（`bg_pos` / `frame_offset` 相当の絶対 index／絶対 t_ms）と pose を一致させ、T2 上下ズレを解消する。

**前提（B4）:**
- ETL `pose.json` 資産そのものは主因ではない（A 否定）
- BGV runtime sync は閉じた前提（C 否定・方式 A Keep）
- Colab／pose 再生成は本因対応にしない

**スコープ:**
1. 実コードで「誰が turn ローカル pose スライスを切っているか」を特定（M0 / session_loop / virtualcam の適用点）
2. **最小修正:** pose 参照を BGV 継続 index（または等価な絶対 t_ms）へ結ぶ。等価なら親承認可能な別手段可
3. Before/After: T2 帯で `pose_i ≈ bg_pos`（または ty 差が主観帯で縮小）をログ／数値で示す
4. 短回帰: 方式2／図A／N=2／`--no-fast_inmemory`／IDLE_BG_ADVANCE／B3 sync Keep 非破壊
5. 主観: T2 上下ズレ改善（親または子）

**スコープ外:**
- pose 資産のフル再生成を本因対応にする、Colab 改修、OBS 実装
- playlist／速度補正／口 FG drop／ジッタ延長／IDLE 廃止
- 待ち時間 RELOCK 別件の本線化

**Pass 基準:**
- [x] 適用点特定＋修正（最小）
- [x] T2 定量改善（pose↔bg 一致または ty 差縮小）— ideal lock で ty absmean 0
- [x] 短回帰・Keep 非破壊
- [ ] 主観で T2 残ズレ改善 → **Fail**（悪化。方式は正しい）
- [x] 親向けサマリーのみ

**子報告要約（2026-08-11）:**
- 方式: `bg_cursor.json` → turn 初回 `pose_base_frame` → pose のみ絶対 t_ms。mouth は turn 局所のまま。
- 定量: T2 ideal lock で ty 差 0。selfcheck 群 PASS。
- 主観 Fail（232331／232453）: T1 で idle 初回 freeze が RELOCK と恒常 Δ≈−27；T4 で `bg_cursor=missing`→`pose_base=0`（gap 数百）。T2/T3 の turn RELOCK 時は gap≈−2 で方向正しい。

**親判定（2026-08-11）:**
- **主観 Fail／方式 Keep。** 正しい設計＝pose も BGV 継続絶対 index。悪化は snapshot／missing→0 の運用バグ。
- 次=**B5hf**（下記）。方式破棄しない。検証不能時のみ B5 一時 Revert 可（親指示時）。
- OBS・Colab・資産再生成は今やらない。

---

## Phase B5hf: pose_base snapshot／missing→0 Hotfix

**目的:** B5 方式（pose＝BGV 継続絶対 index）を維持したまま、誤 `pose_base` 固定を潰し主観の上下ズレ悪化を戻す／改善する。

**スコープ:**
1. **cursor 欠落時 `pose_base=0` 禁止** — retry／last-good／失敗時は turn ローカルへ**明示**フォールバック（黙って 0 にしない）
2. **T1:** idle 初回即 freeze やめ、PLAYING／RELOCK 系の `ideal_base`（≈`bg − audio/step`）へ寄せる（または等価）
3. 回帰: 主観再測＋ターンごと `|B5_POSE_BASE − 直後 RELOCK bg|` を定量（数フレーム以内を目標）
4. Keep: 方式 A／IDLE_BG_ADVANCE／B3hf2／図A／N=2／`--no-fast_inmemory`／品質凍結。mouth は turn 局所のまま

**スコープ外:** 方式破棄、OBS、Colab／資産再生成、playlist／速度補正／口 FG drop／ジッタ延長／IDLE 廃止

**Pass 基準:**
- [x] missing→0 経路が閉じている（ログ根拠）
- [x] T1 の恒常 Δ（idle freeze vs RELOCK）が解消／大幅縮小
- [x] ターンごと |POSE_BASE−RELOCK| 定量表
- [x] 主観: 前 B5 比で悪化なし／T2 残ズレ改善 — T1/T2/T4 OK、**T3 残**
- [x] 短回帰・Keep 非破壊

**子報告要約（2026-08-11）:**
- missing→0 禁止（retry／last-good／`turn_local`）。`ok_audio` で ideal_base freeze。cursor に audio_ms／ideal_base 追加。
- 主観 162517: T1/T2/T4 顔位置ほぼ一致。T3 のみ大ズレ。|gap| T1/T2/T4≈0–4、**T3≈156**（pose_base=301 vs RELOCK ideal=457）。
- T3 根因: 前ターン PLAYING のまま新ターンが旧 cursor を `ok_audio` freeze → 後の enter_playing RELOCK と恒常Δ。

**親判定（2026-08-11）:**
- **Pass-with-defer。** Keep = B5hf。次=**B5hf2**（ターン境界の誤 freeze）。方式破棄しない。OBS・資産再生成はまだ不要。

---

## Phase B5hf2: ターン境界の誤 pose_base freeze

**目的:** 前ターン PLAYING 残留 cursor を新ターンで即 `ok_audio` freeze しない。新 fo の RELOCK／整合後にだけ絶対 `pose_base` を固定する。

**スコープ:**
1. `ok_audio` freeze は **当ターン fo と cursor／RELOCK が整合した後のみ**（cursor に fo 付与、または fo↑後は当面 seq／provisional `turn_local`）
2. ターン開始後、新 fo の `enter_playing`／`turn` RELOCK 前は freeze 禁止（provisional turn_local 維持）
3. 短回帰＋主観: T3 相当（待ち短く前ターン PLAYING 残留）＋ BGV 上下大振幅帯
4. Keep: 方式 A／IDLE_BG_ADVANCE／B3hf2／図A／N=2／`--no-fast_inmemory`／mouth turn 局所／B5 絶対 index 方式／B5hf missing→0 禁止

**スコープ外:** 方式破棄、OBS、Colab／資産再生成、playlist／速度補正／口 FG drop／ジッタ／IDLE 廃止

**Pass 基準:**
- [x] T3 型 |POSE_BASE−RELOCK| が数フレーム級（ログ）
- [x] T1/T2/T4 非回帰
- [x] 主観で T3 大ズレ改善（親再測可）
- [x] Keep 非破壊

**子報告要約（2026-08-11）:**
- cursor に `frame_offset`。`ok_audio` freeze は fo 一致時のみ。不一致は `fo_wait` provisional。
- selfcheck: T3 指紋 |gap| 156→0。主観 164529: T1–T4 OK。T3 大ズレ閉鎖。T2 高速上下で数フレーム遅れ気味（|gap|≈4、必須 Hotfix なし）。

**親判定（2026-08-11）:**
- **Pass-with-defer（Bライン運用 Keep）。** B5hf2 まで合格。仕上げは Colab/新資産後に再開可。
- 次本線=**OBS 制御（O1→O2→O3）**。

---

## Phase B6: 合成瞬間 display_bg↔pose Δ（調査のみ・実装禁止）

**目的:** 再開条件「ズレ再発」で B 仕上げに入る。B 全面再オープンではない。高速上下で、**合成瞬間**の表示 BGV 枚（`display_bg_idx`）と pose/M0 枚（`pose_idx`）の Δ を測る。オフセット実装は親が Δ を見てから。

**再開前提（ユーザー確定 2026-08-23）:**
1. 最優先 = BGV顔位置 vs M0顔位置（Y）。口−音は別チケット
2. JP と EN の両方
3. 今は代表 BGV 1本。後で複数ランダムループ。1本専用オフセット禁止。常時「表示枚目=pose枚目」
4. Colab しない。Colab pose は横の微細用。資産の上下が大きく違う問題ではない
5. pose だけ先送り禁止（体と頭が離れる）。オフセットするなら表示 BGV と pose を同じ index のまま

**設計 SSOT（ユーザー）:**
- BGV N枚目 → pose.json[N]（40ms）→ M0 も N。`audio_ms` が選ぶ枚は同じ N であるべき
- 同じ N 同士で目視ズレ → pose/貼り位置（今は第一仮説にしない）
- Live の上下追従遅れ → 合成瞬間に BGV枚 ≠ pose/M0枚 が本命候補。`pose.json` を先に直さない
- ユーザーは **仮説2（idle/ターン境で BGV だけ進行）** を厚く見る。計測項目は変えない
- Δ>0 → 枚を合わせる（方式C）。Δ=0 → 貼り位置

**相談確定（初手・守る）:**
- 「`audio_ms` がカウンター／OS遅延」は相対 Y ズレの第一因にしない（同じ時計なら相対は保つ）
- 優先度2の +40〜80ms を初手実装にしない（B1 が禁止した決め打ち）
- B3 Keep が Live で生きているかを先に見る（PLAYING 中 `played_audio_ms→BG frame`）

**スコープ（調査のみ）:**
1. B3 Keep が Live で生きているか（PLAYING 中 BG が `played_audio_ms` で選ばれているか。死んでいればその根拠）
2. 高速上下帯の合成瞬間で `display_bg_idx` と `pose_idx` の Δ 表（JP + EN、代表 BGV 1本）
3. 仮説2を厚く見るため、idle/ターン境の行を表に分ける（計測式は同じ）
4. 判定材料のみ: Δ が 1–3 なら遅れ側を同じ枚に合わせる候補／Δ=0 なら貼り位置候補。実装しない

**スコープ外（B6 禁止）:**
- いかなる同期／オフセット／pose 先送りの実装
- `audio_ms` 全体 +40〜80、ジッタ延長、口 frame drop、音声先行 enqueue
- B 全面再設計、方式 A／pose=絶対 index／IDLE_BG_ADVANCE 破棄
- Colab、新 pose 再生成、多 BGV、1本専用オフセット
- N↑、図A破壊、本番 prompts 編集、session_loop で Zoom 受信ミックス
- `docs/PROGRESS.md` 編集

**Pass 基準:**
- [x] B3 Keep 生死を根拠付きで一つに
- [x] JP + EN、高速上下、合成瞬間 Δ 表（idle/ターン境を分けてよい）
- [x] Δ の代表値（中央／最大／境での符号）と「枚合わせ候補 vs 貼り候補」1行
- [x] コード変更なし（観測ログ追加のみ可。挙動不変）
- [x] 親向けサマリーのみ（diff／ログ全文禁止）

**子報告要約（2026-08-23）:**
- B3 Keep **生き**。PLAYING 中 `_b3_desired_bg_frame` → `_read_bg_at_frame`（`bg_mode=audio`）。JP/EN とも `[B3_BG_RELOCK]` と `[B3hf2_SNAP] a_ms_bg=a_ms_fg / desired=bg_pos`
- Δ=display_bg_idx−pose_idx（+ = BG進み）。定常 PLAYING: JP 中央0 最大11 / EN 中央1 最大275。高速上下: JP 0/11 / EN 2/275
- idle境: JP 中央4 最大456 / EN 50/696。ターン境: JP 263/626 / EN 18/883。符号はすべて BG進み
- 結論: **枚合わせ候補**。仮説2が厚い。観測 `[B6_DELTA]` は挙動不変（virtualcam / step1 + 集計 `phase_b6_delta_quant.py`）

**親判定（2026-08-23）:**
- **Pass。** 表採用。方式 **C** 採用（境で進んだ BG を遅れ側 pose/M0 と同じ枚へ）。
- 出さない: pose 先送り／IDLE_BG_ADVANCE 廃止／`audio_ms` オフセット／pose.json 先修正。B3 Keep。`[B6_DELTA]` Keep 可
- EN 定常 PLAYING 最大275は境漏れ候補。次=**B7** で境揃え後に残るか見る。

---

## Phase B7: 境で進んだ BG を pose/M0 と同じ枚へ（方式C）

**目的:** idle/ターン境で BGV だけ進んだ Δ を、**表示 BG を遅れ側の pose/M0 枚に戻す**ことで閉じる。pose は先送りしない。同じ N のまま揃える。

**方式（親確定）:**
- 方式 C: 境イベント（idle入り／idle明け／ターン開始／enter_playing・RELOCK）で `display_bg_idx = pose_idx`（進んだ BG を戻す）
- PLAYING 中は B3 Keep（`played_audio_ms→BG frame`）
- 非 PLAYING の IDLE_BG_ADVANCE（待機モーション）は廃止しない。毎 idle tick で BG を pose に吸い付けて待機 BGV を固着させない
- pose＝BGV 絶対 index Keep。1本専用オフセット禁止

**スコープ:**
1. 境での最小実装（表示 BG を pose/M0 と同じ枚へ）。適用点は子が特定（合成 tick または BG 選択）
2. After を B6 と同じ表で出す（JP+EN、同じ Δ 式、同じ区間分け）。`[B6_DELTA]` 再利用
3. EN 定常 PLAYING 最大 Δ が境揃え後に残るか（漏れなら境分類の再掲のみ。勝手に第二手法を足さない）
4. 短回帰: 待機 BGV 固着なし／B3 生き／方式2・図A・N=2・`--no-fast_inmemory`・品質凍結 Keep 非破壊
5. 主観: 境と高速上下で BGV顔 vs M0顔（Y）。口−音は見ない

**スコープ外（B7 禁止）:**
- pose 先送り、IDLE_BG_ADVANCE 廃止、`audio_ms` +40〜80／全体オフセット、pose.json 先修正
- 口 frame drop、音声先行 enqueue、ジッタ延長、N↑、図A破壊
- Colab、多 BGV、1本専用オフセット、B 全面再設計
- 本番 prompts、session_loop Zoom ミックス、`docs/PROGRESS.md` 編集

**Pass 基準:**
- [x] 境（idle / ターン）の Δ 中央が数フレーム級へ縮小（Before は B6 表）。最大は defer
- [x] 定常 PLAYING が 0〜1 近傍を維持。EN PLAYING 最大の残否を明記 — **消えた**（275→1）
- [x] IDLE_BG_ADVANCE 維持（待機 BGV が止まらない）
- [x] B3 Keep 維持（PLAYING 中 `bg_mode=audio`）
- [x] 短回帰・Keep 非破壊。親向けサマリーのみ
- [x] 主観: JP 顔Y解消＋ EN `sess_en_live1_subj_20260824_140931` 音声後4t 一致

**子報告要約（2026-08-24）:**
- 適用: `run_virtualcam_persistent.py` の BG 選択＋合成 tick。境は idle入り / fo↑ターン開始 / enter_playing・turn RELOCK のみ。`display_bg_idx=pose_idx`。pose 非移動
- After: 定常 PLAYING JP/EN 中央0 最大1。高速上下 中央0 最大1。JP ターン境 中央0 最大7。EN ターン境 中央0 最大131。idle境 JP 中央0 最大115 / EN 中央5 最大116
- IDLE 固着なし（境後 seq 進行。毎 tick 吸い付けなし）。B3 生き。Revert 悪化なし
- 残: idle最大=起動 BUFFERING（初回 enter_playing 前）。EN ターン最大=turn_local→absolute 窓。第二手法なし
- 変更: `run_virtualcam_persistent.py` / `phase_b7_boundary_snap_selfcheck.py`
- JP 主観ログ Tee 不発（`134238` は rss のみ）。判定は手元主観＋無人定量＋ EN 主観ログ

**親判定（2026-08-24）:**
- **Pass-with-defer。** 方式C Keep。②（BGV顔Y vs M0顔Y）クローズ。B8／第二手法なし
- Fail/Revert にしない（冒頭無反応＋ズレは T1 実PCMまで idle_silent＋IDLE_BG_ADVANCE。enter_playing で BG を pose へ戻す）
- 開かない: 貼り位置／口−音／Colab／pose.json／`audio_ms` オフセット
- 次本線=**V1**（2026-08-25 着手）。commit/tag `phase-b7-pass`（`813c641`）＋ `main` FF は **完了**（2026-08-25）

---

## Phase V1: Live 声 Kore 固定

**目的:** Live 本番の声を女性 prebuilt **Kore** に一本化する。prompt に「女性」と書くだけでは足りない。`LiveConnectConfig.speech_config` で固定する。

**確定事実:**
- 本番 = `run_mic_input_obs_realtime_session_loop.py` の `_build_live_config`
- 現状 `speech_config` 未設定 → 声が混在（Live 未指定の既定は Puck＝男性）
- JP/EN は同じ Live 接続。`if language` 禁止。`language_code` の JP/EN 分岐も出さない（声だけ固定）
- 非 Live TTS 既定は Kore。公式 Live 例も Kore。**声名は Kore 固定**（Aoede 等の試聴・A/B・CLI 切替は本 Phase 外）
- Kore がこの model（既定 `gemini-3.1-flash-live-preview`）で拒否されたときだけ 1 行で止めて親へ。30 声を漁らない

**スコープ:**
1. `_build_live_config` の両分岐（tools あり/なし）に  
   `speech_config=SpeechConfig(voice_config=VoiceConfig(prebuilt_voice_config=PrebuiltVoiceConfig(voice_name="Kore")))`
2. 既存 `[session_loop][live_config]` に `voice_name=Kore` を出す
3. 本番経路だけ。死んでいる probe / worker の LiveConnectConfig は触らない（まだ Live 音声を出しているなら同じ Kore。推測で広げない）
4. `--voice_name` CLI は作らない（一本化＝固定）

**スコープ外（V1 禁止）:**
- prompt / prompts_en / JP prompts 編集（希望順②）
- B 再開、貼り、口−音、N↑、ジッタ延長、音声先行 enqueue、session_loop Zoom ミックス、二重 Live
- 言語 if、Puck 残置、声のランダム、Aoede A/B
- `docs/PROGRESS.md` 編集

**Pass 基準:**
- [x] ログに `voice_name`（当初 Kore。Keep は **Aoede**）＋ `voice_wire` / `speech_setup`
- [x] 主観: EN 女性。JP は中性として同一 Aoede の言語差を受容（これ以上の声漁り・prompt 女性化は②）
- [x] Keep 非破壊: 方式2・図A・N=2・`--no-fast_inmemory`・jitter 300/240・silence 350・B7 方式C・B3
- [x] 親向けサマリーのみ。追加 A/B・CLI・言語 if なし

**子報告要約（2026-08-25〜26）:**
- `_build_live_config` 両分岐に `speech_config`。本番は `--inline_emo_tag_mode` のため tools なし。probe / worker / `--voice_name` CLI 未追加
- 初手 Kore は connect OK だが、google-genai 2.10.0 mldev が snake_case で送り Live が無視 → Puck 既定のまま。`t_live_speech_config` を camelCase alias dump
- Kore は wire 到達後も JP 主観が男性 → **Aoede 1本**（A/B・30声漁りではない）
- オペレーター主観: EN `134218` 女性。JP `134051` / `134121` 中性。同一 Aoede の言語差として受容
- 変更: `run_mic_input_obs_realtime_session_loop.py` のみ。Keep All は親（commit / tag）

**親判定（2026-08-26）:**
- **Pass-with-note。** 声一本化は成立。Kore 名は Keep できない
- Keep = prebuilt **Aoede**（両分岐）＋ camelCase wire。Puck 既定に戻さない。`--voice_name` CLI なし。JP/EN 同じ接続。`language_code` / `if language` なし
- 出さない: 追加の声 A/B、CLI、JP/EN 言語 if、prompt 編集、B/O 再開
- 次本線=**P1**（2026-08-26 着手）。Keep All（commit / tag `phase-v1-pass`）は親実施済。`main` FF 済
- Keep All（commit / tag `phase-v1-pass`）は **親が実施**。子は commit / tag / Keep しない

---

## Phase P1: EN 本番システムプロンプト差し替え＋テスト

**目的:** 本番 EN の system prompt を通常／バトル 2 系統の `--prompt_dir` に分け、割り込み／主導権定型を EN dir 横の英語ファイルから読む。Studio 検証済文面はバトル正。要約・改作しない。

**確定事実（再調査で覆すな）:**
- 本番 EN = `--prompt_dir configs/prompts_en`。長さ SSOT は今 `00_base` の "Keep replies short, about one sentence."
- loader は dir 内を全部連結する → **同じ dir に 20 と 30 の長さ方針を両方書くな**。切替は `--prompt_dir` 2系統
- `prompts_en_dur` は DUR 検証用。本番例にしない。通常パスに残すな
- JP `configs/prompts` は無断上書き禁止
- `_build_battle_interrupt_prompt` と admin 定型は日本語の「短く／1文」。control は system 一文に負ける。主導権＝床取り（mute）。「短く話せ」は用途と逆
- `if language` 禁止。英語定型は **prompt_dir 横の同名ファイル**（JP dir は日本語のまま）
- Studio 文面 SSOT = `US_system_prompt_1.md`（Downloads 同名可）。**prompts_en_battle の 10/30**。通常 `00/20` に丸ごと載せるな
- Studio 自己対戦は文面の事前検証。M1 で二重 Live は出さない。Pass は本番 EN 1本＋人間/interrupt
- 「short, snappy」はテンポ。00_base の1文硬拘束ではない。バトル＝さえぎられるまで。few-shot は 2–4 文でよい
- V1 Keep（Aoede＋camelCase）は触るな。声を prompt で女性化しない
- 現行 `prompts_en/00_base` の emo_id 規則と「[emo:] を読み上げるな」「Never reply in Japanese」は残す。M1 は inline_emo 必須
- `[System: Phase/Action]` は既存 interrupt/control ファイルへ載せるだけ。session_loop に新プロトコルを足すな

**スコープ:**
1. `configs/prompts_en`: `00_base` から1文硬拘束を外す。`20_normal`＝1〜2文。`30_battle` は空のまま
2. 新 `configs/prompts_en_battle`: 同じ 00（1文なし）＋ Studio 原文を `_studio_source.md` にコピーしてから 10/30 へ分割。`20_normal` は空。`30`＝さえぎられるまで話してよい
3. 割り込み／主導権定型の英語ファイルを EN prompt_dir 横に置き、admin と session_loop ラッパは **今の prompt_dir から読む**。英語文面は床取り（短く話せ／1文で返せ、を書くな）
4. テスト（ローカル mic。Banana/Zoom 不要。Zoom で主導権 mute+interrupt は使うな）:
   - EN 通常 dir・必須3フラグ・Aoede Keep・2–3t: 英語で 1〜2文（DUR の 60s 化は Fail）
   - EN battle dir 短確認: 一文で終わらず、割り込みで切れる
   - 英語 interrupt が実際に飛ぶこと
5. V1 Keep・方式2・図A・N=2・`--no-fast_inmemory`・jitter 300/240・silence 350・B7 方式C 非破壊

**スコープ外（P1 禁止）:**
- JP prompts 編集、`prompts_en_dur` を本番化、`--no-skip` 本線化、I1 を長文装置化
- session_loop に language if、Aoede/camelCase 改変、B 再開、N↑、ジッタ延長、音声先行 enqueue、二重 Live、③ catalog
- Studio 文面の要約・改作・「もっと短く」、声の prompt 女性化
- `docs/PROGRESS.md` 編集。commit / tag / Keep All（親がやる）

**Pass 基準:**
- [x] 上のテスト＋ JP prompts 未変更＋ 通常/バトルが prompt_dir で切替
- [x] Studio 文面が battle 10/30 に載り、通常 00/20 に丸ごと入っていない
- [x] 親向けサマリーのみ。口 barge-in は既存 talkover 例外に接続（140322 Fail → 175716 Pass）

**子報告要約（2026-08-26〜27）:**
- 通常 dir: 20あり・30空。battle dir: 20空・30=Studio。同居なし。`_studio_source.md` は Downloads と SHA256 一致。emo は両 00 に残置
- interrupt/leadership は今の `--prompt_dir` から読む。JP dir に無いときは日本語 fallback。英語 wrap は飛ぶ（sidebar raw が JP でも Live へは EN）
- 無人: 通常 `212912` 1〜2文。battle `213855` 一文で終わらず＋管理 interrupt cut_in
- オペレータ通常: `133310` / `133646`（1〜2文。60s 化なし。かぶりは EN-LIVE1 観察・Gate にしない）
- battle `140322` は口で止まらない＝実装漏れ Fail。口 barge-in を既存 talkover `clear_queue` に接続（mute は切らない）
- 再主観 `175716`: 口で停止。`barge_in` playback_watch + mic_voice → `clear_queue:talkover_cut_in`。PLAYING 中 Δ 0±1。cut 後 BUFFERING の Δ は B 再開しない
- JP prompts / `prompts_en_dur` / Aoede wire 未変更。`if language` なし

**親判定（2026-08-27）:**
- **Pass-with-note。** 口 barge-in を既存 talkover 例外に接続。二重 InputStream は監視（本線化しない）
- Fail にしない: admin sidebar 既定 JP（Live wrap は EN）。先頭〜10s 無音＝接続待ち。かぶり気味。cut 後 BGV Δ
- 出さない: この子への追作業、再生中 mic の新経路、B 再開、ジッタ延長、主導権 Zoom、二重 Live、③④
- Keep All（commit / tag `phase-p1-pass`）は **親が実施**。子は commit / tag / Keep しない。`in/*.txt` は入れない。`main` FF 済。次=**E1**

---

## Phase P1b: EN battle システムプロンプト差し替え

**目的:** 本番 EN battle（`--prompt_dir configs/prompts_en_battle`）の本文を添付 `trash_talk_cat.txt.md` に差し替える。分割のみ。要約・改作しない。コードなし。

**作業ブランチ:** `feature/en-battle-prompt`（from `main` `e37893a`）。コード実装子は出さない。prompt 子のみ。

**確定事実（覆すな）:**
- loader は dir 内の番号ファイルを連結する → **20 と 30 に長さ方針を同居させるな**。20 は空のまま
- P1 Keep: `20` 空、`30`＝原則+few-shot、`10`＝persona/tone、`00`＝制約＋emo。JP fallback。口 barge-in＝talkover
- 更新本文 SSOT = `trash_talk_cat.txt.md`（SHA256 `6AD768BCA808465D2C4F291000CA2E7FD54A201CF483232EF3BF336724D1A919`）
- emo 参考 = `emo_id_20260910` の「（参考）」だけ。現行 `00` の `2_0`＝surprise は誤り。`x_0`（`1_1` 以外）は出させない
- YAML（`emo_id_to_expression.yaml`）はタグ後の顔マッピング。Live には渡らない。**今フェーズで YAML を直すな**
- `--inline_emo_tag_mode` が `[emo:…]` 冒頭を追加する。許可リストは `00` に残す
- 許可 emo_id のみ: `1_1` / `1_2` / `2_1` / `2_2` / `3_1` / `9_1`。`8_1` surprise は YAML が normal のため今は出させない。`2_0` を surprise と書くな
- 30 末尾に現行 **Keep talking until you are interrupted.** を残す（更新版本文に無い。落とすな）

**スコープ（子）:** `configs/prompts_en_battle/` の `00` / `10` / `30` のみ。`20` 空。40–80・interrupt/leadership・`_studio_source.md`・JP / `prompts_en` / yaml / session_loop は触るな

**スコープ外:** Zoom 主観（親／ユーザー。子 Gate にしない）。コード、ジッタ、N↑、二重 Live、④ docs、PROGRESS 編集、commit / tag

**Pass 基準:**
- [x] 分割が 10＝Role&Persona＋Tone&Style、30＝Principles 1–9＋Few-Shot＋until interrupted
- [x] emo 許可がロックどおり。`2_0` surprise なし。参考の全10系統を `00` に貼っていない
- [x] Keep 非破壊（P1 2系統 / V1 Aoede / 方式2 / 図A / N=2 / jitter 300/240 / silence 350 / B7 / E1b）
- [x] Zoom 主観は親（device 再クエリ後成立。番号ずれの初回は Fail にしない）

**子報告要約（2026-09-10）:**
- 変更は battle `00` / `10` / `30` のみ。`20` 空。SHA256 一致。few-shot 7例。until interrupted 残置
- 主観 134634 / 134744 / 134904 は mic=1=WebCamera・audio=15=CABLE In 16ch で `has_spoken=False`（番号ずれ。device 再クエリ Keep）
- 再クエリ後 141259（mic=8 USB / audio=23 ヘッドホン）4t 成立。Taxi Driver `[emo:2_1]`。本文一致
- 観察（P1b 外）: 初手 Live first PCM 遅延（送信後約22s）／ turn2 口閉じ 5–8s（`audio_ms=0` で前ターン閉じ口 FG）

**親判定（2026-09-10）:**
- **Pass-with-note。** 分割と emo ロックは成立。番号ずれは Keep（永久決め打ち禁止）の再確認であり Fail にしない
- 出さない: バースト専用処理、N↑、ジッタ延長、fast/slow、先行 enqueue、YAML 修正、B 再開
- 再発時の疑い順のみ記録: mouth 前線 → 到着順 enqueue 頭止め → 否定後に M0 N
- Keep All（commit / tag `phase-p1b-pass`）は **親が実施**。子はしない。`in/*.txt` は入れない。`main` マージは別依頼
- 次本線=なし（指名待ち）→ **L1**（2026-09-10 着手。計測のみ）

---

## Phase P1c: EN 通常（en_normal）コラボ prompt 差し替え

**目的:** 本番 EN 通常（`--prompt_dir configs/prompts_en`）の本文を添付 `cat_collab_college.txt.md` に差し替える。分割のみ。要約・改作しない。コードなし。10分 Live は Gate にしない。

**作業ブランチ:** `feature/battle-wall-clock` のまま。新ブランチ禁止。prompt 子のみ。コード実装子は出さない。

**確定事実（覆すな）:**
- P1 Keep: loader は dir 連結 → **20 と 30 に長さ方針を同居させるな**。`prompts_en`＝20あり30空。切替は `--prompt_dir`
- 添付 SSOT = `C:\Users\john\Downloads\cat_collab_college.txt.md`（SHA256 `36dd3862126f69b524e7ad15ec8d0a71867b09f0feba26edc8af97ff0a33ce81`）。猫側コラボ。要約・改作するな
- `college_calm` は相手役。使うな
- 通常の長さ = 添付 §5 Pacing（1–3文、相手にターンを譲る）。バトルの「さえぎられるまで」を 20 に入れるな
- 現行 `prompts_en/00` の emo 規則と「[emo:] を読み上げるな」「Never reply in Japanese」は残す。P1b の battle 許可リストへ寄せるな
- connect の SYSTEM 差し替え・text trigger 復活・`if language`・JP prompts・`prompts_en_battle`・YAML・session_loop は触るな
- 10分 Live は Keep 後 tip の任意。今の子に入れない

**スコープ（子）:**
1. 添付を `configs/prompts_en/_collab_source.md` にコピー（P1b の `_studio_source.md` と同型。SHA256 一致）
2. `00` は現行を残す（emo リストを battle に寄せない）
3. `10`＝添付のうち §5 Pacing 以外（Role & Persona … Tone & Style … Few-Shot）
4. `20`＝§5 Pacing のみ。`until interrupted` なし
5. `30` は空のまま。40–80・interrupt/leadership/`normal_conversation.txt` は触るな

**スコープ外（P1c 禁止）:**
- JP / `prompts_en_battle` / `prompts_en_dur` / YAML / session_loop / コード
- 10分 Gate、二重 Live、虐殺短文化、battle への同居
- connect の SYSTEM 差し替え、text trigger、`if language`
- `docs/PROGRESS.md` 編集。commit / tag / Keep All（親がやる）
- `in/*.txt`・logs を git に入れるな

**Pass 基準:**
- [x] `_collab_source.md` が添付と SHA256 一致
- [x] 分割が添付と対応。20 に `until interrupted` なし。30 空
- [x] `00` の emo と Never Japanese が現行のまま。battle 許可リストへ寄せていない
- [x] JP / `prompts_en_battle` 非触
- [x] 親向けサマリーのみ。10分 Live は Gate にしない

**子報告要約（2026-09-17）:**
- `_collab_source.md` / 添付 SHA256 `36dd3862126f69b524e7ad15ec8d0a71867b09f0feba26edc8af97ff0a33ce81` 一致
- `10`＝§5 以外（4 の次が 6）。`20`＝§5 Pacing のみ。`until interrupted` なし。`30` 空。`00` 現行（1_1/1_2/2_0/9_1/9_2）
- `college_calm` 未使用。JP / battle / YAML / session_loop 非触

**親判定（2026-09-17）:**
- **Pass-with-note。** 分割と SHA256 は言い切れた。10分 Live は Gate にしない
- Fail にしない: 作業ツリーの JP `last_minute_control.txt` 汚れ（P1c 対象外。Keep に入れない）
- 出さない: battle 同居、P1b emo 寄せ、コード、10分 Gate、main FF
- Keep All（`configs/prompts_en/_collab_source.md` / `10` / `20` ＋ PROGRESS。tag `phase-p1c-pass`）は **親が実施済**（`2e93fa6`）。`00`/`30` は差分なし。JP / battle / `in/*.txt`・logs は入れない。**main 未マージ**
- 次本線=なし。この親は閉じる。次候補＝Voizard OS（コードなし。ダメなら捨て）。10分 Live は任意（Gate にしない）

---

## Phase L1: 長話口閉じ計測（実装なし）

**目的:** 自己対戦の長話で「数秒〜5s 口閉じ、同ターン復旧、再発」をログ指紋に落とす。A/B と疑い順まで。実装しない。

**作業ブランチ:** 新ブランチ不要。コード変更禁止。計測子のみ。

**確定事実（覆すな）:**
- P1b Pass-with-note。虐殺（一方通行）は今は直さない。割り込み・主導権はこの子に混ぜない
- 141259 は初手バースト＋ clock/FG。自己対戦の長話は別指紋（同じターン内で復旧→再発）
- 図A: Live のドカン到着は想定内。バースト専用処理・N↑・ジッタ延長は第一手段にしない
- 疑い順: (1) mouth 前線 `wait_mouth` / coverage (2) 到着順 enqueue 頭止め `order_wait` / HOL (3) 上を否定してから M0 N（万能ではない）

**対象ログ（消すな・外出しから戻すな）:**
- 長話口閉じ: `logs/sess_en_live1_subj_20260910_162939.log`
- 長話口閉じ: `logs/sess_en_live1_subj_20260910_163855.log`
- 初手バースト対照: `logs/sess_en_live1_subj_20260910_141259.log`
- 短文・互いに被せ・口閉じなし対照: `logs/sess_en_live1_subj_20260910_143450.log`

**スコープ（子）:**
1. 主観をログ指紋へ
2. (A) 口閉じ＋音声継続（PLAYING なのに virtualcam `shown_fg` / `audio_ms` 停滞）か (B) 音声も途切れ（REBUFFERING / UNDERRUN）か。混在なら時系列
3. 141259 と同型か、長話側だけか
4. 疑い順 (1)→(2)→(3)。閉じられなければ「未閉じ」。推測実装を提案するな

**スコープ外:** session_loop / M0 / player / prompts / YAML / interrupt・leadership、N↑、ジッタ、バースト専用、先行 enqueue、frame drop、口形捨て、虐殺を短くする prompt、`--turns` 尺制御、IDLE 廃止、PROGRESS、commit / tag

**Pass 基準:**
- [x] 指紋が A/B（または混在）で閉じている
- [x] 疑い順の結論がログ根拠つき（未閉じ可）
- [x] 実装提案があっても親承認なしに書いてよいのは「次に測る1項目」まで。パッチ案・N↑案は出さない

**子報告要約（2026-09-10）:**
- 長話は **A**。冒頭だけ短い B。162939 は fo=567/744/951 で +3.0/+2.5/+2.0s 後復旧。163855 は fo=624 +7.9s 復旧、fo=861 は復旧なし（ターン全体 A）
- 再発は各長ターン開始 seam。同一 fo 中盤の二度 stall は VC 上なし。143450 の seam am=0 は +0.2s
- 141259 と A の clock/FG は共有。バースト HOL（ow=20820）と中盤 REB は 141259 だけ
- (1) wait_mouth 否定（A 中 max_wm=0）(2) order_wait/HOL 否定（長話 ow max=28）(3) M0 N 否定（pending 秒単位でも REB なし＝供給負けなら B）
- 次に測る1項目（未着手）: 各 A 区間の `enqueue_timeline_end_ms` vs VC `audio_ms`

**親判定（2026-09-10）:**
- **Pass-with-note。** 定番3否定 ≠ 原因不明。残りは VC 表示 clock（seam で `audio_ms=0` が追いつかない）
- 主観の「同ターン再発」は idle 連続が一息に聞こえるため。VC 上は長ターン開始 seam ごと
- 出さない: 実装子、N↑、ジッタ延長、バースト専用、虐殺短文化、次本線。指名なしに再測子も出さない
- Keep All（commit / tag `phase-l1-pass`）は **親が実施**。コード差分なし。`in/*.txt`・logs は入れない
- 次本線=なし（指名待ち）→ **L2**（2026-09-10 着手。表示 clock 最小修正）

---

## Phase L2: 長話口閉じの表示 clock 最小修正

**目的:** 長ターン開始 seam で player は PLAYING なのに VC が `audio_ms=0` の閉じ口を数秒出す、を止める。L1 はやり直さない。

**作業ブランチ:** `feature/vc-audio-ms-seam`（from `feature/en-battle-prompt` `a222313` / `phase-l1-pass`）。

**確定事実（覆すな）:**
- L1 指紋=A。定番3否定。残り=ターン seam で VC `audio_ms=0` が追いつかない
- 再発は長ターン開始 seam。141259 の HOL／中盤 REB は対象外
- 表示時刻 SSOT = `player_local_ms` → `audio_ms`。全体オフセットは禁止
- E1b Keep: イベント override は壁時計1枚/スロット（cam catch-up でコマ先排出は禁止のまま）

**Before:** `logs/sess_en_live1_subj_20260910_162939.log` / `163855.log`  
**対照:** `143450.log`（短文 talkover。壊すな）

**スコープ（子）:** virtualcam の表示時刻が playback SSOT に追従する経路のみ。seam で `audio_ms` が 0 に張り付く原因を特定し、SSOT どおり進める最小修正。

**スコープ外:** N↑、ジッタ延長、バースト専用、先行 enqueue、`audio_ms` オフセット、frame drop、口形捨て、session_loop のターン尺、prompt／虐殺短文化、IDLE 廃止、YAML、JP、割り込み／主導権、PROGRESS、commit / tag、L1 再計測、141259 HOL 直し

**Pass 基準:**
- [x] 長話相当で seam の数秒 A（口閉じ＋音声継続）が Before 比で消えるか、残るなら計測で閉じる
- [x] 短文 talkover（143450）を壊さない
- [x] Keep 非破壊（図A／方式2／N=2／jitter 300/240／E1b override／P1b）
- [x] 親向けサマリーのみ

**子報告要約（2026-09-11）:**
- 原因: `_resolve_ssot_target` が `max(0, played−base)`。leftover pending のあいだ PLAYING でも `audio_ms=0` / `shown_fg=frame_offset`
- 修正: `audio_ms = player_local_ms − base_ms`（0 クランプなし）。負は前ターン FG 連続。runtime は `run_virtualcam_persistent.py` のみ
- After 長話 `221154`: 指紋 A=0。T2 leftover 4.3s は `am=-4226` / shown=221（fo ではない）。T3 同様
- 対話 `220653`: 口閉じフリーズなし。A は T3 onset の B6 1 tick のみ
- 143450 再計算: 200ms pending は `am=-44` / 1 コマ。B3hf / B3hf2 / phase7 selfcheck PASS

**親判定（2026-09-11）:**
- **Pass-with-note。** seam の数秒 A は Before 比で消滅。主観 220653 / 221154 一致
- Fail にしない: 1 回目 BG/FG 顔上下ずれ（既知）。対話末尾の短い REB/UNDERRUN（141259 HOL ではない）
- 出さない: N↑、ジッタ延長、バースト専用、audio_ms 全体オフセット、catch-up 先出し、B 再開、次本線
- Keep All（commit / tag `phase-l2-pass`）は **親が実施**。`in/*.txt`・logs は入れない。`main` FF 済（2026-09-11。`e37893a`→`523f7f6`。D1 は入れていない）
- 次本線=**Q1**（2026-09-12 着手。起動時デバイス名前再クエリ）

---

## Phase Q1: 起動時デバイス名前再クエリ

**目的:** 第三者が MME 番号を覚えず、経路（手元 USB / Zoom）を選んで起動できる。番号は起動のたびに名前解決し、**メモリにだけ持つ**。ファイルに焼くな。

**作業ブランチ:** `feature/device-name-query`（from `main` `f8b76a1`）。D1（`feature/ops-third-party`）は載せるな。

**確定事実（覆すな）:**
- 番号永久固定禁止。Windows 更新で MME はずれる。第三者に番号手書きをさせない
- 経路は **名前セット** だけ持つ。採用は起動のたびに `query_devices()`（**MME**）。前回番号を使わない
- Zoom 出＝名前に **「CABLE Input」**（「CABLE In 16ch」ではない）。Zoom 入＝名前に **「Voicemeeter Out B1」**（「CABLE Output」ではない）
- 手元 USB 出／入＝名前に **「USB PnP」** の speaker / mic（「WebCamera」ではない）
- 0件または2件以上、Banana 未起動で B1 無し → **起動しない**。推測しない。一覧を出して止める
- 画面に今回の解決番号を **読み取り専用** 表示してよい。編集させない
- CLI `--audio_device` / `--mic_input_device` は **開発者上書きのみ**。第三者経路はプロファイルだけ
- 管理画面に Live を埋め込まない。バトル開始ボタン・連続バトル・壁時計・割り込みゲートは出さない
- `docs/ops_zoom_third_party.md` は再発行しない。D1 を main に載せない

**スコープ（子）:**
1. プロファイル→名前セット→MME 1件一致→そのプロセスの device index
2. 失敗時は起動拒否＋理由（一覧付き）。推測マッチ禁止
3. 解決結果をログと管理画面の読み取り専用に出す
4. 呼び出しは session_loop 起動時と admin。図A・player・M0・prompt は触るな

**スコープ外（Q1 禁止）:**
- 番号の SSOT ファイル（`in/*.txt` / `configs` に index を書くな）
- CABLE を Hardware In、session_loop ミックス、Streamlit `asyncio.run` で Live、二重 Live
- N↑、ジッタ延長、session_loop sleep、talkover 変更、口 barge-in、B/O 再開
- ops_zoom 再発行、D1 merge、Q1 以外の残り開発
- `docs/PROGRESS.md` 編集。commit / tag / Keep All（親がやる）

**Pass 基準:**
- [x] Zoom / 手元 USB で名前解決が1件になり、起動前 bind にその index が入る
- [x] Ambiguous / 欠落で起動しない（一覧＋理由。失敗はフィクスチャ可）
- [x] 番号を `in/*.txt` や `configs` に書いていない
- [x] 図A / 方式2 / L2 / P1b / E1b 非破壊
- [x] 親向けサマリーのみ

**子報告要約（2026-09-12）:**
- ヘルパ `audio_device_name_query.py`。session_loop は `--audio_route_profile`＋`asyncio.run(_run)` 前 bind。admin は経路ラジオ＋`st.code` 読み取り専用
- この機: Zoom 出 `CABLE Input` **23** / 入 `Voicemeeter Out B1` **10**。手元 USB 出 **17** / 入 **1**
- 失敗 rc=2: 0件 / 曖昧 / B1 無し。推測なし。番号ファイルなし
- 証拠範囲: Live `_run` 未起動。失敗はフィクスチャ。admin ラジオは session_loop に渡さない。プロファイル未指定は旧 default `--audio_device 15`

**親判定（2026-09-12）:**
- **Pass-with-note。** 名前1件→起動前 bind、拒否＋一覧、非永続は成立。Live 主観は Q1 Gate にしない
- Fail にしない: admin ラジオが session_loop に渡らない（Live 埋め込み禁止どおり）。失敗フィクスチャ。B1 が ops_zoom スナップショット 9 ではなく 10（再クエリ Keep）
- 第三者起動は `--audio_route_profile zoom` または `local_usb`。番号 CLI は開発者上書きのみ
- 出さない: ops_zoom 再発行、default 15 変更、D1 merge、Live 埋め込み、次本線
- Keep All（commit / tag `phase-q1-pass`）は **親が実施**。子はしない。`in/*.txt`・logs は入れない。`main` FF 済（2026-09-12。`f8b76a1`→`99b4011`。D1 は入れていない）
- 次本線=**G1**（2026-09-12 着手。管理画面「今すぐ割り込め」PLAYING ゲート）

---

## Phase G1: 管理画面「今すぐ割り込め」PLAYING ゲート

**目的:** 第三者の誤押し防止。猫が鳴っている最中に定型 interrupt を投げない。「今すぐ割り込め」が PLAYING 中なら no-op。

**作業ブランチ:** `feature/admin-interrupt-gate`（from `main` `03915ea`＝`99b4011`＋Q1 FF記録）。D1（`feature/ops-third-party`）は載せるな。

**確定事実（覆すな）:**
- 対象ボタンは **「今すぐ割り込め」だけ**。主導権奪取 / Zoom主導権 / 主導権解除 OPEN は触るな
- 口 barge-in＝既存 talkover。mute しない。**G1 で触るな・ゲートするな**
- PLAYING **確定**のときだけ破棄。`in/battle_interrupt_live.txt` に書くな。UI に破棄と出す
- IDLE / BUFFERING / REBUFFERING / UNKNOWN / 状態ファイル無し・読めない → **破棄するな**。今どおり `write_interrupt`
- 状態は既存 player の `playback_state`（猫の再生 state）。壁時計・session_loop sleep・第二時計を作るな
- 管理画面に Live を埋め込むな。連続バトル・壁時計尺・定型追記・自己対戦改善は出さない
- Q1 Keep: `--audio_route_profile`。番号をファイルに焼くな。D1 を main に載せない。ops_zoom 再発行しない

**スコープ（子）:**
1. `admin_control_panel.py` の「今すぐ割り込め」だけ。必要なら状態を読む最小ヘルパ
2. 既存 `playback_state` を読んで PLAYING なら `write_interrupt` しない
3. 破棄ログと画面表示。ファイル未更新

**スコープ外（G1 禁止）:**
- talkover / session_loop の interrupt 消費 / 主導権 / Zoom主導権
- 図A / player / M0 / prompt / YAML / Q1 改変
- ②壁時計／③連続／④定型追記／⑤⑥
- Streamlit `asyncio.run` で Live、session_loop sleep、N↑、ジッタ延長、text trigger 復活、虐殺短文化
- `docs/PROGRESS.md` 編集。commit / tag / Keep All（親がやる）

**Pass 基準:**
- [x] PLAYING 中はファイル未更新＋破棄表示
- [x] 非 PLAYING（IDLE / BUFFERING / REBUFFERING / UNKNOWN / 無し・読めない）は今どおり投入
- [x] talkover / 主導権 / 図A / Q1 / L2 / P1b / E1b 非破壊
- [x] 親向けサマリーのみ。Live 主観は Gate にしない

**子報告要約（2026-09-12）:**
- admin「今すぐ割り込め」のみ `write_interrupt_unless_playing`。`write_interrupt` 本体未改変
- PLAYING: ファイル `SENTINEL_UNCHANGED`／未作成。ログ `[admin][interrupt_discard]`。UI 破棄表示
- 非 PLAYING（IDLE / BUFFERING / REBUFFERING / UNKNOWN / 無し / 読めない / 空）: `write_interrupt`（text / battle / 60s 据え置き）
- 主導権／Zoom主導権は従来関数。PLAYING でも leadership は interrupt を書く。talkover / session_loop / player 非触
- Q1 selfcheck PASS。L2 / P1b / E1b 非触

**親判定（2026-09-12）:**
- **Pass-with-note。** PLAYING 破棄と非 PLAYING 投入は成立。Live 主観は G1 Gate にしない
- **持ち越し「2回目クリック未達」は閉鎖**（2026-09-13）。自己対戦3本で UI Operation Log が 2/2/3 行（破棄＋投入）。G1hf は出さない。割り込み時の音つぶれ・同じセリフは観察のみ（W1 に入れるな）
- **訂正（2026-09-21）:** 上記閉鎖は覆す。G1hf は E1d Keep 後に着手（本物 PLAYING discard は残す）。**G1hf Keep All 済**（2026-09-22。`2623a38` / `phase-g1hf-pass`）
- Fail にしない: 主導権が PLAYING 中も interrupt を書く（対象外どおり）
- 出さない: talkover ゲート、主導権改変、G1hf、虐殺短文化
- Keep All（commit / tag `phase-g1-pass`）は **親が実施**。子はしない。`in/*.txt`・logs は入れない。`main` FF 済（2026-09-13。`03915ea`→`1dd3c3e`。D1 は入れていない）
- 次本線=**W1**（2026-09-13 着手。壁時計バトル尺）

---

## Phase W1: 壁時計バトル尺（5/10分）

**目的:** 5/10分の壁時計でバトルを終わりにする。今のセリフは鳴り切る。実尺＝指定＋今のセリフ残りでよい。発話の途中で切るな。

**作業ブランチ:** `feature/battle-wall-clock`（from `main` `9453df2`＝G1 FF記録＋`1dd3c3e`）。D1（`feature/ops-third-party`）は載せるな。

**確定事実（覆すな）:**
- 第三者 UI は **5分 / 10分だけ**。メモの 3分／カスタムは採用するな
- タイマは session_loop とは **別タスク**。`time.monotonic` でフラグだけ立てる
- session_loop に sleep / ポーリング待ちを入れるな。図A・M0 供給を止めるな
- 切るときは既存 tail 待ち。`generation_complete` で `clear_queue` するな。割り込み以外の clear 禁止
- 開発者だけ短尺上書き可（テスト用秒）。第三者画面に出すな
- 管理画面に Live を埋め込むな。バトル開始ボタン・連続バトル・④定型追記は出さない
- G1 / Q1 Keep。番号をファイルに焼くな。ops_zoom 再発行しない。D1 を main に載せない
- 割り込み時の音つぶれ・同じセリフは観察のみ。W1 に入れるな。虐殺短文化するな

**スコープ（子）:**
1. admin の 5/10 選択（第三者 UI）
2. 別タスクの monotonic → フラグ
3. フラグ後は既存 tail 待ちで新規ターンを止める
4. 短尺上書きは開発者のみ（ログ確認用。5分 Live 主観は Gate にしない）

**スコープ外（W1 禁止）:**
- session_loop sleep、`clear_queue`（割り込み以外）、talkover 改変、G1 改変
- ④定型追記、③連続、自己対戦改善、text trigger 復活
- N↑、ジッタ延長、Streamlit `asyncio.run` で Live、二重 Live
- `docs/PROGRESS.md` 編集。commit / tag / Keep All（親がやる）

**Pass 基準:**
- [x] 5/10 が選べる（武装は成立）
- [ ] フラグ後に tail 待ちで終わる（短尺上書きのログで可）→ **実機 5分で [flag] なし。Fail**
- [x] session_loop に sleep 追加なし（既存 22 のまま）
- [x] 図A / 方式2 / G1 / Q1 / L2 / P1b / E1b 非破壊
- [x] 親向けサマリーのみ。5分 Live 主観は Gate にしない（実施したが Fail）

**子報告要約（2026-09-13）:**
- 5/10 ラジオ＋`in/battle_wall_clock_live.txt`。CLI `--battle_wall_clock_min`。短尺 `--battle_wall_clock_override_s`
- 別タスク `battle_wall_clock_flag_task`。selfcheck 短尺 0.20s は `[flag]`→tail→`stop_new_turn`
- 実機 `204044`: `duration_s=300 source=cli_min` / `[armed]` あり。`[flag]` / `[stop_new_turn]` なし。5分後も生存。Ctrl+C

**親判定（2026-09-13）:**
- **Fail。** Pass にしない。Keep All / tag / main FF しない
- W1 未達: フラグをターン境界でしか見ない。turn 途中フリーズだと終わらない。今回は `[flag]` 自体も無い（同一ループの `wait_for`）
- 口・音停止は W1 切れではない。turn=29 talkover clear のあと turn=30 で PLAYING + `audio_ms=0` + `shown_fg=frame_offset=3318`（L1 seam）。W1hf に入れるな
- 割り込み無反応は G1（PLAYING 確定なら write しない）。interrupt send 0件。G1hf にするな
- 通常 clear / `generation_complete` clear は無し。talkover clear のみ
- 出さない: 口分析、G1hf、④③、N↑、ジッタ延長、main FF
- 次=**W1hf**（同一ブランチ。flag 発火＋ターン途中消費のみ）

---

## Phase W1hf: 壁時計フラグ発火／ターン途中消費

**目的:** 期限で `[flag]` が必ず立つ。ターン途中で止まっていても期限後に新規ターンを止め、既存 tail で終わる。

**作業ブランチ:** `feature/battle-wall-clock` のまま。新ブランチを切るな。W1 をやり直すな。口の分析は W1hf のあと。

**確定事実（覆すな）:**
- Before: `logs/sess_en_live1_subj_20260913_204044.log`。武装は成立。`[flag]` / `[stop_new_turn]` なし
- 消費がターン境界だけだと、途中フリーズで終わらない。今回は `[flag]` 自体も無い
- 口停止（L1 seam）と G1 の PLAYING 破棄は **別件**。W1hf に入れるな。G1hf にするな
- 発話が実際に鳴っている途中では切るな。`clear_queue` は割り込み以外禁止。`generation_complete` で clear するな
- session_loop に sleep / ポーリング待ちを足すな。図A・M0 供給を止めるな
- 5/10 UI・短尺上書き・G1 / Q1 Keep を壊すな

**スコープ（子）:**
1. 期限で `[battle_wall_clock][flag] expired=1` が、ターン途中ブロック中でも出る
2. フラグ後はターン途中でも新規ターンを止め、既存 tail 待ちで終わる（短尺＋ブロック用フィクスチャ可）
3. W1 の 5/10 選択と武装は残す

**スコープ外（W1hf 禁止）:**
- 口・L1 seam の分析／修正、G1 改変、talkover 改変
- ④定型追記、③連続、自己対戦改善、text trigger 復活
- N↑、ジッタ延長、session_loop sleep、通常 clear、Streamlit `asyncio.run` で Live
- `docs/PROGRESS.md` 編集。commit / tag / Keep All（親がやる）

**Pass 基準:**
- [x] ブロック中でも `[flag]` が期限に出る（フィクスチャ可）
- [x] フラグ後に `stop_new_turn` または同等で終わり、プロセスが残らない（短尺ログ可）
- [x] session_loop に sleep 追加なし。通常 clear 0。途中切りなし
- [x] 図A / 方式2 / G1 / Q1 / L2 / P1b / E1b 非破壊
- [x] 親向けサマリーのみ。5分 Live 主観は Gate にしない。口分析を出すな

**子報告要約（2026-09-13）:**
- 期限をスレッド化。同一ループ `wait_for` 廃止
- 途中消費: `turn_begin` / `first_audio_wait` / mic abort。drain は既存 tail 待ち
- selfcheck: `blocked=1` → `[flag]` → tail → `stop_new_turn path=blocked_mid_turn`。`asyncio.sleep` は 22 のまま
- 残件: 同期ハング中は `[flag]` は出るが抜けはループ復帰後（L1 対象外）

**親判定（2026-09-13）:**
- **Pass-with-note。** W1 の「[flag] 無し／ターン境界のみ」は閉鎖。5分 Live は Gate にしない
- Fail にしない: 同期ハング中の抜けがループ復帰後（L1 seam は対象外。今は口分析を出さない）
- 出さない: 口分析、G1hf、④③、N↑、ジッタ延長、次本線
- Keep All（commit / tag `phase-w1hf-pass`）は **親が実施済**（`07ed9fd`）。子はしない。`in/*.txt`・logs は入れない。main マージは L3 のあと（今はしない）
- 次本線=**L3**（2026-09-13 着手。204044 口停止の計測のみ。実装なし）

---

## Phase L3: 204044 口・音停止の計測（実装なし）

**目的:** `sess_en_live1_subj_20260913_204044` の ~4分／turn=30 口・音停止が (A) 表示時計か (B) player / enqueue 停止かを表で閉じる。実装しない。

**作業ブランチ:** 新ブランチ不要。W1hf tip `07ed9fd` / `phase-w1hf-pass` のまま読むだけ。コード変更禁止。

**確定事実（覆すな）:**
- 対象ログ: `logs/sess_en_live1_subj_20260913_204044.log`（消すな）。新規 5分 Live は必須にしない
- ~4分 / turn=30: PLAYING + `audio_ms=0` + `shown_fg=frame_offset=3318`。W1 切れではない
- L2 Keep: VC `audio_ms = player_local_ms − base_ms`（0クランプしない）。player が本当に 0 なら L2 でも 0
- 切るもの: (A) 表示時計（L1 seam の再発。player は進んでいるのに VC が 0）か (B) player / enqueue が止まったか。両方なら時系列
- 定番3（`wait_mouth` / `order_wait` HOL / M0 N）は長話主因として再採用するな。計測で否定または「別指紋」と書け
- 141259 のバースト HOL／中盤 REB は混ぜて一本化するな
- W1hf / G1 / Q1 / talkover を変えるな。管理画面に Live を埋め込むな

**スコープ（子）:**
1. ログを時間帯分割
2. `played_samples` / `player_local_ms` / `audio_ms` / pending / `shown_fg` / enqueue / REB / talkover clear を表にする
3. A/B（または両方）を1行で言い切る
4. 親向けサマリーのみ

**スコープ外（L3 禁止）:**
- コード変更、N↑、ジッタ延長、frame drop、`audio_ms` オフセット
- talkover / G1 / W1hf 改変、④③、5分 Live の新規実施（親が頼むまで）
- `docs/PROGRESS.md` 編集。commit / tag / Keep All（親がやる）

**Pass 基準:**
- [x] A/B（または両方）を1行で言い切る
- [x] 定番3を主因にしない（否定または別指紋）
- [x] 実装提案を出さない
- [x] 親向けサマリーのみ。コード差分なし

**子報告要約（2026-09-13）:**
- **両方。** t30 開始は **A**（player JSON +3s、VC は `audio_ms=0` / `shown_fg=fo=3318`。VC `player_local_ms` 凍結 99670.5。前半に負の `audio_ms`＝L2 生存）。直後 chunk11 以降は **B**（`enqueue_done` / play 応答停止、PLAYING のまま +213s）
- 定番3否定: t30 `wait_mouth` max=0 / `order_wait` max=0.1ms / `m0_done` は 26 まで・hang=0。凍結帯 REB 理由 0
- 141259（バースト HOL＋中盤 REB）と一本化していない
- コード非触。次に測る1項目: chunk12+ の `m0_done` 後に play／state_file 更新があるか

**親判定（2026-09-13）:**
- **Pass-with-note。** A→B の時系列で閉じた。L2 の 0クランプ再発ではない。W1 切れではない
- 出さない: 実装子、N↑、ジッタ延長、`audio_ms` オフセット、141259 一本化、G1hf、④③、指名なしの再測子
- Keep All（PROGRESS のみ / tag `phase-l3-pass`）は **親が実施**。コード差分なし。`in/*.txt`・logs は入れない。main FF は指名があるまでしない
- 次本線=**L4**（2026-09-13 着手。B のみ。A は出さない。再測 Phase にしない）

---

## Phase L4: 204044 B（enqueue / player 停止）

**目的:** turn=30 で `enqueue_done` / play が止まらないようにする。B だけ。最小。A は出さない。

**作業ブランチ:** `feature/battle-wall-clock` のまま（`088f31a`＝L3 PROGRESS。コード tip は `07ed9fd` / `phase-w1hf-pass`）。新ブランチを切るな。

**確定事実（覆すな）:**
- L3 = 両方。t30 onset は **A**、直後は **B**。A は L4 に入れるな（次指名）
- 対象ログ: `logs/sess_en_live1_subj_20260913_204044.log`（消すな）。新規 5分 Live は Gate にしない
- B: chunk11 以降 `enqueue_done` と play 応答が止まる。`played_samples` 更新なし。PLAYING のまま +213s
- L3 残1項目（chunk12+ の `m0_done` 後に play/state_file 更新があるか）は **着手時に1行見るだけ**。再測 Phase にするな
- 定番3を主因に戻すな。141259 と一本化するな
- L2 Keep: `audio_ms = player_local_ms − base_ms`（0クランプしない）。全体オフセット禁止
- W1hf / G1 / Q1 / talkover を変えるな。図A。player 先行 enqueue 禁止。session_loop sleep 禁止

**スコープ（子）:**
1. 204044 で B の停止点を1行確認（残1項目を含む）
2. 図Aを崩さない最小修正（KNN→M0→enqueue。enqueue 時点で mouth + PNG）
3. 短尺／既存ログで enqueue 再開の証拠

**スコープ外（L4 禁止）:**
- A の VC 時計、L2 式の変更、virtualcam 表示 clock
- W1hf / G1 / talkover 改変、N↑、ジッタ延長、`audio_ms` オフセット、frame drop、口形捨て
- `clear_queue`（割り込み以外）、session_loop sleep、先行 enqueue
- ④③、自己対戦改善、虐殺短文化、5分 Live Gate
- `docs/PROGRESS.md` 編集。commit / tag / Keep All（親がやる）

**Pass 基準:**
- [x] B の停止点と修正を親向けサマリーで言い切る
- [x] 通常 clear 0
- [x] 図A / 方式2 / L2 / W1hf / G1 非破壊
- [x] A は残件1行（直さない）
- [x] 5分 Live は Gate にしない

**子報告要約（2026-09-13）:**
- 停止点: t30 は chunk11 で `enqueue_done`/`queued`/`play` 切れ。chunk12 は `m0_done` 済みだが dispatcher が enqueue に入らない。残1: chunk12+ の play／state_file 更新は 0
- 修正: `m0_done`+png 済みは到着順 dispatcher で `cond.wait` 再入せず enqueue。player callback は stdout 直 print しない
- 証拠: `phase3_jitter_player_offline.py` PASS。短尺 burst play=40 連続。通常 clear 0

**親判定（2026-09-13）:**
- **Pass-with-note。** B の停止点は言い切れた。図A は崩していない。5分 Live は Gate にしない
- A は残件（VC `player_local_ms` COMMIT 99670.5 凍結／`audio_ms=0`／`shown_fg=fo`）。今は出さない
- 出さない: A 実装、N↑、ジッタ延長、`audio_ms` オフセット、④③、main FF
- Keep All（commit / tag `phase-l4-pass`）は **親が実施済**（`88ad91e`）。子はしない。`in/*.txt`・logs は入れない。**main 未マージ**
- 次本線=**L5**（2026-09-13 着手。A だけ。B / L4 は触らない）

---

## Phase L5: 204044 A（VC player_local_ms 凍結）

**目的:** t30 先頭で VC が古い COMMIT の `player_local_ms` で時計を凍らせず、生きている player 時計を追う。A だけ。最小。B / L4 は触るな。

**作業ブランチ:** `feature/battle-wall-clock` のまま（tip `88ad91e` / `phase-l4-pass`）。新ブランチを切るな。

**確定事実（覆すな）:**
- L4 = Pass-with-note。B は閉鎖。dispatcher / player callback 経路は触るな
- A: t30 onset。player JSON は +3s 進む。VC の `player_local_ms` が COMMIT 99670.5 で凍結。`audio_ms=0` / `shown_fg=fo=3318`
- L2 Keep: `audio_ms = player_local_ms − base_ms`（0クランプしない）。負の `audio_ms` は前ターン FG。全体オフセット禁止
- 前半に負の `audio_ms` あり＝L2 の 0クランプ再発ではない。直すのは VC が古い COMMIT 値で時計を凍らせること
- 対象: `run_virtualcam_persistent.py`（または VC が読む `player_local_ms` の更新）。`session_loop` / L4 dispatcher / player callback 経路は触るな
- 対象ログ: `logs/sess_en_live1_subj_20260913_204044.log`（消すな）。5分 Live は Gate にしない
- W1hf / G1 / Q1 / talkover / 図A を変えるな

**スコープ（子）:**
1. 204044 で A の凍結点を1行確認（VC が COMMIT スナップを時計にする箇所）
2. VC の `player_local_ms` を COMMIT スナップで凍らせない最小修正。L2 式は維持
3. 短尺／既存ログで、t30 先頭が `audio_ms=0` / `shown_fg=fo` に張り付かない証拠

**スコープ外（L5 禁止）:**
- L4 改変、B 再実装、L2 式変更、`audio_ms` オフセット
- W1hf / G1 / talkover 改変、N↑、ジッタ延長、frame drop、先行 enqueue
- `session_loop` sleep、M0 供給停止、口形捨て
- ④③、自己対戦改善、虐殺短文化、5分 Live Gate
- `docs/PROGRESS.md` 編集。commit / tag / Keep All（親がやる）

**Pass 基準:**
- [x] 凍結点と修正を親向けサマリーで言い切る
- [x] L2 / L4 / 図A / 方式2 非破壊
- [x] B を触っていない
- [x] 5分 Live 主観はしない（Gate にしない）

**子報告要約（2026-09-14）:**
- 凍結点: t30 `COMMIT_ON_FIRST_ENQUEUE`（fo=3318 / base=2392092→99670.5）adopt 後、VC が last-good／state_file の COMMIT スナップを時計にし、同時刻の play JSON（94776.5→97818.5）を捨てて `audio_ms=0` / `shown_fg=fo=3318` に張った
- 修正: `run_virtualcam_persistent.py` は COMMIT スナップ last-good を時計にしない。`dev_audio_chunk_player_persistent.py` は play 時に生きた `player_local_ms` を state_file へ出す（callback 非触）
- 証拠: `scripts/tools/phase_l5_vc_commit_clock_selfcheck.py`（204044 数値）snap=`am=0 tf=3318`、live=`am=-4894 tf=3195`、+3s=`am=-1852 tf=3271`。`phase7_ssot_catchup_selfcheck.py` / B3hf / B3hf2 も PASS
- L2 式維持。L4 dispatcher / callback / session_loop / B 非触。図A・方式2 非触

**親判定（2026-09-14）:**
- **Pass-with-note。** A の凍結点は言い切れた。L2 の 0クランプ再発ではない。B は L4 閉鎖のまま。5分 Live は Gate にしない
- Fail にしない: 5分主観未実施（Gate 外）
- 出さない: L4 やり直し、B 再実装、N↑、ジッタ延長、`audio_ms` オフセット、④③、main FF
- Keep All（commit / tag `phase-l5-pass`）は **親が実施済**（`919cfc8`）。子はしない。`in/*.txt`・logs は入れない。**main 未マージ**
- 次=5分主観は **211304 で失敗**（B 再発）。④に進まない。次本線=**L6**（2026-09-14 着手。B だけ。A / L5 / VC は触らない）

---

## Phase L6: 211304 B 再発（enqueue / play 停止）

**目的:** `211304` で turn=27 以降 `enqueue_done` / play が止まらないようにする。B だけ。最小。A / L5 / VC 時計は触るな。L4 を全面再オープンするな。

**作業ブランチ:** `feature/battle-wall-clock` のまま（HEAD `f02f102`。L5 Keep `919cfc8` / `phase-l5-pass`）。新ブランチを切るな。

**確定事実（覆すな）:**
- L5 Keep 済。A の 204044 形（`audio_ms=0` / `shown_fg=fo` / play JSON 先行）は **211304 になし**
- 5分主観失敗。約3分で口・音停止。前回と同型。Ctrl+C
- 対象ログ: `logs/sess_en_live1_subj_20260914_211304.log`（消すな。Tee-Object UTF-16）
- 親分析: B 再発。turn=27 以降 enqueue/play 停止。m0 は継続。非 talkover `clear_queue` なし。`[flag]` は 300s 未達＋Ctrl+C で欠落（W1hf 未判定。**L6 の主因にしない**）
- 親分析の停止点メモ（子が 211304 で言い切れ）: t27 開始後 `enqueue_done` は chunk0/1 の2本で切れ。最後の play は chunk=37 / `player_local_ms=105756.625`。その後 `m0_done` は chunk_idx=111 まで続く
- L4 Keep は残す。L4 は 204044 t30 の `cond.wait` 再入を閉じた。今回は 211304 の停止点を1行で言い切り、そこだけ最小修正
- L4 の Pass 証拠（短尺 burst play=40）では 5分 B は防げなかった。**L6 の主証拠に burst 40 を使うな**
- 図A（KNN→M0→enqueue）維持。先行 enqueue 禁止。`session_loop` sleep 禁止
- L5 / `run_virtualcam_persistent.py` / L2 式 / W1hf / G1 / Q1 / talkover を変えるな

**スコープ（子）:**
1. 211304 で B 停止点を1行（最後の `enqueue_done`/play と、その後 `m0_done` が続いたか。L4 の `cond.wait` 残か別点か）
2. その1点だけ最小修正。対象は dispatcher / enqueue 側（`session_loop` の到着順経路は可）
3. 証拠は 211304 同型の再現（到着順 dispatcher が m0 済みでも enqueue できないこと／修正後はできること）

**スコープ外（L6 禁止）:**
- A / L5 / VC 時計 / L2 式 / `run_virtualcam_persistent.py`
- player callback / W1hf / G1 / Q1 / talkover
- L4 全面再オープン、N↑、ジッタ延長、`audio_ms` オフセット、frame drop、先行 enqueue
- `session_loop` sleep、M0 供給停止、口形捨て
- ④③、自己対戦改善、虐殺短文化、5分 Live Gate（未 commit で打たせるな）
- `docs/PROGRESS.md` 編集。commit / tag / Keep All（親がやる）

**Pass 基準:**
- [x] 停止点と修正を親向けサマリーで言い切る
- [x] 211304 同型の再現証拠（burst 40 だけを Pass にするな）
- [x] L4 Keep / L5 Keep / 図A / 方式2 / L2 非破壊
- [x] A / VC を触っていない
- [x] 5分 Live は Gate にしない（Keep 後に親が依頼）

**子報告要約（2026-09-14）:**
- 停止点: t27 は chunk1 で `enqueue_done`/play 切れ（最後 play chunk=37 / `player_local_ms=105756.625`）。chunk2 は `m0_done`+png 済みで dispatcher は enqueue に入ったが、default `to_thread` が KNN/M0 で埋まって queued/play せず、その後 `m0_done` は chunk_idx=111 まで継続。**L4 `cond.wait` 残ではない**（catchup 0、`already_m0_done` 経路）
- 修正: `run_mic_input_obs_realtime_session_loop.py` — 到着順 dispatcher の player enqueue を default `to_thread` 共有から外し、専用 executor 1本
- 証拠: `scripts/tools/phase_l6_enqueue_pool_hol_selfcheck.py` Before enqueued=0 / After enqueued=3 → PASS。211304 同型
- L4 Keep（`already_m0_done` 残）/ L5 Keep / 図A / 方式2 / L2 / A・VC 非触
- 残件: receive_loop の transcription print cp932 は t27 途中で出たが L6 主因ではない

**親判定（2026-09-14）:**
- **Pass-with-note。** 停止点は言い切れた。L4 の `cond.wait` 残ではない。burst 40 を主証拠にしていない。5分 Live は Gate にしない
- Fail にしない: transcription print cp932（L6 主因ではない。今は実装子を出さない）
- 出さない: L4 やり直し、A/L5/VC、N↑、ジッタ延長、④③、main FF、5分 Live（未 Keep）
- Keep All（commit / tag `phase-l6-pass`）は **親が実施済**（`c4fc08f`）。子はしない。`in/*.txt`・logs は入れない。**main 未マージ**
- 次=**L7**（2026-09-14 着手。221248 の B だけ。L6 executor 1本は残す。A / L5 / VC 非触）。④は出さない。cp932 は観察のまま

---

## Phase L7: 221248 B 再発（enqueue / play 停止）

**目的:** `221248` で turn=38 以降 `enqueue_done` / play が止まらないようにする。B だけ。最小。A / L5 / VC 時計は触るな。L6 専用 executor を全面やり直すな。L4 を全面再オープンするな。

**作業ブランチ:** `feature/battle-wall-clock` のまま（L7 Keep `dcbb565` / `phase-l7-pass`）。新ブランチを切るな。

**確定事実（覆すな）:**
- L6 Keep 済。専用 executor 1本は残す。L4 `already_m0_done` も残す
- 5分主観失敗。約4分で口・音停止。自動停止なし＝`[flag]` は 300s 発火だが PLAYING 凍結で tail 未了→Ctrl+C。W1 強制切断を出すな
- 対象ログ: `logs/sess_en_live1_subj_20260914_221248.log`（消すな。Tee-Object UTF-16）
- 親分析: B 再発。t38 chunk26 で enqueue/play 切れ。chunk27 以降 `m0_done` は 133 まで継続。A の 204044 形なし。非 talkover `clear_queue` なし
- L6 の `to_thread` HOL 修正では 5分 B は防げなかった。**L6 selfcheck / burst 40 を L7 の主証拠にするな**
- 今回は 221248 の停止点を1行（L6 executor HOL の残りか、別点か）→そこだけ最小修正
- 図A（KNN→M0→enqueue）維持。先行 enqueue 禁止。`session_loop` sleep 禁止
- L5 / `run_virtualcam_persistent.py` / L2 式 / W1hf / G1 / Q1 / talkover を変えるな
- executor を増やして N↑相当にするな（1本のまま足りるか、別点かを先に言い切れ）

**スコープ（子）:**
1. 221248 で B 停止点を1行（最後の `enqueue_done`/play と、その後 `m0_done` が続いたか。L6 executor HOL 残か別点か）
2. その1点だけ最小修正。対象は dispatcher / enqueue 側（`session_loop` の到着順経路は可）
3. 証拠は 221248 同型（chunk26 級で m0 済みでも到着順 enqueue できない／修正後はできる）。L6 selfcheck 再実行だけを Pass にするな

**スコープ外（L7 禁止）:**
- A / L5 / VC 時計 / L2 式 / `run_virtualcam_persistent.py`
- player callback / W1hf / G1 / Q1 / talkover / 強制 `session.close`
- L4 全面再オープン、L6 executor 全面やり直し、executor 本数増（N↑相当）
- N↑、ジッタ延長、`audio_ms` オフセット、frame drop、先行 enqueue
- `session_loop` sleep、M0 供給停止、口形捨て
- ④③、自己対戦改善、虐殺短文化、5分 Live Gate（Keep 後に親が依頼）
- `docs/PROGRESS.md` 編集。commit / tag / Keep All（親がやる）

**Pass 基準:**
- [x] 停止点と修正を親向けサマリーで言い切る（L6 executor HOL 残か別点か）
- [x] 221248 同型の再現証拠（L6 selfcheck / burst 40 だけを Pass にするな）
- [x] L4 Keep / L5 Keep / L6 executor 1本 / 図A / 方式2 / L2 非破壊
- [x] A / VC / player callback / W1hf を触っていない
- [x] 5分 Live は Gate にしない（Keep 後に親が依頼）

**子報告要約（2026-09-14）:**
- 停止点: **L6 専用 executor HOL の残り。1本で足りる。** t38 最後の `enqueue_done`/play は chunk_idx=26 / `player_local_ms=170785.125`。chunk27 は `m0_done`+png で dispatcher に入り（`order_wait_ms=0.1`）`enqueue_ms=12027.2` だが `enqueue_done` なし（teardown 10s）。専用 1本が `_send_audio_chunk` の ACK `readline` 待ちで占有。`m0_done` は chunk_idx=133 まで。L4 `cond.wait` 残ではない。default `to_thread` でもない
- 修正: `run_mic_input_obs_realtime_step1.py` — 到着順 enqueue の player 送信を stdin write のみ、stdout ACK は pump スレッド。`session_loop` は playback_ref bind と「executor は 1本のまま」コメントのみ。`max_workers=1` 据え置き
- 証拠: `scripts/tools/phase_l7_enqueue_ack_hol_selfcheck.py` Before `ack_readline_hol enqueued=1` / After `write_only_send_hung_stdout enqueued=3` → PASS。L6 selfcheck / burst 40 未使用
- L4 Keep / L6 executor 1本 / L5・VC 非触 / 図A / 方式2
- 残件: transcription cp932（t38 途中。L7 主因ではない）。queued idx と ACK `chunk` ずれ（clear_queue ACK を send の readline が食う形。talkover 非触）

**親判定（2026-09-14）:**
- **Pass-with-note。** 停止点は言い切れた。L6 executor HOL の残り（ACK readline）。本数の問題ではない。L6 selfcheck / burst 40 を主証拠にしていない。5分 Live は Gate にしない
- Fail にしない: transcription cp932、ACK/chunk ずれ（talkover は触るな。観察）
- 出さない: L4/L6 やり直し、A/L5/VC、N↑、executor 本数増、ジッタ延長、④③、main FF、W1 強制切断、5分 Live（未 Keep）
- Keep All（commit / tag `phase-l7-pass`）は **親が実施済**（`dcbb565`）。子はしない。`in/*.txt`・logs は入れない。**main 未マージ**
- 次本線=**C1**（2026-09-15 着手。④定型追記。既存 control 1回。③/D1マージ/10分なし）。cp932 / ACK-chunk ずれは観察

---

## Phase C1: ④定型追記（残り1分で既存 control 1回）

**目的:** 壁時計の印（5分なら残り1分＝経過 240s）で、既存 `battle_control` と同じ経路に定型文を **1回** 書く。③は出さない。D1 を main に載せるな。10分は混ぜるな。

**作業ブランチ:** `feature/battle-wall-clock` のまま（tip `f46d137`。L7 Keep `dcbb565` / `phase-l7-pass`）。新ブランチを切るな。

**確定事実（覆すな）:**
- 5分主観 Pass。`135255` / `134206` とも口・音が5分持続、`[flag]` 300s＋tail＋自動終了。A/B 再発なし。途中切りなし
- `134206` の同セリフ繰り返しは相手側 JP／沈黙。Fail にしない。虐殺短文化するな
- L7 Keep 済。L4/L5/L6 Keep は残す
- ④ ≠ D1。D1 は `docs/ops_third_party.md`（`feature/ops-third-party`。main 未マージのまま）
- 既存: `in/battle_control_live.txt` の file poll と `[battle_control][activate]`。interrupt は別ファイル
- 既存: W1hf 壁時計スレッド（`[flag]` / 5/10分）。新 sleep ループを足すな
- 発火点: 残り1分＝`duration_s - 60`。5分なら経過 240s。1回だけ
- 文言は今の `--prompt_dir` 横の定型（`if language` 禁止）。中身の創作・虐殺短文化をするな
- 管理画面は文言の置き場だけ。Streamlit に Live を埋め込むな
- 短尺 `--battle_wall_clock_override_s` は開発者確認用。5分 Live は C1 Gate にしない。Keep 後に親が依頼
- 図A / 方式2 / N=2 / `--no-fast_inmemory` / L2 / L5 VC / talkover / G1 / Q1 / W1hf 期限・tail を変えるな

**スコープ（子）:**
1. 発火は既存 W1hf 壁時計（`scripts/live_runtime/battle_wall_clock.py` のスレッド。session_loop に sleep を足すな）
2. 書き先は既存 `battle_control`（`write_control` / file poll / `[battle_control][activate]`）。interrupt と混ぜて新プロトコルを作るな
3. 5分設定で経過 240s に1回だけ activate される証拠。override は開発者確認用（本番 Gate に 5分 Live を載せるな）
4. 定型ファイルは今の prompt_dir 横。admin は文言の置き場だけ

**スコープ外（C1 禁止）:**
- ③連続バトル、D1 main マージ、ops_zoom 再発行、10分 Gate
- connect の system 差し替え、`send_client_content` の SYSTEM 上書き、text trigger 復活
- session_loop sleep、Streamlit に Live 埋め込み、`asyncio.run` で Live、W1 強制切断
- 虐殺短文化、文言の創作、talkover / G1 / Q1 / L2 / L5 / L7 改変
- N↑、ジッタ延長、先行 enqueue、`audio_ms` オフセット
- `docs/PROGRESS.md` 編集。commit / tag / Keep All（親がやる）
- `in/*.txt`・logs を git に入れるな

**Pass 基準:**
- [x] 発火が W1hf 壁時計（新 sleep ループなし）
- [x] 書き先が既存 battle_control。interrupt と別
- [x] 1回だけ（5分なら 240s）。2回目なし
- [x] `[battle_control][activate]` の証拠（override 可。5分 Live は Gate 外）
- [x] `if language` なし。prompt_dir 横。虐殺短文化なし
- [x] 図A / 方式2 / W1hf tail / L7 / L5 非破壊
- [x] 親向けサマリーのみ

**子報告要約（2026-09-15）:**
- 発火: W1hf `_timer` が同じ `stop_thread.wait` で先に `duration_s-60`、その後 `[flag]`。`session_loop` の `asyncio.sleep` は 22 のまま
- 書き先: `in/battle_control_live.txt` に control JSON 1回。interrupt 非触
- 証拠: `scripts/tools/phase_c1_last_minute_selfcheck.py`。`last_minute_elapsed_s(300)==240`。短尺 `duration_s=0.40` で `[last_minute] once=1` のあと `[flag]`。2回目なし。override 60s 未満は skip
- 定型: `last_minute_control.txt`（EN は既存 Final Blow＋Keep talking。JP は既存締め文）。admin は置き場だけ
- 非破壊: W1hf / G1 / L7 selfcheck PASS。図A / 方式2

**親判定（2026-09-15）:**
- **Pass-with-note。** 発火・書き先・1回は言い切れた。5分 Live は Gate にしない
- Fail にしない: EN の Keep talking 1行、式の 10分=540s（Gate にしていない）、W1hf selfcheck 追従
- 出さない: ③、D1 マージ、10分 Gate、強制終了、last_minute 時刻の可変、text trigger、SYSTEM 差し替え、main FF
- Keep All（commit / tag `phase-c1-pass`）は **親が実施済**（`abe18f8`）。子はしない。`in/*.txt`・logs は入れない。**main 未マージ**
- 次本線=なし。この親は Keep 後に閉じる。5分確認と次指名は新親
- **5分確認（2026-09-15・Phase 化していない）:** `sess_en_live1_subj_20260915_220333` **Pass**。`[last_minute] once=1` elapsed=240s → `[battle_control][activate]` 1回（turn=39）→ `[flag]` elapsed=300s → `tail_wait`（cut_mid_line=0 / clear_queue=0）→ `[OK]`。Ctrl+C なし。AUDIO_BEFORE_M0=0。A/B 再発なし。主観＝口・音5分継続／勝利確認への切替。ログ transcription に `inevitable` / `My victory` / `crushed`（turn40+）。トーン劇変はボーナス（Pass 条件ではない）。UNDERRUN 41 は散発・Fail にしない
- 残件（今実装するな）: 申し送り「残件」箇条書きを正とする。⑤は OS Pass-with-note（本節「⑤ OS」）。D2 は docs のみ

---

## Phase E1: イベント動画 catalog 最大10＋管理画面プルダウン

**目的:** `in/event_catalog.json` を最大10件の SSOT にし、管理画面は catalog プルダウンから `event_runtime_live.txt` へ投入する。既存 event_runtime（VirtualCam 挿入）は壊さない。

**確定事実（覆すな）:**
- 現行 catalog は 2件（`evt_001` / `evt_voice_001`）。投入は `event_runtime_live.txt`
- 管理画面は event_id 手入力＋決め打ち2ボタン。catalog を読んでいない
- イベント動画＝既存 event_runtime（VirtualCam 側の挿入）。OBS「背景」静止画/BGM（O1）とは別。VirtualCam 内 BGV（猫の体）は切替対象外
- 画面コンパクト化は同時で可（制御を消すな。expander 等で短くするだけ）

**スコープ:**
1. catalog は **最大10**。今の2件は残す。実ファイルの無い id を捏造するな（空枠8個を作るな）
2. 管理画面は catalog のプルダウンから選んで投入。決め打ち2ボタンは不要（dropdown が正）
3. 既存 write_event / session_loop の event 経路は壊すな。新プロトコル・session_loop sleep・OBS でイベント動画再生は出さない
4. コンパクトは同じ PR で可。主導権／VAD／OBS／当てフリ／スミスは残す
5. 短確認: 画面に catalog（≤10）が出る。1件選ぶと `event_runtime_live.txt` にその event_id。Live が走っていれば既存どおり挿入（Zoom 不要）

**スコープ外（E1 禁止）:**
- B 再開、ジッタ延長、N↑、音声先行 enqueue、主導権 Zoom、二重 Live、④ docs
- JP prompts / `prompts_en_dur` / P1 文面の改作
- event を OBS WS 再生に付け替える、catalog を 10 超、ダミー mp4 量産
- P1 子の再利用。`docs/PROGRESS.md` 編集。commit / tag / Keep All（親がやる）

**Pass 基準:**
- [x] プルダウン＝catalog、最大10、既存2件生存、1件投入がファイルに出る
- [x] `evt_001` が頭から順再生（末尾飛びクローズ）— `232324` first_frame idx=0 total=73
- [x] Keep 非破壊（P1 / V1 / 方式2 / 図A / N=2 / jitter / B7 PLAYING / O1 音声ルーティング）
- [x] 親向けサマリーのみ。完了ゲートは defer（E1b）

**子報告要約（2026-08-27）:**
- catalog 2件（捏造なし）。決め打ち2ボタン廃止。投入は既存 `write_event`
- 管理画面は M1 `in/event_catalog.json` のみ読む。M3.5 `in/` スキャンしない
- compact: expander。主導権／VAD／OBS／当てフリ／スミスは残置
- イベント中 sequential_from_0。復帰時は古い pose lock を捨てる（`220810` 顔ずれ → `222518`/`222628` 主観OK）
- E1hf: `232324` `evt_001` 発話中投入で頭から最後まで。first_frame idx=0 total=73。override 中 B7 なし。復帰 0→102（古い pose 63 ではない）。`pos_after_count=0` で FRAME_COUNT→末尾仮説は否定
- ②未実施: turn2 first_audio は restore 前。完了ゲートなし

**親判定（2026-08-27）:**
- **Pass-with-defer。** 完了ゲートは E1b（親設計ロック後の新子）。session_loop sleep／ジッタ延長／M0停止ゲートは出さない
- Keep All（commit / tag `phase-e1-pass`）は **親が実施**。子はしない。`in/*.txt` は入れない
- 出さない: ④、B 再開、ジッタ延長。次=**E1b**（2026-08-27 着手。同一ブランチ）

---

## Phase E1b: イベント完了まで Live PCM drop ゲート

**目的:** イベント動画のあいだ Live の声と口を出さない。完了後に通常ターンへ戻す。

**作業ブランチ:** `feature/event-catalog-admin` のまま。main へ FF しない。新ブランチを切らない。E1 子は使わない（新規子）。

**設計ロック（覆すな。これ以外は Fail）:**

完了の定義 = 既存 event_runtime の duration 後。ログは `[event_runtime][mic_gate_open]` と `[virtualcam_persistent][bg_restore]`。B7 seek ではない。

既存 Keep: event file thread の duration 待ち（`_open_later` の sleep）。これは session_loop sleep ではない。足すな・移すな。

ゲート:
- 対象 = Live API から来た AI PCM の player enqueue と、それに乗る口（M0 FG）
- 非対象 = イベント wav（`evt_voice_001` の play_wav）。既存 `mic_gate=mute`（相手 mic）。既存 `clear_queue reason=event_runtime`
- 位置 = enqueue（dispatcher または `_enqueue_playback_audio_sync`）。override 中の Live PCM は **捨てる（drop）**
- restore 後に溜め込みをバースト再生するな（Hold-flush 禁止。等速 enqueue が崩れる）
- `_receive_loop` は止めない。後続チャンクの受信・並列開始は維持。チャンク内は KNN→M0→enqueue のまま（載せたチャンクだけ）
- 初手は `activity_end` / Live 切断を足すな。mic_gate + clear_queue + Live PCM drop で足りるか見る

**スコープ:**
1. 計測1本: 発話中に `evt_001`。override 区間で Live first_audio / player enqueue が 0。restore 後に通常ターン（図A）
2. 回帰1本: `evt_voice_001` は頭から＋イベント音が鳴る（drop で潰すな）
3. 短確認: イベント後に次のユーザー発話→ AI 返答＋口。バースト無し

**スコープ外（E1b 禁止）:**
- session_loop への sleep / ポーリング待ち
- ジッタ延長、初期バッファ増、rebuffer 目標の変更
- `player_buffering` 連動の M0 供給停止ゲート（M0 worker を止めるな。override 中の Live chunk を載せない／enqueue しないだけ）
- 音声先行 enqueue、frame drop、口形捨て
- B 再開、pose 先送り、IDLE_BG_ADVANCE 廃止、audio_ms 全体オフセット
- ④ docs、ops_zoom 再発行、二重 Live、session_loop Zoom ミックス、主導権 Zoom
- P1/V1 改変、catalog 捏造、決め打ちボタン復活、sequential_from_0 / frame0 seek の巻き戻し
- `docs/PROGRESS.md` 編集。commit / tag / Keep All（親がやる）

**Pass 基準:**
- [x] override 中 Live enqueue drop（`132041`。drop_on〜drop_off 間）
- [x] `evt_voice_001` のイベント音が残る（映像と同期）
- [ ] イベント後の次発話は本測未記載 — **note**（バースト無しは 130811 末尾ホールド Fail を壁時計1枚/スロットで閉鎖）
- [x] Keep 非破壊。親向けサマリーのみ

**子報告要約（2026-08-28）:**
- drop 適用点: `_pipeline_enqueue_dispatcher_loop` の `_enqueue_one`（`_enqueue_playback_audio_sync` 直前。Hold しない。play_wav 非経由）
- 初報は実機未計測。再主観 `132041`: 発話中 `evt_voice_001`。映像＋イベント音同期。終盤フリーズなし。Live enqueue drop。restore=`mic_gate_open` / `bg_restore`
- 直前 Fail `130811`: cam catch-up でコマを先に排出→末尾ホールド。Fix=`run_virtualcam_persistent.py` の override を壁時計1枚/スロット（動画専用分岐ではない）
- `evt_001` 専用1本は未記載（drop は同一経路）

**親判定（2026-08-28）:**
- **Pass-with-note。** 次発話の短確認と `evt_001` 専用は必須にしない（同一 drop。運用で足りる）
- Keep All（commit / tag `phase-e1b-pass`）は **親が実施**。子はしない。`in/*.txt` は入れない
- 出さない: ④、60fps 長尺 Phase、B 再開、ジッタ延長、session_loop sleep、M0停止ゲート。次本線=なし（指名待ち）
- 運用: 追加イベントは 25fps・尺を duration/音に合わせる

---

## Phase O1: OBS WebSocket＋管理画面＋背景静止画/BGM切替

**目的:** 既存管理画面（Streamlit／`battle_runtime_admin_api`）から OBS WebSocket で、**OBS側背景静止画**と **BGM** を配信中に指定・切替できる。

**確定前提:**
- OBS「背景」＝OBS 側静止画ソース（将来 OBS 側背景動画もありうる）。**VirtualCam 内 BGV（M0 合成用・透過）は切替対象外・触らない**
- 音声: **AI＝player→PC デバイスを OBS が拾う／BGM＝OBS メディアソースのみ**（AI PCM に混ぜない）
- 本番トリガ＝管理画面（Slack 例は参考のみ）。パスワード等は設定化（ハードコード禁止）
- session_loop を `sleep` でブロックしない（OBS I/O は別タスク／プロセス／非ブロッキング）

**スコープ:**
1. `obsws-python`（または同等）で OBS WebSocket 接続（host/port/password 設定化）
2. 管理画面に背景静止画・BGM の一覧指定／切替 UI（既存 panel 共通化）
3. メディア／画像ファイル配置方針（リポ内 or 設定パス）と OBS ソース名マッピング
4. 接続失敗時の安全なログ／UI 表示（Live パイプラインは継続）
5. 短確認: 切替が OBS に反映。図A／方式2／Bライン／VirtualCam・pose・口形 **非触**

**スコープ外（O2/O3）:** 当てフリ、スミス、音声フィルタ、Python scale、VirtualCam BGV 切替

**Pass 基準:**
- [x] WebSocket 接続（設定化）＋管理画面から背景静止画切替
- [x] 管理画面から BGM 切替（OBS メディアソース）
- [x] AI/BGM ルーティング遵守・session_loop 非ブロック・B/VCam 非破壊
- [x] 親向けサマリーのみ。O2 提案 3 行以内

**子報告要約（2026-08-12〜13）:**
- Admin Streamlit→OBS WS 直結。`obs_control_config.json`＋local／env。既定ソース `OBS_BG_Still`／`OBS_BGM`。
- 実機: 背景静止画／BGM 切替成功。flat local の password 非マージ → Hotfix（websocket.* 正規化）。example から実パスワード除去。
- session_loop／VirtualCam／B 非触。

**親判定（2026-08-13）:**
- **Pass。** Keep = O1＋local schema Hotfix。パスワードは gitignore local か env（コミット禁止）。
- 次=**O2** 当てフリ（事前配置見せ消しのみ）。

---

## Phase O2: 当てフリ（OBS 事前配置ソースの見せ消し）

**目的:** AI 発話開始に合わせ、OBS 上の通常ソース⇔事前ドアップソースを **見せ消しのみ**で切替する。default ON・管理画面で OFF。

**確定前提:**
- Python scale／座標拡大 **禁止**。M0／VirtualCam で拡大しない
- OBS に通常用・ズーム用を事前配置。制御は可視性切替のみ
- トリガ: AI 発話開始（既存 first_audio／PLAYING 相当の観測点を子が特定→最小配線）。本番 UI は管理画面（ON/OFF）
- Slack 本番トリガ禁止。session_loop を sleep でブロックしない
- VirtualCam 内 BGV・Bライン・口形パイプライン非触
- 音声ルーティングは O1 どおり（AI＝player→OBS拾い／BGM＝OBS メディア）

**スコープ:**
1. 設定に通常／ズームソース名＋当てフリ default ON
2. 管理画面トグル OFF で無効化
3. AI 発話開始→ズームソース表示／通常非表示（終了または次境界での戻し方針を短く決めて実装）
4. OBS 未接続時は失敗しても Live 継続
5. 短確認: ON で発話開始時に切替／OFF で切替なし。O1 背景/BGM 非破壊

**スコープ外:** スミス（O3）、増殖加速、Python transform アニメ、B 仕上げ

**Pass 基準:**
- [x] default ON で発話開始時に見せ消し切替（実機または同等確認）
- [x] 管理画面 OFF で無効
- [x] scale/座標拡大なし・session_loop 非ブロック・B/VCam 非破壊
- [x] 親向けサマリー＋O3 申し送り 3 行

**子報告要約（2026-08-13）:**
- IN=`first_audio`（bootstrap/warmup 除外）→ `to_thread` 見せ消し。OUT=ターン終了。live overlay OFF で無効＋即通常戻し。
- 実機 `sess_phase11_subj_20260813_152850`: turn1–4 すべて zoomed=1→0。OFF テストも正常。
- Keep: 見せ消しのみ／O1 非触／B・VCam・図A 非破壊。

**親判定（2026-08-13）:**
- **Pass。** Keep = O2。次=**O3** スミス＋音声フィルタ（増殖加速は後続可）。

---

## Phase O3: エージェントスミス＋音声フィルタ

**目的:** 管理画面 **1 ボタン**で、OBS 事前配置クローンソースを表示し、OBS 音声フィルタを ON にして「群唱感」を出す。

**確定前提:**
- クローンは OBS 事前配置（同一 VirtualCam／映像ソースの参照コピー想定）。Python で動的ソース生成は必須にしない
- 制御は可視性＋フィルタ enable（必要なら最小の transform は親承認後のみ。連続 scale アニメ禁止）
- 当てフリ `first_audio` トリガは流用しない（明示ボタン／コマンド）
- AI PCM と BGM メディアは混ぜない（O1 ルーティング維持）
- session_loop を sleep でブロックしない（増殖間隔は管理画面プロセス／別タスク側）
- VirtualCam 内 BGV・Bライン・口形・図A・方式2 非触
- 増殖加速（delay 短縮）は **後続可**（O3 では固定間隔 or 全表示の最小版で可）

**スコープ:**
1. 設定: クローンソース名リスト＋音声ソース名＋フィルタ名（例「スミス効果」）
2. 管理画面 1 ボタン: フィルタ ON＋クローンを順に（または一斉に）表示
3. OFF／リセットボタン（表示解除＋フィルタ OFF）推奨
4. OBS 未接続時は失敗しても Live 継続
5. O1/O2 非破壊の確認

**スコープ外:** 増殖加速の本格演出、Slack 本番トリガ、B 仕上げ、当てフリ改修

**Pass 基準:**
- [x] 1 ボタンでクローン表示＋音声フィルタ ON（実機確認）
- [x] リセット／OFF で元に戻せる
- [x] session_loop 非ブロック・AI/BGM 非混線・B/VCam/O1/O2 非破壊
- [x] 親向けサマリーのみ

**子報告要約（2026-08-14）:**
- 最小版: 一斉表示＋`SetSourceFilterEnabled`。`audio_source` は AI 拾いのみ（BGM 拒否）。session_loop／first_audio 非流用。
- 実機 `sess_phase11_subj_20260814_143226`: 音声・リップ OK。O2 当てフリ維持。turn4 でスミス完了（admin WS）。
- 既定フィルタ名 **`Smith_Effect`**（ASCII）。OBS 側も同名に揃える。

**親判定（2026-08-14）:**
- **Pass。** Keep = O3。OBS 本線（O1–O3）クローズ可。commit `62798bf` / tag `phase-o3-pass`。
- 増殖加速は後続可。次本線=**X1 blink → F1 黒縁**（英語版は X1+F1 後）。

---

## Phase X1: blink 頻度（emo_id 分岐）

**目的:** expression 生成の blink 間隔を emo_id で分岐する。新ファイル不要・最小分岐のみ。

**仕様（正式）:**
| emo_id | `blink_interval_ms` |
| --- | ---: |
| `9_1` / `9_2` | **3000** |
| それ以外 | **5000**（現行 10000 から変更） |

**スコープ:**
1. Live／生成経路で `emo_id` が blink 挿入に届くか **1行確認**（届かない場合は到達点を特定してから分岐）
2. M3: `build_session_expression_timeline_from_chunks.py` または `_insert_blinks` 系に最小分岐
3. 生成 expression で間隔が仕様どおり（数値）
4. 短回帰: 異常な増減なし。主観: 明らかに速すぎ／遅すぎない
5. 図A／口形／OBS／Bライン非破壊

**スコープ外:** F1 黒縁、英語版、B 仕上げ、リップ品質本線化

**Pass 基準:**
- [x] emo_id 到達確認（1行）
- [x] 9_1/9_2→3s、他→5s の生成根拠
- [x] 短回帰＋主観 OK — **生成パス**。Live 主観は未到達
- [x] 親向けサマリーのみ

**子報告要約（2026-08-15）:**
- M3 `build_session_expression_timeline_from_chunks.py`: `--auto_blink` 時 `_insert_blinks`＋emo 分岐。数値 PASS。
- Live: `auto_blink=False`、expr ほぼ t=0 n=1。主観で定期 blink なし（未配線）。idle_silent も同じビルダ経由で未挿入。

**親判定（2026-08-15）:**
- **Pass-with-defer。** Keep = X1 M3 生成分岐。次=**X1b** Live 配線。F1 は X1b 後。

---

## Phase X1b: Live expression に blink 挿入配線

**目的:** Live 経路でも X1 と同じ間隔（9_1/9_2=3000、他=5000）で blink を入れる。待機中（idle_silent）も対象。

**スコープ:**
1. step1 の `_default_expr_chunk`／`_expr_chunk_from_live_emo_events`（または同等到達点）に最小挿入
2. 間隔は X1 と同一。120ms チャンク内の単純 +interval は不可 → **絶対時刻（chunk_start_ms 等）で間引き**
3. idle_silent も同じビルダ経由（待機 6s+ で blink≥1 が主観条件）
4. ログに `source=auto_blink`（または同等）で識別可能に
5. 図A／口形／OBS／B／F1 非破壊。新ファイル不要が原則

**スコープ外:** M0 黒縁、英語版、B 仕上げ、リップ本線化、OBS 改修、M3 生成パスの再設計

**Pass 基準:**
- [x] 待機 6s+ で blink ≥1（ログ根拠）
- [x] 発話中 3s/5s で異常増減なし
- [x] X1 仕様どおりの emo 分岐
- [x] 短回帰・Keep 非破壊・主観 OK

**子報告要約（2026-08-15）:**
- step1: `_insert_live_auto_blinks`＋絶対グリッド。idle_silent も対象。`source=auto_blink`。
- 主観 165005: 待機 blink あり（T1–3）。発話 3s/5s 正常。図A／OBS／B 非破壊。

**親判定（2026-08-15）:**
- **Pass。** Keep = X1b Live 配線。次=**F1** 黒縁（比較レビュー→親 Go→実装）。

---

## Phase F1: M0 FG 黒縁除去（render_core 最小移植）

**目的:** ローカル現行 `render_core.py` を SSOT とし、合格版から **straight-alpha 復元（黒縁対策）差分のみ**を最小移植する。合格版フル置換禁止。

**推奨フロー:**
1. **現行スプライト**で unpremultiply 移植 → edge RGB が黒潰れでない（数値 Pass）
2. **最新スプライト差替**（検証前までに実施可）→ M3.5 合成主観（黒縁・緑白フリンジ・位置）

**手順:** まず現行 vs 合格版の比較レビューのみ → 親 Go 後に実装。

**スコープ:**
- 黒縁差分のみ（warp は現行経路で使う場合のみ）
- edge RGB 数値＋M3.5 合成主観
- 25fps・4ch・位置・view 維持

**禁止:** 合格版フル置換、left7/atlas/disable_fg 等の別機能混入、M0常駐・cache・render loop 破壊、図A／OBS／B 破壊

**Pass 基準:**
- [x] 比較レビューが親承認済み
- [x] 現行スプライトで edge RGB 数値 — **過補正で Revert**（黒潰れは現行で非再現）
- [ ] 最新スプライト差替後の合成主観 — **未着手（不要になった可能性）**
- [x] 位置・view・25fps・4ch 維持（Revert 後）
- [x] 親向けサマリーのみ

**子報告要約（2026-08-15）:**
- unpremultiply → edge 白飽和（sat 全画素）。即 Revert。
- 実装前 Live FG edge は既に黒でない（≈[54–63,130–173,66–75]）。資料の premul≈[7,17,8] は現行 `_blit_bgra` では再現せず。

**親判定（2026-08-15）:**
- **Pass-with-defer（手法 Fail・経路 Keep）。** unpremultiply は現行経路では不適。Keep = 実装前 `render_core`（`_blit_bgra`）。
- **unpremultiply を差替スプライトで再試行しない。**
- 次=**F1s**: 現行スプライトのまま M3.5／VirtualCam 合成主観 1 本。「黒縁がまだ問題か」だけ判定。
  - 目立たない → F1 クローズ。きれいスプライトは後日資産更新。
  - まだ目立つ → きれいスプライト差替 A/B（資産仮説）。render_core 再改修は原因再定義後。

---

## Phase F1s: 現行スプライトで合成主観（実装なし）

**目的:** 現行 `_blit_bgra`＋現行スプライトで、合成時の黒縁が運用上まだ問題かを主観 1 本で決める。コード変更なし。

**Pass 分岐:**
- [x] **A:** 黒縁目立たない → F1 クローズ
- [ ] B: まだ目立つ → きれいスプライト差替（今回は未達）

**子／親主観要約（2026-08-16）:**
- 親 SSOT: `sess_phase11_subj_20260816_141008`（緑バック）。黒縁／白／緑とも運用上目立たず。
- 子オフライン拡大の緑フリンジは運用距離では問題なし。口後半軽止まりは F1s 対象外。

**親判定（2026-08-16）:**
- **F1s Pass（A）。** F1 ラインクローズ。Keep = `_blit_bgra`＋現行スプライト。
- 出さない: render_core 再改修、unpremultiply 再試行、必須差替 A/B。
- きれいスプライトは後日任意。英語版本線は下節 **EN-RT**（2026-08-17 着手）。

---

## 新ライン: 英語版 Realtime（EN-RT・2026-08-17〜）

> **進捗ファイル方針:** 別ファイルは作らない。本節＋下表で EN ラインを管理する（親のみ編集。子は直接編集しない）。
> JP 品質凍結（Phase0–33／freeze）および R/I/B/O/X/F とは **番号空間を分離**（`EN-RT0`, `EN-RT1`, `EN-RT2`, `EN-LIVE1`, `EN-DUR1`, `EN-DUR2`, `Z1`）。
> **計画 SSOT:** `C:\Users\john\Desktop\EN_m3\english_m3_local_integration_precheck.md`（親は計画を作り直さない）。Phase2 オフライン口形パイプライン詳細は `english_mouth_pipeline_phase2.md`。
> JP リポは **現状維持（サブ運用）**。英語は **別リポをメイン運用**。同一リポ `if language==ja/en` は採用しない。

### 前提（実装 SSOT・Keep）

| 項目 | 内容 |
| --- | --- |
| M1 | 同一リポ `C:\dev\M1_LLM_To_M2_TTS_united`（`feature/local-vad-restore`）。JP コマンド同形＋ `--m3_repo_root` / `--m0_repo_root` 切替のみ |
| M3 JP（触らない） | `C:\dev\M3_Live_API_1_united` |
| M3 EN（本線） | `C:\dev\M3_Live_API_1_english`（EN-RT0 で作成） |
| M0 JP（触らない） | `C:\dev\M0_session_renderer_final_1` |
| M0 EN（本線） | `C:\dev\M0_session_renderer_final_1_english`（EN-RT0 で骨格。9 mouth スプライトは EN tree 作成後・EN-RT1 前） |
| Sync | `audio_ms` / `played_audio_ms` が唯一の時刻 ID。変更禁止 |
| 図A / 方式2 | Keep。音声先行 enqueue・口形捨て・ジッタ延長隠し禁止 |
| 運用ベース | N=2・`--no-fast_inmemory`・B/O/X1 Keep。B/O 本線の不用意再開禁止 |
| コード内パス | 新規ハードコード絶対パスを増やさない。EN リポ内は JP と同様の相対構造 |
| CTC | **当面やらない**（資料 EN-RT3。必要時のみ） |

### EN フェーズ一覧

| Phase | 名称 | 状態 | Pass 日 |
| --- | --- | --- | --- |
| EN-RT0 | リポ骨格＋成果物配置＋パス確認 | `pass` | 2026-08-18（Pass-with-defer → EN-RT0b） |
| EN-RT0b | atlas.en.json 配置＋ mouth_ch.png ファイル名 SSOT | `pass` | 2026-08-18 |
| EN-RT1 | English kNN → 9 mouth → M0（Realtime） | `pass` | 2026-08-18（Pass-with-defer: Live主観→EN-LIVE1、id6 GT→EN-DB1） |
| EN-RT2 | Primary Stress Event → kNN 未送信 frame → 160ms Hold | `pass` | 2026-08-18 |
| EN-LIVE1 | 英語 Live 主観 | `pass` | 2026-08-19（Fail→hf 再走 Pass） |
| EN-LIVE1hf | EN kNN ファイル経路 load | `pass` | 2026-08-19 |
| EN-DUR1 | 英語 1ターン長文ストレス（口頭） | `hold` | 2026-08-20（図A短ターンOK・長文未達） |
| EN-DUR1b | 英語 1ターン無人長尺（trigger 例外） | `hold` | 2026-08-20（trigger到達・90s未達） |
| EN-DUR1c | DUR専用 prompt_dir＋idle 0 無人長尺 | `pass` | 2026-08-20（Pass-with-defer。手元長文・無人PCM未着） |
| EN-DUR2 | 英語 多ターン（12t。4t 延長） | `pass` | 2026-08-20 |
| Z1 | Zoom 配信検証（JP + EN） | `pass` | 2026-08-21（片方向。再開しない） |
| Z2 | Zoom 受信→M1 mic（OS 分離ミックス） | `hold` | 2026-08-22（受信 virtual mic 無し。Fail ではない） |
| Z2b | Voicemeeter Banana 導入＋JP スマホ確認 | `pass` | 2026-08-22 |
| OS5 | ⑤相手 BGM を mic に入れない（NVIDIA OS） | `pass` | 2026-09-16（Pass-with-note。コードなし。耳 Pass） |
| D2 | Zoom 手順の Z2b / Zoom+NB 分離 docs | `pass` | 2026-09-16（Pass-with-note。`docs/ops_zoom_nb.md`。ops_zoom 非触） |
| D3 | 壁時計運用メモ（ops_zoom_nb #壁時計） | `pass` | 2026-09-17（Pass-with-note。ops_zoom_nb #壁時計のみ。ops_zoom 非触） |
| X1c | Live 既定 blink 5000→3000 | `pass` | 2026-09-18（Pass-with-note。3s 採用。M3 5000 defer） |
| Z3 | Discord 会話（OS5/Z2b 配線のまま。コードなし） | `pass` | 2026-09-19（Pass-with-note。耳 Pass。正本=`225459`） |
| Voizard | 出側 OS（player→Voizard→CABLE Input。コードなし） | `in_progress` | —（2026-09-20 保留。公式サンプル未聴取。Pass/捨ては今決めない） |
| E1c | イベント投入後の Live 切断（API 1007）計測 | `pass` | 2026-09-21（Pass-with-note。実装なし。mute 中空 `activity_end`。Keep All 実施） |
| E1d | mute 中は VAD が activity_start/end を送らない | `pass` | 2026-09-21（Pass-with-note。mute continue を VAD 前へ。Keep All 実施）。2026-09-22 確認4本 4/4。1007 なし |
| G1hf | 「今すぐ割り込め」偽 PLAYING／1回限り | `pass` | 2026-09-22（Pass-with-note。stale PLAYING は投入。本物 discard 残。Keep All 実施）。ゲート確認4本（投入後無音は別件） |
| G1m | 割り込み投入→反映の計測（実装なし） | `pass` | 2026-09-23（Pass-with-note。sent 19。主因=システム。Keep All 実施） |
| L8 | 待機顔固着（BUFFERING＋last FG） | `pass` | 2026-09-23（Pass-with-note。種2の表示選択。種1の秒は残る。Keep All `5878c0e` / `phase-l8-pass`。Fail に戻すな） |
| L8種1 | 種1の歩行先に閉口 FG があるか | `pass` | 2026-09-23（Pass-with-note。Hold。閉口一致 1123/4143。コードなし。L8 は pass のまま） |
| 割り込み実装 | G1m のシステム主因（PLAYING に乗らない） | `pass` | 2026-09-24（Pass-with-note。Hold。復帰条件は 0。供給の空きは一箇所に寄らない。コードなし。`phase-int-pass` は Pass に数えない） |
| 種1既存絵 | 種1の19秒。既存 BGV／閉口 FG が使えるか | `pass` | 2026-09-24（Pass-with-note。Hold。BGV 1枚は使えない。閉口 FG 0/1582。コードなし。19秒は残る） |
| （backlog） | EN-DB1 knn GT 穴（id6=0 / id4=1） | — | Hold の前提ではない。DB 再作成時 |
| （backlog） | angry `leftdown` / `rightup` 欠 | — | 資産追加時は `_` なし。今は捏造しない |
| （backlog） | EN 顔上下動時 BGV↔M0 ズレ | — | B 残差の EN 再発。EN-DUR2 T6 / Z1 でも観察。今は再開しない |
| （backlog） | EN 本番システムプロンプト運用 | — | 方針のみ確定（下節）。**今は prompts_en / JP prompts 非編集** |
| EN-RT3 | CTC Alignment（Wav2Vec2 等） | `deferred` | 当面やらない |

### 日本語併用（切替のみ）

```text
JP: --m3_repo_root C:\dev\M3_Live_API_1_united  --m0_repo_root C:\dev\M0_session_renderer_final_1
EN: --m3_repo_root C:\dev\M3_Live_API_1_english --m0_repo_root C:\dev\M0_session_renderer_final_1_english
    --stream_mouth_gt_glob data/knn_db/en_10files.phoneme_gt.f1f2.json
EN Live:
  --prompt_dir C:\dev\M1_LLM_To_M2_TTS_united\configs\prompts_en
  --output_audio_transcription
pose/bg は当面 JP/M3.5 絶対パスのまま（口スプライトだけ M0 EN）。
```

Live API 自体は共通。切替は repo root・gt_glob・（Live時）prompt_dir。JP 既定 `configs/prompts` は上書きしない。

### Desktop 成果物ギャップ（親確認・2026-08-17）

ルート: `C:\Users\john\Desktop\EN_m3`

| 項目 | 判定 |
| --- | --- |
| `mouth_schema.py` / `knn_predictor.py` | **Desktop 直下に存在**（当初「未同梱」懸念は解消。正規先は `src/m3p/live/`） |
| `english-m3-phase2-snapshot.bundle` | **検出済**（子・`C:\Users\john\Desktop\EN_m3\english-m3-phase2-snapshot.bundle`、約20.5MB）。EN-RT0 は未展開で正（配置リスト外） |
| 9 mouth PNG | `EN_m3` 未検出は正しい。一次ソース `C:\Users\john\Desktop\EN_img9` → M0 EN `assets/` 構造維持コピー済（+576、合計774） |
| スプライトファイル名 | **PNG SSOT = `mouth_ch.png`**（親追記 2026-08-18）。`mouth_sh.png` は今後使わない。論理 key / mouth_id 6 は `mouth_sh` 維持（knn_db 互換）。atlas は `mouth_sh`→`mouth_ch.png` |
| スプライト view 名 | **`_` なしに統一**（angry も leftdown 等。ユーザーが EN_img9 と M0 EN を手動正規化済）。欠: angry `leftdown`（用意漏れ）と `rightup`。追加時も `_` なし |
| `atlas.en.json` | front 最小＋欠 view は同 mouth の front fallback（EN-RT1）。他 view フォルダは実在。全 view 展開は任意 |

正規相対配置（資料準拠・EN リポ内）:

```text
src/m3p/live/mouth_schema.py
src/m3p/live/knn_predictor.py
src/m3p/live/primary_stress_text_events.py
tools/run_english_mouth_pipeline.py
tools/knn_from_formant_raw_to_mouth_timeline.py
tools/apply_g2p_override_to_mouth_id_timeline_stress_hold.py
tools/apply_silence_gate_to_m0_mouth_timeline.py
tools/convert_mouth_id_to_m0_mouth.py
tools/offset_mouth_timeline.py
tools/smooth_mouth_timeline.py
data/knn_db/en_10files.phoneme_gt.f1f2.json
data/knn_db/en_1.phoneme_gt.f1f2.json … en_10.…
data/phonemes/1.phonemes.json … 10.…
data/formant_raw/1.formant.raw.json … 10.…
```

M0 EN（資料準拠）:

```text
configs/smoke_pose_english_front.yaml
timelines/mouth/en/mouth_current_en.json
```

---

## Phase EN-RT0: リポ骨格＋成果物配置＋パス確認

**目的:** 英語メイン運用の箱を作る。Realtime kNN 配線・Hold・M1 ロジック変更はしない。

**設計決定:**
- JP `M3_Live_API_1_united` / `M0_session_renderer_final_1` / M1 作業ツリーへ EN 成果物を混入しない
- M3 EN は JP M3 をベースに **`.git` 除外コピー** → 新規 `git init`（JP origin を共有しない）。bundle があれば補助、無くても Desktop ファイルで可
- EN リポ内パスは JP と同じ相対構造。新規絶対パス・`if language` 切替は禁止
- 9 mouth スプライト一次ソースは `C:\Users\john\Desktop\EN_img9`。M0 EN `assets/` へ **構造維持コピー**（子実施・手作業不要）。口形ファイル名は `mouth_schema` と突合し、不一致は捏造せず欠落表へ。JP 6 mouth 流用禁止

**Pass 基準:**
- [x] `C:\dev\M3_Live_API_1_english` が存在し、上表の正規相対パスに成果物が載っている
- [x] `C:\dev\M0_session_renderer_final_1_english` 骨格あり（yaml / mouth_current_en を正規名で配置）
- [x] JP M3/M0/M1 に EN ファイル追加なし（確認方法をサマリーに明記）
- [x] `mouth_schema.py` が `src/m3p/live/` から import できる（9 id = 0–8）
- [x] 教師 DB `data/knn_db/en_10files.phoneme_gt.f1f2.json` が存在する
- [x] `(8)` `(1)` `(3)` が正規名に整理済み
- [x] `EN_img9` → M0 EN `assets/` 構造維持コピー済み（件数・代表パス・mouth_schema 突合をサマリー）
- [x] M1 / session_loop / 図A / 方式2 を変更していない
- [x] 親向けサマリーのみ（diff/ログ全文なし）

**子報告要約（2026-08-18）:**
- M3 EN initial commit `2f961bc`（孤立 git）。M0 EN は `.git` なし。
- PNG: コピー前198（JP sprites 残）→ 後774（+576）。代表 `assets/normal/front/mouth_o.png`。M3 EN PNG=0。
- 突合時: `mouth_sh.png` は `normal/front` のみ1、他63は `mouth_ch.png`。親追記で **ファイル名は mouth_ch に統一済**（`mouth_sh.png` 不使用）。
- bundle 検出・未展開は正。`atlas.en.json` 当時未配置。`<expr>/<view>/` 維持（JP の `<expr>_<view>` 未平坦化は正）。

**親判定（2026-08-18）:**
- **Pass-with-defer。** 箱・配置・JP非混入は達成。Keep = 別リポ＋相対構造＋PNG構造維持。
- defer → **EN-RT0b:** Desktop `atlas.en.json` を M0 EN へ配置。PNG SSOT=`mouth_ch.png`。論理 key `mouth_sh`（id 6）は維持。
- 出さない: 平坦化、bundle 展開、Realtime kNN、knn_db の mouth_key 一括リネーム、JP 混入。
- M0 EN に git なしは残メモ（EN-RT0 Fail にしない）。

---

## Phase EN-RT0b: atlas.en.json 配置＋ mouth_ch.png ファイル名 SSOT

**目的:** EN-RT0 の defer を閉じ、EN-RT1 の M0 参照がファイルとして解決できるようにする。Realtime 配線はしない。

**設計決定:**
- `C:\Users\john\Desktop\atlas.en.json` → `C:\dev\M0_session_renderer_final_1_english\assets\atlas.en.json`
- **PNG ファイル名 SSOT = `mouth_ch.png`。`mouth_sh.png` は使わない。**
- **論理 key / mouth_id 6 は `mouth_sh` のまま**（`convert_mouth_id_to_m0_mouth` と knn_db の `mouth_key` を一括変更しない）
- `mouth_schema.sprite_name` と atlas のパス末尾だけ `mouth_ch.png` にする。atlas キー `mouth_sh` は残し、同じ PNG を指す。`mouth_ch` キーを足してよい
- Desktop atlas は `front/mouth_*.png`。実体は `assets/<expr>/<view>/`。**平坦化禁止。** atlas パスが 0 件ヒットなら `normal/front/` 接頭辞の最小修正のみ（EN コピー。Desktop 原本は触らなくてよい）
- JP M0/M3/M1 書き込み禁止。M3 EN に PNG を置かない

**Pass 基準:**
- [x] M0 EN `assets/atlas.en.json` が存在し、yaml の `atlas.atlas_json` と一致
- [x] M0 EN に `mouth_sh.png` が 0。`mouth_ch.png` が view 横断で存在する
- [x] `mouth_schema` の id6 `sprite_name` が `mouth_ch.png`。import で id 0–8 維持
- [x] atlas 上の mouth パスが、少なくとも `normal/front` の 9 枚に Test-Path で当たる（sh ではなく ch）
- [x] knn_db の `mouth_key` は未一括リネーム
- [x] 構造維持（`<expr>/<view>/`）。Realtime / 図A / 方式2 / M1 未変更
- [x] JP 非混入。親向けサマリーのみ

**子報告要約（2026-08-18）:**
- atlas コピー後 `front/` は 0 件 → EN コピーのみ `normal/front/` 接頭辞。Desktop 原本未編集。
- `mouth_sh.png`=0 / `mouth_ch.png`=64（`normal/front` の1枚をリネーム、捏造なし）。
- schema id6 `(mouth_sh, mouth_ch.png)`。atlas 9/9 HIT。`mouth_ch` キーも HIT。
- 残差: `{expr}_{view}` vs `<expr>/<view>/`、angry の `left_down` vs 他 `leftdown`、`rightup` 欠、atlas は front のみ。

**親判定（2026-08-18）:**
- **Pass。** ファイル名 SSOT と atlas front 接続は閉じた。Keep = `mouth_ch.png`＋論理 key `mouth_sh`＋`<expr>/<view>/`。
- 次=**EN-RT1**。平坦化しない。renderer/atlas 側でパス解決。Stress Hold / CTC は対象外。

---

## Phase EN-RT1: English kNN → 9 mouth → M0（Realtime）

**目的:** 資料どおり Realtime kNN を主経路にする。English 9 mouth で chunk 生成し M0 EN が描けること。Primary Stress Hold は EN-RT2。CTC はやらない。

**設計決定:**
- 経路: Formant → Realtime kNN（`k=9`、DB=`data/knn_db/en_10files.phoneme_gt.f1f2.json` のみ）→ mouth_id 0–8 → 120ms chunk → M0 EN
- M1 起動は JP と同形＋ `--m3_repo_root` / `--m0_repo_root` を EN へ。`if language` 禁止
- session_loop の `data/knn_db/*.f1f2.json` は EN では JP 残骸＋ `en_1..10` とマージ DB が混ざる。**EN 起動は `en_10files` 単独**（CLI 追加は可。JP default は変えない）
- M1 は EN knn を `mod._load_knn_db` で読む。EN ツール側にエイリアスを足してよい（M1 の図Aは触らない）
- スプライトは **平坦化しない**。M0 EN のみ `<expr>/<view>/` を解決。欠 view は atlas fallback（front）。`left_down` vs `leftdown`、`rightup` 欠は捏造せず欠落表
- atlas は front 最小で Pass 可。全 view 展開は必須にしない
- PNG SSOT=`mouth_ch.png`。論理 key は `mouth_sh`
- 運用 Keep: 方式2、図A、N=2、`--no-fast_inmemory`、audio_ms、音声先行 enqueue 禁止
- JP M3/M0 と M1 の JP 経路は壊さない。EN 専用変更に閉じる

**Pass 基準:**
- [ ] EN kNN が mouth_id 0–8 を出す（`en_10files`、k=9）。JP 6 mouth DB を混在させていない
- [ ] M0 EN が 9 mouth PNG を `<expr>/<view>/` から読める（少なくとも normal/front）
- [ ] 図A維持: KNN→M0完了→enqueue。AUDIO_BEFORE_M0=0
- [ ] Live 1 ターン、または同等の realtime chunk 経路（親は Live 1 ターン推奨）
- [ ] Stress Hold / CTC 未配線
- [ ] JP 非混入。親向けサマリーのみ

**Pass 基準:**
- [x] EN kNN が mouth_id 0–8 を出す（`en_10files`、k=9）。JP 6 mouth DB を混在させていない — **接続済。分布は DB 偏りで 4/6 未出**
- [x] M0 EN が 9 mouth PNG を `<expr>/<view>/` から読ける（少なくとも normal/front）
- [x] 図A維持: KNN→M0完了→enqueue。AUDIO_BEFORE_M0=0 — **enqueue 順未変更として確認**
- [x] Live 1 ターン、または同等の realtime chunk 経路 — **同等経路で確認。Live 主観は defer**
- [x] Stress Hold / CTC 未配線
- [x] JP 非混入。親向けサマリーのみ

**子報告要約（2026-08-18）:**
- DB 219 points / k=9 / EN は `--stream_mouth_gt_glob` で `en_10files` のみ。JP glob default 維持。
- M0 EN は `<expr>/<view>/`。欠 view は同 mouth の front。id6 key=`mouth_sh` → PNG=`mouth_ch.png`。
- 代替検証 mouth_id: `{0:833,1:9,2:61,3:8,5:14,7:94,8:33}` n=1052。4/6 未出。en_10files は id6=0 / id4=1。
- Live 1ターン未実施（この子セッションに mic/VCam/OBS なし）。
- 親追記: angry view 名はユーザーが `_` なしへ正規化済。欠は angry `leftdown` と `rightup`。

**親判定（2026-08-18）:**
- **Pass-with-defer。** Realtime kNN→9 mouth→M0 EN は接続。Keep = en_10files / k=9 / `<expr>/<view>/` / JP default glob 維持 / `--stream_mouth_gt_glob`。
- defer の整理（下表）。**次本線=EN-RT2**（Hold）。Live 主観は EN-LIVE1。id6 GT は EN-RT2 の Gate にしない（Hold は primary stress 母音）。

| 残件 | 扱い |
| --- | --- |
| angry view `_` なし正規化 | **済（ユーザー手動）。Keep。** 子作業なし |
| angry `leftdown` / `rightup` 欠 | backlog。資産追加まで捏造しない |
| atlas 非 front 展開 | 任意。fallback Keep |
| en_10files id6=0 / id4=1 | **EN-DB1 backlog。** RT2 非Gate |
| Live 主観 | **EN-LIVE1。** 先に `--prompt_dir configs/prompts_en`（同名 txt）。JP `configs/prompts` は触らない。親承認後 |

**EN プロンプト切替（親確定・Live 前必須）:**
- 既存 CLI `--prompt_dir` を使う。`if language` も JP ファイル上書きも禁止
- JP 既定: `<m1>/configs/prompts`
- EN: `<m1>/configs/prompts_en` に **同名ファイル一式** を新規作成し、起動時だけ `--prompt_dir` を向ける
- EN-RT2 では prompt 作業をしない

---

## Phase EN-RT2: Primary Stress Event → 未送信 kNN frame → 160ms Hold

**目的:** 資料 EN-RT2。G2P は主経路にしない。Realtime kNN の結果に対し、**未送信 frame だけ** Primary Stress 母音を 160ms Hold する。

**設計決定:**
- 経路: Transcript → g2p_en → Primary Stress Event → 未送信 kNN frame → 160ms Hold → chunk / M0
- 既存 `src/m3p/live/primary_stress_text_events.py` を使う。word onset は OFF。`min_hold_ms=160`
- revision は検知のみ。既送信 chunk の取消しはしない
- Hold は **enqueue 前の未送信 mouth frame のみ**。図A（KNN→M0→enqueue）と音声先行 enqueue 禁止は維持
- id6 GT 空は本 Phase の Fail 理由にしない（Hold 対象は primary stress 母音）
- JP プロンプト / `--prompt_dir` / Live 主観は対象外。CTC 禁止
- `if language` 禁止。JP M3/M0 書き込み禁止

**Pass 基準:**
- [x] Primary Stress Event が incremental transcript から出る
- [x] 未送信 kNN frame に 160ms Hold が乗る（既送信は不変）
- [x] 図A / AUDIO_BEFORE_M0=0 / 方式2 維持
- [x] 親向けサマリーのみ

**子報告要約（2026-08-18）:**
- Hold は `_process_audio_chunk_knn_sync` 末尾（KNN 後、M0/enqueue 前）。JP は hold モジュール無し → no-op。
- sent = 当該 chunk push 直前の `pipeline_audio_end_ms`。未送信 = `t_ms >= sent_ms`。VAD 非活性 / mouth_id=0 は Hold しない。revision は検知のみ。
- オフライン: 母音 run 40ms→160ms。`t_ms < sent_ms` 不変。windows=6 / applied=6 / lengthened=4。
- Live 未実施。`--output_audio_transcription` 既定 OFF。runtime に g2p-en + nltk。

**親判定（2026-08-18）:**
- **Pass。** Keep = 未送信のみ 160ms Hold、図A順（KNN→Hold→M0→enqueue）、JP no-op。
- **Live 主観はまだ不要。** EN-LIVE1 は prompt 切替と親承認のあと。CTC / EN-DB1 / 欠 view はやらない。

**EN-LIVE1 前提（親承認済み・2026-08-18 発行）:**
- `configs/prompts_en/` 同名 txt ＋ `--prompt_dir`（JP `configs/prompts` 非上書き）
- EN 起動に `--output_audio_transcription`
- g2p-en + nltk（M1 `.venv` は子が投入済）
- transcript 遅れは仕様（既送信は戻せない）
- pose/bg は JP/M3.5 資産のまま可

---

## Phase EN-LIVE1: 英語 Live 主観

**目的:** JP 実働主観コマンドを差分だけで英語 Live に通し、口形・Hold が破綻しないことを見る。実装本線（RT）の新規設計はしない。

**設計決定:**
- 起動は JP 確認済みコマンドがベース。作り直さない
- 必須差分: m3/m0 EN、`--prompt_dir` EN、`--output_audio_transcription`、`--stream_mouth_gt_glob` = `en_10files` のみ
- `configs/prompts_en` は同名 txt の新規。JP `configs/prompts` は無断上書き禁止。`if language` 禁止
- pose/bg/m35 は **JP 絶対パスのまま**（口スプライトは `--m0_repo_root` EN）
- Keep: 方式2 VAD、N=2、`--no-fast_inmemory`、jitter 300/240、talkover/event/OBS 系ファイル、mic/audio device
- スコープ外: CTC、EN-DB1、欠 view、B/O 再開、ジッタ延長

**Pass 基準:**
- [x] `configs/prompts_en` が同名で存在し、JP `configs/prompts` が未変更
- [x] 英語で音声返答する（4 ターン想定、主観） — hf 再走で Pass
- [x] 口形が変化する（固着しない） — 短いフリーズは観察（Gate にしない）
- [x] Hold でクラッシュ／図A破壊なし。AUDIO_BEFORE_M0 悪化なし
- [x] JP 経路を壊す変更なし
- [x] 親向けサマリーのみ

**子報告要約（2026-08-18）:**
- SESSION `sess_en_live1_subj_20260818_222706`。transcription は英語 4 ターン。player/OBS は無音。mouth/M0 未生成。
- AUDIO_BEFORE_M0=0 だが emitted=0 / PLAYING=0（enqueue なし）。
- Blocker: Live KNN が `ModuleNotFoundError: m3p.live.knn_predictor` を 475 回。session_loop が先に JP `m3p` を bind し、EN knn スクリプトの import が JP パッケージを見る。

**親判定（2026-08-18）:**
- **Fail。** prompts_en と起動差分は Keep。KNN import を **EN-LIVE1hf** で直す。
- 採用: Hold と同様の **ファイル経路 load**（`knn_predictor` / 必要なら `mouth_schema`）。`sys.path` 追加だけでは既 import の JP `m3p` を解けない。
- 出さない: JP M3 へ EN ファイル混入、`if language`、PYTHONPATH で `m3p` 全体差替（MouthStreamerOC が壊れる）、ジッタ延長、CTC。

**親再判定（2026-08-19）:**
- **Pass。** Blocker は EN-LIVE1hf で解消。SESSION `sess_en_live1_subj_20260819_140651`。
- Keep: prompts_en / en_10files / EN m3・m0 切替 / `_preload_knn_script_live_deps`
- 観察（非Gate）: ターン後半の短い口フリーズ（turn2 tail の M0 lock/png_wait 候補）。トーク被りは応答が速いため。ジッタ延長しない。

---

---

## Phase EN-LIVE1hf: EN kNN をファイル経路 load

**目的:** EN knn スクリプトが JP `m3p` に吸い込まれないようにする。主観は hotfix 後に同じ EN コマンドで再走。

**設計決定:**
- 挿入点: `_load_knn_runtime_module` の `exec_module` 前
- `knn_script` の M3 root に `src/m3p/live/knn_predictor.py` があれば、Hold と同じ `_load_module_from_path` で `mouth_schema` → `knn_predictor` を `sys.modules` に載せてから knn スクリプトを exec
- ファイルが無い JP M3 は no-op（現行どおり）
- 図A・gt_glob・prompts・jitter は触らない

**Pass 基準:**
- [x] EN Live で `knn_predictor` ModuleNotFoundError が 0
- [x] chunks_n / mouth が生成される
- [x] JP knn 経路を壊す変更なし（ファイル無しなら preload しない）
- [x] 同じ EN-LIVE1 コマンドで再走。親向けサマリー＋主観

**子報告要約（2026-08-19）:**
- `_preload_knn_script_live_deps` を `_load_knn_runtime_module` の exec 直前。Hold と同じ `_load_module_from_path`。JP は no-op。
- ModuleNotFoundError=0。`[knn][preload]` 1 回。chunks_n=262。knn_done=enqueue_done=m0_done=483。AUDIO_BEFORE_M0=0。
- Hold applied>0 が 21。MouthStreamerOC は JP bind のまま。

**親判定（2026-08-19）:**
- **Pass。** Keep = `_preload_knn_script_live_deps`。EN-LIVE1 を Pass に戻す。
- 英語実装本線（RT+LIVE1）はクローズ。**次本線=検証ライン EN-DUR1 → EN-DUR2 → Z1**（2026-08-20）。CTC / EN-DB1 / 欠 view は出さない。push/merge は本線外（ユーザー判断）。

---

## 新ライン: 英語検証／配信（EN-DUR / Z・2026-08-20〜）

> 実装本線（EN-RT / EN-LIVE1）はクローズ。以降は **運用確認**（長尺→多ターン→Zoom）。図A非破壊。品質 Phase の再開ではない。
> コマンドは **一から作らない**。EN-DUR は EN-LIVE1 4t をベース。JP 長尺の synth / `response_trigger` / `silence 600` は盲目コピー禁止。
> Zoom は別 Phase。着手時にユーザーが旧コマンドを添付する。

### コマンド差分（親固定・EN-DUR1）

ベース = EN-LIVE1 4t（Pass）。JP 長尺は「1ターン長文」の意図だけ借りる。

| 項目 | EN-LIVE1 4t | JP 長尺 | EN-DUR1 |
| --- | --- | --- | --- |
| `--m3_repo_root` / `--m0_repo_root` | EN | JP | **EN Keep** |
| `--prompt_dir` | `configs/prompts_en` | `configs/prompts` | **prompts_en Keep**（JP prompts 非上書き） |
| `--output_audio_transcription` | ON | ON | Keep |
| `--stream_mouth_gt_glob` | `en_10files` | （なし） | **en_10files Keep** |
| `--turns` | 4 | 1 | **1** |
| `--gap_s` | 1.0 | 0.5 | 1.0 Keep（1t では実質無影響） |
| `--turn_idle_wait_s` | 2.5 | 3.0 | 2.5 Keep |
| `--turn_first_audio_timeout_s` | 60 | 90 | **90**（長文生成待ち。ジッタではない） |
| `--mic_send_max_s` | 25 | 18 | **25 Keep**（EN 運用。JP 18 に下げない） |
| `--mic_vad_silence_ms` | 350 | 600 | **350 Keep**（R クローズ後の通常。600 に戻さない） |
| synth cable | なし | あり | **なし**（実 mic。EN-LIVE1 と同じ） |
| `--response_trigger` | なし | JP 長文 txt | **なし**（盲目コピー禁止。オペレーターが英語で長返答を依頼） |
| `--audio_priority_mode` / `--no-knn_inmemory` / `--skip_archive_pcm` / `--knn_incremental` / `--m0_worker_port` / `--mic_vad_debug` | なし | あり | **なし** |
| 出力デバイス CLI | `--audio_device 19` | `--ai_audio_output_device 19` | **`--audio_device 19` Keep** |
| N=2 / `--no-fast_inmemory` / jitter 300/240 | あり | あり | Keep |
| battle / event / bg_override ファイル | あり | なし | **EN-LIVE1 Keep** |
| pose / bg / m35 | JP 絶対パス | 同 | Keep（口スプライトだけ M0 EN） |

EN-DUR2（予約）: 同じ EN-LIVE1 4t を `--turns 12` へ。必要なら `gap_s` / `turn_idle_wait_s` のみ。通常パスへ trigger を残さない。
Z1（予約）: JP と EN の両方。コマンドはユーザー添付後に親が固定。今は着手しない。

---

## Phase EN-DUR1: 英語 1ターン長文ストレス

**目的:** EN-LIVE1（短 4t）の延長として、**1 ターン長文**で口・供給・図Aが破綻しないことを主観＋ログ要約で確認する。新規設計・品質チューニングはしない。

**設計決定:**
- 起動は EN-LIVE1 4t コマンドがベース。上表の差分以外は変えない
- JP 長尺の synth / trigger / silence 600 はコピーしない
- オペレーターが英語で「長く話して」と依頼する（テキストトリガ新設禁止）
- Keep: 方式2、図A、N=2、`--no-fast_inmemory`、audio_ms SSOT、jitter 300/240、silence 350
- 短い口フリーズ（EN-LIVE1 観察）は Gate にしない。ジッタ延長で隠さない
- スコープ外: EN-DUR2、Z1、CTC、EN-DB1、欠 view、B/O 再開、本番システムプロンプト、push/merge
- 実装は **Blocker があるときだけ**親へ報告。勝手に直さない（LIVE1hf 型は親承認後）

**Pass 基準:**
- [ ] 1 ターンで英語の長め返答が最後まで鳴る（主観）
- [ ] 口形が変化する（全程固着しない）。短い局所フリーズは観察メモ可
- [ ] 図A非破壊: AUDIO_BEFORE_M0=0、enqueue 到着順、通常 `clear_queue` 0（割り込み例外以外）
- [ ] 方式2 / N=2 / `--no-fast_inmemory` / jitter 300/240 / silence 350 維持
- [ ] JP M3/M0 / `configs/prompts` 非破壊。親向けサマリーのみ（diff/ログ全文なし）

**Fail:** クラッシュ、無音、口が全程固着、AUDIO_BEFORE_M0>0、JP 経路破壊、ジッタ延長や口形捨てで症状隠し。

**子報告（2026-08-20）:**
- 142252 / 143157。AI 音声・口変化あり。AUDIO_BEFORE_M0=0、clear 実体 0、ModuleNotFound 0。Keep 維持。コード差分なし。
- 長文未達。transcription は短文（世間話／tuna 2文途中切れ）。
- 主因候補: (1) `prompts_en/00_base_system.txt` が "Keep replies short, about one sentence."（JP prompts も1文。未編集） (2) `turn_idle_wait_s=2.5` 対 player pending（tail 未 drain でプロセス終了しうる）。図A破壊ではない。
- 運用メモ: EN 主観はオペレーター手元起動を推奨。

**親判定（2026-08-20）:**
- **Hold。** 短ターンとしての口・供給・図Aは動く。1ターン長文ストレスは未達。EN-DUR2 に進まない。
- 口頭「長く」だけでは `prompts_en` の1文制約を越えられない。`prompts_en` 本番は触らない（B 不採用。本番プロンプト運用は backlog）。
- ユーザー希望 = **無人長尺のあと手元主観**。次 = **EN-DUR1b**（C+D の DUR 専用例外）。通常ターンの trigger 本線復活はしない。

---

## Phase EN-DUR1b: 英語 1ターン無人長尺（DUR 専用 trigger 例外）

**目的:** EN-DUR1 の長文未達を、**無人 1 ターン長尺**で再現し、その後オペレーター手元主観も取る。図A非破壊。品質チューニング・prompts_en 本番変更はしない。

**設計決定（親 Go・C+D）:**
- 通常パスは `--skip_response_trigger` default True のまま。argparse 既定を変えない
- DUR 起動だけ `--no-skip_response_trigger` + **EN 専用** 英語長文 txt（新ファイル。JP `phase10_stress_long_trigger.txt` を使わない／日本語で話せと書かない）
- 無人: 既存 `tools/phase1_play_synth_speech_to_cable.py` で VAD 窓に入れる。**方式2は維持**（synth は activity 用。server VAD 復活禁止）
- `turn_idle_wait_s` を **20**（再生 tail drain 待ち。ジッタ 300/240 は変えない）
- 入れない: silence 600、`audio_priority_mode`、`--no-knn_inmemory`、`--skip_archive_pcm`、`--knn_incremental`、`--m0_worker_port`、`--mic_vad_debug`
- `prompts_en` / JP `configs/prompts` / JP M3/M0 は触らない
- session_loop 本線ロジック変更なし（既存 CLI のみ）

### コマンド差分（親固定・EN-DUR1b）

ベース = EN-DUR1 コマンド。追加例外だけ。

| 項目 | EN-DUR1 | EN-DUR1b |
| --- | --- | --- |
| `--turns` | 1 | 1 Keep |
| `--mic_vad_silence_ms` | 350 | **350 Keep** |
| jitter | 300/240 | Keep |
| `--turn_idle_wait_s` | 2.5 | **20**（drain。ジッタではない） |
| `--response_trigger` | なし | **DUR 起動のみ** `tools/en_dur1_stress_long_trigger.txt` |
| `--skip_response_trigger` | default True | この起動だけ `--no-skip_response_trigger` |
| synth | なし | **無人ランのみ**。delay_s=4 / voice_s=2.5 / tail_silence_s=1.0 |
| 無人 mic / synth device | mic=1（実マイク） | **ケーブル組**。案: synth `--device 6` → `--mic_input_device 4`（JP 長尺と同じ組）。EN-LIVE1 の mic 1 は手元主観用。違うならユーザーが番号置換 |
| 手元主観 | — | synth なし、`--mic_input_device 1`、trigger は残す（prompts_en 1文のまま口頭だけでは長文にならない） |

**手順:** (1) 無人ラン → ログ要約 (2) 同じ trigger で手元主観（synth なし）。EN-DUR2 にはまだ進まない。

**Pass 基準:**
- [ ] 無人 1 ターンで英語が **短文で終わらず** 長く続く（目安: 数十秒以上。90s 未達は観察可、2〜3言で終わりは Fail）
- [ ] 口形が変化する。短い局所フリーズは観察メモ（Gate にしない）
- [ ] 最後まで鳴る／プロセスが tail 前に殺して切らない（`pending_ms` 対 idle 20 を要約）
- [ ] AUDIO_BEFORE_M0=0、通常 clear 0、方式2 / N=2 / no-fast_inmemory / jitter 300/240 / silence 350
- [ ] default skip_trigger 未変更。JP prompts / prompts_en 未変更
- [ ] 手元主観メモ（ユーザー実施。子はコマンドを渡す）
- [ ] 親向けサマリーのみ

**Fail:** 短文のまま、無音、図A破壊、既定 skip を False に恒久化、silence 600 混入、prompts_en 上書き。

**子報告（2026-08-20）:**
- 無人 `sess_en_dur1b_unatt_20260820_145056`: Fail。synth delay 4 より先に I1 `idle_utterance_s=3` が発火。`first_turn_prime` が JP idle 短文を text 送信。`--no-skip` でも `already_fired_in_mic` で EN 長尺 trigger 未送。mic `has_spoken=False`。transcription 2文数秒。AUDIO_BEFORE_M0=0。
- 手元 `sess_en_dur1b_subj_20260820_145614`: trigger 送信。体感 4–5文。モデルが「short のみ許可」と明言。90s なし。queued≈25s / [OK] played≈15s pending≈10s。AUDIO_BEFORE_M0=0。図A/口/音声は短〜中ターンとして動く。
- コード: `tools/en_dur1_stress_long_trigger.txt` 新規のみ。session_loop / argparse skip 既定 / prompts_en 未変更。
- 観察（本線外）: EN 化後の BGV↔M0 上下ズレが JP より大きい気がする → 既存 backlog。DUR では触らない。

**親判定（2026-08-20）:**
- **Hold。** trigger 例外パスは手元で到達。無人は I1 競合で未到達。90s Gate は `prompts_en` 一文制約が勝つ。EN-DUR2 に進まない。
- 本番 `prompts_en` は触らない（backlog「EN 本番システムプロンプト」）。I1 default 3.0 も変えない。
- 次=**EN-DUR1c**: DUR 専用 `configs/prompts_en_dur`（コピー＋長さ行のみ）＋無人は `--idle_utterance_s 0`（既存 CLI。I1 Keep 破壊ではない）。

---

## Phase EN-DUR1c: DUR専用 prompt_dir＋idle 0 無人長尺

**目的:** 長文ストレスを、本番 `prompts_en` を変えずに通す。I1 競合を無人ランだけ既存 CLI で避ける。図A非破壊。session_loop 本線は触らない。

**設計決定:**
- `configs/prompts_en` は **コピーして** `configs/prompts_en_dur` を新設。同名ファイル一式。**長さ行だけ**緩める（"Keep replies short, about one sentence." を長尺許可に置換）。emo 規則はそのまま
- JP `configs/prompts` と本番 `prompts_en` は非上書き
- `--prompt_dir` を DUR 起動だけ `prompts_en_dur` へ。`if language` 禁止
- 無人: `--idle_utterance_s 0`（既存。`<=0` で I1 無効）。default 3.0 は変えない。synth delay 4 はそのまま可
- trigger 例外は 1b Keep（`--no-skip` + `tools/en_dur1_stress_long_trigger.txt`）
- `--turn_idle_wait_s 45`（90s 相当の drain。ジッタ 300/240 は据え置き）
- 入れない: silence 600、session_loop 改修、I1 既定変更、B/O 再開
- EN BGV↔M0 上下ズレは backlog。本 Phase で触らない

### コマンド差分（親固定・EN-DUR1c）

ベース = EN-DUR1b。追加例外だけ。

| 項目 | EN-DUR1b | EN-DUR1c |
| --- | --- | --- |
| `--prompt_dir` | `prompts_en` | **`prompts_en_dur`（DUR 専用）** |
| `--idle_utterance_s` | default 3 | **無人・手元とも 0**（I1 既定は維持） |
| `--turn_idle_wait_s` | 20 | **45**（drain） |
| trigger / --no-skip | DUR のみ | Keep |
| synth 無人 | delay 4 / device 6 / mic 4 | Keep |
| 手元 mic | 1 | Keep（synth なし） |
| jitter / silence 350 / N=2 | Keep | Keep |

**手順:** (1) `prompts_en_dur` 作成 (2) 無人ラン (3) 手元主観コマンドをユーザーへ渡す。EN-DUR2 にはまだ進まない。

**Pass 基準:**
- [ ] 無人で EN 長尺 trigger が送られる（I1 `already_fired_in_mic` でスキップされない）
- [ ] 英語が短文拒否で終わらず、**数十秒以上**続く（90s は目標。未達でも 20s+ 連続なら親が Pass-with-defer 可）
- [ ] 口形変化。短いフリーズは観察。AUDIO_BEFORE_M0=0、通常 clear 0
- [ ] `prompts_en` / JP prompts / I1 default 3.0 / skip default True 未変更
- [ ] 手元主観メモ（ユーザー実施）
- [ ] 親向けサマリーのみ

**Fail:** また 2〜3言、I1 が先に発火、prompts_en 上書き、図A破壊、ジッタ延長。

**子報告（2026-08-20）:**
- 無人 `sess_en_dur1c_unatt_20260820_151530`: trigger 到達・I1 非発火。実 PCM 0（mic4 `no_speech`）。`first_audio timeout`。再生は idle_silent のみ。AUDIO_BEFORE_M0=0。
- 手元 `sess_en_dur1c_subj_20260820_222002`: 主観 OK（かなり長文・口・音量）。`audio_ms≈31.6s`。AUDIO_BEFORE_M0=0、clear 実体 0。90s トピック完走ではない。`generation_complete` なし（drain 観察。本線非接触）。
- 差分: `configs/prompts_en_dur/` 新規（長さ行のみ）。`prompts_en` / session_loop / I1 default / skip default 未変更。

**親判定（2026-08-20）:**
- **Pass-with-defer。** 長文能力は手元で証明（支配層= system 長さ行）。無人 Fail はケーブル/mic PCM 未着であり、長文欠如ではない。90s 完走は非Gate。
- Keep: `prompts_en_dur` は **DUR 検証用**。通常パスへ残さない。`prompts_en` 一文は DUR 検証 Keep であり、プロダクト最終形ではない。
- defer: 無人ケーブル、90s 完走、`generation_complete` なし、BGV delta。
- 次本線=**EN-DUR2**（12t・本番 `prompts_en`）。prompt 本番化は backlog。

### 本番長さ方針（backlog・今は実装しない）

相談方針を親が採用。session_loop 新スイッチは作らない。今は `prompts_en` / JP prompts を触らない。

| 層 | 内容 |
| --- | --- |
| 長さ SSOT | prompt。将来 `00_base` から1文硬拘束を外す。通常=`20_normal`（1〜2文）。バトル=さえぎられるまで話してよい |
| 起動切替 | 長尺配信だけ `--prompt_dir`（DUR の 60–90s テスト文面は本番に使わない） |
| 主導権 | 床取り（mic mute＋割り込み）。定型「短く話せ」は用途と逆 → 後で直す。単独では一文のまま終わる |
| やらない | `prompts_en` 恒久を 60–90s にする、`--no-skip` 本線化、I1 を長文装置化、案2（00_base 都度編集） |

---

## Phase EN-DUR2: 英語 多ターン（12t）

**目的:** EN-LIVE1 の 4t 運用確認を **12 turns** へ延長する。長尺ストレスではない。図A非破壊。

**設計決定:**
- ベース = EN-LIVE1 4t。差分は `--turns 12` のみ
- `--prompt_dir` = 本番 `configs/prompts_en`（一文のまま。短返信は Fail にしない）
- DUR 例外を残さない: `prompts_en_dur` / `--idle_utterance_s 0` / `--no-skip_response_trigger` / `--response_trigger`
- I1 default 3.0・skip default True・jitter 300/240・silence 350・N=2・`--no-fast_inmemory`
- `gap_s=1.0` / `turn_idle_wait_s=2.5` / `turn_first_audio_timeout_s=60` は LIVE1 Keep
- session_loop 非変更。prompts_en / JP prompts 非編集
- 手元 mic=1。synth なし。子は mic 非占有
- BGV↔M0 / 本番プロンプト運用は backlog

**Pass 基準:**
- [x] 12 ターン完走（またはオペレーターが実施したターン数を明記。途中落ちは Fail）
- [x] 各ターンで英語音声と口変化（短文でよい）
- [x] AUDIO_BEFORE_M0=0、通常 clear 0、方式2 / N=2 / no-fast_inmemory 維持
- [x] DUR 例外フラグなし（prompt_dir=prompts_en、idle 既定、skip True）
- [x] 親向けサマリーのみ。コード差分なしが正

**Fail:** クラッシュ、無音連続、口全程固着、AUDIO_BEFORE_M0>0、DUR 例外の持ち込み、prompts_en 編集。

**子報告（2026-08-20）:**
- SESSION `sess_en_dur2_subj_20260820_231430`。12/12。AUDIO_BEFORE_M0=0、clear 実体 0、timeout 0、pipeline 1479 揃い。hang/mouth_closed/supply_gap=0。
- 主観: 音声・口は大きな問題なし。各ターンは自然な数文。T12 は I1 自発（本番相当）。後半固着・無音なし。
- 観察（非Gate）: T6 BGV↔M0 上下ずれ。返答のかぶり／~2s ばらつき。idle fire 2（T7, T12）。REBUFFERING 実体 35（後半偏りなし）。
- コード差分なし。DUR 例外なし。

**親判定（2026-08-20）:**
- **Pass。** Keep = EN-LIVE1 4t と同形の EN 12t 運用（`prompts_en` / skip True / I1=3 / N=2 / no-fast_inmemory / jitter 300/240 / silence 350）。
- T6 上下ずれ → 既存 backlog。かぶり・遅延ばらつきは Gate にしない。
- 次本線=**Z1**（ユーザーが Zoom 旧コマンドを添付するまで着手しない）。prompt 本番化は backlog。

### DUR 検証成果物（Keep All / commit / tag）

運用 Keep All（session_loop を DUR 例外付きにする）は **不要**。EN-DUR2 はコード差分なし。本番起動は `prompts_en`。

検証ファイル（`configs/prompts_en_dur/`、`tools/en_dur1_stress_long_trigger.txt`）は **任意のローカル commit 可**（再現用。本番 default にはしない）。tag / push は必須ではない。ユーザー判断。

---

## Phase Z1: Zoom 配信検証（JP + EN）

**目的:** JP と EN の両方で、Zoom 相手に AI 音声＋VirtualCam 映像／口が届くこと。コード改造しない。図A非破壊。品質 Phase ではない。

**設計決定:**
- 資料 `Zoomテスト用フルコマンド.md` は **ルーティングのみ採用**。旧 client-VAD フルコマンドは丸ごと復元禁止
- 中心 = VB-CABLE ＋ `--audio_device`。USB mic → session_loop → Live API → AI 音声 → CABLE Input → Zoom
- Zoom: Microphone = CABLE Output / Speaker = CABLE Input。カメラ = **Unity Video Capture**（OBS VirtualCam 決め打ちは誤り。下節 Keep）
- ベース = 現行合格（JP 凍結 Live ／ EN = EN-LIVE1 4t 同形＝EN-DUR2 から `--turns 4`）。核の差分は `--audio_device` のみ
- CABLE Input 番号は `sounddevice.query_devices()` で今取る。旧 14 も今の 19 も決め打ちしない
- `--mic_input_device` は現行どおり実マイク（通常 1）。CABLE にしない
- JP 4t → EN 4t。12t／DUR 長尺は出さない
- 主導権 mute+interrupt は Zoom では使わない（資料どおり。Gate にしない）
- ハウリングは観察メモ（Gate にしない。設定見直しは親）

### コマンド差分（親固定・Z1）

| 項目 | 現行合格 | 旧 Zoom md | Z1 |
| --- | --- | --- | --- |
| `--audio_device` | 19（ローカル再生） | 14（当時 CABLE Input） | **クエリした CABLE Input** |
| `--mic_input_device` | 1（実マイク） | 1 | **1 Keep** |
| `--turns` | EN-DUR2 は 12 | 4 | **4** |
| `--mic_vad_silence_ms` | 350 | 900 | **350 Keep** |
| `--mic_send_max_s` | 25 | 8 | **25 Keep** |
| `--turn_first_audio_timeout_s` | 60 | 12 | **60 Keep** |
| `--gap_s` | 1.0 | 2.0 | **1.0 Keep** |
| skip / trigger | default True | `--response_trigger` | **skip True。trigger 禁止** |
| `drop_initial_audio_ms` | 強制 0 | 40 | **触らない（強制0 Keep）** |
| `prompts_en_dur` / idle 0 | 使わない | — | **使わない** |
| JP m3/m0 | united / JP M0 | united | **JP Keep** |
| EN m3/m0 | english + prompts_en + en_10files | — | **EN Keep** |
| jitter / N=2 / no-fast_inmemory | 300/240 / 2 / OFF | なし | Keep |

**コピー禁止（旧 md）:** `drop_initial_audio_ms`、`response_trigger` / `--no-skip`、silence 900、`mic_send_max_s 8`、timeout 12、`gap_s 2.0`、`mic_vad_debug`、旧 `--audio_device 14`、JP/EN リポ取り違え。

**Pass 基準:**
- [x] device 番号をクエリで確定し、旧 14 を使っていない
- [x] JP Zoom: 相手に日本語音声。VirtualCam 映像・口が変化
- [x] EN Zoom: 同上（英語）。`prompts_en` Keep
- [x] AUDIO_BEFORE_M0=0、通常 clear 0、方式2 / N=2 / `--no-fast_inmemory` 維持
- [x] コード差分なし。短文・短い口フリーズは Fail にしない

**Fail:** 旧フルコマンド復元、図A破壊、session_loop 改修、CABLE を mic にする、prompts_en_dur、B/O 再開。

**子報告（2026-08-21）:**
- CABLE Input = **6**（MME Output）。旧 14 未使用。コード差分なし。
- JP `sess_z1_jp_subj_20260821_140722`: 初回 Zoom=OBS VirtualCam は映像なし。カメラを **Unity Video Capture** にして再走。4t とも相手側に JP 音声＋リップ。AUDIO_BEFORE_M0=0、clear 0、`real_audio_started=4`。
- EN 実体 `sess_z1_jp_subj_20260821_141501`（SESSION 名は JP のまま。ログは EN Keep）。先頭十数秒無反応のあと 4t EN 音声＋リップ。AUDIO_BEFORE_M0=0、clear 0、`real_audio_started=4`。
- 観察（非Gate）: 顔上下動時の M0↔BGV 位置ずれ（既存 backlog）。EN 再走の session_id 未置換。

**親判定（2026-08-21）:**
- **Pass。** Keep = クエリした CABLE Input への `--audio_device` ＋ Zoom カメラ **Unity Video Capture** ＋ 起動順（`[virtualcam_persistent][OK]` 後に Zoom が掴む）。O1–O3 は OBS 制御 Keep のまま。B/O 再開しない。
- 運用メモ: EN 再走は `$session_id = "sess_z1_en_subj_$ts"` を置換する（今回未置換は Gate にしない）。
- 検証ライン（EN-DUR + Z1 片方向）クローズ。**次本線=Z2**（2026-08-22。受信→M1。Z1 再開しない）。prompt 本番化・BGV ずれは backlog。push/merge 本線外。

---

## Phase Z2: Zoom 受信→M1 mic（OS 分離ミックス）

**目的:** スマホ遠隔参加者が AI と会話できること。Zoom 受信音声を M1 `--mic_input_device` に載せる。AI 出力（CABLE Input）と混ぜない。session_loop で PCM ミックスしない。図A非破壊。

**事実（Z1 再走・採用）:**
- `sess_z1_jp_subj_20260822_164959` / `131201`。AI は USB `--mic_input_device 1` しか聞いていない
- 164959: T1 のみ USB 720ms でかみ合い。T2–T3 は ACTIVITY なし・`input_audio_ms=0`・idle
- 131201: 4t とも idle（USB に有声音なし）
- Zoom Speaker=CABLE Input のため相手声は仮想ケーブル側に落ち、USB に乗らない。ヘッドホン可聴 ≠ Live API

**設計決定:**
- 第一手段 = **OS 音声グラフ**（Voicemeeter 等）。M1 第二入力実装ではない
- Z1 Keep（出）：`--audio_device` = クエリした CABLE Input（この機は 6）。Zoom Microphone = CABLE Output。カメラ = Unity Video Capture
- Z2 新設（入）：Zoom Speaker を CABLE Input にしない。Zoom 受信だけを virtual mic へ（USB 手元を同じ bus に足してよい）。`--mic_input_device` = その virtual mic（クエリ。決め打ち禁止）
- **CABLE Output を `--mic_input_device` にしない**（AI 声が戻る）。旧 docs のその配線は使わない
- EN は JP Pass 後の短確認（親が書く）。今は JP 4t＋スマホ参加
- 主導権 mute+interrupt は Zoom では使わない

### 配線（親固定・番号はクエリで埋める）

```text
[出・Z1]  M1 --audio_device --> CABLE Input
          Zoom Microphone   --> CABLE Output

[入・Z2]  Zoom Speaker      --> 受信専用デバイス（Voicemeeter VAIO 等）
                              NEVER CABLE Input
          M1 --mic_input_device --> 受信(+任意 USB) の virtual mic
                              NEVER CABLE Output
```

**コピー禁止:** `drop_initial_audio` / `response_trigger` / silence 900 / 旧フルコマンド / CABLE Output を mic / ジッタ延長 / B/O / `prompts_en_dur` / `if language` / session_loop PCM ミックス

**Pass 基準:**
- [ ] device クエリ表（CABLE / Voicemeeter / USB）と配線レシピ 1 枚
- [ ] 遠隔スマホ発話で `has_spoken`・`input_audio_ms>0`・transcription が相手内容に一致。idle 連発は Fail
- [ ] AI 返答がかみ合う（主観）。自己エコーなし（AI 音声で VAD 誤発火しない）
- [ ] Z1 片方向回帰なし（相手に AI 音声＋口）
- [ ] AUDIO_BEFORE_M0=0、通常 clear 0。session_loop 非変更
- [x] Voicemeeter 等が無い／配線不能なら **Hold＋親へ**（コードミックス提案は勝手にしない）

**子報告（2026-08-22）:**
- コマンド未走行。コード差分なし。Voicemeeter プロセス／VAIO 無し。仮想ケーブルは 1 対（Input 6 / Output 3）のみ。
- ステレオミキサー(2) は Realtek ループバック。USB ヘッドホン再生は乗らない。CABLE Output=3 を mic にはしていない。
- `$cableIn=6` は埋まる。`$micIn` は埋められない。

**親判定（2026-08-22）:**
- **Hold（配線不能）。Fail ではない。** EN に進まない。手段欠落で止めない。
- 次=**Z2b**: 同じ AI 機に **Voicemeeter Banana** 導入 → 再クエリ → 配線 → JP 4t＋スマホ。ケーブル2本目でも可だが推奨は Banana。
- 出さない: session_loop ミックス、CABLE Output を mic、部屋スピーカー拾い、Z1 再開、別 PC。

---

## Phase Z2b: Voicemeeter Banana 導入＋JP スマホ確認

**目的:** 受信専用 virtual mic をこの AI 機に作り、Z2 Gate を実施する。session_loop 非変更。図A非破壊。

**設計決定:**
- 導入対象 = **Voicemeeter Banana**（公式のみ）。同じ AI/OBS 専用機。別 PC は買わない
- 導入後に再クエリ。番号決め打ち禁止
- 配線は Z2 親固定のまま。CABLE 1 対は Z1 Keep（**番号は Banana 後に変わる。再クエリ**）
- USB mic=1 はローカル検証のみ。Gate は **遠隔スマホ発話**
- EN 短確認は任意（配線は同じ。親がコマンドだけ出す）

### Banana 配線（親固定・この機スナップショット 2026-08-22）

```text
[出・Z1]  M1 --audio_device --> CABLE Input (23)     ※旧6は使わない
          Zoom Microphone   --> CABLE Output (8)

[入・Z2b] Zoom Speaker      --> Voicemeeter Input VAIO (19)   NEVER 23 / VAIO3(14)
          Banana: VAIO strip → B1 のみ。B2/A2/A3 オフ。CABLE を Hardware In に足さない
          M1 --mic_input_device --> Voicemeeter Out B1 (9)    NEVER CABLE Output (8)
          A1 = ヘッドホン (15) 任意。USB mic へ戻さない
```

**Pass 基準:**
- [x] Banana 導入後のクエリ表に VAIO / Voicemeeter Output がある
- [x] 配線レシピ 1 枚（番号埋め）
- [x] JP 4t＋スマホ: 遠隔で `has_spoken`・`input_audio_ms>0`・transcription 一致。idle 連発は Fail
- [x] かみ合い（主観）。自己エコーなし。Z1 片方向回帰なし
- [x] AUDIO_BEFORE_M0=0、通常 clear 0。session_loop 非変更

**子報告（2026-08-22）:**
- Banana 導入後に番号ずれ。CABLE Input **23**（旧6は Voicemeeter Out A4）。`--mic_input_device` **9**（Out B1）。CABLE Output **8** は mic にしていない。
- `sess_z2b_jp_subj_20260822_223714`: スマホ遠隔 4t。音声＋リップ、会話成立。4t とも `has_spoken=True` / idle 0 / `input_audio_ms` 2400–1600。
- `220748` は Speaker=CABLE Input で未到達（混線再現。Keep の反証）。
- 遅延は継続観察。コード差分なし。図A・方式2・N=2・no-fast_inmemory・jitter 300/240・silence 350。

**親判定（2026-08-22）:**
- **Pass。** Keep = Banana 常駐＋VAIO→B1 のみ＋再クエリ番号。Z1 片方向は維持。
- 運用マニュアルは上節「Zoom 運用」に統合。
- EN 短確認は任意（同じ配線。ユーザー希望時）。本線の次はユーザー判断（YouTube/TikTok 受信は同じレシピ）。push/merge 本線外。

---

## 変更履歴

X1+F1 commit 後。別ブランチ。スプライト 6→9＋M3英語 knn。JP 本線 Keep 巻き込み禁止。オリエン／差分は改めて添付。

---

## 変更履歴

| 日付 | 内容 |
| --- | --- |
| 2026-07-24 | 初版作成（Phase 0–6 定義、Phase 4 talkover マッピング含む） |
| 2026-07-24 | `docs/ARCHITECTURE.md` 追加に伴い SSOT 参照を更新 |
| 2026-07-24 | Phase 0 Pass。4 ファイル=e4c1204 一致。方式2 は新規配線必要。Phase 1 Go |
| 2026-07-24 | 子セルフ検証運用・tag `phase10-local-vad-baseline`・Phase1/2 設計決定を SSOT 反映 |
| 2026-07-24 | Phase 1 Pass。方式2 VAD + activity_start/end。Phase 2 Go |
| 2026-07-24 | Phase 2 abort。WIP=`9e346eb` / `phase2-restart-base`。Step0 付き再始動 |
| 2026-07-24 | Phase 2 Step 0 Pass。Clean Phase1 base。本実装 Go |
| 2026-07-24 | Phase 2 Pass。図A+到着順enqueue。underrun→Phase3。Phase 3 Go |
| 2026-07-25 | Phase 3 Pass 保留。実機微小chunkが start_fallback 誤爆。Hotfix 指示 |
| 2026-07-25 | Phase 3 Hotfix Pass（TINY_PCM_DROP + initial_buffer_ready）。Phase 4 Go |
| 2026-07-25 | Phase 4 Pass（talkover clear 例外 + generation_complete marker_only）。Phase 5 Go |
| 2026-07-25 | Phase 5 Pass（VirtualCam audio_ms SSOT）。REBUFFERING 残→Phase6監視。Phase 6 Go |
| 2026-07-26 | Phase 6 開始前: m0_ms 分解ログ必須。O(N²) は観測のみ（Fix=5b+）。多ターン Fail は defer 可 |
| 2026-07-26 | Phase 6 Pass-with-defer。分解ログ・talkover OK。多ターン供給遅延 defer。5b 任意 |
| 2026-07-26 | スコープ分割: Phase 5b=fast_inmemory のみ。O(N²)/lock/供給 Fix → Phase 7 |
| 2026-07-26 | Phase 5b Pass（inmemory ON/OFF）。性能 defer は Phase 7 へ |
| 2026-07-26 | `phase5b-pass` tag。Phase 7 子プロンプト投下 |
| 2026-07-26 | Phase 7 Hold。knn O(N²)改善は確認。SSOT_WAIT/主観劣化で Keep All 禁止 |
| 2026-07-26 | Phase 7 Pass-with-defer。SSOT_CATCHUP で固着回帰解消。Keep All 可 |
| 2026-07-26 | `phase7-pass` tag。Phase 8（品質・供給遅延）追加・子プロンプト投下 |
| 2026-07-26 | Phase 8 境界: M0 リポ/Worker プールは対象外→Phase 9 予約。m0_lock は M1 粒度のみ |
| 2026-07-26 | Phase 8 Pass-with-defer。疑いB閉鎖・M1 lock改善。REBUFFERING/png_wait→Phase9 |
| 2026-07-26 | `phase8-pass` tag。Phase 9（M0 latency）Pass 基準定義・子プロンプト投下 |
| 2026-07-26 | Phase 9 追記: FGは受け口セット、ffmpeg非本命、計測分解ファースト |
| 2026-07-27 | Phase 9 Pass。m0_frame/png_wait/REBUFFERING 改善。BGRA+VirtualCam セット。Keep All 可 |
| 2026-07-27 | Phase 10–12 追加。Phase 10=供給ストレス/inmemory ON ゲート（今やる）。11/12 予約 |
| 2026-07-27 | Phase 10 Pass-with-defer。マルチ=将来Go・未着手→Phase13。次=Phase11 |
| 2026-07-28 | `phase10-pass` tag（`7cd325e`）付与確認 |
| 2026-07-28 | Phase 11 Pass。talkover/event 方式2 通し。次=Phase12 待機モーション |
| 2026-07-28 | `phase11-pass` tag（`0a140da`）付与確認 |
| 2026-07-28 | Phase 12 Pass-with-defer。idle silent 図A再配線。次=Phase13 マルチ M0 |
| 2026-07-28 | `phase12-pass` tag（`ce903b9`）付与確認 |
| 2026-07-28 | Phase 13 追記: N=2 default・6コア全振り禁止・常駐プール・非回帰上位制約 |
| 2026-07-29 | Phase 13 Pass-with-defer。プール達成・長尺主観未達→Hotfix(IDLE_BG)。N↑保留 |
| 2026-07-29 | `phase13-pass` tag（M1 `7d314af`）。M0 `142aa82` 連携。Hotfix 新子へ |
| 2026-07-29 | Phase13 分析専用子を先に投下（Hotfix 実装は分析受理後） |
| 2026-07-29 | 分析受理: 主因=末尾 claim/coverage。Hotfix 順序=claim先→IDLE_BG |
| 2026-07-29 | Phase13 Hotfix Pass-with-defer。AUDIO_BEFORE大穴解消。残=中盤REB/末尾IDLE→Phase14 |
| 2026-07-29 | `phase13-hotfix` tag（`d1a881b`）付与確認 |
| 2026-07-29 | Phase14 分析受理: 中盤REB主因=lock/cond+wait_mouth（gap=0）。実装 Go |
| 2026-07-29 | Phase14 中盤 Fail。方針(A) 中盤リバート＋IDLE_BGのみ。次=新親 |
| 2026-07-30 | Phase14 (A) 完了。virtualcam IDLE_BG のみ Keep。中盤は hotfix 復帰 |
| 2026-07-30 | `phase14-idle-bg` tag（`cf8ec05`）。本親クローズ。次=新親（wait_mouth） |
| 2026-07-30 | 新親着手。Phase15=`wait_mouth`（mouth×claim）定義・子プロンプト発行。N↑は後段・親承認後 |
| 2026-07-30 | Phase15 Pass-with-defer。主観未達・wait_mouth 計測閉鎖。レース revert。N↑本線→Phase16 |
| 2026-07-30 | Phase16=N=2/3/4 計測 A/B 定義・子プロンプト発行。default 据え置き・上限4・6全振り禁止 |
| 2026-07-30 | Phase16 Pass-with-defer。N↑効果なし（計測＋主観）。default=N=2 確定。N本線外 |
| 2026-07-30 | `phase16-pass` tag（`6fc6507`、計測ヘルパのみ）付与確認 |
| 2026-07-30 | Phase17=mouth×claim 前線切り分け定義・子プロンプト発行（分析優先・Fixは親承認後） |
| 2026-07-30 | `.cursorrules` §2: 時間軸図・直列補給負け誤解禁止・中盤第一疑いを復元追記 |
| 2026-07-30 | Phase17 Pass。切り分け A=M3。Keep=ヘルパ＋観測。本線=M3 前線先行 |
| 2026-07-30 | `phase17-pass` tag（`93f0820`）付与確認 |
| 2026-07-30 | Phase18=M3 mouth 前線先行定義・子プロンプト発行 |
| 2026-07-30 | Phase18以降の分岐順を SSOT 反映（頭止め→M0→N再計測オプション。当面ジッタ/付け替え/口形捨て/6全振り禁止） |
| 2026-07-30 | Phase18 Pass-with-defer。M3因果emit計測Pass・主観未達。Keep=M3。次=頭止め（Phase19） |
| 2026-07-30 | M3 `phase18-pass` tag（`0bfd8bb`）付与確認 |
| 2026-07-30 | Phase19=到着順 enqueue 頭止め定義・子プロンプト発行 |
| 2026-07-30 | Phase19 Pass-with-defer。HOL否定（order_wait≈0）。Keep=観測のみ。挙動修正破棄 |
| 2026-07-30 | 長尺品質ライン導入（主観主Pass・子セルフゲート）。次=Phase20 Phase18回帰／ベース復帰（VAD本線化禁止） |
| 2026-07-30 | Phase20定義・子プロンプト発行 |
| 2026-07-31 | Phase20 Pass。183212型復帰。因果emit Keep（改悪主因否定）。次=M3 VAD buffer/index |
| 2026-07-31 | Phase21定義・子プロンプト発行（長尺品質ライン＋セルフゲート適用） |
| 2026-07-31 | Phase21 Pass。VAD相対indexで≥10s口回復。Keep=M3 mouth_streamer。残=散発欠落→Phase22任意 |
| 2026-07-31 | M3 `phase21-pass` tag（`02dd1aa`）付与確認 |
| 2026-07-31 | メモリは未評価・Phase21と並行観測可（本線差し替えなし）とメモ |
| 2026-07-31 | Phase22=長尺散発欠落／等速残差 本定義・子プロンプト発行 |
| 2026-07-31 | Phase22 Pass-with-defer。step1 hold-extend Keep。残=中盤REB1＋終端停止→Phase23任意 |
| 2026-07-31 | M1 `phase22-pass` tag（`a26efcf`、step1のみ）付与確認 |
| 2026-08-01 | Phase23=中盤REB1／終端停止 本定義・子プロンプト発行 |
| 2026-08-01 | Phase23 Hold。縫い目／終端 defer。次=Phase24 メモリ／キャッシュ削減→その後N再計測 |
| 2026-08-01 | Phase24定義・子プロンプト発行 |
| 2026-08-01 | Phase24 Pass-with-defer。親RSS頭打ち・品質非回帰。Keep=M1+M3+M0。次=N再計測（Phase25） |
| 2026-08-01 | `phase24-pass` tag 付与確認: M1 `2510f1c` / M3 `abf8226` / M0 `af3dc72`（push未） |
| 2026-08-01 | Phase25=削減後 N=2/3/4 再計測 本定義・子プロンプト発行（default据え置き） |
| 2026-08-02 | Phase25 Pass-with-defer。削減後も N↑効果なし。default=N=2 再確認。N2/N3微差再テスト不要 |
| 2026-08-02 | 基本線閉鎖メモ。Phase26=残差指紋横断切り分け（実装なし）定義・子プロンプト発行 |
| 2026-08-02 | Phase26 Pass。本命=終端BLOCKED＋多ターンCATCHUP。2チケット分離→P27/P28 |
| 2026-08-02 | Phase27=終端/ENQUEUE_BLOCKED 定義・子プロンプト発行（push観測復元可・CATCHUP混ぜない） |
| 2026-08-03 | Phase27 Pass-with-defer。AB/BLOCK 0・終端途切れ改善。残=T1–4口詰まり→Phase28 CATCHUP |
| 2026-08-03 | M1 `phase27-pass` tag（`dff3e62`）付与確認 |
| 2026-08-03 | Phase28=CATCHUP/VirtualCam 定義・子プロンプト発行 |
| 2026-08-03 | Phase28 Pass-with-defer。VCam META_DEFER Keep。主観横ばい。次=P29 sync_meta更新タイミング |
| 2026-08-03 | M1 `phase28-pass` tag（`d71afcf`、virtualcamのみ）付与確認 |
| 2026-08-03 | Phase29定義・子プロンプト発行（候補A。候補Bは後） |
| 2026-08-03 | Phase29 Pass-with-defer。候補A効果（T1–7）。T8偽ゼロ残→Hotfix |
| 2026-08-03 | M1 `phase29-pass` tag（`6a35cd7`、session_loopのみ）付与確認 |
| 2026-08-03 | Phase29 Hotfix定義・子プロンプト発行 |
| 2026-08-03 | Phase29hf Pass-with-defer。T8偽ゼロ閉鎖。残=候補B（中盤供給／欠落）→Phase30 |
| 2026-08-03 | M1 `phase29hf-pass` tag（`a656270`）付与確認 |
| 2026-08-03 | Phase30=候補B 定義・子プロンプト発行 |
| 2026-08-04 | Phase30 Pass-with-defer。post_gen REB閉鎖・主観全体改善。残=idle浅い/mid-real/散発欠落 |
| 2026-08-04 | M1 `phase30-pass` tag（`4d19fb9`）付与確認 |
| 2026-08-04 | Phase31=発話中 mid-real 供給／残欠落 定義・子プロンプト発行（idle/縫い目本線外・効き薄なら耐久へ） |
| 2026-08-04 | Phase31 Hold。mid-real既閉鎖・品質打ち切り。次=短回帰(P32)→運用耐久→品質凍結 |
| 2026-08-04 | Phase32=battle/talkover/event 短回帰 定義・子プロンプト発行 |
| 2026-08-04 | Phase32 Pass。自動＋主観OK・差分なし。次=運用耐久（Phase33）→品質凍結 |
| 2026-08-04 | Phase33=運用耐久 定義・子プロンプト発行 |
| 2026-08-05 | Phase33 Pass-with-defer。24t完走・RSS頭打ち。品質凍結マイルストーン宣言 |
| 2026-08-05 | 運用メモ: reconnect_per_turn は API1008退避（必須ではない・default変更なし） |
| 2026-08-05 | 役割転換: リップ品質凍結維持。新ライン＝レスポンス／VAD プロファイル（R1/R2）。別進捗ファイルは作らず本 PROGRESS に追記。Phase R1 定義・子プロンプト発行 |
| 2026-08-06 | Phase R1 計測計画 Go。同一 perf_ms で speech_end/activity_end/first_audio。A/B silence 600 vs 350。実装→計測へ |
| 2026-08-06 | Phase R1 Pass。silence待ちは設定どおり短縮可・合計過半は API。主観で 600→350 は体感差小。運用ベース=350 固定。600/350 切替不採用・R2 hold。次=R1b（200–250 vs 350） |
| 2026-08-06 | Phase R1b Pass・分岐A。通常=350／攻め腕=250（主観満足・短回帰OK）。200不要。R2=管理画面切替へ |
| 2026-08-06 | Phase R2 手段 Go: ファイル watch（350/250）。起動=CLI>file>350、runtime は file 上書き可。実装へ |
| 2026-08-06 | Phase R2 Pass-with-defer。runtime 切替 OK。管理画面 UI 書込→R2b |
| 2026-08-06 | Phase R2b Pass。管理画面→vad_profile 書込＋Live set 確認。レスポンス本線クローズ可 |
| 2026-08-06 | R2+R2b commit `eb26a9c` / tag `phase-r2-pass` |
| 2026-08-09 | レスポンス本線クローズ確定。次本線=I1 アイドル発話（Phase12 idle silent とは別）。BGV/OBS は予約のみ |
| 2026-08-09 | Phase I1 設計 Go: client text トリガー＋`--idle_utterance_s` default6。実装→検証へ |
| 2026-08-09 | Phase I1 Pass-with-defer。会話後 idle OK・主観3s妥当。default→3。初手無言→I1b |
| 2026-08-09 | Phase I1b 設計 Go: 初手のみ activity_start→text→activity_end。実装→検証へ |
| 2026-08-09 | I1b v1 Fail（空 activity+text・audio0）Revert。再 Go=候補A（silent PCM→end→text） |
| 2026-08-09 | Phase I1b Pass（候補A）。初手／会話後／talkover／主観OK。アイドル本線クローズ可 |
| 2026-08-09 | I1/I1b commit `bb0ef93` / tag `phase-i1-pass` |
| 2026-08-09 | 次本線=B1 BGV 時計特定（調査のみ）。実装・300ms決め打ち禁止。子プロンプト発行 |
| 2026-08-09 | Phase B1 Pass。Live BGV=virtualcam FPS 順次。IDLE_BG_ADVANCE 単純廃止禁止。次=B2 定量 |
| 2026-08-09 | Phase B2 Pass。方式A採用（PLAYING中 audio→BG、IDLE維持）。次=B3 実装 |
| 2026-08-09 | Phase B3 Pass-with-followup。方式A Keep。Turn2 bg_pos固着→B3hf |
| 2026-08-10 | Phase B3hf Pass-with-followup。二重読取閉鎖・T1停滞解消。T2先頭残→B3hf2 |
| 2026-08-10 | Phase B3hf2 Pass。falsy-0 閉鎖。BGV runtime 同期クローズ可。次=B4 pose/幾何分析。OBSはB4後可 |
| 2026-08-10 | B2–B3hf2 commit `87ecb2d` / tag `phase-b3-pass` |
| 2026-08-10 | Phase B4 Pass。主因B（turnローカル pose）。次=B5 適用修正。OBSはB5後 |
| 2026-08-11 | Phase B5 主観 Fail・方式 Keep。pose絶対indexは正しい。snapshot/missing0 →B5hf |
| 2026-08-11 | Phase B5hf Pass-with-defer。T1/missing閉じ。T3境界誤freeze→B5hf2 |
| 2026-08-11 | Phase B5hf2 Pass。fo整合でT3閉鎖。B5系クローズ可。OBS発行可。T2数フレームは任意BL |
| 2026-08-11 | B5〜B5hf2 commit `9b1466c` / tag `phase-b5-pass`。Bライン Pass-with-defer |
| 2026-08-11 | 次本線=OBS。O1=WS+管理画面+背景静止画/BGM。O2=当てフリ見せ消し。O3=スミス。子プロンプト発行 |
| 2026-08-13 | Phase O1 Pass。実切替OK＋flat local Hotfix Keep。次=O2 当てフリ |
| 2026-08-13 | Phase O2 Pass。実機4ターン見せ消しOK＋OFF確認。Keep=first_audio IN／turn-end OUT。次=O3 スミス |
| 2026-08-14 | Phase O3 Pass。スミス一斉表示＋Smith_Effect。OBS本線(O1–O3)クローズ可。増殖加速は後続 |
| 2026-08-14 | O1–O3 commit `62798bf` / tag `phase-o3-pass` |
| 2026-08-15 | 次本線=X1 blink（9_1/9_2=3s・他=5s）→F1 黒縁。英語版はX1+F1後。子プロンプト発行 |
| 2026-08-15 | Phase X1 Pass-with-defer。M3生成分岐 Keep。Live未配線→X1b。F1はX1b後 |
| 2026-08-15 | Phase X1b Pass。Live auto_blink。次=F1 黒縁（比較レビュー→Go→実装） |
| 2026-08-15 | Phase F1 比較レビュー Go。unpremultiply 1箇所のみ。過補正なら即Revert |
| 2026-08-15 | F1 unpremultiply Fail→Revert。現行blitは既にstraight。次=F1s合成主観1本 |
| 2026-08-16 | F1s Pass（A）。黒縁運用上問題なし。F1クローズ。英語版はX1+X1b+F1s後可 |
| 2026-08-17 | 英語版本線着手。計画SSOT=`english_m3_local_integration_precheck.md`。EN-RT0/1/2 を PROGRESS 対応づけ（CTC=EN-RT3 defer）。M3 EN=`C:\dev\M3_Live_API_1_english` / M0 EN=`C:\dev\M0_session_renderer_final_1_english`。JP 現状維持。EN-RT0 子プロンプト発行 |
| 2026-08-17 | 9 mouth PNG 一次ソース確定 `C:\Users\john\Desktop\EN_img9`（576枚・emotion/view）。M0 EN `assets/` へ構造維持コピーを EN-RT0 に含める。EN-RT1 の未着 Blocker は解消見込み。子プロンプト手順5差し替え |
| 2026-08-18 | EN-RT0 Pass-with-defer。M3 EN `2f961bc` / M0 EN 骨格 / PNG +576。JP 非混入。次=EN-RT0b（`C:\Users\john\Desktop\atlas.en.json` 配置＋ PNG SSOT=`mouth_ch.png`、論理 key `mouth_sh` 維持）。子プロンプト発行 |
| 2026-08-18 | EN-RT0b Pass。atlas `normal/front` 9/9、`mouth_ch.png`=64 / `mouth_sh.png`=0。次=EN-RT1（Realtime kNN→9 mouth→M0。平坦化しない） |
| 2026-08-18 | EN-RT0/0b を EN リポに commit+tag。M3 `2f961bc`/`en-rt0-pass`、`3817a79`/`en-rt0b-pass`。M0 EN `baf0052`/`en-rt0b-pass`（PNG は JP 同様 gitignore）。M1 未 commit。push なし |
| 2026-08-18 | EN-RT1 Pass-with-defer。kNN en_10files/k=9 と M0 `<expr>/<view>/` 接続。Live主観は EN-LIVE1（`--prompt_dir configs/prompts_en`、JP prompts 非上書き）。id6 GT は EN-DB1。次本線=EN-RT2 |
| 2026-08-18 | EN-RT2 Pass。未送信 frame に 160ms Hold。図A=KNN→Hold→M0→enqueue。Live主観はまだ不要。次予約=EN-LIVE1 |
| 2026-08-18 | EN-LIVE1 発行。JP 主観コマンド差分。prompts_en 新規、pose/bg は JP のまま。CTC/DB1/欠view 対象外 |
| 2026-08-18 | EN-LIVE1 Fail。transcription 英語4tだが KNN が JP m3p を見て knn_predictor 欠。prompts_en Keep。hotfix=ファイル経路 load |
| 2026-08-19 | EN-LIVE1hf Pass。Hold と同じファイル経路で knn_predictor を EN 先載せ。再走 `sess_en_live1_subj_20260819_140651`。ModuleNotFoundError=0、chunks_n=262、英語4t 主観 Pass。EN-LIVE1 を Pass に戻す。短い口フリーズとトーク被りは観察。英語本線クローズ可 |
| 2026-08-20 | 検証ライン着手。EN-DUR1（1t 長文）→ EN-DUR2（12t）→ Z1（Zoom JP+EN）。コマンドは EN-LIVE1 4t ベース。JP 長尺の synth/trigger/silence600 はコピーしない。push/merge 本線外。EN-DUR1 子プロンプト発行 |
| 2026-08-20 | EN-DUR1 Hold。142252/143157 は口・図A OK だが短文のみ。主因=prompts_en 1文＋ idle 2.5 の tail。次=EN-DUR1b（C+D: EN 専用 trigger＋synth 無人＋idle 20）。通常 trigger 本線化・prompts_en 本番変更・silence 600 は禁止。子プロンプト発行 |
| 2026-08-20 | EN-DUR1b Hold。無人は I1 3s が synth 4s より先→trigger 未送。手元は trigger 到達だが prompts_en 一文が勝ち 90s Fail。図A Keep。次=EN-DUR1c（prompts_en_dur コピー＋idle 0＋drain 45）。BGV↔M0 ズレは backlog |
| 2026-08-20 | EN-DUR1c Pass-with-defer。手元 222002 長文・口OK（audio_ms≈31.6s）。無人は PCM 未着。支配層=system 長さ行。本番 prompt 方針は backlog（案1主＋案3補助・今は非編集）。次=EN-DUR2（12t・prompts_en）。子プロンプト発行 |
| 2026-08-20 | EN-DUR2 Pass。`sess_en_dur2_subj_20260820_231430` 12/12。AUDIO_BEFORE_M0=0。DUR 例外なし・差分なし。T6 BGV ずれは backlog。次=Z1（Zoom 旧コマンド添付後）。DUR1c の Keep All/tag は必須ではない |
| 2026-08-21 | Z1 Go。資料=ルーティングのみ。現行合格 4t の `--audio_device` をクエリした CABLE Input へ。旧 client-VAD フルコマンド復元禁止。子プロンプト発行 |
| 2026-08-21 | Z1 Pass。CABLE Input=6。JP 140722 / EN 実体 141501。相手側に音声＋リップ。カメラ SSOT=Unity Video Capture（OBS VirtualCam 決め打ちは誤り）。コード差分なし。検証ラインクローズ。次本線なし |
| 2026-08-22 | Z2 Go。片方向 Z1 は維持。受信は OS グラフで AI 出力と分離。CABLE Output を mic にしない。session_loop ミックス禁止。JP 4t＋スマホ優先。子プロンプト発行 |
| 2026-08-22 | Z2 Hold（Fail ではない）。VAIO 無し・ケーブル1対のみ。次=Z2b Banana 導入＋再クエリ＋JP スマホ。子プロンプト発行 |
| 2026-08-22 | Z2b Pass。`sess_z2b_jp_subj_20260822_223714` 遠隔4t成立。CABLE In=23 / mic=B1=9。Banana 常駐＋VAIO→B1 を運用 SSOT。220748 は Speaker=CABLE In で未到達。EN 短確認は任意 |
| 2026-08-23 | Zoom 第三者運営手順を `docs/ops_zoom_third_party.md` に抜き出し（PROGRESS「Zoom 運用」が SSOT）。コード非変更 |
| 2026-08-23 | 新親着任。本線=② B仕上げ再開（ズレ再発）。B6=調査のみ（合成瞬間 display_bg↔pose Δ、JP+EN）。実装・+40〜80・pose先送り・Colab禁止。① Zoomマニュアルは触らない |
| 2026-08-23 | Phase B6 Pass。B3生き。定常PLAYING Δ≈0〜1。idle/ターン境でBG進み（仮説2）。方式C採用。次=B7（境でBGをpose/M0枚へ戻す）。pose先送り/IDLE廃止/audio_msオフセット/pose.json先修正は出さない |
| 2026-08-24 | Phase B7 Pass-with-defer。方式C Keep。定常PLAYING/高速上下 Δ最大1。EN PLAYING最大275消滅。JP+EN主観で顔Y一致。②クローズ。次本線なし。貼り/口−音/第二手法は開かない |
| 2026-08-25 | `main` へ `feature/local-vad-restore` を FF-only マージ（`813c641` / `phase-b7-pass`）。希望順のみ記録（1=女性声 2=EN本番prompt 3=event catalog 4=第三者コマンドdocs）。①以降はまだ出さない |
| 2026-08-25 | 希望順①着手。Phase V1=Live 声 Kore 固定。ブランチ `feature/live-voice-kore`（from `main` `354d1e4`）。②以降は出さない |
| 2026-08-26 | Phase V1 Pass-with-note。Keep=Aoede＋camelCase wire（snake_case は Live 無視→Puck）。Kore 名は Keep 不可。JP 中性は同一 Aoede の言語差として受容。②は出さない |
| 2026-08-26 | `main` へ `feature/live-voice-kore` を FF-only（`b4f7d5c` / `phase-v1-pass`）。希望順②着手。Phase P1。ブランチ `feature/en-prod-prompts`。③④は出さない |
| 2026-08-27 | Phase P1 Pass-with-note。prompts_en / prompts_en_battle 切替。口 barge-in＝既存 talkover。140322 Fail→175716 Pass。Keep All は親。③④は出さない |
| 2026-08-27 | `main` へ `feature/en-prod-prompts` を FF-only（`f117d51` / `phase-p1-pass`）。希望順③着手。Phase E1。ブランチ `feature/event-catalog-admin`。④は出さない |
| 2026-08-27 | E1 途中。dropdown Keep 候補。まだ Pass/Keep All しない。次=E1hf（evt_001 末尾飛び・open直後 frame0 seek）。完了ゲートは E1b 予約 |
| 2026-08-27 | Phase E1 Pass-with-defer。evt_001 頭から順再生（232324）。完了ゲートは E1b。Keep All は親。④は出さない |
| 2026-08-27 | E1b 着手。設計ロック=override 中 Live PCM drop（enqueue）。session_loop sleep／ジッタ／M0停止ゲート禁止。ブランチは `feature/event-catalog-admin` のまま。④は出さない |
| 2026-08-28 | Phase E1b Pass-with-note。dispatcher drop＋override 壁時計1枚/スロット。132041 映像/音同期。130811 末尾ホールド閉鎖。Keep All は親。④は出さない |
| 2026-09-09 | Phase P1b 着手。EN battle 本文を trash_talk 分割。ブランチ `feature/en-battle-prompt`（from `main` `e37893a`）。コード実装子は出さない |
| 2026-09-10 | Phase P1b Pass-with-note。00 許可 1_1/1_2/2_1/2_2/3_1/9_1。141259 成立。番号ずれ初回は Fail にしない。バースト専用は出さない。Keep All は親。次本線なし |
| 2026-09-10 | Phase L1 着手。長話口閉じ計測のみ。実装子は出さない。新ブランチなし。162939 / 163855 vs 141259 / 143450 |
| 2026-09-10 | Phase L1 Pass-with-note。指紋=A（seam の VC audio_ms=0）。定番3否定。実装・次本線は出さない。Keep All は親 |
| 2026-09-10 | Phase L2 着手。seam の VC 表示 clock 最小修正。ブランチ `feature/vc-audio-ms-seam`（from `a222313`）。L1 はやり直さない |
| 2026-09-11 | Phase L2 Pass-with-note。0 クランプ撤去で seam A 消滅。221154 / 220653 主観一致。Keep All は親。次本線なし |
| 2026-09-11 | `main` へ `feature/vc-audio-ms-seam` を FF-only（`e37893a`→`523f7f6` / `phase-l2-pass`）。含む P1b+L1+L2。D1 は入れない。次指名待ち |
| 2026-09-12 | 新親着任。本線=Q1 起動時デバイス名前再クエリ。ブランチ `feature/device-name-query`（from `main` `f8b76a1`）。番号をファイルに焼くな。D1 未マージ維持。子プロンプト発行 |
| 2026-09-12 | Phase Q1 Pass-with-note。名前解決＋起動前 bind。Live 主観は Gate 外。Keep All は親。次本線なし |
| 2026-09-12 | `main` へ `feature/device-name-query` を FF-only（`f8b76a1`→`99b4011` / `phase-q1-pass`）。D1 は入れない。次指名待ち |
| 2026-09-12 | 本線=G1 「今すぐ割り込め」PLAYING ゲート。ブランチ `feature/admin-interrupt-gate`（from `main` `03915ea`＝含む `99b4011`）。口 talkover 非対象。子プロンプト発行 |
| 2026-09-12 | Phase G1 Pass-with-note。PLAYING 破棄成立。2回目クリック未達は持ち越し（次主観で切り分け。今は実装子なし）。Keep All は親。次本線なし |
| 2026-09-13 | G1 持ち越し「2回目クリック未達」閉鎖。自己対戦3本 UI Log 2/2/3。G1hf 出さない。`main` へ `feature/admin-interrupt-gate` を FF-only（`03915ea`→`1dd3c3e` / `phase-g1-pass`）。D1 は入れない |
| 2026-09-13 | 本線=W1 壁時計バトル尺（5/10分）。ブランチ `feature/battle-wall-clock`（from `main` `9453df2`）。session_loop sleep 禁止。③④は出さない。子プロンプト発行 |
| 2026-09-13 | Phase W1 主観 Fail（`204044`）。武装のみ。[flag] なし。口停止は L1 seam（観察）。G1hf 出さない。Keep All せず W1hf へ |
| 2026-09-13 | 本線=W1hf フラグ発火／ターン途中消費。同一ブランチ。口分析はあと。子プロンプト発行 |
| 2026-09-13 | Phase W1hf Pass-with-note。スレッド期限＋途中消費。口分析は出さない。Keep All は親。次本線なし |
| 2026-09-13 | W1hf Keep All 確認（`07ed9fd` / `phase-w1hf-pass`）。main FF せず L3 へ。計測のみ。新ブランチなし。子プロンプト発行 |
| 2026-09-13 | Phase L3 Pass-with-note。204044 t30 は両方（onset A → 直後 B）。定番3否定。実装子は出さない。Keep All は親。次本線なし |
| 2026-09-13 | 本線=L4（B のみ。enqueue / player 停止）。A と再測 Phase は出さない。同一ブランチ。main FF せず。子プロンプト発行 |
| 2026-09-13 | Phase L4 Pass-with-note。dispatcher 再入 wait 回避＋callback 非 print。A は残。Keep All は親。次本線なし |
| 2026-09-13 | 新親着任。L4 Keep All 確認（`88ad91e` / `phase-l4-pass`）。作業点=`feature/battle-wall-clock`。main は G1 まで（`9453df2`／含む `1dd3c3e`）。W1hf/L3/L4 と D1 は main に載せない。今の本線=なし。子は出さない。相談案 L5（A だけ）は指名待ち |
| 2026-09-13 | 本線=L5（A だけ。VC `player_local_ms` COMMIT 凍結）。同一ブランチ。B / L4 は触らない。main FF せず。子プロンプト発行 |
| 2026-09-14 | Phase L5 Pass-with-note。COMMIT スナップを時計にしない。L2 式維持。B は L4 のまま。Keep All は親。次本線なし |
| 2026-09-14 | L5 Keep All 確認（`919cfc8` / `phase-l5-pass`）。main FF せず。今の本線=なし。次=5分主観（Phase 化しない）。④は主観のあと。子は出さない |
| 2026-09-14 | 5分主観 `211304` は B 再発で失敗（t27 以降 enqueue/play 停止。m0 継続。A の 204044 形なし。`[flag]` は 300s 未達）。④に進まない。本線=L6（B だけ。A / L5 / VC は触らない）。同一ブランチ。main FF せず。子プロンプト発行 |
| 2026-09-14 | Phase L6 Pass-with-note。停止点は default `to_thread` HOL（L4 `cond.wait` 残ではない）。専用 executor 1本。Keep All は親。次本線なし。④は出さない |
| 2026-09-14 | L6 Keep All 確認（`c4fc08f` / `phase-l6-pass`）。main FF せず。今の本線=なし。次=5分主観（Phase 化しない）。④は 5分 green のあと。子は出さない |
| 2026-09-14 | 5分主観 `221248` は Fail。④に進まない。相談へ。B 再発（t38 chunk26 以降 enqueue/play 停止。m0 は 133 まで）。`[flag]` は 300s 発火（W1hf 未武装ではない）。抜けないのは PLAYING 凍結で tail 未了。A の 204044 形なし。途中切りなし |
| 2026-09-14 | 新親着任。作業点=`feature/battle-wall-clock` `eb52677`（L6 Keep=`c4fc08f` / `phase-l6-pass`）。main は G1 まで（`9453df2`）。W1hf/L3/L4/L5/L6 と D1 は main に載せない。今の本線=なし。子は出さない。相談案 L7（221248 の B だけ）は指名待ち |
| 2026-09-14 | 本線=L7（221248 の B だけ）。同一ブランチ。L6 executor 1本は残す。A / L5 / VC 非触。④は出さない。5分 Live は Gate 外。子プロンプト発行 |
| 2026-09-14 | Phase L7 Pass-with-note。停止点は専用 executor の ACK readline HOL（1本で足りる。L4 `cond.wait` / default `to_thread` ではない）。Keep All は親。次本線なし。④は出さない |
| 2026-09-14 | L7 Keep All 確認（`dcbb565` / `phase-l7-pass`）。main FF せず。今の本線=なし。次=5分主観（Phase 化しない）。④は 5分 green のあと。子は出さない |
| 2026-09-15 | 5分主観 `135255` Pass（`134206` もパイプライン green）。A/B なし。`[flag]` 300s＋tail＋`[OK]`。途中切りなし。`134206` 同セリフ繰り返しは相手側 JP／沈黙（Fail にしない）。④解禁。指名待ち。子は出さない |
| 2026-09-15 | 本線=C1（④定型追記。既存 control 1回。経過240s）。同一ブランチ。③/D1マージ/10分なし。5分 Live は Gate 外。子プロンプト発行 |
| 2026-09-15 | Phase C1 Pass-with-note。W1hf スレッドで duration-60 に既存 control 1回。5分 Live は Gate 外。Keep All は親。次本線なし |
| 2026-09-15 | C1 Keep All 確認（`abe18f8` / `phase-c1-pass`）。main FF せず。今の本線=なし。子は出さない。5分確認と次指名は新親。この親は閉じる |
| 2026-09-15 | 新親着任。作業点=`feature/battle-wall-clock` `b831c7e`（C1 Keep=`abe18f8` / `phase-c1-pass`）。main は G1 まで（`9453df2`）。W1hf/L3–L7/C1 と D1 は main に載せない。今の本線=なし。子は出さない。次=C1 5分確認（Phase 化しない） |
| 2026-09-15 | C1 5分確認 `220333` Pass。`[last_minute] once=1`→activate 1回→`[flag]` 300s＋tail＋`[OK]`。主観一致。A/B なし。今の本線=なし。指名待ち。子は出さない |
| 2026-09-15 | 本線=⑤ OS 実験（NVIDIA。コードなし）。ユーザー④＝PROGRESS ⑤。C1 は閉じた。挿入点＝Z2b 上（B1 の後）。`--audio_route_profile zoom` 非変更。⑥/Q1 エイリアス/ops_zoom 再発行/main FF なし。短聴取待ち。子は出さない |
| 2026-09-16 | ⑤ OS Pass-with-note。短聴取 `165851` 耳 Pass（声 `has_spoken`+ms>0 / BGM turn4 no_speech 0ms）。mic名=`マイク (NVIDIA Broadcast)`。開発者 `--mic_input_device`（zoom プロファイル未使用）。コードなし。Ctrl+C は壁時計 file 5分武装（`--turns 4` 非停止）。⑤ Fail にも強制終了にもしない。Q1 エイリアス／⑥／ops_zoom 再発行／main FF なし。今の本線=なし。指名待ち。子は出さない |
| 2026-09-16 | 本線=D2（docs のみ。`docs/ops_zoom_nb.md`。ops_zoom 非触）。⑤は閉じた。残件は申し送り箇条書き。コード子なし。D2 子プロンプト発行 |
| 2026-09-16 | Phase D2 Pass-with-note。`docs/ops_zoom_nb.md` のみ。Z2b / Zoom+NB 分離。ops_zoom 非触。Keep All は親。次本線なし。en_normal は指名＋添付パス待ち |
| 2026-09-16 | D2 Keep All 確認（`6f2acae` / `phase-d2-pass`）。main FF せず。今の本線=なし。子は出さない。次＝en_normal（指名＋添付パス待ち） |
| 2026-09-16 | 本線=P1c（en_normal。prompt のみ。`configs/prompts_en` 00/10/20。30 空）。添付=`cat_collab_college.txt.md`。10分 Gate にしない。コード子なし。P1c 子プロンプト発行 |
| 2026-09-17 | Phase P1c Pass-with-note。`_collab_source.md` SHA256 一致。10=§5以外 / 20=§5のみ / 30空 / 00現行。Keep All は親。10分 Gate にしない。次本線なし |
| 2026-09-17 | P1c Keep All 確認（`2e93fa6` / `phase-p1c-pass`）。main FF せず。今の本線=なし。子は出さない。次候補＝Voizard OS。10分任意。この親は閉じる |
| 2026-09-17 | 新親。本線を3本固定: D3 壁時計運用メモ → X1c blink 既定 5s→3s → Voizard OS。今の子=D3 のみ。X1c/Voizard/20差し替えは出さない。main FF せず。D3 子プロンプト発行 |
| 2026-09-17 | Phase D3 Pass-with-note。ops_zoom_nb #壁時計のみ。ops_zoom 非触。コードなし。Keep All は親。次=X1c |
| 2026-09-17 | D3 Keep All 確認（`1a99061` / `phase-d3-pass`）。main FF せず。次本線=X1c |
| 2026-09-17 | 本線=X1c（Live 既定 blink 5000→3000。分岐残す。M3 生成パスは今変えない）。同一ブランチ。main FF せず。Voizard/20 は出さない。X1c 子プロンプト発行 |
| 2026-09-17 | X1c 訂正。試験中。Keep 待ちではない。子 Live 主観は Gate にしない。Pass から主観約3s を外す。Keep All / tag / Pass 確定はユーザーが「3s 採用」と言うまで禁止。5s のままなら 5000 に戻して Keep しない。D3 Keep（`1a99061` / `phase-d3-pass`）は直さない。新しい本線子は出さない。訂正のみ |
| 2026-09-18 | Phase X1c Pass-with-note。3s 採用。正本=`135020`。`134154` は Fail にしない。M3 5000 defer。Keep All は親。今の本線=なし。次候補＝Voizard OS（指名待ち）。この通で子は出さない |
| 2026-09-18 | X1c Keep All 確認（`371bf79` / `phase-x1c-pass`）。main FF せず。今の本線=なし。次＝Voizard（指名待ち）。この通で子は出さない |
| 2026-09-18 | 本線=Z3（Discord 会話。コードなし。耳待ち）。Voizard より先。子なし。Keep All しない。docs 新ファイルはこの Phase に入れない。ops_zoom 非触 |
| 2026-09-19 | Phase Z3 Pass-with-note。正本=`225459`。スマホ側で声＋口＋会話。この機 Discord の AI 無音は正常。コードなし。docs 新ファイルなし。Keep All は親。今の本線=なし。次候補＝Voizard（指名待ち）。この通で子は出さない |
| 2026-09-19 | Z3 Keep All 確認（`e23d19e` / `phase-z3-pass`）。main FF せず。今の本線=なし。次＝Voizard（指名待ち）。この通で子は出さない |
| 2026-09-19 | 本線=Voizard OS（出側。コードなし。耳待ち）。子なし。Keep All しない。docs 新ファイルはこの Phase に入れない。ops_zoom 非触。main FF せず |
| 2026-09-20 | Voizard 保留（公式サンプル未聴取。Keep しない。Pass/捨ては今決めない。耳待ちを続けるな）。`in_progress` のまま。今の本線=なし。Discord 5分／Zoom 10分／割り込み／イベントは Voizard なし Keep 配線で別実施（Gate にしない）。子なし。main FF せず |
| 2026-09-21 | 本線=E1c（イベント投入後の Live 切断／API 1007 計測。実装なし）。計測子1本。Keep All しない。Voizard は保留のまま本線に戻さない。main FF せず |
| 2026-09-21 | Phase E1c Pass-with-note。切断=mute 中空 `activity_end`（`sent_bytes=0`）。実装なし。Keep All は親（今しない）。今の本線=なし。Voizard 保留。この通で子は出さない |
| 2026-09-21 | E1c Keep All 確認（`098324b` / `phase-e1c-pass`）。コードなし。main FF せず。本線=E1d。G1hf は定義のみ（今の子に入れない）。E1d 子プロンプト発行 |
| 2026-09-21 | Phase E1d Pass-with-note。mute `continue` を VAD 前へ。Live 5分未実施は Gate ではない。Keep All（`session_loop`＋PROGRESS。tag `phase-e1d-pass`）は親が実施。main FF せず。本線=G1hf。G1hf 子プロンプト発行 |
| 2026-09-21 | E1d Keep All 確認（`f08305b` / `phase-e1d-pass`）。main FF せず。本線=G1hf。G1hf 子プロンプト発行 |
| 2026-09-22 | Phase G1hf Pass-with-note。stale PLAYING は投入。本物 PLAYING discard は残す。二重 Live 未実施。Keep All（3ファイル＋PROGRESS。tag `phase-g1hf-pass`）は親が実施。main FF せず。今の本線=なし。この通で子は出さない |
| 2026-09-22 | G1hf Keep All 確認（`2623a38` / `phase-g1hf-pass`）。main FF せず。今の本線=なし。次候補＝evt_voice 音つぶれ／顔上下／Voizard（指名待ち。Voizard は保留）。この通で子は出さない |
| 2026-09-22 | E1d 確認 Pass（4/4。正本=`204831`/`210404`/`230358`/`231910`。`204625` は数えない。1007 なし）。G1hf ゲート確認 Pass-with-note（discard/投入は耳どおり。投入後無音は別件）。Keep All は既済。tag し直さず。main FF せず。今の本線=なし。次候補＝割り込み投入後の無音（計測のみ。指名待ち）。顔固着は観察。evt_voice／Voizard／B は開かない。この通で子は出さない |
| 2026-09-23 | 本線=G1m（割り込み投入→反映の計測。実装なし）。既存4本のみ。ゲート非触。E1d/G1hf 混ぜるな。顔固着は観察→次チケット L8（G1m のあと。今出さない。放置するな）。Keep し直さず。tag し直さず。main FF せず。G1m 子プロンプト発行 |
| 2026-09-23 | Phase G1m Pass-with-note。sent 19。主因=システム。ゲート否定。コードなし。Keep All（PROGRESS のみ。tag `phase-g1m-pass`）は親が実施。main FF せず。本線=L8。L8 子プロンプト発行 |
| 2026-09-23 | G1m Keep All 確認（`2f7b321` / `phase-g1m-pass`）。main FF せず。本線=L8。L8 子プロンプト発行 |
| 2026-09-23 | この親は閉じる。L8 は新親。今の本線=なし。この通で子は出さない。G1m Keep（`2f7b321` / `phase-g1m-pass`）は直さない。tag し直さず。main FF せず |
| 2026-09-23 | L8 計測採用（子 38b9f4cf。コードなし。新規5分未実施）。固着あり。本体は非 PLAYING で BG だけ進み last FG 固定。Hold 理由は不採用。Pass/Keep しない。L8 は閉じない。続行は二種分類。main FF せず |
| 2026-09-23 | Phase L8 Pass-with-note。種2が件数で支配（51本/160s。種1は25本/164s）。非 PLAYING の seq BG で pose 一致のより新しい FG を表示。種1の代表は表示が変わらない。新規5分未実施は Gate ではない。Keep All（virtualcam＋PROGRESS。tag `phase-l8-pass`）は親が実施。main FF せず。今の本線=なし。次候補＝evt_voice 音つぶれ（指名待ち。Voizard は保留）。この通で子は出さない |
| 2026-09-23 | L8 Keep All 確認（`5878c0e` / `phase-l8-pass`。記録=`c15dfa7`）。main FF せず。今の本線=なし。次候補＝evt_voice 音つぶれ（指名待ち。Voizard は保留）。この通で子は出さない |
| 2026-09-23 | 本線=L8種1（種1の歩行先の閉口 FG。計測が先）。L8 は pass のまま（Fail に戻さない）。種2 Keep は維持。evt_voice は開かない。Voizard は保留。G1m 遅延は実装しない。main FF せず。L8種1 子プロンプト発行 |
| 2026-09-23 | Phase L8種1 Pass-with-note。Hold。閉口かつ pose 一致は 1123/4143。表示も閉口 FG の追加もなし。コードなし。L8 は pass のまま。種2 Keep は維持。Keep All（PROGRESS のみ。tag `phase-l8t1-pass`）は親が実施。main FF せず。今の本線=なし。次候補＝evt_voice 音つぶれ（指名待ち。今開くな。Voizard は保留）。この通で子は出さない |
| 2026-09-23 | L8種1 Keep All 確認（`1050b6b` / `phase-l8t1-pass`）。L8 は pass のまま。種2 Keep（`5878c0e` / `phase-l8-pass`）は維持。main FF せず。今の本線=なし。次候補＝evt_voice 音つぶれ（指名待ち。今開くな。Voizard は保留）。この通で子は出さない |
| 2026-09-23 | 相談を採用。L8種1 Hold は受理済（二重 Keep しない。`1050b6b` / `phase-l8t1-pass`。記録=`b1e30eb`）。1123/4143 は改善量ではない。19秒級は現ビルドに残る。次の指名＝割り込み実装（G1m のシステム主因。別 Phase。未着手）。evt_voice と Voizard は開かない。main FF せず。この通で子は出さない |
| 2026-09-23 | HEAD 照合。PROGRESS 旧記載の `b1e30eb` は L8種1 記録。実 HEAD=`9037bab`（その上。戻さない）。本線=割り込み実装（G1m のシステム主因。別 Phase）。L8 は pass のまま。種2 / L8種1 / G1m の Keep は維持。evt_voice と Voizard は開かない。main FF せず。割り込み実装の子プロンプト発行 |
| 2026-09-23 | Phase 割り込み実装 Pass-with-note。Hold。コードなし。遅い 13 は (1)(2) が 0。初回 PLAYING は live からおおむね 1 秒以内。G1m の 4.3–38.6s は枯渇後の再バッファ。無音の (2) は `231910` #2 のみ。再バッファ短縮もイベント中 drop 外しもしていない。Keep All（PROGRESS のみ。tag `phase-int-pass`）は親が実施。G1m / L8 / L8種1 の Keep は維持。main FF せず。今の本線=なし。この通で子は出さない |
| 2026-09-23 | 割り込み実装 Keep All 確認（`2bb707a` / `phase-int-pass`）。G1m / L8 / L8種1 の Keep は維持。main FF せず。今の本線=なし。再バッファ短縮も evt_voice も Voizard も開かない。この通で子は出さない |
| 2026-09-24 | 子 9cf4c6b9 の Hold は分類訂正として採用。Pass にしない。`2bb707a` / `phase-int-pass` は Pass に数えない。コードなし。本線=割り込み実装の続行（枯渇後の pending_ms と enqueue_done）。再バッファ目標 240ms は変えない。無音は混ぜない。新親へ移さない。main FF せず。同じ子に続行を出す |
| 2026-09-24 | 割り込み実装の表を採用。復帰条件は 0。供給が 1 秒以上空く 7 本は一箇所に寄らない。Hold。コードなし。種1と同形のターン境界は種1を閉じない。Keep All（PROGRESS のみ。tag `phase-intb-pass`）は親が実施。`phase-int-pass` は Pass に数えない。main FF せず。今の本線=なし。この通で子は出さない |
| 2026-09-24 | 割り込み実装 Keep All 確認（`9ad1157` / `phase-intb-pass`）。`phase-int-pass` は Pass に数えない。main FF せず。今の本線=なし。この通で子は出さない |
| 2026-09-24 | 種1既存絵 Hold（子 ebbd6b1c。コードなし）。BGV f100 は緑幕と landmark。閉口 FG は 0/1582。`mouth_close` 33 bin は代用にしない。19秒は残る。放置確定にしない。Keep All（PROGRESS のみ。`a01fbd5` / `phase-l8t1b-pass`）は親が実施。main FF せず。本線=種1の idle silent 再開。子を1本出す |
| 2026-09-24 | 将来課題の記録のみ。本線は動かさない。子は出さない。commit / tag / Keep しない。Discord 5分 `214215` は Gate ではない。待機固着はこの範囲では無し。`RESUME_AFTER_REAL` 3回（13.3秒が1回）。19秒級は未解決。割り込み3回は直前 `talkover_cut_in`。原因追いは再開しない。むき出しと音の詰まりは2回目と3回目。経過観察。無音を積むのは本番枯渇後の REBUFFERING から。多BGV / Voicemod / OBS Discord 録画 / evt_voice / 240ms / main FF は開かない |
| 2026-09-25 | 非 PLAYING で last FG を外す未コミット virtualcam 差分を作業ツリーから戻した。`141521` / `142616` は 5 分完走。固着なし。むき出しが多い。`shown_fg=-1` は BUFFERING と REBUFFERING のみ。PLAYING は 0。idle silent 再開は未コミットのまま。未 Keep。tag しない。main FF せず |
| 2026-09-25 | 記録のみ。`145546` は 5分1本。イベント完走。むき出しはほぼ無し。固着なし。1秒未満の一瞬は断定しない。`shown_fg=-1` は 0。`RESUME_AFTER_REAL` 5。`STOP_ON_REAL_AUDIO` 43。割り込み送信 3。原因追いは再開しない。再開差分は未コミット。Keep しない。main FF せず |
| 2026-09-27 | ①の手順を ops_third_party.md に足した。②③は未着手。idle silent 再開は未コミットのまま |
| 2026-09-27 | §7 に discord シーンの実運用を追記した。②③は未着手 |
| 2026-09-27 | ③はファイル配置と差し替え手順。3本ループは session_loop に引数が無ければ Hold。実装なし。idle silent 再開は未コミット |
| 2026-09-27 | EN の pose を english リポへ複製。固定順3本は撤回。複数本はランダムループ。1本指定も残す。実装は未着手 |
| 2026-09-29 | 複数本 BGV のランダムループは当面の実運用に使わない。将来の宿題。実運用は 1本ループ。未 Pass、未 Keep、未コミット。差分は消さない。本線の「種1の idle silent 再開」は閉じない。できている: 組が2つ以上のときだけ歩行。適用は焼くチャンクの直前。`133008` と `141902` の先頭 bake は pose 0。open は switch の後。末尾超えは最後のフレームに留まる（`bg_walk_epoch > 0` のみ）。1本の `--loop_bg` は先頭へ戻る。できていない: 相手ターン中の顔固着（`133008` epoch 2 の delta=-856、epoch 3 の約 10.7 秒）、リップと BGV のズレ、音切れ。先行通知は採用しない。複数本の起動フラグは足さない。直す子は出さない |
| 2026-10-15 | rage 固定割り込み文 Keep。rage 全体の品質は Pass にしない。再生開始は含まない。ログ=`sess_discord_5min_en_subj_20261014_210634`。turn 24 は activity_end cut_in から first_audio まで 1751ms（Is that the best you can do? Entertain me.）。turn 41 は 1498ms（You're gonna have to try a lot harder than that.）。turn 19 と turn 37 は同じ時計の起点が無く Fail にしない。初手・後続文と転写の表示エンコードも含む。本線は種1の idle silent 再開のまま。種1は閉じない。L8 は pass。種2 Keep は剥がさない。tag `rage-interrupt-fixedline-keep`。main FF せず |
