# VoiceVault（仮称）

**録音 → 文字起こし → 話者分離 → 要約** を、手元の Mac だけで行うツールです。DJI Mic Mini 2S（TX とレシーバー）を想定していますが、ほかの機器で録った音声ファイルも取り込めます。

- 録音とテキストは、既定では Mac の外に出しません（クラウドへの送信もテレメトリーもありません）。Colab を有効にするか、録音ごとに Colab を選んだときだけ、選んだ範囲を Google Colab に送ります
- TX を Mac に挿す、TX の電源を入れる、ボタンを押す。このどれかひとつで、要約まで自動で進みます
- 文字起こしは whisper.cpp（kotoba-whisper v2.0）、話者分離は pyannote.audio、要約は Ollama などのローカル LLM を使います。どれも差し替えられます
- CLI（`voicevault`）と、ブラウザで使う Web UI（`http://127.0.0.1:8765`）があります

> 名称は仮のものです（同名の既存サービスがあるため、公開前に見直します）。

## 状態

| 段階 | 状態 |
|---|---|
| Phase 0（実機検証） | **未完了**。レシーバーの見え方と、TX の電源を切ったときの挙動（デジタルゼロ）は確認済み。TX のストレージ（ボリューム名・ファイル名・WAV 形式）、Bluetooth、処理時間はまだ確認していません |
| Phase 1a（ローカル MVP） | **実装済み**。取り込み、ライブ録音・自動録音、範囲の切り出し、前処理、文字起こし、話者分離、要約、ジョブ管理、通知、Web UI、Markdown 書き出し、`doctor`、launchd |
| Phase 1b（Colab 処理） | **実装済み**。Colab CLI で VM を借りて、文字起こし・話者分離・要約を Colab で処理（[Colab で処理する](#colab-で処理する)） |
| Phase 2 以降 | 未着手（スマホ連携、検索など） |

Phase 0 が済んでいないため、TX からの取り込みに使う**デバイスプロファイルは推定値**です（`src/voicevault/data/devices/dji-mic-mini-2s-tx.yaml`）。実機と違っていたら [デバイスプロファイルの調整](#デバイスプロファイルの調整) を見てください。

要件は [docs/requirements.md](docs/requirements.md)、設計は [docs/design.md](docs/design.md) にあります。

## 動作環境

- macOS（Apple Silicon）。開発は MacBook Air M2・メモリ 16GB で行っています
- Python 3.12（[uv](https://docs.astral.sh/uv/) で管理します）
- [Homebrew](https://brew.sh/)：`ffmpeg`（必須）、`whisper-cpp`（文字起こし）
- [Ollama](https://ollama.com/)（要約）
- 話者分離を使う場合：Hugging Face のアカウント（モデルの利用条件への同意が必要です）
- ディスク：1時間の録音でおよそ 0.5GB（24bit の元ファイル）＋モデル数 GB

## セットアップ

### 1. 本体

```sh
git clone <このリポジトリ> voicevault && cd voicevault
uv sync                      # 本体と開発用の依存
uv sync --extra diarize      # 話者分離（pyannote.audio 4 系と torch）
```

追加の機能は extra で入れます。複数を同時に指定できます（`uv sync --extra diarize --extra vad`）。`--extra all` ですべて入ります。

| extra | 内容 |
|---|---|
| `diarize` | 話者分離（`pyannote.audio>=4.0`、`torch`） |
| `faster` | faster-whisper（whisper.cpp の代わりの文字起こしエンジン） |
| `vad` | onnxruntime（Silero VAD。入れなくても、音量ベースの VAD で動きます） |

以下のコマンドは `uv run voicevault ...` で実行します（仮想環境を有効にしていれば `voicevault ...` だけで動きます）。

### 2. 外部コマンド

```sh
brew install ffmpeg whisper-cpp     # whisper-cpp は whisper-cli コマンドを入れます
```

### 3. 設定ファイル

```sh
uv run voicevault config init       # ~/.config/voicevault/config.yaml をコメント付きで作ります
uv run voicevault config show       # 実際に使われる設定を表示します
```

データは `~/VoiceVault/`（権限 0700）に保存されます。場所は設定の `data_dir`、または環境変数 `VOICEVAULT_DATA_DIR` で変えられます。iCloud などの同期フォルダは避けてください。

### 4. モデル

```sh
uv run voicevault models pull asr   # kotoba-whisper v2.0（ggml、q5_0）を ~/VoiceVault/models/whisper/ に保存
```

要約には Ollama を使います。Ollama アプリを起動してから（またはターミナルで `ollama serve`）：

```sh
uv run voicevault models pull llm   # 設定の llm.model（既定 qwen3:8b）を Ollama で取得
```

### 5. 話者分離（pyannote）のトークン

1. Hugging Face にログインし、[pyannote/speaker-diarization-community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) のページで利用条件に同意します
2. [アクセストークン](https://huggingface.co/settings/tokens)を「Read」で作ります
3. トークンを macOS のキーチェーンに保存します（入力は画面に表示されません）

   ```sh
   uv run voicevault config set-secret hf_token
   ```

   代わりに環境変数 `HF_TOKEN` でも渡せます。削除は `voicevault config set-secret hf_token --delete` です
4. モデルの重みを取得します（Hugging Face のキャッシュに保存されます）

   ```sh
   uv run voicevault models pull diarization
   ```

話者分離を使わない場合は、設定の `diarization.enabled` を `false` にしてください。あとから `voicevault diarize ID` で個別に実行することもできます。

### 6. 診断

```sh
uv run voicevault doctor            # ffmpeg・ASR・VAD・話者分離・LLM・マイクの許可・FileVault・launchd などを確認
uv run voicevault doctor --online   # 加えて、pyannote モデルの利用条件に同意済みかを Hugging Face に問い合わせます
```

`✗` があれば、`→` の行に対処方法が出ます。

## 使い方

各コマンドの詳細は `voicevault <コマンド> --help` で見られます。セッション ID は `20261127-100000-1a2b` のような形式です。

### TX から取り込む

TX を USB-C で Mac に**直接**つなぎます（充電ケース経由ではデータを転送できません）。

```sh
uv run voicevault ingest                 # マウント中の TX から、新しい録音だけを取り込む
uv run voicevault ingest --path DIR      # 任意のフォルダから取り込む
```

同じファイルは二度取り込みません。続けて録った複数のファイル（2 秒以内のすき間）はひとつのセッションにまとめます。取り込みのたびに TX の残り容量を表示します。[launchd に登録](#launchd-に登録する)しておけば、TX を挿すだけで取り込みから要約まで自動で進みます。

任意の音声ファイル（wav・m4a・mp3 など、ffprobe で読めるもの）も取り込めます。

```sh
uv run voicevault import 会議.m4a --title "定例ミーティング"
uv run voicevault import a.wav b.wav --no-process   # 取り込むだけ
uv run voicevault import part1.wav part2.wav --join  # 録音時刻の順に 1 つの録音へまとめる
uv run voicevault import 講義.m4a --from 2:30 --to 1:31:00   # 使う範囲だけを取り込む（どちらか片方でもよい）
uv run voicevault import 会議.m4a --memo-file 議題.txt        # メモを付ける（--memo "…" で直接書いてもよい）
```

`--from`・`--to` で範囲を選ぶと、その範囲だけを VoiceVault に保存します。元のファイルは変わりません。

### 処理の進み方

取り込みや録音が終わると、ジョブ（前処理 → 文字起こし → 話者分離 → 話者の割り当て → 要約 → 書き出し）がバックグラウンドで進みます。終わると通知が届きます。

- 既定の実行条件は `run_condition: on_power`（電源につないでいるときだけ処理）です。`immediate`・`on_idle` も選べます
- 失敗したステップは、次の実行で再試行します（3 回まで）

```sh
uv run voicevault jobs [ID]              # ジョブの状態
uv run voicevault process ID --wait      # 実行条件を無視して、今このターミナルで処理する
uv run voicevault process ID --from-step summarize   # 要約からやり直す
uv run voicevault run-once --force       # 取り込み＋待っているジョブをすべて処理
```

#### 処理を止める

長い要約で Mac が重いときや、Colab の利用を止めたいときは、処理を止められます。

- Web UI：録音の画面の「処理の操作」にある「停止」ボタン（処理中・処理待ちのときだけ表示されます）
- CLI：

```sh
uv run voicevault stop ID       # この録音の処理を止める（実行中のステップと処理待ちのジョブ）
uv run voicevault stop          # ランナーが今している処理だけを止める（ほかの処理待ちはそのまま）
```

止めたジョブは「停止」になり、途中の結果は捨てられます。Colab の VM を借りていれば返却します。続きは「再処理」（`voicevault process ID`）でやり直せます。ほかの録音の処理待ちは消えず、次にランナーが起動したとき（launchd の定期実行など）に進みます。

### Colab で処理する

重い処理（文字起こし・話者分離・要約）を、Google Colab の GPU に任せられます。Mac から公式の Colab CLI で VM を借り、処理して結果を受け取り、すぐに返します（ノートブックを開く必要も、Drive も要りません）。

- 1 回の実行につき VM は最大 1 台です。Colab で処理するステップが済めば、どんな終わり方でも自動で止めます
- Colab にできるのは文字起こし・話者分離・要約の 3 つだけです（前処理・話者の割り当て・書き出しは常に Mac）
- GPU は L4（24GB・約 1.7 CU/時）を先に、取れなければ T4（16GB・約 1.2 CU/時）を借ります（`colab.accelerators`）
- 既定のモデル：文字起こしは large-v3（`colab.asr.model`）、要約は qwen3:30b-a3b-instruct-2507（`colab.llm.model`。19GB なので L4 向け）。T4 を借りたときは載らないので qwen3:14b を使います。GPU ごとのモデルは `colab.llm.models_by_accelerator`（例：`{T4: qwen3:14b}`）で変えられ、ここにない GPU は `colab.llm.model` になります
- 目安：T4 で文字起こしは M2 の約 10 倍、話者分離は約 1.8 倍の速さです

**セットアップ**

```sh
uv tool install google-colab-cli     # Colab CLI（コマンド名は colab）
colab usage                          # ターミナルで 1 回だけ。表示される手順で Google アカウントにログインする
uv run voicevault colab enable       # 有効にする（--preset colab-text で要約だけ Colab、--preset local で「処理場所を Colab にした録音」だけ）
uv run voicevault colab test         # VM を借りて動作確認（コンピュートユニットを少し使います）
```

`voicevault colab status` で、CLI・ログイン・コンピュートユニットの残り・稼働中の VM を確認できます。`voicevault doctor` にも Colab の項目が出ます（話者分離を Colab で行うときは Hugging Face トークンも確認します）。

**処理場所の決め方**

- 既定は `processing.preset`：`local`（すべて Mac）、`colab`（文字起こし・話者分離・要約を Colab）、`colab-text`（要約だけ Colab）。`processing.steps` でステップごとに上書きもできます
- `voicevault colab enable --preset local` は、Colab を有効にするだけで既定は Mac のままにします。処理場所を Colab にした録音以外は何も送りません
- 録音ごとに変えられます。Web UI のセッション画面の「処理場所」（既定／Mac／Colab（音声を含む）／Colab（要約のみ））か、`voicevault process ID --location local|colab`
- `colab.enabled` は既定（`processing.preset`・`processing.steps`）だけを左右します。`false` の間は既定どおりすべて Mac で処理しますが、録音ごとに明示的に Colab を選んだ場合（Web UI の「処理の操作」や「処理場所」、`voicevault process ID --location colab`）は `colab enable` なしでも Colab で処理します（その録音を送ることに同意したものとして扱います）。明示的に Mac を選んだ録音は常に Mac です
- ジョブ一覧には各ジョブの処理場所（Mac／Colab）が出ます。外部送信の表示は「送信なし」「テキストのみ」「音声を含む」の 3 段階です

**プライバシー**

- `colab` では**音声**、`colab-text` では**文字起こしのテキストだけ**が、Google Colab の VM に送られます。どちらも、要約を Colab で行うときは録音の**メモ**も送ります。送ったファイルはすべて監査ログに記録され、`voicevault audit [--session ID]` で確認できます
- Colab CLI は実行したコードと出力を `~/.config/colab-cli/history/` に残すため、VoiceVault は秘密（Hugging Face トークン）も本文も実行するコードには載せず、ファイルで送ります。VM を止めたら、その VM の履歴ファイルを消します（`colab.purge_cli_history`）
- VoiceVault 専用の Colab CLI の状態は `~/VoiceVault/run/colab-cli-sessions.json` に分け、ご自身の Colab 利用とは混ぜません

**Colab を使えないとき**

- 未ログイン・GPU が空いていない・コンピュートユニット不足のときは、ジョブが「Colab待ち」になり（通知します）、次の実行で再び試します
- 待ち始めてから `processing.colab_fallback_hours`（既定 24 時間）が過ぎると、Mac で処理します。0 にすると、Colab が使えるようになるまで待ち続けます
- Colab のステップには実行条件（`run_condition`）は適用しません（Mac の負荷にならないため）。Mac で動くステップには従来どおり適用します
- 途中で止まって VM が残ったときは、次の実行の最初に自動で止めます。手動なら `voicevault colab cleanup`

**Colab 上の LLM**

要約は VM 上の Ollama で行います（既定は `qwen3:14b`。T4 の 16GB に収まります）。`colab.llm.model`・`colab.llm.num_ctx` で変えられます。文字起こしのモデルは `colab.asr.model`（既定 `large-v3`）です。

**費用の目安**

Colab のコンピュートユニット（Google AI Pro などに付きます）を使います。T4 の消費は比較的小さく、VM は処理のあいだだけ借りるので、使うのは処理した時間分です。残りと消費レートは `voicevault colab status` で確認してください。残りが 10 を切ると `doctor` が警告します。

使った量は Web UI の「Colab」（`/colab`）で確認できます。残高、今月・過去 30 日の推定使用量、日ごとのグラフ（GPU 別）、借りた VM の履歴、録音ごとの使用量が出ます。録音の画面の「処理状況」にも、その録音に使った GPU・時間・推定 CU が出ます。CLI では `voicevault colab usage [--days 30]` です。推定は「VM を借りていた時間 × 消費レート」で、レートは VM を借りた直後に `colab usage` で測った値（なければ `colab.cu_rates` の目安）を使います。複数の録音を 1 台の VM で処理したときは、VM 上で処理した時間の比で分けます。`colab.yen_per_cu`（1 CU あたりの円）を設定すると円の目安も出ます。記録は、この機能を入れた後に借りた VM からです。

### 手動で録音する

レシーバー（「Wireless Mic Rx」）を USB で Mac につなぎます。初回はマイクの使用許可を求められます。

```sh
uv run voicevault rec start              # 録音開始（--device で入力デバイス名を部分一致で指定）
uv run voicevault rec status             # 状態・経過時間・入力レベル
uv run voicevault rec pause              # 一時停止（rec resume で再開）
uv run voicevault rec stop               # 停止してセッションにし、処理を始める
```

録音は 5 分ごとのチャンク（24bit FLAC）に書くので、途中で Mac が落ちても、それまでの分は次回の起動時に復旧されます。

### 自動録音（TX の電源と連動）

```sh
uv run voicevault rec auto on            # 監視プロセスを launchd に登録して ON
uv run voicevault rec auto status
uv run voicevault rec auto off
```

ON にすると、レシーバーをつないだまま **TX の電源を入れると録音が始まり、切ると録音を終えて要約まで進みます**。TX の電源を切るとレシーバーの出力がデジタルゼロになることを利用しています。電波が一時的に途切れても、2 分以内（`reconnect_grace_seconds`）に戻れば同じ録音として続けます。30 秒未満の自動録音は破棄します。

> **プライバシーについて（必ずお読みください）**
> 自動録音は、TX の電源が入っているあいだ周囲の音声を録り続けます。録音の開始と終了は通知し、Web UI にも録音中であることを表示しますが、**録音される相手に事前に知らせ、同意を得るのは利用者の責任です。** 会話の録音に関する法令や、職場・学校などの規則にも従ってください。

launchd から起動した監視プロセスでは、マイクの使用許可が別に扱われることがあります（Phase 0 で確認予定）。最初の自動録音が無音になっていないか確かめてください。

### Web UI

```sh
uv run voicevault ui                     # http://127.0.0.1:8765 をブラウザで開きます
uv run voicevault ui --port 8800 --no-browser
```

- ホームの録音一覧：要約の冒頭つきで過去の録音を表示します。カテゴリ・状態・言葉で絞り込み、新しい順・古い順・カテゴリ順などに並べ替えられます（選んだ条件は、そのブラウザが覚えます）。
  - カテゴリは「カテゴリを編集」で追加・名前の変更・並べ替え・削除ができます。録音のカテゴリは、一覧の行、録音ページの「編集」、取り込みのときに選べます。カテゴリを削除しても録音は消えず、「未分類」になります。
- 処理状況：画面の上に、処理中と待ちの件数がいつも出ます。ホームの「処理状況」には、いま処理している録音（ステップ・進み具合・経過時間）と、待っている録音の順番・種類（新規・再処理など）・待っている理由が出ます。再処理を押すと、受け付けたことと順番を知らせます。
  - 「条件を待たずに今すぐ処理する」を押すと、電源などの実行条件を無視して、待っている処理を始めます。
- 要約と文字起こしの閲覧（音声の再生位置と連動）、要約の版の切り替え
  - 要約の「コピー」ボタンは、表示中の要約から `[HH:MM:SS]` の時刻を省いてコピーします（Word・Google ドキュメント・メールには書式つきで、それ以外には Markdown のテキストで貼り付きます）。
  - 文字起こしの「コピー」ボタンは、全文を話者名つきのテキストでコピーします。時刻は省きます（時刻も必要なときは「Markdown書き出し」を使ってください）。
- 音声ファイルのドラッグ＆ドロップでの取り込み
  - ファイルを選ぶと一覧に表示され、すぐには処理されません。「要約テンプレート」と「処理場所」（Mac／Colab（音声を含む）／Colab（要約のみ））を選んでから「取り込んで処理を開始」を押します（「取り消し」で選び直せます）。
  - 2 つ以上のファイルを選ぶと「1つの録音としてまとめる」が現れます（初期値はオン）。DJI Mic Mini 2S が 30 分ごとに分ける録音など、続けて録ったファイルを録音時刻の順につなげて 1 つの録音として処理します。時刻が重なるファイルや数時間のすき間があるファイルはまとめられず、エラーになります（チェックを外せば別々の録音として取り込めます）。
  - 「Colab（音声を含む）」は録音の音声も Google Colab に送るため、確認のダイアログが出ます。「Colab（要約のみ）」は文字起こしのテキストとメモだけを送ります。
  - 選んだファイルの「トリミング」を押すと、波形を見ながら使う範囲を決められます。つまみを動かすか、再生しながら「再生位置を開始にする／終了にする」を押すか、時刻を直接入力します。VoiceVault に保存するのは選んだ範囲だけで、元のファイルは変わりません。まとめて取り込むときも、ファイルごとに範囲を選べます（間を除いた部分は無音になります。録音時刻がわからないファイルは、すき間なくつなげます）。取り込んだ後の録音から一部を取り出すには「範囲を切り出す」を使います。
  - 録音ページの「編集」でテンプレートを変えても、今ある要約は変わりません。要約の上の案内にある「要約し直す」（または「再要約」）を押すと、新しいテンプレートで作り直します。
- 録音ごとのメモ：参加者・議題・用語・配布資料の文章などを書いておくと、要約と「AI に質問」のときに参考資料として LLM に渡します。「宣伝の話を詳しく」「決定事項だけ」のように、重視する点や書き方も指定できます。
  - 取り込みのときの「メモを追加」か、録音ページの「メモ」で書きます。txt・md などのテキストファイルも読み込めます（PDF・Word・画像は読み込めません）。
  - 要約した後にメモを変えたときは、要約の上に案内が出ます。「要約し直す」を押すと、今のメモで作り直します。
  - メモに正しい表記を書いても、Mac の既定のモデル（qwen3:8b）では、聞き取りを誤った人名や用語（「澪」が「ミオ」になるなど）はほとんど直りません。
  - 保存できるのは 20,000 文字までです。要約に渡すのは先頭の 4,000 文字まで（`summary.memo_max_chars`）、質問に渡すのは 3,000 文字まで（`qa.memo_max_chars`。長いメモは質問に関係しそうな部分を選びます）です。
- 録音の開始・停止、自動録音の ON/OFF、入力レベルの表示
- 話者名の変更、要約テンプレートの変更と再要約、話者分離の後からの実行、範囲の切り出し
- 話者の統合：同じ人が別々の話者に分かれたときは、文字起こしの上の話者の一覧で、⠿ をつまんで同じ人に重ねると 1 人にまとまります（「統合先を選ぶ」からも選べます）。
  - 片方にだけ名前があればその名前になり、両方にあれば、重ねられた側の名前になります。文字起こし・要約・書き出しの名前も変わります。
  - 間違えたときは「分ける」で戻せます。話者分離をやり直すと、統合は消えます。
- 処理の停止（「停止」ボタン。上の「処理を止める」を参照）
- 録音ごとの「AI に質問」（録音ページ）：その録音の要約と文字起こし、メモをもとに質問できます。質問ごとに処理場所（Mac／Colab）を選びます。答えの中の `[HH:MM:SS]` を押すと、その位置から再生します。文字起こしが長いときは、質問に関係しそうな部分だけを参照します。
  - Colab を選ぶと、要約と文字起こしのテキスト、メモを Google Colab の VM に送ります（録音の処理場所が Mac のときは、送る前に確認します）。最初の質問は VM の準備に数分かかります。
  - 質問に答えたあとも、`qa.colab_idle_minutes`（既定 10）分は次の質問を待って VM を借りたままにします。最後の回答からその時間がたつと自動で返します。待っている間は「今すぐ返却」で返せます。0 にすると、答えたらすぐ返します。
  - 質問と答えはこの録音に残ります（「履歴を消す」で消せます）。ほかの処理が動いているときは、終わってから回答します。
- 要約テンプレートの作成・編集・複製・削除と、既定のテンプレートの設定（「テンプレート」、`/templates`）
- Colab の使用量（「Colab」、`/colab`）

127.0.0.1 でのみ待ち受けます。外部からの接続は想定していません。

### 録音に質問する

```sh
uv run voicevault ask ID "結論は何でしたか？"                 # 既定の処理場所（要約と同じ）で質問して、答えを表示
uv run voicevault ask ID "宿題は誰の担当？" --location colab   # --location local|colab で質問ごとに選べます
```

答えが出るまで待ち、答えを表示します。失敗したときはエラーを標準エラー出力に出して、終了コード 1 で終わります。Web UI の「AI に質問」と同じ履歴に残ります。

### 話者

```sh
uv run voicevault speakers list ID
uv run voicevault speakers rename ID SPEAKER_00 田中   # 書き出し（Markdown）に反映されます
uv run voicevault summarize ID                         # 要約にも名前を反映したいときは要約を作り直す
uv run voicevault diarize ID --num-speakers 3          # 話者分離をやり直す（文字起こしはやり直しません）
```

### 要約と書き出し

```sh
uv run voicevault templates list                     # general・meeting・lecture・1on1
uv run voicevault summarize ID --template meeting    # 新しい版として保存（古い版も残ります）
uv run voicevault export ID                          # セッションのフォルダの export.md を更新して、そのパスを表示
uv run voicevault export ID -o 議事録.md
uv run voicevault export ID -o -                     # 標準出力へ
```

自分用のテンプレートは Web UI の「テンプレート」で作成・編集できます。保存先は `~/.config/voicevault/templates/<名前>.md` で、ファイルを直接書いても構いません（同梱のテンプレートを参考にしてください）。同梱のテンプレートを編集すると、同じ名前のユーザーのテンプレートとして保存され、同梱より優先されます（「同梱に戻す」で元に戻せます）。録音に設定したテンプレートが削除されていたときは、既定のテンプレートで要約します。

LLM が同じ文を繰り返し続けて止まらなくなるのを防ぐため、1 回の応答は `llm.max_output_tokens`（既定 4096 トークン）までに制限し、サンプリングは Qwen3 の推奨値（`llm.temperature: 0.7`、`llm.options` の `top_p: 0.8`・`top_k: 20`・`min_p: 0.0`・`repeat_penalty: 1.05`）を既定にしています。上限で切れた応答は繰り返しを取り除き、設定を少し変えて 1 回だけやり直します（Colab の要約も同じ設定です）。以前の設定ファイルに `temperature: 0.3` が書かれている場合は 0.7 に変えることをおすすめします。

### セッションの管理

```sh
uv run voicevault session list [--status done]
uv run voicevault session show ID
uv run voicevault session memo ID                       # メモを表示（--text "…"・--file 議題.txt で書き換え、--clear で消す）
uv run voicevault session cut ID --from 12:30 --to 45:00 --title "後半の議論"   # 経過時間で指定
uv run voicevault session cut ID --from @14:05 --to @14:40                      # 時計の時刻で指定
uv run voicevault session delete ID
```

### launchd に登録する

```sh
uv run voicevault install-agent          # run-once（TX の接続時・ログイン時・15 分ごと）と、自動録音が ON なら監視プロセス
uv run voicevault uninstall-agent
```

`~/Library/LaunchAgents/io.github.voicevault.*.plist` を作り、ログは `~/VoiceVault/logs/` に出ます。

### デバイスプロファイルの調整

TX のボリューム名やファイル名が想定と違って取り込まれない場合は、TX をつないで次を実行します。

```sh
uv run voicevault device probe            # ボリューム・WAV 形式・bext・入力デバイスを一覧
uv run voicevault device probe --profile  # プロファイルの雛形を出力
```

`~/.config/voicevault/devices/` に同じ `id` の YAML を置くと、書いた項目だけ同梱のプロファイルを上書きできます。

## プライバシー

- Colab を使わない既定の設定で通信するのは、**モデルのダウンロード**（Hugging Face、Ollama）と、**ローカルの LLM（127.0.0.1）** だけです。通信先は `voicevault doctor` で一覧できます
- 録音・文字起こし・要約は `~/VoiceVault/` にだけ保存します（権限 0700）。FileVault の有効化を推奨します（`doctor` で確認できます）
- **Colab を有効にしたときだけ**、`colab`（音声を含む）または `colab-text`（テキストのみ）で選んだ範囲を Google Colab に送ります。送信は監査ログ（`voicevault audit`）に残ります（[Colab で処理する](#colab-で処理する)）
- テレメトリーはありません。pyannote の利用統計の送信も無効にしています。ログはローカルにだけ残し、文字起こしや要約の本文は書きません
- 取り込んだ元のファイルは読み取り専用で保管し、書き換えません
- 話者分離の重みは Hugging Face のキャッシュ（`~/.cache/huggingface/`）に保存されます

## 開発

```sh
uv sync
uv run pytest -q                  # 既定ではモデル・実機・ネットワークを使うテストを除きます
uv run pytest -q -m models        # モデルの重みが必要なテスト
uv run pytest -q -m hardware      # 実機（マイク・TX）が必要なテスト
uv run ruff check src tests
uv run ruff format src tests
```

- テストは文字起こし・話者分離・LLM の **fake 実装**で、パイプライン全体を通して動かします（`tests/integration/`）。設定で `asr.engine: fake`、`diarization.pipeline: fake`、`llm.provider: fake` にすると、CLI や Web UI も fake で動きます
- テスト用の環境変数：`VOICEVAULT_DATA_DIR`・`VOICEVAULT_CONFIG_DIR`（保存先の差し替え）、`VOICEVAULT_NO_SPAWN=1`（バックグラウンドのランナーを起動しない）、`VOICEVAULT_NO_NOTIFY=1`（通知を出さない）、`VOICEVAULT_LAUNCHCTL_DRYRUN=1` と `VOICEVAULT_LAUNCH_AGENTS_DIR`（launchctl を実行しない）、`VOICEVAULT_RECORDER_FAKE`（録音の入力を差し替える）
- コードの識別子とコメントは英語、利用者に見える文字列は日本語です
- 重い依存（pyannote・torch・faster-whisper・onnxruntime）は関数の中で遅延 import します

### モジュールの構成

詳しくは [docs/design.md](docs/design.md)（§2 担当、§6 パイプライン、§9 モジュール間の API、§12 実装メモ）を見てください。

| パス | 内容 |
|---|---|
| `src/voicevault/{config,db,models,paths,timemap,...}.py` | 共通部品（設定、SQLite、時間軸の変換など） |
| `src/voicevault/recorder/` | ライブ録音・自動録音・録音サービス・セッション化 |
| `src/voicevault/ingest/` | TX からの取り込み、ファイルのアップロード、範囲の切り出し |
| `src/voicevault/pipeline/` | 前処理（ラウドネス・VAD）、文字起こし（`asr/`） |
| `src/voicevault/speakers/` | 話者分離（pyannote）、話者の割り当て |
| `src/voicevault/summarize/`、`export/` | 要約（LLM・テンプレート）、Markdown 書き出し |
| `src/voicevault/jobs/`、`launchd.py`、`doctor.py`、`probe.py` | ジョブとランナー、運用 |
| `src/voicevault/colab/` | Colab 処理（Colab CLI のラッパー・VM の管理、VM 上のワーカー、colab 版のステップ） |
| `src/voicevault/web/` | Web UI（FastAPI・Jinja2・素の JS） |
| `src/voicevault/cli/` | CLI（Typer） |
| `tests/<モジュール>/`、`tests/integration/` | 単体テストと、fake エンジンでの結合テスト |

## ライセンス

未定です（要件書 §16 の Q6。Apache-2.0 または MIT を検討中）。依存先のライセンスは [docs/requirements.md](docs/requirements.md) §11.6 を見てください。FFmpeg は同梱せず、外部コマンドとして呼び出します。
