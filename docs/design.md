# VoiceVault 設計書（Phase 1a）

要件は [requirements.md](requirements.md) v0.5 を正とする。本書は Phase 1a（ローカルMVP）の実装で、モジュール間の取り決め（ファイル配置・データ形式・関数のシグネチャ）を定める。**ここに書いたシグネチャは変えない。** 変える必要が出たら、実装を止めずに最終報告で理由を書くこと。

## 1. 方針

- Python 3.12（`.python-version` で固定。3.14 は torch・pyannote の対応が不確かなため使わない）。パッケージ管理は uv
- `src/voicevault/` のレイアウト。CLI は Typer、Web は FastAPI＋Jinja2＋素の JS（ビルド工程なし、CDN を使わない）
- 時刻はすべて**ミリ秒の整数**（`*_ms`）。日時はローカルタイムゾーン付きの ISO 8601 文字列（`datetime.now().astimezone().isoformat(timespec="seconds")`）
- コードの識別子とコメントは英語。利用者に見える文字列（CLI のメッセージ、UI、通知、要約テンプレート）は日本語
- 重い依存（pyannote・torch・faster-whisper・onnxruntime）は optional extra にし、**モジュールの先頭で import しない**（関数の中で遅延 import する）
- 外部への通信は、モデルのダウンロードとローカルの LLM（127.0.0.1）だけ。テレメトリーはない
- ファイルは一時ファイルに書いてから `os.replace` で置き換える（書きかけを残さない）
- テストは pytest。モデルの重み・実機・ネットワークを使わない。それらが必要なテストには `@pytest.mark.models` / `@pytest.mark.hardware` を付ける（既定では実行しない）
- ASR・話者分離・LLM には、それぞれ `fake` 実装を用意する（CI と結合テスト用。§11.4）

## 2. ディレクトリと担当

| パス | 担当 | 内容 |
|---|---|---|
| `pyproject.toml`、`.python-version`、`.gitignore` | 基盤 | 依存はすべて基盤が宣言する。**他の担当は編集しない**（足りない依存は最終報告に書く） |
| `src/voicevault/{__init__,__main__,config,paths,ids,models,db,timemap,audio,notify,system,secrets,log}.py` | 基盤 | 共通部品 |
| `src/voicevault/jobs/{queue,spawn}.py` | 基盤 | ジョブの登録と状態遷移（DB 操作のみ） |
| `src/voicevault/pipeline/{context,registry}.py` | 基盤 | ステップの共通インターフェース |
| `src/voicevault/data/config.default.yaml` | 基盤 | コメント付きの既定設定 |
| `src/voicevault/cli/__init__.py`、`cli/config.py` | 基盤 | Typer アプリ本体、`version`、`config show/path/init` |
| `src/voicevault/recorder/`、`cli/rec.py` | A：録音 | ライブ録音、自動録音、録音サービス、セッション化 |
| `src/voicevault/ingest/`、`src/voicevault/data/devices/`、`cli/session.py`、`cli/ingest.py` | B：取り込み | TXからの取り込み、アップロード、範囲の切り出し |
| `src/voicevault/pipeline/{preprocess,vad,transcribe}.py`、`pipeline/asr/` | C：前処理・文字起こし | |
| `src/voicevault/speakers/`、`cli/speakers.py` | D1：話者 | pyannote、話者の割り当て、話者名 |
| `src/voicevault/summarize/`、`src/voicevault/export/`、`src/voicevault/data/templates/`、`cli/summary.py` | D2：要約・書き出し | |
| `src/voicevault/jobs/runner.py`、`launchd.py`、`doctor.py`、`probe.py`、`cli/ops.py` | E：運用 | ランナー、run-once、launchd、doctor、device probe、models pull |
| `src/voicevault/web/`、`cli/ui.py` | F：Web UI | |
| `tests/<担当名>/` | 各担当 | `tests/core`（基盤）、`tests/recorder`、`tests/ingest`、`tests/pipeline`、`tests/speakers`、`tests/summarize`、`tests/jobs`、`tests/web`。共通フィクスチャは `tests/conftest.py`（基盤） |

基盤は、他の担当のモジュールを§9のシグネチャどおりに**スタブ**（`raise NotImplementedError`）として先に作る。各担当はスタブの中身を実装する。

## 3. データディレクトリ

```
~/VoiceVault/                     # config.data_dir（環境変数 VOICEVAULT_DATA_DIR で上書き可。権限 0700）
  voicevault.db                   # SQLite（WAL、busy_timeout 5000ms、foreign_keys ON）
  sessions/YYYY/MM/<session_id>/  # YYYY/MM はセッションIDの日付から決まる
    source/                       # 元ファイル（取り込み後は 0444）
    work/                         # 中間ファイル（§6）
    export.md
  recordings/<recording_id>/      # セッション化する前のライブ録音（§7）
  models/                         # モデルの重み（whisper/ など）
  run/                            # recorder.sock、recorder.json、recorder.lock、runner.lock、runner.json（§14）、colab.json（§13.4）
  logs/
~/.config/voicevault/             # 環境変数 VOICEVAULT_CONFIG_DIR で上書き可
  config.yaml
  devices/*.yaml                  # 利用者のデバイスプロファイル（同梱分を上書き・追加）
  templates/*.md                  # 利用者の要約テンプレート
```

- セッションID：`YYYYMMDD-HHMMSS-xxxx`（開始時刻のローカル時刻＋4桁の16進乱数）。`ids.new_session_id(dt)`
- 録音ID：同じ形式。`ids.new_recording_id(dt)`

## 4. 設定（`config.py`）

pydantic v2 のモデルで表す。YAML の読み書きは ruamel.yaml（ラウンドトリップでコメントを保つ）。未知のキーは警告して無視する。

```yaml
mode: local
data_dir: ~/VoiceVault
run_condition: on_power          # immediate | on_power | on_idle
idle_minutes: 5                  # on_idle のときの無操作時間

input:
  live:
    devices: ["Wireless Mic Rx"] # 部分一致。先に見つかったものを使う
    chunk_minutes: 5
    downmix_identical_channels: true
    block_ms: 100
  auto_record:
    enabled: false
    trigger: auto                # auto | digital_zero | device_presence
    zero_seconds: 1.0
    on_confirm_seconds: 0.2      # 0でないサンプルがこの秒数続いたら、TXのONとみなす
    preroll_seconds: 3
    min_session_seconds: 30
    reconnect_grace_seconds: 120
    poll_seconds: 2.0            # device_presence の監視間隔
    notify: true
  import:
    auto_process: true
    merge_max_gap_seconds: 2
    delete_after_import: false
    prefer_variant: orig         # orig | edited | both
  profiles_dir: ~/.config/voicevault/devices

preprocess:
  loudnorm: true
  target_lufs: -18
  vad:
    backend: auto                # auto | silero | energy
    min_speech_ms: 250
    min_silence_ms: 600
    pad_ms: 200
    max_chunk_minutes: 10        # 文字起こしを再開できる単位

asr:
  engine: auto                   # auto | whisper_cpp | faster_whisper | fake
  model: kotoba-whisper-v2.0
  language: ja
  initial_prompt: ""
  hallucination_filter: true
  whisper_cpp:
    binary: whisper-cli
    model_path: null             # null なら models/whisper/ の既定ファイル
    model_repo: kotoba-tech/kotoba-whisper-v2.0-ggml
    model_file: ggml-kotoba-whisper-v2.0-q5_0.bin
    threads: null
    extra_args: []
  faster_whisper:
    model: kotoba-tech/kotoba-whisper-v2.0-faster
    device: auto
    compute_type: auto

diarization:
  enabled: true
  pipeline: pyannote/speaker-diarization-community-1   # "fake" も可
  device: auto                   # auto | mps | cpu
  num_speakers: auto             # auto | 整数
  min_speakers: 1
  max_speakers: 6

llm:
  provider: auto                 # auto | ollama | openai | fake
  base_url: http://127.0.0.1:11434/v1
  model: qwen3:8b
  num_ctx: 16384
  temperature: 0.7
  max_output_tokens: 4096
  options: { top_p: 0.8, top_k: 20, min_p: 0.0, repeat_penalty: 1.05 }
  keep_alive: 0
  api_key_env: null
  chunk_chars: 6000
  timeout_seconds: 900

summary:
  default_template: general
  templates_dir: ~/.config/voicevault/templates
  auto_title: true

processing:
  preset: local                  # 1a では local のみ動く。他は 1b
  steps: {}
  colab_fallback_hours: 24

colab:                           # 1b。読み込めるようにだけしておく
  enabled: false
  drive_dir: ""
  upload_format: flac
  delete_after_pull: true
  view_export: false

privacy:
  default_allow_external_text: false

ui:
  host: 127.0.0.1
  port: 8765

experimental:
  dji_usb_control: false
```

関数：

```python
def default_config_path() -> Path            # VOICEVAULT_CONFIG があればそれ、なければ config_dir/config.yaml
def config_dir() -> Path
def load_config(path: Path | None = None) -> Config   # ファイルがなければ既定値。~ を展開する。VOICEVAULT_DATA_DIR を反映
def save_config(cfg: Config, path: Path | None = None) -> None
def set_config_value(dotted_key: str, value: Any, path: Path | None = None) -> Config  # コメントを保ったまま1項目を書き換える
def write_default_config(path: Path | None = None, *, overwrite: bool = False) -> Path
```

## 5. データベース（`db.py`）

`PRAGMA user_version` でマイグレーションする。スキーマ：

```sql
CREATE TABLE sessions (
  id TEXT PRIMARY KEY,
  title TEXT,
  started_at TEXT NOT NULL,
  ended_at TEXT,
  duration_ms INTEGER,
  input_type TEXT NOT NULL,          -- import | live_manual | live_auto | upload | cut
  input_device TEXT,
  template TEXT NOT NULL,
  status TEXT NOT NULL,              -- SessionStatus
  diarization_enabled INTEGER NOT NULL,
  num_speakers INTEGER,              -- NULL = auto
  min_speakers INTEGER,
  max_speakers INTEGER,
  locations TEXT NOT NULL DEFAULT '{}',   -- JSON {step: "local"|"colab"}
  allow_external INTEGER NOT NULL DEFAULT 0,
  parent_session_id TEXT REFERENCES sessions(id) ON DELETE SET NULL,
  cut_from_ms INTEGER, cut_to_ms INTEGER,
  gaps TEXT NOT NULL DEFAULT '[]',   -- JSON [{start_ms,end_ms}] 入力が途切れていた区間（セッションの時間軸）
  meta TEXT NOT NULL DEFAULT '{}',
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE TABLE source_files (
  id INTEGER PRIMARY KEY,
  session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  seq INTEGER NOT NULL,
  path TEXT NOT NULL,                -- data_dir からの相対パス
  original_path TEXT,
  sha256 TEXT NOT NULL,
  device_id TEXT,
  recorded_at TEXT,
  offset_ms INTEGER NOT NULL DEFAULT 0,   -- セッションの時間軸での開始位置
  duration_ms INTEGER,
  sample_rate INTEGER, channels INTEGER, sample_format TEXT,
  imported_at TEXT NOT NULL
);
CREATE INDEX idx_source_sha ON source_files(sha256);
CREATE TABLE segments (
  id INTEGER PRIMARY KEY,
  session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  seq INTEGER NOT NULL,
  start_ms INTEGER NOT NULL, end_ms INTEGER NOT NULL,
  text TEXT NOT NULL,
  confidence REAL,
  speaker TEXT,                      -- ラベル（SPEAKER_00）または NULL
  words TEXT NOT NULL DEFAULT '[]'   -- JSON [{start_ms,end_ms,text,p}]
);
CREATE TABLE speakers (
  session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  label TEXT NOT NULL,
  display_name TEXT,
  total_ms INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (session_id, label)
);
CREATE TABLE summaries (
  id INTEGER PRIMARY KEY,
  session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  version INTEGER NOT NULL,
  template TEXT NOT NULL, model TEXT NOT NULL, location TEXT NOT NULL DEFAULT 'local',
  markdown TEXT NOT NULL,
  created_at TEXT NOT NULL,
  UNIQUE (session_id, version)
);
CREATE TABLE jobs (
  id INTEGER PRIMARY KEY,
  session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  step TEXT NOT NULL,
  seq INTEGER NOT NULL,
  state TEXT NOT NULL,               -- pending | running | done | failed | skipped | waiting_colab
  location TEXT NOT NULL DEFAULT 'local',
  progress REAL NOT NULL DEFAULT 0,
  error TEXT,
  attempts INTEGER NOT NULL DEFAULT 0,
  started_at TEXT, finished_at TEXT, updated_at TEXT NOT NULL,
  UNIQUE (session_id, step)
);
CREATE TABLE highlights (id INTEGER PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  at_ms INTEGER NOT NULL, kind TEXT NOT NULL, label TEXT, created_at TEXT NOT NULL);       -- Phase 2
CREATE TABLE audit_log (id INTEGER PRIMARY KEY, at TEXT NOT NULL, kind TEXT NOT NULL, destination TEXT NOT NULL,
  session_id TEXT, bytes INTEGER, sha256 TEXT, detail TEXT);                               -- 1b
```

`models.py` の型（dataclass）：`Session`、`SourceFile`、`Word`、`Segment`、`Speaker`、`Summary`、`Job`。列挙は `str` を継承した `Enum`：

- `InputType`：import, live_manual, live_auto, upload, cut
- `SessionStatus`：imported（取り込み済）, preprocessing, transcribing, diarizing, summarizing, done, failed, colab_waiting
- `JobState`：pending, running, done, failed, skipped, waiting_colab
- `Step`：preprocess, transcribe, diarize, assign, summarize, export

`Session` には JSON 列を Python の値に戻したもの（`locations: dict`、`gaps: list[dict]`、`meta: dict`）と、`speaker_display(label) -> str` 用の補助を持たせない（表示名は `models.speaker_display(label, display_name, index)` で求める。名前がなければ「話者1」「話者2」…）。

`Repository`（`db.open_repo(paths) -> Repository`。`repo.conn` で生の SQL も使える）：

```python
create_session(*, started_at: str, input_type: InputType, input_device: str | None = None, title: str | None = None,
               template: str | None = None, diarization_enabled: bool | None = None, parent_session_id: str | None = None,
               cut_from_ms: int | None = None, cut_to_ms: int | None = None, gaps: list[dict] | None = None,
               meta: dict | None = None, session_id: str | None = None, status: SessionStatus = SessionStatus.imported) -> Session
get_session(sid) -> Session | None
list_sessions(*, limit: int | None = None, offset: int = 0, status: SessionStatus | None = None) -> list[Session]   # 新しい順
update_session(sid, **fields) -> Session        # JSON 列は Python の値で渡す。updated_at を更新
delete_session(sid) -> None                     # DB のみ。ファイル削除は呼び出し側
add_source_file(sid, *, seq, path, sha256, original_path=None, device_id=None, recorded_at=None, offset_ms=0,
                duration_ms=None, sample_rate=None, channels=None, sample_format=None) -> SourceFile
list_source_files(sid) -> list[SourceFile]      # seq 順
find_source_by_sha256(sha256) -> SourceFile | None
replace_segments(sid, segments: list[Segment]) -> None
list_segments(sid) -> list[Segment]
upsert_speakers(sid, speakers: list[Speaker]) -> None   # 既存の display_name は保つ。渡されなかったラベルは削除
list_speakers(sid) -> list[Speaker]
rename_speaker(sid, label, name) -> None
add_summary(sid, *, template, model, location="local", markdown) -> Summary   # version を自動採番
latest_summary(sid) -> Summary | None
list_summaries(sid) -> list[Summary]
```

## 6. 処理パイプライン

### 6.1 ステップと順序

`STEP_ORDER = [preprocess, transcribe, diarize, assign, summarize, export]`。`diarize` は `session.diarization_enabled` が偽なら skipped。`assign` は常に実行する（話者分離なしなら speaker=NULL で ASR の結果をそのまま DB に入れる）。

各ステップは `def run(ctx: StepContext) -> None`。`registry.get_step(step)` が文字列 `"module:function"` から遅延 import する：

| ステップ | 実装 | SessionStatus |
|---|---|---|
| preprocess | `voicevault.pipeline.preprocess:run` | preprocessing |
| transcribe | `voicevault.pipeline.transcribe:run` | transcribing |
| diarize | `voicevault.speakers.diarize:run` | diarizing |
| assign | `voicevault.speakers.assign:run` | diarizing |
| summarize | `voicevault.summarize.summarize:run` | summarizing |
| export | `voicevault.export.markdown:run` | summarizing |

```python
@dataclass
class StepContext:
    session: Session
    repo: Repository
    paths: Paths
    config: Config
    log: logging.Logger
    progress: Callable[[float], None]       # 0.0〜1.0。jobs.progress に書く（呼び出しは間引いてよい）
    def work_dir(self) -> Path              # 作成済みを返す
    def session_dir(self) -> Path
    def source_files(self) -> list[SourceFile]
    def abs_path(self, rel: str) -> Path    # data_dir 基準
```

### 6.2 work/ の成果物

| ファイル | 書く | 読む | 形式 |
|---|---|---|---|
| `audio16k.wav` | preprocess | diarize、Web UI の再生 | 16kHz・モノラル・PCM16。セッションの時間軸そのまま（t=0 がセッション開始。source の offset_ms に配置し、すき間は無音） |
| `speech16k.wav` | preprocess | transcribe | VAD で発話だけをつないだ音声（区間の間に 200ms の無音を入れる） |
| `timemap.json` | preprocess | transcribe | `TimeMap.save()` の形式（下記） |
| `asr/chunk_NNNN.json` | transcribe | transcribe（再開） | chunk ごとの結果（元の時間軸） |
| `asr.json` | transcribe | assign | `{"engine","model","language","segments":[{"start_ms","end_ms","text","confidence","words":[{"start_ms","end_ms","text","p"}]}]}`（元の時間軸、フィルター済み） |
| `diarization.json` | diarize | assign | `{"pipeline","num_speakers","turns":[{"start_ms","end_ms","speaker"}]}`（元の時間軸） |

DB の segments は assign が `asr.json`（＋あれば `diarization.json`）から毎回作り直す。だから話者分離を後から実行しても、文字起こしはやり直さない。

### 6.3 TimeMap（`timemap.py`、基盤）

```python
@dataclass(frozen=True)
class Span: cond_start_ms: int; orig_start_ms: int; duration_ms: int
@dataclass(frozen=True)
class Chunk: index: int; cond_start_ms: int; cond_end_ms: int

class TimeMap:
    spans: list[Span]; chunks: list[Chunk]
    @classmethod
    def from_speech_ranges(cls, ranges_ms: list[tuple[int, int]], *, gap_ms: int = 200, max_chunk_ms: int = 600_000) -> "TimeMap"
    def to_original(self, cond_ms: int) -> int     # すき間に落ちた値は、直前の span の終端に丸める
    def total_cond_ms(self) -> int
    def save(self, path: Path) -> None              # {"version":1,"gap_ms":..,"spans":[...],"chunks":[...]}
    @classmethod
    def load(cls, path: Path) -> "TimeMap"
```

chunk は span の境界で区切り、1つの chunk は max_chunk_ms 以下（1つの span がそれより長い場合だけ超えてよい）。

## 7. 録音サービス（A）

- 単一インスタンス（`run/recorder.lock` を flock）。モードは `auto`（`voicevault watch`、launchd から起動）と `manual`（`voicevault rec serve --manual`。録音が終わると終了する）
- 操作は Unix ソケット `run/recorder.sock`。1行の JSON で要求し、1行で応答する：`{"cmd": "status"|"start"|"stop"|"pause"|"resume"|"shutdown", ...}` → `{"ok": true, "status": {...}}` / `{"ok": false, "error": "..."}`
- 状態は `run/recorder.json` にも 4Hz 程度で書く（原子的に置き換え）。項目：`pid, mode, state(idle|waiting|recording|suspended|paused|error), device, trigger, level_dbfs, recording_id, started_at, elapsed_s, auto_enabled, message, updated_at`。`suspended` は一時的な切断の猶予中
- 録音：sounddevice の `InputStream`（コールバック → キュー → 書き込みスレッド）。`recordings/<recording_id>/chunk_NNNN.flac`（24bit。書いている間は `.part`）を chunk_minutes ごとに閉じる。`manifest.json` に `recording_id, mode, device, started_at, state, chunks:[{file, offset_ms, duration_ms}], gaps:[{start_ms,end_ms}], channels` を逐次書く
- チャンネル：両チャンネルが一致していればモノラルで書く（確認済みの事実：TX1台では ch1==ch2）
- 自動録音の判定（`autorecord.py` は I/O を持たない純粋な状態機械にし、ブロックを与えてイベントを返す形でテストする）：
  - digital_zero：ブロックの全サンプルが厳密に0ならゼロ。ゼロが zero_seconds 続いたら OFF。0でないブロックが on_confirm_seconds 続いたら ON。開始時は preroll のリングバッファを先頭に付ける
  - device_presence：poll_seconds ごとにデバイス一覧を更新し（ストリームを開いていないときに `sd._terminate(); sd._initialize()`）、現れたら開始、ストリームのエラーやコールバックの停止（2秒以上）で消えたとみなす
  - auto：一致したデバイス名が `^Wireless Mic Rx$` なら digital_zero、それ以外は device_presence
  - OFF になったら suspended にし、書き込みを止める。reconnect_grace_seconds 以内に ON に戻れば同じ録音を続け、gap を記録する（次の chunk の offset_ms は gap を含めた位置）。猶予を過ぎたら、gap の開始時点で録音を終える
  - min_session_seconds 未満の自動録音は破棄する（手動録音は破棄しない）
- 起動時に `system.mic_permission_status()` を確認する。denied/restricted なら通知して state=error。not_determined なら `request_mic_permission()` を試す
- 録音中は `system.prevent_sleep()`。開始・終了を通知（auto_record.notify）
- 録音の終了 → `sessionize.finalize_recording()`：セッションを作成し（input_type live_auto/live_manual）、chunk を `sessions/.../source/` に移し、source_files を登録し、duration_ms と gaps を設定し、`jobs.queue.enqueue_session()` → `jobs.spawn.spawn_background_runner()`
- `recover_orphans()`：manifest があるのにプロセスが生きていない録音をセッション化する（`.part` は ffmpeg で読める範囲を救出し、駄目なら捨てる）

## 8. ジョブ（基盤の queue と E の runner）

```python
# jobs/queue.py（基盤）
STEP_ORDER: list[Step]
def plan_steps(session: Session) -> list[Step]
def enqueue_session(repo, session_id: str, *, from_step: Step | None = None, only: list[Step] | None = None) -> None
    # (session, step) の行を作り直すか pending に戻す。from_step 以降を pending にする。only を指定するとそのステップだけ
def next_pending(repo) -> tuple[Session, Job] | None     # 古いセッション順・seq 順。前のステップが done/skipped のものだけ
def mark_running(repo, job_id) / mark_done(repo, job_id) / mark_skipped(repo, job_id)
def mark_failed(repo, job_id, error: str) -> None        # attempts を増やす
def set_progress(repo, job_id, progress: float) -> None
def reset_stale_running(repo) -> int                     # running を pending に戻す（ランナーのロックを取った後に呼ぶ）
def session_status_for_step(step: Step) -> SessionStatus
def refresh_session_status(repo, session_id) -> SessionStatus   # ジョブの状態からセッションの status を決めて保存
MAX_ATTEMPTS = 3

# jobs/spawn.py（基盤）
def spawn_background_runner(config_path: Path | None = None) -> None   # `python -m voicevault run-once --no-ingest` を切り離して起動

# jobs/runner.py（E）
@dataclass
class RunReport: processed: list[str]; failed: list[str]; skipped_reason: str | None
def run_pending(cfg, *, session_id: str | None = None, ignore_conditions: bool = False) -> RunReport
    # run/runner.lock を非ブロッキングで取る（取れなければ skipped_reason="already_running"）
    # reset_stale_running → ループ：条件確認 → next_pending → ステップ実行（prevent_sleep 中）→ 状態更新 → 通知
def run_once(cfg, *, ingest: bool = True) -> RunReport   # 取り込み → recover_orphans → run_pending
def check_run_condition(cfg) -> tuple[bool, str]
```

## 9. モジュール間の API（スタブとして基盤が作る）

```python
# recorder/client.py（A）
def get_status(cfg) -> dict | None              # サービスが動いていなければ None
def start_manual(cfg, device: str | None = None) -> dict   # サービスがなければ manual モードで起動してから開始
def stop(cfg) -> dict
def pause(cfg) -> dict
def resume(cfg) -> dict
def set_auto(cfg, enabled: bool) -> None        # 設定を書き換え、launchd の watch エージェントを登録・解除する
# recorder/sessionize.py（A）
def finalize_recording(cfg, repo, paths, rec_dir: Path) -> str | None   # セッションID。破棄したら None
def recover_orphans(cfg, repo, paths) -> list[str]

# ingest/scan.py（B）
@dataclass
class ImportReport: sessions: list[str]; files_imported: int; files_skipped: int; volumes: list[str]; errors: list[str]
def import_from_mounted_devices(cfg, repo, paths) -> ImportReport
# ingest/upload.py（B）
def import_files(cfg, repo, paths, files: list[Path], *, title: str | None = None, move: bool = False) -> list[str]
# ingest/cut.py（B）
def parse_time_spec(spec: str, session: Session) -> int    # "MM:SS" / "HH:MM:SS"（経過時間）/ "@HH:MM[:SS]" / ISO 日時（時計の時刻）→ セッション内の ms
def cut_session(cfg, repo, paths, session_id: str, start_ms: int, end_ms: int, *, title: str | None = None) -> str

# pipeline/asr/models.py（C）
def resolve_whisper_cpp_model(cfg) -> Path | None
def ensure_asr_model(cfg, *, download: bool = True) -> str     # 使うモデルのパスまたは名前

# speakers/diarize.py（D1）
def ensure_pipeline(cfg) -> None     # トークンの確認と重みのダウンロード

# summarize/summarize.py（D2）
def summarize_session(cfg, repo, session_id: str, *, template: str | None = None, model: str | None = None) -> Summary
# summarize/llm.py（D2）
class LLMClient(Protocol):
    def chat(self, messages: list[dict], *, temperature: float | None = None, options: dict | None = None) -> str
    # HTTP クライアントは呼び出しのたびに last_result: ChatInfo（stop_reason・output_tokens・truncated）を設定する
def make_client(cfg) -> LLMClient
def ensure_model(cfg) -> None
# summarize/templates.py（D2）
@dataclass
class TemplateInfo: name: str; title: str; description: str; path: Path | None
def list_templates(cfg) -> list[TemplateInfo]
# export/markdown.py（D2）
def render_session(repo, session_id: str) -> str

# launchd.py（E）
LABEL_PREFIX = "io.github.voicevault"
def install_agents(cfg, *, watch: bool | None = None) -> list[Path]   # watch=None なら設定の auto_record.enabled に従う
def uninstall_agents() -> None
def install_watch_agent(cfg) -> Path
def uninstall_watch_agent() -> None
def agent_status() -> dict
# doctor.py（E）
@dataclass
class Check: name: str; status: str; detail: str; hint: str | None = None    # status: ok | warn | fail | info
def run_checks(cfg) -> list[Check]
# probe.py（E）
def probe_devices(cfg) -> dict
def profile_template(probe: dict) -> str

# web/app.py（F）
def create_app(cfg) -> "FastAPI"
```

## 10. CLI

`voicevault` = `voicevault.cli:main`。`cli/__init__.py` が各モジュールの `register(app: typer.Typer) -> None` を呼ぶ。

| ファイル | コマンド |
|---|---|
| `cli/config.py`（基盤） | `version`、`config show`、`config path`、`config init [--force]` |
| `cli/rec.py`（A） | `rec start [--device]`、`rec stop`、`rec status`、`rec pause`、`rec resume`、`rec auto on\|off\|status`、`rec serve [--manual]`（内部用）、`watch` |
| `cli/ingest.py`（B） | `ingest [--path DIR]`（マウント中のTXから取り込む。`--path` で任意のフォルダ）、`import FILE...` |
| `cli/session.py`（B） | `session list`、`session show ID`、`session cut ID --from --to [--title]`、`session delete ID [--yes]` |
| `cli/speakers.py`（D1） | `diarize ID [--num-speakers N]`、`speakers list ID`、`speakers rename ID LABEL NAME` |
| `cli/summary.py`（D2） | `summarize ID [--template --model]`、`export ID [-o PATH]`、`templates list` |
| `cli/ops.py`（E） | `run-once [--no-ingest] [--force]`、`process ID [--from-step STEP] [--wait]`、`jobs [ID]`、`doctor [--json]`、`device probe [--json] [--profile]`、`install-agent`、`uninstall-agent`、`models pull [asr\|diarization\|llm\|all]` |
| `cli/ui.py`（F） | `ui [--port] [--no-browser]` |

## 11. テスト用の共通フィクスチャ（`tests/conftest.py`、基盤）

- `cfg`：一時ディレクトリを data_dir と config_dir にした Config（`VOICEVAULT_DATA_DIR`・`VOICEVAULT_CONFIG_DIR` も設定）。asr.engine・diarization.pipeline・llm.provider は `fake`
- `paths`、`repo`
- `make_wav(path, seconds, *, sr=48000, channels=1, kind="tone"|"silence"|"speechlike", subtype="PCM_24")`：合成音声
- `make_session(repo, paths, seconds=..., input_type=...)`：source を1つ持つセッションを作る

## 12. 実装メモ（Phase 1a 実装後の差分）

§2〜§11 の取り決めに対して、実装で加えたこと・変えたことの一覧。シグネチャの変更はすべて**キーワード引数の追加**で、既存の呼び出し方はそのまま使える。

### 基盤・CLI 共通

- `cli/_common.not_implemented`（スタブ用）は削除した。すべてのコマンドが実装済み
- `notify.notify` は環境変数 `VOICEVAULT_NO_NOTIFY=1` で通知を出さない（ログだけ）。`tests/conftest.py` の autouse フィクスチャが全テストで `VOICEVAULT_NO_NOTIFY=1`・`VOICEVAULT_NO_SPAWN=1` を設定する（独自の MonkeyPatch なので、テストが `monkeypatch.undo()` を呼んでも外れない）
- 結合テスト `tests/integration/`：fake エンジンで、取り込み（wav・m4a）・ライブ録音（すき間あり）・復旧・切り出し・再話者分離・失敗と再試行・実行条件・CLI・Web を通して確認する
- `config set-secret NAME [--delete]` を追加した（値は伏せ字で入力を求め、`secrets.set_secret` でキーチェーンに保存）。`hf_token` の設定手順はこれを案内する
- `pyproject.toml`：`diarize`・`all` の extra を `pyannote.audio>=4.0` に固定。wheel に `data/{*.yaml,devices/*.yaml,templates/*.md}`・`web/templates/**`・`web/static/**` を明示的に含める。`readme = "README.md"`

### A：録音（`recorder/`、`cli/rec.py`）

- `rec serve --manual --device NAME`（client が手動モードのサービスを起動するときに使う）
- ソケットのパスが 103 バイトを超える場合は、ユーザーの一時フォルダの `voicevault-<data_dir のハッシュ>.sock` を使う（`ipc.socket_path`）
- 状態の項目を追加：`kind`（manual | auto）、`signal`（入力が非ゼロか）、`audio_s`（書いた音声の秒数）、`last_session_id`
- client の各関数は例外を投げず、`{"ok": False, "error": "<日本語>", "status": ...}` を返す（サービスが動いていない場合も同じ）。Web API はこれを 409 にする
- 自動録音のプリロールは、先頭のデジタルゼロのブロックを捨てる（TX が OFF だった時間を含めない）
- 手動録音中に TX が OFF になっても suspended にせず、ゼロをそのまま書き続ける（手動録音は利用者が止めるまで続く）
- ステレオは一度でも左右が異なるブロックが来たら、その録音の残りはステレオのまま（チャンクごとにモノラルとステレオが入れ替わらない）
- 時計は `CLOCK_MONOTONIC`（スリープ中も進む）。1 秒を超える飛びはスリープによる切断として扱う
- テスト用の入力差し替え：環境変数 `VOICEVAULT_RECORDER_FAKE`（JSON のスクリプト）
- `watch` は `input.auto_record.enabled` が false でも起動されれば監視する（警告をログに出す）
- `finalize_recording(..., *, spawn=True)`・`recover_orphans(..., *, spawn=True)`：`spawn=False` ならジョブを登録するだけでランナーを起動しない（`run_once` は自分で処理するので False を渡す。ランナーの二重起動を防ぐ）

### B：取り込み（`ingest/`、`cli/ingest.py`、`cli/session.py`）

- `import_from_mounted_devices(..., *, volumes_root=None)`（テスト用に `/Volumes` を差し替える）、`import_from_directory(cfg, repo, paths, dir)`（`ingest --path`）
- `ImportReport.free_space: dict[str, int]`（ボリュームの空き容量。取り込みのたびに表示）
- `import_files(..., *, errors: list[str] | None = None)`：None なら読めないファイルが1つでもあれば何も取り込まずに ValueError。リストを渡すとファイルごとのメッセージを追記して残りを取り込む（CLI と Web はリストを渡す）
- ライブラリ関数はジョブの登録（`auto_process`）までで、ランナーは起動しない。起動は呼び出し側（CLI・Web）が行う
- 同梱プロファイルの `filename_regex` は TX/DJI/MIC で始まるファイル名だけに限定（ボリューム名が未確認のため、誤取り込みを防ぐ）
- 開始時刻の最後の手段は「更新時刻 − 長さ」。2015 年より前か、現在より 1 日以上先の日時は、デバイスの時計が合っていないとみなして使わない
- `session show/delete` は一意に決まる ID の前方一致を受け付ける
- 取り込み済みの判定は SHA-256 に加え、`original_path` とサイズの一致でも行う（ハッシュを計算せずにスキップできる）

### C：前処理・文字起こし（`pipeline/`）

- `detect_speech(path, cfg, *, progress=None)`
- ラウドネス：ebur128 で測った値から 1 つのゲインを決めて掛け、ソフトリミッター（-1 dBFS から、上限 -0.18 dBFS）で int16 のクリップを防ぐ
- ダウンミックスは `pan=mono|c0=...` で明示的に行う
- ASR の時刻を元の時間軸に戻すとき、セグメントの**開始**がすき間（span の間の 200ms）に落ちたら次の span の先頭に進める。終端は §6.3 どおり `TimeMap.to_original`（直前の span の終端）
- `asr/chunk_NNNN.json` に `version`・`engine`・`model`・`language`・`initial_prompt`・`spans_key`（その chunk の span のハッシュ）を書き、一致しないものは再利用しない
- whisper-cli は `-ojf -np` で呼ぶ。`initial_prompt` があれば `--prompt`、なければ `-mc 0`
- Silero VAD のモデルは faster-whisper 同梱の onnx、なければ `models/vad/silero_vad.onnx`（`backend: silero` のときだけ自動ダウンロード。`auto` ではダウンロードせず、なければ energy）

### D1：話者（`speakers/`、`cli/speakers.py`）

- `diarize ID [--num-speakers N | --min-speakers N --max-speakers N]`
- 1 つの ASR セグメントが複数の話者にまたがる場合は、単語の時刻で分割し、テキストも分割する
- `speakers.total_ms` は、その話者のターンの和集合の長さ（重なりを二重に数えない）
- assign は話者分離が無効なら speakers テーブルを空にする
- pyannote 4 の `exclusive_speaker_diarization`（同時に1人）を優先して使う
- pyannote のテレメトリーを無効化し、`PYTORCH_ENABLE_MPS_FALLBACK=1` を設定する。重みは Hugging Face のキャッシュに置く（`models/` ではない）

### D2：要約・書き出し（`summarize/`、`export/`）

- `make_client(cfg, *, transport=None)`・`ensure_model(cfg, *, transport=None)`（テスト用の httpx transport）、`summarize_session(..., *, progress=None)`
- `TemplateInfo.path` は同梱テンプレートでも常に設定する
- テンプレートの形式：先頭のコメント（任意）、`---` で囲んだ `name`・`title`・`description`、続いて `=== system ===`・`=== structure ===`・`=== single ===`・`=== map ===`・`=== reduce ===` の各セクション。プレースホルダーは `{transcript}`・`{notes}`・`{date}`・`{duration}`・`{speakers}`・`{part}`・`{structure}`（同梱の `general.md` の先頭に説明あり）
- 文字起こしを LLM に渡すとき、同じ話者の連続した発話をまとめる（1 ブロック最長 60 秒、間隔 10 秒まで）
- 要約の見出しは `###` 以下にずらす（export.md の `## 要約` の下に入るため）
- **出力の暴走対策（2026-11-28）**：Qwen3 が低い temperature で同じ文を繰り返し続け、出力の上限がないため Ollama が（コンテキストをずらして）時間切れまで生成していた。対策として、`llm.max_output_tokens`（既定 4096。Ollama `options.num_predict`／OpenAI `max_tokens`）と `llm.options`（既定 `top_p 0.8, top_k 20, min_p 0.0, repeat_penalty 1.05`。OpenAI 互換では `top_p`・`presence_penalty`・`frequency_penalty`・`seed` だけ送る）を送り、`temperature` の既定を 0.7 にした。停止理由（Ollama `done_reason`／OpenAI `finish_reason`）を `client.last_result` で返し、`summarize.guarded_chat` が上限で切れた応答（`length`）を `collapse_repetition`（`summarize/repetition.py`）で整えて、temperature +0.2（最大 1.0）・`repeat_penalty` 1.15 で 1 回だけやり直す。やり直しも切れたら、繰り返しの少ないほうの整えた応答を使い警告を出す（上限で切れただけでは要約を失敗させない）。すべての応答に `collapse_repetition` をかける（連続する同じ行、末尾で繰り返すブロック、最終行で繰り返す語句を除く。通常の Markdown は変えない）。Colab の要約も同じ `OllamaClient` を通るので同じ設定が効く
- **keep_alive**：`llm.keep_loaded(client)` で 1 回の要約（map・reduce・タイトル）をまとめる。設定の `keep_alive` が 0 なら、その間は `"2m"` を送ってモデルを読み込んだままにし、最後に `POST /api/generate {"model", "keep_alive": 0}` で解放する（JOB-04 を守りつつ、呼び出しごとの再読み込みを避ける）

### E：運用（`jobs/runner.py`、`launchd.py`、`doctor.py`、`cli/ops.py`）

- `run_once(cfg, *, ingest=True, ignore_conditions=False)`（`run-once --force`）、`run_checks(cfg, *, online=False)`（`doctor --online`）
- `RunReport.processed` はこの実行で done になったセッション、`failed` はこの実行でステップが失敗したセッション
- 失敗したジョブは同じ実行の中では再試行しない（次の実行で、`MAX_ATTEMPTS` まで）。失敗したセッションのほかのセッションは続けて処理する
- launchd の plist に `VOICEVAULT_CONFIG`・`VOICEVAULT_CONFIG_DIR`・`VOICEVAULT_DATA_DIR` を引き継ぐ。`install_runonce_agent`・`build_*_plist`・`launchctl()` などの補助関数あり。`VOICEVAULT_LAUNCH_AGENTS_DIR`・`VOICEVAULT_LAUNCHCTL_DRYRUN=1` でテストできる
- `process ID --wait` は別のランナーが動いていれば（例：`import` が起動したもの）終わるのを待ってから処理する
- doctor に VAD のチェック（`vad.resolve_backend`）を追加。「使えるエンジン」に whisper.cpp / faster-whisper のどちらを使うかを表示する

### F：Web UI（`web/`）

- `GET /api/sessions/{id}/jobs`（ポーリング用の軽い状態）
- 録音 API：`GET /api/recorder` → `{"running", "status", "auto_enabled"}`、`POST /api/recorder/{start|stop|pause|resume}` → `{"ok": true, "status"}`。client が `ok: false` を返したら 409 と `detail` にそのメッセージ。UI はすべての状態（idle・waiting・recording・suspended・paused・error と、サービス停止中）を日本語で表示する
- 処理中（running のジョブがある）のセッションへの再処理・削除は 409
- 状態を変える要求には `X-VoiceVault: 1` ヘッダーを必須にし、`Origin` があればループバックのものだけ許可する。CSP を付ける
- `PATCH` の `locations` はステップ名と `local` だけを受け付ける（Phase 1b で `colab` も受け付けるようにした。§13.7）
- `POST /api/upload` → `{"sessions": [...], "errors": ["<ファイル名>: <理由>"], "skipped": <取り込み済みの数>}`。全部読めなかったときだけ 400
- 話者名の変更（`PUT /api/sessions/{id}/speakers/{label}`）は、CLI と同じく export を再登録してランナーを起動する

### ランナーの起動（まとめ）

| 呼び出し元 | 動き |
|---|---|
| `run-once`（launchd） | 取り込み → `recover_orphans(spawn=False)` → 同じプロセスで `run_pending` |
| CLI `ingest`・`import`・`session cut`・`process`（`--wait` なし）・`speakers rename` | ジョブを登録して `spawn_background_runner` を 1 回 |
| CLI `process --wait`・`diarize` | 同じプロセスで `run_pending(session_id=..., ignore_conditions=True)` |
| CLI `summarize` | ジョブを使わず、その場で要約して export.md を更新 |
| Web の取り込み・再処理・話者分離・再要約・切り出し・話者名の変更 | ジョブを登録して `spawn_background_runner` を 1 回 |
| 録音サービス（録音の終了） | `finalize_recording` → `spawn_background_runner` |

`VOICEVAULT_NO_SPAWN=1` で `spawn_background_runner` は何もしない（テストのフィクスチャが設定する）。ランナーは `run/runner.lock` で 1 つに限られるので、重複して起動しても後のものはすぐ終わる。

### 残っている課題

- 時刻の整形関数（`H:MM:SS`・`HH:MM:SS`・「3分」など）が各モジュールにあり、書式が少しずつ違う。統一は見送った
- doctor は `asr.base.select_engine_name` を直接は使わない（テストが `system.which` と `_has_module` を差し替える作りのため）。判定の順序は同じにしてある
- fake LLM で作った要約でも、`summaries.model` には設定の `llm.model` が入る

## 13. Phase 1b：Colab CLI での処理

2026-11-27 の検証で、公式の Colab CLI（`google-colab-cli` 0.8、コマンド `colab`）を使えば、ブラウザを開かずに Mac から Colab の GPU を使えると確認できた（T4 で large-v3 の文字起こしは M2 の約 10 倍、pyannote は約 1.8 倍で結果は同一）。要件書 §7 の「ノートブックを手で実行し Drive で受け渡す」設計はやめ、**ランナーが Colab CLI で VM を借りて、その場で処理して結果を受け取る**形にする。Drive は使わない。

### 13.1 方針

- 処理場所はステップごとに `local` か `colab`。Colab にできるのは **transcribe・diarize・summarize** の3つだけ（preprocess・assign・export は常に local）
- ランナー1回の実行につき VM は最大1台。最初に colab のステップが来たときに借り、colab のステップが残っていなければ返す。どんな終わり方でも必ず `colab stop` する
- Colab CLI は**サブプロセスで呼ぶ**（`colab_cli` を import しない。別の venv にあり、内部 API は不安定）。CLI の場所は `colab.cli`、名前だけなら `PATH` と `~/.local/bin` を探す（launchd の PATH には `~/.local/bin` がない）
- CLI のセッション状態は `--config <data_dir>/run/colab-cli-sessions.json` で VoiceVault 専用にし、利用者自身の Colab CLI の利用と混ぜない。VM の名前は `<colab.session_prefix>-<8桁の16進>`。後片付け（孤児の停止）はこの接頭辞の VM だけを対象にする
- **検証で見つかった注意点**（すべて実装に反映する）
  - `upload`／`download` の相対パスは VM の `/` 基準、`exec` は `/content` で動く → リモートのパスは常に絶対パス（`/content/vv/...`）
  - `colab exec` は Python が例外を出しても終了コード 0 → 成否は**結果ファイル**で判定する
  - `colab exec --timeout` の既定は「出力なし 30 秒で失敗」→ `--timeout 0` を渡し、全体の時間制限は VoiceVault 側で持つ
  - `exec --env` の値と、実行したコード・出力はすべて `~/.config/colab-cli/history/<VM名>.jsonl` に平文で残る → **秘密も本文も exec のコードや出力に載せない**。データはファイルで送る（`upload` の履歴はパスだけ）。VM を止めたら履歴ファイルを消す（`colab.purge_cli_history`）
  - 未ログインの CLI は認証コードの入力を待つ → stdin は常に `/dev/null`。認証を求める出力（`accounts.google.com`・`authorization code`）を見つけたら `ColabAuthRequired`
  - GPU の割り当ては `Service Unavailable`（503）などで失敗することがある → `colab.accelerators` を順に試し、`allocate_rounds` 周まで待って繰り返す。だめなら `ColabUnavailable`
  - Colab の CUDA は 13 系。faster-whisper（ctranslate2）は CUDA 12 の `libcublas.so.12` を要るので、`nvidia-cublas-cu12`・`nvidia-cudnn-cu12==9.*` を入れて、それを `LD_LIBRARY_PATH` に足した**子プロセス**で動かす
  - Colab の `av`（PyAV）は faster-whisper の `metadata_errors` 引数を受け付けない → 音声は ffmpeg で float32 に decode して numpy で渡す
  - Colab のシークレット（`HF_TOKEN`）は CLI からは読めない → HF トークンはファイルで送り、VM 側で読んだらすぐ消す
  - pyannote は `pyannote.audio>=4` を「インストール済みの torch に固定する制約ファイル」付きで入れる（失敗したら固定なしで入れ直す）
- 監査ログ（EXT-02）：VM に送ったファイルはすべて `audit_log` に記録する（`kind`、`destination="colab:<VM名>"`、`session_id`、`bytes`、`sha256`）
- 外部送信の表示（SEC-01）：transcribe か diarize が colab なら「音声を含む」、summarize だけ colab か `allow_external` なら「テキストのみ」、それ以外は「送信なし」

### 13.2 設定（基盤）

```yaml
processing:
  preset: local                # local | colab（文字起こし・話者分離・要約） | colab-text（要約のみ）
  steps: {}                    # ステップごとの上書き。例: { diarize: local }
  colab_fallback_hours: 24     # Colab を使えない状態がこの時間続いたら local で処理する（0 で無効＝待ち続ける）

colab:
  enabled: false               # 全体のスイッチ。false なら preset に関係なく local
  cli: colab                   # Colab CLI のパスまたは名前
  accelerators: [L4, T4]       # VM を借りるときに順に試す GPU（L4 は 24GB で約 1.7 CU/時、T4 は 16GB で約 1.2 CU/時）
  allocate_rounds: 3           # accelerators を何周試すか
  allocate_backoff_seconds: 20 # 周の間の待ち時間
  session_prefix: voicevault
  command_timeout_seconds: 300 # new・upload・download・stop の時間制限
  exec_timeout_seconds: 3600   # リモート呼び出し1回の時間制限
  purge_cli_history: true
  part_minutes: 10             # 音声を送るときの1ファイルの長さ（無音の位置で区切る）
  upload_format: flac          # flac のみ対応（opus は将来）
  asr:
    model: large-v3            # faster-whisper のモデル名
    compute_type: float16
    beam_size: 5
    vad_filter: true           # faster-whisper 内蔵の Silero VAD（既定の緩い設定）
  llm:
    model: qwen3:30b-a3b-instruct-2507-q4_K_M   # VM 上の Ollama で使うモデル（19GB。L4 に収まる）
    models_by_accelerator: {T4: qwen3:14b}       # GPU ごとの上書き（19GB のモデルは T4 に載らない）
    num_ctx: 16384
  # drive_dir・delete_after_pull・view_export：旧設計（Drive）の項目。読み込めるが使わない
```

```python
# config.py（基盤）：上記に対応する ColabAsrConfig・ColabLlmConfig・ColabConfig・ProcessingConfig
#   ProcessingConfig.preset: Literal["local", "colab", "colab-text"]
#   ProcessingConfig.steps: dict[str, Literal["local", "colab"]]

# jobs/locations.py（基盤・新規）
Location = Literal["local", "colab"]
COLAB_STEPS: tuple[Step, ...] = (Step.transcribe, Step.diarize, Step.summarize)
PRESETS: dict[str, dict[Step, Location]]          # local: {} / colab: 3ステップ / colab-text: summarize
def configured_location(cfg, session, step) -> Location
    # session.locations[step] > cfg.processing.steps[step] > PRESETS[preset]。COLAB_STEPS 以外は常に local。colab.enabled は見ない
def resolve_location(cfg, session, step) -> Location
    # configured_location。ただし colab.enabled が false なら local
def external_scope(cfg, session) -> Literal["none", "text", "audio"]   # §13.1 の SEC-01
EXTERNAL_SCOPE_LABELS: dict[str, str]             # {"none": "送信なし", "text": "テキストのみ", "audio": "音声を含む"}
```

### 13.3 基盤の変更（ほかの担当が依存する）

```python
# pipeline/registry.py
STEP_IMPLS_COLAB: dict[Step, str] = {
    Step.transcribe: "voicevault.colab.steps:transcribe",
    Step.diarize: "voicevault.colab.steps:diarize",
    Step.summarize: "voicevault.colab.steps:summarize",
}
def get_step(step, location: str = "local") -> StepFn     # colab で STEP_IMPLS_COLAB にないステップは ValueError

# pipeline/context.py
StepContext.colab: Callable[[], ColabSession] | None = None
    # ランナーが colab のジョブにだけ設定する。呼ぶと（必要なら VM を借りて）ColabSession を返す。ColabUnavailable を投げうる

# db.py（Repository）
def add_audit(self, *, kind: str, destination: str, session_id: str | None = None,
              bytes: int | None = None, sha256: str | None = None, detail: str | None = None) -> None
def list_audit(self, *, session_id: str | None = None, limit: int = 100) -> list[dict]

# jobs/queue.py
# next_pending：waiting_colab も実行候補にする（pending と同じ扱い。attempts は見ない）
def mark_waiting_colab(repo, job_id: int, reason: str) -> None   # running -> waiting_colab。error=reason、attempts は増やさない
def set_job_location(repo, job_id: int, location: str) -> None

# colab/errors.py（新規）
class ColabError(RuntimeError)          # 日本語のメッセージ。ステップの失敗として扱う（MAX_ATTEMPTS まで再試行）
class ColabUnavailable(ColabError)      # 今は Colab を使えない（CLI がない・ログインが要る・GPU が空いていない・CU がない）→ waiting_colab／フォールバック
class ColabAuthRequired(ColabUnavailable)
class RemoteError(ColabError)           # VM 上で例外。remote_traceback: str 属性を持つ（本文は含まない）
```

`colab/` パッケージの各モジュール（`cli.py`・`session.py`・`steps.py`・`transport.py`・`parts.py`・`remote/vv_worker.py`）は、基盤が下記のシグネチャでスタブを作る。

### 13.4 Colab CLI ラッパーと VM（G1：`colab/cli.py`・`colab/session.py`）

```python
# colab/cli.py
@dataclass
class CliResult: returncode: int; stdout: str; stderr: str
class ColabCLI:
    def __init__(self, cfg: Config, paths: Paths) -> None   # 状態ファイルは paths.run / "colab-cli-sessions.json"
    def binary(self) -> str | None                          # 見つからなければ None
    def usage(self) -> dict      # {"balance": float | None, "rate": float | None, "active": int | None}
    def sessions(self) -> list[str]                        # サーバー上の稼働中セッション名
    def new(self, name: str, accelerator: str | None) -> None
    def upload(self, name: str, local: Path, remote: str) -> None
    def download(self, name: str, remote: str, local: Path) -> None
    def exec_code(self, name: str, code: str, *, timeout: float,
                  on_line: Callable[[str], None] | None = None) -> CliResult   # 出力を1行ずつ on_line に渡す
    def stop(self, name: str) -> None
    def purge_history(self, name: str) -> None
# 失敗は ColabError、割り当ての失敗（503・TooManyAssignments・CU 不足）と CLI 不在は ColabUnavailable、認証待ちは ColabAuthRequired

# colab/session.py
REMOTE_ROOT = "/content/vv"
class ColabSession:
    name: str; accelerator: str
    def __init__(self, cfg: Config, paths: Paths, *, cli: ColabCLI | None = None) -> None
    def open(self) -> ColabSession     # 孤児の停止 → 割り当て（accelerators × allocate_rounds）→ vv_worker.py を送る → ping。run/colab.json に VM 名を書く
    def close(self) -> None            # stop（失敗しても続ける）→ 履歴ファイルを消す → run/colab.json を消す。何度呼んでもよい
    def __enter__ / __exit__
    def upload(self, local: Path, remote_rel: str, *, session_id: str | None, kind: str) -> None
        # remote_rel は REMOTE_ROOT からの相対パス。audit_log に1行
    def download(self, remote_rel: str, local: Path) -> None   # 一時ファイル → os.replace
    def call(self, func: str, args: dict, *, progress: Callable[[float], None] | None = None,
             timeout: float | None = None) -> dict
    def memo(self) -> set[str]         # この VM で済ませた準備（"asr_ready"、f"parts:{sid}"、f"llm:{model}"、"hf_token" など）
class ColabPool:                       # ランナー1回分。VM は get() で初めて借りる
    def __init__(self, cfg: Config, paths: Paths, *, cli: ColabCLI | None = None) -> None
    def get(self) -> ColabSession      # ColabUnavailable を投げうる。一度失敗したら、この実行中は同じ例外を投げ続ける
    def close(self) -> None
    active: bool
def cleanup_orphans(cfg: Config, paths: Paths, *, cli: ColabCLI | None = None) -> list[str]
    # 接頭辞が一致する稼働中の VM と run/colab.json に残った VM を止める。止めた名前を返す
```

**リモート呼び出しの手順**（`ColabSession.call`）：

1. `{"func": func, "args": args}` を一時ファイルに書き、`io/<callid>.args.json` に upload（callid は 12 桁の16進）
2. 次のコードだけを exec する（コードに本文や秘密を入れない）：
   `import os, sys; sys.path.insert(0, os.environ.get("VV_COLAB_ROOT", "/content/vv")); import vv_worker; vv_worker.dispatch("<callid>")`
3. 出力の行：`VVPROGRESS <0〜1>` は progress へ、`VVLOG <短い英文>` はログ（DEBUG）へ。ほかの行は捨てる
4. `io/<callid>.result.json` を download：`{"ok": true, "result": {...}}` か `{"ok": false, "error": "<型>: <メッセージ>", "traceback": "..."}`。ファイルがなければ ColabError、`ok: false` なら RemoteError
5. 引数と結果のファイルは VM 上でも消す（`vv_worker` が結果を読まれた後の次の呼び出しで消してよい）

### 13.5 VM 上の処理と colab ステップ（G2：`colab/remote/vv_worker.py`・`colab/parts.py`・`colab/transport.py`・`colab/steps.py`）

`vv_worker.py` は VM の Python（3.13）で動く。**import 時は標準ライブラリだけ**（重い依存は関数の中で入れる）。パスは `ROOT = os.environ.get("VV_COLAB_ROOT", "/content/vv")` 基準の相対パスで受け取る。本文・秘密を print しない。引数に `"fake": true` があれば重い依存を使わず決まった結果を返す（テスト用）。

| func | 引数 | 結果 | 内容 |
|---|---|---|---|
| `ping` | — | `{"python", "gpu"}` | 動作確認 |
| `asr_transcribe` | `parts: [{"path", "offset_ms"}]`、`language`、`model`、`compute_type`、`beam_size`、`vad_filter`、`initial_prompt`、`out` | `{"segments": n, "engine", "model"}` | faster-whisper（CUDA 12 の子プロセス）。`out` に `asr.json` の segments と同じ形（元の時間軸、`words` 付き）を書く |
| `diarize` | `parts`、`pipeline`、`kwargs`（min/max/num_speakers）、`token_path`、`out` | `{"turns": n, "speakers": n}` | pyannote（子プロセス）。parts をつないで1本で処理。`out` に `[{"start_ms","end_ms","speaker"}]`（exclusive） |
| `llm_setup` | `model` | `{"model", "ollama"}` | Ollama を入れて `ollama serve` を起動し、モデルを pull（何度呼んでもよい） |
| `http_proxy` | `request`（パス）、`response`（パス）、`timeout` | `{"status"}` | `request` の `{"method","path","headers","body_b64"}` を `http://127.0.0.1:11434` に送り、`{"status","headers","body_b64"}` を `response` に書く |

```python
# colab/parts.py
def plan_parts(total_ms: int, speech_ranges_ms: list[tuple[int, int]], part_ms: int) -> list[tuple[int, int]]
    # [0, total_ms) を隙間なく区切る。境界は目標位置の手前の、いちばん長い無音の中央（なければ目標位置）
def ensure_parts(ctx: StepContext, session: ColabSession) -> list[dict]
    # work/audio16k.wav を parts に分けて FLAC にし（work/colab/part_NNNN.flac）、未送信なら <sid>/part_NNNN.flac に upload
    # [{"path": "<sid>/part_NNNN.flac", "offset_ms": ...}]。この VM で送り済みなら送らない（memo）

# colab/transport.py
class ColabTransport(httpx.BaseTransport):
    def __init__(self, session: ColabSession, *, session_id: str | None = None) -> None
    def handle_request(self, request: httpx.Request) -> httpx.Response
        # request を JSON ファイルにして upload（audit: kind="llm_request"）→ call("http_proxy") → 応答を download

# colab/steps.py：StepContext を受け取る3つのステップ。出力は local 版と同じファイル・DB
def transcribe(ctx) -> None    # timemap に発話がなければ VM を使わず空の asr.json。あれば parts → asr_transcribe
                               # → 幻聴フィルター（cfg.asr.hallucination_filter）→ asr.json（engine="faster-whisper@colab"）
def diarize(ctx) -> None       # HF トークンをファイルで送る（0600 の一時ファイル、送ったら消す。audit の kind="secret"、sha256 なし）
                               # → diarize → normalize_turns → diarization.json → upsert_speakers（local 版と同じ）
def summarize(ctx) -> None     # llm_setup → summarize_session(..., client=OllamaClient(run_cfg, transport=ColabTransport), location="colab")
```

`summarize/summarize.py` の `summarize_session` に `client: LLMClient | None = None`・`location: str = "local"`・`llm_overrides: dict | None = None`（`run_cfg.llm` の項目を上書き）をキーワード引数で足す（G2 が変更する）。

### 13.6 ランナー（G3：`jobs/runner.py`）

- 実行ごとに `ColabPool` を1つ作り、`finally` で閉じる
- ジョブを始める前に `resolve_location` で場所を決め、`set_job_location` で記録する。colab なら `ctx.colab = pool.get`、`registry.get_step(step, "colab")`
- **実行条件**（`run_condition`）は「local で動く transcribe・diarize・summarize」だけに適用する。colab のステップと軽いステップ（preprocess・assign・export）は電源などの条件を待たない
- `ColabUnavailable` が出たら：
  - そのセッションで Colab を待ち始めた時刻（`session.meta["colab_waiting_since"]`、なければ今）から `colab_fallback_hours` を過ぎていれば、そのジョブを local で実行する（通知とログを出す）
  - そうでなければ `mark_waiting_colab(job, 理由)`、そのセッションはこの実行では止める（ほかのセッションは続ける）。通知は1回の実行で1回
  - Colab での処理が成功したら `colab_waiting_since` を消す
- そのほかの `ColabError`（`RemoteError` を含む）は通常の失敗（`mark_failed`）
- 各ステップの後、colab で処理すべきジョブ（pending・再試行できる failed・waiting_colab で、場所が colab のもの）が残っていなければ `pool.close()`
- `RunReport` に `colab_used: bool` を足す

### 13.7 UI・CLI・doctor・文書（G4）

- Web：`PATCH locations` で colab を受け付ける（COLAB_STEPS のみ）。セッション画面に処理場所の選択（「既定（設定に従う）」「Mac」「Colab（音声を含む）」「Colab（要約のみ）」）と、ジョブごとの場所（Mac／Colab）を表示する。外部送信の表示は `external_scope`
- CLI：`voicevault colab status`（CLI・ログイン・残高・稼働中の VoiceVault の VM）、`colab enable [--preset colab|colab-text]`・`colab disable`、`colab cleanup`、`colab test`（VM を借りて ping・GPU 名・所要時間を表示して返す）、`audit [--session ID]`、`process ID --location local|colab`（そのセッションの locations を書き換えて処理）
- doctor：Colab の項目（有効なときだけ）：CLI、ログイン（`usage` が通るか）、残高、話者分離が colab なら HF トークン
- 文書：README に「Colab で処理する」、要件書の §7・CL の表・PROC の表を CLI 方式に合わせて直す

### 13.8 担当

| 担当 | ファイル |
|---|---|
| 基盤 | `config.py`・`data/config.default.yaml`・`jobs/locations.py`・`jobs/queue.py`・`pipeline/{registry,context}.py`・`db.py`・`colab/__init__.py`・`colab/errors.py`・`colab/` のスタブ・`tests/core`・`tests/jobs/test_locations.py` |
| G1 | `colab/cli.py`・`colab/session.py`・`tests/colab/fake_colab_cli.py`（`colab` の代わりに動く偽物）・`tests/colab/test_cli.py`・`tests/colab/test_session.py` |
| G2 | `colab/remote/vv_worker.py`・`colab/parts.py`・`colab/transport.py`・`colab/steps.py`・`summarize/summarize.py`（キーワード引数の追加のみ）・`tests/colab/test_worker.py`・`test_parts.py`・`test_transport.py`・`test_steps.py` |
| G3 | `jobs/runner.py`・`tests/jobs/test_runner_colab.py` |
| G4 | `web/`・`cli/`（`cli/colab.py` を新設）・`doctor.py`・`README.md`・`docs/requirements.md`・`tests/web`・`tests/jobs/test_cli_colab.py` |
| 結合 | `tests/integration/test_colab_e2e.py`（偽の CLI で、取り込み → colab で処理 → 完了、Colab 不在 → 待機 → フォールバックまで） |

### 13.9 実装メモ（Phase 1b 実装後の差分）

§13.2〜§13.7 に対して、実装で加えたこと・決めたこと。シグネチャの変更はすべてキーワード引数か属性の追加。

- **基盤**：`mark_skipped` は `waiting_colab` も受け付ける（話者分離が無効になったセッションの待機中ジョブを skipped にするため）。`RemoteError(message, *, remote_traceback="")`。`locations` の関数は `session=None`（設定だけで判定）と、文字列のステップ名も受け付ける。不正な値は未設定として扱う
- **G1（CLI・VM）**
  - `ColabCLI(..., *, history_dir=None)`、`stop()` は止めた VM がなければ False を返す
  - `ColabSession(..., *, worker_path=None, sleep=time.sleep, name=None)`、属性 `is_open`・`gpu`・`opened_at`。`call(..., session_id=None)` は引数ファイルを audit の kind `call_args` で記録する
  - `ColabPool(..., **session_kwargs)`、`active` はプロパティ、`used` フラグ
  - 補助：`remote_path()`・`default_worker_path()`・`colab_json_path()`。`run/colab.json` に `pid` も書く（別プロセスが使用中の VM は孤児として止めない）
  - CLI はプロセスグループごとに起動し、時間切れならグループごと止める。`rich` が長い行を折り返すので、エラーの判定は空白を詰めた文字列で行う
  - `upload` の前に、まだない VM 上のフォルダを小さな exec で作る（実際の CLI が親フォルダを作らない前提。実機で要確認）
- **G2（VM 上の処理・ステップ）**
  - `summarize_session(..., client=None, location="local", llm_overrides=None)`。発話がない場合は VM に何も送らないので `location="local"` のまま
  - `ensure_parts(ctx, session, *, progress=None)`（返す dict に `duration_ms` も入る）、`ColabTransport(session, *, session_id=None, fake=False, tmp_dir=None, default_timeout=None)`
  - 公開の補助：`parts.silences`・`parts.local_parts`、`steps.send_secret`・`steps.llm_overrides`・`steps.ColabOllamaClient`（`release()` の失敗でステップを失敗させない）
  - 区切りは「目標位置の手前、後半の範囲でいちばん長い無音の中央」。parts は `audio16k.wav` が変わらなければ作り直さず、VM ごとに1回だけ送る
  - リモートの時間切れは `httpx.ReadTimeout` にして、通常の LLM の時間切れメッセージを出す
  - VM 上のログは `/content/vv/logs/{apt,ollama_install,ollama}.log`
- **G3（ランナー）**
  - プールは最初に `ctx.colab()` が呼ばれたときに `_make_colab_pool(cfg, paths)` で作る。アイドルで閉じた後に colab のジョブが来たら新しいプールを作る。Colab を使えないと分かったら、その実行の間は VM を借りに行かない
  - フォールバックで local に回したジョブにも、重いステップなら実行条件を適用する（満たさなければ `waiting_colab` のまま「Mac で処理する予定です」）
  - `colab_waiting_since` は Colab での成功時のほか、セッションが done になったときにも消す
  - 実行条件を満たさないときは、そのセッションだけをこの実行で止める（ほかのセッションの軽いステップ・colab のステップは続ける）
- **G4（UI・CLI・doctor・文書）**：`session_summary_dict`・`session_dict` は `cfg` を任意で受け取る（なければ従来どおり `allow_external` だけで表示）。API のセッションに `external_scope`・`location_choice`、ジョブに `location`・`location_label` を足した
- **追加の変更（2026-11-28）**
  - Colab での要約モデルを GPU で選ぶ：`colab.accelerators` の既定を `[L4, T4]`、`colab.llm.model` を `qwen3:30b-a3b-instruct-2507-q4_K_M` にし、`colab.llm.models_by_accelerator`（既定 `{T4: qwen3:14b}`）と `ColabLlmConfig.model_for(accelerator)` を足した。`colab enable --preset local`（Colab は録音ごとに指定したときだけ使う）
  - **`resolve_location` の規則を変えた**：録音ごとの明示的な選択（`session.locations[step] == "colab"`）は、`colab.enabled` が false でも Colab で処理する（その録音で Colab を選ぶこと自体を同意とみなす）。`colab.enabled` が効くのは既定値（`processing.steps` と `processing.preset`）だけ。明示的な `local` は常に優先
  - Web の「処理の操作」（再処理・話者分離を実行・再要約）に処理場所（現在の設定／Mac／Colab）の選択を付けた。Colab を選ぶと送る内容を示して確認する。API：`ReprocessBody`・`SummarizeBody` に `location`、diarize に任意の `DiarizeBody`。値が不正なら 422

## 14. 処理の停止

実行中・処理待ちの処理を、ユーザーが止められるようにする（ローカルの要約は Mac を 15 分ほど占有し、Colab は使った分だけ CU を消費するため）。

**状態**

- `JobState.cancelled`（「停止」）：ユーザーが止めたジョブ。`error` は「停止しました（再処理でやり直せます）」、attempts はそのまま。`next_pending` は選ばず、同じセッションの後のステップも止まる。`reset_stale_running` も触らない
- `SessionStatus.stopped`（「停止」）。`compute_session_status` の順序：running のジョブ → そのステップの状態／全部 done・skipped → done／**cancelled があり、ランナーが拾う仕事（前のステップが全部 done・skipped の pending・waiting_colab・再試行できる failed）がない → stopped**／failed／colab_waiting／…。stopped は failed（再試行の上限に達したもの）と colab_waiting より優先する（止めたことが最新の判断で、再登録するまで何も起きないため。失敗の内容はジョブに残る）
- `enqueue_session` は選んだ行を状態によらず pending に戻す。`only` なしのときは、選んだステップより前の cancelled も戻す（再要約などが止めたステップの後ろで詰まらないように）。`only` のとき（話者名の変更）は戻さない
- `mark_running` は pending・failed・waiting_colab の行だけを running にし、変えたかどうかを返す（拾ってから始めるまでの間に止められたジョブは実行しない）
- `mark_cancelled(repo, job_id, reason)`、`cancel_session_jobs(repo, sid, reason, *, include_running=True) -> int`（pending・waiting_colab・再試行できる failed・running → cancelled。上限に達した failed はそのまま）、`cancel_running_jobs(repo)`（殺されたランナーが残した running 行）。running を変えるのはランナーのロックを持っているときだけ
- DB のスキーマは変えない（state・status に CHECK 制約はない）

**ランナー**（`jobs/runner.py`）

- `run_pending` はロックを取っている間 `run/runner.json`（`{"pid","started_at","session_id","job_id","step","location"}`）を書く。ジョブを始めるとき（`mark_running` の後）に更新し、終わったら session 以下を null に戻し、終了時に消す
- メインスレッドのときだけ、`run_pending` の間 SIGTERM のハンドラーを入れる（終わったら元に戻す）。ハンドラーは `RunnerStopped(BaseException)` を1回だけ投げる（ステップの `except Exception` に飲まれない）。VM を返す処理（アイドル時の `close`、`mark_unavailable`、最後の `finally`）の間は投げずに記録だけし、終わってから投げる
- `RunnerStopped` を受けたら：実行中のジョブを cancelled にし（ほかのセッションのジョブは触らない）、「処理を停止しました」と通知し、ループを抜ける。`finally` で Colab のプールを閉じ、ロックを放す。`RunReport.stopped = True`
- 割り込まれる処理：`subprocess.run`（whisper-cli など）は例外で子を kill して待つ。preprocess の ffmpeg（Popen）も kill するようにした。Ollama への httpx は `with httpx.Client()` を抜けるときに接続を閉じ、Ollama は生成をやめる。Colab CLI（`ColabCLI._run`・`_exec`）は BaseException で自分のプロセスグループごと SIGKILL する
- 長い C の呼び出し（pyannote・ctranslate2 の1回の推論など）の最中は、Python のハンドラーが戻るまで動かない。`request_stop` の待ち時間を過ぎたら SIGKILL になる

**`jobs/control.py`**

```python
@dataclass
class StopResult: stopped_runner: bool; cancelled_jobs: int; colab_stopped: list[str]; message: str; killed: bool
def live_runner(paths) -> dict | None     # runner.json。ロックが取られていて pid が生きているときだけ信用する
def request_stop(cfg, *, session_id=None, timeout=15.0) -> StopResult   # session_id がなければ LookupError
```

1. ランナーがこのセッションを処理中（runner.json の session_id が一致するか、このセッションに running の行がある）、または `session_id=None` なら：SIGTERM → ロックが放されるまで `timeout` 秒待つ → だめならランナーのプロセスグループに SIGKILL（ランナーがグループのリーダーで、自分のグループでないときだけ。それ以外は pid だけ）→ さらに 5 秒待つ
2. ランナーが別のセッションを処理中なら、ランナーには触らず、このセッションの running 以外の仕事を DB で cancelled にする（ランナーはジョブごとに状態を読み直し、`mark_running` が拒む）。その直後にランナーがこのセッションを始めていたら 1 に進む
3. ロックを（非ブロッキングで）取れたら：`session_id` があれば `cancel_session_jobs`（殺されたランナーの running 行も含む）、なければ `cancel_running_jobs`。`run/colab.json` があれば `cleanup_orphans` で VM を止める（失敗はメッセージに出す）
4. 何もなければ「停止する処理はありません。」

`spawn_background_runner` は `start_new_session=True` で起動するので、バックグラウンドのランナーは自分のセッション・プロセスグループのリーダーになる。SIGKILL をグループに送っても、Web UI・録音サービス・CLI には届かない。Colab CLI の子は別のセッションなので届かないが、VM は手順 3 で止まる。

**UI・CLI**

- `POST /api/sessions/{id}/stop`（ほかの変更系と同じヘッダー・Origin の確認。同期ハンドラーなのでワーカースレッドで動く）→ `StopResult` と、更新後の `status`・`status_label`・`active`・`stoppable`・`jobs`
- `GET /api/sessions/{id}/jobs` に `stoppable`（running・pending・waiting_colab がある）。セッション画面の「処理の操作」に「停止」ボタン（`btn-danger`、`stoppable` のときだけ表示）。確認してから止め、ジョブ一覧と状態を更新する。バッジは `st-stopped`・`js-cancelled`
- 止めた後の「再処理」：running の行は残らないので `require_idle` に引っかからない
- CLI：`voicevault stop [ID] [--timeout 15]`（ID なしはランナーが今している処理だけ。ほかの処理待ちは取り消さない）。`run-once` は止められたら「処理を停止しました」と表示する。`jobs`・`session list` は「停止」と表示する
- 止めた後、ほかのセッションの処理待ちのためにランナーを起動し直すことはしない（次の launchd の実行や、次の登録で進む）

## 15. Colab の使用量の記録と表示（2026-11-28）

Colab は借りている時間に応じてコンピュートユニット（CU）を消費する。いつ・どの GPU を・どれだけ使い、どの録音の処理にいくら使ったかを記録して、Web UI で見られるようにする。

**DB（`db.py`、マイグレーション v2。`MIGRATIONS` に追加するだけで v1 は変えない）**

```sql
CREATE TABLE colab_vm (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, accelerator TEXT NOT NULL, gpu TEXT,
  opened_at TEXT NOT NULL, closed_at TEXT, rate REAL, balance_open REAL, balance_close REAL,
  status TEXT NOT NULL DEFAULT 'open');            -- open | closed | stop_failed | orphan_stopped
CREATE TABLE colab_call (id INTEGER PRIMARY KEY, vm_name TEXT NOT NULL, session_id TEXT, func TEXT NOT NULL,
  started_at TEXT NOT NULL, seconds REAL NOT NULL, ok INTEGER NOT NULL);
CREATE INDEX idx_colab_call_session ON colab_call(session_id);
CREATE INDEX idx_colab_call_vm ON colab_call(vm_name);
CREATE TABLE colab_balance (id INTEGER PRIMARY KEY, at TEXT NOT NULL, balance REAL, rate REAL, active INTEGER,
  source TEXT NOT NULL);                            -- vm_open | vm_close | ui | cli
```

sessions への外部キーは付けない（録音を消しても使用量の履歴は残す。UI では「削除された録音」と表示）。

Repository：`add_colab_vm(name, accelerator, opened_at)`・`update_colab_vm(name, **fields)`・`list_colab_vms(*, since=None, limit=500) -> list[dict]`（新しい順）・`add_colab_call(...)`・`list_colab_calls(*, vm_names=None, session_id=None) -> list[dict]`・`add_colab_balance(*, balance, rate, active, source)`・`list_colab_balance(*, since=None, limit=1000) -> list[dict]`。

**記録（`colab/session.py`）**

- `_allocate` で `cli.new` が成功した直後：`colab_vm` に行を作る（opened_at はその時刻）。続けて `colab usage` を1回呼び（時間制限 30 秒・失敗は警告だけ）、`colab_balance`（source=vm_open）に残し、その `rate`（借りた VM の実際の消費レート）と `balance` を `colab_vm.rate`・`balance_open` に入れる
- `close()`：`stop` の後に closed_at と status（closed／stop_failed）を書く。stop できたら `colab usage` をもう1回呼んで `balance_close`（source=vm_close）。どちらも例外を外に出さない（停止の途中でも VM を返す処理を妨げない）
- `call()`：成功・失敗にかかわらず `colab_call`（vm_name・session_id・func・開始時刻・秒数・ok）を1行書く（LLM の http_proxy も含む）
- `cleanup_orphans` が止めた VM：`colab_vm` に行があれば closed_at=今・status=orphan_stopped
- 記録の失敗（DB のロックなど）で処理を失敗させない

**計算（`colab/usage.py`、新規）**

- VM の時間 = (closed_at または今) − opened_at
- レート = `colab_vm.rate`（実測、0 より大きいとき）→ なければ `colab.cu_rates[GPU 名]` → なければ不明
- 推定 CU = 時間 × レート。実測 CU = balance_open − balance_close（両方あり 0 以上のとき。Colab 側の反映が遅れることがあるので参考値）
- 録音ごとの CU = VM の推定 CU × (その録音の call 秒数 ÷ VM の call 秒数の合計)。VM の起動・セットアップの時間も、この比率で配る
- `colab.yen_per_cu` が設定されていれば円の目安も出す

```python
def record_usage(cfg, paths, *, source, cli=None, repo=None, timeout=30.0) -> dict | None  # usage を呼んで残す。失敗は None
def vm_rows(repo, cfg, *, since=None, now=None) -> list[dict]
def usage_summary(repo, cfg, *, days=30, now=None) -> dict   # Web UI・CLI 用
def session_usage(repo, cfg, session_id) -> dict | None       # セッション画面用（Colab を使っていなければ None）
```

**設定（`ColabConfig`）**：`cu_rates: dict[str, float] = {T4: 1.19, L4: 1.71, A100: 5.40}`（GPU 名は大文字小文字を区別しない。実測のレートがないときの目安）、`yen_per_cu: float | None = None`。

**UI・CLI**

- `/colab`「Colab の使用量」ページ（ナビの「Colab」）：残高（`POST /api/colab/usage/refresh` で `colab usage` を呼ぶ。ページを開いたときに1回）、今月・過去 30 日の推定 CU、実行中の VM、日ごとの使用量のグラフ（GPU 別）、VM の履歴、録音ごとの使用量
- `GET /api/colab/usage?days=30` → `usage_summary`
- セッション画面の「処理」に、その録音に使った Colab の GPU・時間・推定 CU
- `voicevault colab usage [--days 30]`：残高と履歴の表

**実装メモ（U、2026-11-28）**

- `colab_vm.opened_at` は、成功した `new` を**始めた**時刻にした（`new` の途中から課金されうるため。少し多めの推定になる）
- `colab_vm.status` に `lost` を足した：`cleanup_orphans` の後、サーバーにもなく使用中でもない `open` の行（ランナーが殺された後に Colab 側で VM が消えた場合など）は、最後の call の終わり（なければ opened_at）を closed_at にして `lost` にする。そうしないと「今」までの時間で推定が増え続けるため。UI では「終了（時刻は推定）」
- `ColabCLI.usage(*, timeout=None)` にキーワード引数を足した（close 時は 10 秒、VM を借りた直後は 30 秒と `command_timeout_seconds` の小さいほう、UI・CLI は 30 秒）
- `ColabTransport` の `http_proxy` の `call` に `session_id` を渡すようにした（LLM の時間をその録音に配るため）
- 記録の補助は `colab/usage.py` の `note_vm_open`・`note_vm_gpu`・`note_vm_close`・`note_call`・`note_orphans`（すべて例外を外に出さない。`RunnerStopped` などの `BaseException` は通す）。`fetch_usage` は `record_usage` の例外を出す版（UI・CLI がエラーの種類を表示するため）
- Repository に `get_colab_vm(name)` と、`list_colab_vms(..., status=None)` を足した。`list_colab_vms(since=)` は「since 以降に使われていた VM」（未終了・since 以降に終了・since 以降に開始）。`ping` で分かった GPU 名を `colab_vm.gpu` に入れる
- `ColabConfig.cu_rate_for(accelerator)`（大文字小文字を区別しない）
- 期間の集計（今月・過去 N 日・日ごとのグラフ）は、VM の推定 CU を時間の重なりで按分する（日をまたぐ VM は両方の日に分かれる）。グラフは GPU 別の積み上げ縦棒（L4・T4・A100・その他の固定色）をサーバー側で SVG にし、ツールチップは `colab.js`、同じ値を「表で見る」の表にも出す
- 「残りの目安」は残高 ÷ レート（L4・T4）。レートは同じ GPU の VM の最新の実測値、なければ `cu_rates`
- `POST /api/colab/usage/refresh` は CLI のエラーも 200（`ok: false`・`error.kind` が `missing`／`auth`／`error`）で返し、画面に表示する
- セッション画面の使用量は「処理状況」カードの下に1行で出す（`pages.colab_usage_of`、失敗しても画面は出す）

## 16. 要約テンプレートの作成・編集（2026-11-28）

Web UI でテンプレートを作成・編集・保存・削除できるようにする。保存先は `summary.templates_dir`（既定 `~/.config/voicevault/templates`）。同梱のテンプレートのファイルは書き換えない。

**名前と種類**

- 名前：`^[a-z0-9][a-z0-9_-]{0,49}$`（ファイル名 `<名前>.md`。macOS は大文字小文字を区別しないので小文字だけ）。作成後は名前を変えない（変えたいときは複製して元を削除）
- 種類：`builtin`（同梱だけ）・`user`（ユーザーだけ）・`override`（同梱と同じ名前のユーザーのテンプレート。同梱より優先）
- 同梱を編集して保存すると `override` になる。`override` の削除は「同梱に戻す」
- 既定のテンプレート（`summary.default_template`）は削除できない

**`summarize/templates.py` に追加**

```python
NAME_RE; MAX_SECTION_CHARS = 20000
def validate_name(name: str) -> str                      # TemplateError
def user_templates_dir(cfg) -> Path
def template_kind(cfg, name) -> Literal["builtin", "user", "override"]   # TemplateNotFoundError
def builtin_template(name) -> Template | None
def serialize_template(tpl: Template) -> str             # parse_template で同じ内容に戻る
def template_warnings(tpl: Template) -> list[str]         # single・map に {transcript}、reduce に {notes} がない など
def save_user_template(cfg, tpl, *, create: bool) -> Path  # create=True で同じ名前があれば TemplateError
def delete_user_template(cfg, name) -> Path               # ユーザーのファイルを消す。同梱だけなら TemplateError
```

- 保存は `parse_template(serialize_template(tpl))` で検証してから原子的に書く。そのテンプレートを定義しているユーザーのファイルがすでにあれば、そのファイルに書く
- 要約のとき、録音に記録されたテンプレートが消えていたら既定のテンプレートで要約する（ログに警告）。明示した `--template` が見つからないときはこれまでどおりエラー

**Web**（`web/template_editor.py`、新規）

- ページ：`/templates`（一覧。種類・既定・説明。新規作成・編集・複製・削除／同梱に戻す・既定にする）、`/templates/new?from=<名前>`、`/templates/{name}/edit`
- API：`GET /api/templates`（`api.py` から移す。`kind`・`is_default` を追加）、`GET /api/templates/{name}`、`POST /api/templates`（作成。同じ名前があれば 409）、`PUT /api/templates/{name}`（保存）、`DELETE /api/templates/{name}`、`POST /api/templates/{name}/default`（`set_config_value("summary.default_template", ...)` で設定ファイルを更新し、`app.state.cfg` にも反映）。保存の応答に `warnings`
- 編集画面：タイトル・説明・system・structure・single・map・reduce の入力欄、プレースホルダーの説明、警告の表示、未保存のまま離れるときの確認

**担当（2026-11-28）**

| 担当 | 範囲 | モデル・エフォート |
|---|---|---|
| U（使用量） | `db.py` のマイグレーション v2 と colab_* のメソッド、`colab/usage.py`、`colab/session.py` の記録、`ColabConfig.cu_rates`・`yen_per_cu` と既定の設定ファイル、`web/colab_usage.py`・`colab_usage.html`・`static/colab.js`・`static/colab.css`、`pages.py`・`session.html` の使用量の表示、`cli/colab.py` の `usage`、テスト | Opus・high |
| T（テンプレート） | `summarize/templates.py` の追加、`summarize.py` の既定へのフォールバック、`web/template_editor.py`・`templates_list.html`・`template_edit.html`・`static/templates.js`・`static/templates.css`、`api.py` から `/api/templates` を移す、テスト | Sonnet・high |
| 基盤（先に済ませた） | `base.html` のナビと `{% block head %}`、`style.css` のナビ、`app.py` で2つのルーターを登録（中身は空） | — |

**実装メモ（T、2026-11-28）**

- 契約との違い・追加：`TemplateConflictError`（`TemplateError` の子。同名・別内容のファイルとの衝突、409 に対応）、`normalize_template`（前後の空白の除去と検証）、`template_kinds(cfg)`（全テンプレートの種類）、`MAX_TITLE_CHARS`（100）・`MAX_DESCRIPTION_CHARS`（300）、`KNOWN_PLACEHOLDERS`
- 先頭の `---` の値のクォート：`parse_template` は「前後が同じ引用符なら1組だけ外す」ようにした（以前は前後の引用符をすべて削っていた）。値の先頭か末尾が引用符のときだけ、`serialize_template` が `"…"` で囲む。タイトル・説明は1行だけ
- 本文に `=== 英字 ===` の形の行（セクションの区切りと同じ形）があると保存を拒否する（400）。`<名前>.md` が別の名前を定義している、または読めないファイルのときも上書きしない（409）
- 保存の応答は `{ok, template, warnings}`（作成は 201）。`GET /api/templates/{name}` は上書きのとき `builtin`（同梱の内容）も返す。削除の拒否は、既定のテンプレート 409、同梱だけ 400
- 既定の設定は `set_config_value` のあと、実行中の `app.state.cfg.summary.default_template` を直接書き換える（同じ Config オブジェクトを共有している箇所にも反映される）
- 録音の画面の「テンプレートを編集」リンクは、`session.html` を担当外としたため未追加（親が追加する）

## 17. 録音への質問（2026-12-05）

録音ページから、その録音の要約と文字起こしをもとに AI に質問できるようにする。質問ごとに処理場所（Mac／Colab）を選ぶ。対象は1つの録音だけ（複数の録音をまたぐ検索はしない）。

**流れ**

1. Web（または CLI）が質問を `qa_messages` に `pending` で登録し、ランナーを起動する（`spawn_background_runner`。すでに動いていれば、そのランナーが拾う）
2. ランナーは、パイプラインのジョブより先に、待っている質問に古い順に答える。実行条件（JOB-03：電源など）は質問には適用しない
3. Mac：`make_client(cfg)` のローカルの LLM（`llm.*`）。`keep_alive` は `qa.keep_alive`（続けての質問でモデルを読み直さないため）
4. Colab：ランナーの VM（`run.colab.get()`）を使う。`llm_setup` は要約と同じく VM ごとに1回（`session.memo()` の `llm:<model>`）。`ColabTransport` + `ColabOllamaClient`、モデルは `colab.llm.model_for(accelerator)`、`num_ctx` は `colab.llm.num_ctx`。送信は `audit_log`（`llm_request`）に記録される
5. Colab で答えたあと、ほかの Colab の処理がなくても VM をすぐには返さない。`qa.colab_idle_minutes`（既定 10）のあいだ次の質問を待つ（2 秒ごとに DB を確認）。待っている間に、新しい質問が来たら答えてタイマーを戻す。返却の依頼（`run/qa_release` ファイル）・停止（SIGTERM）・時間切れで VM を返して終わる。新しいパイプラインのジョブが来たら通常のループに戻る（VM はそのまま使う）。0 なら待たない
6. 待っている間、`run/runner.json` に `qa_vm: {"accelerator": ..., "idle_until": ISO 時刻}` を書く

**プロンプト**（`qa/prompt.py`、純粋関数）

- system：録音の内容について答えるアシスタント。与えた要約と文字起こしだけを根拠に日本語で簡潔に答える。根拠の発言の時刻を `[HH:MM:SS]` で示す。資料から分からないことは推測せず「この録音からは分かりません」と答える
- user：録音の情報（タイトル・日時・長さ・話者）→ `--- 要約 ---`（最新版。`qa.summary_max_chars` を超えたら行の境目で切る。要約がなければ省く）→ `--- 文字起こし ---` → `--- これまでのやり取り ---`（同じ録音の直近 `qa.history_turns` 組の完了した質問と答え。答えは 1 組 1000 文字まで）→ `--- 質問 ---`
- 文字起こしは `format_transcript(segments, speakers)`（要約と同じ `[HH:MM:SS] 名前: 本文` の行）
- 予算：要約と同じく `int(num_ctx * 0.8) - OUTPUT_RESERVE` トークン（1 文字 = 1 トークンで見積もる）。優先順は 質問 > 文字起こし（最低 `MIN_TRANSCRIPT_CHARS` = 2000 文字は残す）> 要約 > これまでのやり取り。入りきらないものから削る
- 文字起こし全体が入るなら全体（`context_mode = "full"`）。入らなければ抜粋（`"excerpt"`）：連続する行を約 800 文字の窓にまとめ、質問（と直前の質問）の文字 bigram と英数字の単語で BM25 の点数を付け、点数の高い窓から予算いっぱいまで選び、時刻順に並べて間を `…` でつなぐ。どの窓も点数が 0 なら、全体から等間隔に選ぶ。文字起こしがなく要約だけなら `"summary_only"`
- 応答は `guarded_chat`（出力上限の再試行つき）を通す。質問・答え・プロンプトの本文はログに出さない（件数・文字数・モードだけ）

**設定**（`config.py` に `QaConfig`、キー `qa`）

```yaml
qa:
  keep_alive: 5m            # Mac で答えたあと、モデルをメモリに残しておく時間
  colab_idle_minutes: 10    # Colab で答えたあと、次の質問を待って VM を借りたままにする時間（0 ならすぐ返す）
  max_question_chars: 2000
  history_turns: 3
  summary_max_chars: 4000
```

**DB**（マイグレーションを1つ追加）

```sql
CREATE TABLE qa_messages (
  id INTEGER PRIMARY KEY,
  session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  question TEXT NOT NULL, answer TEXT,
  state TEXT NOT NULL,          -- pending | running | done | failed | cancelled
  location TEXT NOT NULL,       -- local | colab
  model TEXT, error TEXT,
  context_mode TEXT,            -- full | excerpt | summary_only
  created_at TEXT NOT NULL, answered_at TEXT
);
CREATE INDEX idx_qa_session ON qa_messages(session_id, id);
CREATE INDEX idx_qa_state ON qa_messages(state, id);
```

- `models.py`：`QaState`（StrEnum）、`QA_STATE_LABELS`（順番待ち・回答中・完了・失敗・中止）、`QaMessage`（dataclass）
- `Repository`：`add_question(sid, question, location) -> QaMessage`、`get_question(qid)`、`list_questions(sid)`（古い順）、`next_pending_question()`、`update_question(qid, **fields)`、`delete_questions(sid) -> int`（`running` 以外を消す）、`reset_running_questions() -> int`（ランナー起動時に `running` を `pending` に戻す）

**サービス**（`qa/service.py`）

```python
def default_location(cfg, session) -> Literal["local", "colab"]   # resolve_location(cfg, session, Step.summarize)
def ask(cfg, repo, sid, question, location) -> QaMessage           # 検証して pending で登録。ValueError（日本語）
def answer_pending(cfg, repo, qid, client, *, location, model) -> QaMessage   # プロンプト→guarded_chat→保存
def message_dict(m: QaMessage) -> dict                              # API・ページ共通
def vm_status(paths) -> dict    # {"open": bool, "accelerator": str | None, "idle_until": str | None}
def request_release(paths) -> None
```

- `ask` の検証：質問が空・長すぎる（`qa.max_question_chars`）→ エラー。`location` は `local`・`colab` のどちらか。文字起こしの区間も要約もない録音はエラー「まだ文字起こしがありません。処理が終わってから質問してください。」。録音が見つからなければ `LookupError`
- 失敗の扱い：LLM・Colab のエラーは質問を `failed` にして短い日本語の `error` を残す（ジョブのような再試行はしない）。`ColabUnavailable` は「Colab の VM を借りられませんでした。Mac で質問するか、時間をおいてもう一度お試しください。」。停止（SIGTERM）された回答中の質問は `cancelled`

**API**（`web/qa_api.py`、新規ルーター。書き込みは既存どおり `X-VoiceVault: 1` が必要）

- `GET /api/sessions/{sid}/qa` → `{"messages": [message_dict...], "vm": vm_status, "runner": {"running": bool, "session_id": str|None, "step": str|None}, "default_location": "local"|"colab"}`
- `POST /api/sessions/{sid}/qa`（JSON `{"question", "location"}`）→ `{"message": message_dict}`、ランナーを起動。検証エラーは 400、録音がなければ 404
- `DELETE /api/sessions/{sid}/qa` → `{"deleted": n}`
- `POST /api/qa/release` → `{"ok": true}`（VM の返却を依頼）
- `message_dict`：`id, question, answer, state, state_label, location, location_label（Mac／Colab）, model, error, context_mode, created_at, answered_at`

**ページ**：`pages.py` の録音ページの context に `qa_messages`（`message_dict` のリスト）・`qa_default_location`・`qa_colab_idle_minutes` を足す。表示は `session.html` の「AI に質問」カードと `static/qa.js`（新規）

- 質問の一覧（質問・答え・処理場所・モデル・状態）。答えはテキストとして表示し（モデルの出力を HTML として挿入しない）、`[HH:MM:SS]` はその位置から再生するボタンにする
- 抜粋で答えたときは「文字起こしが長いため、質問に関係しそうな部分だけを参照しました。」と添える
- 入力欄（Cmd/Ctrl+Enter で送信）・処理場所（Mac／Colab。Colab は `colab_enabled` のときだけ。初期値は `qa_default_location`）・送信ボタン・「履歴を消す」
- Colab の注意書き：要約と文字起こしのテキストを Google Colab の VM に送ること、最初の質問は VM の準備に数分かかること、最後の回答から N 分で VM を自動で返すこと。録音の要約の処理場所が Mac なのに Colab を選んだときは、送信前に確認する
- VM を借りている間は「Colab の VM を使用中（HH:MM ごろ自動で返却）」と「今すぐ返却」ボタン
- 回答待ち・回答中・VM を借りている間は 2 秒ごとに `GET` で更新する。ランナーがほかの録音を処理中なら「ほかの処理が終わってから回答します」

**CLI**：`voicevault ask SID "質問" [--location local|colab]`。登録してランナーを起動し、答えが出るまで DB を見て待ち、答えを表示する（`failed` ならエラーを stderr に出して終了コード 1）

**担当（2026-12-05）**

| 担当 | 範囲 | モデル・エフォート |
|---|---|---|
| Q1（サーバー側） | `db.py`・`models.py`・`config.py`（と既定の設定ファイル）、`qa/`（新規）、`jobs/runner.py` の質問と VM の待機、`colab/steps.py` の `llm_setup` の共通化、`web/qa_api.py`（新規）と `app.py` での登録、`pages.py` の context、`cli/` の `ask`、テスト | Opus・high |
| Q2（画面側） | `session.html` のカード、`static/qa.js`（新規）、`style.css`、README、画面のテスト | Sonnet・high |

**実装メモ（Q1、2026-12-05）**

- 追加した公開 API：`Repository.claim_question(qid) -> bool`（pending → running。拾ってから始めるまでに消された質問は答えない）・`cancel_running_questions(sid=None, *, error=None) -> int`。`qa/service.py` に `local_client(cfg)`（`llm.*` を `keep_alive = qa.keep_alive` にしたクライアントとモデル名）・`has_material`・`runner_status(paths)`（API の `runner`）・`mark_failed`・`mark_cancelled`・`release_path`。`answer_pending(..., num_ctx=None)`（Colab では `colab.llm.num_ctx` を渡す）。`answer_pending` は `ColabUnavailable` だけは外に出す（ランナーが §17 のメッセージで失敗にし、その実行では Colab を使わない）
- `colab/steps.py`：`overrides_for(cfg, model)`・`setup_llm(cfg, session, *, session_id, progress=None) -> model`（VM ごとに1回の `llm_setup`）・`prepare_llm(cfg, session, *, session_id, tmp_dir=None, progress=None, llm_settings=None) -> ColabLlm`（`client`・`transport`・`model`・`overrides`・`run_cfg`・`forget()`）。要約のステップもこれを使う（動作は同じ）。質問では `llm_settings={"keep_alive": qa.keep_alive}`
- ランナー：質問を答えている間、`runner.json` の `session_id` はその録音・`step` は `"qa"`・`job_id` は null。そのため、録音のページの「停止」で回答中の質問も止まる（`cancelled`）。`request_stop` はロックを取ったあと、殺されたランナーが残した running の質問も `cancelled` にする（`MSG_STOPPED`＝「回答を中止しました。」）
- VM の待機のタイマーは「最後に Colab で答えた時刻から `qa.colab_idle_minutes`」。その間はほかの Colab の処理がなくても、Mac のステップの間も VM を返さない（パイプラインのジョブではタイマーは戻らない）。何もなくなったら残りの時間だけ待つ。`run/qa_release` は待機を始めるときに古いものを消し、待機の終わりにも消す。待機中に来た質問を答えている間も `qa_vm` は残す（その質問の後、新しい `idle_until` に書き換える）。パイプラインのジョブに戻るとき・待機の終わりに `qa_vm` を消す。Colab で待っている質問（pending・location=colab）があれば「Colab の処理が残っている」とみなして VM を返さない
- ランナーが終わる直前に登録された質問（その質問のために起動したランナーはロックを取れずに終わる）は、ロックを放したあとに確認して、もう一度ロックを取って答える（最大 20 回）。`RunReport.questions`（この実行で扱った質問の数）を足した
- `qa.colab_idle_minutes` は小数も受け付ける（ページの context `qa_colab_idle_minutes` は整数なら int）。`POST /api/sessions/{sid}/qa` の `location` は省略でき、省略時は `default_location`。本文の質問は 100,000 文字を超えると 422（`qa.max_question_chars` 超えは 400）
- プロンプト：ひらがなだけの bigram は検索語にしない（助詞・語尾）。数字だけの語と英数字 2 文字以上の語は使う。抜粋で隣り合う窓は `…` を挟まずにつなぐ。窓をまるごと入れたあとに余りがあれば、次に点数の高い窓の先頭の行だけを入れる（そのため最低 2000 文字の文字起こしは行の境目で少し下回ることがある）。「直前の質問」は、これまでのやり取りのうち最新の完了した質問。要約を削るときは末尾に「…（以下省略）」。`num_ctx` が小さすぎて資料を入れられないときは失敗（「llm.num_ctx（N）が小さすぎて…」）
- CLI `ask`：待っている間、15 秒ごとに「まだ pending で、ランナーが動いていない」ならランナーを起動し直す。Ctrl+C で待つのをやめる（終了コード 130、質問は残る）
- テスト：`tests/qa/`（プロンプト・サービス・リポジトリとマイグレーション・CLI）、`tests/jobs/test_runner_qa.py`、`tests/colab/test_qa_colab.py`、`tests/web/test_qa_api.py`。マイグレーション v3 を足したため、`tests/colab/test_usage.py` の `SCHEMA_VERSION == 2` を `>= 2` にした
- （親、2026-12-05）`GET /api/sessions/{sid}/qa` は、待っている質問があるのにランナーが動いていなければランナーを起動する（10 秒に 1 回まで）。終了しかけのランナーと新しい質問がすれ違って、質問が順番待ちのまま残るのを防ぐ

## 18. 話者名の変更を要約に反映（2026-12-12）

要約は LLM が書いた Markdown で、`summaries.markdown` に保存される。LLM に渡す文字起こしの話者名は `summarize.speaker_names(segments, speakers)`（名前のない話者は、ラベルの並び順に「話者1」「話者2」…）。これまでは話者の名前を変えても、保存済みの要約には古い名前が残っていた。名前を保存したら、すぐに要約にも新しい名前が出るようにする。

**方針**：保存した要約の本文は書き換えない。表示・コピー・書き出し・AI への質問のたびに、要約を作ったときの名前を今の名前に置き換える。

**保存するもの**（マイグレーション v4）

```sql
ALTER TABLE summaries ADD COLUMN speaker_names TEXT;   -- JSON（ラベル → 名前）。以前の要約は NULL
```

- `Summary.speaker_names: dict[str, str] | None`、`Repository.add_summary(..., speaker_names=None)`
- `summarize_session`（Colab の要約のステップもこれを使う）は、LLM に渡した文字起こしで使った名前（その時点の `speaker_names(segments, speakers)`）を要約と一緒に保存する。文字起こしが空で LLM を呼ばない要約（「発話が検出されませんでした。」）も同じ

**置き換え**（`summarize/names.py`、新規）

```python
def apply_speaker_names(text, used, current) -> str     # used・current はラベル → 名前
def used_names_for(summary, labels) -> dict[str, str]   # 保存した名前。NULL なら「話者N」を推定
def current_speaker_names(repo, sid) -> dict[str, str]  # 今の名前（summarize.speaker_names と同じ番号）
def summary_text(repo, summary) -> str                  # 今の名前にした要約。画面・API・書き出し・質問はこれを使う
```

- 両方にあるラベルで、名前が空でなく、変わったものだけを置き換える。同じ古い名前を複数のラベルが使っていたら（どれのことか分からないので）置き換えない
- 一度にまとめて置き換える（古い名前の長いものから試す正規表現1つ）。そのため入れ替え（話者1 ↔ 話者2）や連鎖（話者1 → 話者2、話者2 → 田中）も正しくなる
- 境界：古い名前が数字で終わるなら直後に数字が続く所は置き換えない（「話者1」は「話者10」の中で一致しない）。数字で始まるなら直前が数字の所は置き換えない。英数字・`_` で始まる・終わるなら前後に `[A-Za-z0-9_]` が続く所は置き換えない（`Ken` は `Kenji` の中で一致しない）
- 注意：日本語の名前には単語の区切りがないので、文中のすべての出現を置き換える。自分で付けた名前を変えたとき（「田中」→「田中先生」）は、要約の中の話者とは関係のない「田中」も変わる
- 以前の要約（`speaker_names` が NULL）は、要約を作ったときの名前が分からないので、今のラベルの並び順で「話者1」「話者2」…を使ったとみなす。当時すでに名前を付けていた話者は置き換わらない（その名前のまま）

**使う場所**：`web/pages.py`（`summary_html`・`summary_copy_markdown`・`summary_copy_html`。コピーは名前を置き換えてから時刻を省く）、`web/render.py` の `summary_dict` と `web/api.py` の `GET /api/sessions/{sid}`・`GET /api/sessions/{sid}/summaries/{version}`、`export/markdown.py`（export.md。名前の変更で書き出しのステップが入り直すので自動で更新される）、`qa/service.py`（AI に質問するときに渡す要約）、`cli/summary.py`（`summarize` の表示）。資料があるかの判定（`has_material` など）は保存した本文のまま

**API**：`GET /api/sessions/{sid}/summaries/{version}`（と `GET /api/sessions/{sid}` の `summary`）は、これまでのキー（`version, template, model, location, created_at, markdown, html`）の `markdown`・`html` を名前を置き換えたものにし、次を足す

- `original_markdown`：保存した本文
- `copy_markdown`：名前を置き換えて時刻を省いたもの（コピー用）
- `copy_html`：`render_markdown(copy_markdown)`

`PUT /api/sessions/{sid}/speakers/{label}` の応答は `{"speakers": [...]}` のまま。画面は名前を保存できたら表示中の版の要約を取り直す。

**担当（2026-12-12）**

| 担当 | 範囲 | モデル・エフォート |
|---|---|---|
| サーバー側 | `db.py`（マイグレーション v4）・`models.py`・`summarize/names.py`（新規）・`summarize/summarize.py`・`web/render.py`・`web/pages.py`・`web/api.py`・`export/markdown.py`・`qa/service.py`・`cli/summary.py`、テスト | Opus・high |
| 画面側 | `session.html`・`static/session.js`（名前の保存後に要約とコピー用のデータを取り直す） | Sonnet・medium |

## 19. ホームの「過去の要約」とカテゴリ（2026-12-24）

ホームで過去の録音と要約を見渡せるようにし、カテゴリで分類・並べ替え・絞り込みができるようにする。

**方針**

- 1 つの録音が属するカテゴリは 1 つまで（なしは「未分類」）。複数付けられるタグにはしない（「カテゴリ順」の並びが一意に決まるようにするため）
- 絞り込みと並べ替えはサーバー側（URL のクエリ）で行う。JS がなくても動き、`LIST_LIMIT` 件を超える録音も対象になる
- 文字起こしの全文検索はしない（Phase 2）。`q` はタイトルと最新の要約だけを見る

**保存するもの**（マイグレーション v5。§20 の列も同じ版に入れる）

```sql
CREATE TABLE categories (
  id INTEGER PRIMARY KEY,
  name TEXT NOT NULL COLLATE NOCASE UNIQUE,
  color INTEGER NOT NULL DEFAULT 0,      -- 色の番号 0..7（CSS の .cat-0 〜 .cat-7）
  position INTEGER NOT NULL,             -- 並び順（0 から）
  created_at TEXT NOT NULL
);
ALTER TABLE sessions ADD COLUMN category_id INTEGER REFERENCES categories(id) ON DELETE SET NULL;
CREATE INDEX idx_sessions_category ON sessions(category_id);
ALTER TABLE jobs ADD COLUMN queued_at TEXT;                      -- §20
ALTER TABLE jobs ADD COLUMN rerun INTEGER NOT NULL DEFAULT 0;    -- §20
```

v5 にした DB は、それより前のコードでは開けない（`migrate` が「新しいバージョンです」で止める）。

**基盤**（`models.py`・`db.py`）

```python
@dataclass
class Category: id: int; name: str; color: int; position: int; created_at: str
# Session.category_id: int | None = None（update_session で変更できる）
CATEGORY_COLORS = 8; MAX_CATEGORY_NAME = 40        # models.py

# Repository
def list_categories(self) -> list[Category]                     # position, id 順
def get_category(self, cid: int) -> Category | None
def add_category(self, name: str, *, color: int | None = None) -> Category     # 末尾に追加。color 省略時は使用数の少ない番号（同数なら小さい方）
def update_category(self, cid: int, *, name: str | None = None, color: int | None = None) -> Category   # なければ LookupError
def delete_category(self, cid: int) -> int                      # 未分類に戻った録音の数。なければ LookupError。残りの position は詰める
def reorder_categories(self, ids: list[int]) -> list[Category]  # ids が今のカテゴリの並べ替えでなければ ValueError
def category_counts(self) -> dict[int | None, int]              # None は未分類。0 件のカテゴリも含める
def search_sessions(self, *, category: int | Literal["none"] | None = None, statuses: Collection[SessionStatus] | None = None,
                    text: str | None = None, sort: str = "new", limit: int | None = None, offset: int = 0) -> list[Session]
def count_sessions(self, *, category=None, statuses=None, text=None) -> int
def latest_summaries(self, sids: Collection[str]) -> dict[str, Summary]        # 1 回の問い合わせでまとめて取る
SESSION_SORTS = ("new", "old", "category", "title", "long")     # db.py
```

- 名前は前後の空白を除き、連続する空白（全角も）を 1 つにする。空・40 文字超・同名（大文字小文字は区別しない）は `ValueError`（日本語のメッセージ。画面にそのまま出す）
- `sort`：`new`（録音日時の新しい順）、`old`、`category`（カテゴリの position 順、未分類は最後。同じカテゴリの中は新しい順）、`title`（無題は最後、`COLLATE NOCASE`）、`long`（長い順、長さ不明は最後）。最後は必ず `started_at DESC, id DESC` で順序を決める。未知の値は `ValueError`
- `text` は空白で区切った語の AND。それぞれ、タイトルか最新の版の要約の本文に含まれるもの（`LIKE`。`%`・`_`・`\` はエスケープ）

**画面側のサーバー処理**（`web/library.py`、新規）

- `LibraryQuery(category, status, q, sort)`。`parse_query(params, categories)` は不正な値・消えたカテゴリを黙って既定に戻す（古いブックマークでエラーにしない）。`q` は 100 文字まで
- `status`：`""`（すべて）、`active`（処理中・待ち）、`done`、`failed`（失敗・停止）。`SessionStatus` だけで決める：`active` は `imported, preprocessing, transcribing, diarizing, summarizing, colab_waiting`
- `query_url(query, **changes)`：既定値を省いた `/?…`。カテゴリのチップ・並べ替えのリンクに使う
- `summary_excerpt(markdown, limit=140) -> str`：最新の要約の抜粋（プレーンテキスト）。`strip_summary_timestamps` を通し、見出しの行・表・コードブロックを除き、箇条書き・強調・リンクの記号を外して 1 行にする
- 要約の抜粋にも今の話者名を使う（§18 の `summary_text`）。一覧は 5 秒ごとに取り直すので、抜粋は `(summary.id, 今の話者名)` をキーに、上限つきでメモリに持つ
- `library_context(repo, cfg, query) -> dict`：`index.html` に渡す `rows`・`groups`（`sort=category` のときだけ、カテゴリごとの見出しと件数）・`categories`・`uncategorized`・`total`・`matched`・`query`

**API**（`web/categories.py`、新規。書き込みはほかと同じヘッダーの確認つき）

| メソッド | 内容 |
|---|---|
| `GET /api/categories` | `{"categories": [{"id","name","color","position","count"}], "uncategorized": n}` |
| `POST /api/categories` `{"name", "color"?}` | `{"category": {...}}`。名前の誤りは 400 |
| `PATCH /api/categories/{id}` `{"name"?, "color"?}` | `{"category": {...}}`。なければ 404 |
| `DELETE /api/categories/{id}` | `{"deleted": true, "uncategorized": <未分類に戻った数>}`。録音は消さない |
| `PUT /api/categories/order` `{"ids": [...]}` | `{"categories": [...]}`。食い違いは 409（ほかの画面で変わった） |

- `PATCH /api/sessions/{sid}` に `category_id`（`null` で未分類。ないカテゴリは 400）。`session_summary_dict` に `category_id`
- `POST /api/upload` のフォームに `category`（省略・空は未分類）。取り込んだ録音すべてに付ける。ないカテゴリは 400（ファイルを保存する前に調べる）
- カテゴリの変更は処理中でもできる（ジョブに触らない）

**画面**（`index.html`・`static/index.js`・`static/library.css`）

- 上から、処理状況（§20）・取り込み・過去の要約。「過去の要約」は、カテゴリのチップ（すべて／各カテゴリ／未分類、件数つき）、状態・並び順・検索、一覧。一覧はタイトルの下に要約の抜粋、行の中にカテゴリの `<select>`
- 「カテゴリを編集」（`<details>`）で、追加・名前の変更・色・上下の移動・削除
- 5 秒ごとの取り直しは**今の URL のクエリつき**で行い、一覧の中の `<select>` を操作中（フォーカスあり）のときは差し替えない
- 最後に使った絞り込み・並び順は `localStorage` に覚え、クエリなしで `/` を開いたときに使う（`q` は覚えない）

## 20. 処理状況の表示（2026-12-24）

「何が待っているのか」「なぜ待っているのか」「再処理が受け付けられたのか」「今どれを処理しているのか」が画面から分からない、という問題への対応。

**何が分からなかったか**

- 一覧には録音ごとの状態しかなく、待ち行列の順番も、待っている理由（電源・Colab・再試行）も出ない。電源の条件で止まっているときも「取り込み済」や「文字起こし中」のまま
- `refresh_session_status` は「最初の pending の 1 つ前のステップ」の状態にするので、**待っているだけなのに「文字起こし中」と出る**
- 再処理は、初めての処理と区別がつかない
- launchd を登録していないと、条件で止まった処理は次の登録まで動かない。それも画面から分からない

**記録**：`jobs.queued_at`（登録した時刻）と `jobs.rerun`（やり直しなら 1）。`enqueue_session` が、新しく作る行と選んで戻す行に書く。`rerun` は、その録音のジョブのどれかが一度でも始まっていた（`pending`・`skipped` 以外の行か `rerun=1` の行がある）なら 1。`only`・`from_step`・既定のどれでも同じ規則。`Job.queued_at: str | None = None`、`Job.rerun: bool = False`

**`jobs/overview.py`**（新規。DB と `runner.json` を読むだけ。Web に依存しない）

```python
@dataclass
class QueueItem:
    session_id: str; title: str                       # 表示用（無題は「（無題）」）
    state: Literal["running", "waiting"]
    kind: Literal["new", "rerun", "refresh"]          # refresh = 書き出しの更新だけ（話者名の変更など）
    from_step: Step                                   # この回の最初のステップ
    step: Step                                        # 今の（次の）ステップ
    step_index: int; step_total: int                  # この回の中で何番目か（1 から）
    location: str                                     # local | colab（resolve_location）
    progress: float; started_at: str | None; queued_at: str | None
    position: int | None                              # 待ちの順番（1 から）。running は None
    reason: str | None                                # 待っている理由のコード
    detail: str | None                                # 直前のエラーなど（reason が retry・colab のとき）
    attempts: int
@dataclass
class QueueOverview:
    runner_active: bool
    running: QueueItem | None
    waiting: list[QueueItem]                          # ランナーが拾う順
    question: dict | None                             # {"session_id","title"} 質問に回答中のとき
    questions_waiting: int
    failed: int; stopped: int                         # 録音の数（SessionStatus）
    can_start: bool                                   # 待ちがあり、ランナーが動いていない
    blocked_by_condition: bool                        # 実行条件で待っているものがある
    agent_installed: bool                             # launchd の run-once がある（plist の有無だけを見る）
def queue_overview(cfg, repo, paths, *, condition=None) -> QueueOverview
```

- 「この回」＝ `queued_at` が最初の未完了ジョブの `queued_at` 以降で、`skipped` でないジョブ。`queued_at` がない（v5 より前の）ジョブは、`skipped` でない全ジョブ
- running は、**生きているランナー**（`control.live_runner`）が処理中のものだけ。ランナーがいないのに `running` のまま残った行は、待ち（`interrupted`）として出す
- waiting は `next_pending` と同じ条件・同じ順（`started_at`・`id`）。録音ごとに 1 件（次に実行するステップ）。running の録音は含めない。上限に達した失敗と cancelled は含めない
- `reason`（上から先に当てはまるもの）：

| コード | 条件 |
|---|---|
| `colab` | 次のジョブが `waiting_colab` |
| `retry` | 次のジョブが再試行できる `failed` |
| `interrupted` | ランナーがいないのに `running` |
| `power`・`idle` | 次のジョブが Mac での重いステップ（`HEAVY_STEPS`）で、実行条件を満たしていない |
| `queue` | ランナーが動いている（順番待ち） |
| `not_started` | ランナーが動いていない |

- 実行条件の確認は外部コマンド（`pmset`・`ioreg`）を使うので、`power`・`idle` を調べる必要があるときだけ行い、結果を 10 秒間使い回す（`condition` を渡せば差し替えられる）。ランナーが条件を無視して動いている（`runner.json` の `ignore_conditions`）ときは調べず、`power`・`idle` は出さない

**ランナー**：`_RunnerStatus` に `ignore_conditions`（bool）を足す。`spawn_background_runner(config_path=None, *, force=False)`：`force` なら `--force` を付ける

**API**（`web/queue_api.py`、新規）

- `GET /api/queue`：`QueueOverview` に表示用の文字列を足したもの。各項目に `url`・`step_label`・`location_label`・`kind_label`（「新規」「再処理（要約から）」「書き出しの更新」）・`reason_label`・`elapsed_s`。全体に `summary_label`（ヘッダー用：「処理中 1・待ち 3」、何もなければ「処理なし」）と `hint`（待ちを進めるには何をすればよいか。なければ `null`）
- `POST /api/queue/run` `{"force": bool = false}`：ランナーを 1 つ起動する。待ちがなければ 409。動いているランナーがあれば何もせず `{"started": false}`
- `GET /api/sessions/{sid}/jobs`（と `/stop`）に `queue`（その録音の項目か `null`）。`job_dict` に `started_at`・`finished_at`・`rerun`
- 自動でランナーを起動することはしない（§14：止めたあとに、ほかの録音のランナーを勝手に起動し直さない）

**画面**

- すべてのページのヘッダーに、処理状況の小さな表示（`_activity.html`・`static/activity.js`）。`/api/queue` を、動きがあるときは 3 秒、ないときは 10 秒ごとに取り、`document` に `vv:queue` イベント（`detail` に応答）を流す。押すと `/#queue-card` へ
- ホームの先頭に「処理状況」（`_queue.html`・`static/queue.js`）：今の処理（録音・種類・ステップ n/m・進み具合・経過時間・処理場所）、待ち（順番・種類・次のステップ・理由）、失敗・停止の件数（一覧の絞り込みへのリンク）、`can_start` のときの「今すぐ処理する」（実行条件で止まっているときは「条件を待たずに今すぐ処理する」＝ `force`）
- 録音の画面の「処理状況」に、この録音が今どうなっているか（「待ち 2 番目：電源につながっていません」「再処理中（要約から）1/2」）。ステップごとの経過時間・かかった時間
- 待っているだけの録音の状態バッジは、一覧・録音の画面とも「待機中」と出す（`display_status(session, item)`。DB の `sessions.status` は変えない）

**実装メモ（§19・§20、実装後の差分）**

- `QueueItem` に `blocked`（実行条件で止まっている。`reason` が `retry` でも立つ）と `recorded_at`（無題の録音を見分けるための日時）を足した。`blocked_by_condition` は `blocked` の項目があるか
- 次に拾うジョブの条件は `jobs/queue.py` の 1 つの SQL（`_runnable_sql`）にまとめ、`next_pending` と `runnable_jobs()` が使う
- 実行中の項目の `location` は、実際に処理している場所（Colab から Mac に切り替えたときは設定と違う）
- 取得に失敗したときは `vv:queue-error` イベントを流す（`vv:queue` の `detail` は必ず正しい応答）
- 「自動では始まりません」の案内は、登録から 10 秒は出さない（起動中のランナーを待つ）。止まっているものとそうでないものが両方待っているときは、開始のボタンを 2 つ出す
- 録音の画面は、書き出しの更新だけのときは読み込み直さない（入力途中の話者名を失わないように）。死んだランナーが残した `running` のステップは「中断」と出す
- 要約の抜粋のキャッシュは、id ではなく本文と話者名をキーにする（SQLite は削除した行の id を使い回すことがある）
- 「絞り込みを解除」は並び順を残す。録音の編集フォームは、そこで変えたときだけ `category_id` を送る（古い画面で保存しても、ホームで付けたカテゴリを戻さないように）

## 21. 話者の統合（2026-12-24）

話者分離が同じ人を別々の話者に分けてしまうことがある。録音の画面で、話者を別の話者にドラッグ＆ドロップで重ねると、同じ人として 1 つにまとめられるようにする。

**名前の決め方**（重ねた話者＝ source、重ねられた側＝ target。残るのは target）

| source の名前 | target の名前 | 統合後の名前 |
|---|---|---|
| なし | なし | なし（「話者N」） |
| あり | なし | source の名前 |
| なし | あり | target の名前 |
| あり | あり | **target の名前** |

**方針**

- `work/diarization.json`（話者分離の結果）は書き換えない。統合は DB に記録し、間違えて重ねても元に戻せる（「分ける」）ようにする。元に戻せるので、重ねたときに確認は出さない
- 文字起こしからの再処理でなく話者の割り当て（`assign`）だけをやり直したときは、統合を適用し直す。**話者分離（`diarize`）をやり直したら、統合の記録は消す**（ラベルの指す人が変わるため）
- 名前のない話者の番号（「話者N」）は、今ある話者の並び順で振り直す（これまでの規則のまま）

**保存するもの**（マイグレーション v6）

```sql
CREATE TABLE speaker_merges (
  session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  label TEXT NOT NULL,                    -- 統合されて消えた話者（source）
  into_label TEXT NOT NULL,               -- 今の統合先
  display_name TEXT,                      -- 統合する前の source の名前
  name_moved INTEGER NOT NULL DEFAULT 0,  -- target が source の名前を引き継いだら 1
  total_ms INTEGER NOT NULL DEFAULT 0,    -- 統合する前の source の発話時間
  created_at TEXT NOT NULL,
  PRIMARY KEY (session_id, label)
);
ALTER TABLE segments ADD COLUMN merged_from TEXT;   -- 統合する前のラベル（統合していなければ NULL）
```

**基盤**（`models.py`・`db.py`）

```python
@dataclass
class SpeakerMerge: session_id: str; label: str; into_label: str; display_name: str | None; name_moved: bool; total_ms: int; created_at: str
# Segment.merged_from: str | None = None

# Repository
def merge_speakers(self, sid: str, source: str, target: str) -> Speaker     # 残った target。どちらかがなければ LookupError、同じなら ValueError
def unmerge_speaker(self, sid: str, label: str) -> Speaker                  # 戻った話者。統合されていなければ LookupError
def list_speaker_merges(self, sid: str) -> list[SpeakerMerge]               # label 順
def reapply_speaker_merges(self, sid: str) -> None                          # assign が作り直した segments・speakers に適用し直す
def clear_speaker_merges(self, sid: str) -> None                            # diarize の結果を保存するとき
```

- `merge_speakers`：1 つのトランザクションで、source の segments を `merged_from = COALESCE(merged_from, speaker), speaker = target` に、source を統合先にしていた記録の `into_label` を target に、target の `total_ms` に source の分を足し、名前を上の表で決め、source の行を消して記録を残す
- `unmerge_speaker`：`merged_from = label` の segments だけを戻す（A→B、B→C の後に B を分けると、A は C に残る）。`name_moved` で、target の名前が引き継いだときのままなら target の名前を消す。発話時間も戻す
- `reapply_speaker_merges`：ラベルが両方ある記録だけを適用する。target の今の名前は変えない
- `diarize` のステップ（Mac・Colab の両方）は、話者を保存するのと同じトランザクションで `clear_speaker_merges` を呼ぶ

**要約の名前**（§18 の続き）：統合で消えたラベルは、統合先の今の名前とみなす。`names.current_speaker_names`（と、一覧用にまとめて読む `web/library.py` の `current_names_for`）が、統合で消えたラベルも `ラベル → 統合先の名前` として返す。「話者N」の番号は今ある話者だけで数える。`export/markdown.py` が要約に当てる名前も同じものを使う。これで、要約に「話者2」と書かれていても、統合先の名前で表示・コピー・書き出し・質問に使われる

**API**（`web/api.py`）

- `POST /api/sessions/{sid}/speakers/{label}/merge` `{"into": "<label>"}`、`DELETE /api/sessions/{sid}/speakers/{label}/merge`。応答はどちらも `{"speakers": [...], "merged": [{"label","name","into","into_name"}], "segment_speakers": [<seq 順のラベルか null>]}`
- 話者が見つからなければ 404、自分自身には 400。**この録音の話者分離・割り当て（`diarize`・`assign`）が待っている・実行中のときは 409**（終わると統合が消える・上書きされるため）
- 話者名の変更と同じく、書き出しを登録し直してランナーを起動する

**画面**（録音の画面の「文字起こし」の話者の一覧）

- 話者ごとにつまみ（⠿）。つまんで別の話者に重ねると統合する。重ねられる側を強調し、離す前に「『田中』に統合」と結果の名前を出す
- ドラッグできない環境（キーボード・タッチ）のために、話者ごとに「統合先を選ぶ」の選択も置く
- 統合した話者は一覧の下に「話者2 → 田中 ［分ける］」と残し、押すと戻る。結果はトーストで知らせる
- ページは読み込み直さない（再生位置とスクロールを保つ）。話者の一覧・文字起こしの名前と色・要約（コピー用も）を応答で更新し、入力途中の名前は残す

### 実装メモ（§21、実装後の差分）

- `speaker_merges.total_ms` は、source 自身の発話時間だけを記録する（先に source へ統合していた話者の分は含めない）。分けたときに、その分だけを target から引く
- 統合を重ねたとき（A→B、B→C）の名前は、もともとその名前を持っていた話者の記録に残る。どの順に分けても、名前は持ち主に戻る
- 要約の名前の置き換え（§18）：以前の名前を複数のラベルが共有していても、今の名前がすべて同じなら置き換える。新しく作る要約の `speaker_names` には、統合で消えたラベルも入れる
- 分けたときに「話者N」の番号がほかの話者と重なる場合、統合した話者の一覧では「元の話者N」と表示する
- `GET /api/sessions/{sid}` も `merged` を返す
- 話者分離をオフにしている間、統合の記録は残るが効かない（話者のラベルがないため）
- つまみと「統合先を選ぶ」は `static/speakers.js` が加える（JavaScript が動かないときに、使えない操作を見せない）。選択は、選んだだけでは統合せず、横のボタンで確定する
- 「内容から作り直すには再要約」の案内は、トーストでなく、統合した話者の一覧の下に出す
- 名前を入力して保存していない話者を重ねると、その入力は失われる（ほかの話者の入力途中の名前は残る）
- **通知**：書き出しの更新だけの実行（話者名の変更・統合・分ける）では「要約ができました」と通知しない。その実行で書き出し以外のステップが終わったか、初めての書き出しのときだけ通知する（`jobs/runner.py` の `_after_step`）

## 22. 録音のメモ（2026-12-25）

録音ごとに、音声とは別の文章（議題・参加者・用語・配布資料の文章など）をメモとして付け、要約と「AI に質問」のときに LLM に渡せるようにする。

**方針**

- メモは録音ごとに 1 つのテキスト（`sessions.memo`）。テキストのファイル（txt・md など）は、読み込んで欄に入れる（ファイルそのものは保存しない）。画像・PDF は対象外（SUM-08、Phase 2）
- コードでの呼び方は `memo`。要約の `{notes}`（パートごとの部分メモ）とは別のもの。テンプレートのプレースホルダーは増やさず、**どのテンプレートでも自動で渡す**（利用者が作ったテンプレートを直さなくてよい）
- メモは参考資料として渡す。固有名詞・用語の表記、参加者、背景の理解と、要約の観点に使う。録音で話されていないことを、話されたこととして書かせない
- 文字起こし（Whisper の `initial_prompt`）には使わない
- 書き出し（export.md）にはメモを入れない
- 要約の処理場所が Colab なら、メモも Colab に送られる。外部送信を説明する文言（取り込みの画面・確認のダイアログ・CLI・README）に「メモ」を足す。送信範囲の段階（テキストのみ）は変わらない

**保存するもの**（マイグレーション v7）

```sql
ALTER TABLE sessions ADD COLUMN memo TEXT;         -- NULL = なし
ALTER TABLE summaries ADD COLUMN memo_hash TEXT;   -- その要約に使ったメモの SHA-256。NULL = メモなし（以前の要約も）
```

**基盤**（`summarize/memo.py`、`models.py`、`db.py`、`config.py`。実装済み）

```python
MAX_MEMO_CHARS = 20_000
def normalize_memo(text) -> str | None      # 改行を LF に、前後の空白を除く。空なら None。長すぎれば ValueError（日本語。画面にそのまま出す）
def memo_hash(memo) -> str | None           # メモがなければ None
def read_memo_file(path) -> str             # UTF-8・UTF-16（BOM）・Shift_JIS。ValueError（日本語）
# Session.memo、Summary.memo_hash、Repository.update_session(sid, memo=...)、add_summary(..., memo_hash=None)
# summary.memo_max_chars = 4000、qa.memo_max_chars = 3000（0 なら渡さない）
```

**要約**（`summarize/summarize.py`）

- `Summarizer` の全部の要求（single・map・reduce・途中の reduce・短縮）に同じメモを付ける。user の末尾（文字起こし・部分メモの後ろ）に `--- 利用者のメモ（参考資料） ---` の節を置き、そのすぐ後に使い方の指示を書く（`MEMO_TASKS`＋`MEMO_RULES`）。system には何も足さない。`_messages` の 1 か所で付けるので、`num_ctx` の見積もり（`fits`・`_body_limit`・`_reduce_limit`）にも自動で入る。メモがなければ、送るものはこれまでと 1 文字も変わらない
- 渡す長さは `min(summary.memo_max_chars, max_request_tokens // 2)` 文字まで。超えたら行の境目で切り、「…（以下省略）」を付ける（警告をログに出す。本文は出さない）
- 指示の内容：段階ごとの 1 文（一括「上の文字起こしを、このメモに合わせて要約してください。」、map「…部分メモを作ってください。」、reduce「上の部分メモを…」）に続けて、①重視する点や書き方の希望には最優先で従う ②固有名詞はメモの表記で書く ③メモにしかない予定や事実は書かない ④話者名は文字起こしのまま使う（メモから推測した名前に置き換えると、§18 の名前の置き換えが効かなくなる）
- `summarize_session` は、使ったメモの `memo_hash` を要約に保存する（発話がなく LLM を呼ばないときも）。タイトルの生成には渡さない（要約から作る）

**質問**（`qa/prompt.py`・`qa/service.py`）

- user の「録音の情報」の次に `--- 利用者のメモ ---`。優先順は 質問 > 文字起こし（最低 2000 文字）> メモ > 要約 > これまでのやり取り
- `qa.memo_max_chars` か残りの予算を超えるメモは、`select_excerpt` で質問に関係しそうな部分を選ぶ
- system に、メモは参考資料であることと、メモを根拠にしたときは「（メモより）」と書くことを足す（メモがあるときだけ）
- 資料があるかの判定（`has_material`）は変えない（メモだけの録音には答えない）

**要約が古いことの表示**：`memo_hash(session.memo) != 最新の要約の memo_hash` なら `memo_stale`。要約がなければ false

**API**（`web/api.py`）

- `PATCH /api/sessions/{sid}` に `memo`（文字列か `null`）。長すぎれば 400。処理中でも変えられる（ジョブに触らない）。応答は `{"session": {...}, "memo_stale": bool}`
- `GET /api/sessions/{sid}` にも `memo_stale`。`session_dict` に `memo`（一覧用の `session_summary_dict` には入れない）
- `POST /api/upload` のフォームに `memo`（省略・空はなし。取り込んだ録音すべてに付ける。長すぎれば 400。ファイルを保存する前に調べる）
- `import_files(..., memo=None)` → `write_session(..., memo=None)`：録音を登録するのと同じトランザクションで保存する（動いているランナーがすぐ拾っても、要約に間に合うように）
- `cut_session` は、切り出し元のメモを引き継ぐ

**画面**

- 取り込みのフォーム：「メモを追加（任意）」（`<details>`）。テキストの欄、「テキストファイルを読み込む」、文字数。取り込みが終わったら空にする
- 録音の画面：「要約」と「AI に質問」の間に「メモ」のカード。欄・ファイルの読み込み・文字数・「メモを保存」。`summary.memo_max_chars` を超えたら「要約に渡すのは先頭の N 文字までです」と出す
- 要約の上の案内（`#summary-notice`）は、テンプレートとメモのどちらが変わっても出す（2 行になりうる。ボタンは 1 つ）
- 保存していないメモがあるときは、処理が終わっても自動で読み込み直さず「新しい結果があります」と更新のボタンを出す。ページを離れるときは確認する
- `pages.py` の context：録音の画面に `memo_stale: bool`・`memo_max_store`（`MAX_MEMO_CHARS`）・`memo_max_summary`（`summary.memo_max_chars`）、ホームに `memo_max_store`・`memo_max_summary`。メモの本文は `session.memo`

**CLI**：`import --memo "…"｜--memo-file PATH`、`session memo ID [--text "…"｜--file PATH｜--clear]`（指定がなければ表示）、`session show` にメモ（先頭の数行と文字数）

**実装メモ（M、実装後の差分）**

- メモの節の終わりに `--- メモここまで ---` の行を置く（メモの最後の行と指示の見分けがつくように）
- **指示の位置と書き方は qwen3:8b で測って決めた**（汎用テンプレート、1 分半の会議の文字起こし、メモは「宣伝の動画と台本の話だけを。発売日・価格・サポート窓口は書かない」）。変えるときは同じように測ること
  - 最初の形（メモを user の先頭、規則を system の末尾の箇条書き）では、メモはほとんど無視された
  - メモを文字起こしの後ろに置き、短い文章で指示すると 5 回中 5 回従った。規則を箇条書きにすると 3 回中 0 回、どの段階でも使える「まとめてください」にすると 4 回中 2 回に落ちた
- **聞き取りの誤りをメモの表記に直すことは、qwen3:8b ではほぼできない**（「ミオ」→「澪」。メモに「ミオ→澪」と書いても直らない）。試して採らなかった方法：
  - 応答の 1 行目に「表記の対応」を書かせる：合う語は直るが、無関係なメモでも「ミオプロジェクト→葵ポータル」のような対応を作る
  - 対応を別の呼び出しで挙げさせ、読みが一致したものだけ使う：誤りは出ないが、モデルが読みを間違えて（澪を「みょう」）多くを取りこぼす
  - やるなら、読みの辞書で照合する（LLM を使わない）方法がよさそう
- `num_ctx` が小さく、メモを付けると分割要約の本文が入らなくなるときは、`min(memo_max_chars, max_request_tokens // 2)` よりさらに短くする（本文に 840 文字ぶんを残す）。既定の 16384 では起きない。4000 以下のような小さい `num_ctx` では、長いメモで要約が失敗することがある（`summary.memo_max_chars` を減らすか、`num_ctx` を増やす）
- `session memo --text ""` や空のファイルはエラーにして `--clear` を案内する（誤って消さないように）。`--text`・`--file`・`--clear` を 2 つ以上指定したら終了コード 2

## 23. 取り込むときのトリミング（2026-12-25）

音声ファイルを取り込むときに、使う範囲を選べるようにする（前後の雑談や無音を除くなど）。録音の画面の「範囲を切り出す」（PRE-03）は、取り込んだ後の録音から新しい録音を作る機能で、そのまま残す。

**方針**

- 範囲はファイルごとに開始と終了の 1 組。取り込むのは**その範囲だけ**で、除いた部分は VoiceVault に保存しない（元のファイルは利用者の手元に残る。アップロードはコピーなので書き換えない）
- 範囲を選ばなければ、これまでどおり元のファイルをそのままコピーする。全体を選んだときも同じ
- 波形はサーバーが作る（ブラウザで全体を decode すると、長い録音でメモリが足りなくなる）。サーバーはループバックなので、波形用に 1 回、取り込みで 1 回送っても負担は小さい。波形を作る API は何も残さない（途中まで上げたファイルの管理をしなくて済む）。試聴はブラウザの中のファイル（`blob:`）を再生する

**`ingest/trim.py`**（新規）

```python
MIN_TRIM_MS = 1000
@dataclass(frozen=True)
class Trim: start_ms: int; end_ms: int
class TrimError(ValueError)                                      # 日本語。画面にそのまま出す
def check_trim(trim, duration_ms) -> Trim | None                 # 終わりを長さに丸める。全体なら None。範囲外・1 秒未満は TrimError
def trim_file(src, info, trim, dest_dir) -> Path                 # <元の名前の stem>.flac か .wav を作る
def waveform(path, *, buckets=2000) -> tuple[int, list[float]]   # (長さ ms, 0〜1 のピーク)。8kHz モノラルで流し読みする
```

- 形式：32bit float の PCM は WAV（`pcm_f32le`、`-rf64 auto`。0 dBFS を超える値を失わない）、それ以外は FLAC（16bit の PCM・FLAC と、m4a・mp3 などの圧縮音声は 16bit、24bit 以上の整数は 24bit）。サンプルレートとチャンネル数は変えない。結果が毎回同じになるように書く（`-fflags +bitexact`、`-map_metadata -1`）

**取り込み**（`ingest/upload.py`）：`import_files(..., trims: dict[int, Trim] | None = None)`。キーは `files` の添字

- 開始時刻は**元のファイル**から求め（bext・ファイル名など）、トリミングの開始位置を足す
- `Prepared` には切り出したファイルの path・sha256・info を入れる。重複の判定も切り出した後の内容で行う（全体を取り込み済みのファイルでも、範囲を選べば取り込める。同じ範囲は 2 回目からスキップ）
- 複数のファイルを 1 つにまとめるとき（`join`）も、ファイルごとに切り出してからつなぐ。時刻順なら、途中で除いた部分は無音のすき間になる（録音の時間軸は時計どおり。§6.2）
- `meta["trims"] = [{"name", "start_ms", "end_ms", "original_ms", "original_sha256"}]`（トリミングしたファイルだけ）。`original_name` は元のファイル名
- 一時ファイルは `run/` の中の一時フォルダに作り、終わったら必ず消す。`move=True` で消すのは元のファイル（Web では取り込み用の一時コピー）。CLI の `--move` とトリミングは同時に使えない（除いた部分が失われるため）

**API**

- `POST /api/upload/preview`（フォームの `file` 1 つ）→ `{"duration_ms": int, "peaks": [0〜1, …]}`（1〜2000 個）。音声として読めなければ 400。一時ファイルは応答の前に消す
- `POST /api/upload` のフォームに `trims`（JSON：`[{"index": 0, "start_ms": 1000, "end_ms": 60000}]`。`index` は `files` の順番）。形が正しくない・範囲がおかしいときは 400

**画面**（`static/trim.js`・`trim.css`、`index.html`）

- 選んだファイルの一覧の各行に「トリミング」。押すと行の下に、波形、開始・終了のつまみ、再生（選んだ範囲だけ）、「再生位置を開始にする／終了にする」、開始・終了の時刻の入力、選んだ長さ、「全体に戻す」が開く。決めた範囲は行に出す（例：「0:12〜34:56（34:44）」）
- 波形を押すとその位置から再生。つまみはキーボードでも動かせる（左右で 1 秒、Shift で 10 秒）
- 波形を作れないときも、時刻の入力と（再生できれば）試聴で範囲を決められる
- CSP の `media-src` に `blob:` を足す
- 録音の画面の情報の行に、トリミングして取り込んだことを出す（context `trim_label`。例：「トリミング 0:12〜34:56（元は 45:00）」、複数なら「3 ファイルをトリミング」。なければ `None`）

**CLI**：`import FILE --from 0:12 --to 34:56`（ファイルが 1 つのときだけ。どちらか片方でもよい。経過時間で指定）

**実装メモ（T、実装後の差分）**

- 範囲は `-ss` ではなく、decode した後の `atrim` で切る（索引のない AAC や、ヘッダーのない mp3 では `-ss` の位置が正確でないため）
- 長さは、PCM と FLAC はヘッダーの値、それ以外は decode して測る（ブラウザで録った webm などは長さが入っていない）。ffprobe との差が 100 ms 以内なら ffprobe の値を使う
- 8 チャンネルを超えるファイルは FLAC に入らないので WAV にする
- 音声の長さより後ろから始まる範囲は、取り込みのときに見つかり、読めないファイルと同じ扱いになる（ほかのファイルは取り込む。まとめるときは全部をやめる）
- `trim_label` は、まとめた録音ならトリミングが 1 つでも「1 ファイルをトリミング」（どのファイルの範囲かわからないため）
- フォームの 1 項目の上限は 8 MiB（長すぎるメモに、フォームの解析のエラーではなくこちらの文言を返すため）
- まとめるときの「3 時間を超えて空いている」の確認は、トリミングで空いた時間にも効く
- 強制終了すると `run/trim-*` が残る（`run/uploads/*` と同じ）

**実装メモ（U、実装後の差分。§22・§23 の画面）**

- トリミングの欄は一度に 1 つだけ開く（ほかの欄は閉じるが、決めた範囲は残る）。時刻の入力が正しくないとき・メモが長すぎるときは、取り込みを始めずに知らせる
- 長さがわからず終了も入力していないときは、`end_ms` に 100 時間を送る（`check_trim` が実際の長さに丸める）
- 30 分の録音では 1 px が約 2 秒なので、長い録音のつまみは 1 秒単位で動く。細かく決めるには時刻の入力か「再生位置を…」を使う
- 波形を作っている途中で欄を閉じると、送信をやめる。サーバーは 499 を返して終わる（例外の全文をログに残さない）
- 再処理・話者分離・再要約の前に、保存していないメモがあれば保存するか確認する（どれも要約を作り直すため）
- 取り込みのメモは、新しい録音が 1 つもできなかったとき（全部が取り込み済みなど）は消さない

### 担当（§22・§23、2026-12-25）

| 担当 | 範囲 | モデル・エフォート |
|---|---|---|
| 基盤（先に済ませた） | `db.py`（v7）・`models.py`・`config.py`・`config.default.yaml`・`summarize/memo.py`・この設計 | 親（Opus） |
| M（メモを LLM に渡す） | `summarize/summarize.py`・`summarize/memo.py`（追加のみ）・`qa/prompt.py`・`qa/service.py`・`colab/steps.py`（必要なら）・`cli/session.py`・`cli/qa.py`・`cli/colab.py`、`tests/summarize`・`tests/qa`・`tests/colab`・CLI のテスト | Sonnet・high |
| T（取り込みとサーバー） | `ingest/`（`trim.py` は新規）・`web/api.py`・`web/pages.py`・`web/render.py`・`cli/ingest.py`、`tests/ingest`・`tests/web` の API のテスト | Opus・high |
| U（画面） | `web/templates/`・`web/static/`・`web/security.py`（CSP）、`tests/web` の画面のテスト | Opus・high |
