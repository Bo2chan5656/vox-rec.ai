"""SQLite storage (design §5).

- Schema migrations are driven by ``PRAGMA user_version`` (:data:`MIGRATIONS`).
- Connection: WAL, ``busy_timeout=5000``, ``foreign_keys=ON``, autocommit mode; multi-statement
  writes go through :meth:`Repository.transaction` (``BEGIN IMMEDIATE``).
- JSON columns (``locations``, ``gaps``, ``meta``, ``words``, ``summaries.speaker_names``) are converted
  to/from Python values.
- Timestamps come from :func:`voicevault.ids.now_iso`.

``repo.conn`` is the raw ``sqlite3.Connection`` (rows are ``sqlite3.Row``). The connection is
opened with ``check_same_thread=False`` so a repository can be handed to worker threads, but it
must not be used by two threads at the same time; prefer one repository per thread/request.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import fields as dc_fields
from pathlib import Path
from typing import Any

from voicevault.ids import new_session_id, now_iso, parse_iso
from voicevault.models import (
    InputType,
    Job,
    JobState,
    QaMessage,
    QaState,
    Segment,
    Session,
    SessionStatus,
    SourceFile,
    Speaker,
    Step,
    Summary,
    Word,
)
from voicevault.paths import Paths

DEFAULT_TEMPLATE = "general"
"""Template used by create_session when the caller passes none (callers should pass cfg.summary.default_template)."""

_SCHEMA_V1 = """
CREATE TABLE sessions (
  id TEXT PRIMARY KEY,
  title TEXT,
  started_at TEXT NOT NULL,
  ended_at TEXT,
  duration_ms INTEGER,
  input_type TEXT NOT NULL,
  input_device TEXT,
  template TEXT NOT NULL,
  status TEXT NOT NULL,
  diarization_enabled INTEGER NOT NULL,
  num_speakers INTEGER,
  min_speakers INTEGER,
  max_speakers INTEGER,
  locations TEXT NOT NULL DEFAULT '{}',
  allow_external INTEGER NOT NULL DEFAULT 0,
  parent_session_id TEXT REFERENCES sessions(id) ON DELETE SET NULL,
  cut_from_ms INTEGER, cut_to_ms INTEGER,
  gaps TEXT NOT NULL DEFAULT '[]',
  meta TEXT NOT NULL DEFAULT '{}',
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE INDEX idx_sessions_started ON sessions(started_at);
CREATE TABLE source_files (
  id INTEGER PRIMARY KEY,
  session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  seq INTEGER NOT NULL,
  path TEXT NOT NULL,
  original_path TEXT,
  sha256 TEXT NOT NULL,
  device_id TEXT,
  recorded_at TEXT,
  offset_ms INTEGER NOT NULL DEFAULT 0,
  duration_ms INTEGER,
  sample_rate INTEGER, channels INTEGER, sample_format TEXT,
  imported_at TEXT NOT NULL
);
CREATE INDEX idx_source_sha ON source_files(sha256);
CREATE INDEX idx_source_session ON source_files(session_id, seq);
CREATE TABLE segments (
  id INTEGER PRIMARY KEY,
  session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  seq INTEGER NOT NULL,
  start_ms INTEGER NOT NULL, end_ms INTEGER NOT NULL,
  text TEXT NOT NULL,
  confidence REAL,
  speaker TEXT,
  words TEXT NOT NULL DEFAULT '[]'
);
CREATE INDEX idx_segments_session ON segments(session_id, seq);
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
  state TEXT NOT NULL,
  location TEXT NOT NULL DEFAULT 'local',
  progress REAL NOT NULL DEFAULT 0,
  error TEXT,
  attempts INTEGER NOT NULL DEFAULT 0,
  started_at TEXT, finished_at TEXT, updated_at TEXT NOT NULL,
  UNIQUE (session_id, step)
);
CREATE INDEX idx_jobs_state ON jobs(state);
CREATE TABLE highlights (id INTEGER PRIMARY KEY, session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  at_ms INTEGER NOT NULL, kind TEXT NOT NULL, label TEXT, created_at TEXT NOT NULL);
CREATE TABLE audit_log (id INTEGER PRIMARY KEY, at TEXT NOT NULL, kind TEXT NOT NULL, destination TEXT NOT NULL,
  session_id TEXT, bytes INTEGER, sha256 TEXT, detail TEXT);
"""

_SCHEMA_V2 = """
CREATE TABLE colab_vm (id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE, accelerator TEXT NOT NULL, gpu TEXT,
  opened_at TEXT NOT NULL, closed_at TEXT, rate REAL, balance_open REAL, balance_close REAL,
  status TEXT NOT NULL DEFAULT 'open');
CREATE TABLE colab_call (id INTEGER PRIMARY KEY, vm_name TEXT NOT NULL, session_id TEXT, func TEXT NOT NULL,
  started_at TEXT NOT NULL, seconds REAL NOT NULL, ok INTEGER NOT NULL);
CREATE INDEX idx_colab_call_session ON colab_call(session_id);
CREATE INDEX idx_colab_call_vm ON colab_call(vm_name);
CREATE TABLE colab_balance (id INTEGER PRIMARY KEY, at TEXT NOT NULL, balance REAL, rate REAL, active INTEGER,
  source TEXT NOT NULL);
"""
"""Colab usage (design §15). No foreign keys to sessions: usage history outlives deleted recordings."""

_SCHEMA_V3 = """
CREATE TABLE qa_messages (
  id INTEGER PRIMARY KEY,
  session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  question TEXT NOT NULL, answer TEXT,
  state TEXT NOT NULL,
  location TEXT NOT NULL,
  model TEXT, error TEXT,
  context_mode TEXT,
  created_at TEXT NOT NULL, answered_at TEXT
);
CREATE INDEX idx_qa_session ON qa_messages(session_id, id);
CREATE INDEX idx_qa_state ON qa_messages(state, id);
"""
"""Questions about a recording (design §17)."""

_SCHEMA_V4 = """
ALTER TABLE summaries ADD COLUMN speaker_names TEXT;
"""
"""label -> name used in the transcript sent to the LLM (JSON object; NULL for older rows). Lets
renamed speakers be substituted into the stored summary when it is shown (design §18)."""

MIGRATIONS: list[str] = [_SCHEMA_V1, _SCHEMA_V2, _SCHEMA_V3, _SCHEMA_V4]
"""MIGRATIONS[i] upgrades user_version i -> i+1. Append only; never edit a released entry."""

SCHEMA_VERSION = len(MIGRATIONS)

_SESSION_JSON = {"locations": dict, "gaps": list, "meta": dict}
_SESSION_BOOL = {"diarization_enabled", "allow_external"}
_SESSION_COLUMNS = [f.name for f in dc_fields(Session)]
_SESSION_UPDATABLE = set(_SESSION_COLUMNS) - {"id", "created_at", "updated_at"}


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def connect(db_path: Path) -> sqlite3.Connection:
    """Open a connection with the project-wide pragmas and run pending migrations."""
    conn = sqlite3.connect(str(db_path), timeout=5.0, isolation_level=None, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 5000")
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")
    migrate(conn)
    return conn


def migrate(conn: sqlite3.Connection) -> int:
    """Apply migrations above the current ``user_version``. Returns the resulting version."""
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if version > SCHEMA_VERSION:
        raise RuntimeError(
            f"データベースのバージョン（{version}）がこのアプリ（{SCHEMA_VERSION}）より新しいです。"
            "VoiceVault を更新してください。"
        )
    while version < SCHEMA_VERSION:
        script = MIGRATIONS[version]
        version += 1
        conn.executescript(f"BEGIN IMMEDIATE;\n{script}\nPRAGMA user_version = {version};\nCOMMIT;")
    return version


# --- row converters -------------------------------------------------------------------


def row_to_session(row: sqlite3.Row) -> Session:
    d = dict(row)
    for key in _SESSION_JSON:
        d[key] = json.loads(d[key]) if d[key] else _SESSION_JSON[key]()
    for key in _SESSION_BOOL:
        d[key] = bool(d[key])
    d["input_type"] = InputType(d["input_type"])
    d["status"] = SessionStatus(d["status"])
    return Session(**d)


def row_to_source_file(row: sqlite3.Row) -> SourceFile:
    return SourceFile(**dict(row))


def row_to_segment(row: sqlite3.Row) -> Segment:
    d = dict(row)
    words = [Word(**w) for w in json.loads(d.pop("words") or "[]")]
    return Segment(words=words, **d)


def row_to_speaker(row: sqlite3.Row) -> Speaker:
    return Speaker(**dict(row))


def row_to_summary(row: sqlite3.Row) -> Summary:
    d = dict(row)
    raw = d.get("speaker_names")
    d["speaker_names"] = json.loads(raw) if raw else None
    return Summary(**d)


def row_to_job(row: sqlite3.Row) -> Job:
    d = dict(row)
    d["step"] = Step(d["step"])
    d["state"] = JobState(d["state"])
    return Job(**d)


def row_to_question(row: sqlite3.Row) -> QaMessage:
    d = dict(row)
    d["state"] = QaState(d["state"])
    return QaMessage(**d)


def _session_value_to_db(key: str, value: Any) -> Any:
    if key in _SESSION_JSON:
        return _dumps(value if value is not None else _SESSION_JSON[key]())
    if key in _SESSION_BOOL:
        return int(bool(value))
    if key in ("input_type", "status") and value is not None:
        return str(value.value if hasattr(value, "value") else value)
    return value


def _word_to_dict(w: Word | dict) -> dict:
    if isinstance(w, dict):
        return {"start_ms": w["start_ms"], "end_ms": w["end_ms"], "text": w["text"], "p": w.get("p")}
    return {"start_ms": w.start_ms, "end_ms": w.end_ms, "text": w.text, "p": w.p}


class Repository:
    """Typed access to the VoiceVault database. Use :func:`open_repo` to create one."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.conn = connect(self.db_path)
        self._tx_depth = 0

    # --- lifecycle ----------------------------------------------------------------
    def close(self) -> None:
        self.conn.close()

    def __enter__(self) -> Repository:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """``BEGIN IMMEDIATE`` ... ``COMMIT`` (rollback on error). Nested calls join the outer one."""
        if self._tx_depth:
            self._tx_depth += 1
            try:
                yield self.conn
            finally:
                self._tx_depth -= 1
            return
        self.conn.execute("BEGIN IMMEDIATE")
        self._tx_depth = 1
        try:
            yield self.conn
        except BaseException:
            self.conn.execute("ROLLBACK")
            raise
        else:
            self.conn.execute("COMMIT")
        finally:
            self._tx_depth = 0

    # --- sessions -------------------------------------------------------------------
    def create_session(
        self,
        *,
        started_at: str,
        input_type: InputType,
        input_device: str | None = None,
        title: str | None = None,
        template: str | None = None,
        diarization_enabled: bool | None = None,
        parent_session_id: str | None = None,
        cut_from_ms: int | None = None,
        cut_to_ms: int | None = None,
        gaps: list[dict] | None = None,
        meta: dict | None = None,
        session_id: str | None = None,
        status: SessionStatus = SessionStatus.imported,
    ) -> Session:
        """Insert a session. ``session_id`` defaults to an ID derived from ``started_at``.

        ``template`` defaults to :data:`DEFAULT_TEMPLATE` and ``diarization_enabled`` to True;
        callers should pass ``cfg.summary.default_template`` / ``cfg.diarization.enabled``.
        """
        sid = session_id or new_session_id(parse_iso(started_at).astimezone().replace(tzinfo=None))
        ts = now_iso()
        self.conn.execute(
            """INSERT INTO sessions (id, title, started_at, input_type, input_device, template, status,
                 diarization_enabled, parent_session_id, cut_from_ms, cut_to_ms, gaps, meta,
                 created_at, updated_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                sid,
                title,
                started_at,
                InputType(input_type).value,
                input_device,
                template or DEFAULT_TEMPLATE,
                SessionStatus(status).value,
                int(True if diarization_enabled is None else bool(diarization_enabled)),
                parent_session_id,
                cut_from_ms,
                cut_to_ms,
                _dumps(gaps or []),
                _dumps(meta or {}),
                ts,
                ts,
            ),
        )
        session = self.get_session(sid)
        assert session is not None
        return session

    def get_session(self, sid: str) -> Session | None:
        row = self.conn.execute("SELECT * FROM sessions WHERE id = ?", (sid,)).fetchone()
        return row_to_session(row) if row else None

    def list_sessions(
        self, *, limit: int | None = None, offset: int = 0, status: SessionStatus | None = None
    ) -> list[Session]:
        """Sessions, newest ``started_at`` first."""
        sql = "SELECT * FROM sessions"
        params: list[Any] = []
        if status is not None:
            sql += " WHERE status = ?"
            params.append(SessionStatus(status).value)
        sql += " ORDER BY started_at DESC, id DESC LIMIT ? OFFSET ?"
        params += [-1 if limit is None else limit, offset]
        return [row_to_session(r) for r in self.conn.execute(sql, params)]

    def update_session(self, sid: str, **fields: Any) -> Session:
        """Update columns by name (JSON columns take Python values). Bumps ``updated_at``.

        Raises ValueError for unknown/immutable fields and LookupError if the session is missing.
        """
        bad = set(fields) - _SESSION_UPDATABLE
        if bad:
            raise ValueError(f"cannot update session fields: {sorted(bad)}")
        assignments = [f"{k} = ?" for k in fields] + ["updated_at = ?"]
        params = [_session_value_to_db(k, v) for k, v in fields.items()] + [now_iso(), sid]
        cur = self.conn.execute(f"UPDATE sessions SET {', '.join(assignments)} WHERE id = ?", params)
        if cur.rowcount == 0:
            raise LookupError(f"session not found: {sid}")
        session = self.get_session(sid)
        assert session is not None
        return session

    def delete_session(self, sid: str) -> None:
        """Delete the session row (children cascade). Files on disk are the caller's job."""
        self.conn.execute("DELETE FROM sessions WHERE id = ?", (sid,))

    # --- source files -------------------------------------------------------------------
    def add_source_file(
        self,
        sid: str,
        *,
        seq: int,
        path: str,
        sha256: str,
        original_path: str | None = None,
        device_id: str | None = None,
        recorded_at: str | None = None,
        offset_ms: int = 0,
        duration_ms: int | None = None,
        sample_rate: int | None = None,
        channels: int | None = None,
        sample_format: str | None = None,
    ) -> SourceFile:
        cur = self.conn.execute(
            """INSERT INTO source_files (session_id, seq, path, original_path, sha256, device_id, recorded_at,
                 offset_ms, duration_ms, sample_rate, channels, sample_format, imported_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                sid,
                seq,
                str(path),
                None if original_path is None else str(original_path),
                sha256,
                device_id,
                recorded_at,
                offset_ms,
                duration_ms,
                sample_rate,
                channels,
                sample_format,
                now_iso(),
            ),
        )
        row = self.conn.execute("SELECT * FROM source_files WHERE id = ?", (cur.lastrowid,)).fetchone()
        return row_to_source_file(row)

    def list_source_files(self, sid: str) -> list[SourceFile]:
        rows = self.conn.execute("SELECT * FROM source_files WHERE session_id = ? ORDER BY seq, id", (sid,))
        return [row_to_source_file(r) for r in rows]

    def find_source_by_sha256(self, sha256: str) -> SourceFile | None:
        row = self.conn.execute("SELECT * FROM source_files WHERE sha256 = ? ORDER BY id LIMIT 1", (sha256,)).fetchone()
        return row_to_source_file(row) if row else None

    # --- segments --------------------------------------------------------------------------
    def replace_segments(self, sid: str, segments: list[Segment]) -> None:
        """Replace all segments of the session; ``seq`` is renumbered 0.. in list order."""
        with self.transaction():
            self.conn.execute("DELETE FROM segments WHERE session_id = ?", (sid,))
            self.conn.executemany(
                """INSERT INTO segments (session_id, seq, start_ms, end_ms, text, confidence, speaker, words)
                   VALUES (?,?,?,?,?,?,?,?)""",
                [
                    (
                        sid,
                        i,
                        int(s.start_ms),
                        int(s.end_ms),
                        s.text,
                        s.confidence,
                        s.speaker,
                        _dumps([_word_to_dict(w) for w in s.words]),
                    )
                    for i, s in enumerate(segments)
                ],
            )

    def list_segments(self, sid: str) -> list[Segment]:
        rows = self.conn.execute("SELECT * FROM segments WHERE session_id = ? ORDER BY seq", (sid,))
        return [row_to_segment(r) for r in rows]

    # --- speakers -----------------------------------------------------------------------------
    def upsert_speakers(self, sid: str, speakers: list[Speaker]) -> None:
        """Set the session's speakers. Existing display names are kept (a given name only fills
        an empty one); labels not in ``speakers`` are deleted."""
        with self.transaction():
            labels = [s.label for s in speakers]
            if labels:
                marks = ",".join("?" * len(labels))
                self.conn.execute(
                    f"DELETE FROM speakers WHERE session_id = ? AND label NOT IN ({marks})", [sid, *labels]
                )
            else:
                self.conn.execute("DELETE FROM speakers WHERE session_id = ?", (sid,))
            self.conn.executemany(
                """INSERT INTO speakers (session_id, label, display_name, total_ms) VALUES (?,?,?,?)
                   ON CONFLICT(session_id, label) DO UPDATE SET
                     total_ms = excluded.total_ms,
                     display_name = COALESCE(speakers.display_name, excluded.display_name)""",
                [(sid, s.label, s.display_name, int(s.total_ms)) for s in speakers],
            )

    def list_speakers(self, sid: str) -> list[Speaker]:
        rows = self.conn.execute("SELECT * FROM speakers WHERE session_id = ? ORDER BY label", (sid,))
        return [row_to_speaker(r) for r in rows]

    def rename_speaker(self, sid: str, label: str, name: str | None) -> None:
        """Set a speaker's display name (empty/None clears it). Raises LookupError for unknown labels."""
        value = name.strip() if name and name.strip() else None
        cur = self.conn.execute(
            "UPDATE speakers SET display_name = ? WHERE session_id = ? AND label = ?", (value, sid, label)
        )
        if cur.rowcount == 0:
            raise LookupError(f"speaker not found: {sid} {label}")

    # --- summaries ------------------------------------------------------------------------------
    def add_summary(
        self,
        sid: str,
        *,
        template: str,
        model: str,
        location: str = "local",
        markdown: str,
        speaker_names: dict[str, str] | None = None,
    ) -> Summary:
        """Store a new summary version (1, 2, ...).

        ``speaker_names`` is the label -> name mapping used in the transcript the summary was made
        from; it lets renamed speakers be substituted when the summary is shown (design §18).
        """
        with self.transaction():
            version = self.conn.execute(
                "SELECT COALESCE(MAX(version), 0) + 1 FROM summaries WHERE session_id = ?", (sid,)
            ).fetchone()[0]
            cur = self.conn.execute(
                """INSERT INTO summaries
                   (session_id, version, template, model, location, markdown, created_at, speaker_names)
                   VALUES (?,?,?,?,?,?,?,?)""",
                (
                    sid,
                    version,
                    template,
                    model,
                    location,
                    markdown,
                    now_iso(),
                    _dumps(dict(speaker_names)) if speaker_names is not None else None,
                ),
            )
            row = self.conn.execute("SELECT * FROM summaries WHERE id = ?", (cur.lastrowid,)).fetchone()
        return row_to_summary(row)

    def latest_summary(self, sid: str) -> Summary | None:
        row = self.conn.execute(
            "SELECT * FROM summaries WHERE session_id = ? ORDER BY version DESC LIMIT 1", (sid,)
        ).fetchone()
        return row_to_summary(row) if row else None

    def list_summaries(self, sid: str) -> list[Summary]:
        """All versions, oldest (version 1) first."""
        rows = self.conn.execute("SELECT * FROM summaries WHERE session_id = ? ORDER BY version", (sid,))
        return [row_to_summary(r) for r in rows]

    # --- jobs (state changes live in voicevault.jobs.queue) ----------------------------------------
    def get_job(self, job_id: int) -> Job | None:
        row = self.conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        return row_to_job(row) if row else None

    def list_jobs(self, sid: str | None = None) -> list[Job]:
        """Jobs of one session in step order, or of all sessions (oldest session first)."""
        if sid is not None:
            rows = self.conn.execute("SELECT * FROM jobs WHERE session_id = ? ORDER BY seq", (sid,))
        else:
            rows = self.conn.execute(
                """SELECT j.* FROM jobs j JOIN sessions s ON s.id = j.session_id
                   ORDER BY s.started_at, s.id, j.seq"""
            )
        return [row_to_job(r) for r in rows]

    # --- audit log (EXT-02: everything sent off this Mac) ----------------------------------------
    def add_audit(
        self,
        *,
        kind: str,
        destination: str,
        session_id: str | None = None,
        bytes: int | None = None,  # shadows the builtin on purpose: column name (design §13.3)
        sha256: str | None = None,
        detail: str | None = None,
    ) -> None:
        """Record one transfer (e.g. ``kind="audio_part"``, ``destination="colab:<vm>"``)."""
        self.conn.execute(
            """INSERT INTO audit_log (at, kind, destination, session_id, bytes, sha256, detail)
               VALUES (?,?,?,?,?,?,?)""",
            (now_iso(), kind, destination, session_id, bytes, sha256, detail),
        )

    def list_audit(self, *, session_id: str | None = None, limit: int = 100) -> list[dict]:
        """Newest entries first, as dicts of the ``audit_log`` columns (``id``, ``at``, ``kind``, ...)."""
        sql = "SELECT * FROM audit_log"
        params: list[Any] = []
        if session_id is not None:
            sql += " WHERE session_id = ?"
            params.append(session_id)
        sql += " ORDER BY id DESC LIMIT ?"
        params.append(int(limit))
        return [dict(r) for r in self.conn.execute(sql, params)]

    # --- Colab usage (design §15) -----------------------------------------------------------------
    def add_colab_vm(self, name: str, accelerator: str, opened_at: str, *, gpu: str | None = None) -> None:
        """Record a rented VM (``status='open'``). A second call for the same name starts it over."""
        self.conn.execute(
            """INSERT INTO colab_vm (name, accelerator, gpu, opened_at, status) VALUES (?,?,?,?,'open')
               ON CONFLICT(name) DO UPDATE SET accelerator = excluded.accelerator, gpu = excluded.gpu,
                 opened_at = excluded.opened_at, closed_at = NULL, rate = NULL, balance_open = NULL,
                 balance_close = NULL, status = 'open'""",
            (name, accelerator, gpu, opened_at),
        )

    def update_colab_vm(self, name: str, **fields: Any) -> bool:
        """Update columns of the VM row by name. Returns False if there is no such row."""
        bad = set(fields) - _COLAB_VM_UPDATABLE
        if bad:
            raise ValueError(f"cannot update colab_vm fields: {sorted(bad)}")
        if not fields:
            return self.get_colab_vm(name) is not None
        assignments = ", ".join(f"{k} = ?" for k in fields)
        cur = self.conn.execute(f"UPDATE colab_vm SET {assignments} WHERE name = ?", [*fields.values(), name])
        return cur.rowcount > 0

    def get_colab_vm(self, name: str) -> dict | None:
        row = self.conn.execute("SELECT * FROM colab_vm WHERE name = ?", (name,)).fetchone()
        return dict(row) if row else None

    def list_colab_vms(self, *, since: str | None = None, limit: int = 500, status: str | None = None) -> list[dict]:
        """VM rows, newest ``opened_at`` first. ``since``: only VMs in use at or after that time
        (still open, closed at/after it, or opened at/after it)."""
        sql = "SELECT * FROM colab_vm"
        params: list[Any] = []
        if status is not None:
            sql += " WHERE status = ?"
            params.append(status)
        rows = [dict(r) for r in self.conn.execute(sql, params)]
        rows.sort(key=lambda r: (_ts(r["opened_at"]), r["id"]), reverse=True)
        if since is not None:
            start = _ts(since)
            rows = [
                r
                for r in rows
                if r["closed_at"] is None or _ts(r["closed_at"]) >= start or _ts(r["opened_at"]) >= start
            ]
        return rows[: max(0, int(limit))]

    def add_colab_call(
        self,
        *,
        vm_name: str,
        session_id: str | None,
        func: str,
        started_at: str,
        seconds: float,
        ok: bool,
    ) -> None:
        self.conn.execute(
            """INSERT INTO colab_call (vm_name, session_id, func, started_at, seconds, ok)
               VALUES (?,?,?,?,?,?)""",
            (vm_name, session_id, func, started_at, max(0.0, float(seconds)), int(bool(ok))),
        )

    def list_colab_calls(self, *, vm_names: list[str] | None = None, session_id: str | None = None) -> list[dict]:
        """Remote calls in insertion order, optionally limited to some VMs and/or one session."""
        sql = "SELECT * FROM colab_call"
        where: list[str] = []
        params: list[Any] = []
        if vm_names is not None:
            if not vm_names:
                return []
            where.append(f"vm_name IN ({','.join('?' * len(vm_names))})")
            params += list(vm_names)
        if session_id is not None:
            where.append("session_id = ?")
            params.append(session_id)
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY id"
        rows = [dict(r) for r in self.conn.execute(sql, params)]
        for r in rows:
            r["ok"] = bool(r["ok"])
        return rows

    def add_colab_balance(
        self,
        *,
        balance: float | None,
        rate: float | None,
        active: int | None,
        source: str,
        at: str | None = None,
    ) -> None:
        """One snapshot of ``colab usage`` (``source``: vm_open | vm_close | ui | cli)."""
        self.conn.execute(
            "INSERT INTO colab_balance (at, balance, rate, active, source) VALUES (?,?,?,?,?)",
            (at or now_iso(), balance, rate, active, source),
        )

    def list_colab_balance(self, *, since: str | None = None, limit: int = 1000) -> list[dict]:
        """Balance snapshots, newest first."""
        rows = [dict(r) for r in self.conn.execute("SELECT * FROM colab_balance ORDER BY id DESC")]
        rows.sort(key=lambda r: (_ts(r["at"]), r["id"]), reverse=True)
        if since is not None:
            start = _ts(since)
            rows = [r for r in rows if _ts(r["at"]) >= start]
        return rows[: max(0, int(limit))]

    # --- questions about a recording (design §17) -------------------------------------------------
    def add_question(self, sid: str, question: str, location: str) -> QaMessage:
        """Register a question as ``pending``."""
        cur = self.conn.execute(
            """INSERT INTO qa_messages (session_id, question, state, location, created_at)
               VALUES (?,?,?,?,?)""",
            (sid, question, QaState.pending.value, location, now_iso()),
        )
        m = self.get_question(int(cur.lastrowid or 0))
        assert m is not None
        return m

    def get_question(self, qid: int) -> QaMessage | None:
        row = self.conn.execute("SELECT * FROM qa_messages WHERE id = ?", (qid,)).fetchone()
        return row_to_question(row) if row else None

    def list_questions(self, sid: str) -> list[QaMessage]:
        """The session's questions, oldest first."""
        rows = self.conn.execute("SELECT * FROM qa_messages WHERE session_id = ? ORDER BY id", (sid,))
        return [row_to_question(r) for r in rows]

    def next_pending_question(self) -> QaMessage | None:
        """The oldest ``pending`` question of any session."""
        row = self.conn.execute(
            "SELECT * FROM qa_messages WHERE state = ? ORDER BY id LIMIT 1", (QaState.pending.value,)
        ).fetchone()
        return row_to_question(row) if row else None

    def update_question(self, qid: int, **fields: Any) -> QaMessage | None:
        """Update columns by name; returns the updated question (None if it no longer exists)."""
        bad = set(fields) - _QA_UPDATABLE
        if bad:
            raise ValueError(f"cannot update qa_messages fields: {sorted(bad)}")
        if fields:
            values = [v.value if isinstance(v, QaState) else v for v in fields.values()]
            assignments = ", ".join(f"{k} = ?" for k in fields)
            self.conn.execute(f"UPDATE qa_messages SET {assignments} WHERE id = ?", [*values, qid])
        return self.get_question(qid)

    def claim_question(self, qid: int) -> bool:
        """``pending`` -> ``running``; False if the question is gone or no longer pending."""
        cur = self.conn.execute(
            "UPDATE qa_messages SET state = ? WHERE id = ? AND state = ?",
            (QaState.running.value, qid, QaState.pending.value),
        )
        return cur.rowcount > 0

    def delete_questions(self, sid: str) -> int:
        """Delete the session's questions except a ``running`` one. Returns how many were deleted."""
        cur = self.conn.execute(
            "DELETE FROM qa_messages WHERE session_id = ? AND state != ?", (sid, QaState.running.value)
        )
        return cur.rowcount

    def reset_running_questions(self) -> int:
        """``running`` -> ``pending`` (questions left by a runner that died; call while holding the runner lock)."""
        cur = self.conn.execute(
            "UPDATE qa_messages SET state = ? WHERE state = ?", (QaState.pending.value, QaState.running.value)
        )
        return cur.rowcount

    def cancel_running_questions(self, sid: str | None = None, *, error: str | None = None) -> int:
        """``running`` -> ``cancelled`` (of one session or all; for ``voicevault stop`` holding the runner lock)."""
        sql = "UPDATE qa_messages SET state = ?, error = ?, answered_at = ? WHERE state = ?"
        params: list[Any] = [QaState.cancelled.value, error, now_iso(), QaState.running.value]
        if sid is not None:
            sql += " AND session_id = ?"
            params.append(sid)
        return self.conn.execute(sql, params).rowcount


_QA_UPDATABLE = {"answer", "state", "location", "model", "error", "context_mode", "answered_at"}

_COLAB_VM_UPDATABLE = {
    "accelerator",
    "gpu",
    "opened_at",
    "closed_at",
    "rate",
    "balance_open",
    "balance_close",
    "status",
}


def _ts(value: str) -> float:
    """Epoch seconds of an ISO timestamp (0 for unparsable values), for ordering rows across offsets."""
    try:
        return parse_iso(value).timestamp()
    except (TypeError, ValueError):
        return 0.0


def open_repo(paths: Paths) -> Repository:
    """Ensure the data directory exists and open (and migrate) the database."""
    paths.ensure()
    return Repository(paths.db)
