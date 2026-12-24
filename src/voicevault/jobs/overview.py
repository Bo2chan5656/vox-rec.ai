"""What is being processed, what is waiting, and why (design §20). Reads the DB and ``run/runner.json`` only."""

from __future__ import annotations

import sqlite3
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from voicevault import launchd
from voicevault.db import row_to_job, row_to_session
from voicevault.ids import parse_iso
from voicevault.jobs import control, queue, runner
from voicevault.jobs.locations import resolve_location
from voicevault.models import Job, JobState, QaState, Session, SessionStatus, Step

if TYPE_CHECKING:
    from voicevault.config import Config
    from voicevault.db import Repository
    from voicevault.paths import Paths

Condition = Callable[["Config"], tuple[bool, str]]

ItemState = Literal["running", "waiting"]
ItemKind = Literal["new", "rerun", "refresh"]
WaitReason = Literal["colab", "retry", "interrupted", "power", "idle", "queue", "not_started"]


@dataclass
class QueueItem:
    """One recording that is being processed or waits for processing."""

    session_id: str
    title: str
    state: ItemState
    kind: ItemKind
    from_step: Step
    step: Step
    step_index: int
    step_total: int
    location: str
    progress: float = 0.0
    started_at: str | None = None
    queued_at: str | None = None
    position: int | None = None
    reason: WaitReason | None = None
    detail: str | None = None
    attempts: int = 0
    recorded_at: str | None = None  # start of the recording (tells untitled ones apart)
    blocked: bool = False  # the run condition holds this step back, whatever ``reason`` says first


@dataclass
class QueueOverview:
    runner_active: bool = False
    running: QueueItem | None = None
    waiting: list[QueueItem] = field(default_factory=list)
    question: dict | None = None
    questions_waiting: int = 0
    failed: int = 0
    stopped: int = 0
    can_start: bool = False
    blocked_by_condition: bool = False
    agent_installed: bool = False

    def items(self) -> dict[str, QueueItem]:
        """session id -> its item (running or waiting)."""
        found = {i.session_id: i for i in self.waiting}
        if self.running is not None:
            found[self.running.session_id] = self.running
        return found


# --- run condition ---------------------------------------------------------------------------

CONDITION_TTL_S = 10.0


class ConditionCache:
    """``runner.check_run_condition`` (runs ``pmset`` / ``ioreg``) at most once per ``ttl`` seconds."""

    def __init__(self, ttl: float = CONDITION_TTL_S, clock: Callable[[], float] = time.monotonic) -> None:
        self.ttl = ttl
        self.clock = clock
        self._lock = threading.Lock()  # concurrent requests wait for one check instead of each starting one
        self._key: tuple[str, float] | None = None
        self._at = 0.0
        self._value: tuple[bool, str] = (True, "")

    def __call__(self, cfg: Config) -> tuple[bool, str]:
        key = (cfg.run_condition, float(cfg.idle_minutes))
        with self._lock:
            if self._key != key or self.clock() - self._at >= self.ttl:
                self._value = runner.check_run_condition(cfg)
                self._key, self._at = key, self.clock()
            return self._value

    def clear(self) -> None:
        with self._lock:
            self._key = None


condition_cache = ConditionCache()


# --- reading the DB ----------------------------------------------------------------------------


@contextmanager
def _snapshot(conn: sqlite3.Connection) -> Iterator[None]:
    """One consistent view for several reads (a deferred transaction takes no write lock)."""
    if conn.in_transaction:
        yield
        return
    conn.execute("BEGIN")
    try:
        yield
    finally:
        conn.execute("COMMIT")


_OPEN_SESSIONS = "SELECT session_id FROM jobs WHERE state IN ('pending', 'running', 'failed', 'waiting_colab')"


@dataclass
class _Rows:
    runnable: list[Job]
    jobs: dict[str, list[Job]]  # session id -> its jobs by seq (sessions with unfinished work only)
    sessions: dict[str, Session]
    questions: dict[str, int]  # QaState -> how many (pending / running)
    question: dict | None  # the running question's recording
    statuses: dict[str, int]  # SessionStatus -> how many (failed / stopped)


def _has_running_rows(repo: Repository) -> bool:
    row = repo.conn.execute(
        """SELECT EXISTS (SELECT 1 FROM jobs WHERE state = 'running')
             OR EXISTS (SELECT 1 FROM qa_messages WHERE state = 'running')"""
    ).fetchone()
    return bool(row[0])


def _read(repo: Repository, *, runner_active: bool) -> _Rows:
    conn = repo.conn
    with _snapshot(conn):
        runnable = queue.runnable_jobs(repo, stale_running=not runner_active)
        jobs: dict[str, list[Job]] = {}
        sessions: dict[str, Session] = {}
        for row in conn.execute(f"SELECT * FROM jobs WHERE session_id IN ({_OPEN_SESSIONS}) ORDER BY session_id, seq"):
            jobs.setdefault(row["session_id"], []).append(row_to_job(row))
        for row in conn.execute(f"SELECT * FROM sessions WHERE id IN ({_OPEN_SESSIONS})"):
            sessions[row["id"]] = row_to_session(row)
        questions = {
            r["state"]: r["n"]
            for r in conn.execute(
                "SELECT state, COUNT(*) AS n FROM qa_messages WHERE state IN ('pending', 'running') GROUP BY state"
            )
        }
        question = None
        if questions.get(QaState.running.value):
            row = conn.execute(
                """SELECT s.id, s.title FROM qa_messages q JOIN sessions s ON s.id = q.session_id
                   WHERE q.state = 'running' ORDER BY q.id LIMIT 1"""
            ).fetchone()
            question = {"session_id": row["id"], "title": _title(row["title"])} if row else None
        statuses = {
            r["status"]: r["n"]
            for r in conn.execute(
                "SELECT status, COUNT(*) AS n FROM sessions WHERE status IN ('failed', 'stopped') GROUP BY status"
            )
        }
    return _Rows(runnable, jobs, sessions, questions, question, statuses)


# --- one recording -----------------------------------------------------------------------------


def _title(title: str | None) -> str:
    return (title or "").strip() or "（無題）"


_FINISHED = (JobState.done, JobState.skipped)


def _same_run(job: Job, since: str) -> bool:
    if job.queued_at is None:
        return False
    try:
        return parse_iso(job.queued_at) >= parse_iso(since)
    except ValueError:
        return job.queued_at >= since


def current_run(jobs: list[Job]) -> list[Job]:
    """The jobs of the run that is going on (design §20): queued with the first unfinished one or later.

    Rows without ``queued_at`` (from before v5) cannot tell: every job counts then. Unfinished jobs always
    belong to the run, since the runner will execute them too. ``skipped`` jobs never do.
    """
    jobs = sorted((j for j in jobs if j.state is not JobState.skipped), key=lambda j: j.seq)
    first = next((j for j in jobs if j.state not in _FINISHED), None)
    if first is None or first.queued_at is None:
        return jobs
    since = first.queued_at
    return [j for j in jobs if j.state not in _FINISHED or _same_run(j, since)]


def _kind(run: list[Job]) -> ItemKind:
    if all(j.step is Step.export for j in run):
        return "refresh"
    # Only the first step tells: a speaker rename during a first run sets rerun on the export row.
    return "rerun" if run[0].rerun else "new"


def _item(session: Session, jobs: list[Job], job: Job, state: ItemState, location: str) -> QueueItem:
    run = current_run(jobs)
    steps = [j.id for j in run]
    return QueueItem(
        session_id=session.id,
        title=_title(session.title),
        state=state,
        kind=_kind(run),
        from_step=run[0].step,
        step=job.step,
        step_index=steps.index(job.id) + 1,
        step_total=len(run),
        location=location,
        queued_at=job.queued_at,
        attempts=job.attempts,
        recorded_at=session.started_at,
    )


def _running_job(rows: _Rows, info: dict) -> Job | None:
    """The job the live runner executes: the one runner.json names, else the running row.

    (The runner marks the row first and writes the file right after.)
    """
    running = [j for jobs in rows.jobs.values() for j in jobs if j.state is JobState.running]
    named = next((j for j in running if j.id == info.get("job_id")), None)
    return named or (running[0] if running else None)


def _needs_condition(session: Session, job: Job, location: str) -> bool:
    """Whether the runner checks the run condition before this job (a heavy step on this Mac)."""
    if job.step is Step.diarize and not session.diarization_enabled:
        return False  # the runner only marks it skipped
    return location == "local" and job.step in runner.HEAVY_STEPS


def _reason(job: Job, *, blocked: bool, runner_active: bool, run_condition: str) -> WaitReason:
    if job.state is JobState.waiting_colab:
        return "colab"
    if job.state is JobState.failed:
        return "retry"
    if job.state is JobState.running:
        return "interrupted"
    if blocked:
        return "idle" if run_condition == "on_idle" else "power"
    return "queue" if runner_active else "not_started"


# --- queue_overview -----------------------------------------------------------------------------


def queue_overview(cfg: Config, repo: Repository, paths: Paths, *, condition: Condition | None = None) -> QueueOverview:
    """What the runner is doing and what waits for it, in the order it will be picked (design §20).

    Cheap enough to be polled: a few queries over jobs and sessions, and the run condition (external
    commands) only when a waiting heavy step on this Mac depends on it, cached for ``CONDITION_TTL_S``.
    ``condition`` replaces that check.
    """
    info = control.live_runner(paths)
    if info is None and _has_running_rows(repo):
        info = control.live_runner(paths)  # it may have started between the two looks
    active = info is not None
    rows = _read(repo, runner_active=active)

    result = QueueOverview(
        runner_active=active,
        questions_waiting=rows.questions.get(QaState.pending.value, 0),
        failed=rows.statuses.get(SessionStatus.failed.value, 0),
        stopped=rows.statuses.get(SessionStatus.stopped.value, 0),
        agent_installed=launchd.plist_path(launchd.RUNONCE_LABEL).exists(),
    )
    if info is not None:
        result.question = rows.question
        job = _running_job(rows, info)
        if job is not None:
            item = _item(rows.sessions[job.session_id], rows.jobs[job.session_id], job, "running", job.location)
            item.progress = job.progress
            item.started_at = job.started_at
            result.running = item
    else:  # left by an interrupted runner: the next one answers it
        result.questions_waiting += rows.questions.get(QaState.running.value, 0)

    ignore = info is not None and bool(info.get("ignore_conditions"))
    met: bool | None = True if ignore else None  # None: not checked yet
    for job in rows.runnable:
        session = rows.sessions[job.session_id]
        location = resolve_location(cfg, session, job.step)
        blocked = False
        if _needs_condition(session, job, location):
            if met is None:
                met = (condition or condition_cache)(cfg)[0]
            blocked = not met
        item = _item(session, rows.jobs[session.id], job, "waiting", location)
        item.position = len(result.waiting) + 1
        item.blocked = blocked
        item.reason = _reason(job, blocked=blocked, runner_active=active, run_condition=cfg.run_condition)
        if item.reason in ("retry", "colab"):
            item.detail = job.error
        result.waiting.append(item)

    result.blocked_by_condition = any(i.blocked for i in result.waiting)
    result.can_start = not active and bool(result.waiting or result.questions_waiting)
    return result
