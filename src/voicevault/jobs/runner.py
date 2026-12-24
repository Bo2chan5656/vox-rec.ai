"""Job runner: run-once, run conditions, step execution (owner: E; design §8).

``run_pending`` takes ``run/runner.lock`` (non-blocking flock), resets stale ``running`` jobs and then
executes pending steps one at a time inside ``system.prevent_sleep()``. Before every step the run
condition (JOB-03) is checked. Failures are recorded on the job (short message in the DB, full
traceback in ``logs/runner.log``) and never stop the loop: other sessions keep going.

Semantics fixed here (the design leaves them open):

- ``RunReport.processed``: sessions that reached ``done`` during this run.
- ``RunReport.failed``: sessions with a step that failed during this run.
- A job that failed in this run is not retried in the same run (the retry happens on the next run,
  until ``MAX_ATTEMPTS`` is exhausted); other sessions continue.

Colab (design §13.6): before each job its location is resolved (``jobs.locations.resolve_location``)
and recorded on the job. Colab jobs get ``ctx.colab`` (rents the run's VM on first use) and the
colab implementation from the registry. The run condition only gates *local* transcribe / diarize /
summarize; light steps and colab steps run regardless, and a session waiting for the condition does
not stop other sessions. ``ColabUnavailable`` puts the job in ``waiting_colab`` (or, once Colab has
been unavailable for ``processing.colab_fallback_hours``, runs it locally). The VM is returned as soon
as no colab work is left, and always at the end of the run.

Stopping (design §14): while ``run_pending`` holds the lock it keeps ``run/runner.json``
(``pid``, ``started_at``, ``ignore_conditions`` and the current ``session_id`` / ``job_id`` / ``step`` /
``location``) up to date and, in the main thread, turns SIGTERM into :class:`RunnerStopped` (a ``BaseException``, so the
steps' ``except Exception`` blocks do not swallow it). The interrupted job becomes ``cancelled``,
the loop ends, the Colab VM is returned and the lock released. ``jobs.control.request_stop`` sends
the signal.

Questions (design §17): pending questions about a recording are answered before pipeline jobs, at
the top of every loop iteration (so they are re-checked between steps) and regardless of the run
condition. Mac answers use the local LLM with ``qa.keep_alive``; Colab answers use the run's VM. After a
Colab answer the VM is kept for ``qa.colab_idle_minutes`` (the timer restarts with every Colab answer)
even when no other Colab work is left: pipeline steps in between keep it, and when nothing else is left
the runner waits for the next question (``runner.json`` carries ``qa_vm`` meanwhile). The wait ends on
``run/qa_release``, SIGTERM or the timeout, and the VM is returned; new pipeline jobs resume the normal
loop with the same VM. A question being answered when SIGTERM arrives becomes ``cancelled``.

Never log transcript, summary, question or answer text (log policy, OPS-05).
"""

from __future__ import annotations

import fcntl
import gc
import json
import logging
import os
import signal
import sys
import threading
import time
import traceback
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

from voicevault import system
from voicevault.db import Repository, open_repo
from voicevault.ids import parse_iso
from voicevault.jobs import queue
from voicevault.jobs.locations import COLAB_STEPS, resolve_location
from voicevault.log import setup_logging
from voicevault.models import Job, QaMessage, QaState, Session, SessionStatus, Step
from voicevault.notify import notify
from voicevault.paths import Paths, atomic_write_json
from voicevault.pipeline import registry
from voicevault.pipeline.context import StepContext

if TYPE_CHECKING:
    from voicevault.colab.session import ColabPool, ColabSession
    from voicevault.config import Config

log = logging.getLogger("voicevault.runner")

NOTIFY_TITLE = "VoiceVault"
WAITING_NOTIFY_INTERVAL_S = 6 * 3600
WAITING_MARKER = "waiting_notified"
PROGRESS_MIN_INTERVAL_S = 1.0
MAX_ERROR_CHARS = 300
COLAB_WAITING_SINCE = "colab_waiting_since"  # session.meta key: when this session started waiting for Colab
HEAVY_STEPS: tuple[Step, ...] = COLAB_STEPS  # steps gated by the run condition when they run locally
RUNNER_JSON = "runner.json"
STOPPED_NOTICE = "処理を停止しました"
QA_POLL_SECONDS = 2.0  # how often the idle wait for the next question looks at the DB
MAX_QA_RERUNS = 20  # run_pending takes the lock again for questions that came in while it was exiting


class RunnerStopped(BaseException):  # noqa: N818 - not an error: the user asked the runner to stop
    """Raised in the runner's main thread when SIGTERM arrives (``voicevault stop``, design §14)."""


@dataclass
class RunReport:
    processed: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    skipped_reason: str | None = None
    colab_used: bool = False  # a Colab VM was rented during this run
    stopped: bool = False  # the run was stopped by SIGTERM (design §14)
    questions: int = 0  # questions about a recording handled in this run (done or failed; design §17)


# --- run condition ---------------------------------------------------------------------------


def check_run_condition(cfg: Config) -> tuple[bool, str]:
    """Whether processing may start now (JOB-03). Returns ``(ok, Japanese reason)``."""
    cond = cfg.run_condition
    if cond == "immediate":
        return True, "すぐ処理する設定です"
    if cond == "on_power":
        if system.on_ac_power():
            return True, "電源に接続されています"
        return False, "電源に接続されていないため待機しています（電源につなぐと処理を始めます）"
    if cond == "on_idle":
        need = float(cfg.idle_minutes) * 60
        idle = system.idle_seconds()
        if idle is None:
            return True, "無操作時間を取得できないため処理します"
        if idle >= need:
            return True, f"{cfg.idle_minutes:g}分以上操作がありません"
        return False, f"操作中のため待機しています（{cfg.idle_minutes:g}分間操作がないと処理を始めます）"
    return True, f"未知の実行条件です（{cond}）。すぐ処理します"


# --- helpers ---------------------------------------------------------------------------------


def short_error(exc: BaseException) -> str:
    """One-line description of an exception, at most ``MAX_ERROR_CHARS`` characters."""
    msg = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
    text = f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__
    return text if len(text) <= MAX_ERROR_CHARS else text[: MAX_ERROR_CHARS - 1] + "…"


def make_progress_reporter(
    repo: Repository,
    job_id: int,
    *,
    min_interval: float = PROGRESS_MIN_INTERVAL_S,
    clock: Callable[[], float] = time.monotonic,
) -> Callable[[float], None]:
    """Progress callback that writes to the DB at most once per ``min_interval`` seconds.

    Best effort: DB errors are swallowed (progress must never fail a step). Thread-safe.
    """
    lock = threading.Lock()
    last = [-float("inf")]

    def report(value: float) -> None:
        with lock:
            now = clock()
            if now - last[0] < min_interval:
                return
            last[0] = now
        try:
            queue.set_progress(repo, job_id, value)
        except Exception as e:  # noqa: BLE001
            log.debug("progress update failed: %s", e)

    return report


def free_memory() -> None:
    """Release memory between steps (JOB-04): ``gc`` and, if torch is loaded, the MPS cache."""
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is None:
        return
    try:
        mps = getattr(torch, "mps", None)
        if mps is not None and torch.backends.mps.is_available():
            mps.empty_cache()
    except Exception as e:  # noqa: BLE001
        log.debug("torch.mps.empty_cache failed: %s", e)


@contextmanager
def _runner_lock(paths: Paths):
    """Non-blocking exclusive flock on ``run/runner.lock``; yields False if somebody else holds it."""
    paths.run.mkdir(parents=True, exist_ok=True)
    fd = os.open(paths.runner_lock, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def runner_json_path(paths: Paths) -> Path:
    return paths.run / RUNNER_JSON


def read_runner_json(paths: Paths) -> dict | None:
    """``run/runner.json`` as a dict, or None if missing / unreadable."""
    return _read_json(runner_json_path(paths))


def _read_json(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


class _RunnerStatus:
    """Writes ``run/runner.json`` while this process holds the runner lock (removed at the end)."""

    def __init__(self, paths: Paths, *, ignore_conditions: bool = False) -> None:
        self.path = runner_json_path(paths)
        self.data: dict = {
            "pid": os.getpid(),
            "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "ignore_conditions": bool(ignore_conditions),  # run-once --force (design §20)
            "session_id": None,
            "job_id": None,
            "step": None,
            "location": None,
        }
        self._write()

    def set(self, **fields: object) -> None:
        self.data.update(fields)
        self._write()

    def idle(self) -> None:
        self.set(session_id=None, job_id=None, step=None, location=None)

    def drop(self, key: str) -> None:
        """Remove a key (e.g. ``qa_vm`` once the VM is no longer kept for questions)."""
        if key in self.data:
            del self.data[key]
            self._write()

    def _write(self) -> None:
        try:
            atomic_write_json(self.path, self.data)
        except OSError as e:
            log.warning("could not write %s: %s", self.path.name, e)

    def remove(self) -> None:
        data = _read_json(self.path)
        if data is not None and data.get("pid") not in (None, os.getpid()):
            return
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass
        except OSError as e:
            log.warning("could not remove %s: %s", self.path.name, e)


class _StopSignal:
    """SIGTERM -> :class:`RunnerStopped`, raised at most once and only while armed.

    Installed only in the main thread (``signal.signal`` is not allowed elsewhere). While not armed
    (before the loop, inside :meth:`shield`, during the final clean-up) a SIGTERM is only recorded and
    the loop raises it at its next check, so closing the Colab VM is never cut short. The handler does
    not log (logging from a signal handler can deadlock on the handler's lock).
    """

    def __init__(self) -> None:
        self.armed = False
        self.requested = False
        self.raised = False
        self._previous: object = None
        self._installed = False

    def install(self) -> None:
        if threading.current_thread() is not threading.main_thread():
            return
        try:
            self._previous = signal.signal(signal.SIGTERM, self._handler)
            self._installed = True
        except (ValueError, OSError) as e:  # e.g. an embedded interpreter
            log.debug("SIGTERM handler not installed: %s", e)

    def restore(self) -> None:
        if not self._installed:
            return
        self._installed = False
        try:
            signal.signal(signal.SIGTERM, self._previous if self._previous is not None else signal.SIG_DFL)  # type: ignore[arg-type]
        except (ValueError, OSError, TypeError):
            pass

    def _handler(self, signum: int, frame: object) -> None:
        self.requested = True
        if self.armed and not self.raised:
            self.raised = True
            self.armed = False
            raise RunnerStopped()

    def check(self) -> None:
        """Raise a stop that arrived while the signal was not armed."""
        if self.requested and not self.raised:
            self.raised = True
            self.armed = False
            raise RunnerStopped()

    @contextmanager
    def shield(self) -> Iterator[None]:
        """Defer a SIGTERM until the block is done (it is raised right after, if armed before)."""
        was = self.armed
        self.armed = False
        try:
            yield
        finally:
            self.armed = was and not self.raised
        if was:
            self.check()


def _session_label(session: Session) -> str:
    if session.title:
        return session.title
    try:
        return parse_iso(session.started_at).strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return session.id


def _safe_notify(message: str) -> None:
    try:
        notify(NOTIFY_TITLE, message)
    except Exception as e:  # noqa: BLE001
        log.warning("notification failed: %s", e)


def notify_waiting(paths: Paths, reason: str, *, now: Callable[[], float] = time.time) -> bool:
    """Tell the user work is waiting for the run condition, at most once per 6 h (marker file in ``run/``)."""
    marker = paths.run / WAITING_MARKER
    try:
        if marker.exists() and now() - marker.stat().st_mtime < WAITING_NOTIFY_INTERVAL_S:
            return False
    except OSError:
        pass
    _safe_notify(f"処理待ちがあります：{reason}")
    try:
        paths.run.mkdir(parents=True, exist_ok=True)
        marker.write_text(datetime.now().astimezone().isoformat(timespec="seconds") + "\n", encoding="utf-8")
    except OSError as e:
        log.warning("could not write notify marker: %s", e)
    return True


def _pick_next(repo: Repository, session_id: str | None, blocked: set[str]) -> tuple[Session, Job] | None:
    """``next_pending`` that skips sessions that already failed in this run."""
    if session_id is not None:
        return None if session_id in blocked else queue.next_pending(repo, session_id=session_id)
    item = queue.next_pending(repo)
    if item is None or item[0].id not in blocked:
        return item
    rows = repo.conn.execute(
        """SELECT DISTINCT j.session_id, s.started_at FROM jobs j JOIN sessions s ON s.id = j.session_id
           WHERE j.state IN ('pending', 'failed', 'waiting_colab') ORDER BY s.started_at, s.id"""
    ).fetchall()
    for row in rows:
        sid = row["session_id"]
        if sid in blocked:
            continue
        item = queue.next_pending(repo, session_id=sid)
        if item is not None:
            return item
    return None


# --- run_pending -----------------------------------------------------------------------------


def run_pending(cfg: Config, *, session_id: str | None = None, ignore_conditions: bool = False) -> RunReport:
    """Take run/runner.lock (non-blocking; else skipped_reason="already_running") and process jobs.

    Questions registered while the run was ending (their own runner found the lock still taken) are
    picked up by taking the lock again (at most ``MAX_QA_RERUNS`` times).
    """
    paths = Paths.from_config(cfg).ensure()
    setup_logging(paths, "runner")
    report = RunReport()
    for attempt in range(MAX_QA_RERUNS + 1):
        with _runner_lock(paths) as got:
            if not got:
                if attempt == 0:
                    log.info("another runner is active; exiting")
                    report.skipped_reason = "already_running"
                return report  # on a rerun the other runner answers the question
            stop = _StopSignal()
            stop.install()
            status = _RunnerStatus(paths, ignore_conditions=ignore_conditions)
            try:
                repo = open_repo(paths)
                try:
                    _loop(cfg, repo, paths, report, session_id, ignore_conditions, stop=stop, status=status)
                finally:
                    repo.close()
            finally:
                status.remove()
                stop.restore()
        if report.stopped or not _questions_pending(paths):
            break
        log.info("questions arrived while the runner was ending; taking the lock again")
    return report


def _questions_pending(paths: Paths) -> bool:
    try:
        repo = open_repo(paths)
    except Exception as e:  # noqa: BLE001
        log.warning("could not check for pending questions: %s", e)
        return False
    try:
        return repo.next_pending_question() is not None
    finally:
        repo.close()


def _loop(
    cfg: Config,
    repo: Repository,
    paths: Paths,
    report: RunReport,
    session_id: str | None,
    ignore_conditions: bool,
    *,
    stop: _StopSignal | None = None,
    status: _RunnerStatus | None = None,
) -> None:
    reset = queue.reset_stale_running(repo)
    if reset:
        log.info("reset %d stale running job(s)", reset)
    qreset = repo.reset_running_questions()
    if qreset:
        log.info("reset %d stale running question(s)", qreset)
    run = _Run(cfg, repo, paths, report, session_id, ignore_conditions)
    run.stop = stop or _StopSignal()
    run.status = status
    try:
        with system.prevent_sleep():
            run.stop.armed = not run.stop.raised
            while True:
                run.stop.check()
                _answer_questions(run)  # before pipeline jobs, and again between steps
                item = _pick_next(repo, session_id, run.blocked)
                if item is None:
                    if _qa_idle_wait(run):
                        continue  # a new question or new pipeline work: same VM
                    break
                session, job = item

                if job.step is Step.diarize and not session.diarization_enabled:
                    queue.mark_skipped(repo, job.id)  # also handles a waiting_colab diarize job
                    log.info("session %s: diarize skipped (diarization disabled)", session.id)
                    _after_step(run, session.id)
                    run.close_colab_if_idle()
                    continue

                location = resolve_location(cfg, session, job.step)
                queue.set_job_location(repo, job.id, location)
                if location == "local" and job.step in HEAVY_STEPS and not run.condition_ok():
                    run.blocked.add(session.id)  # this session waits; others (light / colab steps) go on
                    run.close_colab_if_idle()
                    continue

                run.current = job
                _run_step(run, session, job, location)
                run.current = None
                if run.status is not None:
                    run.status.idle()
                free_memory()
                run.close_colab_if_idle()
    except RunnerStopped:
        _on_stopped(run)
    finally:
        run.stop.armed = False  # from here on a SIGTERM must not cut the clean-up short
        _end_qa_wait(run)
        run.colab.close("end of run")
        if report.colab_used:
            log.info("colab: VM time in this run %.1fs", run.colab.total_seconds)
    if run.condition_reason is not None:
        report.skipped_reason = run.condition_reason
        notify_waiting(paths, run.condition_reason)


def _make_colab_pool(cfg: Config, paths: Paths) -> ColabPool:
    """Factory for the run's Colab pool (patched in tests). The colab package is imported lazily."""
    from voicevault.colab.session import ColabPool

    return ColabPool(cfg, paths)


def _now() -> datetime:
    """Current aware local time (patched in tests to move the clock)."""
    return datetime.now().astimezone()


def _monotonic() -> float:
    """Clock of the question VM's idle timer (patched in tests)."""
    return time.monotonic()


def _qa_sleep(seconds: float) -> None:
    """Sleep of the idle wait for the next question (patched in tests)."""
    time.sleep(seconds)


class _ColabHolder:
    """The run's Colab pool, created lazily on the first colab ``ctx.colab()`` call.

    After :meth:`close` (no colab work left) a later ``get`` creates a fresh pool, so the VM is not
    billed while idle. Once Colab turned out to be unavailable, ``get`` keeps raising that error for
    the rest of the run (no repeated allocation attempts).
    """

    def __init__(self, cfg: Config, paths: Paths, report: RunReport) -> None:
        self._cfg = cfg
        self._paths = paths
        self._report = report
        self.pool: ColabPool | None = None
        self.unavailable: Exception | None = None
        self._opened_at: float | None = None
        self.total_seconds = 0.0
        self.accelerator: str | None = None  # of the VM in use (for runner.json's qa_vm)

    @property
    def active(self) -> bool:
        return self.pool is not None

    def get(self) -> ColabSession:
        from voicevault.colab.errors import ColabUnavailable

        if self.unavailable is not None:
            raise self.unavailable
        if self.pool is None:
            self.pool = _make_colab_pool(self._cfg, self._paths)
        try:
            session = self.pool.get()
        except ColabUnavailable as e:
            self.unavailable = e
            raise
        self.accelerator = getattr(session, "accelerator", None)
        if self._opened_at is None:
            self._opened_at = time.monotonic()
            self._report.colab_used = True
            log.info("colab: VM opened (%s, %s)", getattr(session, "name", "?"), getattr(session, "accelerator", "?"))
        return session

    def mark_unavailable(self, exc: Exception) -> None:
        """Colab became unusable (raised inside a step): stop using it for the rest of the run."""
        self.unavailable = exc
        self.close("colab unavailable")

    def close(self, why: str) -> None:
        pool, self.pool = self.pool, None
        if pool is None:
            return
        try:
            pool.close()
        except Exception as e:  # noqa: BLE001 - closing must never break the runner
            log.warning("colab: closing the pool failed: %s", e)
        if self._opened_at is not None:
            spent = time.monotonic() - self._opened_at
            self.total_seconds += spent
            self._opened_at = None
            log.info("colab: VM closed (%s) after %.1fs", why, spent)


class _Run:
    """State of one ``run_pending`` invocation."""

    def __init__(
        self,
        cfg: Config,
        repo: Repository,
        paths: Paths,
        report: RunReport,
        session_id: str | None,
        ignore_conditions: bool,
    ) -> None:
        self.cfg = cfg
        self.repo = repo
        self.paths = paths
        self.report = report
        self.session_id = session_id
        self.ignore_conditions = ignore_conditions
        self.blocked: set[str] = set()  # sessions not processed further in this run
        self.worked: set[str] = set()  # sessions with a finished step other than export in this run
        self.colab = _ColabHolder(cfg, paths, report)
        self.condition_reason: str | None = None
        self.colab_wait_notified = False
        self.fallback_notified = False
        self.stop = _StopSignal()
        self.status: _RunnerStatus | None = None
        self.current: Job | None = None  # the job being started / executed (cancelled on SIGTERM)
        self.current_question: int | None = None  # the question being answered (cancelled on SIGTERM)
        self.qa_hold_until: float | None = None  # _monotonic() until which the VM is kept for questions
        self.qa_seen: set[int] = set()  # questions handled in this run (never twice)
        self.qa_waiting = False  # runner.json carries qa_vm
        self.qa_shown_until: float | None = None  # qa_hold_until as written to runner.json

    def condition_ok(self) -> bool:
        """Run condition for a local heavy step (always true with ``ignore_conditions``)."""
        if self.ignore_conditions:
            return True
        ok, reason = check_run_condition(self.cfg)
        if not ok:
            log.info("run condition not met: %s", reason)
            self.condition_reason = reason
        return ok

    def qa_holding(self) -> bool:
        """The VM is still kept for the next question (``qa.colab_idle_minutes`` after a Colab answer)."""
        return self.qa_hold_until is not None and _monotonic() < self.qa_hold_until

    def close_colab_if_idle(self) -> None:
        with self.stop.shield():  # returning the VM is never interrupted by a stop
            if self.colab.active and not _colab_work_remains(self) and not self.qa_holding():
                self.colab.close("no colab work left")
                self.qa_hold_until = None
                _end_qa_wait(self)

    def set_status(self, **fields: object) -> None:
        if self.status is not None:
            self.status.set(**fields)


def _colab_work_remains(run: _Run) -> bool:
    """Whether a session not blocked in this run still has a job that would run on Colab.

    Counts pending / waiting_colab / retryable failed jobs of the colab-capable steps whose resolved
    location is colab, unless an earlier step of the session failed for good, and pending questions
    to be answered on Colab.
    """
    row = run.repo.conn.execute(
        "SELECT 1 FROM qa_messages WHERE state = 'pending' AND location = 'colab' LIMIT 1"
    ).fetchone()
    if row is not None and run.colab.unavailable is None:
        return True
    sql = """
        SELECT DISTINCT j.session_id, j.step FROM jobs j
        WHERE (j.state IN ('pending', 'waiting_colab') OR (j.state = 'failed' AND j.attempts < ?))
          AND j.step IN ({steps})
          AND NOT EXISTS (SELECT 1 FROM jobs p WHERE p.session_id = j.session_id AND p.seq < j.seq
                          AND ((p.state = 'failed' AND p.attempts >= ?) OR p.state = 'cancelled'))
    """.format(steps=", ".join("?" for _ in COLAB_STEPS))
    params: list[object] = [queue.MAX_ATTEMPTS, *[s.value for s in COLAB_STEPS], queue.MAX_ATTEMPTS]
    if run.session_id is not None:
        sql += " AND j.session_id = ?"
        params.append(run.session_id)
    sessions: dict[str, Session | None] = {}
    for row in run.repo.conn.execute(sql, params).fetchall():
        sid = row["session_id"]
        if sid in run.blocked:
            continue
        if sid not in sessions:
            sessions[sid] = run.repo.get_session(sid)
        session = sessions[sid]
        step = Step(row["step"])
        if session is None or (step is Step.diarize and not session.diarization_enabled):
            continue
        if resolve_location(run.cfg, session, step) == "colab":
            return True
    return False


def _run_step(run: _Run, session: Session, job: Job, location: str) -> None:
    if not queue.mark_running(run.repo, job.id):
        # e.g. cancelled by `voicevault stop` after next_pending picked it
        log.info("session %s: step %s is no longer runnable; not started", session.id, job.step.value)
        return
    run.set_status(session_id=session.id, job_id=job.id, step=job.step.value, location=location)
    _execute(run, session, job, location)


def _on_stopped(run: _Run) -> None:
    """SIGTERM arrived: cancel the job or question in progress (other sessions keep theirs) and notify."""
    run.report.stopped = True
    qid = run.current_question
    if qid is not None:
        from voicevault.qa import service as qa_service

        try:
            qa_service.mark_cancelled(run.repo, qid)
        except Exception as e:  # noqa: BLE001 - reset to pending by the next runner at worst
            log.warning("could not mark question %s cancelled: %s", qid, e)
        log.warning("stopped by request: question %s cancelled", qid)
        run.current_question = None
    job = run.current
    if job is not None:
        try:
            queue.mark_cancelled(run.repo, job.id, queue.STOP_REASON)
        except Exception as e:  # noqa: BLE001 - the controller cancels it under the lock anyway
            log.warning("could not mark job %s cancelled: %s", job.id, e)
        log.warning("stopped by request: session %s, step %s cancelled", job.session_id, job.step.value)
    elif qid is None:
        log.warning("stopped by request (between jobs)")
    run.current = None
    _safe_notify(STOPPED_NOTICE)


def _execute(run: _Run, session: Session, job: Job, location: str) -> None:
    """Run the (already ``running``) job at ``location`` and record the outcome."""
    from voicevault.colab.errors import ColabUnavailable

    repo = run.repo
    sid, step = session.id, job.step
    fresh = repo.get_session(sid) or session
    ctx = StepContext(
        session=fresh,
        repo=repo,
        paths=run.paths,
        config=run.cfg,
        log=logging.getLogger(f"voicevault.step.{step.value}"),
        progress=make_progress_reporter(repo, job.id),
        colab=run.colab.get if location == "colab" else None,
    )
    started = time.monotonic()
    log.info("session %s: step %s start (%s, attempt %d)", sid, step.value, location, job.attempts + 1)
    try:
        # local keeps the one-argument call (other tests patch get_step with a single parameter)
        fn = registry.get_step(step, "colab") if location == "colab" else registry.get_step(step)
        fn(ctx)
    except Exception as e:  # noqa: BLE001 - any step failure is recorded, never fatal to the runner
        if location == "colab" and isinstance(e, ColabUnavailable):
            _on_colab_unavailable(run, fresh, job, e)
            return
        log.error("session %s: step %s failed:\n%s", sid, step.value, traceback.format_exc())
        queue.mark_failed(repo, job.id, short_error(e))
        run.blocked.add(sid)
        if sid not in run.report.failed:
            run.report.failed.append(sid)
        updated = repo.get_job(job.id)
        retry = updated is not None and updated.attempts < queue.MAX_ATTEMPTS
        tail = "あとで再試行します" if retry else "再試行の上限に達しました"
        _safe_notify(f"処理に失敗しました（{step.value}）：{short_error(e)}。{tail}")
        return
    queue.mark_done(repo, job.id)
    log.info("session %s: step %s done (%s) in %.1fs", sid, step.value, location, time.monotonic() - started)
    if location == "colab":
        _clear_colab_waiting(repo, sid)
    if step is not Step.export:
        run.worked.add(sid)
    _after_step(run, sid)


def _colab_message(exc: BaseException) -> str:
    text = str(exc).strip()
    text = text.splitlines()[0] if text else type(exc).__name__
    return text if len(text) <= 200 else text[:199] + "…"


def _colab_waiting_since(repo: Repository, session: Session) -> datetime:
    """When the session started waiting for Colab; stored as now if not yet set (or unreadable)."""
    meta = dict(session.meta or {})
    value = meta.get(COLAB_WAITING_SINCE)
    if isinstance(value, str):
        try:
            return parse_iso(value)
        except ValueError:
            pass
    now = _now()
    meta[COLAB_WAITING_SINCE] = now.isoformat(timespec="seconds")
    repo.update_session(session.id, meta=meta)
    return now


def _clear_colab_waiting(repo: Repository, sid: str) -> None:
    session = repo.get_session(sid)
    if session is None or COLAB_WAITING_SINCE not in (session.meta or {}):
        return
    meta = {k: v for k, v in session.meta.items() if k != COLAB_WAITING_SINCE}
    repo.update_session(sid, meta=meta)


def _on_colab_unavailable(run: _Run, session: Session, job: Job, exc: Exception) -> None:
    """Colab cannot be used: fall back to local after ``colab_fallback_hours``, otherwise wait."""
    repo, sid, step = run.repo, session.id, job.step
    msg = _colab_message(exc)
    log.warning("session %s: step %s: colab unavailable: %s", sid, step.value, msg)
    with run.stop.shield():
        run.colab.mark_unavailable(exc)  # stop using Colab for the rest of this run
    since = _colab_waiting_since(repo, repo.get_session(sid) or session)
    hours = float(run.cfg.processing.colab_fallback_hours or 0)
    if hours > 0 and _now() - since >= timedelta(hours=hours):
        if not run.condition_ok():
            queue.mark_waiting_colab(
                repo, job.id, f"Colab を使えないため Mac で処理する予定です：{run.condition_reason}"
            )
            run.blocked.add(sid)
            return
        log.info(
            "session %s: step %s: colab unavailable since %s (>= %gh); running locally",
            sid,
            step.value,
            since.isoformat(timespec="seconds"),
            hours,
        )
        if not run.fallback_notified:
            run.fallback_notified = True
            _safe_notify("Colab を使えない状態が続いたため、Mac で処理します")
        queue.set_job_location(repo, job.id, "local")
        run.set_status(location="local")
        _execute(run, session, job, "local")
        return
    queue.mark_waiting_colab(repo, job.id, f"Colab を使えないため待機中：{msg}")
    run.blocked.add(sid)
    if not run.colab_wait_notified:
        run.colab_wait_notified = True
        _safe_notify(f"Colab を使えないため待機しています：{msg}")


def _after_step(run: _Run, sid: str) -> None:
    session = run.repo.get_session(sid)
    if session is None or session.status is not SessionStatus.done:
        return
    if COLAB_WAITING_SINCE in (session.meta or {}):
        _clear_colab_waiting(run.repo, sid)  # finished (e.g. via the local fallback): start afresh next time
    if sid not in run.report.processed:
        run.report.processed.append(sid)
        if sid in run.worked or not _is_export_refresh(run.repo, sid):
            _safe_notify(f"要約ができました：{_session_label(session)}")


def _is_export_refresh(repo: Repository, sid: str) -> bool:
    """True if the export was a repeat (after a speaker rename or merge): there is no new summary to announce."""
    return any(j.step is Step.export and j.rerun for j in repo.list_jobs(sid))


# --- questions about a recording (design §17) ------------------------------------------------------


def _answer_questions(run: _Run) -> int:
    """Answer every pending question, oldest first (new ones are looked up after each answer)."""
    from voicevault.qa import service as qa_service

    handled = 0
    while True:
        run.stop.check()
        m = _next_question(run)
        if m is None:
            return handled
        run.qa_seen.add(m.id)
        if not run.repo.claim_question(m.id):
            continue  # deleted or taken meanwhile
        run.current_question = m.id
        run.set_status(session_id=m.session_id, job_id=None, step=qa_service.QA_STEP, location=m.location)
        started = time.monotonic()
        try:
            if m.location == "colab":
                _answer_on_colab(run, m.id, m.session_id)
            else:
                client, model = qa_service.local_client(run.cfg)
                qa_service.answer_pending(run.cfg, run.repo, m.id, client, location="local", model=model)
        except Exception as e:  # noqa: BLE001 - never leave a question running; the loop goes on
            log.error("question %d failed unexpectedly:\n%s", m.id, traceback.format_exc())
            try:
                qa_service.mark_failed(run.repo, m.id, f"回答の作成中にエラーが起きました（{type(e).__name__}）。")
            except Exception:  # noqa: BLE001
                log.exception("could not mark question %d failed", m.id)
        run.current_question = None
        if run.status is not None:
            run.status.idle()
        handled += 1
        run.report.questions += 1
        log.info("question %d (session %s, %s) handled in %.1fs", m.id, m.session_id, m.location,
                 time.monotonic() - started)  # fmt: skip
        run.close_colab_if_idle()


def _next_question(run: _Run) -> QaMessage | None:
    """The oldest pending question not yet handled in this run."""
    rows = run.repo.conn.execute("SELECT id FROM qa_messages WHERE state = 'pending' ORDER BY id").fetchall()
    for row in rows:
        if row["id"] not in run.qa_seen:
            return run.repo.get_question(row["id"])
    return None


def _answer_on_colab(run: _Run, qid: int, sid: str) -> None:
    """Answer on the run's VM: ``llm_setup`` once per VM, then Ollama through the transport."""
    from voicevault.colab import steps as colab_steps
    from voicevault.colab.errors import ColabError, ColabUnavailable
    from voicevault.qa import service as qa_service

    cfg = run.cfg
    try:
        vm = run.colab.get()
    except ColabUnavailable as e:
        log.warning("question %d: colab unavailable: %s", qid, _colab_message(e))
        qa_service.mark_failed(run.repo, qid, qa_service.MSG_COLAB_UNAVAILABLE)
        return
    vm_llm = None
    try:
        vm_llm = colab_steps.prepare_llm(
            cfg, vm, session_id=sid, tmp_dir=run.paths.run, llm_settings={"keep_alive": cfg.qa.keep_alive}
        )
        result = qa_service.answer_pending(
            cfg,
            run.repo,
            qid,
            vm_llm.client,
            location="colab",
            model=vm_llm.model,
            num_ctx=cfg.colab.llm.num_ctx,
        )
    except ColabUnavailable as e:
        log.warning("question %d: colab became unavailable: %s", qid, _colab_message(e))
        with run.stop.shield():
            run.colab.mark_unavailable(e)
        qa_service.mark_failed(run.repo, qid, qa_service.MSG_COLAB_UNAVAILABLE)
        return
    except ColabError as e:  # llm_setup failed (RemoteError, timeout, ...); answer_pending fails on its own
        log.warning("question %d: colab error: %s", qid, type(e).__name__)
        qa_service.mark_failed(run.repo, qid, _colab_message(e))
        return
    if result.state is not QaState.done:
        if vm_llm is not None:
            vm_llm.forget()  # Ollama may have died: set it up again for the next question
        return
    idle_s = max(0.0, float(cfg.qa.colab_idle_minutes or 0) * 60)
    run.qa_hold_until = _monotonic() + idle_s if idle_s > 0 else None


def _qa_idle_wait(run: _Run) -> bool:
    """Nothing left to do: keep the VM for the next question until the idle timer runs out.

    Returns True when there is something to do again (a question, or pipeline work: the VM stays),
    False when the wait ends (timeout, ``run/qa_release``) or there was nothing to wait for. SIGTERM
    raises :class:`RunnerStopped` from the sleep. The VM itself is returned by the caller's ``finally``.
    """
    from voicevault.qa import service as qa_service

    if not run.colab.active or not run.qa_holding():
        _end_qa_wait(run)
        return False
    release = qa_service.release_path(run.paths)
    if not run.qa_waiting:
        release.unlink(missing_ok=True)  # a request from before this wait does not count
        run.qa_waiting = True
        _set_qa_vm(run)
        log.info("colab: keeping the VM for questions (%.0fs left)", (run.qa_hold_until or 0) - _monotonic())
    while True:
        run.stop.check()
        if release.exists():
            log.info("colab: release of the question VM requested")
            _end_qa_wait(run)
            return False
        if _next_question(run) is not None:
            return True
        if _pick_next(run.repo, run.session_id, run.blocked) is not None:
            log.info("colab: new pipeline work while keeping the VM for questions")
            _end_qa_wait(run)
            return True
        remaining = (run.qa_hold_until or 0) - _monotonic()
        if remaining <= 0:
            log.info("colab: no question within %g min; returning the VM", run.cfg.qa.colab_idle_minutes)
            _end_qa_wait(run)
            return False
        if run.qa_hold_until != run.qa_shown_until:  # a new answer restarted the timer
            _set_qa_vm(run)
        _qa_sleep(min(QA_POLL_SECONDS, remaining))


def _set_qa_vm(run: _Run) -> None:
    run.qa_shown_until = run.qa_hold_until
    accelerator = run.colab.accelerator
    left = max(0.0, (run.qa_hold_until or 0) - _monotonic())
    idle_until = (_now() + timedelta(seconds=left)).isoformat(timespec="seconds")
    run.set_status(qa_vm={"accelerator": accelerator, "idle_until": idle_until})


def _end_qa_wait(run: _Run) -> None:
    """Leave the idle wait: ``qa_vm`` goes from runner.json and a pending release request is consumed."""
    if not run.qa_waiting:
        return
    run.qa_waiting = False
    if run.status is not None:
        run.status.drop("qa_vm")
    try:
        from voicevault.qa import service as qa_service

        qa_service.release_path(run.paths).unlink(missing_ok=True)
    except OSError as e:
        log.warning("could not remove the release request: %s", e)


# --- run_once --------------------------------------------------------------------------------


def run_once(cfg: Config, *, ingest: bool = True, ignore_conditions: bool = False) -> RunReport:
    """Import -> recover_orphans -> run_pending.

    ``ignore_conditions`` is an extension of the design signature (used by ``run-once --force``).
    Errors in the import and recovery stages (including ``NotImplementedError``) are logged and
    do not stop pending jobs from being processed.
    """
    paths = Paths.from_config(cfg).ensure()
    setup_logging(paths, "runner")
    repo = open_repo(paths)
    try:
        if ingest:
            try:
                from voicevault.ingest import scan

                rep = scan.import_from_mounted_devices(cfg, repo, paths)
                log.info(
                    "ingest: %d session(s), %d file(s) imported, %d skipped, %d error(s)",
                    len(getattr(rep, "sessions", []) or []),
                    getattr(rep, "files_imported", 0),
                    getattr(rep, "files_skipped", 0),
                    len(getattr(rep, "errors", []) or []),
                )
            except Exception:  # noqa: BLE001
                log.exception("ingest failed")
        try:
            from voicevault.recorder import sessionize

            recovered = sessionize.recover_orphans(cfg, repo, paths, spawn=False)  # we run the jobs below
            if recovered:
                log.info("recovered %d orphaned recording(s)", len(recovered))
        except Exception:  # noqa: BLE001
            log.exception("recover_orphans failed")
    finally:
        repo.close()
    return run_pending(cfg, ignore_conditions=ignore_conditions)


__all__ = [
    "RUNNER_JSON",
    "RunReport",
    "RunnerStopped",
    "check_run_condition",
    "free_memory",
    "make_progress_reporter",
    "notify_waiting",
    "read_runner_json",
    "run_once",
    "runner_json_path",
    "run_pending",
    "short_error",
]
