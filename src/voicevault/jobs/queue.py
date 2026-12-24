"""Job registration and state transitions (design §8). DB operations only; no step execution.

Every session that is queued has exactly one ``jobs`` row per step in :data:`STEP_ORDER`
(``seq`` = index in STEP_ORDER). Steps excluded by :func:`plan_steps` (``diarize`` when the
session's diarization is disabled) are stored directly as ``skipped`` by :func:`enqueue_session`,
so the runner never has to decide that itself.

State changes (``mark_*``, :func:`reset_stale_running`, :func:`enqueue_session`) call
:func:`refresh_session_status` themselves, so ``sessions.status`` always follows the jobs.

``mark_done`` / ``mark_failed`` only apply to a job that is currently ``running``. If the job
was re-queued (reset to ``pending``) while a runner was executing it, that runner's late
result is ignored and the step simply runs again.
"""

from __future__ import annotations

from voicevault.db import Repository, row_to_job, row_to_session
from voicevault.ids import now_iso
from voicevault.models import Job, JobState, Session, SessionStatus, Step

STEP_ORDER: list[Step] = [
    Step.preprocess,
    Step.transcribe,
    Step.diarize,
    Step.assign,
    Step.summarize,
    Step.export,
]

MAX_ATTEMPTS = 3

_STEP_STATUS: dict[Step, SessionStatus] = {
    Step.preprocess: SessionStatus.preprocessing,
    Step.transcribe: SessionStatus.transcribing,
    Step.diarize: SessionStatus.diarizing,
    Step.assign: SessionStatus.diarizing,
    Step.summarize: SessionStatus.summarizing,
    Step.export: SessionStatus.summarizing,
}

_FINISHED = (JobState.done.value, JobState.skipped.value)
_NEVER_STARTED = (JobState.pending.value, JobState.skipped.value)


def plan_steps(session: Session) -> list[Step]:
    """Steps that will actually run for ``session`` (STEP_ORDER minus diarize if disabled)."""
    return [s for s in STEP_ORDER if not (s is Step.diarize and not session.diarization_enabled)]


def session_status_for_step(step: Step) -> SessionStatus:
    return _STEP_STATUS[Step(step)]


def _get_session(repo: Repository, session_id: str) -> Session:
    session = repo.get_session(session_id)
    if session is None:
        raise LookupError(f"session not found: {session_id}")
    return session


def enqueue_session(
    repo: Repository, session_id: str, *, from_step: Step | None = None, only: list[Step] | None = None
) -> None:
    """(Re)create the session's job rows and reset the selected steps.

    - default: every step is reset
    - ``from_step``: that step and all later ones are reset; earlier rows are kept as they are
    - ``only``: just those steps are reset; other existing rows are kept

    "Reset" means state ``pending`` (``skipped`` for steps not in :func:`plan_steps`),
    attempts/progress 0, error and timestamps cleared, whatever the previous state (``cancelled``
    included). Rows that do not exist yet are always created (pending/skipped), so every session
    ends up with one row per step. Without ``only``, ``cancelled`` rows *before* the selected steps
    are reset too (otherwise a stopped earlier step would block the requested ones); with ``only``
    they are kept (e.g. a speaker rename does not restart a stopped session).

    Created and reset rows get ``queued_at`` (now) and ``rerun`` (design §20); other rows keep theirs.
    ``rerun`` is one value for the whole call, decided before anything is reset: true if any of the
    session's jobs had ever been started or stopped, i.e. a row is in a state other than ``pending`` /
    ``skipped`` or already has ``rerun`` set. So re-queuing a session that is still waiting for its first
    run does not make it a rerun, and re-queuing a waiting rerun keeps it one.
    """
    session = _get_session(repo, session_id)
    planned = set(plan_steps(session))
    if only is not None:
        selected = {Step(s) for s in only}
    else:
        start = STEP_ORDER.index(Step(from_step)) if from_step is not None else 0
        selected = set(STEP_ORDER[start:])
    location_for = session.locations or {}
    ts = now_iso()
    with repo.transaction():
        rows = repo.conn.execute(
            "SELECT id, step, state, rerun FROM jobs WHERE session_id = ?", (session_id,)
        ).fetchall()
        existing = {r["step"]: r["id"] for r in rows}
        rerun = int(any(r["rerun"] or r["state"] not in _NEVER_STARTED for r in rows))
        if only is None:
            # A stopped (cancelled) earlier step would block the requested ones forever: redo it as well.
            first = min((STEP_ORDER.index(s) for s in selected), default=len(STEP_ORDER))
            selected |= {
                Step(r["step"])
                for r in rows
                if r["state"] == JobState.cancelled.value and STEP_ORDER.index(Step(r["step"])) < first
            }
        for seq, step in enumerate(STEP_ORDER):
            state = JobState.pending if step in planned else JobState.skipped
            location = location_for.get(step.value, "local")
            if step.value not in existing:
                repo.conn.execute(
                    """INSERT INTO jobs (session_id, step, seq, state, location, progress, attempts, updated_at,
                         queued_at, rerun)
                       VALUES (?,?,?,?,?,0,0,?,?,?)""",
                    (session_id, step.value, seq, state.value, location, ts, ts, rerun),
                )
            elif step in selected:
                repo.conn.execute(
                    """UPDATE jobs SET seq = ?, state = ?, location = ?, progress = 0, error = NULL, attempts = 0,
                         started_at = NULL, finished_at = NULL, updated_at = ?, queued_at = ?, rerun = ?
                       WHERE id = ?""",
                    (seq, state.value, location, ts, ts, rerun, existing[step.value]),
                )
        refresh_session_status(repo, session_id)


def _runnable_sql(*, stale_running: bool) -> str:
    """``SELECT`` of the runnable jobs (at most one per session); one parameter: ``MAX_ATTEMPTS``."""
    states = "'pending', 'waiting_colab', 'running'" if stale_running else "'pending', 'waiting_colab'"
    sql = f"""
        SELECT j.* FROM jobs j JOIN sessions s ON s.id = j.session_id
        WHERE (j.state IN ({states}) OR (j.state = 'failed' AND j.attempts < ?))
          AND NOT EXISTS (SELECT 1 FROM jobs p WHERE p.session_id = j.session_id AND p.seq < j.seq
                          AND p.state NOT IN ('done', 'skipped'))
    """
    if not stale_running:
        sql += " AND NOT EXISTS (SELECT 1 FROM jobs r WHERE r.session_id = j.session_id AND r.state = 'running')"
    return sql


_RUN_ORDER = " ORDER BY s.started_at, s.id, j.seq"


def next_pending(repo: Repository, *, session_id: str | None = None) -> tuple[Session, Job] | None:
    """Next runnable job: oldest session first, then lowest seq.

    Runnable = ``pending`` or ``waiting_colab`` (attempts are not checked), or ``failed`` with
    ``attempts < MAX_ATTEMPTS`` (a retry); every earlier step (by seq) of the session is
    done/skipped; and the session has no running job. ``cancelled`` jobs are never picked and
    block the later steps of their session. ``session_id`` restricts the search to one session.
    """
    sql = _runnable_sql(stale_running=False)
    params: list[object] = [MAX_ATTEMPTS]
    if session_id is not None:
        sql += " AND j.session_id = ?"
        params.append(session_id)
    row = repo.conn.execute(f"{sql}{_RUN_ORDER} LIMIT 1", params).fetchone()
    if row is None:
        return None
    job = row_to_job(row)
    srow = repo.conn.execute("SELECT * FROM sessions WHERE id = ?", (job.session_id,)).fetchone()
    return row_to_session(srow), job


def runnable_jobs(repo: Repository, *, stale_running: bool = False) -> list[Job]:
    """The next job of every session that has one, in the order :func:`next_pending` picks the sessions.

    ``stale_running``: no runner is alive, so a ``running`` row was left by an interrupted run and counts
    like the ``pending`` one the next runner turns it into (:func:`reset_stale_running`).
    """
    sql = _runnable_sql(stale_running=stale_running) + _RUN_ORDER
    return [row_to_job(r) for r in repo.conn.execute(sql, (MAX_ATTEMPTS,))]


def _session_of_job(repo: Repository, job_id: int) -> str | None:
    row = repo.conn.execute("SELECT session_id FROM jobs WHERE id = ?", (job_id,)).fetchone()
    return row["session_id"] if row else None


def _transition(repo: Repository, job_id: int, sql: str, params: tuple) -> None:
    with repo.transaction():
        repo.conn.execute(sql, params)
        sid = _session_of_job(repo, job_id)
        if sid is not None:
            refresh_session_status(repo, sid)


def _transition_count(repo: Repository, job_id: int, sql: str, params: tuple) -> int:
    with repo.transaction():
        cur = repo.conn.execute(sql, params)
        sid = _session_of_job(repo, job_id)
        if sid is not None:
            refresh_session_status(repo, sid)
    return cur.rowcount


def mark_running(repo: Repository, job_id: int) -> bool:
    """pending/failed/waiting_colab -> running. Returns False (nothing changed) for any other state,
    e.g. a job cancelled by ``voicevault stop`` between :func:`next_pending` and the start."""
    ts = now_iso()
    return (
        _transition_count(
            repo,
            job_id,
            """UPDATE jobs SET state = 'running', progress = 0, error = NULL, started_at = ?, finished_at = NULL,
                 updated_at = ? WHERE id = ? AND state IN ('pending', 'failed', 'waiting_colab')""",
            (ts, ts, job_id),
        )
        > 0
    )


def mark_done(repo: Repository, job_id: int) -> None:
    """running -> done (ignored if the job is no longer running)."""
    ts = now_iso()
    _transition(
        repo,
        job_id,
        """UPDATE jobs SET state = 'done', progress = 1, error = NULL, finished_at = ?, updated_at = ?
           WHERE id = ? AND state = 'running'""",
        (ts, ts, job_id),
    )


def mark_skipped(repo: Repository, job_id: int) -> None:
    """pending/running/failed/waiting_colab -> skipped."""
    ts = now_iso()
    _transition(
        repo,
        job_id,
        """UPDATE jobs SET state = 'skipped', error = NULL, finished_at = ?, updated_at = ?
           WHERE id = ? AND state IN ('pending', 'running', 'failed', 'waiting_colab')""",
        (ts, ts, job_id),
    )


def mark_failed(repo: Repository, job_id: int, error: str) -> None:
    """running -> failed, attempts += 1 (ignored if the job is no longer running)."""
    ts = now_iso()
    _transition(
        repo,
        job_id,
        """UPDATE jobs SET state = 'failed', error = ?, attempts = attempts + 1, finished_at = ?, updated_at = ?
           WHERE id = ? AND state = 'running'""",
        (error, ts, ts, job_id),
    )


def mark_waiting_colab(repo: Repository, job_id: int, reason: str) -> None:
    """running -> waiting_colab (Colab is unavailable right now; design §13.6).

    ``error`` is set to ``reason``; attempts are not increased (waiting is not a failure).
    Ignored if the job is no longer running.
    """
    _transition(
        repo,
        job_id,
        """UPDATE jobs SET state = 'waiting_colab', error = ?, progress = 0, finished_at = NULL, updated_at = ?
           WHERE id = ? AND state = 'running'""",
        (reason, now_iso(), job_id),
    )


STOP_REASON = "停止しました（再処理でやり直せます）"
_CANCELLABLE = "('pending', 'running', 'failed', 'waiting_colab')"


def mark_cancelled(repo: Repository, job_id: int, reason: str = STOP_REASON) -> bool:
    """pending/running/failed/waiting_colab -> cancelled (stopped by the user; design §14).

    ``error`` is set to ``reason``; attempts are kept. Returns whether the job changed.
    """
    ts = now_iso()
    return (
        _transition_count(
            repo,
            job_id,
            f"""UPDATE jobs SET state = 'cancelled', error = ?, finished_at = ?, updated_at = ?
                WHERE id = ? AND state IN {_CANCELLABLE}""",
            (reason, ts, ts, job_id),
        )
        > 0
    )


def cancel_session_jobs(
    repo: Repository, session_id: str, reason: str = STOP_REASON, *, include_running: bool = True
) -> int:
    """Cancel the session's unfinished work. Returns the number of jobs cancelled.

    pending, waiting_colab and retryable failed jobs (``attempts < MAX_ATTEMPTS``) become ``cancelled``;
    ``running`` ones too unless ``include_running`` is false. Only cancel a running job while holding
    the runner lock (otherwise the runner that executes it keeps going and its result is dropped).
    Failed jobs that exhausted their retries keep their error.
    """
    states = ["pending", "waiting_colab"] + (["running"] if include_running else [])
    marks = ", ".join("?" for _ in states)
    ts = now_iso()
    with repo.transaction():
        cur = repo.conn.execute(
            f"""UPDATE jobs SET state = 'cancelled', error = ?, finished_at = ?, updated_at = ?
                WHERE session_id = ? AND (state IN ({marks}) OR (state = 'failed' AND attempts < ?))""",
            (reason, ts, ts, session_id, *states, MAX_ATTEMPTS),
        )
        refresh_session_status(repo, session_id)
    return cur.rowcount


def cancel_running_jobs(repo: Repository, reason: str = STOP_REASON) -> int:
    """Every ``running`` job -> ``cancelled`` (rows left by a killed runner; hold the runner lock)."""
    ts = now_iso()
    with repo.transaction():
        sids = [
            r["session_id"] for r in repo.conn.execute("SELECT DISTINCT session_id FROM jobs WHERE state = 'running'")
        ]
        cur = repo.conn.execute(
            """UPDATE jobs SET state = 'cancelled', error = ?, finished_at = ?, updated_at = ?
               WHERE state = 'running'""",
            (reason, ts, ts),
        )
        for sid in sids:
            refresh_session_status(repo, sid)
    return cur.rowcount


def set_job_location(repo: Repository, job_id: int, location: str) -> None:
    """Record where the job runs (``"local"`` or ``"colab"``)."""
    repo.conn.execute("UPDATE jobs SET location = ?, updated_at = ? WHERE id = ?", (location, now_iso(), job_id))


def set_progress(repo: Repository, job_id: int, progress: float) -> None:
    """Store progress (clamped to 0..1) of a running job."""
    value = min(1.0, max(0.0, float(progress)))
    repo.conn.execute(
        "UPDATE jobs SET progress = ?, updated_at = ? WHERE id = ? AND state = 'running'",
        (value, now_iso(), job_id),
    )


def reset_stale_running(repo: Repository) -> int:
    """Put every ``running`` job back to ``pending`` (call only while holding the runner lock).

    Attempts are not increased: an interrupted run (crash, sleep, kill) is not a failure.
    Returns the number of jobs reset.
    """
    with repo.transaction():
        sids = [
            r["session_id"] for r in repo.conn.execute("SELECT DISTINCT session_id FROM jobs WHERE state = 'running'")
        ]
        cur = repo.conn.execute(
            """UPDATE jobs SET state = 'pending', progress = 0, started_at = NULL, updated_at = ?
               WHERE state = 'running'""",
            (now_iso(),),
        )
        for sid in sids:
            refresh_session_status(repo, sid)
    return cur.rowcount


def compute_session_status(jobs: list[Job], current: SessionStatus) -> SessionStatus:
    """Session status implied by its jobs (pure function; see :func:`refresh_session_status`)."""
    if not jobs:
        return current
    jobs = sorted(jobs, key=lambda j: j.seq)
    states = [j.state for j in jobs]
    for j in jobs:
        if j.state is JobState.running:
            return session_status_for_step(j.step)
    if all(s in (JobState.done, JobState.skipped) for s in states):
        return SessionStatus.done

    def runnable(idx: int) -> bool:
        return all(p.state in (JobState.done, JobState.skipped) for p in jobs[:idx])

    has_failed = JobState.failed in states
    runnable_pending = any(j.state is JobState.pending and runnable(i) for i, j in enumerate(jobs))
    if JobState.cancelled in states:
        work_left = any(
            runnable(i)
            and (
                j.state in (JobState.pending, JobState.waiting_colab)
                or (j.state is JobState.failed and j.attempts < MAX_ATTEMPTS)
            )
            for i, j in enumerate(jobs)
        )
        if not work_left:
            return SessionStatus.stopped
    if has_failed and not runnable_pending:
        return SessionStatus.failed
    if JobState.waiting_colab in states:
        return SessionStatus.colab_waiting
    for i, j in enumerate(jobs):
        if j.state is JobState.pending:
            return session_status_for_step(jobs[i - 1].step) if i > 0 else SessionStatus.imported
    return SessionStatus.imported


def refresh_session_status(repo: Repository, session_id: str) -> SessionStatus:
    """Derive the session status from its jobs and store it (only written when it changes).

    Rules, in order:
    1. a running job -> that step's status (:func:`session_status_for_step`)
    2. all jobs done/skipped -> ``done``
    2b. a ``cancelled`` job and no work the runner would pick (no pending / waiting_colab /
       retryable failed job whose earlier steps are all done/skipped) -> ``stopped``. This wins over
       ``failed`` and ``colab_waiting``: the user's stop is the latest decision about the session and
       nothing will happen until it is re-queued (an exhausted failure keeps its error on the job)
    3. a failed job (retryable or not) and no *runnable* pending job -> ``failed``
       (pending jobs behind a failed step are blocked and do not count)
    4. a ``waiting_colab`` job -> ``colab_waiting``
    5. otherwise the status of the step before the first pending one, or ``imported``
       if the first pending step is the first step
    A session without jobs keeps its current status.
    """
    row = repo.conn.execute("SELECT status FROM sessions WHERE id = ?", (session_id,)).fetchone()
    if row is None:
        raise LookupError(f"session not found: {session_id}")
    current = SessionStatus(row["status"])
    jobs = repo.list_jobs(session_id)
    status = compute_session_status(jobs, current)
    if status is not current:
        repo.update_session(session_id, status=status)
    return status
