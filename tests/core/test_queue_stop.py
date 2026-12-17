"""Queue rules for stopping (design §14): JobState.cancelled / SessionStatus.stopped."""

from __future__ import annotations

from voicevault.jobs import queue
from voicevault.jobs.queue import (
    MAX_ATTEMPTS,
    STOP_REASON,
    cancel_running_jobs,
    cancel_session_jobs,
    enqueue_session,
    mark_cancelled,
    mark_done,
    mark_running,
    next_pending,
    refresh_session_status,
    reset_stale_running,
)
from voicevault.models import SESSION_STATUS_LABELS, InputType, JobState, SessionStatus, Step


def _session(repo, started="2026-11-27T10:00:00+09:00", **kw):
    return repo.create_session(started_at=started, input_type=InputType.import_, **kw)


def _jobs(repo, sid):
    return {j.step: j for j in repo.list_jobs(sid)}


def _states(repo, sid):
    return {j.step: j.state for j in repo.list_jobs(sid)}


def _set(repo, sid, step, state, attempts=0):
    repo.conn.execute(
        "UPDATE jobs SET state = ?, attempts = ? WHERE session_id = ? AND step = ?",
        (state, attempts, sid, step.value),
    )
    return refresh_session_status(repo, sid)


def _finish(repo, sid, *steps):
    for step in steps:
        job = _jobs(repo, sid)[step]
        assert mark_running(repo, job.id)
        mark_done(repo, job.id)


def test_labels():
    assert SESSION_STATUS_LABELS[SessionStatus.stopped] == "停止"
    from voicevault.cli.ops import STATE_LABELS
    from voicevault.cli.session import JOB_STATE_LABELS as CLI_LABELS
    from voicevault.web.render import JOB_STATE_LABELS as WEB_LABELS

    assert STATE_LABELS[JobState.cancelled] == "停止"
    assert CLI_LABELS[JobState.cancelled] == "停止"
    assert WEB_LABELS["cancelled"] == "停止"
    for labels in (STATE_LABELS, CLI_LABELS):
        assert set(labels) == set(JobState)
    assert set(WEB_LABELS) == {s.value for s in JobState}
    assert set(SESSION_STATUS_LABELS) == set(SessionStatus)


def test_mark_cancelled_states(repo):
    s = _session(repo)
    enqueue_session(repo, s.id)
    jobs = _jobs(repo, s.id)
    assert mark_cancelled(repo, jobs[Step.preprocess].id, STOP_REASON)
    job = repo.get_job(jobs[Step.preprocess].id)
    assert job.state is JobState.cancelled and job.error == STOP_REASON and job.finished_at
    assert repo.get_session(s.id).status is SessionStatus.stopped
    # already cancelled / done / skipped: unchanged
    assert not mark_cancelled(repo, jobs[Step.preprocess].id)
    _set(repo, s.id, Step.transcribe, "done")
    assert not mark_cancelled(repo, jobs[Step.transcribe].id)
    # running / failed / waiting_colab -> cancelled
    for state in ("running", "failed", "waiting_colab"):
        _set(repo, s.id, Step.diarize, state)
        assert mark_cancelled(repo, jobs[Step.diarize].id), state


def test_running_job_wins_over_cancelled(repo):
    s = _session(repo)
    enqueue_session(repo, s.id)
    _finish(repo, s.id, Step.preprocess)
    _set(repo, s.id, Step.diarize, "cancelled")
    assert _set(repo, s.id, Step.transcribe, "running") is SessionStatus.transcribing


def test_next_pending_never_picks_cancelled_and_cancelled_blocks_later_steps(repo):
    a = _session(repo, "2026-11-27T09:00:00+09:00")
    b = _session(repo, "2026-11-27T10:00:00+09:00")
    enqueue_session(repo, a.id)
    enqueue_session(repo, b.id)
    _finish(repo, a.id, Step.preprocess)
    mark_cancelled(repo, _jobs(repo, a.id)[Step.transcribe].id)
    s, job = next_pending(repo)
    assert s.id == b.id and job.step is Step.preprocess
    assert next_pending(repo, session_id=a.id) is None
    assert repo.get_session(a.id).status is SessionStatus.stopped


def test_mark_running_refuses_cancelled_and_finished_jobs(repo):
    s = _session(repo)
    enqueue_session(repo, s.id)
    job = _jobs(repo, s.id)[Step.preprocess]
    mark_cancelled(repo, job.id)
    assert mark_running(repo, job.id) is False
    assert repo.get_job(job.id).state is JobState.cancelled
    _set(repo, s.id, Step.preprocess, "done")
    assert mark_running(repo, job.id) is False
    for state in ("pending", "failed", "waiting_colab"):
        _set(repo, s.id, Step.preprocess, state)
        assert mark_running(repo, job.id) is True, state


def test_cancel_session_jobs(repo):
    s = _session(repo)
    other = _session(repo, "2026-11-27T11:00:00+09:00")
    enqueue_session(repo, s.id)
    enqueue_session(repo, other.id)
    _finish(repo, s.id, Step.preprocess)
    _set(repo, s.id, Step.transcribe, "running")
    _set(repo, s.id, Step.diarize, "waiting_colab")
    _set(repo, s.id, Step.assign, "failed", attempts=1)  # retryable
    _set(repo, s.id, Step.summarize, "failed", attempts=MAX_ATTEMPTS)  # exhausted: keeps its error

    # without the lock: the running job is left to the runner
    assert cancel_session_jobs(repo, s.id, include_running=False) == 3
    states = _states(repo, s.id)
    assert states[Step.transcribe] is JobState.running
    assert states[Step.diarize] is states[Step.assign] is states[Step.export] is JobState.cancelled
    assert states[Step.summarize] is JobState.failed and states[Step.preprocess] is JobState.done
    assert repo.get_session(s.id).status is SessionStatus.transcribing  # running wins

    assert cancel_session_jobs(repo, s.id) == 1  # now the running one
    assert _states(repo, s.id)[Step.transcribe] is JobState.cancelled
    assert repo.get_session(s.id).status is SessionStatus.stopped  # stopped wins over failed
    assert all(st is JobState.pending for st in _states(repo, other.id).values())  # untouched
    assert cancel_session_jobs(repo, s.id) == 0


def test_cancel_running_jobs_only_touches_running_rows(repo):
    a = _session(repo, "2026-11-27T09:00:00+09:00")
    b = _session(repo, "2026-11-27T10:00:00+09:00")
    enqueue_session(repo, a.id)
    enqueue_session(repo, b.id)
    assert mark_running(repo, _jobs(repo, a.id)[Step.preprocess].id)
    assert cancel_running_jobs(repo) == 1
    assert _states(repo, a.id)[Step.preprocess] is JobState.cancelled
    assert repo.get_session(a.id).status is SessionStatus.stopped
    assert all(st is JobState.pending for st in _states(repo, b.id).values())


def test_status_precedence(repo):
    s = _session(repo)
    enqueue_session(repo, s.id)
    _finish(repo, s.id, Step.preprocess)
    # cancelled + colab waiting elsewhere is unusual, but waiting work is runnable -> not stopped
    _set(repo, s.id, Step.diarize, "cancelled")
    assert _set(repo, s.id, Step.transcribe, "waiting_colab") is SessionStatus.colab_waiting
    # cancelled + runnable pending -> the normal step status (processing goes on)
    assert _set(repo, s.id, Step.transcribe, "pending") is SessionStatus.preprocessing
    # cancelled + retryable failed that the runner would retry -> failed (as before)
    assert _set(repo, s.id, Step.transcribe, "failed", attempts=1) is SessionStatus.failed
    # cancelled + exhausted failed -> stopped
    assert _set(repo, s.id, Step.transcribe, "failed", attempts=MAX_ATTEMPTS) is SessionStatus.stopped
    # everything finished -> done even if... (no cancelled left)
    for step in queue.STEP_ORDER:
        _set(repo, s.id, step, "done")
    assert repo.get_session(s.id).status is SessionStatus.done


def test_enqueue_resets_cancelled_rows(repo):
    s = _session(repo)
    enqueue_session(repo, s.id)
    _finish(repo, s.id, Step.preprocess)
    cancel_session_jobs(repo, s.id)
    assert repo.get_session(s.id).status is SessionStatus.stopped
    enqueue_session(repo, s.id)  # 再処理 from the start
    assert all(st is JobState.pending for st in _states(repo, s.id).values())
    assert all(j.error is None for j in repo.list_jobs(s.id))
    assert repo.get_session(s.id).status is SessionStatus.imported


def test_enqueue_from_later_step_also_redoes_earlier_cancelled_steps(repo):
    s = _session(repo)
    enqueue_session(repo, s.id)
    _finish(repo, s.id, Step.preprocess)
    cancel_session_jobs(repo, s.id)  # transcribe.. cancelled
    enqueue_session(repo, s.id, from_step=Step.summarize)  # 再要約
    states = _states(repo, s.id)
    assert states[Step.preprocess] is JobState.done
    assert all(states[st] is JobState.pending for st in queue.STEP_ORDER[1:])
    _, job = next_pending(repo)
    assert job.step is Step.transcribe


def test_enqueue_only_keeps_cancelled_rows(repo):
    s = _session(repo)
    enqueue_session(repo, s.id)
    cancel_session_jobs(repo, s.id)
    enqueue_session(repo, s.id, only=[Step.export])  # e.g. a speaker rename
    states = _states(repo, s.id)
    assert states[Step.export] is JobState.pending
    assert states[Step.preprocess] is JobState.cancelled
    assert repo.get_session(s.id).status is SessionStatus.stopped
    assert next_pending(repo) is None


def test_reset_stale_running_ignores_cancelled(repo):
    s = _session(repo)
    enqueue_session(repo, s.id)
    mark_cancelled(repo, _jobs(repo, s.id)[Step.preprocess].id)
    assert reset_stale_running(repo) == 0
    assert _states(repo, s.id)[Step.preprocess] is JobState.cancelled
