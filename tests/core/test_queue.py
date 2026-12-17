import pytest

from voicevault.jobs import queue
from voicevault.jobs.queue import (
    MAX_ATTEMPTS,
    STEP_ORDER,
    compute_session_status,
    enqueue_session,
    mark_done,
    mark_failed,
    mark_running,
    mark_skipped,
    mark_waiting_colab,
    next_pending,
    plan_steps,
    refresh_session_status,
    reset_stale_running,
    session_status_for_step,
    set_job_location,
    set_progress,
)
from voicevault.models import InputType, JobState, SessionStatus, Step


def _session(repo, started="2026-11-27T10:00:00+09:00", **kw):
    return repo.create_session(started_at=started, input_type=InputType.import_, **kw)


def _states(repo, sid):
    return {j.step: j.state for j in repo.list_jobs(sid)}


def _run(repo, expect_step=None, session_id=None):
    s, job = next_pending(repo, session_id=session_id)
    if expect_step is not None:
        assert job.step is expect_step
    mark_running(repo, job.id)
    mark_done(repo, job.id)
    return s, job


def test_plan_steps(repo):
    s = _session(repo)
    assert plan_steps(s) == STEP_ORDER
    s2 = _session(repo, diarization_enabled=False)
    assert Step.diarize not in plan_steps(s2) and Step.assign in plan_steps(s2)


def test_enqueue_creates_rows(repo):
    s = _session(repo, diarization_enabled=False)
    enqueue_session(repo, s.id)
    jobs = repo.list_jobs(s.id)
    assert [j.step for j in jobs] == STEP_ORDER
    assert [j.seq for j in jobs] == list(range(6))
    assert _states(repo, s.id)[Step.diarize] is JobState.skipped
    assert all(j.state is JobState.pending for j in jobs if j.step is not Step.diarize)
    assert repo.get_session(s.id).status is SessionStatus.imported
    with pytest.raises(LookupError):
        enqueue_session(repo, "20990101-000000-0000")


def test_full_run_and_status(repo):
    s = _session(repo, diarization_enabled=False)
    enqueue_session(repo, s.id)
    _, job = next_pending(repo)
    assert job.step is Step.preprocess
    mark_running(repo, job.id)
    assert repo.get_session(s.id).status is SessionStatus.preprocessing
    set_progress(repo, job.id, 1.7)
    assert repo.get_job(job.id).progress == 1.0
    mark_done(repo, job.id)
    assert repo.get_session(s.id).status is SessionStatus.preprocessing  # predecessor of first pending
    _run(repo, Step.transcribe)
    _run(repo, Step.assign)  # diarize skipped
    _run(repo, Step.summarize)
    _run(repo, Step.export)
    assert next_pending(repo) is None
    assert repo.get_session(s.id).status is SessionStatus.done


def test_ordering_oldest_session_first_and_no_parallel(repo):
    newer = _session(repo, "2026-11-27T12:00:00+09:00")
    older = _session(repo, "2026-11-27T09:00:00+09:00")
    enqueue_session(repo, newer.id)
    enqueue_session(repo, older.id)
    s, job = next_pending(repo)
    assert s.id == older.id and job.step is Step.preprocess
    mark_running(repo, job.id)
    # older session has a running job -> next is the newer session
    s2, job2 = next_pending(repo)
    assert s2.id == newer.id and job2.step is Step.preprocess
    assert next_pending(repo, session_id=older.id) is None


def test_failure_retry_and_exhaustion(repo):
    s = _session(repo)
    enqueue_session(repo, s.id)
    for attempt in range(1, MAX_ATTEMPTS + 1):
        _, job = next_pending(repo)
        assert job.step is Step.preprocess
        mark_running(repo, job.id)
        mark_failed(repo, job.id, f"boom {attempt}")
        j = repo.get_job(job.id)
        assert j.attempts == attempt and j.error == f"boom {attempt}" and j.state is JobState.failed
        assert repo.get_session(s.id).status is SessionStatus.failed
    assert next_pending(repo) is None  # attempts exhausted; later steps blocked
    # re-enqueue resets attempts
    enqueue_session(repo, s.id)
    assert repo.get_job(job.id).attempts == 0
    assert next_pending(repo)[1].step is Step.preprocess
    assert repo.get_session(s.id).status is SessionStatus.imported


def test_failed_step_blocks_later_steps(repo):
    s = _session(repo)
    enqueue_session(repo, s.id)
    _run(repo, Step.preprocess)
    _, job = next_pending(repo)
    mark_running(repo, job.id)
    mark_failed(repo, job.id, "x")
    # the retry candidate is transcribe again, never diarize
    assert next_pending(repo)[1].step is Step.transcribe


def test_mark_done_ignored_when_not_running(repo):
    s = _session(repo)
    enqueue_session(repo, s.id)
    _, job = next_pending(repo)
    mark_running(repo, job.id)
    enqueue_session(repo, s.id)  # re-queued while "running"
    mark_done(repo, job.id)  # late result of the old run
    assert repo.get_job(job.id).state is JobState.pending


def test_mark_skipped(repo):
    s = _session(repo)
    enqueue_session(repo, s.id)
    _run(repo, Step.preprocess)
    _run(repo, Step.transcribe)
    _, job = next_pending(repo)
    assert job.step is Step.diarize
    mark_skipped(repo, job.id)
    assert next_pending(repo)[1].step is Step.assign


def test_reset_stale_running(repo):
    s = _session(repo)
    enqueue_session(repo, s.id)
    _, job = next_pending(repo)
    mark_running(repo, job.id)
    set_progress(repo, job.id, 0.5)
    assert reset_stale_running(repo) == 1
    j = repo.get_job(job.id)
    assert j.state is JobState.pending and j.attempts == 0 and j.progress == 0
    assert repo.get_session(s.id).status is SessionStatus.imported
    assert reset_stale_running(repo) == 0


def test_enqueue_from_step_and_only(repo):
    s = _session(repo)
    enqueue_session(repo, s.id)
    for step in STEP_ORDER:
        _run(repo, step)
    assert repo.get_session(s.id).status is SessionStatus.done

    enqueue_session(repo, s.id, from_step=Step.diarize)
    st = _states(repo, s.id)
    assert st[Step.preprocess] is JobState.done and st[Step.transcribe] is JobState.done
    assert all(st[x] is JobState.pending for x in STEP_ORDER[2:])
    assert repo.get_session(s.id).status is SessionStatus.transcribing
    assert next_pending(repo)[1].step is Step.diarize
    for step in STEP_ORDER[2:]:
        _run(repo, step)

    enqueue_session(repo, s.id, only=[Step.summarize])
    st = _states(repo, s.id)
    assert st[Step.summarize] is JobState.pending and st[Step.export] is JobState.done
    _run(repo, Step.summarize)
    assert repo.get_session(s.id).status is SessionStatus.done


def test_enqueue_respects_disabled_diarization_on_rerun(repo):
    s = _session(repo)
    enqueue_session(repo, s.id)
    repo.update_session(s.id, diarization_enabled=False)
    enqueue_session(repo, s.id, only=[Step.diarize])
    assert _states(repo, s.id)[Step.diarize] is JobState.skipped


def test_waiting_colab_status(repo):
    s = _session(repo)
    enqueue_session(repo, s.id)
    _run(repo, Step.preprocess)
    _run(repo, Step.transcribe)
    repo.conn.execute("UPDATE jobs SET state='waiting_colab' WHERE session_id=? AND step='diarize'", (s.id,))
    assert refresh_session_status(repo, s.id) is SessionStatus.colab_waiting
    # waiting_colab is runnable again (the runner retries Colab or falls back to local)
    _, job = next_pending(repo)
    assert job.step is Step.diarize and job.state is JobState.waiting_colab


def _run_until(repo, step):
    """Run jobs until ``step`` is next, then mark it running and return it."""
    while True:
        _, job = next_pending(repo)
        mark_running(repo, job.id)
        if job.step is step:
            return job
        mark_done(repo, job.id)


def test_mark_waiting_colab(repo):
    s = _session(repo)
    enqueue_session(repo, s.id)
    job = _run_until(repo, Step.transcribe)
    assert repo.get_session(s.id).status is SessionStatus.transcribing
    mark_waiting_colab(repo, job.id, "GPU が空いていません")
    j = repo.get_job(job.id)
    assert j.state is JobState.waiting_colab and j.error == "GPU が空いていません" and j.attempts == 0
    assert repo.get_session(s.id).status is SessionStatus.colab_waiting
    # still runnable, and attempts never block it
    repo.conn.execute("UPDATE jobs SET attempts = ? WHERE id = ?", (MAX_ATTEMPTS + 1, job.id))
    _, nxt = next_pending(repo)
    assert nxt.id == job.id
    # running again -> done clears the waiting state
    mark_running(repo, job.id)
    assert repo.get_job(job.id).error is None
    assert repo.get_session(s.id).status is SessionStatus.transcribing
    mark_done(repo, job.id)
    assert repo.get_session(s.id).status is SessionStatus.transcribing  # predecessor of first pending


def test_mark_waiting_colab_ignored_unless_running(repo):
    s = _session(repo)
    enqueue_session(repo, s.id)
    job = repo.list_jobs(s.id)[0]
    mark_waiting_colab(repo, job.id, "x")
    assert repo.get_job(job.id).state is JobState.pending


def test_waiting_colab_blocks_later_steps_and_other_session_runs(repo):
    a = _session(repo, started="2026-11-27T09:00:00+09:00")
    b = _session(repo, started="2026-11-27T10:00:00+09:00")
    enqueue_session(repo, a.id)
    enqueue_session(repo, b.id)
    job = _run_until(repo, Step.transcribe)
    assert job.session_id == a.id
    mark_waiting_colab(repo, job.id, "Colab を使えません")
    # session a: only the waiting job is runnable; later steps stay blocked
    _, nxt = next_pending(repo, session_id=a.id)
    assert nxt.id == job.id
    _, other = next_pending(repo, session_id=b.id)
    assert other.step is Step.preprocess


def test_waiting_colab_can_be_skipped(repo):
    s = _session(repo)
    enqueue_session(repo, s.id)
    job = _run_until(repo, Step.diarize)
    mark_waiting_colab(repo, job.id, "x")
    mark_skipped(repo, job.id)
    assert repo.get_job(job.id).state is JobState.skipped


def test_set_job_location(repo):
    s = _session(repo)
    enqueue_session(repo, s.id)
    job = repo.list_jobs(s.id)[1]
    assert job.location == "local"
    set_job_location(repo, job.id, "colab")
    assert repo.get_job(job.id).location == "colab"
    assert repo.get_job(job.id).state is JobState.pending


def test_compute_status_without_jobs_keeps_current():
    assert compute_session_status([], SessionStatus.transcribing) is SessionStatus.transcribing


def test_session_status_for_step():
    assert session_status_for_step(Step.assign) is SessionStatus.diarizing
    assert session_status_for_step(Step.export) is SessionStatus.summarizing
    assert set(queue._STEP_STATUS) == set(STEP_ORDER)
