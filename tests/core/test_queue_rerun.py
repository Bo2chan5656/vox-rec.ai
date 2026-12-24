"""``jobs.queued_at`` and ``jobs.rerun`` as written by enqueue_session (design §20)."""

from __future__ import annotations

from itertools import count

import pytest

from voicevault.jobs import queue
from voicevault.jobs.queue import (
    STEP_ORDER,
    cancel_session_jobs,
    enqueue_session,
    mark_done,
    mark_failed,
    mark_running,
    next_pending,
    reset_stale_running,
)
from voicevault.models import InputType, JobState, Step


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    """Every now_iso() of the queue is one minute later than the previous one."""
    ticks = count()
    monkeypatch.setattr(queue, "now_iso", lambda: f"2026-12-24T10:{next(ticks):02d}:00+09:00")


@pytest.fixture
def session(repo):
    s = repo.create_session(started_at="2026-11-27T10:00:00+09:00", input_type=InputType.import_)
    enqueue_session(repo, s.id)
    return s


def _queued(repo, sid):
    return {j.step: j.queued_at for j in repo.list_jobs(sid)}


def _reruns(repo, sid):
    return {j.step for j in repo.list_jobs(sid) if j.rerun}


def _run(repo, steps=None):
    while (item := next_pending(repo)) is not None and (steps is None or steps > 0):
        mark_running(repo, item[1].id)
        mark_done(repo, item[1].id)
        steps = None if steps is None else steps - 1


def test_first_import(repo, session):
    jobs = repo.list_jobs(session.id)
    assert len({j.queued_at for j in jobs}) == 1 and jobs[0].queued_at
    assert all(j.rerun is False for j in jobs)
    before = _queued(repo, session.id)
    _run(repo)  # running the steps changes neither
    assert _queued(repo, session.id) == before and _reruns(repo, session.id) == set()


def test_skipped_step_of_a_first_import_is_not_a_rerun(repo):
    s = repo.create_session(
        started_at="2026-11-27T10:00:00+09:00", input_type=InputType.import_, diarization_enabled=False
    )
    enqueue_session(repo, s.id)
    enqueue_session(repo, s.id)
    assert _reruns(repo, s.id) == set()


def test_requeue_of_a_never_started_session_is_not_a_rerun(repo, session):
    first = _queued(repo, session.id)
    enqueue_session(repo, session.id)
    assert _reruns(repo, session.id) == set()
    assert all(at > first[step] for step, at in _queued(repo, session.id).items())
    enqueue_session(repo, session.id, only=[Step.export])
    assert _reruns(repo, session.id) == set()


def test_reprocess_of_a_finished_session(repo, session):
    _run(repo)
    enqueue_session(repo, session.id)
    assert _reruns(repo, session.id) == set(STEP_ORDER)
    # still waiting, queued once more: remains a rerun although every row is pending
    assert all(j.state is JobState.pending for j in repo.list_jobs(session.id))
    enqueue_session(repo, session.id)
    assert _reruns(repo, session.id) == set(STEP_ORDER)


def test_from_step_leaves_earlier_rows_alone(repo, session):
    _run(repo)
    before = _queued(repo, session.id)
    enqueue_session(repo, session.id, from_step=Step.summarize)
    after = _queued(repo, session.id)
    later = {Step.summarize, Step.export}
    assert _reruns(repo, session.id) == later
    assert {step for step in STEP_ORDER if after[step] != before[step]} == later
    # the untouched steps of a rerun keep rerun=1 as well
    _run(repo)
    enqueue_session(repo, session.id)
    full = _queued(repo, session.id)
    _run(repo)
    enqueue_session(repo, session.id, from_step=Step.export)
    assert _reruns(repo, session.id) == set(STEP_ORDER)
    assert {step for step, at in _queued(repo, session.id).items() if at != full[step]} == {Step.export}


def test_only_export(repo, session):
    _run(repo)
    before = _queued(repo, session.id)
    enqueue_session(repo, session.id, only=[Step.export])
    after = _queued(repo, session.id)
    assert _reruns(repo, session.id) == {Step.export}
    assert after[Step.export] > before[Step.export]
    assert all(after[s] == before[s] for s in STEP_ORDER if s is not Step.export)


def test_reprocess_after_stop(repo, session):
    _run(repo, steps=1)
    before = _queued(repo, session.id)
    cancel_session_jobs(repo, session.id)
    enqueue_session(repo, session.id, from_step=Step.summarize)  # also redoes the stopped earlier steps
    after = _queued(repo, session.id)
    assert _reruns(repo, session.id) == set(STEP_ORDER) - {Step.preprocess}
    assert after[Step.preprocess] == before[Step.preprocess]
    assert len({after[s] for s in STEP_ORDER if s is not Step.preprocess}) == 1


def test_reprocess_after_stop_before_the_first_step(repo, session):
    cancel_session_jobs(repo, session.id)
    enqueue_session(repo, session.id)
    assert _reruns(repo, session.id) == set(STEP_ORDER)


def test_reprocess_after_failure(repo, session):
    _, job = next_pending(repo)
    mark_running(repo, job.id)
    mark_failed(repo, job.id, "x")
    assert _reruns(repo, session.id) == set()  # an automatic retry is not a rerun
    enqueue_session(repo, session.id)
    assert _reruns(repo, session.id) == set(STEP_ORDER)


def test_interrupted_run_keeps_the_values(repo, session):
    before = _queued(repo, session.id)
    _, job = next_pending(repo)
    mark_running(repo, job.id)
    reset_stale_running(repo)
    assert _queued(repo, session.id) == before and _reruns(repo, session.id) == set()


def test_missing_rows_are_created_with_the_session_wide_flag(repo, session):
    _run(repo)
    repo.conn.execute("DELETE FROM jobs WHERE step = 'assign'")
    enqueue_session(repo, session.id, only=[Step.export])
    assert _reruns(repo, session.id) == {Step.assign, Step.export}
    assert _queued(repo, session.id)[Step.assign] == _queued(repo, session.id)[Step.export]
