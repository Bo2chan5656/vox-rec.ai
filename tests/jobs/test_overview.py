"""What is processed, what waits and why (design §20): ``jobs.overview.queue_overview``."""

from __future__ import annotations

import subprocess
import sys
import time
from itertools import count
from pathlib import Path

import pytest

from voicevault import launchd
from voicevault.jobs import control, overview, queue, runner
from voicevault.jobs.overview import ConditionCache, current_run, queue_overview
from voicevault.models import JobState, Step

HELPER = Path(__file__).with_name("stop_helper.py")
MET = lambda cfg: (True, "")  # noqa: E731
NOT_MET = lambda cfg: (False, "")  # noqa: E731


@pytest.fixture(autouse=True)
def fresh_cache():
    overview.condition_cache.clear()
    yield
    overview.condition_cache.clear()


@pytest.fixture(autouse=True)
def clock(monkeypatch):
    """Every now_iso() of the queue is one minute later than the previous one."""
    ticks = count()

    def now() -> str:
        n = next(ticks)
        return f"2026-12-24T{10 + n // 60:02d}:{n % 60:02d}:00+09:00"

    monkeypatch.setattr(queue, "now_iso", now)


@pytest.fixture
def live(monkeypatch):
    """``live(**fields)``: a runner is alive with this runner.json."""

    def _live(**fields) -> None:
        info = {"pid": 4242, "session_id": None, "job_id": None, "step": None, "ignore_conditions": False, **fields}
        monkeypatch.setattr(control, "live_runner", lambda paths: info)

    return _live


def _job(repo, sid, step) -> object:
    return next(j for j in repo.list_jobs(sid) if j.step is Step(step))


def _advance(repo, sid, until: Step | None = None) -> None:
    """Finish the steps before ``until`` (all of them by default)."""
    while (item := queue.next_pending(repo, session_id=sid)) is not None and item[1].step is not until:
        queue.mark_running(repo, item[1].id)
        queue.mark_done(repo, item[1].id)


def _start(repo, sid):
    job = queue.next_pending(repo, session_id=sid)[1]
    assert queue.mark_running(repo, job.id)
    return repo.get_job(job.id)


def _fail(repo, sid, times: int = 1) -> None:
    for _ in range(times):
        queue.mark_failed(repo, _start(repo, sid).id, "RuntimeError: x")


def _only(ov):
    assert len(ov.waiting) == 1
    return ov.waiting[0]


# --- empty, order, exclusions ---------------------------------------------------------------------


def test_nothing_to_do(cfg, repo, paths, add_session):
    done = add_session()
    _advance(repo, done.id)
    add_session(enqueue=False)
    ov = queue_overview(cfg, repo, paths)
    assert ov == overview.QueueOverview()
    assert ov.items() == {}


def test_order_is_the_order_the_runner_picks(cfg, repo, paths, add_session):
    late = add_session("2026-11-27T12:00:00+09:00", title="late")
    early = add_session("2026-11-27T08:00:00+09:00", title="  ")
    same = [add_session("2026-11-27T10:00:00+09:00") for _ in range(3)]
    _fail(repo, early.id)
    _advance(repo, same[1].id, Step.summarize)
    ov = queue_overview(cfg, repo, paths, condition=MET)

    picked, blocked = [], set()
    while (item := runner._pick_next(repo, None, blocked)) is not None:
        picked.append((item[0].id, item[1].step))
        blocked.add(item[0].id)
    assert [(i.session_id, i.step) for i in ov.waiting] == picked
    assert picked[0][0] == early.id and picked[-1][0] == late.id and len(picked) == 5
    assert [i.position for i in ov.waiting] == [1, 2, 3, 4, 5]
    assert ov.waiting[0].title == "（無題）" and ov.waiting[-1].title == "late"
    assert ov.waiting[0].recorded_at == early.started_at
    assert set(ov.items()) == {s.id for s in (early, late, *same)}
    assert ov.can_start is True


def test_sessions_the_runner_will_not_pick_are_left_out(cfg, repo, paths, add_session):
    exhausted, stopped, waits = (add_session(f"2026-11-27T1{i}:00:00+09:00") for i in range(3))
    _fail(repo, exhausted.id, queue.MAX_ATTEMPTS)
    _advance(repo, stopped.id, Step.transcribe)
    queue.mark_cancelled(repo, _job(repo, stopped.id, "transcribe").id)  # later steps stay pending, blocked
    ov = queue_overview(cfg, repo, paths)
    assert _only(ov).session_id == waits.id
    assert ov.failed == 1 and ov.stopped == 1
    queue.cancel_session_jobs(repo, waits.id)
    ov = queue_overview(cfg, repo, paths)
    assert ov.waiting == [] and ov.can_start is False and ov.stopped == 2


# --- reasons --------------------------------------------------------------------------------------


def test_not_started_and_queue(cfg, repo, paths, add_session, live):
    a, b = add_session("2026-11-27T09:00:00+09:00"), add_session()
    ov = queue_overview(cfg, repo, paths)
    assert [i.reason for i in ov.waiting] == ["not_started"] * 2
    assert ov.runner_active is False and ov.running is None and ov.can_start is True

    job = _start(repo, a.id)
    queue.set_progress(repo, job.id, 0.5)
    live(session_id=a.id, job_id=job.id, step="preprocess")
    ov = queue_overview(cfg, repo, paths)
    r = ov.running
    assert (r.session_id, r.state, r.step, r.step_index, r.step_total) == (a.id, "running", Step.preprocess, 1, 6)
    assert r.progress == 0.5 and r.started_at == repo.get_job(job.id).started_at
    assert r.position is None and r.reason is None
    item = _only(ov)
    assert (item.session_id, item.reason, item.position) == (b.id, "queue", 1)
    assert ov.runner_active is True and ov.can_start is False
    assert ov.items()[a.id] is r


def test_running_row_counts_before_runner_json_names_it(cfg, repo, paths, add_session, live):
    s = add_session()
    _start(repo, s.id)
    live()  # mark_running comes first, runner.json right after
    ov = queue_overview(cfg, repo, paths)
    assert ov.running.session_id == s.id and ov.waiting == []


def test_running_location_is_where_it_really_runs(cfg, repo, paths, add_session, live):
    """After the fallback from Colab the job runs here, whatever the settings say."""
    s = add_session(enqueue=False)
    repo.update_session(s.id, locations={"transcribe": "colab"})
    queue.enqueue_session(repo, s.id)
    _advance(repo, s.id, Step.transcribe)
    assert _only(queue_overview(cfg, repo, paths, condition=NOT_MET)).location == "colab"
    job = _start(repo, s.id)
    queue.set_job_location(repo, job.id, "local")
    live(job_id=job.id)
    assert queue_overview(cfg, repo, paths).running.location == "local"


def test_stale_running_row_is_interrupted(cfg, repo, paths, add_session):
    first, stale = add_session("2026-11-27T09:00:00+09:00"), add_session()
    _advance(repo, stale.id, Step.assign)
    _start(repo, stale.id)
    ov = queue_overview(cfg, repo, paths)
    assert ov.running is None and ov.can_start is True
    assert [(i.session_id, i.reason) for i in ov.waiting] == [(first.id, "not_started"), (stale.id, "interrupted")]
    item = ov.waiting[1]
    assert item.state == "waiting" and item.step is Step.assign and item.step_index == 4 and item.position == 2
    assert item.progress == 0 and item.started_at is None
    queue.reset_stale_running(repo)  # what the next runner does first: the order stays
    assert [i.session_id for i in queue_overview(cfg, repo, paths).waiting] == [first.id, stale.id]


def test_runner_that_starts_between_the_two_looks(cfg, repo, paths, add_session, monkeypatch):
    s = add_session()
    job = _start(repo, s.id)
    answers = iter([None, {"pid": 4242, "job_id": job.id}])
    monkeypatch.setattr(control, "live_runner", lambda paths: next(answers))
    ov = queue_overview(cfg, repo, paths)
    assert ov.running is not None and ov.waiting == []


def test_retry_and_colab_carry_the_error(cfg, repo, paths, add_session):
    a = add_session("2026-11-27T09:00:00+09:00")
    _fail(repo, a.id, 2)
    b = add_session(enqueue=False)
    repo.update_session(b.id, locations={"transcribe": "colab"})
    queue.enqueue_session(repo, b.id)
    _advance(repo, b.id, Step.transcribe)
    queue.mark_waiting_colab(repo, _start(repo, b.id).id, "Colab を使えないため待機中：x")
    retry, colab = queue_overview(cfg, repo, paths, condition=NOT_MET).waiting
    assert (retry.reason, retry.attempts, retry.detail) == ("retry", 2, "RuntimeError: x")
    assert (colab.reason, colab.location, colab.detail) == ("colab", "colab", "Colab を使えないため待機中：x")
    assert not retry.blocked and not colab.blocked


@pytest.mark.parametrize(("setting", "reason"), [("on_power", "power"), ("on_idle", "idle")])
def test_run_condition(cfg, repo, paths, add_session, live, setting, reason):
    cfg.run_condition = setting
    heavy, _light = add_session("2026-11-27T09:00:00+09:00"), add_session()
    _advance(repo, heavy.id, Step.transcribe)
    ov = queue_overview(cfg, repo, paths, condition=NOT_MET)
    assert [i.reason for i in ov.waiting] == [reason, "not_started"]
    assert [i.blocked for i in ov.waiting] == [True, False]
    assert ov.blocked_by_condition is True and ov.can_start is True

    live()  # the runner goes on with the others
    ov = queue_overview(cfg, repo, paths, condition=NOT_MET)
    assert [i.reason for i in ov.waiting] == [reason, "queue"]
    live(ignore_conditions=True)  # run-once --force
    ov = queue_overview(cfg, repo, paths, condition=NOT_MET)
    assert [i.reason for i in ov.waiting] == ["queue", "queue"] and ov.blocked_by_condition is False


def test_retry_held_back_by_the_condition(cfg, repo, paths, add_session):
    """The reason stays "retry", but only a forced start gets it going."""
    s = add_session()
    _advance(repo, s.id, Step.transcribe)
    _fail(repo, s.id)
    ov = queue_overview(cfg, repo, paths, condition=NOT_MET)
    assert _only(ov).reason == "retry" and _only(ov).blocked is True and ov.blocked_by_condition is True


# --- the condition check ----------------------------------------------------------------------------


@pytest.fixture
def checks(monkeypatch):
    calls = []

    def check(cfg):
        calls.append(cfg.run_condition)
        return False, "x"

    monkeypatch.setattr(runner, "check_run_condition", check)
    return calls


def test_condition_is_not_checked_when_nothing_depends_on_it(cfg, repo, paths, add_session, live, checks):
    add_session()  # next: preprocess, a light step
    colab = add_session(enqueue=False)
    repo.update_session(colab.id, locations={"transcribe": "colab"})
    queue.enqueue_session(repo, colab.id)
    _advance(repo, colab.id, Step.transcribe)
    off = add_session()  # diarization switched off after queuing: the runner only skips the step
    _advance(repo, off.id, Step.diarize)
    repo.update_session(off.id, diarization_enabled=False)
    assert len(queue_overview(cfg, repo, paths).waiting) == 3
    heavy = add_session()
    _advance(repo, heavy.id, Step.transcribe)
    live(ignore_conditions=True)
    assert len(queue_overview(cfg, repo, paths).waiting) == 4
    assert checks == []


def test_condition_is_checked_once_and_cached(cfg, repo, paths, add_session, checks, monkeypatch):
    now = [100.0]
    monkeypatch.setattr(overview, "condition_cache", ConditionCache(clock=lambda: now[0]))
    for _ in range(2):
        _advance(repo, add_session().id, Step.transcribe)
    for _ in range(3):
        assert [i.reason for i in queue_overview(cfg, repo, paths).waiting] == ["power", "power"]
    assert checks == ["on_power"]
    now[0] += 9.9
    queue_overview(cfg, repo, paths)
    assert len(checks) == 1
    now[0] += 0.1
    queue_overview(cfg, repo, paths)
    assert len(checks) == 2
    cfg.run_condition = "on_idle"  # another setting: the old answer does not count
    queue_overview(cfg, repo, paths)
    assert checks[2:] == ["on_idle"]


# --- the current run ----------------------------------------------------------------------------------


def _shape(item):
    return item.kind, item.from_step, item.step, item.step_index, item.step_total


def test_first_run(cfg, repo, paths, add_session):
    s = add_session()
    assert _shape(_only(queue_overview(cfg, repo, paths))) == ("new", Step.preprocess, Step.preprocess, 1, 6)
    _advance(repo, s.id, Step.summarize)
    item = _only(queue_overview(cfg, repo, paths, condition=MET))
    assert _shape(item) == ("new", Step.preprocess, Step.summarize, 5, 6)


def test_first_run_without_diarization(cfg, repo, paths, add_session):
    s = add_session(diarization_enabled=False)
    _advance(repo, s.id, Step.summarize)
    item = _only(queue_overview(cfg, repo, paths, condition=MET))
    assert _shape(item) == ("new", Step.preprocess, Step.summarize, 4, 5)


def test_rerun_from_summarize(cfg, repo, paths, add_session):
    s = add_session()
    _advance(repo, s.id)
    queue.enqueue_session(repo, s.id, from_step=Step.summarize)
    item = _only(queue_overview(cfg, repo, paths, condition=MET))
    assert _shape(item) == ("rerun", Step.summarize, Step.summarize, 1, 2)
    assert item.queued_at == _job(repo, s.id, "summarize").queued_at
    _advance(repo, s.id, Step.export)
    item = _only(queue_overview(cfg, repo, paths))
    assert _shape(item) == ("rerun", Step.summarize, Step.export, 2, 2)


def test_full_rerun(cfg, repo, paths, add_session):
    s = add_session()
    _advance(repo, s.id)
    queue.enqueue_session(repo, s.id)
    assert _shape(_only(queue_overview(cfg, repo, paths))) == ("rerun", Step.preprocess, Step.preprocess, 1, 6)


def test_rename_after_the_run_only_refreshes_the_export(cfg, repo, paths, add_session):
    s = add_session()
    _advance(repo, s.id)
    queue.enqueue_session(repo, s.id, only=[Step.export])
    assert _shape(_only(queue_overview(cfg, repo, paths))) == ("refresh", Step.export, Step.export, 1, 1)


def test_rename_during_a_run_does_not_change_its_kind(cfg, repo, paths, add_session, live):
    s = add_session()
    _advance(repo, s.id, Step.transcribe)
    job = _start(repo, s.id)
    queue.enqueue_session(repo, s.id, only=[Step.export])
    assert _job(repo, s.id, "export").rerun is True
    live(job_id=job.id)
    assert _shape(queue_overview(cfg, repo, paths).running) == ("new", Step.preprocess, Step.transcribe, 2, 6)

    queue.mark_done(repo, job.id)
    _advance(repo, s.id)
    queue.enqueue_session(repo, s.id, from_step=Step.summarize)
    queue.enqueue_session(repo, s.id, only=[Step.export])
    item = _only(queue_overview(cfg, repo, paths, condition=MET))
    assert _shape(item) == ("rerun", Step.summarize, Step.summarize, 1, 2)


def test_rows_from_before_v5(cfg, repo, paths, add_session):
    s = add_session()
    _advance(repo, s.id, Step.summarize)
    repo.conn.execute("UPDATE jobs SET queued_at = NULL")
    item = _only(queue_overview(cfg, repo, paths, condition=MET))
    assert _shape(item) == ("new", Step.preprocess, Step.summarize, 5, 6) and item.queued_at is None
    _advance(repo, s.id)
    queue.enqueue_session(repo, s.id, from_step=Step.summarize)  # the earlier rows still have no queued_at
    item = _only(queue_overview(cfg, repo, paths, condition=MET))
    assert _shape(item) == ("rerun", Step.summarize, Step.summarize, 1, 2)


def test_unfinished_steps_always_belong_to_the_run(repo, add_session):
    s = add_session()
    _advance(repo, s.id, Step.transcribe)
    queue.enqueue_session(repo, s.id, only=[Step.preprocess])  # later steps were queued earlier, still pending
    assert [j.step for j in current_run(repo.list_jobs(s.id))] == queue.STEP_ORDER


# --- questions, agent, reads --------------------------------------------------------------------------


def test_questions(cfg, repo, paths, add_session, live):
    s = add_session(enqueue=False, title="会議")
    first = repo.add_question(s.id, "q1", "local")
    repo.add_question(s.id, "q2", "local")
    ov = queue_overview(cfg, repo, paths)
    assert ov.questions_waiting == 2 and ov.question is None and ov.can_start is True and ov.waiting == []
    repo.claim_question(first.id)
    ov = queue_overview(cfg, repo, paths)  # left by a killed runner: the next one answers it
    assert ov.questions_waiting == 2 and ov.question is None
    live(session_id=s.id, step="qa")
    ov = queue_overview(cfg, repo, paths)
    assert ov.question == {"session_id": s.id, "title": "会議"} and ov.questions_waiting == 1
    assert ov.running is None and ov.can_start is False


def test_agent_installed(cfg, repo, paths, launchd_env):
    assert queue_overview(cfg, repo, paths).agent_installed is False
    launchd_env.mkdir()
    launchd.plist_path(launchd.RUNONCE_LABEL).write_text("x")
    assert queue_overview(cfg, repo, paths).agent_installed is True
    assert launchd.LAUNCHCTL_CALLS == []


def test_reads_are_few_and_never_touch_the_texts(cfg, repo, paths, add_session):
    for i in range(12):
        s = add_session(f"2026-11-27T10:{i:02d}:00+09:00")
        _advance(repo, s.id, Step.summarize)
    seen: list[str] = []
    repo.conn.set_trace_callback(seen.append)
    ov = queue_overview(cfg, repo, paths, condition=MET)
    repo.conn.set_trace_callback(None)
    assert len(ov.waiting) == 12 and len(seen) <= 10
    assert not any(t in sql for sql in seen for t in ("segments", "summaries", "words", "UPDATE", "INSERT"))
    assert repo.conn.in_transaction is False


def test_with_a_real_runner(cfg, repo, paths, add_session, tmp_path):
    a, b = add_session("2026-11-27T09:00:00+09:00"), add_session()
    markers = tmp_path / "markers"
    markers.mkdir()
    proc = subprocess.Popen(
        [sys.executable, str(HELPER), "sleep", str(markers)],
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.monotonic() + 30
        while not (markers / "started").exists():
            assert proc.poll() is None and time.monotonic() < deadline
            time.sleep(0.05)
        ov = queue_overview(cfg, repo, paths, condition=NOT_MET)  # the helper runs with --force
        assert ov.runner_active is True and ov.running.session_id == a.id and ov.running.step is Step.transcribe
        assert [(i.session_id, i.reason) for i in ov.waiting] == [(b.id, "queue")]
        proc.kill()
        proc.wait()
        ov = queue_overview(cfg, repo, paths, condition=MET)
        assert ov.runner_active is False and ov.running is None
        assert [(i.session_id, i.reason) for i in ov.waiting] == [(a.id, "interrupted"), (b.id, "not_started")]
        assert _job(repo, a.id, "transcribe").state is JobState.running  # only looked at, not changed
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
