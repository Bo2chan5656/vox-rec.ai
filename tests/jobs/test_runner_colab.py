"""Runner + Colab (design §13.6): locations, run conditions, waiting_colab, fallback, VM lifetime.

The Colab pool is replaced by a fake through ``runner._make_colab_pool``; no CLI is ever run.
Colab steps are the ``FakeSteps`` colab variants (they call ``ctx.colab()`` like the real ones).
"""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from voicevault.colab.errors import ColabError, ColabUnavailable, RemoteError
from voicevault.jobs import queue, runner
from voicevault.jobs.runner import COLAB_WAITING_SINCE, run_pending
from voicevault.models import JobState, SessionStatus, Step

ALL_LOCAL = {"transcribe": "local", "diarize": "local", "summarize": "local"}


class FakeColabSession:
    name = "voicevault-deadbeef"
    accelerator = "T4"


class FakePool:
    def __init__(self, ctl: PoolControl) -> None:
        self.ctl = ctl
        self.get_calls = 0
        self.closed = 0
        self.active = False

    def get(self) -> FakeColabSession:
        self.get_calls += 1
        if self.ctl.unavailable is not None:
            raise self.ctl.unavailable
        if not self.active:
            self.active = True
            self.ctl.events.append("open")
        return FakeColabSession()

    def close(self) -> None:
        self.closed += 1
        if self.active:
            self.ctl.events.append("close")
        self.active = False


class PoolControl:
    def __init__(self) -> None:
        self.unavailable: Exception | None = None
        self.created: list[FakePool] = []
        self.events: list[str] = []


@pytest.fixture
def pools(monkeypatch: pytest.MonkeyPatch) -> PoolControl:
    ctl = PoolControl()

    def factory(cfg, paths):
        pool = FakePool(ctl)
        ctl.created.append(pool)
        return pool

    monkeypatch.setattr(runner, "_make_colab_pool", factory)
    return ctl


@pytest.fixture
def ccfg(cfg):
    """Colab enabled with the ``colab`` preset (transcribe / diarize / summarize on Colab)."""
    cfg.colab.enabled = True
    cfg.processing.preset = "colab"
    cfg.processing.colab_fallback_hours = 24
    cfg.run_condition = "on_power"
    return cfg


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> list[datetime]:
    now = [datetime(2026, 11, 27, 12, 0, 0).astimezone()]
    monkeypatch.setattr(runner, "_now", lambda: now[0])
    return now


def _jobs(repo, sid):
    return {j.step.value: j for j in repo.list_jobs(sid)}


def _states(repo, sid):
    return {k: j.state for k, j in _jobs(repo, sid).items()}


def _record_steps(steps, pools):
    steps.on_step = lambda ctx, step: pools.events.append(step.value)


# --- locations ------------------------------------------------------------------------------


def test_locations_recorded_and_colab_impls_used(ccfg, repo, steps, pools, add_session, sysstate):
    s = add_session()
    _record_steps(steps, pools)
    report = run_pending(ccfg)
    assert report.processed == [s.id] and report.colab_used is True
    jobs = _jobs(repo, s.id)
    assert {k: j.location for k, j in jobs.items()} == {
        "preprocess": "local",
        "transcribe": "colab",
        "diarize": "colab",
        "assign": "local",
        "summarize": "colab",
        "export": "local",
    }
    assert [(st, loc) for _, st, loc in steps.located] == [
        ("preprocess", "local"),
        ("transcribe", "colab"),
        ("diarize", "colab"),
        ("assign", "local"),
        ("summarize", "colab"),
        ("export", "local"),
    ]
    # one pool, VM opened once, returned as soon as no colab work was left (before export)
    assert len(pools.created) == 1
    pool = pools.created[0]
    assert pool.get_calls == 3 and pool.closed == 1
    assert pools.events == ["preprocess", "open", "transcribe", "diarize", "assign", "summarize", "close", "export"]


def test_colab_disabled_means_all_local_and_no_pool(ccfg, repo, steps, pools, add_session, sysstate):
    ccfg.colab.enabled = False
    s = add_session()
    report = run_pending(ccfg)
    assert report.processed == [s.id] and report.colab_used is False
    assert {j.location for j in repo.list_jobs(s.id)} == {"local"}
    assert pools.created == []


def test_session_locations_override_preset(ccfg, repo, steps, pools, add_session, sysstate):
    s = add_session()
    repo.update_session(s.id, locations={"diarize": "local"})
    run_pending(ccfg)
    jobs = _jobs(repo, s.id)
    assert jobs["transcribe"].location == "colab" and jobs["diarize"].location == "local"
    assert (s.id, "diarize", "local") in steps.located


# --- run condition --------------------------------------------------------------------------


def test_colab_steps_ignore_run_condition_local_heavy_waits(ccfg, repo, steps, pools, add_session, sysstate, notes):
    sysstate["ac"] = False
    local = add_session("2026-11-27T09:00:00+09:00")
    repo.update_session(local.id, locations=ALL_LOCAL)
    colab = add_session("2026-11-27T10:00:00+09:00")

    report = run_pending(ccfg)
    # the older, all-local session ran only its light step and waits for power ...
    assert steps.steps_of(local.id) == ["preprocess"]
    assert _states(repo, local.id)["transcribe"] is JobState.pending
    # ... without stopping the colab session, which finished on battery
    assert report.processed == [colab.id]
    assert repo.get_session(colab.id).status is SessionStatus.done
    assert report.skipped_reason and "電源" in report.skipped_reason
    assert [m for _, m in notes if "処理待ち" in m]


def test_local_heavy_step_between_colab_steps_waits(ccfg, repo, steps, pools, add_session, sysstate):
    sysstate["ac"] = False
    ccfg.processing.steps = {"diarize": "local"}
    s = add_session()
    report = run_pending(ccfg)
    assert steps.steps_of(s.id) == ["preprocess", "transcribe"]
    assert _states(repo, s.id)["diarize"] is JobState.pending
    assert report.skipped_reason
    # colab summarize is still ahead, but the session is blocked in this run -> VM returned
    assert pools.created[0].closed == 1

    sysstate["ac"] = True
    assert run_pending(ccfg).processed == [s.id]


# --- ColabUnavailable -----------------------------------------------------------------------


def test_unavailable_waits_blocks_session_and_notifies_once(
    ccfg, repo, steps, pools, add_session, sysstate, notes, clock
):
    pools.unavailable = ColabUnavailable("GPU が空いていません")
    a = add_session("2026-11-27T09:00:00+09:00")
    b = add_session("2026-11-27T09:30:00+09:00")
    c = add_session("2026-11-27T10:00:00+09:00")
    repo.update_session(c.id, locations=ALL_LOCAL)

    report = run_pending(ccfg)
    assert report.processed == [c.id] and report.failed == [] and report.colab_used is False
    for s in (a, b):
        jobs = _jobs(repo, s.id)
        assert steps.steps_of(s.id) == ["preprocess", "transcribe"]
        assert jobs["transcribe"].state is JobState.waiting_colab
        assert jobs["transcribe"].attempts == 0
        assert "GPU が空いていません" in jobs["transcribe"].error
        assert jobs["diarize"].state is JobState.pending
        fresh = repo.get_session(s.id)
        assert fresh.status is SessionStatus.colab_waiting
        assert fresh.meta[COLAB_WAITING_SINCE] == clock[0].isoformat(timespec="seconds")
    waiting = [m for _, m in notes if "Colab を使えないため待機" in m]
    assert waiting == ["Colab を使えないため待機しています：GPU が空いていません"]
    # Colab is not retried within the run once it failed
    assert sum(p.get_calls for p in pools.created) == 1
    assert all(p.closed >= 1 for p in pools.created)


def test_unavailable_raised_inside_step(ccfg, repo, steps, pools, add_session, sysstate, notes):
    s = add_session()
    steps.raises[("transcribe", "colab")] = ColabUnavailable("コンピューティング ユニットが足りません")
    report = run_pending(ccfg)
    assert report.failed == [] and report.colab_used is True  # the VM was rented before the error
    assert _states(repo, s.id)["transcribe"] is JobState.waiting_colab
    assert pools.created[0].closed >= 1


def test_waiting_colab_job_is_retried_on_next_run(ccfg, repo, steps, pools, add_session, sysstate, notes, clock):
    pools.unavailable = ColabUnavailable("GPU が空いていません")
    s = add_session()
    run_pending(ccfg)
    assert _states(repo, s.id)["transcribe"] is JobState.waiting_colab

    pools.unavailable = None
    clock[0] += timedelta(hours=1)
    report = run_pending(ccfg)
    assert report.processed == [s.id] and report.colab_used is True
    assert steps.steps_of(s.id).count("transcribe") == 2
    fresh = repo.get_session(s.id)
    assert fresh.status is SessionStatus.done
    assert COLAB_WAITING_SINCE not in fresh.meta


def test_pick_next_finds_waiting_colab_session_behind_blocked_oldest(ccfg, repo, steps, pools, add_session, sysstate):
    bad = add_session("2026-11-27T09:00:00+09:00")
    repo.update_session(bad.id, locations=ALL_LOCAL)
    steps.raises[(bad.id, "preprocess")] = RuntimeError("bad audio")
    # a later session whose only open job is a waiting_colab summarize (re-summarize: export stays done)
    later = add_session("2026-11-27T10:00:00+09:00")
    repo.conn.execute("UPDATE jobs SET state = 'done' WHERE session_id = ?", (later.id,))
    repo.conn.execute(
        "UPDATE jobs SET state = 'waiting_colab', error = 'x' WHERE session_id = ? AND step = 'summarize'",
        (later.id,),
    )
    queue.refresh_session_status(repo, later.id)

    report = run_pending(ccfg)
    assert report.failed == [bad.id]
    assert steps.steps_of(later.id) == ["summarize"]
    assert report.processed == [later.id]


# --- fallback -------------------------------------------------------------------------------


def test_fallback_to_local_after_hours(ccfg, repo, steps, pools, add_session, sysstate, notes, clock):
    pools.unavailable = ColabUnavailable("GPU が空いていません")
    s = add_session()
    run_pending(ccfg)
    assert _states(repo, s.id)["transcribe"] is JobState.waiting_colab

    clock[0] += timedelta(hours=23, minutes=59)
    run_pending(ccfg)
    assert _states(repo, s.id)["transcribe"] is JobState.waiting_colab
    assert (s.id, "transcribe", "local") not in steps.located

    clock[0] += timedelta(minutes=1)  # 24 h since the session started waiting
    report = run_pending(ccfg)
    assert report.processed == [s.id]
    jobs = _jobs(repo, s.id)
    for step in ("transcribe", "diarize", "summarize"):
        assert jobs[step].state is JobState.done
        assert jobs[step].location == "local"
        assert (s.id, step, "local") in steps.located
    fallback = [m for _, m in notes if "Mac で処理します" in m]
    assert fallback == ["Colab を使えない状態が続いたため、Mac で処理します"]
    assert COLAB_WAITING_SINCE not in repo.get_session(s.id).meta  # finished: start afresh next time


def test_fallback_uses_preset_waiting_time(ccfg, repo, steps, pools, add_session, sysstate, notes):
    pools.unavailable = ColabUnavailable("GPU が空いていません")
    old = (datetime.now().astimezone() - timedelta(hours=30)).isoformat(timespec="seconds")
    s = add_session(meta={COLAB_WAITING_SINCE: old})
    assert run_pending(ccfg).processed == [s.id]
    assert _jobs(repo, s.id)["transcribe"].location == "local"


def test_fallback_respects_run_condition(ccfg, repo, steps, pools, add_session, sysstate, notes):
    pools.unavailable = ColabUnavailable("GPU が空いていません")
    old = (datetime.now().astimezone() - timedelta(hours=30)).isoformat(timespec="seconds")
    s = add_session(meta={COLAB_WAITING_SINCE: old})
    sysstate["ac"] = False
    report = run_pending(ccfg)
    job = _jobs(repo, s.id)["transcribe"]
    assert job.state is JobState.waiting_colab and "電源" in job.error
    assert (s.id, "transcribe", "local") not in steps.located
    assert report.skipped_reason and "電源" in report.skipped_reason


def test_no_fallback_when_hours_is_zero(ccfg, repo, steps, pools, add_session, sysstate, notes):
    ccfg.processing.colab_fallback_hours = 0
    pools.unavailable = ColabUnavailable("GPU が空いていません")
    old = (datetime.now().astimezone() - timedelta(hours=1000)).isoformat(timespec="seconds")
    s = add_session(meta={COLAB_WAITING_SINCE: old})
    run_pending(ccfg)
    assert _states(repo, s.id)["transcribe"] is JobState.waiting_colab
    assert (s.id, "transcribe", "local") not in steps.located
    assert not [m for _, m in notes if "Mac で処理します" in m]


def test_waiting_since_cleared_after_colab_success(ccfg, repo, steps, pools, add_session, sysstate):
    recent = (datetime.now().astimezone() - timedelta(hours=1)).isoformat(timespec="seconds")
    add_session(meta={COLAB_WAITING_SINCE: recent, "other": 1})
    seen: dict[str, dict] = {}

    def capture(ctx, step):
        if step is Step.diarize:
            seen["meta"] = ctx.repo.get_session(ctx.session.id).meta

    steps.on_step = capture
    run_pending(ccfg)
    assert seen["meta"] == {"other": 1}  # cleared right after the colab transcribe succeeded


# --- other colab errors ---------------------------------------------------------------------


@pytest.mark.parametrize("exc", [RemoteError("CUDA out of memory", remote_traceback="tb"), ColabError("upload 失敗")])
def test_colab_errors_are_normal_failures(ccfg, repo, steps, pools, add_session, sysstate, notes, exc):
    s = add_session()
    steps.raises[("transcribe", "colab")] = exc
    report = run_pending(ccfg)
    assert report.failed == [s.id]
    job = _jobs(repo, s.id)["transcribe"]
    assert job.state is JobState.failed and job.attempts == 1
    assert repo.get_session(s.id).status is SessionStatus.failed
    assert [m for _, m in notes if "処理に失敗しました（transcribe）" in m]
    assert pools.created[0].closed == 1  # nothing else to do on Colab -> VM returned


# --- VM lifetime ----------------------------------------------------------------------------


class Crash(BaseException):
    pass


def test_pool_closed_in_finally_on_crash(ccfg, repo, steps, pools, add_session, sysstate):
    add_session()
    steps.raises[("transcribe", "colab")] = Crash()
    with pytest.raises(Crash):
        run_pending(ccfg)
    assert pools.created[0].closed == 1
    assert pools.events == ["open", "close"]


def test_pool_reopened_when_colab_work_appears_after_close(ccfg, repo, steps, pools, add_session, sysstate):
    a = add_session("2026-11-27T09:00:00+09:00")
    added: list[str] = []

    def enqueue_more(ctx, step):
        pools.events.append(step.value)
        if step is Step.export and not added:
            added.append(add_session("2026-11-27T10:00:00+09:00").id)

    steps.on_step = enqueue_more
    report = run_pending(ccfg)
    assert report.processed == [a.id, added[0]] and report.colab_used is True
    assert len(pools.created) == 2 and all(p.closed == 1 for p in pools.created)
    assert pools.events.count("open") == 2 and pools.events.count("close") == 2


def test_no_pool_when_no_colab_step_runs(ccfg, repo, steps, pools, add_session, sysstate):
    s = add_session()
    repo.update_session(s.id, locations=ALL_LOCAL)
    report = run_pending(ccfg)
    assert report.processed == [s.id] and report.colab_used is False
    assert pools.created == []


# --- diarize disabled -----------------------------------------------------------------------


def test_waiting_colab_diarize_skipped_when_diarization_disabled(ccfg, repo, steps, pools, add_session, sysstate):
    s = add_session(diarization_enabled=False)
    repo.conn.execute(
        "UPDATE jobs SET state = 'done' WHERE session_id = ? AND step IN ('preprocess', 'transcribe')", (s.id,)
    )
    repo.conn.execute(
        "UPDATE jobs SET state = 'waiting_colab', error = 'x' WHERE session_id = ? AND step = 'diarize'", (s.id,)
    )
    report = run_pending(ccfg)
    assert report.processed == [s.id]
    assert _states(repo, s.id)["diarize"] is JobState.skipped
    assert "diarize" not in steps.steps_of(s.id)
