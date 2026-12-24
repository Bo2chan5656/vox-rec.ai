from __future__ import annotations

import fcntl
import os
import sys
import time
from types import SimpleNamespace

import pytest

from voicevault.ingest import scan
from voicevault.jobs import queue, runner
from voicevault.jobs.runner import RunReport, check_run_condition, run_once, run_pending
from voicevault.models import JobState, SessionStatus, Step
from voicevault.recorder import sessionize


def _states(repo, sid):
    return {j.step.value: j.state for j in repo.list_jobs(sid)}


# --- ordering, skipping ---------------------------------------------------------------------


def test_ordering_oldest_session_first(cfg, repo, steps, add_session, sysstate):
    newer = add_session("2026-11-27T12:00:00+09:00")
    older = add_session("2026-11-27T09:00:00+09:00")
    report = run_pending(cfg)
    assert report.skipped_reason is None
    assert report.processed == [older.id, newer.id]
    order = [sid for sid, _ in steps.calls]
    assert order == [older.id] * 6 + [newer.id] * 6
    assert steps.steps_of(older.id) == ["preprocess", "transcribe", "diarize", "assign", "summarize", "export"]
    assert repo.get_session(older.id).status is SessionStatus.done


def test_session_id_restricts_run(cfg, repo, steps, add_session, sysstate):
    a = add_session("2026-11-27T09:00:00+09:00")
    b = add_session("2026-11-27T10:00:00+09:00")
    report = run_pending(cfg, session_id=b.id)
    assert report.processed == [b.id]
    assert steps.steps_of(a.id) == []
    assert all(s is JobState.pending for s in _states(repo, a.id).values())


def test_diarize_skipped_when_disabled(cfg, repo, steps, add_session, sysstate):
    s = add_session(diarization_enabled=False)
    # Force the diarize row back to pending: the runner itself must skip it (not rely on enqueue).
    repo.conn.execute("UPDATE jobs SET state = 'pending' WHERE session_id = ? AND step = 'diarize'", (s.id,))
    report = run_pending(cfg)
    assert report.processed == [s.id]
    assert "diarize" not in steps.steps_of(s.id)
    assert _states(repo, s.id)["diarize"] is JobState.skipped
    assert steps.steps_of(s.id) == ["preprocess", "transcribe", "assign", "summarize", "export"]


def test_diarize_runs_when_enabled(cfg, repo, steps, add_session, sysstate):
    s = add_session(diarization_enabled=True)
    run_pending(cfg)
    assert "diarize" in steps.steps_of(s.id)


# --- failure / retry ------------------------------------------------------------------------


def test_failure_then_retry_then_exhausted(cfg, repo, steps, add_session, sysstate, notes):
    s = add_session()
    steps.raises["transcribe"] = RuntimeError("boom " * 100)

    r1 = run_pending(cfg)
    assert r1.failed == [s.id] and r1.processed == []
    job = {j.step.value: j for j in repo.list_jobs(s.id)}["transcribe"]
    assert job.state is JobState.failed and job.attempts == 1
    assert job.error.startswith("RuntimeError: boom") and len(job.error) <= runner.MAX_ERROR_CHARS
    assert "\n" not in job.error
    assert repo.get_session(s.id).status is SessionStatus.failed
    # the same run did not retry the failed job
    assert steps.steps_of(s.id).count("transcribe") == 1

    run_pending(cfg)
    run_pending(cfg)
    job = {j.step.value: j for j in repo.list_jobs(s.id)}["transcribe"]
    assert job.attempts == queue.MAX_ATTEMPTS
    assert steps.steps_of(s.id).count("transcribe") == 3

    run_pending(cfg)  # attempts exhausted: not tried again
    assert steps.steps_of(s.id).count("transcribe") == 3
    assert steps.steps_of(s.id) == ["preprocess"] + ["transcribe"] * 3

    # failure notifications mention the step; the last one says retries are exhausted
    fails = [m for _, m in notes if "失敗" in m]
    assert len(fails) == 3 and all("transcribe" in m for m in fails)
    assert "上限" in fails[-1] and "再試行します" in fails[0]


def test_retry_succeeds_after_transient_failure(cfg, repo, steps, add_session, sysstate):
    s = add_session()
    steps.raises["summarize"] = RuntimeError("llm down")
    assert run_pending(cfg).failed == [s.id]
    del steps.raises["summarize"]
    report = run_pending(cfg)
    assert report.processed == [s.id] and report.failed == []
    assert repo.get_session(s.id).status is SessionStatus.done


def test_failure_does_not_stop_other_sessions(cfg, repo, steps, add_session, sysstate):
    bad = add_session("2026-11-27T09:00:00+09:00")
    good = add_session("2026-11-27T10:00:00+09:00")
    steps.raises[(bad.id, "preprocess")] = ValueError("bad audio")
    report = run_pending(cfg)
    assert report.failed == [bad.id]
    assert report.processed == [good.id]
    assert steps.steps_of(bad.id) == ["preprocess"]
    assert repo.get_session(good.id).status is SessionStatus.done


def test_traceback_goes_to_log_not_db(cfg, repo, paths, steps, add_session, sysstate):
    add_session()
    steps.raises["preprocess"] = RuntimeError("kaboom")
    run_pending(cfg)
    logtext = (paths.logs / "runner.log").read_text(encoding="utf-8")
    assert "Traceback (most recent call last)" in logtext and "kaboom" in logtext
    assert "Traceback" not in repo.list_jobs()[0].error


# --- conditions -----------------------------------------------------------------------------


def test_check_run_condition_variants(cfg, sysstate):
    cfg.run_condition = "immediate"
    sysstate["ac"] = False
    assert check_run_condition(cfg)[0] is True

    cfg.run_condition = "on_power"
    ok, reason = check_run_condition(cfg)
    assert ok is False and "電源" in reason
    sysstate["ac"] = True
    assert check_run_condition(cfg)[0] is True

    cfg.run_condition = "on_idle"
    cfg.idle_minutes = 5
    sysstate["idle"] = 299.0
    ok, reason = check_run_condition(cfg)
    assert ok is False and "5分" in reason
    sysstate["idle"] = 300.0
    assert check_run_condition(cfg)[0] is True
    sysstate["idle"] = None  # unknown -> do not block forever
    assert check_run_condition(cfg)[0] is True


def test_conditions_block_and_force_overrides(cfg, repo, steps, add_session, sysstate, notes):
    s = add_session()
    sysstate["ac"] = False
    report = run_pending(cfg)
    assert report.skipped_reason and "電源" in report.skipped_reason
    # Phase 1b (design §13.6): light steps run regardless; the local heavy step (transcribe) waits
    assert steps.steps_of(s.id) == ["preprocess"]
    states = _states(repo, s.id)
    assert states.pop("preprocess") is JobState.done
    assert all(st is JobState.pending for st in states.values())
    assert len(notes) == 1 and "処理待ち" in notes[0][1]

    forced = run_pending(cfg, ignore_conditions=True)
    assert forced.skipped_reason is None and forced.processed == [s.id]


def test_condition_checked_before_every_step(cfg, repo, steps, add_session, sysstate, notes):
    s = add_session()

    def unplug_after_first(ctx, step):
        sysstate["ac"] = False

    steps.on_step = unplug_after_first
    report = run_pending(cfg)
    assert steps.steps_of(s.id) == ["preprocess"]
    assert report.skipped_reason and report.processed == []
    assert _states(repo, s.id)["preprocess"] is JobState.done
    assert _states(repo, s.id)["transcribe"] is JobState.pending


def test_no_pending_work_means_no_skip_and_no_notification(cfg, steps, sysstate, notes):
    sysstate["ac"] = False
    report = run_pending(cfg)
    assert report.skipped_reason is None and notes == []


def test_waiting_notification_at_most_once_per_6h(cfg, paths, steps, add_session, sysstate, notes):
    add_session()
    sysstate["ac"] = False
    run_pending(cfg)
    run_pending(cfg)
    assert len(notes) == 1
    marker = paths.run / runner.WAITING_MARKER
    assert marker.exists()

    five_h = time.time() - 5 * 3600
    os.utime(marker, (five_h, five_h))
    run_pending(cfg)
    assert len(notes) == 1

    seven_h = time.time() - 7 * 3600
    os.utime(marker, (seven_h, seven_h))
    run_pending(cfg)
    assert len(notes) == 2


# --- lock, stale ----------------------------------------------------------------------------


def test_lock_contention_returns_already_running(cfg, paths, steps, add_session, sysstate):
    add_session()
    fd = os.open(paths.runner_lock, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        report = run_pending(cfg)
        assert report == RunReport(processed=[], failed=[], skipped_reason="already_running")
        assert steps.calls == []
    finally:
        os.close(fd)
    assert run_pending(cfg).skipped_reason is None  # released again
    assert steps.calls


def test_lock_released_after_run_even_on_failure(cfg, paths, steps, add_session, sysstate):
    add_session()
    steps.raises["preprocess"] = RuntimeError("x")
    run_pending(cfg)
    fd = os.open(paths.runner_lock, os.O_RDWR)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)  # would raise if still held
    finally:
        os.close(fd)


def test_stale_running_is_reset_and_rerun(cfg, repo, steps, add_session, sysstate):
    s = add_session()
    first = queue.next_pending(repo)[1]
    queue.mark_running(repo, first.id)  # a previous runner died here
    report = run_pending(cfg)
    assert report.processed == [s.id]
    assert steps.steps_of(s.id)[0] == "preprocess"
    assert repo.get_job(first.id).attempts == 0  # an interrupted run is not a failure


# --- notifications --------------------------------------------------------------------------


def test_done_notification_uses_title_or_datetime(cfg, repo, steps, add_session, sysstate, notes):
    titled = add_session("2026-11-27T09:00:00+09:00", title="定例ミーティング")
    plain = add_session("2026-11-27T10:30:00+09:00")
    run_pending(cfg)
    msgs = [m for _, m in notes]
    assert "要約ができました：定例ミーティング" in msgs
    assert "要約ができました：2026-11-27 10:30" in msgs
    assert [t for t, _ in notes] == ["VoiceVault", "VoiceVault"]
    assert titled.id and plain.id


def test_export_refresh_is_not_announced_as_a_new_summary(cfg, repo, steps, add_session, sysstate, notes):
    s = add_session(title="定例ミーティング")
    run_pending(cfg)
    notes.clear()

    queue.enqueue_session(repo, s.id, only=[Step.export])  # what a speaker rename or merge does
    report = run_pending(cfg)
    assert report.processed == [s.id]
    assert steps.steps_of(s.id)[-1] == "export"
    assert notes == []

    queue.enqueue_session(repo, s.id, from_step=Step.summarize)
    run_pending(cfg)
    assert notes == [("VoiceVault", "要約ができました：定例ミーティング")]


def test_first_export_in_a_later_run_is_announced(cfg, repo, steps, add_session, sysstate, notes):
    s = add_session(title="定例ミーティング")
    for job in repo.list_jobs(s.id):  # the previous run ended just before the export
        if job.step is not Step.export:
            queue.mark_running(repo, job.id)
            queue.mark_done(repo, job.id)
    run_pending(cfg)
    assert steps.steps_of(s.id) == ["export"]
    assert notes == [("VoiceVault", "要約ができました：定例ミーティング")]


def test_title_set_by_summarize_step_is_used(cfg, repo, steps, add_session, sysstate, notes):
    s = add_session()

    def set_title(ctx, step):
        if step is Step.summarize:
            ctx.repo.update_session(ctx.session.id, title="自動タイトル")

    steps.on_step = set_title
    run_pending(cfg)
    assert notes == [("VoiceVault", "要約ができました：自動タイトル")]
    assert s.id


def test_notify_errors_do_not_break_runner(cfg, repo, steps, add_session, sysstate, monkeypatch):
    s = add_session()

    def broken(*a, **k):
        raise OSError("no osascript")

    monkeypatch.setattr(runner, "notify", broken)
    assert run_pending(cfg).processed == [s.id]


# --- progress -------------------------------------------------------------------------------


def test_progress_reporter_throttles_to_one_write_per_second(repo, monkeypatch):
    written: list[float] = []
    monkeypatch.setattr(queue, "set_progress", lambda r, j, v: written.append(v))
    now = [100.0]
    report = runner.make_progress_reporter(repo, 1, clock=lambda: now[0])
    for t, v in [(0.0, 0.0), (0.2, 0.1), (0.9, 0.2), (1.0, 0.3), (1.5, 0.4), (2.05, 0.5), (2.5, 0.6)]:
        now[0] = 100.0 + t
        report(v)
    assert written == [0.0, 0.3, 0.5]


def test_progress_reporter_swallows_db_errors(repo, monkeypatch):
    def boom(*a):
        raise RuntimeError("db locked")

    monkeypatch.setattr(queue, "set_progress", boom)
    runner.make_progress_reporter(repo, 1)(0.5)  # must not raise


def test_step_progress_is_throttled_in_real_run(cfg, repo, steps, add_session, sysstate, monkeypatch):
    add_session()
    writes: list[float] = []
    real = queue.set_progress
    monkeypatch.setattr(queue, "set_progress", lambda r, j, v: (writes.append(v), real(r, j, v)))

    def spam(ctx, step):
        if step is Step.transcribe:
            for i in range(200):
                ctx.progress(i / 200)

    steps.on_step = spam
    run_pending(cfg)
    assert len(writes) == 1  # 200 calls within a fraction of a second -> one write


# --- memory ---------------------------------------------------------------------------------


def test_free_memory_calls_torch_mps_when_loaded(monkeypatch):
    calls: list[str] = []
    fake = SimpleNamespace(
        mps=SimpleNamespace(empty_cache=lambda: calls.append("empty")),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
    )
    monkeypatch.setitem(sys.modules, "torch", fake)
    runner.free_memory()
    assert calls == ["empty"]


def test_free_memory_never_imports_torch(monkeypatch):
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    runner.free_memory()
    assert "torch" not in sys.modules


def test_free_memory_survives_torch_errors(monkeypatch):
    fake = SimpleNamespace(
        mps=SimpleNamespace(empty_cache=lambda: 1 / 0),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
    )
    monkeypatch.setitem(sys.modules, "torch", fake)
    runner.free_memory()


# --- run_once -------------------------------------------------------------------------------


def test_run_once_calls_ingest_then_recover_then_pending(cfg, steps, add_session, sysstate, monkeypatch):
    s = add_session()
    order: list[str] = []
    monkeypatch.setattr(
        scan, "import_from_mounted_devices", lambda c, r, p: (order.append("ingest"), scan.ImportReport())[1]
    )
    monkeypatch.setattr(sessionize, "recover_orphans", lambda c, r, p, **k: (order.append("recover"), [])[1])
    steps.on_step = lambda ctx, step: order.append(f"step:{step.value}") if step is Step.preprocess else None
    report = run_once(cfg)
    assert order == ["ingest", "recover", "step:preprocess"]
    assert report.processed == [s.id]


def test_run_once_no_ingest_skips_ingest(cfg, steps, sysstate, monkeypatch):
    order: list[str] = []
    monkeypatch.setattr(scan, "import_from_mounted_devices", lambda c, r, p: order.append("ingest"))
    monkeypatch.setattr(sessionize, "recover_orphans", lambda c, r, p, **k: (order.append("recover"), [])[1])
    run_once(cfg, ingest=False)
    assert order == ["recover"]


@pytest.mark.parametrize("exc", [NotImplementedError(), RuntimeError("usb gone"), OSError("io")])
def test_run_once_tolerates_stage_errors(cfg, steps, add_session, sysstate, monkeypatch, exc):
    s = add_session()

    def boom(*a, **k):
        raise exc

    monkeypatch.setattr(scan, "import_from_mounted_devices", boom)
    monkeypatch.setattr(sessionize, "recover_orphans", boom)
    report = run_once(cfg)
    assert report.processed == [s.id]


def test_run_once_ignore_conditions(cfg, steps, add_session, sysstate, monkeypatch):
    s = add_session()
    sysstate["ac"] = False
    monkeypatch.setattr(scan, "import_from_mounted_devices", lambda c, r, p: scan.ImportReport())
    monkeypatch.setattr(sessionize, "recover_orphans", lambda c, r, p, **k: [])
    assert run_once(cfg).skipped_reason
    assert run_once(cfg, ignore_conditions=True).processed == [s.id]


def test_short_error():
    assert runner.short_error(ValueError("a\nb")) == "ValueError: a"
    assert runner.short_error(KeyError()) == "KeyError"
    assert len(runner.short_error(RuntimeError("x" * 1000))) == runner.MAX_ERROR_CHARS
