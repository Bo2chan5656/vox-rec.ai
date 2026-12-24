"""Stopping processing (design §14): the runner's SIGTERM handling, runner.json and request_stop."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from typer.testing import CliRunner

from voicevault.cli import app
from voicevault.colab import session as colab_session
from voicevault.jobs import control, queue, runner
from voicevault.jobs.runner import run_pending
from voicevault.models import JobState, SessionStatus, Step

HELPER = Path(__file__).with_name("stop_helper.py")
STOP_REASON = "停止しました（再処理でやり直せます）"


def _states(repo, sid):
    return {j.step: j.state for j in repo.list_jobs(sid)}


def _job(repo, sid, step):
    return next(j for j in repo.list_jobs(sid) if j.step is step)


def _colab_session(add_session, repo, started_at="2026-11-27T10:00:00+09:00"):
    """Session whose transcribe runs on Colab (explicit per-session choice; Colab need not be enabled)."""
    s = add_session(started_at, enqueue=False)
    repo.update_session(s.id, locations={"transcribe": "colab"})
    queue.enqueue_session(repo, s.id)
    return repo.get_session(s.id)


def _lock_free(paths) -> bool:
    fd = control._try_lock(paths)
    control._unlock(fd)
    return fd is not None


class FakePool:
    def __init__(self) -> None:
        self.closed = 0

    def get(self):
        from types import SimpleNamespace

        return SimpleNamespace(name="vv-test-1", accelerator="T4")

    def close(self) -> None:
        self.closed += 1


@pytest.fixture
def pool(monkeypatch) -> FakePool:
    p = FakePool()
    monkeypatch.setattr(runner, "_make_colab_pool", lambda cfg, paths: p)
    return p


# --- in-process: SIGTERM inside a step ------------------------------------------------------------


def test_sigterm_mid_step_cancels_job_and_cleans_up(cfg, repo, paths, steps, add_session, sysstate, notes, pool):
    a = _colab_session(add_session, repo, "2026-11-27T09:00:00+09:00")
    b = add_session("2026-11-27T10:00:00+09:00")
    seen: dict = {}

    def on_step(ctx, step):
        if ctx.session.id == a.id and step is Step.transcribe:
            seen["runner"] = runner.read_runner_json(paths)
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(5)  # interrupted by RunnerStopped
            seen["not_reached"] = True

    steps.on_step = on_step
    previous = signal.getsignal(signal.SIGTERM)
    report = run_pending(cfg)

    assert report.stopped is True
    assert "not_reached" not in seen
    info = seen["runner"]
    assert info["pid"] == os.getpid() and info["session_id"] == a.id
    assert info["step"] == "transcribe" and info["location"] == "colab" and info["started_at"]
    assert info["job_id"] == _job(repo, a.id, Step.transcribe).id

    job = _job(repo, a.id, Step.transcribe)
    assert job.state is JobState.cancelled and job.error == STOP_REASON
    assert _states(repo, a.id)[Step.diarize] is JobState.pending  # blocked behind the cancelled step
    assert repo.get_session(a.id).status is SessionStatus.stopped
    assert all(st is JobState.pending for st in _states(repo, b.id).values())  # other session untouched
    assert steps.steps_of(b.id) == []
    assert pool.closed == 1  # VM returned
    assert not runner.runner_json_path(paths).exists()
    assert _lock_free(paths)
    assert signal.getsignal(signal.SIGTERM) == previous  # handler restored
    assert ("VoiceVault", "処理を停止しました") in notes


def test_sigterm_during_colab_close_is_deferred(cfg, repo, paths, steps, add_session, sysstate, pool, monkeypatch):
    """A stop that arrives while the VM is being returned does not cut that short."""
    s = _colab_session(add_session, repo)
    events: list[str] = []

    def close() -> None:
        events.append("close-start")
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(0.05)
        events.append("close-end")

    monkeypatch.setattr(pool, "close", close)
    report = run_pending(cfg)
    assert events[:2] == ["close-start", "close-end"]
    assert report.stopped is True
    # the stop came between jobs: nothing was running, so nothing is cancelled; later steps wait
    assert JobState.cancelled not in _states(repo, s.id).values()
    assert _states(repo, s.id)[Step.transcribe] is JobState.done


def test_job_cancelled_between_pick_and_start_is_not_run(cfg, repo, steps, add_session, sysstate, monkeypatch):
    s = add_session()
    original = runner._pick_next

    def pick(repo_, session_id, blocked):
        item = original(repo_, session_id, blocked)
        if item is not None:
            queue.mark_cancelled(repo_, item[1].id)
        return item

    monkeypatch.setattr(runner, "_pick_next", pick)
    report = run_pending(cfg)
    assert steps.calls == []
    assert report.stopped is False
    assert _states(repo, s.id)[Step.preprocess] is JobState.cancelled
    assert repo.get_session(s.id).status is SessionStatus.stopped


def test_runner_json_removed_after_normal_run(cfg, repo, paths, steps, add_session, sysstate):
    add_session()
    seen = []
    steps.on_step = lambda ctx, step: seen.append(runner.read_runner_json(paths)["step"])
    run_pending(cfg)
    assert seen == [s.value for s in queue.STEP_ORDER]
    assert not runner.runner_json_path(paths).exists()


@pytest.mark.parametrize("force", [False, True])
def test_runner_json_ignore_conditions(cfg, repo, paths, steps, add_session, sysstate, monkeypatch, force):
    """Written from the start of the run (before any job) and kept while jobs come and go (design §20)."""
    add_session()
    seen = []
    loop = runner._loop

    def spy(*args, **kw):
        seen.append(runner.read_runner_json(paths))
        return loop(*args, **kw)

    monkeypatch.setattr(runner, "_loop", spy)
    steps.on_step = lambda ctx, step: seen.append(runner.read_runner_json(paths))
    run_pending(cfg, ignore_conditions=force)
    assert len(seen) == 1 + len(queue.STEP_ORDER)
    assert seen[0]["session_id"] is None and seen[1]["session_id"]
    assert all(info["ignore_conditions"] is force for info in seen)


# --- request_stop without a live runner -----------------------------------------------------------


def test_request_stop_nothing_to_stop(cfg, repo, add_session):
    r = control.request_stop(cfg)
    assert r.stopped_runner is False and r.cancelled_jobs == 0 and r.colab_stopped == []
    assert r.message == "停止する処理はありません。"
    s = add_session(enqueue=False)
    r = control.request_stop(cfg, session_id=s.id)
    assert r.message == "この録音には停止する処理はありません。"
    with pytest.raises(LookupError):
        control.request_stop(cfg, session_id="20990101-000000-abcd")


def test_request_stop_session_cancels_queued_jobs(cfg, repo, add_session):
    a = add_session("2026-11-27T09:00:00+09:00")
    b = add_session("2026-11-27T10:00:00+09:00")
    r = control.request_stop(cfg, session_id=a.id)
    assert r.stopped_runner is False and r.cancelled_jobs == 6
    assert "ジョブ 6 件を停止しました" in r.message
    assert all(st is JobState.cancelled for st in _states(repo, a.id).values())
    assert repo.get_session(a.id).status is SessionStatus.stopped
    assert all(st is JobState.pending for st in _states(repo, b.id).values())


def test_request_stop_without_id_cancels_nothing_queued(cfg, repo, add_session):
    s = add_session()
    r = control.request_stop(cfg)
    assert r.cancelled_jobs == 0 and r.message == "停止する処理はありません。"
    assert all(st is JobState.pending for st in _states(repo, s.id).values())


def test_request_stop_after_killed_runner(cfg, repo, paths, add_session):
    """A killed runner left a running row and a runner.json with a dead pid: converted, not signalled."""
    s = add_session()
    first = queue.next_pending(repo)[1]
    queue.mark_running(repo, first.id)
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    runner.runner_json_path(paths).write_text(
        json.dumps({"pid": dead.pid, "session_id": s.id, "job_id": first.id, "step": "preprocess"})
    )
    assert control.live_runner(paths) is None
    for sid in (None, s.id):
        if sid is None:
            r = control.request_stop(cfg)
            assert r.cancelled_jobs == 1  # only the stale running row
            assert _states(repo, s.id)[Step.transcribe] is JobState.pending
        else:
            r = control.request_stop(cfg, session_id=sid)
            assert r.cancelled_jobs == 5
    assert r.stopped_runner is False
    assert all(st is JobState.cancelled for st in _states(repo, s.id).values())
    assert repo.get_session(s.id).status is SessionStatus.stopped


def test_request_stop_cleans_up_leftover_colab_vm(cfg, repo, paths, add_session, monkeypatch):
    s = add_session()
    calls = []

    def fake_cleanup(cfg_, paths_, *, cli=None):
        calls.append(paths_.run)
        return ["vv-test-1"]

    monkeypatch.setattr(colab_session, "cleanup_orphans", fake_cleanup)
    r = control.request_stop(cfg, session_id=s.id)
    assert calls == []  # no colab.json: no network call
    colab_session.colab_json_path(paths).write_text(json.dumps({"name": "vv-test-1", "pid": 999999}))
    r = control.request_stop(cfg, session_id=s.id)
    assert calls == [paths.run]
    assert r.colab_stopped == ["vv-test-1"] and "vv-test-1" in r.message


def test_request_stop_reports_colab_cleanup_failure(cfg, repo, paths, monkeypatch):
    from voicevault.colab.errors import ColabUnavailable

    def broken(*a, **k):
        raise ColabUnavailable("Colab CLI が見つかりません")

    monkeypatch.setattr(colab_session, "cleanup_orphans", broken)
    colab_session.colab_json_path(paths).write_text(json.dumps({"name": "vv-test-1"}))
    r = control.request_stop(cfg)
    assert r.colab_stopped == [] and "Colab の VM を確認できませんでした" in r.message


def test_request_stop_signals_live_runner_then_kills(cfg, repo, paths, add_session, monkeypatch):
    """Mocked process control: SIGTERM first, SIGKILL of the process group when the lock is not released."""
    s = add_session()
    held = control._try_lock(paths)  # stands in for the runner holding the lock
    runner.runner_json_path(paths).write_text(json.dumps({"pid": 424242, "session_id": s.id}))
    sent: list[tuple[str, int, int]] = []
    real_kill = os.kill

    def fake_kill(pid, sig):
        if pid != 424242:
            return real_kill(pid, sig)
        sent.append(("kill", pid, sig))
        if sig == signal.SIGKILL:
            control._unlock(held)

    def fake_killpg(pgid, sig):
        sent.append(("killpg", pgid, sig))
        control._unlock(held)

    monkeypatch.setattr(control.os, "kill", fake_kill)
    monkeypatch.setattr(control.os, "killpg", fake_killpg)
    monkeypatch.setattr(control.os, "getpgid", lambda pid: 424242 if pid == 424242 else 1)
    r = control.request_stop(cfg, session_id=s.id, timeout=0.2, sleep=lambda _: None)
    assert sent[0] == ("kill", 424242, 0)  # liveness probe
    assert ("kill", 424242, signal.SIGTERM) in sent
    assert sent[-1] == ("killpg", 424242, signal.SIGKILL)
    assert r.stopped_runner is True and r.killed is True and "強制終了" in r.message
    assert all(st is JobState.cancelled for st in _states(repo, s.id).values())


# --- real runner processes ------------------------------------------------------------------------


def _start_helper(mode: str, markers: Path) -> subprocess.Popen:
    markers.mkdir(parents=True, exist_ok=True)
    return subprocess.Popen(
        [sys.executable, str(HELPER), mode, str(markers)],
        start_new_session=True,  # like spawn_background_runner
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )


def _wait_for(path: Path, proc: subprocess.Popen, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while not path.exists():
        if proc.poll() is not None:
            raise AssertionError(f"helper exited early: {proc.stderr.read().decode()[-2000:]}")
        if time.monotonic() > deadline:
            proc.kill()
            raise AssertionError(f"timed out waiting for {path.name}")
        time.sleep(0.05)


def _finish(proc: subprocess.Popen) -> None:
    try:
        proc.wait(timeout=20)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def _gone(pid: int, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


@pytest.mark.parametrize("session_arg", [True, False])
def test_stop_real_runner_on_this_session(cfg, repo, paths, add_session, tmp_path, session_arg):
    a = _colab_session(add_session, repo, "2026-11-27T09:00:00+09:00")
    b = add_session("2026-11-27T10:00:00+09:00")
    markers = tmp_path / "markers"
    proc = _start_helper("sleep", markers)
    try:
        _wait_for(markers / "started", proc)
        info = control.live_runner(paths)
        assert info["pid"] == proc.pid and info["session_id"] == a.id and info["location"] == "colab"
        r = control.request_stop(cfg, session_id=a.id if session_arg else None, timeout=15)
    finally:
        _finish(proc)
    assert r.stopped_runner is True and r.killed is False
    assert r.message.startswith("処理を停止しました")
    report = json.loads((markers / "report.json").read_text())
    assert report["stopped"] is True
    assert (markers / "pool_closed").exists()
    assert not runner.runner_json_path(paths).exists()
    assert _lock_free(paths)
    assert _job(repo, a.id, Step.transcribe).state is JobState.cancelled
    later = _states(repo, a.id)[Step.diarize]
    assert later is (JobState.cancelled if session_arg else JobState.pending)
    assert repo.get_session(a.id).status is SessionStatus.stopped
    assert all(st is JobState.pending for st in _states(repo, b.id).values())


def test_stop_other_session_leaves_runner_alone(cfg, repo, paths, add_session, tmp_path):
    a = add_session("2026-11-27T09:00:00+09:00")
    b = add_session("2026-11-27T10:00:00+09:00")
    markers = tmp_path / "markers"
    proc = _start_helper("sleep", markers)
    try:
        _wait_for(markers / "started", proc)
        r = control.request_stop(cfg, session_id=b.id, timeout=15)
        assert r.stopped_runner is False and r.cancelled_jobs == 6
        assert proc.poll() is None  # still working on a
        assert control.live_runner(paths)["session_id"] == a.id
        assert all(st is JobState.cancelled for st in _states(repo, b.id).values())
        assert _states(repo, a.id)[Step.transcribe] is JobState.running
        r = control.request_stop(cfg, session_id=a.id, timeout=15)
        assert r.stopped_runner is True
    finally:
        _finish(proc)
    assert _job(repo, a.id, Step.transcribe).state is JobState.cancelled
    assert all(st is JobState.cancelled for st in _states(repo, b.id).values())


def test_stop_kills_whisper_like_child_process(cfg, repo, paths, add_session, tmp_path):
    s = add_session()
    markers = tmp_path / "markers"
    proc = _start_helper("subprocess", markers)
    try:
        _wait_for(markers / "child_pid", proc)
        deadline = time.monotonic() + 5
        while not (markers / "child_pid").read_text() and time.monotonic() < deadline:
            time.sleep(0.05)
        child = int((markers / "child_pid").read_text())
        r = control.request_stop(cfg, timeout=15)
    finally:
        _finish(proc)
    assert r.stopped_runner is True and r.killed is False
    assert _gone(child)
    assert _job(repo, s.id, Step.transcribe).state is JobState.cancelled


def test_stop_stubborn_runner_is_killed_and_vm_cleaned(cfg, repo, paths, add_session, tmp_path, monkeypatch):
    s = add_session()
    stopped_vms = []

    def fake_cleanup(cfg_, paths_, *, cli=None):
        data = json.loads(colab_session.colab_json_path(paths_).read_text())
        stopped_vms.append(data["name"])
        colab_session.colab_json_path(paths_).unlink()
        return [data["name"]]

    monkeypatch.setattr(colab_session, "cleanup_orphans", fake_cleanup)
    markers = tmp_path / "markers"
    proc = _start_helper("stubborn", markers)
    try:
        _wait_for(markers / "started", proc)
        r = control.request_stop(cfg, session_id=s.id, timeout=1.0)
    finally:
        _finish(proc)
    assert proc.returncode == -signal.SIGKILL
    assert r.stopped_runner is True and r.killed is True
    assert r.colab_stopped == ["vv-test-1"] and stopped_vms == ["vv-test-1"]
    assert "強制終了" in r.message and "Colab の VM を停止しました" in r.message
    # the killed runner could not clean up: request_stop converted its running row under the lock
    job = _job(repo, s.id, Step.transcribe)
    assert job.state is JobState.cancelled and job.error == STOP_REASON
    assert repo.get_session(s.id).status is SessionStatus.stopped
    assert _lock_free(paths)


# --- CLI ------------------------------------------------------------------------------------------

cli = CliRunner()


def test_cli_stop(cfg, repo, add_session):
    res = cli.invoke(app, ["stop"])
    assert res.exit_code == 0 and "停止する処理はありません" in res.output

    s = add_session(title="会議")
    res = cli.invoke(app, ["stop", s.id])
    assert res.exit_code == 0, res.output
    assert "ジョブ 6 件を停止しました" in res.output and f"voicevault process {s.id}" in res.output

    res = cli.invoke(app, ["jobs", s.id])
    assert "停止" in res.output and "再処理でやり直せます" in res.output
    res = cli.invoke(app, ["jobs"])
    assert s.id in res.output and "停止" in res.output
    res = cli.invoke(app, ["session", "list"])
    assert "停止" in res.output

    res = cli.invoke(app, ["stop", "20990101-000000-abcd"])
    assert res.exit_code == 1 and "見つかりません" in res.output


def test_cli_run_once_reports_stop(cfg, repo, steps, add_session, sysstate):
    add_session()

    def on_step(ctx, step):
        if step is Step.transcribe:
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(5)

    steps.on_step = on_step
    res = cli.invoke(app, ["run-once", "--no-ingest"])
    assert res.exit_code == 0, res.output
    assert "処理を停止しました" in res.output
