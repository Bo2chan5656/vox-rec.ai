"""End-to-end Colab processing (design §13): the REAL ColabCLI / ColabSession / ColabPool / runner / colab
steps / ``vv_worker`` wired to the fake ``colab`` CLI (``tests/colab/fake_colab_cli.py``).

Nothing from ``voicevault.colab`` is mocked. The fake ASR / diarization / LLM settings of the ``cfg``
fixture make ``vv_worker`` answer in its deterministic fake mode, so the whole round trip (parts upload,
remote calls through ``colab exec``, result download, LLM tunnel, audit log, VM stop, history purge)
runs without network, GPU or the real CLI.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
from datetime import timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import voicevault.colab.remote as remote_pkg
from voicevault.colab.cli import ColabCLI
from voicevault.colab.session import ColabPool
from voicevault.ingest.upload import import_files
from voicevault.jobs import runner
from voicevault.jobs.runner import COLAB_WAITING_SINCE
from voicevault.models import JobState, SessionStatus
from voicevault.web.app import create_app

FAKE_CLI_PATH = Path(__file__).resolve().parents[1] / "colab" / "fake_colab_cli.py"
SECONDS = 8.0
# What the fake vv_worker produces (see vv_worker.fake_segments / FAKE_TITLE / FAKE_SUMMARY)
TRANSCRIPT_MARK = "Colab テスト発話です"
SUMMARY_MARK = "Colab の fake LLM による要約です"
TITLE_MARK = "Colab テスト要約"
SECRET_MARKS = (TRANSCRIPT_MARK, "テスト発話です", SUMMARY_MARK, TITLE_MARK)
COLAB_STEPS = ("transcribe", "diarize", "summarize")
LOCAL_STEPS = ("preprocess", "assign", "export")


# --------------------------------------------------------------------------- fixtures


class FakeColab:
    """Handle on the fake CLI's state directory (calls log, "server", history)."""

    def __init__(self, root: Path, history: Path, wrapper: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.root = root
        self.history = history
        self.wrapper = wrapper
        self.mp = monkeypatch

    def scenario(self, value: str | None) -> None:
        if value:
            self.mp.setenv("FAKE_COLAB_SCENARIO", value)
        else:
            self.mp.delenv("FAKE_COLAB_SCENARIO", raising=False)

    def calls(self) -> list[list[str]]:
        path = self.root / "calls.jsonl"
        if not path.exists():
            return []
        out = []
        for line in path.read_text(encoding="utf-8").splitlines():
            argv = json.loads(line)["argv"]
            if argv[:1] == ["--config"]:
                argv = argv[2:]
            out.append(argv)
        return out

    def commands(self, cmd: str) -> list[list[str]]:
        return [a for a in self.calls() if a and a[0] == cmd]

    def rented(self) -> list[str]:
        """Names given to ``colab new`` (one per allocation attempt that reached the CLI)."""
        return [a[a.index("-s") + 1] for a in self.commands("new")]

    def stopped(self) -> list[str]:
        return [a[a.index("-s") + 1] for a in self.commands("stop")]

    def assignments(self) -> dict:
        path = self.root / "server.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def history_files(self) -> list[Path]:
        return sorted(self.history.glob("*.jsonl")) if self.history.exists() else []

    def everything_the_cli_saw(self) -> str:
        """calls.jsonl plus every history file (plain text, like the real CLI's history)."""
        parts = [(self.root / "calls.jsonl").read_text(encoding="utf-8")]
        parts += [p.read_text(encoding="utf-8") for p in self.history_files()]
        return "\n".join(parts)


@pytest.fixture
def fake_colab(cfg, tmp_path, monkeypatch) -> FakeColab:
    spec = importlib.util.spec_from_file_location("fake_colab_cli_for_e2e", FAKE_CLI_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    wrapper = module.make_wrapper(tmp_path / "fakebin")
    root, history = tmp_path / "fakecolab", tmp_path / "fakehistory"
    monkeypatch.setenv("FAKE_COLAB_ROOT", str(root))
    monkeypatch.setenv("FAKE_COLAB_HISTORY", str(history))
    monkeypatch.delenv("FAKE_COLAB_SCENARIO", raising=False)
    monkeypatch.delenv("FAKE_COLAB_ASSIGN_FAILURES", raising=False)

    cfg.run_condition = "immediate"
    cfg.colab.enabled = True
    cfg.colab.cli = str(wrapper)
    cfg.colab.allocate_rounds = 1
    cfg.colab.allocate_backoff_seconds = 0
    cfg.colab.command_timeout_seconds = 60
    cfg.colab.exec_timeout_seconds = 120
    cfg.processing.preset = "colab"
    cfg.processing.colab_fallback_hours = 24
    fc = FakeColab(root, history, wrapper, monkeypatch)
    use_pool(monkeypatch, cfg, fc)
    return fc


def use_pool(monkeypatch, cfg, fc: FakeColab, worker_path: Path | None = None) -> None:
    """The runner's pool factory builds the real ColabPool; only the CLI's history dir points at the fake's."""

    def factory(cfg_, paths_):
        cli = ColabCLI(cfg_, paths_, history_dir=fc.history)
        kwargs = {"worker_path": worker_path} if worker_path else {}
        return ColabPool(cfg_, paths_, cli=cli, **kwargs)

    monkeypatch.setattr(runner, "_make_colab_pool", factory)


@pytest.fixture
def short_wav(tmp_path, make_wav) -> Path:
    return make_wav(tmp_path / "inbox" / "short.wav", SECONDS, kind="speechlike", channels=2)


@pytest.fixture
def second_wav(tmp_path, make_wav) -> Path:
    return make_wav(tmp_path / "inbox" / "second.wav", SECONDS, kind="speechlike")


def _jobs(repo, sid):
    return {j.step.value: j for j in repo.list_jobs(sid)}


def _states(repo, sid) -> dict[str, str]:
    return {k: j.state.value for k, j in _jobs(repo, sid).items()}


def _locations(repo, sid) -> dict[str, str]:
    return {k: j.location for k, j in _jobs(repo, sid).items()}


def _asr(paths, sid) -> dict:
    return json.loads((paths.work_dir(sid) / "asr.json").read_text(encoding="utf-8"))


def _assert_vm_gone(fc: FakeColab, paths, name: str) -> None:
    assert name in fc.stopped()
    assert fc.assignments() == {}
    assert not (paths.run / "colab.json").exists()
    assert not (fc.history / f"{name}.jsonl").exists()


# --------------------------------------------------------------------------- (a) preset colab


def test_preset_colab_processes_everything_on_one_vm(cfg, repo, paths, short_wav, fake_colab):
    (sid,) = import_files(cfg, repo, paths, [short_wav])
    report = runner.run_pending(cfg)
    assert report.skipped_reason is None and report.failed == []
    assert report.processed == [sid] and report.colab_used is True

    session = repo.get_session(sid)
    assert session.status is SessionStatus.done and session.title
    assert set(_states(repo, sid).values()) == {"done"}

    # where each step ran
    assert _locations(repo, sid) == {
        "preprocess": "local",
        "transcribe": "colab",
        "diarize": "colab",
        "assign": "local",
        "summarize": "colab",
        "export": "local",
    }
    asr = _asr(paths, sid)
    assert asr["engine"] == "faster-whisper@colab" and asr["segments"]
    assert (paths.work_dir(sid) / "diarization.json").is_file()
    assert repo.list_speakers(sid)
    summary = repo.latest_summary(sid)
    assert summary.location == "colab" and SUMMARY_MARK in summary.markdown
    assert session.title == TITLE_MARK
    segments = repo.list_segments(sid)
    # segments are split at speaker turns, so look at the joined text
    assert TRANSCRIPT_MARK.replace(" ", "") in "".join(s.text for s in segments).replace(" ", "")
    assert (paths.session_dir(sid) / "export.md").is_file()

    # exactly one VM, rented once and stopped at the end; no leftovers anywhere
    (name,) = fake_colab.rented()
    assert name.startswith(f"{cfg.colab.session_prefix}-")
    _assert_vm_gone(fake_colab, paths, name)
    assert fake_colab.history_files() == []  # purge_cli_history

    # audit log: what was sent where
    rows = repo.list_audit(session_id=None, limit=1000)
    kinds = {r["kind"] for r in rows}
    assert {"worker", "audio", "call_args", "llm_request"} <= kinds
    assert "secret" not in kinds  # the fake pipeline needs no HF token
    assert {r["destination"] for r in rows} == {f"colab:{name}"}
    assert all(r["sha256"] and r["bytes"] for r in rows)
    assert {r["session_id"] for r in rows if r["kind"] in ("audio", "llm_request")} == {sid}
    assert {r["detail"] for r in rows if r["kind"] == "call_args"} >= {
        "ping",
        "asr_transcribe",
        "diarize",
        "llm_setup",
        "http_proxy",
    }

    # the transcript never reached the CLI's argv; the (never purged) calls log has no text either
    seen = fake_colab.everything_the_cli_saw()
    assert not any(mark in seen for mark in SECRET_MARKS)


def test_no_text_in_cli_history_and_history_purged_only_when_asked(cfg, repo, paths, short_wav, fake_colab):
    """With purge off the history file stays: it must contain the exec code but never transcript / summary."""
    cfg.colab.purge_cli_history = False
    (sid,) = import_files(cfg, repo, paths, [short_wav])
    report = runner.run_pending(cfg)
    assert report.processed == [sid]
    (name,) = fake_colab.rented()
    files = fake_colab.history_files()
    assert [f.name for f in files] == [f"{name}.jsonl"]
    text = files[0].read_text(encoding="utf-8")
    assert "vv_worker.dispatch" in text  # the history is real, so the absence below means something
    assert not any(mark in text for mark in SECRET_MARKS)
    assert not any(mark in fake_colab.everything_the_cli_saw() for mark in SECRET_MARKS)
    # the transcript is in the session itself, i.e. the assertions above are not vacuous
    assert "テスト発話です" in "".join(s.text for s in repo.list_segments(sid))


def test_two_sessions_share_one_vm(cfg, repo, paths, short_wav, second_wav, fake_colab):
    sids = import_files(cfg, repo, paths, [short_wav, second_wav])
    report = runner.run_pending(cfg)
    assert sorted(report.processed) == sorted(sids)
    assert len(fake_colab.rented()) == 1  # one VM per run, however many sessions
    _assert_vm_gone(fake_colab, paths, fake_colab.rented()[0])


# --------------------------------------------------------------------------- (b) preset colab-text


def test_preset_colab_text_sends_only_the_summary_step(cfg, repo, paths, short_wav, fake_colab):
    from voicevault.jobs.locations import external_scope

    cfg.processing.preset = "colab-text"
    (sid,) = import_files(cfg, repo, paths, [short_wav])
    assert external_scope(cfg, repo.get_session(sid)) == "text"
    report = runner.run_pending(cfg)
    assert report.processed == [sid] and report.colab_used is True
    assert _locations(repo, sid) == {
        "preprocess": "local",
        "transcribe": "local",
        "diarize": "local",
        "assign": "local",
        "summarize": "colab",
        "export": "local",
    }
    assert _asr(paths, sid)["engine"] != "faster-whisper@colab"
    assert repo.latest_summary(sid).location == "colab"
    rows = repo.list_audit(limit=1000)
    # no audio was sent: only the worker, the call arguments and the LLM request
    assert {r["kind"] for r in rows} == {"worker", "call_args", "llm_request"}
    assert {r["detail"] for r in rows if r["kind"] == "call_args"} == {"ping", "llm_setup", "http_proxy"}
    _assert_vm_gone(fake_colab, paths, fake_colab.rented()[0])


@pytest.mark.parametrize("preset", ["colab", "colab-text"])
def test_run_condition_only_gates_local_heavy_steps(cfg, repo, paths, short_wav, fake_colab, monkeypatch, preset):
    """On battery (on_power): colab steps and light steps go on; local transcribe / diarize wait (design 13.6)."""
    from voicevault import system

    monkeypatch.setattr(system, "on_ac_power", lambda: False)
    cfg.run_condition = "on_power"
    cfg.processing.preset = preset
    (sid,) = import_files(cfg, repo, paths, [short_wav])
    report = runner.run_pending(cfg)
    if preset == "colab":
        assert report.skipped_reason is None and report.processed == [sid]
    else:  # transcribe is local: it waits for power, so the colab summarize is never reached
        assert report.skipped_reason and report.processed == []
        states = _states(repo, sid)
        assert states["preprocess"] == "done" and states["transcribe"] == "pending"
        assert fake_colab.commands("new") == []
        report = runner.run_pending(cfg, ignore_conditions=True)
        assert report.processed == [sid] and report.skipped_reason is None


# --------------------------------------------------------------------------- (c) Colab unavailable


def test_unavailable_waits_while_other_sessions_finish_then_next_run_completes(
    cfg, repo, paths, short_wav, second_wav, fake_colab
):
    fake_colab.scenario("assign_503")
    sid_colab, sid_local = import_files(cfg, repo, paths, [short_wav, second_wav])
    repo.update_session(sid_local, locations={s: "local" for s in COLAB_STEPS})

    report = runner.run_pending(cfg)
    assert report.processed == [sid_local] and report.failed == [] and report.colab_used is False

    # the colab session waits (no attempt counted), the local one is complete
    session = repo.get_session(sid_colab)
    assert session.status is SessionStatus.colab_waiting
    jobs = _jobs(repo, sid_colab)
    assert jobs["preprocess"].state is JobState.done
    assert jobs["transcribe"].state is JobState.waiting_colab
    assert jobs["transcribe"].attempts == 0 and jobs["transcribe"].error
    assert jobs["diarize"].state is JobState.pending and jobs["summarize"].state is JobState.pending
    assert COLAB_WAITING_SINCE in session.meta
    assert repo.get_session(sid_local).status is SessionStatus.done
    assert fake_colab.assignments() == {}
    # the failed allocation left nothing behind: every VM it tried was stopped, run/colab.json is gone
    assert set(fake_colab.rented()) <= set(fake_colab.stopped())
    assert not (paths.run / "colab.json").exists()
    # once unavailable, the run does not hammer the allocation: at most one try per accelerator
    assert len(fake_colab.rented()) == len(cfg.colab.accelerators)

    # Colab comes back: the next run picks the waiting session up and finishes it on colab
    fake_colab.scenario(None)
    before = len(fake_colab.rented())
    report = runner.run_pending(cfg)
    assert report.processed == [sid_colab] and report.colab_used is True
    assert repo.get_session(sid_colab).status is SessionStatus.done
    assert _locations(repo, sid_colab)["transcribe"] == "colab"
    assert _asr(paths, sid_colab)["engine"] == "faster-whisper@colab"
    assert COLAB_WAITING_SINCE not in repo.get_session(sid_colab).meta
    assert len(fake_colab.rented()) == before + 1
    _assert_vm_gone(fake_colab, paths, fake_colab.rented()[-1])


def test_a_flaky_allocation_is_retried_within_the_run(cfg, repo, paths, short_wav, fake_colab):
    """The first allocation attempts fail with 503, then it works (allocate_rounds covers the failures)."""
    cfg.colab.allocate_rounds = 2
    fake_colab.mp.setenv("FAKE_COLAB_ASSIGN_FAILURES", "2")  # = both accelerators of round 1
    (sid,) = import_files(cfg, repo, paths, [short_wav])
    report = runner.run_pending(cfg)
    assert report.processed == [sid] and report.colab_used is True
    assert len(fake_colab.rented()) == 3
    assert set(fake_colab.rented()) == set(fake_colab.stopped())  # failed `new` calls were stopped too


# --------------------------------------------------------------------------- (d) fallback


def _waiting_since(repo, sid, hours: float) -> None:
    from voicevault.jobs.runner import _now

    since = (_now() - timedelta(hours=hours)).isoformat(timespec="seconds")
    session = repo.get_session(sid)
    repo.update_session(sid, meta={**session.meta, COLAB_WAITING_SINCE: since})


def test_fallback_to_local_after_colab_fallback_hours(cfg, repo, paths, short_wav, fake_colab):
    fake_colab.scenario("assign_503")
    cfg.processing.colab_fallback_hours = 24
    (sid,) = import_files(cfg, repo, paths, [short_wav])
    report = runner.run_pending(cfg)  # first run: Colab is down, the session starts waiting
    assert report.processed == [] and repo.get_session(sid).status is SessionStatus.colab_waiting

    _waiting_since(repo, sid, hours=25)  # ... for more than a day
    report = runner.run_pending(cfg)
    assert report.processed == [sid] and report.failed == []
    assert repo.get_session(sid).status is SessionStatus.done
    assert set(_states(repo, sid).values()) == {"done"}
    assert set(_locations(repo, sid).values()) == {"local"}  # the steps ran (and are recorded) locally
    assert _asr(paths, sid)["engine"] != "faster-whisper@colab"
    assert repo.latest_summary(sid).location == "local"
    assert COLAB_WAITING_SINCE not in repo.get_session(sid).meta
    assert not (paths.run / "colab.json").exists()


def test_recent_waiting_does_not_fall_back(cfg, repo, paths, short_wav, fake_colab):
    fake_colab.scenario("assign_503")
    (sid,) = import_files(cfg, repo, paths, [short_wav])
    runner.run_pending(cfg)
    _waiting_since(repo, sid, hours=23)
    report = runner.run_pending(cfg)
    assert report.processed == []
    assert repo.get_session(sid).status is SessionStatus.colab_waiting


def test_fallback_hours_zero_never_falls_back(cfg, repo, paths, short_wav, fake_colab):
    fake_colab.scenario("assign_503")
    cfg.processing.colab_fallback_hours = 0
    (sid,) = import_files(cfg, repo, paths, [short_wav])
    runner.run_pending(cfg)
    _waiting_since(repo, sid, hours=24 * 365)
    report = runner.run_pending(cfg)
    assert report.processed == []
    session = repo.get_session(sid)
    assert session.status is SessionStatus.colab_waiting
    assert _states(repo, sid)["transcribe"] == "waiting_colab"
    assert not (paths.work_dir(sid) / "asr.json").exists()


# --------------------------------------------------------------------------- (e) login required


def test_auth_required_waits_and_tells_the_user_to_run_colab_usage(cfg, repo, paths, short_wav, fake_colab):
    fake_colab.scenario("auth")
    (sid,) = import_files(cfg, repo, paths, [short_wav])
    report = runner.run_pending(cfg)
    assert report.processed == [] and report.failed == []
    assert repo.get_session(sid).status is SessionStatus.colab_waiting
    job = _jobs(repo, sid)["transcribe"]
    assert job.state is JobState.waiting_colab and job.attempts == 0
    assert "colab usage" in job.error and "ログイン" in job.error
    assert fake_colab.commands("new") == []  # never got as far as renting
    assert not (paths.run / "colab.json").exists()

    fake_colab.scenario(None)  # the user logged in
    report = runner.run_pending(cfg)
    assert report.processed == [sid]


# --------------------------------------------------------------------------- (f) error inside the worker


@pytest.fixture
def broken_worker(tmp_path) -> Path:
    """The real vv_worker plus an ``asr_transcribe`` that raises (a RemoteError on the Mac side)."""
    src = Path(remote_pkg.__file__).with_name("vv_worker.py")
    dst = tmp_path / "broken" / "vv_worker.py"
    dst.parent.mkdir()
    shutil.copy2(src, dst)
    with dst.open("a", encoding="utf-8") as f:
        f.write(
            "\n\ndef _boom(args):\n    raise RuntimeError('worker exploded')\n\n\nFUNCS['asr_transcribe'] = _boom\n"
        )
    return dst


def test_remote_error_is_a_normal_failure_with_retry_and_the_vm_is_stopped(
    cfg, repo, paths, short_wav, fake_colab, broken_worker, monkeypatch
):
    use_pool(monkeypatch, cfg, fake_colab, worker_path=broken_worker)
    (sid,) = import_files(cfg, repo, paths, [short_wav])
    report = runner.run_pending(cfg)
    assert report.failed == [sid] and report.processed == []
    assert repo.get_session(sid).status is SessionStatus.failed
    job = _jobs(repo, sid)["transcribe"]
    assert job.state is JobState.failed and job.attempts == 1
    assert "RuntimeError" in job.error and "worker exploded" in job.error
    (name,) = fake_colab.rented()
    _assert_vm_gone(fake_colab, paths, name)
    assert COLAB_WAITING_SINCE not in repo.get_session(sid).meta  # failure is not "Colab unavailable"

    # attempts count failures; the second run (the worker is fixed) retries and completes
    use_pool(monkeypatch, cfg, fake_colab)
    report = runner.run_pending(cfg)
    assert report.processed == [sid] and report.failed == []
    job = _jobs(repo, sid)["transcribe"]
    assert job.state is JobState.done and job.attempts == 1  # the one failed attempt
    assert _asr(paths, sid)["engine"] == "faster-whisper@colab"
    _assert_vm_gone(fake_colab, paths, fake_colab.rented()[-1])


def test_remote_error_gives_up_after_max_attempts(cfg, repo, paths, short_wav, fake_colab, broken_worker, monkeypatch):
    from voicevault.jobs.queue import MAX_ATTEMPTS

    use_pool(monkeypatch, cfg, fake_colab, worker_path=broken_worker)
    (sid,) = import_files(cfg, repo, paths, [short_wav])
    for _ in range(MAX_ATTEMPTS + 1):
        runner.run_pending(cfg)
    job = _jobs(repo, sid)["transcribe"]
    assert job.state is JobState.failed and job.attempts == MAX_ATTEMPTS
    assert len(fake_colab.rented()) == MAX_ATTEMPTS  # no further attempts (and no VM) after giving up
    assert set(fake_colab.rented()) == set(fake_colab.stopped())


def test_lost_session_during_exec_is_a_failure_not_waiting(cfg, repo, paths, short_wav, fake_colab):
    """`exec` against a lost session: a normal (retryable) failure; the VM is still stopped."""
    fake_colab.scenario("exec_lost")
    (sid,) = import_files(cfg, repo, paths, [short_wav])
    report = runner.run_pending(cfg)
    # the first `exec` is already the setup (mkdir/ping) inside open(): that is "unavailable" or a failure,
    # but never an unhandled error, and never a leaked VM
    assert report.processed == []
    assert repo.get_session(sid).status in (SessionStatus.failed, SessionStatus.colab_waiting)
    assert set(fake_colab.rented()) == set(fake_colab.stopped())
    assert not (paths.run / "colab.json").exists()


def test_hanging_exec_is_cut_off_by_the_timeout_and_the_vm_is_stopped(cfg, repo, paths, short_wav, fake_colab):
    fake_colab.scenario("exec_hang")
    cfg.colab.command_timeout_seconds = 2
    (sid,) = import_files(cfg, repo, paths, [short_wav])
    report = runner.run_pending(cfg)
    assert report.failed == [sid] and report.processed == []
    job = _jobs(repo, sid)["transcribe"]
    assert job.state is JobState.failed and "秒以内" in job.error
    (name,) = fake_colab.rented()
    assert name in fake_colab.stopped() and fake_colab.assignments() == {}
    assert not (paths.run / "colab.json").exists()


# --------------------------------------------------------------------------- (g) web


@pytest.fixture
def web(cfg):
    with TestClient(create_app(cfg), base_url="http://127.0.0.1:8765", headers={"X-VoiceVault": "1"}) as c:
        yield c


def test_web_shows_audio_scope_and_patch_to_mac_keeps_it_local(
    cfg, repo, paths, short_wav, fake_colab, web, monkeypatch
):
    monkeypatch.setattr("voicevault.web.api.spawn_background_runner", lambda *a, **k: None)
    (sid,) = import_files(cfg, repo, paths, [short_wav])

    listing = web.get("/api/sessions").json()
    row = next(s for s in listing["sessions"] if s["id"] == sid)
    assert row["external_scope"] == "audio" and row["external_label"] == "音声を含む"
    assert "音声を含む" in web.get("/").text
    page = web.get(f"/sessions/{sid}").text
    assert "音声を含む" in page and "Colab（音声を含む）" in page
    detail = web.get(f"/api/sessions/{sid}").json()["session"]
    assert detail["external_scope"] == "audio" and detail["location_choice"] == "default"

    # choose "Mac" for this session
    r = web.patch(f"/api/sessions/{sid}", json={"locations": {s: "local" for s in COLAB_STEPS}})
    assert r.status_code == 200, r.text
    d = r.json()["session"]
    assert d["external_scope"] == "none" and d["external_label"] == "送信なし" and d["location_choice"] == "local"
    row = next(s for s in web.get("/api/sessions").json()["sessions"] if s["id"] == sid)
    assert row["external_label"] == "送信なし"
    assert web.patch(f"/api/sessions/{sid}", json={"locations": {"export": "colab"}}).status_code == 400

    report = runner.run_pending(cfg)
    assert report.processed == [sid] and report.colab_used is False
    assert fake_colab.commands("new") == []  # no VM was rented for a session that stays on the Mac
    assert set(_locations(repo, sid).values()) == {"local"}
    assert _asr(paths, sid)["engine"] != "faster-whisper@colab"
    assert repo.get_session(sid).status is SessionStatus.done

    # and back to Colab: reprocessing from transcribe now uses the VM
    web.patch(f"/api/sessions/{sid}", json={"locations": {s: "colab" for s in COLAB_STEPS}})
    assert web.get(f"/api/sessions/{sid}").json()["session"]["external_label"] == "音声を含む"
    assert web.post(f"/api/sessions/{sid}/reprocess", json={"from_step": "transcribe"}).status_code == 200
    report = runner.run_pending(cfg)
    assert report.processed == [sid] and report.colab_used is True
    assert _locations(repo, sid)["transcribe"] == "colab"
    assert _asr(paths, sid)["engine"] == "faster-whisper@colab"


# --------------------------------------------------------------------------- leftovers and the CLI commands


def test_next_run_stops_a_leftover_vm_of_a_crashed_run_but_not_foreign_ones(cfg, repo, paths, short_wav, fake_colab):
    cli = ColabCLI(cfg, paths, history_dir=fake_colab.history)
    cli.new("voicevault-deadbeef", "T4")  # a VM a crashed runner left behind
    cli.new("my-own-notebook", "T4")  # the user's own VM (other name): must be left alone
    (paths.run / "colab.json").write_text(
        json.dumps({"name": "voicevault-deadbeef", "accelerator": "T4", "opened_at": "x", "pid": 2**22 + 1}),
        encoding="utf-8",
    )
    (sid,) = import_files(cfg, repo, paths, [short_wav])
    report = runner.run_pending(cfg)
    assert report.processed == [sid]
    assert "voicevault-deadbeef" in fake_colab.stopped()
    assert "my-own-notebook" not in fake_colab.stopped()
    assert "my-own-notebook" in cli.sessions()  # still running on the "server"
    assert not (paths.run / "colab.json").exists()
    cli.stop("my-own-notebook")


def _cli_cfg(cfg):
    from voicevault.config import save_config

    save_config(cfg)  # the CLI commands read the config file


def test_colab_test_and_cleanup_commands_with_the_fake_cli(cfg, paths, fake_colab):
    from typer.testing import CliRunner

    from voicevault.cli import app

    _cli_cfg(cfg)
    cli_runner = CliRunner()
    res = cli_runner.invoke(app, ["colab", "test"])
    assert res.exit_code == 0, res.output
    assert "OK" in res.output and "VM を停止しました" in res.output
    (name,) = fake_colab.rented()
    assert name in fake_colab.stopped() and fake_colab.assignments() == {}
    assert not (paths.run / "colab.json").exists()

    ColabCLI(cfg, paths, history_dir=fake_colab.history).new("voicevault-0badcafe", "T4")
    res = cli_runner.invoke(app, ["colab", "cleanup"])
    assert res.exit_code == 0 and "voicevault-0badcafe" in res.output
    assert fake_colab.assignments() == {}


def test_colab_test_and_cleanup_refuse_while_a_runner_holds_the_lock(cfg, paths, fake_colab):
    from typer.testing import CliRunner

    from voicevault.cli import app
    from voicevault.jobs.runner import _runner_lock

    _cli_cfg(cfg)
    ColabCLI(cfg, paths, history_dir=fake_colab.history).new("voicevault-0badcafe", "T4")
    before = fake_colab.calls()
    cli_runner = CliRunner()
    with _runner_lock(paths) as got:  # "a runner is processing"
        assert got
        for command in ("test", "cleanup"):
            res = cli_runner.invoke(app, ["colab", command])
            assert res.exit_code != 0, res.output
            assert "処理中のため実行できません" in res.output
    assert fake_colab.calls() == before  # the CLI was not even invoked: the runner's VM is untouched
    assert set(fake_colab.assignments()) and "voicevault-0badcafe" not in fake_colab.stopped()
