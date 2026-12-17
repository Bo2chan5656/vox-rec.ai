"""Runner + questions about a recording (design §17): order, run condition, Mac / Colab answers, the idle
wait for the next question (release file, SIGTERM, timeout), stopping and stale questions.

No real VM or model: the Colab pool is a fake (``runner._make_colab_pool``), the VM answers ``llm_setup``
calls only, and the Ollama client on the VM is replaced by a scripted one. The idle wait runs on a fake
clock (``runner._monotonic`` / ``runner._qa_sleep``).
"""

from __future__ import annotations

import os
import signal
import time
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

from voicevault.colab import steps as colab_steps
from voicevault.colab.errors import ColabUnavailable, RemoteError
from voicevault.jobs import runner
from voicevault.jobs.runner import run_pending
from voicevault.models import InputType, JobState, QaState, Segment, Step
from voicevault.qa import service as qa_service
from voicevault.summarize import llm
from voicevault.summarize.llm import ChatInfo, FakeClient

ANSWER = "答えです [00:00:01]"


# --- fakes -------------------------------------------------------------------------------------------


class FakeVM:
    name = "voicevault-qa0001"

    def __init__(self, ctl: Ctl, accelerator: str = "T4") -> None:
        self.ctl = ctl
        self.accelerator = accelerator
        self._memo: set[str] = set()
        self.calls: list[tuple[str, dict, str | None]] = []

    def memo(self) -> set[str]:
        return self._memo

    def call(self, func, args, *, progress=None, timeout=None, session_id=None):  # noqa: ANN001, ANN201
        self.calls.append((func, dict(args), session_id))
        if func in self.ctl.fail_calls:
            raise self.ctl.fail_calls[func]
        return {"model": args.get("model"), "ollama": "fake"}


class FakePool:
    def __init__(self, ctl: Ctl) -> None:
        self.ctl = ctl
        self.vm: FakeVM | None = None
        self.get_calls = 0
        self.closed = 0

    def get(self) -> FakeVM:
        self.get_calls += 1
        if self.ctl.unavailable is not None:
            raise self.ctl.unavailable
        if self.vm is None:
            self.vm = FakeVM(self.ctl)
            self.ctl.vms.append(self.vm)
            self.ctl.events.append("open")
        return self.vm

    def close(self) -> None:
        self.closed += 1
        if self.vm is not None:
            self.ctl.events.append("close")
        self.vm = None


class Ctl:
    def __init__(self) -> None:
        self.unavailable: Exception | None = None
        self.fail_calls: dict[str, BaseException] = {}
        self.created: list[FakePool] = []
        self.vms: list[FakeVM] = []
        self.events: list[str] = []
        self.vm_clients: list[VmClient] = []
        self.on_chat = None  # callable(client) run inside chat


class VmClient:
    """Stands in for ColabOllamaClient (same constructor); answers without the transport."""

    def __init__(self, run_cfg, transport) -> None:  # noqa: ANN001
        self.cfg = run_cfg
        self.transport = transport
        self.last_result: ChatInfo | None = None
        CTL.vm_clients.append(self)

    def chat(self, messages, *, temperature=None, options=None):  # noqa: ANN001, ANN201
        self.last_result = ChatInfo(stop_reason="stop")
        CTL.events.append("qa-colab")
        if CTL.on_chat is not None:
            CTL.on_chat(self)
        return ANSWER


CTL = Ctl()


class LocalClient:
    def __init__(self, events: list[str], on_chat=None) -> None:  # noqa: ANN001
        self.events = events
        self.on_chat = on_chat
        self.last_result: ChatInfo | None = None

    def chat(self, messages, *, temperature=None, options=None):  # noqa: ANN001, ANN201
        self.last_result = ChatInfo(stop_reason="stop")
        self.events.append("qa")
        if self.on_chat is not None:
            self.on_chat()
        return ANSWER


@pytest.fixture
def ctl(monkeypatch: pytest.MonkeyPatch) -> Ctl:
    global CTL
    CTL = Ctl()

    def factory(cfg, paths):  # noqa: ANN001, ANN202
        pool = FakePool(CTL)
        CTL.created.append(pool)
        return pool

    monkeypatch.setattr(runner, "_make_colab_pool", factory)
    monkeypatch.setattr(colab_steps, "ColabOllamaClient", VmClient)
    return CTL


@pytest.fixture
def qclock(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Fake clock of the idle wait. ``hooks[n]`` runs after the n-th sleep (1-based)."""
    state = SimpleNamespace(t=1000.0, sleeps=[], hooks={})
    base = datetime(2026, 12, 5, 12, 0, 0).astimezone()
    monkeypatch.setattr(runner, "_monotonic", lambda: state.t)
    monkeypatch.setattr(runner, "_now", lambda: base + timedelta(seconds=state.t - 1000.0))

    def sleep(seconds: float) -> None:
        state.sleeps.append(seconds)
        assert len(state.sleeps) < 5000, "idle wait does not end"
        state.t += seconds
        hook = state.hooks.get(len(state.sleeps))
        if hook is not None:
            hook()

    monkeypatch.setattr(runner, "_qa_sleep", sleep)
    return state


@pytest.fixture
def local_events(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    events: list[str] = []
    monkeypatch.setattr(qa_service, "local_client", lambda cfg: (LocalClient(events), "local-model"))
    return events


def recording(repo, started_at: str = "2026-12-05T08:00:00+09:00", **kw):  # noqa: ANN001, ANN201
    s = repo.create_session(started_at=started_at, input_type=InputType.import_, **kw)
    repo.replace_segments(s.id, [Segment(start_ms=1000, end_ms=2000, text="予算は三千万円です")])
    return repo.get_session(s.id)


def ask(cfg, repo, sid, location="local", text="予算は？"):  # noqa: ANN001, ANN201
    return qa_service.ask(cfg, repo, sid, text, location)


def state_of(repo, qid):  # noqa: ANN001, ANN201
    return repo.get_question(qid).state


# --- order, run condition, Mac -----------------------------------------------------------------------


def test_question_is_answered_before_pipeline_jobs(cfg, repo, steps, sysstate, add_session, local_events):
    s = add_session("2026-11-27T09:00:00+09:00")
    r = recording(repo)
    q1 = ask(cfg, repo, r.id)
    added = {}

    def on_step(ctx, step):
        local_events.append(step.value)
        if step is Step.preprocess:
            added["q"] = ask(cfg, repo, r.id, text="もう一つ")

    steps.on_step = on_step
    report = run_pending(cfg)
    assert local_events[:4] == ["qa", "preprocess", "qa", "transcribe"]  # re-checked between steps
    assert state_of(repo, q1.id) is QaState.done and state_of(repo, added["q"].id) is QaState.done
    assert report.questions == 2 and report.processed == [s.id]
    done = repo.get_question(q1.id)
    assert done.answer == ANSWER and done.model == "local-model" and done.context_mode == "full"


def test_run_condition_does_not_gate_questions(cfg, repo, steps, sysstate, add_session, local_events):
    cfg.run_condition = "on_power"
    sysstate["ac"] = False
    s = add_session()
    r = recording(repo)
    q = ask(cfg, repo, r.id)
    report = run_pending(cfg)
    assert state_of(repo, q.id) is QaState.done
    assert report.skipped_reason and "電源" in report.skipped_reason
    assert {j.step: j.state for j in repo.list_jobs(s.id)}[Step.transcribe] is JobState.pending


def test_local_answer_uses_qa_keep_alive_and_reports_in_runner_json(cfg, repo, paths, monkeypatch, qclock, ctl):
    cfg.qa.keep_alive = "5m"
    seen: dict = {}

    class Spy(FakeClient):
        def chat(self, messages, **kw):  # noqa: ANN001, ANN201
            seen["runner"] = runner.read_runner_json(paths)
            return super().chat(messages, **kw)

    def make_client(c, **kw):  # noqa: ANN001, ANN202
        seen["keep_alive"] = c.llm.keep_alive
        return Spy(c)

    monkeypatch.setattr(llm, "make_client", make_client)
    r = recording(repo)
    q = ask(cfg, repo, r.id)
    report = run_pending(cfg)
    assert seen["keep_alive"] == "5m" and cfg.llm.keep_alive == 0
    info = seen["runner"]
    assert info["session_id"] == r.id and info["step"] == "qa" and info["location"] == "local"
    assert info["job_id"] is None
    assert repo.get_question(q.id).state is QaState.done and report.questions == 1
    assert qclock.sleeps == [] and ctl.created == []  # a Mac-only run exits at once
    assert not runner.runner_json_path(paths).exists()


# --- Colab -----------------------------------------------------------------------------------------------


def test_colab_answers_set_up_ollama_once(cfg, repo, ctl, qclock):
    cfg.qa.colab_idle_minutes = 0
    cfg.qa.keep_alive = "4m"
    r = recording(repo)
    q1 = ask(cfg, repo, r.id, "colab")
    q2 = ask(cfg, repo, r.id, "colab", "次の質問")
    run_pending(cfg)
    for q in (q1, q2):
        m = repo.get_question(q.id)
        assert m.state is QaState.done and m.model == "qwen3:14b" and m.location == "colab"
    (vm,) = ctl.vms
    assert [c[0] for c in vm.calls] == ["llm_setup"]
    assert vm.calls[0][1] == {"model": "qwen3:14b", "fake": True} and vm.calls[0][2] == r.id
    assert len(ctl.vm_clients) == 2
    for client in ctl.vm_clients:
        assert client.cfg.llm.keep_alive == "4m" and client.cfg.llm.num_ctx == cfg.colab.llm.num_ctx
        assert client.cfg.llm.model == "qwen3:14b" and client.transport.session_id == r.id
    assert ctl.events == ["open", "qa-colab", "qa-colab", "close"] and qclock.sleeps == []


def test_idle_zero_returns_the_vm_right_after_the_answer(cfg, repo, ctl, qclock, steps, add_session):
    cfg.qa.colab_idle_minutes = 0
    cfg.run_condition = "immediate"
    add_session()
    steps.on_step = lambda ctx, step: ctl.events.append(step.value)
    q = ask(cfg, repo, recording(repo).id, "colab")
    run_pending(cfg)
    assert state_of(repo, q.id) is QaState.done
    assert ctl.events[:4] == ["open", "qa-colab", "close", "preprocess"]


def test_vm_is_kept_through_local_steps_then_waits_and_times_out(cfg, repo, paths, ctl, qclock, steps, add_session):
    cfg.qa.colab_idle_minutes = 10
    cfg.run_condition = "immediate"
    add_session()
    steps.on_step = lambda ctx, step: ctl.events.append(step.value)
    q = ask(cfg, repo, recording(repo).id, "colab")
    run_pending(cfg)
    assert state_of(repo, q.id) is QaState.done
    assert ctl.events == ["open", "qa-colab", "preprocess", "transcribe", "diarize", "assign", "summarize", "export",
                          "close"]  # fmt: skip
    assert sum(qclock.sleeps) == pytest.approx(600) and max(qclock.sleeps) == runner.QA_POLL_SECONDS
    assert not runner.runner_json_path(paths).exists()


def test_idle_wait_answers_a_new_question_and_restarts_the_timer(cfg, repo, paths, ctl, qclock):
    cfg.qa.colab_idle_minutes = 10
    r = recording(repo)
    q1 = ask(cfg, repo, r.id, "colab")
    seen: dict = {}

    def first():
        seen["first"] = runner.read_runner_json(paths)
        seen["q2"] = ask(cfg, repo, r.id, "colab", "待っている間の質問")

    def later():
        seen["later"] = runner.read_runner_json(paths)

    qclock.hooks = {1: first, 2: later}
    report = run_pending(cfg)
    assert state_of(repo, q1.id) is QaState.done and state_of(repo, seen["q2"].id) is QaState.done
    assert report.questions == 2
    assert seen["first"]["qa_vm"] == {"accelerator": "T4", "idle_until": "2026-12-05T12:10:00+09:00"}
    assert seen["later"]["qa_vm"] == {"accelerator": "T4", "idle_until": "2026-12-05T12:10:02+09:00"}
    assert sum(qclock.sleeps) == pytest.approx(2 + 600)  # the second answer restarted the timer
    (vm,) = ctl.vms
    assert [c[0] for c in vm.calls] == ["llm_setup"]
    assert ctl.events == ["open", "qa-colab", "qa-colab", "close"] and len(ctl.created) == 1


def test_idle_wait_ends_on_release_request(cfg, repo, paths, ctl, qclock):
    cfg.qa.colab_idle_minutes = 10
    qa_service.request_release(paths)  # left over from before: does not count
    q = ask(cfg, repo, recording(repo).id, "colab")
    qclock.hooks = {3: lambda: qa_service.request_release(paths)}
    run_pending(cfg)
    assert state_of(repo, q.id) is QaState.done
    assert len(qclock.sleeps) == 3 and ctl.events == ["open", "qa-colab", "close"]
    assert not qa_service.release_path(paths).exists()


def test_idle_wait_resumes_pipeline_work_with_the_same_vm(cfg, repo, paths, ctl, qclock, steps, add_session):
    cfg.qa.colab_idle_minutes = 10
    cfg.run_condition = "immediate"
    q = ask(cfg, repo, recording(repo).id, "colab")
    seen: dict = {}

    def add_work():
        s = add_session(enqueue=False)
        repo.update_session(s.id, locations={"summarize": "colab"})
        from voicevault.jobs import queue

        queue.enqueue_session(repo, s.id)

    def on_step(ctx, step):
        ctl.events.append(step.value)
        if step is Step.summarize:
            seen["runner"] = runner.read_runner_json(paths)

    steps.on_step = on_step
    qclock.hooks = {1: add_work}
    run_pending(cfg)
    assert state_of(repo, q.id) is QaState.done
    assert "qa_vm" not in seen["runner"] and seen["runner"]["step"] == "summarize"
    assert ("summarize", "colab") in [(st, loc) for _, st, loc in steps.located]
    assert len(ctl.created) == 1 and ctl.events.count("open") == 1 and ctl.events[-1] == "close"
    assert sum(qclock.sleeps) == pytest.approx(600)  # pipeline work does not restart the timer


def test_sigterm_during_idle_wait_returns_the_vm(cfg, repo, paths, ctl, qclock):
    cfg.qa.colab_idle_minutes = 10
    q = ask(cfg, repo, recording(repo).id, "colab")
    qclock.hooks = {2: lambda: os.kill(os.getpid(), signal.SIGTERM)}
    previous = signal.getsignal(signal.SIGTERM)
    report = run_pending(cfg)
    assert report.stopped is True and len(qclock.sleeps) == 2
    assert state_of(repo, q.id) is QaState.done
    assert ctl.events == ["open", "qa-colab", "close"]
    assert not runner.runner_json_path(paths).exists()
    assert signal.getsignal(signal.SIGTERM) == previous


def test_colab_unavailable_fails_the_question(cfg, repo, ctl, qclock, local_events):
    ctl.unavailable = ColabUnavailable("GPU を割り当てられませんでした")
    r = recording(repo)
    q1 = ask(cfg, repo, r.id, "colab")
    q2 = ask(cfg, repo, r.id, "colab")
    q3 = ask(cfg, repo, r.id, "local")
    run_pending(cfg)
    for q in (q1, q2):
        m = repo.get_question(q.id)
        assert m.state is QaState.failed and m.error == (
            "Colab の VM を借りられませんでした。Mac で質問するか、時間をおいてもう一度お試しください。"
        )
    assert state_of(repo, q3.id) is QaState.done
    assert sum(p.get_calls for p in ctl.created) == 1  # not tried again in this run


def test_colab_setup_error_fails_the_question(cfg, repo, ctl, qclock):
    cfg.qa.colab_idle_minutes = 0
    ctl.fail_calls["llm_setup"] = RemoteError("Colab の VM 上でエラーが起きました（llm_setup）: OSError: disk")
    q = ask(cfg, repo, recording(repo).id, "colab")
    run_pending(cfg)
    m = repo.get_question(q.id)
    assert m.state is QaState.failed and m.error.startswith("Colab の VM 上でエラーが起きました")
    assert ctl.vms[0].memo() == set() and ctl.events == ["open", "close"]


# --- stopping, stale questions, late arrivals ---------------------------------------------------------------


def test_sigterm_during_an_answer_cancels_the_question(cfg, repo, monkeypatch, steps, add_session, sysstate):
    s = add_session()
    r = recording(repo)
    events: list[str] = []

    def stop_now():
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(5)  # interrupted by RunnerStopped
        events.append("not reached")

    monkeypatch.setattr(qa_service, "local_client", lambda cfg: (LocalClient(events, stop_now), "m"))
    q1 = ask(cfg, repo, r.id)
    q2 = ask(cfg, repo, r.id, text="次")
    report = run_pending(cfg)
    assert report.stopped is True and "not reached" not in events
    m = repo.get_question(q1.id)
    assert m.state is QaState.cancelled and m.error == "回答を中止しました。"
    assert state_of(repo, q2.id) is QaState.pending
    assert all(j.state is JobState.pending for j in repo.list_jobs(s.id))  # pipeline untouched


def test_stale_running_question_is_reset_and_answered(cfg, repo, local_events):
    q = ask(cfg, repo, recording(repo).id)
    assert repo.claim_question(q.id)  # left running by a runner that died
    run_pending(cfg)
    assert state_of(repo, q.id) is QaState.done and local_events == ["qa"]


def test_question_registered_while_the_runner_ends_is_answered(cfg, repo, local_events, monkeypatch):
    r = recording(repo)
    real = runner._qa_idle_wait
    late: dict = {}

    def idle_wait(run):  # noqa: ANN001, ANN202
        if "q" not in late:  # its own runner found the lock still taken and exited
            late["q"] = ask(cfg, repo, r.id, text="遅れて来た質問")
        return real(run)

    monkeypatch.setattr(runner, "_qa_idle_wait", idle_wait)
    report = run_pending(cfg)
    assert state_of(repo, late["q"].id) is QaState.done and report.questions == 1


def test_request_stop_cancels_a_question_left_running(cfg, repo, paths):
    from voicevault.jobs import control

    r = recording(repo)
    q = ask(cfg, repo, r.id)
    repo.claim_question(q.id)  # a killed runner left it running
    control.request_stop(cfg, session_id=r.id)
    m = repo.get_question(q.id)
    assert m.state is QaState.cancelled and m.error == "回答を中止しました。"
