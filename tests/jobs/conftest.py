"""Fixtures for the ops tests: fake pipeline steps, recorded notifications, fake power/idle state, dry-run launchctl."""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest

from voicevault import launchd, system
from voicevault.db import Repository
from voicevault.jobs import queue, runner
from voicevault.models import InputType, Session, Step
from voicevault.pipeline import registry


class _NeverRaised(Exception):
    pass


class FakeSteps:
    """Stands in for ``registry.get_step``: records calls, can raise per (session, step) or per step.

    Colab variants (``location="colab"``) call ``ctx.colab()`` first, like the real colab steps, and
    are also recorded in ``located`` as ``(session, step, location)``. ``raises`` additionally accepts
    ``(step, location)`` and ``(session, step, location)`` keys.
    """

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.located: list[tuple[str, str, str]] = []
        self.raises: dict[object, BaseException] = {}
        self.on_step: Callable[[object, Step], None] | None = None

    def get_step(self, step: Step | str, location: str = "local") -> Callable:
        step = Step(step)

        def run(ctx) -> None:
            self.calls.append((ctx.session.id, step.value))
            self.located.append((ctx.session.id, step.value, location))
            if location == "colab":
                ctx.colab()
            exc = (
                self.raises.get((ctx.session.id, step.value, location))
                or self.raises.get((step.value, location))
                or self.raises.get((ctx.session.id, step.value))
                or self.raises.get(step.value)
            )
            if exc is not None:
                raise exc
            if self.on_step is not None:
                self.on_step(ctx, step)

        return run

    def steps_of(self, sid: str) -> list[str]:
        return [s for (i, s) in self.calls if i == sid]


@pytest.fixture
def steps(monkeypatch: pytest.MonkeyPatch) -> FakeSteps:
    fake = FakeSteps()
    monkeypatch.setattr(registry, "get_step", fake.get_step)
    return fake


@pytest.fixture
def sysstate(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Mutable fake machine state: ``ac`` (on AC power), ``idle`` (seconds since last input, None = unknown)."""
    state: dict = {"ac": True, "idle": 10_000.0}
    monkeypatch.setattr(system, "on_ac_power", lambda: state["ac"])
    monkeypatch.setattr(system, "idle_seconds", lambda: state["idle"])
    return state


@pytest.fixture(autouse=True)
def _no_caffeinate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(system, "prevent_sleep", contextlib.nullcontext)


@pytest.fixture
def notes(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """Notifications sent by the runner as ``(title, message)``; nothing reaches Notification Center."""
    sent: list[tuple[str, str]] = []

    def fake_notify(title: str, message: str, subtitle: str | None = None) -> bool:
        sent.append((title, message))
        return True

    monkeypatch.setattr(runner, "notify", fake_notify)
    return sent


@pytest.fixture(autouse=True)
def launchd_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Dry-run launchctl and a temporary LaunchAgents directory for every test in this package."""
    agents = tmp_path / "LaunchAgents"
    monkeypatch.setenv(launchd.ENV_LAUNCH_AGENTS_DIR, str(agents))
    monkeypatch.setenv(launchd.ENV_DRYRUN, "1")
    launchd.LAUNCHCTL_CALLS.clear()

    def forbidden(*a, **k):
        raise AssertionError(f"launchctl must not run in tests: {a}")

    # Replace only launchd's reference to subprocess (not the real module), so a real launchctl call fails the test.
    monkeypatch.setattr(launchd, "subprocess", SimpleNamespace(run=forbidden, SubprocessError=_NeverRaised))
    return agents


@pytest.fixture
def add_session(repo: Repository) -> Callable[..., Session]:
    def _add(started_at: str = "2026-11-27T10:00:00+09:00", *, enqueue: bool = True, **kw) -> Session:
        s = repo.create_session(started_at=started_at, input_type=InputType.import_, **kw)
        if enqueue:
            queue.enqueue_session(repo, s.id)
        return s

    return _add
