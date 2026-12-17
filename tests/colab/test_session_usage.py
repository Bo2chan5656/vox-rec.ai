"""Usage recording hooks in ColabSession / cleanup_orphans, against the fake Colab CLI (design §15)."""

from __future__ import annotations

import importlib.util
import json
import sqlite3
from pathlib import Path

import pytest

from voicevault.colab import usage as usage_mod
from voicevault.colab.cli import ColabCLI
from voicevault.colab.errors import ColabUnavailable, RemoteError
from voicevault.colab.session import ColabSession, cleanup_orphans
from voicevault.config import Config
from voicevault.db import Repository
from voicevault.paths import Paths, atomic_write_json

FAKE_PATH = Path(__file__).with_name("fake_colab_cli.py")
_spec = importlib.util.spec_from_file_location("fake_colab_cli_for_test_session_usage", FAKE_PATH)
assert _spec and _spec.loader
fake_colab_cli = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fake_colab_cli)

WORKER = """
import json, os, sys, time
ROOT = os.environ.get("VV_COLAB_ROOT", "/content/vv")

def dispatch(callid):
    io = os.path.join(ROOT, "io")
    with open(os.path.join(io, callid + ".args.json"), encoding="utf-8") as f:
        req = json.load(f)
    func = req["func"]
    if func == "ping":
        out = {"ok": True, "result": {"python": sys.version.split()[0], "gpu": "Fake T4"}}
    elif func == "work":
        time.sleep(0.2)
        out = {"ok": True, "result": {}}
    else:
        out = {"ok": False, "error": "ValueError: boom", "traceback": ""}
    with open(os.path.join(io, callid + ".result.json"), "w", encoding="utf-8") as f:
        json.dump(out, f)
"""


class Stopped(BaseException):
    """Stands in for the runner's RunnerStopped."""


@pytest.fixture
def env(cfg: Config, paths: Paths, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = tmp_path / "fake-colab"
    root.mkdir()
    monkeypatch.setenv("FAKE_COLAB_ROOT", str(root))
    monkeypatch.setenv("FAKE_COLAB_HISTORY", str(root / "history"))
    monkeypatch.delenv("FAKE_COLAB_SCENARIO", raising=False)
    monkeypatch.delenv("FAKE_COLAB_ASSIGN_FAILURES", raising=False)
    monkeypatch.setenv("FAKE_COLAB_BALANCE", "600")
    monkeypatch.setenv("FAKE_COLAB_RATE", "1.8")
    cfg.colab.cli = str(fake_colab_cli.make_wrapper(tmp_path / "bin"))
    cfg.colab.accelerators = ["L4", "T4"]
    cfg.colab.allocate_rounds = 1
    cfg.colab.command_timeout_seconds = 30
    cfg.colab.exec_timeout_seconds = 60
    worker = tmp_path / "worker" / "vv_worker.py"
    worker.parent.mkdir()
    worker.write_text(WORKER, encoding="utf-8")

    def make(**kw) -> ColabSession:
        cli = ColabCLI(cfg, paths, history_dir=root / "history")
        return ColabSession(cfg, paths, cli=cli, worker_path=worker, sleep=lambda s: None, **kw)

    make.root = root  # type: ignore[attr-defined]
    return make


def calls(root: Path, cmd: str) -> list[list[str]]:
    lines = (root / "calls.jsonl").read_text().splitlines()
    return [a for a in (json.loads(x)["argv"] for x in lines) if len(a) > 2 and a[2] == cmd]


def db(paths: Paths) -> Repository:
    return Repository(paths.db)


def test_open_call_close_records_everything(env, paths: Paths, monkeypatch: pytest.MonkeyPatch) -> None:
    s = env()
    s.open()
    with db(paths) as r:
        vm = r.get_colab_vm(s.name)
        assert vm["accelerator"] == "L4" and vm["status"] == "open" and vm["gpu"] == "Fake T4"
        assert vm["rate"] == pytest.approx(1.8) and vm["balance_open"] == 600.0
        assert [b["source"] for b in r.list_colab_balance()] == ["vm_open"]
    s.call("work", {}, session_id="20261128-100000-aaaa")
    with pytest.raises(RemoteError):
        s.call("boom", {}, session_id="20261128-100000-aaaa")
    monkeypatch.setenv("FAKE_COLAB_BALANCE", "598.5")
    s.close()
    s.close()  # idempotent: one close record, one usage call
    with db(paths) as r:
        vm = r.get_colab_vm(s.name)
        assert vm["status"] == "closed" and vm["closed_at"] and vm["balance_close"] == 598.5
        assert [b["source"] for b in r.list_colab_balance()] == ["vm_close", "vm_open"]
        rows = r.list_colab_calls(vm_names=[s.name])
        assert [(c["func"], c["session_id"], c["ok"]) for c in rows] == [
            ("ping", None, True),
            ("work", "20261128-100000-aaaa", True),
            ("boom", "20261128-100000-aaaa", False),
        ]
        assert rows[1]["seconds"] >= 0.2
    assert len(calls(env.root, "usage")) == 2  # vm_open + vm_close


def test_usage_failure_does_not_block_open_or_close(env, paths: Paths, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_COLAB_SCENARIO", "usage_fail")
    s = env()
    s.open()
    s.close()
    with db(paths) as r:
        vm = r.get_colab_vm(s.name)
        assert vm["status"] == "closed" and vm["rate"] is None and vm["balance_open"] is None
        assert r.list_colab_balance() == []
    assert not (paths.run / "colab.json").exists()


def test_stop_failure_marks_stop_failed_without_usage(env, paths: Paths, monkeypatch: pytest.MonkeyPatch) -> None:
    s = env()
    s.open()
    monkeypatch.setenv("FAKE_COLAB_SCENARIO", "stop_fail")
    s.close()
    with db(paths) as r:
        assert r.get_colab_vm(s.name)["status"] == "stop_failed"
        assert [b["source"] for b in r.list_colab_balance()] == ["vm_open"]
    assert len(calls(env.root, "usage")) == 1


def test_allocation_failure_records_nothing(env, paths: Paths, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_COLAB_SCENARIO", "assign_503")
    s = env()
    with pytest.raises(ColabUnavailable):
        s.open()
    with db(paths) as r:
        assert r.list_colab_vms() == [] and r.list_colab_balance() == []
    assert calls(env.root, "usage") == []


def test_db_errors_never_fail_processing(env, paths: Paths, monkeypatch: pytest.MonkeyPatch) -> None:
    def locked(*a, **k):
        raise sqlite3.OperationalError("database is locked")

    for name in ("add_colab_vm", "update_colab_vm", "add_colab_call", "add_colab_balance"):
        monkeypatch.setattr(Repository, name, locked)
    s = env()
    s.open()
    assert s.call("work", {}, session_id="20261128-100000-aaaa") == {}
    s.close()
    assert not s.is_open
    assert not (paths.run / "colab.json").exists()
    assert json.loads((env.root / "server.json").read_text()) == {}  # the VM was released


def test_close_usage_uses_short_timeout(env, paths: Paths, monkeypatch: pytest.MonkeyPatch) -> None:
    s = env()
    s.open()
    seen: list[float | None] = []
    real = ColabCLI.usage

    def spy(self, *, timeout=None):
        seen.append(timeout)
        return real(self, timeout=timeout)

    monkeypatch.setattr(ColabCLI, "usage", spy)
    s.close()
    assert seen == [usage_mod.CLOSE_USAGE_TIMEOUT] and seen[0] <= 10


def test_close_usage_error_after_stop_is_swallowed(env, paths: Paths, monkeypatch: pytest.MonkeyPatch) -> None:
    s = env()
    s.open()

    def boom(self, *, timeout=None):
        raise RuntimeError("unexpected")

    monkeypatch.setattr(ColabCLI, "usage", boom)
    s.close()
    with db(paths) as r:
        assert r.get_colab_vm(s.name)["status"] == "closed"


def test_interrupted_call_is_recorded_and_propagates(env, paths: Paths, monkeypatch: pytest.MonkeyPatch) -> None:
    s = env()
    s.open()

    def interrupted(*a, **k):
        raise Stopped()

    monkeypatch.setattr(s.cli, "exec_code", interrupted)
    with pytest.raises(Stopped):
        s.call("work", {}, session_id="20261128-100000-aaaa")
    monkeypatch.undo()
    s.close()
    with db(paths) as r:
        work = [c for c in r.list_colab_calls(session_id="20261128-100000-aaaa")]
        assert len(work) == 1 and work[0]["ok"] is False


def test_cleanup_orphans_marks_rows(env, cfg: Config, paths: Paths) -> None:
    leftover = env()
    leftover.open()
    # simulate a killed runner: the VM is still rented and run/colab.json names it (dead pid)
    leftover._allocated = False
    leftover._open = False
    atomic_write_json(paths.run / "colab.json", {"name": leftover.name, "accelerator": "L4", "pid": 999999})
    with db(paths) as r:
        r.add_colab_vm("voicevault-vanished", "T4", "2026-11-28T09:00:00+09:00")  # gone from the server
    cli = ColabCLI(cfg, paths, history_dir=env.root / "history")
    assert cleanup_orphans(cfg, paths, cli=cli) == [leftover.name]
    leftover.close()  # only closes its repository now
    with db(paths) as r:
        assert r.get_colab_vm(leftover.name)["status"] == "orphan_stopped"
        vanished = r.get_colab_vm("voicevault-vanished")
        assert vanished["status"] == "lost" and vanished["closed_at"] == "2026-11-28T09:00:00+09:00"
