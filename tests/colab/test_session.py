"""ColabSession / ColabPool / cleanup_orphans against the fake Colab CLI (G1).

Uses a tiny test-only worker (``ColabSession(worker_path=...)``) so these tests do not depend on
G2's ``vv_worker``; one test runs the real worker's ``ping`` when it is implemented.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from voicevault.colab.cli import ColabCLI
from voicevault.colab.errors import ColabAuthRequired, ColabError, ColabUnavailable, RemoteError
from voicevault.colab.session import (
    REMOTE_ROOT,
    ColabPool,
    ColabSession,
    cleanup_orphans,
    default_worker_path,
    remote_path,
)
from voicevault.config import Config
from voicevault.db import Repository
from voicevault.paths import Paths, atomic_write_json

FAKE_PATH = Path(__file__).with_name("fake_colab_cli.py")
_spec = importlib.util.spec_from_file_location("fake_colab_cli_for_test_session", FAKE_PATH)
assert _spec and _spec.loader
fake_colab_cli = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fake_colab_cli)

TEST_WORKER = """
import json, os, sys, time, traceback
ROOT = os.environ.get("VV_COLAB_ROOT", "/content/vv")

def dispatch(callid):
    io = os.path.join(ROOT, "io")
    with open(os.path.join(io, callid + ".args.json"), encoding="utf-8") as f:
        req = json.load(f)
    func, args = req["func"], req["args"]
    if func == "noresult":
        raise RuntimeError("died before writing a result")
    try:
        if func == "ping":
            if os.path.exists(os.path.join(ROOT, "fail_ping")):
                raise RuntimeError("ping failed")
            result = {"python": sys.version.split()[0], "gpu": "Fake T4"}
        elif func == "echo":
            result = {"args": args}
        elif func == "progress":
            print("noise line")
            print("VVPROGRESS 0.25")
            print("VVLOG halfway there")
            print("VVPROGRESS 1.5")
            print("VVPROGRESS nan-ish")
            result = {"done": True}
        elif func == "boom":
            raise ValueError("bad input")
        elif func == "garbage":
            with open(os.path.join(io, callid + ".result.json"), "w") as f:
                f.write("not json")
            return
        else:
            raise KeyError(func)
        out = {"ok": True, "result": result}
    except Exception as e:
        out = {"ok": False, "error": type(e).__name__ + ": " + str(e), "traceback": traceback.format_exc()}
    with open(os.path.join(io, callid + ".result.json"), "w", encoding="utf-8") as f:
        json.dump(out, f)
"""


class Env:
    def __init__(self, root: Path, cfg: Config, paths: Paths, worker: Path) -> None:
        self.root = root
        self.cfg = cfg
        self.paths = paths
        self.worker = worker
        self.sleeps: list[float] = []

    def cli(self) -> ColabCLI:
        return ColabCLI(self.cfg, self.paths, history_dir=self.root / "history")

    def session(self, **kw: object) -> ColabSession:
        kw.setdefault("worker_path", self.worker)
        kw.setdefault("sleep", self.sleeps.append)
        return ColabSession(self.cfg, self.paths, cli=self.cli(), **kw)  # type: ignore[arg-type]

    def calls(self, cmd: str | None = None) -> list[list[str]]:
        path = self.root / "calls.jsonl"
        out = [json.loads(line)["argv"] for line in path.read_text().splitlines()] if path.exists() else []
        return [a for a in out if cmd is None or (len(a) > 2 and a[2] == cmd)]

    def server(self) -> dict:
        p = self.root / "server.json"
        return json.loads(p.read_text()) if p.exists() else {}

    def vm(self, name: str) -> Path:
        return self.root / "vms" / name

    def history(self, name: str) -> Path:
        return self.root / "history" / f"{name}.jsonl"

    @property
    def colab_json(self) -> Path:
        return self.paths.run / "colab.json"


@pytest.fixture
def env(cfg: Config, paths: Paths, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Env:
    root = tmp_path / "fake-colab"
    root.mkdir()
    monkeypatch.setenv("FAKE_COLAB_ROOT", str(root))
    monkeypatch.setenv("FAKE_COLAB_HISTORY", str(root / "history"))
    monkeypatch.delenv("FAKE_COLAB_SCENARIO", raising=False)
    monkeypatch.delenv("FAKE_COLAB_ASSIGN_FAILURES", raising=False)
    cfg.colab.cli = str(fake_colab_cli.make_wrapper(tmp_path / "bin"))
    cfg.colab.accelerators = ["T4", "L4"]
    cfg.colab.allocate_rounds = 2
    cfg.colab.allocate_backoff_seconds = 7
    cfg.colab.command_timeout_seconds = 30
    cfg.colab.exec_timeout_seconds = 60
    cfg.colab.purge_cli_history = True
    worker = tmp_path / "worker" / "vv_worker.py"
    worker.parent.mkdir()
    worker.write_text(TEST_WORKER, encoding="utf-8")
    return Env(root, cfg, paths, worker)


def scenario(monkeypatch: pytest.MonkeyPatch, *names: str) -> None:
    monkeypatch.setenv("FAKE_COLAB_SCENARIO", ",".join(names))


def audit(paths: Paths) -> list[dict]:
    with Repository(paths.db) as r:
        return list(reversed(r.list_audit(limit=1000)))


# --- open / close ----------------------------------------------------------------------------------
def test_open_and_close(env: Env) -> None:
    s = env.session()
    assert re.fullmatch(r"voicevault-[0-9a-f]{8}", s.name)
    assert env.calls() == []  # nothing happens before open()
    assert s.open() is s
    assert s.is_open and s.accelerator == "T4" and s.gpu == "Fake T4"
    info = json.loads(env.colab_json.read_text())
    assert info["name"] == s.name and info["accelerator"] == "T4" and info["opened_at"]
    worker_remote = env.vm(s.name) / "content" / "vv" / "vv_worker.py"
    assert worker_remote.read_bytes() == env.worker.read_bytes()
    assert (env.vm(s.name) / "content" / "vv" / "io").is_dir()

    rows = audit(env.paths)
    worker_rows = [r for r in rows if r["kind"] == "worker"]
    assert len(worker_rows) == 1
    w = worker_rows[0]
    assert w["destination"] == f"colab:{s.name}" and w["session_id"] is None
    assert w["bytes"] == env.worker.stat().st_size
    assert w["sha256"] == hashlib.sha256(env.worker.read_bytes()).hexdigest()
    assert env.history(s.name).exists()

    s.close()
    assert not s.is_open
    assert env.server() == {}
    assert not env.colab_json.exists()
    assert not env.history(s.name).exists()
    assert not env.vm(s.name).exists()
    stops = len(env.calls("stop"))
    s.close()  # idempotent
    assert len(env.calls("stop")) == stops


def test_open_twice_is_noop(env: Env) -> None:
    s = env.session()
    s.open()
    news = len(env.calls("new"))
    s.open()
    assert len(env.calls("new")) == news
    s.close()


def test_context_manager(env: Env) -> None:
    with env.session() as s:
        assert s.is_open
        name = s.name
        assert env.colab_json.exists()
    assert env.server() == {}
    assert not env.colab_json.exists()
    assert not env.history(name).exists()


def test_close_without_open(env: Env) -> None:
    s = env.session()
    s.close()
    assert env.calls() == []


def test_close_keeps_history_when_purge_disabled(env: Env) -> None:
    env.cfg.colab.purge_cli_history = False
    with env.session() as s:
        name = s.name
    assert env.history(name).exists()


def test_close_continues_after_stop_failure(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    s = env.session()
    s.open()
    scenario(monkeypatch, "stop_fail")
    s.close()  # does not raise
    assert not env.history(s.name).exists()
    # stop failed -> run/colab.json is kept so the next run cleans the VM up
    assert json.loads(env.colab_json.read_text())["name"] == s.name
    monkeypatch.delenv("FAKE_COLAB_SCENARIO")
    assert cleanup_orphans(env.cfg, env.paths, cli=env.cli()) == [s.name]
    assert env.server() == {} and not env.colab_json.exists()


def test_open_stops_orphans_first(env: Env) -> None:
    cli = env.cli()
    cli.new("voicevault-0badf00d", "T4")
    s = env.session()
    s.open()
    assert "voicevault-0badf00d" not in cli.sessions()
    assert cli.sessions() == [s.name]
    s.close()


# --- allocation ----------------------------------------------------------------------------------
def test_allocation_falls_back_to_next_accelerator(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    scenario(monkeypatch, "assign_503_T4")
    s = env.session()
    s.open()
    assert s.accelerator == "L4"
    assert json.loads(env.colab_json.read_text())["accelerator"] == "L4"
    assert env.sleeps == []
    assert [a[-1] for a in env.calls("new")] == ["T4", "L4"]
    s.close()


def test_allocation_retries_after_backoff(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_COLAB_ASSIGN_FAILURES", "2")  # T4 and L4 fail in round 1
    s = env.session()
    s.open()
    assert s.accelerator == "T4"
    assert env.sleeps == [7]
    assert len(env.calls("new")) == 3
    s.close()


def test_allocation_gives_up(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    env.cfg.colab.allocate_rounds = 3
    scenario(monkeypatch, "assign_503")
    s = env.session()
    with pytest.raises(ColabUnavailable) as ei:
        s.open()
    assert not isinstance(ei.value, ColabAuthRequired)
    assert "T4" in str(ei.value) and "L4" in str(ei.value)
    assert len(env.calls("new")) == 6
    assert env.sleeps == [7, 7]
    assert not s.is_open
    assert env.server() == {}
    assert not env.colab_json.exists()


def test_allocation_cpu_accelerator(env: Env) -> None:
    env.cfg.colab.accelerators = ["CPU"]
    with env.session() as s:
        assert s.accelerator == "CPU"
    assert env.calls("new")[0][2:] == ["new", "-s", s.name]


def test_open_auth_required(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    scenario(monkeypatch, "auth")
    s = env.session()
    with pytest.raises(ColabAuthRequired):
        s.open()
    assert env.calls("new") == []


def test_open_fails_at_ping_closes_vm(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    s = env.session()
    real_upload = s.cli.upload

    def upload(name: str, local: Path, remote: str) -> None:
        real_upload(name, local, remote)
        if remote.endswith("vv_worker.py"):
            (env.vm(name) / "content" / "vv" / "fail_ping").write_text("x")

    monkeypatch.setattr(s.cli, "upload", upload)
    with pytest.raises(RemoteError):
        s.open()
    assert not s.is_open
    assert env.server() == {}
    assert not env.colab_json.exists()
    assert not env.history(s.name).exists()


# --- files ---------------------------------------------------------------------------------------
def test_upload_creates_dirs_and_audits(env: Env, tmp_path: Path) -> None:
    part = tmp_path / "part_0000.flac"
    part.write_bytes(b"fLaC" + b"\x00" * 100)
    secret = tmp_path / "token"
    secret.write_text("hf_xxx")
    with env.session() as s:
        s.upload(part, "20261127-100000-abcd/part_0000.flac", session_id="20261127-100000-abcd", kind="audio_part")
        s.upload(part, "20261127-100000-abcd/part_0001.flac", session_id="20261127-100000-abcd", kind="audio_part")
        s.upload(secret, "secret/hf_token", session_id="20261127-100000-abcd", kind="secret")
        remote = env.vm(s.name) / "content" / "vv" / "20261127-100000-abcd" / "part_0000.flac"
        assert remote.read_bytes() == part.read_bytes()
        name = s.name
    rows = [r for r in audit(env.paths) if r["session_id"] == "20261127-100000-abcd"]
    assert [r["kind"] for r in rows] == ["audio_part", "audio_part", "secret"]
    assert rows[0]["destination"] == f"colab:{name}"
    assert rows[0]["bytes"] == 104
    assert rows[0]["sha256"] == hashlib.sha256(part.read_bytes()).hexdigest()
    assert rows[2]["sha256"] is None and rows[2]["bytes"] == 6


def test_failed_upload_is_audited(env: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    f = tmp_path / "a.txt"
    f.write_text("x")
    with env.session() as s:
        scenario(monkeypatch, "upload_fail")
        with pytest.raises(ColabError):
            s.upload(f, "a.txt", session_id=None, kind="llm_request")
        monkeypatch.delenv("FAKE_COLAB_SCENARIO")
    row = [r for r in audit(env.paths) if r["kind"] == "llm_request"][0]
    assert row["detail"] == "failed"


def test_upload_requires_open(env: Env, tmp_path: Path) -> None:
    f = tmp_path / "a.txt"
    f.write_text("x")
    with pytest.raises(ColabError):
        env.session().upload(f, "a.txt", session_id=None, kind="x")


def test_remote_path_validation() -> None:
    assert remote_path("io/x.json") == f"{REMOTE_ROOT}/io/x.json"
    for bad in ("", "/etc/passwd", "../x", "a/../b", "a//b", "a b", "a'b"):
        with pytest.raises(ValueError):
            remote_path(bad)


def test_download_atomic(env: Env, tmp_path: Path) -> None:
    f = tmp_path / "a.txt"
    f.write_text("hello")
    dest = tmp_path / "out" / "b.txt"
    with env.session() as s:
        s.upload(f, "a.txt", session_id=None, kind="test")
        s.download("a.txt", dest)
        assert dest.read_text() == "hello"
        dest.write_text("old")
        with pytest.raises(ColabError):
            s.download("missing.txt", dest)
    assert dest.read_text() == "old"
    assert [p.name for p in dest.parent.iterdir()] == ["b.txt"]  # no temp file left


# --- call() ----------------------------------------------------------------------------------------
def test_call_roundtrip_and_exact_code(env: Env) -> None:
    with env.session() as s:
        args = {"text": "TOPSECRET-本文", "n": 3}
        assert s.call("echo", args, session_id="20261127-100000-abcd") == {"args": args}
        hist = env.history(s.name).read_text()
        codes = [json.loads(line)["code"] for line in hist.splitlines() if '"execution"' in line]
        call_codes = [c for c in codes if "dispatch" in c]
        assert len(call_codes) == 2  # ping + echo
        m = re.fullmatch(
            r'import os, sys; sys\.path\.insert\(0, os\.environ\.get\("VV_COLAB_ROOT", "/content/vv"\)\); '
            r'import vv_worker; vv_worker\.dispatch\("([0-9a-f]{12})"\)',
            call_codes[-1],
        )
        assert m, call_codes[-1]
        assert "TOPSECRET" not in hist
        callid = m.group(1)
        assert (env.vm(s.name) / "content" / "vv" / "io" / f"{callid}.args.json").exists()
    rows = [r for r in audit(env.paths) if r["kind"] == "call_args"]
    assert [r["detail"] for r in rows] == ["ping", "echo"]
    assert rows[1]["session_id"] == "20261127-100000-abcd"


def test_call_progress_and_log(env: Env, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger="voicevault.colab")
    seen: list[float] = []
    with env.session() as s:
        assert s.call("progress", {}, progress=seen.append) == {"done": True}
    assert seen == [0.25, 1.0]
    assert "halfway there" in caplog.text
    assert "noise line" not in caplog.text


def test_call_progress_callback_errors_are_ignored(env: Env) -> None:
    def bad(_v: float) -> None:
        raise RuntimeError("ui gone")

    with env.session() as s:
        assert s.call("progress", {}, progress=bad) == {"done": True}


def test_call_remote_error(env: Env) -> None:
    with env.session() as s:
        with pytest.raises(RemoteError) as ei:
            s.call("boom", {})
    assert "ValueError: bad input" in str(ei.value)
    assert "Traceback" in ei.value.remote_traceback
    assert "boom" in str(ei.value)


def test_call_without_result_file(env: Env) -> None:
    with env.session() as s:
        with pytest.raises(ColabError) as ei:
            s.call("noresult", {})
    assert not isinstance(ei.value, RemoteError | ColabUnavailable)


def test_call_bad_result_file(env: Env) -> None:
    with env.session() as s:
        with pytest.raises(ColabError) as ei:
            s.call("garbage", {})
    assert not isinstance(ei.value, RemoteError)


def test_call_timeout(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    with env.session() as s:
        scenario(monkeypatch, "exec_hang")
        with pytest.raises(ColabError):
            s.call("echo", {}, timeout=1)
        monkeypatch.delenv("FAKE_COLAB_SCENARIO")


def test_call_requires_open(env: Env) -> None:
    with pytest.raises(ColabError):
        env.session().call("ping", {})


def test_memo(env: Env) -> None:
    s = env.session()
    s.open()
    s.memo().add("asr_ready")
    assert "asr_ready" in s.memo()
    s.close()
    assert s.memo() == set()


# --- cleanup_orphans -----------------------------------------------------------------------------
def test_cleanup_orphans(env: Env, cfg: Config, paths: Paths) -> None:
    cli = env.cli()
    cli.new("voicevault-11111111", "T4")
    cli.new("voicevault-22222222", "T4")
    cli.new("mywork", "T4")  # not ours: never touched
    cli.new("voicevaultx-33333333", None)  # prefix must match "<prefix>-"
    other = ColabCLI(cfg, Paths(paths.data_dir / "other"), history_dir=env.root / "history")
    other.new("voicevault-44444444", "L4")  # another state file: shows as [?] here
    atomic_write_json(env.colab_json, {"name": "voicevault-22222222", "accelerator": "T4", "opened_at": "x"})
    cli.exec_code("voicevault-11111111", "print(1)", timeout=30)
    assert env.history("voicevault-11111111").exists()

    stopped = cleanup_orphans(cfg, paths, cli=cli)
    assert sorted(stopped) == ["voicevault-11111111", "voicevault-22222222"]
    assert sorted(cli.sessions()) == ["mywork", "voicevaultx-33333333"]
    assert other.sessions() == ["voicevault-44444444"]
    assert not env.colab_json.exists()
    assert not env.history("voicevault-11111111").exists()
    assert cleanup_orphans(cfg, paths, cli=cli) == []


def test_cleanup_leftover_already_gone(env: Env, cfg: Config, paths: Paths) -> None:
    atomic_write_json(env.colab_json, {"name": "voicevault-deadbeef", "accelerator": "T4", "opened_at": "x"})
    assert cleanup_orphans(cfg, paths, cli=env.cli()) == []
    assert not env.colab_json.exists()


def test_cleanup_skips_vm_of_live_process(env: Env, cfg: Config, paths: Paths) -> None:
    cli = env.cli()
    cli.new("voicevault-11111111", "T4")
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        atomic_write_json(
            env.colab_json,
            {"name": "voicevault-11111111", "accelerator": "T4", "opened_at": "x", "pid": proc.pid},
        )
        assert cleanup_orphans(cfg, paths, cli=cli) == []
        assert cli.sessions() == ["voicevault-11111111"]
    finally:
        proc.kill()
        proc.wait()
    assert cleanup_orphans(cfg, paths, cli=cli) == ["voicevault-11111111"]


def test_cleanup_auth_required(env: Env, cfg: Config, paths: Paths, monkeypatch: pytest.MonkeyPatch) -> None:
    scenario(monkeypatch, "auth")
    with pytest.raises(ColabAuthRequired):
        cleanup_orphans(cfg, paths, cli=env.cli())


# --- ColabPool -----------------------------------------------------------------------------------
def test_pool_lazy_and_reused(env: Env) -> None:
    pool = ColabPool(env.cfg, env.paths, cli=env.cli(), worker_path=env.worker, sleep=env.sleeps.append)
    assert not pool.active
    assert env.calls() == []
    s1 = pool.get()
    assert pool.active and s1.is_open
    assert pool.get() is s1
    assert len(env.calls("new")) == 1
    pool.close()
    assert not pool.active
    assert env.server() == {}
    pool.close()  # idempotent
    s2 = pool.get()  # a later colab step rents a new VM
    assert s2 is not s1 and s2.is_open
    pool.close()


def test_pool_remembers_unavailable(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    scenario(monkeypatch, "assign_503")
    pool = ColabPool(env.cfg, env.paths, cli=env.cli(), worker_path=env.worker, sleep=env.sleeps.append)
    with pytest.raises(ColabUnavailable) as e1:
        pool.get()
    news = len(env.calls("new"))
    monkeypatch.delenv("FAKE_COLAB_SCENARIO")
    with pytest.raises(ColabUnavailable) as e2:
        pool.get()
    assert e2.value is e1.value
    assert len(env.calls("new")) == news
    assert not pool.active
    pool.close()


def test_pool_does_not_remember_other_errors(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    scenario(monkeypatch, "upload_fail")
    pool = ColabPool(env.cfg, env.paths, cli=env.cli(), worker_path=env.worker, sleep=env.sleeps.append)
    with pytest.raises(ColabError) as ei:
        pool.get()
    assert not isinstance(ei.value, ColabUnavailable)
    monkeypatch.delenv("FAKE_COLAB_SCENARIO")
    assert pool.get().is_open
    pool.close()
    assert env.server() == {}


# --- the real worker (G2) --------------------------------------------------------------------------
def test_default_worker_path_exists() -> None:
    assert default_worker_path().name == "vv_worker.py"
    assert default_worker_path().is_file()


def test_real_worker_ping(env: Env) -> None:
    if "NotImplementedError" in default_worker_path().read_text(encoding="utf-8").split("def dispatch", 1)[-1][:400]:
        pytest.skip("vv_worker.dispatch is not implemented yet (G2)")
    with ColabSession(env.cfg, env.paths, cli=env.cli(), sleep=env.sleeps.append) as s:
        assert "python" in s.call("ping", {"fake": True})
    assert os.environ.get("FAKE_COLAB_ROOT")
