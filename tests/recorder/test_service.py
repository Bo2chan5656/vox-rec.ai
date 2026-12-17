"""Recorder service + client over the real Unix socket, with the fake audio backend.

The service runs in a thread (or a subprocess with ``VOICEVAULT_RECORDER_FAKE``) inside the
test's tmp data dir. pytest's tmp paths are longer than macOS's 104-byte AF_UNIX limit, so these
tests also exercise the short fallback socket path of :func:`voicevault.recorder.ipc.socket_path`.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from voicevault.config import save_config
from voicevault.models import InputType
from voicevault.recorder import client, ipc
from voicevault.recorder.service import RecorderService
from voicevault.recorder.source import ENV_FAKE, FakeBackend


@pytest.fixture(autouse=True)
def no_notifications(monkeypatch):
    monkeypatch.setattr("voicevault.notify.notify", lambda *a, **k: True)


@pytest.fixture
def scfg(cfg):
    live, ar = cfg.input.live, cfg.input.auto_record
    live.chunk_minutes = 0.05  # 3 s chunks
    ar.zero_seconds = 0.5
    ar.on_confirm_seconds = 0.2
    ar.preroll_seconds = 1.0
    ar.min_session_seconds = 2.0
    ar.reconnect_grace_seconds = 3.0
    ar.poll_seconds = 0.5
    ar.notify = False
    return cfg


def wait_until(cond, timeout: float = 10.0, interval: float = 0.02):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = cond()
        if value:
            return value
        time.sleep(interval)
    raise AssertionError("condition not met in time")


class Running:
    def __init__(self, cfg, backend, mode="auto", **kw):
        self.svc = RecorderService(
            cfg, mode=mode, backend=backend, sleep_guard=contextlib.nullcontext, install_signals=False, **kw
        )
        self.rc: int | None = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        assert self.svc.ready.wait(10) or self.rc is not None

    def _run(self):
        self.rc = self.svc.run()

    def stop(self):
        self.svc.request_shutdown()
        self.thread.join(10)
        assert not self.thread.is_alive()


@pytest.fixture
def running():
    started: list[Running] = []

    def _start(cfg, backend, mode="auto", **kw) -> Running:
        r = Running(cfg, backend, mode, **kw)
        started.append(r)
        return r

    yield _start
    for r in started:
        r.stop()


# --- client without a service ------------------------------------------------------------------------


def test_get_status_none_and_commands_fail_without_service(scfg):
    assert client.get_status(scfg) is None
    for fn in (client.stop, client.pause, client.resume):
        resp = fn(scfg)
        assert resp["ok"] is False and resp["error"] == client.NOT_RUNNING


def test_stale_socket_is_cleaned_up(scfg, paths):
    sock = ipc.socket_path(paths)
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.bind(str(sock))
    s.close()  # leaves the socket file behind, nobody listening
    paths.recorder_json.write_text("{}")
    assert sock.exists()
    assert client.get_status(scfg) is None
    assert not sock.exists() and not paths.recorder_json.exists()


def test_socket_path_fallback_is_short_and_stable(paths, tmp_path):
    p = ipc.socket_path(paths)
    assert len(os.fsencode(str(p))) <= ipc.MAX_SOCK_PATH
    assert ipc.socket_path(paths) == p
    from voicevault.paths import Paths

    short = Paths(Path("/tmp/vv"))
    assert ipc.socket_path(short) == short.recorder_sock


# --- auto mode -----------------------------------------------------------------------------------------


def test_auto_mode_records_tx_on_off_and_sessionizes(scfg, repo, running, paths):
    backend = FakeBackend([("zero", 1), ("tone", 4)], after="zero", pace=0.001)
    r = running(scfg, backend)
    st = wait_until(lambda: (s := client.get_status(scfg)) and s["state"] == "recording" and s)
    assert st["mode"] == "auto" and st["auto_enabled"] is True and st["kind"] == "auto"
    assert st["device"] == "Wireless Mic Rx" and st["trigger"] == "digital_zero"
    assert st["recording_id"] and st["level_dbfs"] is not None
    on_disk = json.loads(paths.recorder_json.read_text())
    assert set(on_disk) >= {
        "pid", "mode", "state", "device", "trigger", "level_dbfs", "recording_id", "started_at",
        "elapsed_s", "auto_enabled", "message", "updated_at",
    }  # fmt: skip

    sessions = wait_until(lambda: repo.list_sessions())
    s = sessions[0]
    assert s.input_type is InputType.live_auto and s.duration_ms == 4000 and s.gaps == []
    assert sum(f.duration_ms for f in repo.list_source_files(s.id)) == 4000
    st = wait_until(lambda: (x := client.get_status(scfg)) and x["state"] == "waiting" and x)
    assert st["last_session_id"] == s.id
    assert not list(paths.recordings.iterdir())
    r.stop()
    assert not ipc.socket_path(paths).exists() and not paths.recorder_json.exists()


def test_short_auto_recording_discarded(scfg, repo, running, paths):
    backend = FakeBackend([("zero", 0.5), ("tone", 1.0)], after="zero", pace=0.001)
    running(scfg, backend)
    wait_until(lambda: (s := client.get_status(scfg)) and s["state"] == "recording")
    wait_until(lambda: (s := client.get_status(scfg)) and s["state"] == "waiting")
    time.sleep(0.1)
    assert repo.list_sessions() == []
    assert not list(paths.recordings.iterdir())


def test_receiver_unplugged_and_back_within_grace_keeps_one_session(scfg, repo, running):
    backend = FakeBackend([("tone", 2), ("gone", 1.5), ("tone", 2)], after="zero", pace=0.001)
    running(scfg, backend)
    s = wait_until(lambda: repo.list_sessions())[0]
    assert len(s.gaps) == 1
    gap = s.gaps[0]
    assert gap["start_ms"] == 2000 and 3400 <= gap["end_ms"] <= 4200
    files = repo.list_source_files(s.id)
    assert files[-1].offset_ms == gap["end_ms"]  # the chunk after a gap starts at the gap end
    assert sum(f.duration_ms for f in files) == 4000
    assert s.duration_ms == 4000 + gap["end_ms"] - gap["start_ms"]


def test_mac_sleep_longer_than_grace_splits_sessions(scfg, repo, running):
    backend = FakeBackend([("tone", 3), ("sleep", 10), ("tone", 3)], after="zero", pace=0.001)
    running(scfg, backend)
    sessions = wait_until(lambda: len(repo.list_sessions()) == 2 and repo.list_sessions())
    assert sorted(s.duration_ms for s in sessions) == [3000, 3000]
    assert all(s.gaps == [] for s in sessions)


def test_bluetooth_device_presence(scfg, repo, running):
    scfg.input.live.devices = ["Mic Mini"]
    backend = FakeBackend(
        [("tone", 2), ("gone", 1.0), ("tone", 1), ("gone", 10)], device_name="DJI Mic Mini 2S", pace=0.001
    )
    running(scfg, backend)
    s = wait_until(lambda: repo.list_sessions())[0]
    assert s.input_device == "DJI Mic Mini 2S" and s.meta["trigger"] == "device_presence"
    assert len(s.gaps) == 1 and sum(f.duration_ms for f in repo.list_source_files(s.id)) == 3000


def test_pause_resume_stop_over_socket_and_off_on_rule(scfg, repo, running):
    backend = FakeBackend([("tone", 3)], after="hold")
    running(scfg, backend)
    wait_until(lambda: (s := client.get_status(scfg)) and s["state"] == "recording")
    resp = client.pause(scfg)
    assert resp["ok"] and resp["status"]["state"] == "paused"
    resp = client.resume(scfg)
    assert resp["ok"] and resp["status"]["state"] == "recording"
    resp = client.stop(scfg)
    assert resp["ok"] and resp["session_id"]
    assert repo.get_session(resp["session_id"]).input_type is InputType.live_auto
    st = resp["status"]
    assert st["state"] == "waiting" and "手動で停止" in st["message"]  # TX still on: no auto restart
    resp = client.stop(scfg)
    assert resp["ok"] is False and resp["error"] == "録音していません"


def test_pause_while_waiting_and_manual_start_in_auto_service(scfg, repo, running):
    backend = FakeBackend([], after="zero", pace=0.002)
    running(scfg, backend)
    wait_until(lambda: (s := client.get_status(scfg)) and s["state"] == "waiting")
    resp = client.pause(scfg)
    assert resp["ok"] and resp["status"]["state"] == "paused" and resp["status"]["recording_id"] is None
    resp = client.start_manual(scfg)  # an explicit start overrides the pause
    assert resp["ok"], resp
    st = resp["status"]
    assert st["state"] == "recording" and st["kind"] == "manual" and st["recording_id"]
    assert client.start_manual(scfg)["message"] == "すでに録音中です"
    time.sleep(0.2)
    resp = client.stop(scfg)
    assert resp["ok"] and resp["session_id"]
    assert repo.get_session(resp["session_id"]).input_type is InputType.live_manual  # zeros, but never discarded


def test_unknown_command_and_bad_request(scfg, running, paths):
    running(scfg, FakeBackend([], after="zero", pace=0.002))
    sock = ipc.socket_path(paths)
    assert ipc.request(sock, {"cmd": "dance"})["ok"] is False
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.connect(str(sock))
        s.sendall(b"not json\n")
        resp = json.loads(ipc.recv_line(s))
    assert resp["ok"] is False


def test_device_missing_message(scfg, running):
    scfg.input.live.devices = ["No Such Device"]
    running(scfg, FakeBackend([], after="zero"))
    st = wait_until(lambda: client.get_status(scfg))
    assert st["state"] == "waiting" and "見つかりません" in st["message"]
    resp = client.start_manual(scfg)
    assert resp["ok"] is False and "見つかりません" in resp["error"]


# --- manual mode -------------------------------------------------------------------------------------------


def test_manual_mode_records_immediately_and_exits_after_stop(scfg, repo, running):
    r = running(scfg, FakeBackend([("tone", 2)], after="hold"), mode="manual")
    st = wait_until(lambda: (s := client.get_status(scfg)) and s["state"] == "recording" and s)
    assert st["mode"] == "manual" and st["kind"] == "manual" and st["auto_enabled"] is False
    wait_until(lambda: client.get_status(scfg)["audio_s"] == 2.0)
    resp = client.stop(scfg)
    assert resp["ok"] and resp["session_id"]
    r.thread.join(10)
    assert r.rc == 0
    s = repo.get_session(resp["session_id"])
    assert s.input_type is InputType.live_manual and s.duration_ms == 2000
    assert client.get_status(scfg) is None


def test_second_manual_instance_is_refused(scfg, running):
    running(scfg, FakeBackend([("tone", 1)], after="hold"), mode="manual")
    second = RecorderService(scfg, mode="manual", backend=FakeBackend([]), install_signals=False)
    assert second.run() == 1


def test_permission_denied_is_an_error_state(scfg, running):
    r = running(scfg, FakeBackend([("tone", 1)], permission="denied"), mode="manual", manual_error_linger=0.5)
    st = client.get_status(scfg)
    assert st is not None and st["state"] == "error" and "許可" in st["message"]
    resp = client.start_manual(scfg)
    assert resp["ok"] is False and "許可" in resp["error"]
    r.thread.join(10)
    assert r.rc == 1


def test_permission_denied_auto_mode_stays_up_without_recording(scfg, running):
    running(scfg, FakeBackend([("tone", 5)], permission="denied"))
    st = client.get_status(scfg)
    assert st["state"] == "error"
    time.sleep(0.2)
    assert client.get_status(scfg)["recording_id"] is None


def test_start_manual_spawns_service_when_none(scfg, repo, running, monkeypatch):
    spawned = []

    def fake_spawn(cfg, device):
        spawned.append(device)
        r = running(
            cfg, FakeBackend([("tone", 1)], after="hold", device_name="USB Mic X"), mode="manual", device=device
        )

        class Proc:
            def poll(self):
                return r.rc

        return Proc()

    monkeypatch.setattr(client, "_spawn_service", fake_spawn)
    resp = client.start_manual(scfg, device="usb mic")
    assert resp["ok"], resp
    assert spawned == ["usb mic"]
    assert resp["status"]["device"] == "USB Mic X"
    resp = client.stop(scfg)
    assert resp["ok"] and repo.get_session(resp["session_id"]).input_device == "USB Mic X"


# --- subprocesses: CLI wiring and SIGTERM ------------------------------------------------------------------


def _env(script: list, **extra) -> dict:
    env = os.environ.copy()
    env[ENV_FAKE] = json.dumps({"script": script, **extra})
    return env


def test_rec_serve_manual_subprocess(scfg, repo, paths):
    save_config(scfg)
    proc = subprocess.Popen(
        [sys.executable, "-m", "voicevault", "rec", "serve", "--manual"],
        env=_env([["tone", 2.5]]),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    try:
        wait_until(lambda: (s := client.get_status(scfg)) and s.get("audio_s") == 2.5, timeout=30)
        resp = client.stop(scfg)
        assert resp["ok"], resp
        assert proc.wait(15) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
    s = repo.get_session(resp["session_id"])
    assert s.input_type is InputType.live_manual and s.duration_ms == 2500
    assert (paths.logs / "recorder.log").exists()


def test_watch_sigterm_finalizes_recording(scfg, repo, paths):
    save_config(scfg)
    proc = subprocess.Popen(
        [sys.executable, "-m", "voicevault", "watch"],
        env=_env([["zero", 0.5], ["tone", 3]]),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    try:
        wait_until(lambda: (s := client.get_status(scfg)) and s.get("audio_s") == 3.0, timeout=30)
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(15) == 0
    finally:
        if proc.poll() is None:
            proc.kill()
    s = repo.list_sessions()
    assert len(s) == 1 and s[0].input_type is InputType.live_auto and s[0].meta["end_reason"] == "shutdown"
    assert not ipc.socket_path(paths).exists() and not paths.recorder_json.exists()
    assert client.get_status(scfg) is None
