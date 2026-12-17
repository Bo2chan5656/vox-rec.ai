"""CLI: rec status / stop / auto on|off|status."""

from __future__ import annotations

import contextlib
import threading
import time

import pytest
from typer.testing import CliRunner

from voicevault.cli import app
from voicevault.cli.rec import format_status
from voicevault.config import load_config
from voicevault.recorder import client
from voicevault.recorder.service import RecorderService
from voicevault.recorder.source import FakeBackend

runner = CliRunner()


@pytest.fixture(autouse=True)
def no_notifications(monkeypatch):
    monkeypatch.setattr("voicevault.notify.notify", lambda *a, **k: True)


@pytest.fixture
def fake_launchd(monkeypatch):
    calls: list[str] = []
    monkeypatch.setattr("voicevault.launchd.install_watch_agent", lambda cfg: calls.append("install"))
    monkeypatch.setattr("voicevault.launchd.uninstall_watch_agent", lambda: calls.append("uninstall"))
    monkeypatch.setattr(
        "voicevault.launchd.agent_status",
        lambda: {
            "io.github.voicevault.runonce": {"installed": True, "loaded": True},
            "io.github.voicevault.watch": {"installed": True, "loaded": True, "pid": 4321},
        },
    )
    return calls


def test_rec_status_without_service(cfg):
    res = runner.invoke(app, ["rec", "status"])
    assert res.exit_code == 0
    assert "録音サービスは停止中です" in res.output


def test_rec_stop_pause_resume_without_service(cfg):
    for cmd in ("stop", "pause", "resume"):
        res = runner.invoke(app, ["rec", cmd])
        assert res.exit_code == 1
        assert "録音サービスは停止中です" in res.output


def test_rec_status_with_running_service(cfg):
    svc = RecorderService(
        cfg,
        mode="auto",
        backend=FakeBackend([], after="zero", pace=0.002),
        sleep_guard=contextlib.nullcontext,
        install_signals=False,
    )
    th = threading.Thread(target=svc.run, daemon=True)
    th.start()
    try:
        assert svc.ready.wait(10)
        time.sleep(0.1)
        res = runner.invoke(app, ["rec", "status"])
        assert res.exit_code == 0
        assert "状態: TX の信号待ち" in res.output
        assert "デバイス: Wireless Mic Rx（判定: digital_zero）" in res.output
        assert "入力レベル: 無音" in res.output
    finally:
        svc.request_shutdown()
        th.join(10)


def test_format_status_recording():
    lines = format_status(
        {
            "state": "recording",
            "kind": "auto",
            "mode": "auto",
            "device": "Wireless Mic Rx",
            "trigger": "digital_zero",
            "recording_id": "20261127-120000-abcd",
            "started_at": "2026-11-27T12:00:00+09:00",
            "elapsed_s": 3725.4,
            "level_dbfs": -35.25,
            "message": "録音中",
        }
    )
    text = "\n".join(lines)
    assert "状態: 録音中（自動）" in text and "経過: 01:02:05" in text and "-35.2 dBFS" in text


def test_auto_on_off_status(cfg, fake_launchd):
    res = runner.invoke(app, ["rec", "auto", "on"])
    assert res.exit_code == 0, res.output
    assert load_config().input.auto_record.enabled is True
    assert fake_launchd == ["install"]
    res = runner.invoke(app, ["rec", "auto", "status"])
    assert res.exit_code == 0
    assert "設定: ON" in res.output
    assert "launchd エージェント: 登録済み・読み込み済み・PID 4321" in res.output
    assert "録音サービス: 録音サービスは停止中です" in res.output
    res = runner.invoke(app, ["rec", "auto", "off"])
    assert res.exit_code == 0
    assert load_config().input.auto_record.enabled is False
    assert fake_launchd == ["install", "uninstall"]
    assert "自動録音" in load_config().source_path.read_text()  # comments of the YAML file are kept


def test_auto_status_when_launchd_not_implemented(cfg, monkeypatch):
    def nope():
        raise NotImplementedError

    monkeypatch.setattr("voicevault.launchd.agent_status", nope)
    res = runner.invoke(app, ["rec", "auto", "status"])
    assert res.exit_code == 0
    assert "launchd エージェント: 不明（未実装）" in res.output


def test_auto_on_reports_launchd_failure(cfg, monkeypatch):
    def nope(_cfg):
        raise NotImplementedError

    monkeypatch.setattr("voicevault.launchd.install_watch_agent", nope)
    res = runner.invoke(app, ["rec", "auto", "on"])
    assert res.exit_code == 1
    assert "未実装" in res.output


def test_set_auto_off_shuts_down_auto_service(cfg, fake_launchd):
    svc = RecorderService(
        cfg,
        mode="auto",
        backend=FakeBackend([], after="zero", pace=0.002),
        sleep_guard=contextlib.nullcontext,
        install_signals=False,
    )
    th = threading.Thread(target=svc.run, daemon=True)
    th.start()
    assert svc.ready.wait(10)
    client.set_auto(cfg, False)
    th.join(10)
    assert not th.is_alive()
    assert cfg.input.auto_record.enabled is False
    assert fake_launchd == ["uninstall"]
