from __future__ import annotations

import pytest
from typer.testing import CliRunner

from voicevault.cli import app
from voicevault.cli.ui import is_loopback_host
from voicevault.config import set_config_value

runner = CliRunner()


@pytest.fixture
def served(monkeypatch):
    """Replace uvicorn.run and the browser opener; records what would have happened."""
    calls = {"run": [], "browser": []}
    monkeypatch.setattr("uvicorn.run", lambda application, **kw: calls["run"].append((application, kw)))
    monkeypatch.setattr("voicevault.cli.ui._open_browser_later", lambda url, delay=1.0: calls["browser"].append(url))
    return calls


@pytest.mark.parametrize("host", ["0.0.0.0", "192.168.1.10", "::", "example.com", "100.64.0.1"])
def test_ui_refuses_non_loopback_host(cfg, served, host):
    set_config_value("ui.host", host)
    res = runner.invoke(app, ["ui", "--no-browser"])
    assert res.exit_code == 1
    assert "127.0.0.1" in res.output
    assert served["run"] == [] and served["browser"] == []


def test_ui_starts_on_loopback(cfg, served):
    res = runner.invoke(app, ["ui", "--no-browser", "--port", "9123"])
    assert res.exit_code == 0, res.output
    assert "http://127.0.0.1:9123/" in res.output
    ((application, kw),) = served["run"]
    assert kw["host"] == "127.0.0.1" and kw["port"] == 9123
    assert application.title == "VoiceVault"
    assert served["browser"] == []


def test_ui_default_port_and_browser(cfg, served):
    res = runner.invoke(app, ["ui"])
    assert res.exit_code == 0
    assert served["run"][0][1]["port"] == cfg.ui.port
    assert served["browser"] == [f"http://127.0.0.1:{cfg.ui.port}/"]


def test_ui_rejects_bad_port(cfg, served):
    assert runner.invoke(app, ["ui", "--no-browser", "--port", "70000"]).exit_code == 2
    assert served["run"] == []


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("127.0.0.1", True),
        ("127.0.0.5", True),
        ("localhost", True),
        ("::1", True),
        ("[::1]", True),
        ("0.0.0.0", False),
        ("", False),
    ],
)
def test_is_loopback_host(host, expected):
    assert is_loopback_host(host) is expected
