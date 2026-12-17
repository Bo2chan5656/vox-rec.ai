"""``voicevault colab usage`` (design §15), with a stub ColabCLI."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest
from typer.testing import CliRunner

from voicevault.cli import app
from voicevault.cli import colab as colab_cli
from voicevault.colab.errors import ColabAuthRequired
from voicevault.db import Repository
from voicevault.ids import to_iso

runner = CliRunner()


class StubCli:
    def __init__(self) -> None:
        self.bin: str | None = "/fake/colab"
        self.error: Exception | None = None
        self.timeouts: list[float | None] = []

    def binary(self):
        return self.bin

    def usage(self, *, timeout=None):
        self.timeouts.append(timeout)
        if self.error:
            raise self.error
        return {"balance": 250.0, "rate": 0.0, "active": 0}


@pytest.fixture
def stub(monkeypatch: pytest.MonkeyPatch) -> StubCli:
    s = StubCli()
    monkeypatch.setattr(colab_cli, "ColabCLI", lambda cfg, paths: s)
    return s


def test_usage_empty(cfg, stub: StubCli, repo: Repository) -> None:
    res = runner.invoke(app, ["colab", "usage"])
    assert res.exit_code == 0, res.output
    assert "残高: 250.00 CU" in res.output and "借りた VM はありません" in res.output
    assert stub.timeouts == [30.0]
    assert [b["source"] for b in repo.list_colab_balance()] == ["cli"]


def test_usage_history_table(cfg, stub: StubCli, repo: Repository, paths, make_session) -> None:
    s = make_session(repo, paths, seconds=1.0, title="週次の会議")
    now = datetime.now().astimezone()
    repo.add_colab_vm("voicevault-aaaa0001", "L4", to_iso(now - timedelta(hours=2)))
    repo.update_colab_vm("voicevault-aaaa0001", closed_at=to_iso(now - timedelta(hours=1)), status="closed", rate=2.0)
    repo.add_colab_call(
        vm_name="voicevault-aaaa0001", session_id=s.id, func="asr", started_at=to_iso(now), seconds=60, ok=True
    )
    res = runner.invoke(app, ["colab", "usage", "--days", "7"])
    assert res.exit_code == 0, res.output
    assert "VM の履歴（過去 7 日）" in res.output
    assert "2.00" in res.output and "実測" in res.output and "週次の会議" in res.output
    assert "残りの目安: L4 約 125 時間" in res.output


def test_usage_login_required_shows_last_record(cfg, stub: StubCli, repo: Repository) -> None:
    repo.add_colab_balance(balance=99.0, rate=0.0, active=0, source="ui")
    stub.error = ColabAuthRequired("login")
    res = runner.invoke(app, ["colab", "usage"])
    assert res.exit_code == 0, res.output
    assert "残高: 99.00 CU" in res.output and "ログインしていない" in res.output


def test_usage_cli_missing(cfg, stub: StubCli) -> None:
    stub.bin = None
    res = runner.invoke(app, ["colab", "usage"])
    assert res.exit_code == 0 and "残高: 不明" in res.output and "見つからない" in res.output
    assert stub.timeouts == []
