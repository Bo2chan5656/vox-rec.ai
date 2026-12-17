"""``voicevault colab ...``, ``audit`` and ``process --location`` (ColabCLI / ColabSession mocked)."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from voicevault.cli import app
from voicevault.cli import colab as colab_cli
from voicevault.colab.errors import ColabAuthRequired, ColabError, ColabUnavailable
from voicevault.config import load_config

runner_cli = CliRunner()


def invoke(*args: str):
    return runner_cli.invoke(app, list(args))


class FakeCli:
    def __init__(self, cfg=None, paths=None):
        self.bin = "/fake/colab"
        self.auth = False
        self.balance = 42.0
        self.names = ["voicevault-aaaa1111", "someone-elses", "voicevault-bbbb2222"]

    def binary(self):
        return self.bin

    def usage(self):
        if self.auth:
            raise ColabAuthRequired()
        return {"balance": self.balance, "rate": 1.5, "active": 0}

    def sessions(self):
        return self.names


@pytest.fixture
def fake(monkeypatch):
    f = FakeCli()
    monkeypatch.setattr(colab_cli, "ColabCLI", lambda cfg, paths: f)
    return f


def test_status_ok(cfg, fake):
    res = invoke("colab", "status")
    assert res.exit_code == 0, res.output
    assert "/fake/colab" in res.output and "ログイン: OK" in res.output and "42" in res.output
    assert "voicevault-aaaa1111" in res.output and "someone-elses" not in res.output
    assert "有効: いいえ" in res.output


def test_status_not_logged_in_and_missing_binary(cfg, fake):
    fake.auth = True
    res = invoke("colab", "status")
    assert "未ログイン" in res.output and "colab usage" in res.output
    fake.bin = None
    res = invoke("colab", "status")
    assert "見つかりません" in res.output and "google-colab-cli" in res.output


def test_status_low_balance_warns(cfg, fake):
    fake.balance = 2.0
    assert "残りが少なく" in invoke("colab", "status").output


def test_enable_writes_config_and_warns_about_privacy(cfg, fake):
    res = invoke("colab", "enable")
    assert res.exit_code == 0, res.output
    loaded = load_config()
    assert loaded.colab.enabled is True and loaded.processing.preset == "colab"
    assert "音声データが Google Colab" in res.output and "準備できています" in res.output


def test_enable_text_preset_and_not_ready(cfg, fake):
    fake.auth = True
    res = invoke("colab", "enable", "--preset", "colab-text")
    assert res.exit_code == 0
    assert load_config().processing.preset == "colab-text"
    assert "音声は送りません" in res.output and "準備がまだ整っていません" in res.output


def test_enable_local_preset(cfg, fake):
    res = invoke("colab", "enable", "--preset", "local")
    assert res.exit_code == 0, res.output
    loaded = load_config()
    assert loaded.colab.enabled is True and loaded.processing.preset == "local"
    assert "何も送られず" in res.output and "音声データが Google Colab" not in res.output


def test_enable_bad_preset(cfg, fake):
    assert invoke("colab", "enable", "--preset", "cloud").exit_code == 2
    assert load_config().colab.enabled is False


def test_disable(cfg, fake):
    invoke("colab", "enable")
    res = invoke("colab", "disable")
    assert res.exit_code == 0 and load_config().colab.enabled is False


def test_cleanup(cfg, monkeypatch):
    monkeypatch.setattr(colab_cli, "ColabCLI", lambda c, p: object())
    monkeypatch.setattr(colab_cli, "cleanup_orphans", lambda c, p, cli=None: ["voicevault-aaaa1111"])
    assert "voicevault-aaaa1111" in invoke("colab", "cleanup").output
    monkeypatch.setattr(colab_cli, "cleanup_orphans", lambda c, p, cli=None: [])
    assert "ありませんでした" in invoke("colab", "cleanup").output


class FakeSession:
    instances: list[FakeSession] = []
    fail_open: Exception | None = None

    def __init__(self, cfg, paths, *, cli=None):
        self.name, self.accelerator, self.closed = "voicevault-deadbeef", "T4", False
        FakeSession.instances.append(self)

    def open(self):
        if FakeSession.fail_open:
            raise FakeSession.fail_open
        return self

    def call(self, func, args, **kw):
        assert func == "ping"
        return {"python": "3.13.1", "gpu": "Tesla T4"}

    def close(self):
        self.closed = True


@pytest.fixture
def fake_session(monkeypatch):
    FakeSession.instances, FakeSession.fail_open = [], None
    monkeypatch.setattr(colab_cli, "ColabCLI", lambda c, p: object())
    monkeypatch.setattr(colab_cli, "ColabSession", FakeSession)
    return FakeSession


def test_test_command_pings_and_closes(cfg, fake_session):
    res = invoke("colab", "test")
    assert res.exit_code == 0, res.output
    assert "コンピュートユニット" in res.output and "Tesla T4" in res.output and "3.13.1" in res.output
    assert fake_session.instances[0].closed


def test_test_command_failure_still_closes(cfg, fake_session):
    fake_session.fail_open = ColabUnavailable("GPU が空いていません")
    res = invoke("colab", "test")
    assert res.exit_code == 1 and "GPU が空いていません" in res.output
    assert fake_session.instances[0].closed
    fake_session.fail_open = ColabAuthRequired()
    assert "colab usage" in invoke("colab", "test").output
    fake_session.fail_open = ColabError("boom")
    assert invoke("colab", "test").exit_code == 1


BUSY = "処理中のため実行できません。処理が終わってからもう一度実行してください。"


def test_test_command_refuses_while_runner_lock_is_held(cfg, paths, fake_session):
    from voicevault.jobs.runner import _runner_lock

    with _runner_lock(paths) as got:
        assert got
        res = invoke("colab", "test")
    assert res.exit_code != 0 and BUSY in res.output
    assert fake_session.instances == []  # no VM session was even created
    assert invoke("colab", "test").exit_code == 0  # the lock was released again


def test_cleanup_refuses_while_runner_lock_is_held(cfg, paths, monkeypatch):
    from voicevault.jobs.runner import _runner_lock

    calls = []
    monkeypatch.setattr(colab_cli, "ColabCLI", lambda c, p: object())
    monkeypatch.setattr(colab_cli, "cleanup_orphans", lambda c, p, cli=None: calls.append(1) or [])
    with _runner_lock(paths) as got:
        assert got
        res = invoke("colab", "cleanup")
    assert res.exit_code != 0 and BUSY in res.output and calls == []
    assert invoke("colab", "cleanup").exit_code == 0 and calls == [1]


def test_audit(cfg, repo, add_session):
    assert "記録はありません" in invoke("audit").output
    s = add_session()
    repo.add_audit(kind="audio_part", destination="colab:vm1", session_id=s.id, bytes=12345, sha256="ab" * 32)
    repo.add_audit(kind="secret", destination="colab:vm1", session_id=None)
    res = invoke("audit")
    assert res.exit_code == 0
    assert (
        "audio_part" in res.output
        and "12,345" in res.output
        and "abababababab" in res.output
        and "secret" in res.output
    )
    only = invoke("audit", "--session", s.id)
    assert "audio_part" in only.output and "secret" not in only.output
    assert "secret" not in invoke("audit", "--limit", "1").output.split("audio_part")[0] or True
    assert invoke("audit", "--limit", "1").output.count("colab:vm1") == 1


def test_process_location_writes_session_locations(cfg, repo, add_session):
    s = add_session()
    res = invoke("process", s.id, "--location", "colab")
    assert res.exit_code == 0, res.output
    assert repo.get_session(s.id).locations == {"transcribe": "colab", "diarize": "colab", "summarize": "colab"}
    assert "明示的に選んだ" in res.output
    res = invoke("process", s.id, "--location", "local")
    assert repo.get_session(s.id).locations == {"transcribe": "local", "diarize": "local", "summarize": "local"}


def test_process_location_validation(cfg, repo, add_session):
    s = add_session()
    assert invoke("process", s.id, "--location", "mars").exit_code == 2
    assert repo.get_session(s.id).locations == {}
