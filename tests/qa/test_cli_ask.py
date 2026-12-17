"""``voicevault ask`` (design §17): registers, starts the runner, waits for the answer."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from voicevault.cli import app
from voicevault.config import load_config
from voicevault.jobs import runner
from voicevault.models import QaState
from voicevault.qa import service as qa_service
from voicevault.summarize.llm import ChatInfo, LLMError

cli = CliRunner()


@pytest.fixture
def run_inline(monkeypatch):
    """The background runner, run in this process instead of spawned (fake LLM from the cfg fixture)."""
    calls: list = []

    def spawn(config_path=None):  # noqa: ANN001, ANN202
        calls.append(config_path)
        runner.run_pending(load_config(), ignore_conditions=True)

    monkeypatch.setattr("voicevault.cli.qa.spawn_background_runner", spawn)
    return calls


def test_ask_prints_the_answer(cfg, repo, recording, run_inline):
    s = recording()
    res = cli.invoke(app, ["ask", s.id, "予算はいくら？", "--location", "local"])
    assert res.exit_code == 0, res.output
    assert "質問を登録しました（Mac で回答します）" in res.output
    assert "[00:00:01]" in res.output and "（fake LLM）" in res.output  # the fake model's answer
    assert len(run_inline) == 1
    (m,) = repo.list_questions(s.id)
    assert m.state is QaState.done and m.location == "local"


def test_ask_failed_exits_1(cfg, repo, recording, run_inline, monkeypatch):
    class Broken:
        last_result: ChatInfo | None = None

        def chat(self, messages, **kw):  # noqa: ANN001, ANN201
            raise LLMError("Ollama に接続できません（テスト）。")

    monkeypatch.setattr(qa_service, "local_client", lambda cfg: (Broken(), "m"))
    s = recording()
    res = cli.invoke(app, ["ask", s.id, "予算は？"])
    assert res.exit_code == 1
    assert "Ollama に接続できません（テスト）。" in res.output
    assert repo.list_questions(s.id)[0].state is QaState.failed


def test_ask_validation_errors(cfg, repo, recording, run_inline):
    res = cli.invoke(app, ["ask", "20990101-000000-abcd", "？"])
    assert res.exit_code == 1 and "セッションが見つかりません" in res.output
    s = recording(transcript=False, summary=False)
    res = cli.invoke(app, ["ask", s.id, "？"])
    assert res.exit_code == 1 and "まだ文字起こしがありません" in res.output
    res = cli.invoke(app, ["ask", s.id, "？", "--location", "gpu"])
    assert res.exit_code == 2  # rejected by the option's choices
    assert run_inline == []
