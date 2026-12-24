"""Questions about a recording: repository, migration, validation, answering (design §17)."""

from __future__ import annotations

import sqlite3

import pytest

from voicevault.colab.errors import ColabError
from voicevault.db import _SCHEMA_V1, _SCHEMA_V2, SCHEMA_VERSION, Repository
from voicevault.models import QaState
from voicevault.qa import service as qa
from voicevault.summarize import llm
from voicevault.summarize.llm import ChatInfo, FakeClient, LLMError


class ScriptedClient:
    """Replies (or raises) from a list; records the messages it got."""

    def __init__(self, *replies: object) -> None:
        self.replies = list(replies)
        self.calls: list[list[dict]] = []
        self.last_result: ChatInfo | None = None

    def chat(self, messages, *, temperature=None, options=None):  # noqa: ANN001, ANN201
        self.calls.append(messages)
        self.last_result = ChatInfo(stop_reason="stop")
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return reply


# --- repository / migration ------------------------------------------------------------------------


def test_migration_from_previous_version(tmp_path):
    db = tmp_path / "old.db"
    conn = sqlite3.connect(db, isolation_level=None)
    conn.executescript(f"BEGIN;\n{_SCHEMA_V1}\n{_SCHEMA_V2}\nPRAGMA user_version = 2;\nCOMMIT;")
    conn.execute(
        """INSERT INTO sessions (id, started_at, input_type, template, status, diarization_enabled, created_at,
             updated_at) VALUES ('20261205-100000-abcd', '2026-12-05T10:00:00+09:00', 'import', 'general',
             'done', 1, 'x', 'x')"""
    )
    conn.close()
    with Repository(db) as repo:
        assert repo.conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION >= 3
        m = repo.add_question("20261205-100000-abcd", "質問", "local")
        assert m.state is QaState.pending and repo.get_session("20261205-100000-abcd") is not None
        indexes = {r[0] for r in repo.conn.execute("SELECT name FROM sqlite_master WHERE type='index'")}
        assert {"idx_qa_session", "idx_qa_state"} <= indexes


def test_fresh_db_has_the_table(repo):
    cols = [r[1] for r in repo.conn.execute("PRAGMA table_info(qa_messages)")]
    assert cols == [
        "id",
        "session_id",
        "question",
        "answer",
        "state",
        "location",
        "model",
        "error",
        "context_mode",
        "created_at",
        "answered_at",
    ]


def test_repository_methods(repo, recording):
    a = recording()
    b = recording(started_at="2026-12-05T11:00:00+09:00")
    q1 = repo.add_question(a.id, "一つ目", "local")
    q2 = repo.add_question(b.id, "二つ目", "colab")
    q3 = repo.add_question(a.id, "三つ目", "local")
    assert q1.state is QaState.pending and q1.created_at and q1.answer is None
    assert [m.id for m in repo.list_questions(a.id)] == [q1.id, q3.id]
    assert repo.next_pending_question().id == q1.id

    assert repo.claim_question(q1.id) is True
    assert repo.claim_question(q1.id) is False  # no longer pending
    assert repo.next_pending_question().id == q2.id
    updated = repo.update_question(q2.id, state=QaState.done, answer="答え", model="m", context_mode="full")
    assert updated.state is QaState.done and updated.answer == "答え"
    with pytest.raises(ValueError):
        repo.update_question(q2.id, session_id="x")

    assert repo.delete_questions(a.id) == 1  # q3; the running q1 stays
    assert [m.id for m in repo.list_questions(a.id)] == [q1.id]
    assert repo.reset_running_questions() == 1
    assert repo.get_question(q1.id).state is QaState.pending
    repo.claim_question(q1.id)
    assert repo.cancel_running_questions(b.id) == 0
    assert repo.cancel_running_questions(a.id, error="中止") == 1
    assert repo.get_question(q1.id).state is QaState.cancelled

    repo.delete_session(a.id)  # cascades
    assert repo.list_questions(a.id) == [] and repo.get_question(q1.id) is None


# --- ask -------------------------------------------------------------------------------------------------


def test_ask_registers_a_pending_question(cfg, repo, recording):
    s = recording()
    m = qa.ask(cfg, repo, s.id, "  予算は？  ", None)
    assert m.question == "予算は？" and m.state is QaState.pending and m.location == "local"


@pytest.mark.parametrize(
    ("question", "location", "message"),
    [
        ("   ", "local", "質問を入力してください。"),
        ("あ" * 2001, "local", "質問が長すぎます（2000 文字まで）。"),
        ("ok", "cloud", "処理場所は local（Mac）か colab（Colab）で指定してください。"),
    ],
)
def test_ask_validation(cfg, repo, recording, question, location, message):
    s = recording()
    with pytest.raises(ValueError) as e:
        qa.ask(cfg, repo, s.id, question, location)
    assert str(e.value) == message
    assert repo.list_questions(s.id) == []


def test_ask_needs_a_transcript_or_summary(cfg, repo, recording):
    s = recording(transcript=False, summary=False)
    with pytest.raises(ValueError, match="まだ文字起こしがありません。処理が終わってから質問してください。"):
        qa.ask(cfg, repo, s.id, "？", "local")
    only_summary = recording(transcript=False, started_at="2026-12-05T12:00:00+09:00")
    assert qa.ask(cfg, repo, only_summary.id, "？", "local").state is QaState.pending


def test_ask_unknown_session(cfg, repo):
    with pytest.raises(LookupError):
        qa.ask(cfg, repo, "20990101-000000-abcd", "？", "local")


def test_default_location_follows_the_summary(cfg, repo, recording):
    s = recording()
    assert qa.default_location(cfg, s) == "local"
    s = repo.update_session(s.id, locations={"summarize": "colab"})
    assert qa.default_location(cfg, s) == "colab"
    assert qa.ask(cfg, repo, s.id, "？", None).location == "colab"


# --- answer_pending ---------------------------------------------------------------------------------------


def test_answer_pending_stores_the_answer(cfg, repo, recording):
    s = recording()
    m = qa.ask(cfg, repo, s.id, "予算は？", "local")
    client = FakeClient(cfg)
    done = qa.answer_pending(cfg, repo, m.id, client, location="local", model="qwen3:8b")
    assert done.state is QaState.done and done.answer and "[00:00:01]" in done.answer
    assert done.model == "qwen3:8b" and done.context_mode == "full" and done.answered_at and done.error is None
    user = client.calls[0][1]["content"]
    assert "予算は三千万円です" in user and "### 要点" in user and "タイトル: 定例" in user
    assert "田中" in user


def test_answer_pending_includes_earlier_turns(cfg, repo, recording):
    cfg.qa.history_turns = 1
    s = recording()
    for i in range(3):
        m = qa.ask(cfg, repo, s.id, f"質問{i}", "local")
        qa.answer_pending(cfg, repo, m.id, ScriptedClient(f"答え{i}"), location="local", model="m")
    m = qa.ask(cfg, repo, s.id, "最後の質問", "local")
    client = ScriptedClient("最後の答え")
    qa.answer_pending(cfg, repo, m.id, client, location="local", model="m")
    user = client.calls[0][1]["content"]
    assert "質問: 質問2\n回答: 答え2" in user and "質問1" not in user


@pytest.mark.parametrize(
    "error",
    [LLMError("Ollama に接続できません。"), ColabError("Colab の VM 上の Ollama に接続できませんでした。")],
)
def test_answer_pending_failure(cfg, repo, recording, error):
    s = recording()
    m = qa.ask(cfg, repo, s.id, "？", "local")
    failed = qa.answer_pending(cfg, repo, m.id, ScriptedClient(error), location="local", model="m")
    assert failed.state is QaState.failed and failed.error == str(error) and failed.answer is None


def test_answer_pending_unexpected_error_is_a_failure(cfg, repo, recording):
    s = recording()
    m = qa.ask(cfg, repo, s.id, "？", "local")
    failed = qa.answer_pending(cfg, repo, m.id, ScriptedClient(KeyError("x")), location="local", model="m")
    assert failed.state is QaState.failed and failed.error == "回答の作成中にエラーが起きました（KeyError）。"


def test_answer_pending_with_too_small_context(cfg, repo, recording):
    s = recording()
    m = qa.ask(cfg, repo, s.id, "？" * 1000, "local")
    failed = qa.answer_pending(cfg, repo, m.id, ScriptedClient("x"), location="local", model="m", num_ctx=2000)
    assert failed.state is QaState.failed and "num_ctx" in failed.error


def test_local_client_uses_qa_keep_alive(cfg, monkeypatch):
    seen = {}
    monkeypatch.setattr(llm, "make_client", lambda c, **kw: seen.setdefault("cfg", c) and "client")
    cfg.qa.keep_alive = "7m"
    cfg.llm.keep_alive = 0
    client, model = qa.local_client(cfg)
    assert seen["cfg"].llm.keep_alive == "7m" and cfg.llm.keep_alive == 0 and model == cfg.llm.model


# --- display / release ------------------------------------------------------------------------------------


def test_message_dict(cfg, repo, recording):
    s = recording()
    m = qa.ask(cfg, repo, s.id, "？", "colab")
    d = qa.message_dict(m)
    assert d == {
        "id": m.id,
        "question": "？",
        "answer": None,
        "state": "pending",
        "state_label": "順番待ち",
        "location": "colab",
        "location_label": "Colab",
        "model": None,
        "error": None,
        "context_mode": None,
        "created_at": m.created_at,
        "answered_at": None,
    }
    assert qa.message_dict(repo.update_question(m.id, state=QaState.cancelled))["state_label"] == "中止"


def test_vm_status_and_release(paths, monkeypatch):
    from voicevault.jobs import control

    assert qa.vm_status(paths) == {"open": False, "accelerator": None, "idle_until": None}
    info = {
        "pid": 1,
        "session_id": None,
        "step": None,
        "qa_vm": {"accelerator": "L4", "idle_until": "2026-12-05T10:10"},
    }
    monkeypatch.setattr(control, "live_runner", lambda p: info)
    assert qa.vm_status(paths) == {"open": True, "accelerator": "L4", "idle_until": "2026-12-05T10:10"}
    assert qa.runner_status(paths) == {"running": True, "session_id": None, "step": None}
    qa.request_release(paths)
    assert (paths.run / "qa_release").is_file()


def test_answer_pending_sends_the_summary_with_current_names(cfg, repo, recording, monkeypatch):
    s = recording(summary=False)
    repo.add_summary(
        s.id,
        template="general",
        model="fake",
        markdown="### 要点\n- 承認（話者2）",
        speaker_names={"SPEAKER_00": "田中", "SPEAKER_01": "話者2"},
    )
    repo.rename_speaker(s.id, "SPEAKER_01", "佐藤")
    seen: dict = {}
    real = qa.build_prompt

    def spy(*args, **kw):
        seen["summary"] = kw["summary"]
        return real(*args, **kw)

    monkeypatch.setattr(qa, "build_prompt", spy)
    m = qa.ask(cfg, repo, s.id, "誰が承認した？", "local")
    client = FakeClient(cfg)
    qa.answer_pending(cfg, repo, m.id, client, location="local", model="qwen3:8b")
    assert seen["summary"] == "### 要点\n- 承認（佐藤）"
    assert "承認（佐藤）" in client.calls[0][1]["content"]


def test_answer_pending_sends_merged_speakers_as_one(cfg, repo, recording):
    s = recording(summary=False)
    names = {"SPEAKER_00": "田中", "SPEAKER_01": "話者2"}
    repo.add_summary(s.id, template="general", model="fake", markdown="- 承認（話者2）", speaker_names=names)
    repo.merge_speakers(s.id, "SPEAKER_01", "SPEAKER_00")
    m = qa.ask(cfg, repo, s.id, "誰が承認した？", "local")
    client = FakeClient(cfg)
    qa.answer_pending(cfg, repo, m.id, client, location="local", model="qwen3:8b")
    sent = client.calls[0][1]["content"]
    assert "承認（田中）" in sent and "田中: 来月に承認します" in sent and "話者2" not in sent
