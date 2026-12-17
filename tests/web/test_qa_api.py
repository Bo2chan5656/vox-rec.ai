"""API and page context of the questions about a recording (design §17)."""

from __future__ import annotations

import pytest

from voicevault.jobs import control
from voicevault.models import QaState

MESSAGE_KEYS = {
    "id",
    "question",
    "answer",
    "state",
    "state_label",
    "location",
    "location_label",
    "model",
    "error",
    "context_mode",
    "created_at",
    "answered_at",
}


@pytest.fixture
def spawned(monkeypatch):
    calls: list = []
    monkeypatch.setattr("voicevault.web.qa_api.spawn_background_runner", lambda *a, **k: calls.append(a))
    return calls


def test_get_empty(client, populated):
    s = populated()
    r = client.get(f"/api/sessions/{s.id}/qa")
    assert r.status_code == 200
    assert r.json() == {
        "messages": [],
        "vm": {"open": False, "accelerator": None, "idle_until": None},
        "runner": {"running": False, "session_id": None, "step": None},
        "default_location": "local",
    }


def test_post_registers_and_spawns(client, populated, repo, spawned):
    s = populated()
    r = client.post(f"/api/sessions/{s.id}/qa", json={"question": " 予算は？ ", "location": "colab"})
    assert r.status_code == 200, r.text
    msg = r.json()["message"]
    assert set(msg) == MESSAGE_KEYS
    assert msg["question"] == "予算は？" and msg["state"] == "pending" and msg["state_label"] == "順番待ち"
    assert msg["location"] == "colab" and msg["location_label"] == "Colab"
    assert len(spawned) == 1
    listed = client.get(f"/api/sessions/{s.id}/qa").json()["messages"]
    assert [m["id"] for m in listed] == [msg["id"]]


def test_post_without_location_uses_the_default(client, populated, repo, spawned):
    s = populated()
    repo.update_session(s.id, locations={"summarize": "colab"})
    assert client.get(f"/api/sessions/{s.id}/qa").json()["default_location"] == "colab"
    r = client.post(f"/api/sessions/{s.id}/qa", json={"question": "？"})
    assert r.json()["message"]["location"] == "colab"


@pytest.mark.parametrize(
    ("body", "detail"),
    [
        ({"question": "  ", "location": "local"}, "質問を入力してください。"),
        ({"question": "あ" * 2001, "location": "local"}, "質問が長すぎます（2000 文字まで）。"),
        ({"question": "？", "location": "gpu"}, "処理場所は local（Mac）か colab（Colab）で指定してください。"),
    ],
)
def test_post_validation_is_400(client, populated, spawned, body, detail):
    s = populated()
    r = client.post(f"/api/sessions/{s.id}/qa", json=body)
    assert r.status_code == 400 and r.json()["detail"] == detail
    assert spawned == []


def test_post_without_transcript_is_400(client, repo, paths, make_session, spawned):
    s = make_session(repo, paths, seconds=2.0)
    r = client.post(f"/api/sessions/{s.id}/qa", json={"question": "？"})
    assert r.status_code == 400
    assert r.json()["detail"] == "まだ文字起こしがありません。処理が終わってから質問してください。"


def test_unknown_session_is_404(client, spawned):
    sid = "20990101-000000-abcd"
    assert client.get(f"/api/sessions/{sid}/qa").status_code == 404
    assert client.post(f"/api/sessions/{sid}/qa", json={"question": "？"}).status_code == 404
    assert client.delete(f"/api/sessions/{sid}/qa").status_code == 404


def test_delete_keeps_a_running_question(client, populated, repo, cfg):
    s = populated()
    a = repo.add_question(s.id, "一", "local")
    repo.add_question(s.id, "二", "local")
    repo.claim_question(a.id)
    r = client.delete(f"/api/sessions/{s.id}/qa")
    assert r.status_code == 200 and r.json() == {"deleted": 1}
    assert [m.id for m in repo.list_questions(s.id)] == [a.id]


def test_writes_need_the_header(raw_client, populated):
    s = populated()
    assert raw_client.post(f"/api/sessions/{s.id}/qa", json={"question": "？"}).status_code == 403
    assert raw_client.post("/api/qa/release").status_code == 403


def test_release_writes_the_request_file(client, paths):
    r = client.post("/api/qa/release")
    assert r.status_code == 200 and r.json() == {"ok": True}
    assert (paths.run / "qa_release").is_file()


def test_get_shows_the_vm_and_the_runner(client, populated, repo, monkeypatch):
    s = populated()
    m = repo.add_question(s.id, "？", "colab")
    repo.update_question(m.id, state=QaState.done, answer="答え", model="qwen3:14b", context_mode="excerpt")
    info = {
        "pid": 12345,
        "session_id": "20990101-000000-abcd",
        "step": "transcribe",
        "qa_vm": {"accelerator": "L4", "idle_until": "2026-12-05T12:10:00+09:00"},
    }
    monkeypatch.setattr(control, "live_runner", lambda paths: info)
    data = client.get(f"/api/sessions/{s.id}/qa").json()
    assert data["vm"] == {"open": True, "accelerator": "L4", "idle_until": "2026-12-05T12:10:00+09:00"}
    assert data["runner"] == {"running": True, "session_id": "20990101-000000-abcd", "step": "transcribe"}
    (msg,) = data["messages"]
    assert msg["answer"] == "答え" and msg["context_mode"] == "excerpt" and msg["state_label"] == "完了"


def test_session_page_context(client, populated, repo, cfg):
    s = populated()
    repo.add_question(s.id, "？", "local")
    cfg.qa.colab_idle_minutes = 10
    r = client.get(f"/sessions/{s.id}")
    assert r.status_code == 200
    ctx = r.context
    assert [m["question"] for m in ctx["qa_messages"]] == ["？"] and set(ctx["qa_messages"][0]) == MESSAGE_KEYS
    assert ctx["qa_default_location"] == "local" and ctx["qa_colab_idle_minutes"] == 10


def test_get_restarts_the_runner_for_a_waiting_question(client, populated, repo, spawned, monkeypatch):
    s = populated()
    repo.add_question(s.id, "予算は？", "local")
    times = iter([100.0, 105.0, 111.0])
    monkeypatch.setattr("voicevault.web.qa_api._monotonic", lambda: next(times))
    for _ in range(3):  # no runner is alive: one start, then throttled for 10 s, then another start
        assert client.get(f"/api/sessions/{s.id}/qa").status_code == 200
    assert len(spawned) == 2


def test_get_does_not_start_a_runner_without_waiting_questions(client, populated, repo, spawned):
    s = populated()
    q = repo.add_question(s.id, "予算は？", "local")
    repo.update_question(q.id, state=QaState.done, answer="100万円です。")
    client.get(f"/api/sessions/{s.id}/qa")
    assert spawned == []
