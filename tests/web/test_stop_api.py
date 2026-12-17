"""Web UI: stopping processing (design §14)."""

from __future__ import annotations

import re

import pytest

from voicevault.jobs import control
from voicevault.jobs.queue import enqueue_session, mark_running
from voicevault.models import JobState, SessionStatus


@pytest.fixture
def spawned(monkeypatch):
    calls = []
    monkeypatch.setattr("voicevault.web.api.spawn_background_runner", lambda *a, **k: calls.append(a))
    return calls


def _stop_button(html: str) -> str:
    m = re.search(r'<button[^>]*id="stop-btn"[^>]*>', html)
    assert m, "stop button missing"
    return m.group(0)


def test_stop_endpoint_cancels_and_returns_result(client, populated, repo):
    s = populated()
    enqueue_session(repo, s.id)
    mark_running(repo, repo.list_jobs(s.id)[0].id)  # left by a killed runner: no live runner
    r = client.post(f"/api/sessions/{s.id}/stop")
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["stopped_runner"] is False and d["cancelled_jobs"] == 6 and d["colab_stopped"] == []
    assert "ジョブ 6 件を停止しました" in d["message"]
    assert d["status"] == "stopped" and d["status_label"] == "停止"
    assert d["active"] is False and d["stoppable"] is False
    assert {j["state"] for j in d["jobs"]} == {"cancelled"}
    assert {j["state_label"] for j in d["jobs"]} == {"停止"}
    assert repo.get_session(s.id).status is SessionStatus.stopped

    d = client.post(f"/api/sessions/{s.id}/stop").json()
    assert d["cancelled_jobs"] == 0 and d["message"] == "この録音には停止する処理はありません。"


def test_stop_endpoint_runs_request_stop_for_the_session(client, populated, monkeypatch):
    s = populated()
    seen = []

    def fake(cfg, *, session_id=None, timeout=15.0):
        seen.append(session_id)
        return control.StopResult(stopped_runner=True, cancelled_jobs=1, message="処理を停止しました。")

    monkeypatch.setattr(control, "request_stop", fake)
    d = client.post(f"/api/sessions/{s.id}/stop").json()
    assert seen == [s.id]
    assert d["stopped_runner"] is True and d["message"] == "処理を停止しました。"


def test_stop_endpoint_checks(client, raw_client, populated):
    s = populated()
    assert raw_client.post(f"/api/sessions/{s.id}/stop").status_code == 403  # no X-VoiceVault header
    r = client.post(f"/api/sessions/{s.id}/stop", headers={"Origin": "https://evil.example"})
    assert r.status_code == 403
    assert client.post("/api/sessions/20990101-000000-abcd/stop").status_code == 404
    assert client.get(f"/api/sessions/{s.id}/stop").status_code == 405


def test_reprocess_after_stop(client, populated, repo, spawned):
    s = populated()
    enqueue_session(repo, s.id)
    mark_running(repo, repo.list_jobs(s.id)[0].id)
    assert client.post(f"/api/sessions/{s.id}/reprocess", json={"from_step": "preprocess"}).status_code == 409
    client.post(f"/api/sessions/{s.id}/stop")
    r = client.post(f"/api/sessions/{s.id}/reprocess", json={"from_step": "preprocess"})
    assert r.status_code == 200, r.text
    assert all(j.state is JobState.pending for j in repo.list_jobs(s.id))
    assert repo.get_session(s.id).status is SessionStatus.imported
    assert len(spawned) == 1


def test_jobs_polling_has_stoppable(client, populated, repo):
    s = populated()
    assert client.get(f"/api/sessions/{s.id}/jobs").json()["stoppable"] is False
    enqueue_session(repo, s.id)
    d = client.get(f"/api/sessions/{s.id}/jobs").json()
    assert d["stoppable"] is True and d["active"] is True
    repo.conn.execute("UPDATE jobs SET state = 'waiting_colab' WHERE session_id = ? AND step = 'preprocess'", (s.id,))
    repo.conn.execute("UPDATE jobs SET state = 'done' WHERE session_id = ? AND step != 'preprocess'", (s.id,))
    d = client.get(f"/api/sessions/{s.id}/jobs").json()
    assert d["stoppable"] is True  # waiting for Colab can be stopped too


def test_page_stop_button_visibility_and_labels(client, populated, repo):
    s = populated()
    html = client.get(f"/sessions/{s.id}").text
    assert "hidden" in _stop_button(html)  # nothing to stop
    assert 'class="btn btn-danger"' in _stop_button(html)

    enqueue_session(repo, s.id)
    html = client.get(f"/sessions/{s.id}").text
    assert "hidden" not in _stop_button(html)
    assert ">停止</button>" in html

    client.post(f"/api/sessions/{s.id}/stop")
    html = client.get(f"/sessions/{s.id}").text
    assert "hidden" in _stop_button(html)
    assert 'class="badge st-stopped"' in html and 'class="badge js-cancelled"' in html
    assert "停止しました（再処理でやり直せます）" in html

    index = client.get("/").text
    assert 'class="badge st-stopped">停止<' in index


def test_static_assets_know_the_stop_state(client):
    css = client.get("/static/style.css").text
    assert ".st-stopped" in css and ".js-cancelled" in css
    js = client.get("/static/session.js").text
    assert "/stop" in js and "処理を停止しますか？途中の結果は破棄され、再処理でやり直せます。" in js
