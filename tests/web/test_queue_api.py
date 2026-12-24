"""``/api/queue``, ``/api/queue/run`` and the queue fields of the session endpoints (design §20)."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from voicevault import launchd, system
from voicevault.jobs import control, overview, queue
from voicevault.models import InputType, Step
from voicevault.web.render import display_status


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    """No real LaunchAgents, power on AC (``env["ac"] = False`` for battery), no cached condition."""
    state = {"ac": True, "agents": tmp_path / "LaunchAgents"}
    monkeypatch.setenv(launchd.ENV_LAUNCH_AGENTS_DIR, str(state["agents"]))
    monkeypatch.setattr(system, "on_ac_power", lambda: state["ac"])
    monkeypatch.setattr(overview, "condition_cache", overview.ConditionCache(ttl=0))
    return state


@pytest.fixture
def spawned(monkeypatch):
    calls = []
    record = lambda path=None, *, force=False: calls.append(force)  # noqa: E731
    monkeypatch.setattr("voicevault.web.queue_api.spawn_background_runner", record)
    monkeypatch.setattr("voicevault.web.api.spawn_background_runner", record)
    return calls


@pytest.fixture
def add(repo):
    def _add(title="会議", started_at="2026-12-24T10:00:00+09:00", *, until: Step | None = None, enqueue=True):
        s = repo.create_session(started_at=started_at, input_type=InputType.import_, title=title)
        if enqueue:
            queue.enqueue_session(repo, s.id)
            advance(repo, s.id, until or Step.preprocess)
        return s

    return _add


def advance(repo, sid, until=None):
    while (item := queue.next_pending(repo, session_id=sid)) is not None and item[1].step is not until:
        queue.mark_running(repo, item[1].id)
        queue.mark_done(repo, item[1].id)


def go_live(monkeypatch, **fields):
    monkeypatch.setattr(control, "live_runner", lambda paths: {"pid": 4242, **fields})


def age(repo, seconds=60):
    """Queued a while ago: no runner is on its way, and a new run differs (queued_at has whole seconds)."""
    at = (datetime.now().astimezone() - timedelta(seconds=seconds)).isoformat(timespec="seconds")
    repo.conn.execute("UPDATE jobs SET queued_at = ?", (at,))


def test_idle(client):
    assert client.get("/api/queue").json() == {
        "runner_active": False,
        "running": None,
        "waiting": [],
        "question": None,
        "questions_waiting": 0,
        "failed": 0,
        "stopped": 0,
        "can_start": False,
        "blocked_by_condition": False,
        "agent_installed": False,
        "summary_label": "処理なし",
        "hint": None,
    }


def test_running_and_waiting(client, repo, add, monkeypatch):
    a = add("再要約する会議", "2026-12-24T09:00:00+09:00")
    advance(repo, a.id)
    age(repo)
    queue.enqueue_session(repo, a.id, from_step=Step.summarize)
    b = add("次の会議", until=Step.transcribe)
    job = queue.next_pending(repo, session_id=a.id)[1]
    queue.mark_running(repo, job.id)
    start = (datetime.now().astimezone() - timedelta(seconds=75)).isoformat(timespec="seconds")
    repo.conn.execute("UPDATE jobs SET started_at = ?, progress = 0.4 WHERE id = ?", (start, job.id))
    go_live(monkeypatch, session_id=a.id, job_id=job.id)

    d = client.get("/api/queue").json()
    r = d["running"]
    assert r["url"] == f"/sessions/{a.id}" and r["title"] == "再要約する会議"
    assert r["kind_label"] == "再処理（要約から）" and r["step_label"] == "要約" and r["location_label"] == "Mac"
    assert r["status_line"] == "再処理中（要約から）1/2：要約"
    assert 75 <= r["elapsed_s"] <= 78 and r["progress"] == 0.4 and r["position"] is None
    (w,) = d["waiting"]
    assert w["session_id"] == b.id and w["kind_label"] == "新規" and w["elapsed_s"] is None
    assert w["status_line"] == "待ち 1 番目：前の処理が終わるのを待っています"
    assert d["summary_label"] == "処理中 1・待ち 1" and d["hint"] is None and d["can_start"] is False


def test_reason_labels(client, repo, add, env):
    env["ac"] = False
    power = add(started_at="2026-12-24T01:00:00+09:00", until=Step.transcribe)
    retry = add(started_at="2026-12-24T02:00:00+09:00")
    job = queue.next_pending(repo, session_id=retry.id)[1]
    queue.mark_running(repo, job.id)
    queue.mark_failed(repo, job.id, "RuntimeError: x")
    colab = add(started_at="2026-12-24T03:00:00+09:00", until=Step.summarize)
    job = queue.next_pending(repo, session_id=colab.id)[1]
    queue.mark_running(repo, job.id)
    queue.mark_waiting_colab(repo, job.id, "Colab を使えないため待機中：x")
    stale = add(started_at="2026-12-24T04:00:00+09:00")
    queue.mark_running(repo, queue.next_pending(repo, session_id=stale.id)[1].id)
    refresh = add(started_at="2026-12-24T05:00:00+09:00")
    advance(repo, refresh.id)
    age(repo)
    queue.enqueue_session(repo, refresh.id, only=[Step.export])
    d = client.get("/api/queue").json()
    assert [i["session_id"] for i in d["waiting"]] == [s.id for s in (power, retry, colab, stale, refresh)]
    assert [i["reason_label"] for i in d["waiting"]] == [
        "電源につながっていません",
        "前回失敗（1/3 回）。次の実行で再試行",
        "Colab を使えないため待機",
        "前回の処理が途中で終わりました",
        "まだ始まっていません",
    ]
    assert d["waiting"][-1]["status_line"] == "書き出しの更新・待ち 5 番目：まだ始まっていません"
    assert d["waiting"][1]["detail"] == "RuntimeError: x"
    assert d["failed"] == 1 and d["summary_label"] == "待ち 5" and d["blocked_by_condition"] is True


def test_hint_depends_on_what_really_restarts_the_work(client, repo, add, env, cfg):
    hint = lambda: client.get("/api/queue").json()["hint"]  # noqa: E731
    s = add()
    assert hint() is None  # just queued: a runner is on its way
    age(repo)
    assert hint() == "待っている処理は自動では始まりません。「今すぐ処理する」を押してください。"
    advance(repo, s.id, Step.transcribe)
    env["ac"] = False
    assert "電源につないだだけでは始まりません" in hint() and "条件を待たずに今すぐ処理する" in hint()

    env["agents"].mkdir()
    launchd.plist_path(launchd.RUNONCE_LABEL).write_text("x")
    assert hint() == "電源につなぐと、15 分以内に自動で処理を始めます。"
    env["ac"] = True
    assert hint() is None  # the agent picks it up


def test_question_is_counted(client, repo, add, monkeypatch):
    s = add(enqueue=False)
    q = repo.add_question(s.id, "秘密の質問", "local")
    d = client.get("/api/queue").json()
    assert d["summary_label"] == "待ち 1" and d["questions_waiting"] == 1 and d["can_start"] is True
    repo.claim_question(q.id)
    go_live(monkeypatch, step="qa", session_id=s.id)
    r = client.get("/api/queue")
    assert r.json()["summary_label"] == "処理中 1"
    assert r.json()["question"] == {"session_id": s.id, "title": "会議", "url": f"/sessions/{s.id}#qa-card"}
    assert "秘密の質問" not in r.text


# --- POST /api/queue/run ------------------------------------------------------------------------------


def test_run_starts_one_runner(client, add, env, spawned):
    r = client.post("/api/queue/run")
    assert r.status_code == 409 and r.json()["detail"] == "待っている処理はありません。"
    assert spawned == []
    add(until=Step.transcribe)
    assert client.post("/api/queue/run", json={}).json() == {"started": True, "message": "処理を始めます。"}
    env["ac"] = False
    assert "待ったまま" in client.post("/api/queue/run").json()["message"]
    r = client.post("/api/queue/run", json={"force": True})
    assert r.json() == {"started": True, "message": "処理を始めます。"}
    assert spawned == [False, False, True]


def test_run_for_a_pending_question(client, repo, add, spawned):
    repo.add_question(add(enqueue=False).id, "q", "local")
    assert client.post("/api/queue/run").json()["started"] is True and spawned == [False]


def test_run_with_a_live_runner(client, add, spawned, monkeypatch):
    add()
    go_live(monkeypatch)
    for body in ({}, {"force": True}):
        r = client.post("/api/queue/run", json=body)
        assert r.status_code == 200 and r.json()["started"] is False and r.json()["message"]
    assert spawned == []


def test_run_checks(client, raw_client, add, spawned):
    add()
    assert raw_client.post("/api/queue/run").status_code == 403
    assert client.post("/api/queue/run", headers={"Origin": "https://evil.example"}).status_code == 403
    assert client.post("/api/queue/run", json={"force": True, "x": 1}).status_code == 422
    assert client.get("/api/queue/run").status_code == 405
    assert spawned == []


def test_reading_never_starts_a_runner(client, add, spawned):
    s = add()
    for url in ("/api/queue", "/", f"/sessions/{s.id}", f"/api/sessions/{s.id}/jobs"):
        assert client.get(url).status_code == 200
    assert spawned == []


# --- session endpoints ----------------------------------------------------------------------------------


def test_jobs_and_stop_carry_the_queue_state(client, repo, add, spawned):
    add(started_at="2026-12-24T08:00:00+09:00")
    s = add(until=Step.diarize)
    d = client.get(f"/api/sessions/{s.id}/jobs").json()
    assert d["status"] == "transcribing" and d["status_label"] == "文字起こし中"  # as stored
    assert d["display_status"] == "waiting" and d["display_label"] == "待機中"
    assert d["queue"]["position"] == 2 and d["queue"]["step"] == "diarize"
    done, pending = d["jobs"][0], d["jobs"][2]
    assert done["elapsed_s"] == 0 and done["rerun"] is False and pending["elapsed_s"] is None

    d = client.post(f"/api/sessions/{s.id}/stop").json()
    assert d["cancelled_jobs"] == 4 and d["queue"] is None
    assert d["display_status"] == "stopped" and d["display_label"] == "停止"

    age(repo)
    client.post(f"/api/sessions/{s.id}/reprocess", json={"from_step": "summarize"})
    item = client.get(f"/api/sessions/{s.id}/jobs").json()["queue"]
    assert item["status_line"].startswith("再処理（話者分離から）・待ち 2 番目")  # the stopped steps run again too


def test_display_status_of_a_retry(repo, cfg, paths, add):
    s = add()
    job = queue.next_pending(repo)[1]
    queue.mark_running(repo, job.id)
    queue.mark_failed(repo, job.id, "x")
    item = overview.queue_overview(cfg, repo, paths).items()[s.id]
    assert display_status(repo.get_session(s.id), item) == ("waiting", "再試行待ち")
    assert display_status(repo.get_session(s.id), None) == ("failed", "失敗")
