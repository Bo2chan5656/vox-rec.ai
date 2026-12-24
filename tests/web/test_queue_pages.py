"""Processing status in the pages: header indicator, home card, session page (design §20)."""

from __future__ import annotations

import re

import pytest

from voicevault import launchd, system
from voicevault.jobs import control, overview, queue
from voicevault.models import Step


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch):
    state = {"ac": True}
    monkeypatch.setenv(launchd.ENV_LAUNCH_AGENTS_DIR, str(tmp_path / "LaunchAgents"))
    monkeypatch.setattr(system, "on_ac_power", lambda: state["ac"])
    monkeypatch.setattr(overview, "condition_cache", overview.ConditionCache(ttl=0))
    return state


def _advance(repo, sid, until=None):
    while (item := queue.next_pending(repo, session_id=sid)) is not None and item[1].step is not until:
        queue.mark_running(repo, item[1].id)
        queue.mark_done(repo, item[1].id)


def _queue_line(html: str) -> tuple[str, str]:
    """(opening tag, text) of the session page's status line."""
    m = re.search(r'(<p id="session-queue"[^>]*>)(.*?)</p>', html, re.S)
    assert m
    return m.group(1), " ".join(re.sub(r"<[^>]+>", " ", m.group(2)).split())


def test_indicator_is_on_every_page(client, populated):
    s = populated()
    for url in ("/", "/templates", "/colab", f"/sessions/{s.id}", "/nope"):
        html = client.get(url).text
        assert html.count('id="activity"') == 1 and 'href="/#queue-card"' in html, url


def test_home_card_comes_first(client):
    html = client.get("/").text
    assert html.count('id="queue-card"') == 1
    assert html.index('id="queue-card"') < html.index('id="upload-form"')
    assert "今すぐ処理する" in html and "条件を待たずに今すぐ処理する" in html
    assert 'href="/?status=failed"' in html
    assert not re.search(r"<[^>]+\sstyle=", html)  # the CSP refuses inline styles


def test_session_page_without_work(client, populated, repo):
    s = populated()
    tag, text = _queue_line(client.get(f"/sessions/{s.id}").text)
    assert "hidden" in tag
    queue.enqueue_session(repo, s.id)
    _advance(repo, s.id)
    html = client.get(f"/sessions/{s.id}").text
    assert "hidden" in _queue_line(html)[0]
    assert '<span id="session-status" class="badge st-done">完了</span>' in html
    assert html.count("所要 0:00") == 6


def test_session_page_waiting_for_power(client, populated, repo, env):
    env["ac"] = False
    s = populated()
    queue.enqueue_session(repo, s.id)
    _advance(repo, s.id)
    repo.conn.execute("UPDATE jobs SET queued_at = '2020-01-01T10:00:00+09:00'")
    queue.enqueue_session(repo, s.id, from_step=Step.summarize)
    html = client.get(f"/sessions/{s.id}").text
    tag, text = _queue_line(html)
    assert "hidden" not in tag and 'data-state="waiting"' in tag
    assert text.startswith("再処理（要約から）・待ち 1 番目：電源につながっていません")
    assert '<span id="session-status" class="badge st-waiting">待機中</span>' in html
    assert 'data-queue-kind="rerun"' in html


def test_session_page_running(client, populated, repo, monkeypatch):
    s = populated()
    queue.enqueue_session(repo, s.id)
    _advance(repo, s.id, Step.transcribe)
    job = queue.next_pending(repo)[1]
    queue.mark_running(repo, job.id)
    monkeypatch.setattr(control, "live_runner", lambda paths: {"pid": 4242, "job_id": job.id})
    html = client.get(f"/sessions/{s.id}").text
    tag, text = _queue_line(html)
    assert 'data-state="running"' in tag and re.match(r"処理中 2/6：文字起こし 経過 0:0\d", text)
    assert 'class="badge st-transcribing">文字起こし中<' in html
    assert re.search(r'class="job-time muted small">経過 0:0\d<', html)


def test_session_page_interrupted_step_is_not_shown_as_running(client, populated, repo):
    s = populated()
    queue.enqueue_session(repo, s.id)
    queue.mark_running(repo, queue.next_pending(repo)[1].id)
    html = client.get(f"/sessions/{s.id}").text
    assert "前回の処理が途中で終わりました" in _queue_line(html)[1]
    assert 'class="badge js-interrupted">中断<' in html and "js-running" not in html
    assert 'class="badge st-waiting">待機中<' in html and "経過 " not in html


def test_scripts_agree_on_the_events(client):
    activity, card, session = (client.get(f"/static/{n}.js").text for n in ("activity", "queue", "session"))
    assert '"/api/queue"' in activity and '"/api/queue/run"' in card
    for name in ("vv:queue", "vv:queue-error", "vv:queue-refresh"):
        assert f'"{name}"' in activity
    assert "状態を取得できません" in activity and '"vv:queue-refresh"' in card and '"vv:queue-refresh"' in session
    assert "innerHTML" not in activity and "innerHTML" not in card
    assert ".st-waiting" in client.get("/static/queue.css").text


def test_scripts_only_use_elements_that_exist(client, populated):
    home = client.get("/").text
    ids = set(re.findall(r'\$\("#([\w-]+)"\)', client.get("/static/queue.js").text))
    ids |= set(re.findall(r'\$\("#([\w-]+)"\)', client.get("/static/activity.js").text))
    assert ids and [i for i in ids if f'id="{i}"' not in home] == []
    page = client.get(f"/sessions/{populated().id}").text
    for i in ("session-queue", "session-queue-line", "session-queue-time", "session-status"):
        assert f'id="{i}"' in page
