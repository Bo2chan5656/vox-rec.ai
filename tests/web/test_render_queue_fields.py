"""Fields the home page and the queue display need (design §19, §20), and the wiring of their assets."""

from __future__ import annotations

from voicevault.jobs import queue
from voicevault.web.render import job_dict, session_summary_dict


def test_session_and_job_dicts(repo, paths, make_session):
    s = make_session(repo, paths, seconds=1.0)
    assert session_summary_dict(s)["category_id"] is None
    c = repo.add_category("会議")
    assert session_summary_dict(repo.update_session(s.id, category_id=c.id))["category_id"] == c.id

    queue.enqueue_session(repo, s.id)
    first = repo.list_jobs(s.id)[0]
    d = job_dict(first)
    assert d["rerun"] is False and d["started_at"] is None and d["finished_at"] is None
    queue.mark_running(repo, first.id)
    queue.mark_done(repo, first.id)
    d = job_dict(repo.get_job(first.id))
    assert d["started_at"] and d["finished_at"]
    queue.enqueue_session(repo, s.id)
    assert job_dict(repo.get_job(first.id))["rerun"] is True


def test_assets_are_loaded(client):
    home, other = client.get("/").text, client.get("/templates").text
    for html in (home, other):
        assert "/static/queue.css" in html
        assert html.index("/static/common.js") < html.index("/static/activity.js")
    assert "/static/library.css" in home and "/static/library.css" not in other
    assert home.index("/static/activity.js") < home.index("/static/queue.js") < home.index("/static/index.js")
    for name in ("activity.js", "queue.js", "queue.css", "library.css"):
        assert client.get(f"/static/{name}").status_code == 200
