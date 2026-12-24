"""JSON API of the categories (design §19)."""

from __future__ import annotations

import pytest


def _add(client, name, **extra):
    r = client.post("/api/categories", json={"name": name, **extra})
    assert r.status_code == 200, r.text
    return r.json()["category"]


def test_create_list_update_delete(client, repo, paths, make_session):
    assert client.get("/api/categories").json() == {"categories": [], "uncategorized": 0}
    work = _add(client, "  仕事　 の　会議 ")
    home = _add(client, "私用", color=5)
    assert work["name"] == "仕事 の 会議" and work["position"] == 0 and work["count"] == 0
    assert home["color"] == 5 and home["position"] == 1
    s = make_session(repo, paths)
    make_session(repo, paths)
    repo.update_session(s.id, category_id=work["id"])
    d = client.get("/api/categories").json()
    assert d["uncategorized"] == 1
    assert [(c["name"], c["count"]) for c in d["categories"]] == [("仕事 の 会議", 1), ("私用", 0)]
    assert set(d["categories"][0]) == {"id", "name", "color", "position", "count"}

    r = client.patch(f"/api/categories/{work['id']}", json={"name": "仕事", "color": 7})
    assert r.json()["category"] == {**work, "name": "仕事", "color": 7, "count": 1}
    r = client.patch(f"/api/categories/{work['id']}", json={"color": 2})
    assert r.json()["category"]["name"] == "仕事" and r.json()["category"]["color"] == 2

    r = client.delete(f"/api/categories/{work['id']}")
    assert r.json() == {"deleted": True, "uncategorized": 1}
    assert repo.get_session(s.id).category_id is None  # the recording stays
    assert [c.name for c in repo.list_categories()] == ["私用"]


def test_name_and_color_errors_are_400_with_the_message(client):
    _add(client, "Work")
    for body, message in (
        ({"name": "   "}, "名前を入力してください"),
        ({"name": "あ" * 41}, "40 文字以内"),
        ({"name": "work"}, "同じ名前"),
        ({"name": "x", "color": 8}, "色の指定"),
        ({"name": "x", "color": 10**30}, "色の指定"),
    ):
        r = client.post("/api/categories", json=body)
        assert r.status_code == 400 and message in r.json()["detail"], body
    other = _add(client, "Other")
    r = client.patch(f"/api/categories/{other['id']}", json={"name": "WORK"})
    assert r.status_code == 400 and "同じ名前" in r.json()["detail"]


@pytest.mark.parametrize("body", [{}, {"name": 1}, {"name": "x", "extra": 1}, {"name": "x", "color": "1"}])
def test_bad_bodies_are_422(client, body):
    assert client.post("/api/categories", json=body).status_code == 422
    assert client.get("/api/categories").json()["categories"] == []


@pytest.mark.parametrize("cid", [999, 0, -1, 2**63, 10**30])
def test_unknown_and_out_of_range_ids_are_404(client, cid):
    assert client.patch(f"/api/categories/{cid}", json={"name": "x"}).status_code == 404
    assert client.delete(f"/api/categories/{cid}").status_code == 404


def test_order(client):
    a, b, c = (_add(client, n) for n in "abc")
    r = client.put("/api/categories/order", json={"ids": [c["id"], a["id"], b["id"]]})
    assert r.status_code == 200
    assert [x["name"] for x in r.json()["categories"]] == ["c", "a", "b"]
    assert [x["position"] for x in r.json()["categories"]] == [0, 1, 2]
    for ids in ([a["id"]], [a["id"], b["id"], c["id"], 99], [a["id"], a["id"], b["id"]], [10**30, a["id"], b["id"]]):
        r = client.put("/api/categories/order", json={"ids": ids})
        assert r.status_code == 409, ids
    assert client.put("/api/categories/order", json={"ids": ["1"]}).status_code == 422
    assert [x["name"] for x in client.get("/api/categories").json()["categories"]] == ["c", "a", "b"]


def test_writes_require_the_custom_header(raw_client, repo, paths, make_session):
    c = repo.add_category("仕事")
    s = make_session(repo, paths)
    assert raw_client.post("/api/categories", json={"name": "x"}).status_code == 403
    assert raw_client.patch(f"/api/categories/{c.id}", json={"name": "x"}).status_code == 403
    assert raw_client.delete(f"/api/categories/{c.id}").status_code == 403
    assert raw_client.put("/api/categories/order", json={"ids": [c.id]}).status_code == 403
    assert raw_client.patch(f"/api/sessions/{s.id}", json={"category_id": c.id}).status_code == 403
    assert raw_client.get("/api/categories").status_code == 200
    assert [x.name for x in repo.list_categories()] == ["仕事"] and repo.get_session(s.id).category_id is None


def test_patch_session_category(client, repo, paths, make_session):
    c = repo.add_category("仕事")
    s = make_session(repo, paths, title="朝会")
    r = client.patch(f"/api/sessions/{s.id}", json={"category_id": c.id})
    assert r.status_code == 200 and r.json()["session"]["category_id"] == c.id
    # other fields leave it alone; null clears it
    assert client.patch(f"/api/sessions/{s.id}", json={"title": "x"}).json()["session"]["category_id"] == c.id
    r = client.patch(f"/api/sessions/{s.id}", json={"category_id": None})
    assert r.json()["session"]["category_id"] is None and repo.get_session(s.id).category_id is None
    for bad in (c.id + 1, 0, -5, 10**30):
        r = client.patch(f"/api/sessions/{s.id}", json={"category_id": bad, "title": "changed"})
        assert r.status_code == 400 and r.json()["detail"] == "カテゴリが見つかりません。", bad
    assert client.patch(f"/api/sessions/{s.id}", json={"category_id": "1"}).status_code == 422
    assert repo.get_session(s.id).title == "x"  # nothing was changed by the rejected requests


def test_category_can_change_while_processing(client, repo, paths, make_session):
    from voicevault.jobs import queue
    from voicevault.models import JobState

    c = repo.add_category("仕事")
    s = make_session(repo, paths)
    queue.enqueue_session(repo, s.id)
    job = repo.list_jobs(s.id)[0]
    repo.conn.execute("UPDATE jobs SET state = ? WHERE id = ?", (JobState.running.value, job.id))
    assert client.patch(f"/api/sessions/{s.id}", json={"category_id": c.id}).status_code == 200
    assert repo.list_jobs(s.id)[0].state == JobState.running
