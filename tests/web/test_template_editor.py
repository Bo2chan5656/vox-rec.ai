"""Template editor pages and API (design §16). Everything lives under tmp dirs."""

from __future__ import annotations

import pytest

from voicevault.config import load_config
from voicevault.summarize import templates as T

BODY = {
    "name": "weekly",
    "title": "週次: 定例",
    "description": "説明",
    "system": "規則",
    "structure": "### 概要",
    "single": "{structure}\n{transcript}",
    "map": "{part}\n{transcript}",
    "reduce": "{notes}",
}


@pytest.fixture(autouse=True)
def _tpl_dir(cfg, tmp_path):
    cfg.summary.templates_dir = tmp_path / "user-templates"


def test_list_has_kind_and_default(client, cfg):
    data = client.get("/api/templates").json()
    assert data["default"] == "general" and data["dir"] == str(cfg.summary.templates_dir)
    by = {t["name"]: t for t in data["templates"]}
    assert by["general"]["kind"] == "builtin" and by["general"]["is_default"] is True
    assert by["meeting"]["is_default"] is False
    client.post("/api/templates", json=BODY)
    assert {t["name"]: t["kind"] for t in client.get("/api/templates").json()["templates"]}["weekly"] == "user"


def test_list_501_when_not_implemented(client, monkeypatch):
    def boom(cfg):
        raise NotImplementedError

    monkeypatch.setattr("voicevault.summarize.templates.list_templates", boom)
    assert client.get("/api/templates").status_code == 501


def test_create_get_update_delete(client, cfg):
    r = client.post("/api/templates", json=BODY)
    assert r.status_code == 201
    assert r.json()["template"]["kind"] == "user" and r.json()["warnings"] == []
    assert (cfg.summary.templates_dir / "weekly.md").is_file()

    got = client.get("/api/templates/weekly").json()
    assert got["title"] == "週次: 定例" and got["single"].startswith("{structure}") and got["is_default"] is False

    r = client.put("/api/templates/weekly", json={**BODY, "title": "新", "single": "なし"})
    assert r.status_code == 200
    assert r.json()["template"]["title"] == "新"
    assert any("{transcript}" in w for w in r.json()["warnings"])

    r = client.delete("/api/templates/weekly")
    assert r.status_code == 200 and r.json()["restored_builtin"] is False
    assert client.get("/api/templates/weekly").status_code == 404


def test_create_errors(client):
    assert client.post("/api/templates", json=BODY).status_code == 201
    assert client.post("/api/templates", json=BODY).status_code == 409
    assert client.post("/api/templates", json={**BODY, "name": "general"}).status_code == 409
    for bad in ("", "Bad Name", "../x"):
        r = client.post("/api/templates", json={**BODY, "name": bad})
        assert r.status_code == 400 and "テンプレート名" in r.json()["detail"]
    r = client.post("/api/templates", json={**BODY, "name": "x2", "map": ""})
    assert r.status_code == 400 and "map" in r.json()["detail"]
    r = client.post("/api/templates", json={**BODY, "name": "x3", "system": "a\n=== foo ===\nb"})
    assert r.status_code == 400 and "区切り" in r.json()["detail"]


def test_update_errors(client):
    assert client.put("/api/templates/ghost", json={**BODY, "name": None}).status_code == 404
    client.post("/api/templates", json=BODY)
    r = client.put("/api/templates/weekly", json={**BODY, "name": "renamed"})
    assert r.status_code == 400 and "変更できません" in r.json()["detail"]
    assert client.get("/api/templates/renamed").status_code == 404


def test_writes_need_header(raw_client):
    assert raw_client.post("/api/templates", json=BODY).status_code == 403
    assert raw_client.delete("/api/templates/general").status_code == 403


def test_edit_builtin_makes_override_and_restore(client, cfg):
    orig = client.get("/api/templates/meeting").json()
    assert orig["kind"] == "builtin"
    body = {k: orig[k] for k in ("title", "description", "system", "structure", "single", "map", "reduce")}
    r = client.put("/api/templates/meeting", json={**body, "title": "改造"})
    assert r.status_code == 200 and r.json()["template"]["kind"] == "override"
    assert (cfg.summary.templates_dir / "meeting.md").is_file()
    got = client.get("/api/templates/meeting").json()
    assert got["title"] == "改造" and got["builtin"]["title"] == orig["title"]
    assert {t["name"]: t for t in client.get("/api/templates").json()["templates"]}["meeting"]["kind"] == "override"

    r = client.delete("/api/templates/meeting")
    assert r.status_code == 200 and r.json()["restored_builtin"] is True
    assert client.get("/api/templates/meeting").json()["title"] == orig["title"]


def test_delete_refusals(client):
    r = client.delete("/api/templates/lecture")
    assert r.status_code == 400 and "同梱" in r.json()["detail"]
    r = client.delete("/api/templates/general")  # builtin and default
    assert r.status_code == 409 and "既定" in r.json()["detail"]
    client.post("/api/templates", json=BODY)
    assert client.post("/api/templates/weekly/default").status_code == 200
    r = client.delete("/api/templates/weekly")
    assert r.status_code == 409 and "既定" in r.json()["detail"]
    assert client.get("/api/templates/weekly").status_code == 200
    assert client.delete("/api/templates/ghost").status_code == 404


def test_set_default_updates_config_file_and_running_app(client, app, cfg, populated):
    client.post("/api/templates", json=BODY)
    r = client.post("/api/templates/weekly/default")
    assert r.status_code == 200 and r.json()["default"] == "weekly"
    assert load_config(cfg.source_path).summary.default_template == "weekly"
    assert app.state.cfg.summary.default_template == "weekly"
    data = client.get("/api/templates").json()
    assert data["default"] == "weekly"
    assert {t["name"]: t["is_default"] for t in data["templates"]}["weekly"] is True
    assert client.post("/api/templates/ghost/default").status_code == 404
    # the session page's select lists the new template
    s = populated()
    assert "weekly" in client.get(f"/sessions/{s.id}").text


def test_pages(client, cfg):
    html = client.get("/templates").text
    assert "要約テンプレート" in html and str(cfg.summary.templates_dir) in html
    assert "既定" in html and "同梱" in html and 'href="/templates/general/edit"' in html
    assert "/static/templates.css" in html and 'aria-current="page"' in html

    client.post("/api/templates", json={**BODY, "title": "<b>危険</b>"})
    html = client.get("/templates").text
    assert "<b>危険</b>" not in html and "&lt;b&gt;危険&lt;/b&gt;" in html and "削除" in html

    edit = client.get("/templates/weekly/edit").text
    assert "readonly" in edit and "weekly" in edit and "### 概要" in edit
    assert client.get("/templates/ghost/edit").status_code == 404
    assert client.get("/templates/Bad%20Name/edit").status_code == 404

    new = client.get("/templates/new").text
    assert 'id="f-name"' in new and "readonly" not in new


def test_new_page_copy_prefill(client):
    html = client.get("/templates/new?from=meeting").text
    assert 'value="meeting-copy"' in html and "のコピー" in html
    assert "同梱の内容を表示" not in html
    assert client.get("/templates/new?from=ghost").status_code == 404
    # the suggested name is dropped when it is taken
    client.post("/api/templates", json={**BODY, "name": "meeting-copy"})
    assert 'value="meeting-copy"' not in client.get("/templates/new?from=meeting").text


def test_override_edit_page_offers_bundled_content(client):
    orig = client.get("/api/templates/lecture").json()
    body = {k: orig[k] for k in ("title", "description", "system", "structure", "single", "map", "reduce")}
    client.put("/api/templates/lecture", json=body)
    assert "同梱の内容を表示" in client.get("/templates/lecture/edit").text


def test_template_saved_is_used_for_summaries(client, cfg):
    client.post("/api/templates", json=BODY)
    assert "weekly" in [t.name for t in T.list_templates(cfg)]
