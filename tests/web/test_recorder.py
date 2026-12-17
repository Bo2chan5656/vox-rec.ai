from __future__ import annotations

import pytest

CLIENT = "voicevault.recorder.client"


def _raise_ni(*a, **k):
    raise NotImplementedError


STATUS = {
    "state": "recording",
    "mode": "manual",
    "device": "Wireless Mic Rx",
    "level_dbfs": -23.5,
    "elapsed_s": 12.3,
    "auto_enabled": False,
    "message": None,
}


def test_status_running(client, monkeypatch):
    monkeypatch.setattr(f"{CLIENT}.get_status", lambda cfg: dict(STATUS))
    d = client.get("/api/recorder").json()
    assert d["running"] is True and d["status"]["state"] == "recording"
    assert d["status"]["level_dbfs"] == -23.5 and d["auto_enabled"] is False


def test_status_service_not_running_uses_config_for_auto(client, cfg, monkeypatch):
    monkeypatch.setattr(f"{CLIENT}.get_status", lambda cfg: None)
    d = client.get("/api/recorder").json()
    assert d == {"running": False, "status": None, "auto_enabled": cfg.input.auto_record.enabled}


def test_status_501(client, monkeypatch):
    monkeypatch.setattr(f"{CLIENT}.get_status", _raise_ni)
    r = client.get("/api/recorder")
    assert r.status_code == 501 and "録音" in r.json()["detail"]


def test_status_error_is_502_with_message(client, monkeypatch):
    def boom(cfg):
        raise ConnectionRefusedError("socket が閉じています")

    monkeypatch.setattr(f"{CLIENT}.get_status", boom)
    r = client.get("/api/recorder")
    assert r.status_code == 502 and "socket" in r.json()["detail"]


def test_actions_call_client(client, monkeypatch):
    calls = []
    monkeypatch.setattr(
        f"{CLIENT}.start_manual", lambda cfg, device=None: calls.append(("start", device)) or {"state": "recording"}
    )
    for name in ("stop", "pause", "resume"):
        monkeypatch.setattr(f"{CLIENT}.{name}", lambda cfg, n=name: calls.append((n,)) or {"state": n})
    assert client.post("/api/recorder/start").status_code == 200
    assert client.post("/api/recorder/start", json={"device": "Mic"}).status_code == 200
    for name in ("pause", "resume", "stop"):
        r = client.post(f"/api/recorder/{name}")
        assert r.status_code == 200 and r.json()["ok"] is True
    assert calls == [("start", None), ("start", "Mic"), ("pause",), ("resume",), ("stop",)]
    assert client.post("/api/recorder/explode").status_code == 422


@pytest.mark.parametrize("name", ["start_manual", "stop", "pause", "resume"])
def test_actions_501(client, monkeypatch, name):
    monkeypatch.setattr(f"{CLIENT}.{name}", _raise_ni)
    action = "start" if name == "start_manual" else name
    r = client.post(f"/api/recorder/{action}")
    assert r.status_code == 501 and "録音機能" in r.json()["detail"]


def test_auto_toggle(client, cfg, monkeypatch):
    calls = []
    monkeypatch.setattr(f"{CLIENT}.set_auto", lambda cfg_, enabled: calls.append(enabled))
    assert client.post("/api/recorder/auto", json={"enabled": True}).json() == {"ok": True, "auto_enabled": True}
    monkeypatch.setattr(f"{CLIENT}.get_status", lambda cfg_: None)
    assert client.get("/api/recorder").json()["auto_enabled"] is True
    client.post("/api/recorder/auto", json={"enabled": False})
    assert calls == [True, False]
    assert client.post("/api/recorder/auto", json={}).status_code == 422


def test_auto_501(client, monkeypatch):
    monkeypatch.setattr(f"{CLIENT}.set_auto", _raise_ni)
    assert client.post("/api/recorder/auto", json={"enabled": True}).status_code == 501


def test_recorder_panel_in_every_page(client, populated):
    s = populated()
    for url in ("/", f"/sessions/{s.id}"):
        html = client.get(url).text
        for needle in ("rec-badge", "rec-meter", "rec-auto", 'data-action="start"', 'data-action="stop"', "停止中"):
            assert needle in html, (url, needle)


@pytest.mark.parametrize("name", ["start_manual", "stop", "pause", "resume"])
def test_actions_ok_false_is_an_error(client, monkeypatch, name):
    """recorder.client returns {"ok": False, "error": ...} instead of raising; the API must surface it."""
    monkeypatch.setattr(
        f"{CLIENT}.{name}", lambda *a, **k: {"ok": False, "error": "録音サービスは停止中です", "status": None}
    )
    action = "start" if name == "start_manual" else name
    r = client.post(f"/api/recorder/{action}")
    assert r.status_code == 409 and r.json()["detail"] == "録音サービスは停止中です"


def test_actions_ok_true_unwraps_status(client, monkeypatch):
    st = dict(STATUS, kind="manual", signal=True, audio_s=1.0, last_session_id=None)
    monkeypatch.setattr(f"{CLIENT}.pause", lambda cfg: {"ok": True, "status": dict(st, state="paused")})
    d = client.post("/api/recorder/pause").json()
    assert d["ok"] is True and d["status"]["state"] == "paused" and d["status"]["kind"] == "manual"


def test_recorder_js_labels_every_state():
    from importlib import resources

    js = (resources.files("voicevault.web") / "static" / "common.js").read_text(encoding="utf-8")
    for state in ("idle", "waiting", "recording", "suspended", "paused", "error"):
        assert f"{state}:" in js, state
    assert "data.ok === false" in js
