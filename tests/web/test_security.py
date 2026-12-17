from __future__ import annotations

import pytest
from fastapi.testclient import TestClient


@pytest.mark.parametrize(
    "host", ["127.0.0.1", "127.0.0.1:8765", "localhost", "localhost:1234", "[::1]", "[::1]:8765", "LOCALHOST:80"]
)
def test_loopback_hosts_allowed(app, host):
    with TestClient(app, base_url="http://127.0.0.1") as c:
        assert c.get("/", headers={"Host": host}).status_code == 200


@pytest.mark.parametrize(
    "host",
    [
        "evil.example.com",
        "127.0.0.1.evil.com",
        "localhost.evil.com:8765",
        "0.0.0.0:8765",
        "192.168.1.5",
        "[::1",
        "localhost:abc",
        "",
    ],
)
def test_bad_host_rejected_with_400(app, host):
    with TestClient(app, base_url="http://127.0.0.1") as c:
        assert c.get("/", headers={"Host": host}).status_code == 400
        assert c.get("/api/sessions", headers={"Host": host}).status_code == 400


def test_testserver_host_rejected(app):
    with TestClient(app) as c:  # default Host is "testserver"
        assert c.get("/").status_code == 400


def test_writes_require_custom_header(raw_client, populated):
    s = populated()
    r = raw_client.patch(f"/api/sessions/{s.id}", json={"title": "x"})
    assert r.status_code == 403
    assert raw_client.delete(f"/api/sessions/{s.id}").status_code == 403
    assert raw_client.post("/api/recorder/start").status_code == 403
    assert raw_client.post("/api/upload", files={"files": ("a.wav", b"x")}).status_code == 403
    # a form post (what a cross-site <form> could send) is refused too
    assert raw_client.post(f"/api/sessions/{s.id}/diarize", data={"a": "b"}).status_code == 403
    ok = raw_client.patch(f"/api/sessions/{s.id}", json={"title": "x"}, headers={"X-VoiceVault": "1"})
    assert ok.status_code == 200


def test_reads_do_not_need_header(raw_client, populated):
    s = populated()
    assert raw_client.get(f"/api/sessions/{s.id}").status_code == 200


def test_foreign_origin_rejected_on_write(client, populated):
    s = populated()
    r = client.patch(f"/api/sessions/{s.id}", json={"title": "x"}, headers={"Origin": "https://evil.example"})
    assert r.status_code == 403
    r = client.patch(f"/api/sessions/{s.id}", json={"title": "y"}, headers={"Origin": "http://127.0.0.1:8765"})
    assert r.status_code == 200


def test_security_headers(client):
    r = client.get("/")
    assert "script-src 'self'" in r.headers["content-security-policy"]
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["x-frame-options"] == "DENY"
