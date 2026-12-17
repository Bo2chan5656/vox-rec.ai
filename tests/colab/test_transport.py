"""colab.transport.ColabTransport: httpx requests tunnelled through files and vv_worker.http_proxy."""

from __future__ import annotations

import json
import stat
from pathlib import Path

import httpx
import pytest

from voicevault.colab.errors import ColabError
from voicevault.colab.transport import CALL_MARGIN_SECONDS, ColabTransport
from voicevault.summarize import llm

URL = "http://127.0.0.1:11434"


def ollama_cfg(cfg):
    c = cfg.model_copy(deep=True)
    c.llm.provider = "ollama"
    c.llm.base_url = URL
    c.llm.model = "qwen3:14b"
    return c


def test_fake_round_trip_with_audit(colab_vm, repo, paths) -> None:
    t = ColabTransport(colab_vm, session_id=None, fake=True)
    prompt = "会議の秘密の内容"
    with httpx.Client(transport=t, timeout=30) as c:
        r = c.post(f"{URL}/api/chat", json={"model": "m", "messages": [{"role": "user", "content": prompt}]})
        v = c.get(f"{URL}/api/version")
        missing = c.get(f"{URL}/api/nothing?x=1")
    assert r.status_code == 200 and r.json()["message"]["content"].startswith("### 要点")
    assert r.headers["content-type"].startswith("application/json")
    assert v.json() == {"version": "0.0.0-fake"} and missing.status_code == 404
    assert [k for k, _ in colab_vm.calls] == ["http_proxy"] * 3
    assert [u["kind"] for u in colab_vm.uploads] == ["llm_request"] * 3
    rows = repo.list_audit()
    assert [r["kind"] for r in rows] == ["llm_request"] * 3 and all(
        r["destination"] == "colab:" + colab_vm.name for r in rows
    )
    # temp files (default: run/ of the session's paths) are gone; the prompt never reaches stdout
    assert not [p for p in paths.run.iterdir() if p.name.startswith(".vv-llm-")]
    assert prompt not in colab_vm.stdout_text() and colab_vm.non_protocol_lines() == []
    # request files are deleted on the VM as soon as they are read
    assert not [f for f in colab_vm.remote_files() if f.endswith(".request.json")]
    assert t.requests == 3


def test_ollama_client_works_unchanged(colab_vm, cfg, monkeypatch) -> None:
    sent: list[tuple[str, str]] = []
    real_upload = colab_vm.upload

    def spy(local, remote_rel, *, session_id, kind):
        payload = json.loads(Path(local).read_text(encoding="utf-8"))
        sent.append((payload["method"], payload["path"]))
        real_upload(local, remote_rel, session_id=session_id, kind=kind)

    monkeypatch.setattr(colab_vm, "upload", spy)
    client = llm.OllamaClient(ollama_cfg(cfg), ColabTransport(colab_vm, fake=True))
    with llm.keep_loaded(client):
        out = client.chat([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}])
    assert out.startswith("### 要点")
    assert sent == [("POST", "/api/chat"), ("POST", "/api/generate")]  # chat, then release() unloads the model


def test_request_file_is_private_and_shaped(colab_vm, tmp_path: Path, monkeypatch) -> None:
    seen = {}
    real_upload = colab_vm.upload

    def spy(local, remote_rel, *, session_id, kind):
        local = Path(local)
        seen["mode"] = stat.S_IMODE(local.stat().st_mode)
        seen["dir"] = local.parent
        seen["payload"] = json.loads(local.read_text(encoding="utf-8"))
        seen["remote"] = remote_rel
        seen["sid"] = session_id
        real_upload(local, remote_rel, session_id=session_id, kind=kind)

    monkeypatch.setattr(colab_vm, "upload", spy)
    t = ColabTransport(colab_vm, session_id="20260101-000000-abcd", fake=True, tmp_dir=tmp_path / "tmpdir")
    with httpx.Client(transport=t) as c:
        c.post(f"{URL}/api/generate?a=b", content=b'{"model":"m"}', headers={"Content-Type": "application/json"})
    assert seen["mode"] == 0o600 and seen["dir"] == tmp_path / "tmpdir"
    assert seen["remote"].startswith("llm/") and seen["remote"].endswith(".request.json")
    assert seen["sid"] == "20260101-000000-abcd"
    p = seen["payload"]
    assert p["method"] == "POST" and p["path"] == "/api/generate?a=b"
    hdrs = {k.lower(): v for k, v in p["headers"]}
    assert hdrs["content-type"] == "application/json"
    assert "host" not in hdrs and "accept-encoding" not in hdrs and "content-length" not in hdrs
    assert list((tmp_path / "tmpdir").iterdir()) == []


class StubSession:
    """Answers http_proxy with a fixed result; records call timeouts."""

    def __init__(self, result: dict, response: dict | None = None) -> None:
        self.result = result
        self.response = response
        self.timeouts: list[float | None] = []
        self.args: list[dict] = []

    def upload(self, local, remote_rel, *, session_id, kind) -> None:
        assert kind == "llm_request"

    def call(self, func, args, *, progress=None, timeout=None, session_id=None) -> dict:
        self.timeouts.append(timeout)
        self.args.append(args)
        return self.result

    def download(self, remote_rel, local) -> None:
        Path(local).write_text(json.dumps(self.response), encoding="utf-8")

    def memo(self) -> set[str]:
        return set()


def test_timeouts(tmp_path: Path) -> None:
    s = StubSession({"status": 200}, {"status": 200, "headers": [], "body_b64": ""})
    t = ColabTransport(s, tmp_dir=tmp_path, default_timeout=1234)
    with httpx.Client(transport=t, timeout=httpx.Timeout(900, connect=10)) as c:
        c.get(f"{URL}/api/version")
    with httpx.Client(transport=t, timeout=None) as c:
        c.get(f"{URL}/api/version")
    assert s.timeouts == [900 + CALL_MARGIN_SECONDS, 1234]
    assert [a["timeout"] for a in s.args] == [900, None]


def test_remote_timeout_becomes_an_llm_timeout(cfg, tmp_path: Path) -> None:
    s = StubSession({"status": 0, "error": "timeout"})
    client = llm.OllamaClient(ollama_cfg(cfg), ColabTransport(s, tmp_dir=tmp_path))
    with pytest.raises(llm.LLMError, match="秒以内に返りませんでした"):
        client.chat([{"role": "user", "content": "x"}])


def test_refused_connection_is_a_colab_error(cfg, tmp_path: Path) -> None:
    s = StubSession({"status": 0, "error": "connect"})
    client = llm.OllamaClient(ollama_cfg(cfg), ColabTransport(s, tmp_dir=tmp_path))
    with pytest.raises(ColabError, match="Ollama に接続できませんでした"):
        client.chat([{"role": "user", "content": "x"}])


def test_bad_response_file(tmp_path: Path) -> None:
    s = StubSession({"status": 200}, {"nope": 1})
    with httpx.Client(transport=ColabTransport(s, tmp_dir=tmp_path)) as c, pytest.raises(ColabError):
        c.get(f"{URL}/api/version")
    assert list(tmp_path.iterdir()) == []


def test_real_proxy_http_error_reaches_the_client(make_colab_vm, cfg) -> None:
    """Ollama's 404 for a missing model comes back as an HTTP response (the client's message)."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a) -> None:
            pass

        def do_POST(self) -> None:  # noqa: N802
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            data = b'{"error":"model \\"qwen3:14b\\" not found, try pulling it first"}'
            self.send_response(404)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    server = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        vm = make_colab_vm(env={"VV_OLLAMA_HOST": f"127.0.0.1:{server.server_address[1]}"})
        client = llm.OllamaClient(ollama_cfg(cfg), ColabTransport(vm))
        with pytest.raises(llm.LLMError, match="qwen3:14b"):
            client.chat([{"role": "user", "content": "x"}])
    finally:
        server.shutdown()
        server.server_close()
