"""vv_worker (the code that runs on the Colab VM): dispatch, fake functions, proxy, privacy rules."""

from __future__ import annotations

import ast
import base64
import importlib.util
import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

import voicevault.colab.remote as remote_pkg
from voicevault.colab.errors import RemoteError
from voicevault.speakers import pyannote_backend
from voicevault.summarize import llm

WORKER = Path(remote_pkg.__file__).with_name("vv_worker.py")


@pytest.fixture
def worker(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> ModuleType:
    """The worker imported in-process (Python 3.12 here; 3.13 on the VM) with ROOT = tmp_path/vv."""
    monkeypatch.setenv("VV_COLAB_ROOT", str(tmp_path / "vv"))
    spec = importlib.util.spec_from_file_location("vv_worker_under_test", WORKER)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_flac(path: Path, ms: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = ms * 16000 // 1000
    sf.write(str(path), (0.1 * np.sin(np.arange(n) / 10.0)).astype(np.float32), 16000, format="FLAC")
    return path


# --- imports ------------------------------------------------------------------------------------


def test_top_level_imports_are_stdlib_only() -> None:
    tree = ast.parse(WORKER.read_text(encoding="utf-8"))
    names = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            names.add((node.module or "").split(".")[0])
    assert names, "no imports found"
    assert names <= set(sys.stdlib_module_names) | {"__future__"}, names - set(sys.stdlib_module_names)


def test_import_loads_no_third_party_modules(tmp_path: Path) -> None:
    code = (
        "import sys; before = set(sys.modules); sys.path.insert(0, sys.argv[1]); import vv_worker; "
        "new = {m.split('.')[0] for m in set(sys.modules) - before}; "
        "bad = sorted(m for m in new if m not in sys.stdlib_module_names and m != 'vv_worker'); print(bad)"
    )
    res = subprocess.run(
        [sys.executable, "-I", "-c", code, str(WORKER.parent)], capture_output=True, text=True, check=True
    )
    assert res.stdout.strip() == "[]"


def test_fake_texts_match_the_mac_side() -> None:
    src = WORKER.read_text(encoding="utf-8")
    assert f'FAKE_TITLE_TAG = "{llm.TITLE_TASK_TAG}"' in src


# --- dispatch -----------------------------------------------------------------------------------


def test_ping(colab_vm) -> None:
    info = colab_vm.call("ping", {"fake": True})
    assert info["python"].count(".") == 2 and info["gpu"] == "fake" and info["worker"] >= 1
    assert colab_vm.outputs[-1].startswith("VVDONE ")
    assert colab_vm.non_protocol_lines() == []


def test_ping_without_gpu(colab_vm) -> None:
    info = colab_vm.call("ping", {})
    assert "python" in info and "gpu" in info  # None without nvidia-smi


def test_unknown_function_and_args_cleanup(colab_vm) -> None:
    with pytest.raises(RemoteError, match="ValueError: unknown function"):
        colab_vm.call("rm_rf", {})
    # the args file is deleted as soon as it is read; only the result stays (for the download)
    io_files = sorted(p.name for p in (colab_vm.root / "io").iterdir())
    assert len(io_files) == 1 and io_files[0].endswith(".result.json")


def test_stale_files_of_earlier_calls_are_removed(colab_vm) -> None:
    root = colab_vm.root
    for rel in (
        "io/aaaaaaaaaaaa.args.json",
        "io/aaaaaaaaaaaa.result.json",
        "llm/x.response.json",
        "llm/y.request.json",
    ):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text("{}")
    (root / "secrets").mkdir()
    (root / "secrets" / "old.token").write_text("hf_old")
    colab_vm.call("ping", {"fake": True})
    left = colab_vm.remote_files()
    assert "vv_worker.py" in left
    assert not any(f.startswith(("llm/", "secrets/")) for f in left)
    assert [f for f in left if f.startswith("io/")] and all(
        f.endswith(".result.json") and "aaaaaaaaaaaa" not in f for f in left if f.startswith("io/")
    )


def test_error_traceback_and_output_hold_no_data(colab_vm) -> None:
    secret = "SECRET-TRANSCRIPT-TEXT"
    write_flac(colab_vm.root / "s" / "part_0000.flac", 1000)
    with pytest.raises(RemoteError) as ei:
        colab_vm.call(
            "diarize",
            {
                "parts": [{"path": "s/part_0000.flac", "offset_ms": 0}],
                "kwargs": {"num_speakers": secret},
                "out": "s/d.json",
            },
        )
    assert "ValueError" in str(ei.value)
    tb = ei.value.remote_traceback
    assert tb.startswith("Traceback") and "ValueError" in tb and secret not in tb
    assert secret not in colab_vm.stdout_text()


def test_invalid_remote_paths_are_rejected(colab_vm) -> None:
    for bad in ("/etc/passwd", "../x.json", "a/../../x", ""):
        with pytest.raises(RemoteError, match="invalid remote path|parts is empty"):
            colab_vm.call("asr_transcribe", {"parts": [{"path": bad, "offset_ms": 0}], "out": "x.json", "fake": True})


def test_missing_part_is_reported(colab_vm) -> None:
    with pytest.raises(RemoteError, match="part 0 has not been uploaded"):
        colab_vm.call("asr_transcribe", {"parts": [{"path": "s/none.flac", "offset_ms": 0}], "out": "o.json"})


# --- fake functions -----------------------------------------------------------------------------


def test_fake_asr_puts_segments_on_the_session_timeline(colab_vm) -> None:
    write_flac(colab_vm.root / "s" / "part_0000.flac", 6000)
    write_flac(colab_vm.root / "s" / "part_0001.flac", 4000)
    parts = [{"path": "s/part_0000.flac", "offset_ms": 0}, {"path": "s/part_0001.flac", "offset_ms": 6000}]
    res = colab_vm.call("asr_transcribe", {"parts": parts, "model": "large-v3", "out": "s/asr.json", "fake": True})
    assert res == {"segments": 2, "engine": "fake", "model": "large-v3"}
    segs = json.loads((colab_vm.root / "s" / "asr.json").read_text(encoding="utf-8"))
    assert [(s["start_ms"], s["end_ms"]) for s in segs] == [(0, 6000), (6000, 10000)]
    for s in segs:
        assert set(s) == {"start_ms", "end_ms", "text", "confidence", "words"}
        assert "".join(w["text"] for w in s["words"]) == s["text"]
        assert all(s["start_ms"] <= w["start_ms"] <= w["end_ms"] <= s["end_ms"] and w["p"] == 0.9 for w in s["words"])
    # transcript text only goes to the file, never to stdout (= the CLI history)
    assert "テスト発話" not in colab_vm.stdout_text()
    assert colab_vm.non_protocol_lines() == []
    assert any(ln.startswith("VVPROGRESS 1.0") for ln in colab_vm.outputs)


def test_fake_asr_uses_given_durations(colab_vm) -> None:
    write_flac(colab_vm.root / "s" / "p.flac", 1000)
    parts = [{"path": "s/p.flac", "offset_ms": 60_000, "duration_ms": 5000}]
    colab_vm.call("asr_transcribe", {"parts": parts, "out": "o.json", "fake": True})
    segs = json.loads((colab_vm.root / "o.json").read_text(encoding="utf-8"))
    assert (segs[0]["start_ms"], segs[0]["end_ms"]) == (60_000, 65_000)


def test_flac_duration(worker, tmp_path: Path) -> None:
    assert worker.flac_duration_ms(write_flac(tmp_path / "a.flac", 12_345)) == 12_345
    (tmp_path / "x.flac").write_bytes(b"RIFF....")
    with pytest.raises(ValueError):
        worker.flac_duration_ms(tmp_path / "x.flac")


def test_fake_diarize_alternates_and_deletes_the_token(colab_vm) -> None:
    write_flac(colab_vm.root / "s" / "part_0000.flac", 10_000)
    (colab_vm.root / "secrets").mkdir()
    (colab_vm.root / "secrets" / "t.token").write_text("hf_SECRET_TOKEN_123")
    res = colab_vm.call(
        "diarize",
        {
            "parts": [{"path": "s/part_0000.flac", "offset_ms": 0}],
            "pipeline": "pyannote/speaker-diarization-community-1",
            "kwargs": {"min_speakers": 1, "max_speakers": 6},
            "token_path": "secrets/t.token",
            "out": "s/diarization.json",
            "fake": True,
        },
    )
    assert res == {"turns": 4, "speakers": 2}
    turns = json.loads((colab_vm.root / "s" / "diarization.json").read_text(encoding="utf-8"))
    assert [t["speaker"] for t in turns] == ["SPEAKER_00", "SPEAKER_01", "SPEAKER_00", "SPEAKER_01"]
    assert turns[0]["start_ms"] == 0 and turns[-1]["end_ms"] == 10_000
    assert all(a["end_ms"] == b["start_ms"] for a, b in zip(turns, turns[1:], strict=False))
    assert not (colab_vm.root / "secrets" / "t.token").exists()
    assert "hf_SECRET_TOKEN_123" not in colab_vm.stdout_text()


@pytest.mark.parametrize(
    ("kwargs", "speakers"),
    [({"num_speakers": 3}, 3), ({"num_speakers": 1}, 1), ({"max_speakers": 1}, 1), ({"min_speakers": 4}, 4), ({}, 2)],
)
def test_fake_diarize_speaker_counts(worker, kwargs: dict, speakers: int) -> None:
    turns = worker.fake_turns([{"path": "x", "offset_ms": 0, "duration_ms": 60_000}], kwargs)
    assert len({t["speaker"] for t in turns}) == speakers


def test_real_diarize_without_token_fails_before_installing(colab_vm) -> None:
    write_flac(colab_vm.root / "s" / "p.flac", 1000)
    with pytest.raises(RemoteError, match="HubAccessError"):
        colab_vm.call(
            "diarize",
            {"parts": [{"path": "s/p.flac", "offset_ms": 0}], "pipeline": "pyannote/x", "out": "s/d.json"},
        )


def test_fake_llm_setup(colab_vm) -> None:
    assert colab_vm.call("llm_setup", {"model": "qwen3:14b", "fake": True}) == {"model": "qwen3:14b", "ollama": "fake"}
    with pytest.raises(RemoteError, match="model is required"):
        colab_vm.call("llm_setup", {"fake": True})


# --- http_proxy ---------------------------------------------------------------------------------


def put_request(vm, rel: str, method: str, path: str, body: bytes = b"", headers=None) -> None:
    p = vm.root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(
            {"method": method, "path": path, "headers": headers or [], "body_b64": base64.b64encode(body).decode()}
        )
    )


def read_response(vm, rel: str) -> tuple[int, dict, bytes]:
    d = json.loads((vm.root / rel).read_text(encoding="utf-8"))
    return d["status"], {k.lower(): v for k, v in d["headers"]}, base64.b64decode(d["body_b64"])


def test_fake_proxy_answers_like_ollama(colab_vm) -> None:
    prompt = "PRIVATE PROMPT TEXT"
    body = json.dumps({"model": "m", "messages": [{"role": "user", "content": prompt}]}).encode()
    put_request(colab_vm, "llm/r1.request.json", "POST", "/api/chat", body)
    res = colab_vm.call(
        "http_proxy", {"request": "llm/r1.request.json", "response": "llm/r1.response.json", "fake": True}
    )
    assert res == {"status": 200}
    assert not (colab_vm.root / "llm" / "r1.request.json").exists()  # deleted as soon as it is read
    status, headers, data = read_response(colab_vm, "llm/r1.response.json")
    reply = json.loads(data)
    assert status == 200 and headers["content-type"].startswith("application/json")
    assert reply["message"]["content"].startswith("### 要点") and reply["done"] is True
    assert prompt not in colab_vm.stdout_text() and "要点" not in colab_vm.stdout_text()

    title_sys = llm.TITLE_TASK_TAG + "title please"
    body = json.dumps({"messages": [{"role": "system", "content": title_sys}, {"role": "user", "content": "x"}]})
    put_request(colab_vm, "llm/r2.request.json", "POST", "/api/chat", body.encode())
    colab_vm.call("http_proxy", {"request": "llm/r2.request.json", "response": "llm/r2.response.json", "fake": True})
    assert json.loads(read_response(colab_vm, "llm/r2.response.json")[2])["message"]["content"] == "Colab テスト要約"
    assert not (colab_vm.root / "llm" / "r1.response.json").exists()  # stale response removed by the next call

    for method, path, status in (("GET", "/api/version", 200), ("POST", "/api/generate", 200), ("GET", "/nope", 404)):
        put_request(colab_vm, "llm/r3.request.json", method, path, b"{}" if method == "POST" else b"")
        res = colab_vm.call(
            "http_proxy", {"request": "llm/r3.request.json", "response": "llm/r3.response.json", "fake": True}
        )
        assert res["status"] == status


class _OllamaStub(BaseHTTPRequestHandler):
    seen: list[dict] = []
    pulled = False

    def log_message(self, *args) -> None:  # keep test output clean
        pass

    def _send(self, status: int, obj: object, extra: dict | None = None) -> None:
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:  # noqa: N802
        type(self).seen.append({"method": "GET", "path": self.path, "headers": dict(self.headers)})
        if self.path == "/api/version":
            self._send(200, {"version": "0.13.0"})
        elif self.path == "/api/tags":
            self._send(200, {"models": [{"name": "qwen3:14b"}] if type(self).pulled else []})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n)
        type(self).seen.append({"method": "POST", "path": self.path, "headers": dict(self.headers), "body": body})
        if self.path == "/api/chat":
            req = json.loads(body)
            if req.get("model") == "missing":
                self._send(404, {"error": f"model '{req['model']}' not found"})
                return
            self._send(200, {"message": {"role": "assistant", "content": "答え"}, "done": True}, {"X-Test": "1"})
        elif self.path == "/api/pull":
            lines = [
                {"status": "pulling manifest"},
                {"status": "pulling a", "digest": "sha256:a", "total": 100, "completed": 50},
                {"status": "pulling a", "digest": "sha256:a", "total": 100, "completed": 100},
                {"status": "success"},
            ]
            data = b"".join(json.dumps(x).encode() + b"\n" for x in lines)
            type(self).pulled = True
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        else:
            self._send(404, {"error": "not found"})


@pytest.fixture
def ollama_stub():
    _OllamaStub.seen = []
    _OllamaStub.pulled = False
    server = ThreadingHTTPServer(("127.0.0.1", 0), _OllamaStub)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, f"127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def test_real_proxy_forwards_to_ollama(make_colab_vm, ollama_stub) -> None:
    _server, host = ollama_stub
    vm = make_colab_vm(env={"VV_OLLAMA_HOST": host})
    body = json.dumps({"model": "qwen3:14b", "messages": []}).encode()
    headers = [["Content-Type", "application/json"], ["Accept-Encoding", "gzip"], ["Host", "x"], ["Accept", "*/*"]]
    put_request(vm, "llm/a.request.json", "POST", "/api/chat", body, headers)
    assert vm.call(
        "http_proxy", {"request": "llm/a.request.json", "response": "llm/a.response.json", "timeout": 30}
    ) == {"status": 200}
    seen = _OllamaStub.seen[-1]
    assert seen["path"] == "/api/chat" and seen["body"] == body
    assert seen["headers"]["Content-Type"] == "application/json"
    assert seen["headers"].get("Accept-Encoding", "identity") == "identity"  # never a compressed reply
    status, resp_headers, data = read_response(vm, "llm/a.response.json")
    assert status == 200 and json.loads(data)["message"]["content"] == "答え" and resp_headers["x-test"] == "1"
    assert "content-length" not in resp_headers

    # HTTP errors are relayed as responses
    put_request(vm, "llm/b.request.json", "POST", "/api/chat", json.dumps({"model": "missing"}).encode())
    assert vm.call("http_proxy", {"request": "llm/b.request.json", "response": "llm/b.response.json"})["status"] == 404
    assert "not found" in json.loads(read_response(vm, "llm/b.response.json")[2])["error"]
    assert "答え" not in vm.stdout_text()


def test_real_proxy_connect_error(make_colab_vm) -> None:
    vm = make_colab_vm(env={"VV_OLLAMA_HOST": "127.0.0.1:9"})  # discard port: refused
    put_request(vm, "llm/c.request.json", "GET", "/api/version")
    res = vm.call("http_proxy", {"request": "llm/c.request.json", "response": "llm/c.response.json", "timeout": 5})
    assert res == {"status": 0, "error": "connect"}
    assert not (vm.root / "llm" / "c.response.json").exists()


def test_llm_setup_pulls_when_ollama_is_running(make_colab_vm, ollama_stub) -> None:
    _server, host = ollama_stub
    vm = make_colab_vm(env={"VV_OLLAMA_HOST": host})
    progress: list[float] = []
    res = vm.call("llm_setup", {"model": "qwen3:14b"}, progress=progress.append)
    assert res == {"model": "qwen3:14b", "ollama": "0.13.0"}
    assert [s["path"] for s in _OllamaStub.seen].count("/api/pull") == 1
    assert progress == sorted(progress) and progress[-1] == 1.0 and any(0.5 < p < 0.7 for p in progress)
    # idempotent: already pulled -> no second pull
    vm.call("llm_setup", {"model": "qwen3:14b"})
    assert [s["path"] for s in _OllamaStub.seen].count("/api/pull") == 1


# --- pieces of the real paths (no GPU) ------------------------------------------------------------


def test_convert_segment_like_the_local_engine(worker) -> None:
    w = SimpleNamespace
    seg = w(
        start=1.0,
        end=3.5,
        text=" こんにちは ",
        avg_logprob=-0.1,
        words=[
            w(start=1.0, end=1.6, word="こん", probability=0.8),
            w(start=0.9, end=9.9, word="にちは", probability=0.6),
            w(start=2.0, end=2.1, word=" ", probability=0.1),
        ],
    )
    out = worker.convert_segment(seg, 60_000, 62_000)
    assert out["text"] == "こんにちは" and out["start_ms"] == 61_000 and out["end_ms"] == 62_000  # clamped to the part
    assert [(x["start_ms"], x["end_ms"], x["text"], x["p"]) for x in out["words"]] == [
        (61_000, 61_600, "こん", 0.8),
        (61_000, 62_000, "にちは", 0.6),
    ]
    assert out["confidence"] == pytest.approx(0.7)
    no_words = worker.convert_segment(w(start=0, end=1, text="x", avg_logprob=-0.5, words=None), 0, 10_000)
    assert no_words["confidence"] == pytest.approx(0.6065, abs=1e-3) and no_words["words"] == []
    assert worker.convert_segment(w(start=0, end=1, text="  ", words=[]), 0, 10_000) is None


def test_hub_errors_are_classified(worker) -> None:
    class GatedRepoError(Exception):
        pass

    class LocalEntryNotFoundError(Exception):
        pass

    resp = SimpleNamespace(status_code=401)
    http = Exception("401")
    http.response = resp  # type: ignore[attr-defined]
    assert isinstance(worker._hub_error(GatedRepoError(), "p"), worker.HubAccessError)
    assert isinstance(worker._hub_error(http, "p"), worker.HubAccessError)
    try:
        try:
            raise LocalEntryNotFoundError()
        except LocalEntryNotFoundError as inner:
            raise RuntimeError("wrapped") from inner
    except RuntimeError as outer:
        assert isinstance(worker._hub_error(outer, "p"), worker.HubNetworkError)
    assert worker._hub_error(ValueError("x"), "p") is None
    # the step maps the worker's class names to the local backend's Japanese guidance
    assert "利用条件" in pyannote_backend.msg_gated("pyannote/x")


def test_run_child_relays_progress_and_passes_env(worker, tmp_path: Path, capsys) -> None:
    worker._state.update(callid="abc123", progress=-1.0, lo=0.0, hi=1.0)
    with worker._Range(0.5, 1.0):
        res = worker.run_child(
            "_selftest_child", {"env_names": ["VV_TEST_SECRET", "VV_UNSET"]}, env_extra={"VV_TEST_SECRET": "s3cr3t"}
        )
    assert res["env"] == {"VV_TEST_SECRET": True, "VV_UNSET": False}
    out = capsys.readouterr().out.splitlines()
    assert "VVPROGRESS 0.7500" in out and "VVPROGRESS 1.0000" in out
    assert "VVLOG selftest child running" in out
    assert not any("noise" in ln or "s3cr3t" in ln for ln in out)
    assert list((tmp_path / "vv" / "tmp").iterdir()) == []  # job and result files removed

    with pytest.raises(worker.ChildFailed, match="RuntimeError: selftest failure") as ei:
        worker.run_child("_selftest_child", {"fail": True})
    assert "Traceback" in ei.value.remote_traceback
    assert worker._error_payload(ei.value)["error"] == "RuntimeError: selftest failure"


def test_dispatch_in_process(worker, tmp_path: Path, capsys) -> None:
    io = tmp_path / "vv" / "io"
    io.mkdir(parents=True)
    (io / "c0ffee000001.args.json").write_text(json.dumps({"func": "ping", "args": {"fake": True}}))
    worker.dispatch("c0ffee000001")
    data = json.loads((io / "c0ffee000001.result.json").read_text())
    assert data["ok"] is True and data["result"]["gpu"] == "fake"
    assert capsys.readouterr().out.splitlines()[-1] == "VVDONE c0ffee000001"
    worker.dispatch("../evil")
    assert "VVLOG invalid call id" in capsys.readouterr().out


FAKE_OLLAMA = '''#!{python}
"""Fake `ollama` binary: `ollama serve` answers /api/version, /api/tags and /api/pull on $OLLAMA_HOST."""
import json, os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer

if sys.argv[1:] != ["serve"] or os.environ.get("FAKE_OLLAMA_FAIL"):
    print("Error: listen tcp: address already in use", file=sys.stderr)
    sys.exit(1)
host, port = os.environ["OLLAMA_HOST"].rsplit(":", 1)
models = []


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def reply(self, obj):
        data = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.reply({{"version": "9.9.9"}} if self.path == "/api/version" else {{"models": models}})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        models.append({{"name": req["model"]}})
        self.reply({{"status": "success"}})


HTTPServer((host, int(port)), H).serve_forever()
'''


def _free_port() -> int:
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def fake_ollama_bin(tmp_path: Path) -> Path:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    exe = bin_dir / "ollama"
    exe.write_text(FAKE_OLLAMA.format(python=sys.executable), encoding="utf-8")
    exe.chmod(0o755)
    return bin_dir


def test_llm_setup_starts_ollama_serve(make_colab_vm, fake_ollama_bin: Path) -> None:
    import os
    import signal

    env = {"VV_OLLAMA_HOST": f"127.0.0.1:{_free_port()}", "PATH": f"{fake_ollama_bin}{os.pathsep}{os.environ['PATH']}"}
    vm = make_colab_vm(env=env)
    try:
        assert vm.call("llm_setup", {"model": "qwen3:14b"}) == {"model": "qwen3:14b", "ollama": "9.9.9"}
        pid = int((vm.root / "state" / "ollama.pid").read_text())
        # the server outlived the call; a second setup finds it running and the model pulled
        assert vm.call("llm_setup", {"model": "qwen3:14b"}) == {"model": "qwen3:14b", "ollama": "9.9.9"}
        assert int((vm.root / "state" / "ollama.pid").read_text()) == pid
        assert "VVLOG starting ollama serve" in vm.outputs and vm.outputs.count("VVLOG starting ollama serve") == 1
    finally:
        pid_file = vm.root / "state" / "ollama.pid"
        if pid_file.exists():
            os.kill(int(pid_file.read_text()), signal.SIGTERM)


def test_llm_setup_reports_a_dead_server(make_colab_vm, fake_ollama_bin: Path) -> None:
    import os

    env = {
        "VV_OLLAMA_HOST": f"127.0.0.1:{_free_port()}",
        "PATH": f"{fake_ollama_bin}{os.pathsep}{os.environ['PATH']}",
        "FAKE_OLLAMA_FAIL": "1",
    }
    vm = make_colab_vm(env=env)
    with pytest.raises(RemoteError, match="ollama serve exited with code 1: Error: listen tcp"):
        vm.call("llm_setup", {"model": "qwen3:14b"})
