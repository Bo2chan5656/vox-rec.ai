"""LLM client: provider selection, request bodies, think stripping, retries, errors, ensure_model."""

from __future__ import annotations

import json

import httpx
import pytest

from voicevault.summarize import llm


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    sleeps = []
    monkeypatch.setattr(llm, "_sleep", sleeps.append)
    return sleeps


def mock(handler):
    return httpx.MockTransport(handler)


def set_llm(cfg, **kw):
    for k, v in kw.items():
        setattr(cfg.llm, k, v)
    return cfg


MSGS = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]


def ollama_ok(content="結果"):
    seen = []

    def handler(req: httpx.Request):
        seen.append(req)
        return httpx.Response(200, json={"message": {"role": "assistant", "content": content}, "done": True})

    return seen, handler


# --- provider selection ---------------------------------------------------------------------------


def test_root_strips_v1():
    assert llm.ollama_root("http://127.0.0.1:11434/v1") == "http://127.0.0.1:11434"
    assert llm.ollama_root("http://127.0.0.1:11434/v1/") == "http://127.0.0.1:11434"
    assert llm.ollama_root("http://h:1") == "http://h:1"


def test_fake_provider(cfg):
    client = llm.make_client(cfg)
    assert isinstance(client, llm.FakeClient)
    llm.ensure_model(cfg)  # no-op


def test_auto_picks_ollama_when_version_answers(cfg):
    set_llm(cfg, provider="auto")
    urls = []

    def handler(req):
        urls.append(str(req.url))
        return httpx.Response(200, json={"version": "0.5.1"})

    client = llm.make_client(cfg, transport=mock(handler))
    assert isinstance(client, llm.OllamaClient)
    assert urls == ["http://127.0.0.1:11434/api/version"]


def test_auto_falls_back_to_openai(cfg):
    set_llm(cfg, provider="auto")

    def handler(req):
        raise httpx.ConnectError("refused")

    assert isinstance(llm.make_client(cfg, transport=mock(handler)), llm.OpenAIClient)

    def handler404(req):
        return httpx.Response(404)

    assert isinstance(llm.make_client(cfg, transport=mock(handler404)), llm.OpenAIClient)


# --- request bodies ---------------------------------------------------------------------------------


def test_ollama_request_body(cfg):
    set_llm(cfg, provider="ollama", model="qwen3:8b", num_ctx=12345, keep_alive=0, temperature=0.3)
    seen, handler = ollama_ok()
    out = llm.make_client(cfg, transport=mock(handler)).chat(MSGS)
    assert out == "結果"
    (req,) = seen
    assert str(req.url) == "http://127.0.0.1:11434/api/chat"
    body = json.loads(req.content)
    assert body["model"] == "qwen3:8b"
    assert body["messages"] == MSGS
    assert body["stream"] is False
    assert body["think"] is False
    assert body["keep_alive"] == 0
    assert body["options"] == {
        "num_ctx": 12345,
        "num_predict": 4096,
        "temperature": 0.3,
        "top_p": 0.8,
        "top_k": 20,
        "min_p": 0.0,
        "repeat_penalty": 1.05,
    }


def test_ollama_temperature_override_and_keep_alive_string(cfg):
    set_llm(cfg, provider="ollama", keep_alive="5m")
    seen, handler = ollama_ok()
    llm.make_client(cfg, transport=mock(handler)).chat(MSGS, temperature=0.0)
    body = json.loads(seen[0].content)
    assert body["keep_alive"] == "5m"
    assert body["options"]["temperature"] == 0.0


def test_ollama_retries_without_think_when_rejected(cfg):
    set_llm(cfg, provider="ollama")
    bodies = []

    def handler(req):
        body = json.loads(req.content)
        bodies.append(body)
        if "think" in body:
            return httpx.Response(400, json={"error": "think value is not supported"})
        return httpx.Response(200, json={"message": {"content": "ok"}})

    assert llm.make_client(cfg, transport=mock(handler)).chat(MSGS) == "ok"
    assert "think" in bodies[0] and "think" not in bodies[1]


def test_openai_request_and_bearer(cfg, monkeypatch):
    set_llm(cfg, provider="openai", base_url="http://localhost:1234/v1/", model="m", api_key_env="MY_KEY")
    monkeypatch.setenv("MY_KEY", "secret")
    seen = []

    def handler(req):
        seen.append(req)
        return httpx.Response(200, json={"choices": [{"message": {"content": "<think>x</think>答え"}}]})

    assert llm.make_client(cfg, transport=mock(handler)).chat(MSGS, temperature=0.5) == "答え"
    (req,) = seen
    assert str(req.url) == "http://localhost:1234/v1/chat/completions"
    assert req.headers["authorization"] == "Bearer secret"
    body = json.loads(req.content)
    assert body["model"] == "m" and body["temperature"] == 0.5 and body["messages"] == MSGS


def test_openai_without_key_has_no_auth_header(cfg, monkeypatch):
    set_llm(cfg, provider="openai", api_key_env="NOPE_NOT_SET")
    monkeypatch.delenv("NOPE_NOT_SET", raising=False)
    seen = []

    def handler(req):
        seen.append(req)
        return httpx.Response(200, json={"choices": [{"message": {"content": "x"}}]})

    llm.make_client(cfg, transport=mock(handler)).chat(MSGS)
    assert "authorization" not in seen[0].headers


# --- think stripping --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("<think>考え中\n改行</think>\n\n本文", "本文"),
        ("<THINK>a</THINK>x<think>b</think>y", "xy"),
        ("本文だけ", "本文だけ"),
        ("途中で切れた<think>まだ考えて", "途中で切れた"),
        ("考えの途中</think>本文", "本文"),
    ],
)
def test_strip_think(raw, expected):
    assert llm.strip_think(raw) == expected


def test_chat_strips_think_from_ollama(cfg):
    set_llm(cfg, provider="ollama")
    _, handler = ollama_ok("<think>hmm</think>### 要点\n- a")
    assert llm.make_client(cfg, transport=mock(handler)).chat(MSGS) == "### 要点\n- a"


def test_empty_reply_is_an_error(cfg):
    set_llm(cfg, provider="ollama")
    _, handler = ollama_ok("<think>only thinking</think>")
    with pytest.raises(llm.LLMError, match="空"):
        llm.make_client(cfg, transport=mock(handler)).chat(MSGS)


# --- retries and errors -----------------------------------------------------------------------------


def test_connect_errors_are_retried_twice_then_fail_with_instructions(cfg, no_sleep):
    set_llm(cfg, provider="ollama")
    attempts = []

    def handler(req):
        attempts.append(1)
        raise httpx.ConnectError("refused")

    with pytest.raises(llm.LLMError) as ei:
        llm.make_client(cfg, transport=mock(handler)).chat(MSGS)
    assert len(attempts) == 3
    assert len(no_sleep) == 2
    msg = str(ei.value)
    assert "Ollama" in msg and "ollama serve" in msg and "起動" in msg


def test_connect_error_then_success(cfg):
    set_llm(cfg, provider="ollama")
    n = []

    def handler(req):
        n.append(1)
        if len(n) < 3:
            raise httpx.ConnectError("refused")
        return httpx.Response(200, json={"message": {"content": "ok"}})

    assert llm.make_client(cfg, transport=mock(handler)).chat(MSGS) == "ok"
    assert len(n) == 3


def test_openai_connect_error_message(cfg):
    set_llm(cfg, provider="openai")

    def handler(req):
        raise httpx.ConnectError("refused")

    with pytest.raises(llm.LLMError, match="llm.base_url"):
        llm.make_client(cfg, transport=mock(handler)).chat(MSGS)


def test_model_missing_message(cfg):
    set_llm(cfg, provider="ollama", model="qwen3:8b")

    def handler(req):
        return httpx.Response(404, json={"error": "model 'qwen3:8b' not found"})

    with pytest.raises(llm.LLMError) as ei:
        llm.make_client(cfg, transport=mock(handler)).chat(MSGS)
    msg = str(ei.value)
    assert "voicevault models pull llm" in msg and "ollama pull qwen3:8b" in msg


def test_timeout_is_not_retried(cfg):
    set_llm(cfg, provider="ollama", timeout_seconds=7)
    n = []

    def handler(req):
        n.append(1)
        raise httpx.ReadTimeout("slow")

    with pytest.raises(llm.LLMError, match="timeout_seconds"):
        llm.make_client(cfg, transport=mock(handler)).chat(MSGS)
    assert len(n) == 1


def test_other_http_error(cfg):
    set_llm(cfg, provider="ollama")

    def handler(req):
        return httpx.Response(500, json={"error": "boom"})

    with pytest.raises(llm.LLMError, match="HTTP 500.*boom"):
        llm.make_client(cfg, transport=mock(handler)).chat(MSGS)


# --- fake client -----------------------------------------------------------------------------------


def test_fake_client_is_deterministic_and_uses_inputs(cfg):
    client = llm.make_client(cfg)
    msgs = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "[00:00:05] 田中: 来週までに見積を出します\n[00:00:09] 佐藤: 了解です"},
    ]
    a = client.chat(msgs)
    assert a == client.chat(msgs)
    assert "### 要点" in a and "[00:00:05] 田中" in a and "来週までに見積を出します" in a


def test_fake_client_title(cfg):
    out = llm.make_client(cfg).chat(
        [
            {"role": "system", "content": llm.TITLE_TASK_TAG + "..."},
            {"role": "user", "content": "--- 要約 ---\n### 要点\n- 予算の見直し（[00:00:05] 田中）"},
        ]
    )
    assert "予算の見直し" in out and len(out) <= 30


# --- ensure_model ----------------------------------------------------------------------------------


def test_ensure_model_present_does_not_pull(cfg):
    set_llm(cfg, provider="ollama", model="qwen3:8b")
    paths = []

    def handler(req):
        paths.append(req.url.path)
        return httpx.Response(200, json={"models": [{"name": "qwen3:8b", "model": "qwen3:8b"}]})

    llm.ensure_model(cfg, transport=mock(handler))
    assert paths == ["/api/tags"]


def test_ensure_model_latest_alias(cfg):
    set_llm(cfg, provider="ollama", model="llama3")

    def handler(req):
        return httpx.Response(200, json={"models": [{"name": "llama3:latest"}]})

    llm.ensure_model(cfg, transport=mock(handler))


def test_ensure_model_pulls_missing_and_reports_progress(cfg, capsys):
    set_llm(cfg, provider="ollama", model="qwen3:8b")
    calls = []

    def handler(req):
        calls.append((req.method, req.url.path, req.content))
        if req.url.path == "/api/tags":
            return httpx.Response(200, json={"models": []})
        lines = [
            {"status": "pulling manifest"},
            {"status": "pulling abc", "total": 100, "completed": 50},
            {"status": "pulling abc", "total": 100, "completed": 100},
            {"status": "success"},
        ]
        return httpx.Response(200, content="\n".join(json.dumps(x) for x in lines).encode())

    llm.ensure_model(cfg, transport=mock(handler))
    assert [c[1] for c in calls] == ["/api/tags", "/api/pull"]
    assert json.loads(calls[1][2]) == {"model": "qwen3:8b", "stream": True}
    err = capsys.readouterr().err
    assert "qwen3:8b" in err and "50%" in err and "100%" in err


def test_ensure_model_pull_error(cfg):
    set_llm(cfg, provider="ollama")

    def handler(req):
        if req.url.path == "/api/tags":
            return httpx.Response(200, json={"models": []})
        return httpx.Response(200, content=b'{"error": "pull model manifest: file does not exist"}\n')

    with pytest.raises(llm.LLMError, match="file does not exist"):
        llm.ensure_model(cfg, transport=mock(handler))


def test_ensure_model_ollama_not_running(cfg):
    set_llm(cfg, provider="ollama")

    def handler(req):
        raise httpx.ConnectError("refused")

    with pytest.raises(llm.LLMError, match="ollama serve"):
        llm.ensure_model(cfg, transport=mock(handler))


def test_ensure_model_openai_checks_models_endpoint(cfg):
    set_llm(cfg, provider="openai", base_url="http://localhost:1234/v1", model="m1")
    urls = []

    def handler(req):
        urls.append(str(req.url))
        return httpx.Response(200, json={"data": [{"id": "m1"}, {"id": "m2"}]})

    llm.ensure_model(cfg, transport=mock(handler))
    assert urls == ["http://localhost:1234/v1/models"]

    cfg.llm.model = "other"
    with pytest.raises(llm.LLMError, match="other"):
        llm.ensure_model(cfg, transport=mock(handler))


# --- keep_alive across one summarization (JOB-04 without reload thrash) ----------------------------


def test_keep_loaded_holds_model_then_unloads(cfg):
    set_llm(cfg, provider="ollama", model="qwen3:8b", keep_alive=0)
    seen, handler = ollama_ok()
    client = llm.make_client(cfg, transport=mock(handler))
    with llm.keep_loaded(client):
        client.chat(MSGS)
        client.chat(MSGS)
    client.chat(MSGS)  # outside the block: the configured value again
    urls = [str(r.url) for r in seen]
    bodies = [json.loads(r.content) for r in seen]
    assert urls == [
        "http://127.0.0.1:11434/api/chat",
        "http://127.0.0.1:11434/api/chat",
        "http://127.0.0.1:11434/api/generate",
        "http://127.0.0.1:11434/api/chat",
    ]
    assert [b["keep_alive"] for b in bodies] == [llm.HOLD_KEEP_ALIVE, llm.HOLD_KEEP_ALIVE, 0, 0]
    assert bodies[2] == {"model": "qwen3:8b", "keep_alive": 0}


def test_keep_loaded_respects_a_nonzero_keep_alive(cfg):
    set_llm(cfg, provider="ollama", keep_alive="10m")
    seen, handler = ollama_ok()
    client = llm.make_client(cfg, transport=mock(handler))
    with llm.keep_loaded(client):
        client.chat(MSGS)
    assert [json.loads(r.content)["keep_alive"] for r in seen] == ["10m"]  # no override, no unload call


def test_keep_loaded_unloads_even_on_error_and_ignores_unload_failure(cfg):
    set_llm(cfg, provider="ollama", keep_alive=0)
    urls = []

    def handler(req):
        urls.append(req.url.path)
        return httpx.Response(500, json={"error": "boom"})

    client = llm.make_client(cfg, transport=mock(handler))
    with pytest.raises(llm.LLMError), llm.keep_loaded(client):
        client.chat(MSGS)
    assert urls == ["/api/chat", "/api/generate"]
    assert client.keep_alive_override is None


def test_keep_loaded_is_noop_for_fake_and_openai(cfg):
    with llm.keep_loaded(llm.FakeClient(cfg)) as c:
        assert c.chat(MSGS)
    set_llm(cfg, provider="openai")
    with llm.keep_loaded(llm.make_client(cfg, transport=mock(lambda r: httpx.Response(200)))):
        pass


def test_summarize_session_map_reduce_keeps_model_loaded_then_unloads(repo, cfg, paths, make_session, monkeypatch):
    """Map-reduce over a long transcript: every chat call holds the model; one unload at the very end."""
    from voicevault.models import Segment
    from voicevault.summarize import summarize

    set_llm(cfg, provider="ollama", keep_alive=0, chunk_chars=800)
    session = make_session(repo, paths, seconds=600.0)
    segs = [Segment(start_ms=i * 5000, end_ms=i * 5000 + 4000, text=f"発言その{i}。" * 6) for i in range(100)]
    repo.replace_segments(session.id, segs)
    seen, handler = ollama_ok("### 要点\n- まとめ（[00:00:01]）")
    transport = mock(handler)
    real = llm.make_client
    monkeypatch.setattr(llm, "make_client", lambda c, **kw: real(c, transport=transport))
    summarize.summarize_session(cfg, repo, session.id)
    paths_ = [r.url.path for r in seen]
    assert paths_.count("/api/chat") >= 4  # several map calls + reduce + title
    assert paths_[-1] == "/api/generate" and paths_.count("/api/generate") == 1
    chat_bodies = [json.loads(r.content) for r in seen if r.url.path == "/api/chat"]
    assert all(b["keep_alive"] == llm.HOLD_KEEP_ALIVE for b in chat_bodies)
    assert json.loads(seen[-1].content)["keep_alive"] == 0
