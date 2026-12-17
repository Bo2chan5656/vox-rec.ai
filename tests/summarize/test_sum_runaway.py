"""Runaway generation: output cap, sampling options, stop reasons, retry on truncation, collapse_repetition."""

from __future__ import annotations

import json
import logging

import httpx
import pytest

from voicevault.config import Config
from voicevault.summarize import llm
from voicevault.summarize import summarize as S
from voicevault.summarize.repetition import collapse_repetition, repeated_lines
from voicevault.summarize.templates import load_template

MSGS = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
LOOP = "- 同じ内容を繰り返しています（[00:00:01]）"


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(llm, "_sleep", lambda _s: None)


def set_llm(cfg, **kw):
    for k, v in kw.items():
        setattr(cfg.llm, k, v)
    return cfg


def ollama_script(replies):
    """MockTransport answering /api/chat with ``(content, done_reason)`` in turn; records the bodies."""
    bodies: list[dict] = []

    def handler(req: httpx.Request):
        if req.url.path == "/api/generate":
            return httpx.Response(200, json={})
        body = json.loads(req.content)
        bodies.append(body)
        content, reason = replies[min(len(bodies), len(replies)) - 1]
        return httpx.Response(
            200,
            json={
                "message": {"role": "assistant", "content": content},
                "done": True,
                "done_reason": reason,
                "eval_count": 4096 if reason == "length" else 120,
                "prompt_eval_count": 900,
            },
        )

    return bodies, httpx.MockTransport(handler)


def ollama_client(cfg, replies):
    set_llm(cfg, provider="ollama")
    bodies, transport = ollama_script(replies)
    return llm.OllamaClient(cfg, transport), bodies


def looping_reply(n=200):
    return "### 要点\n- 最初の要点（[00:00:01]）\n" + "\n".join([LOOP] * n) + "\n- 同じ内容を繰"


# --- config ------------------------------------------------------------------------------------------


def test_config_defaults():
    c = Config().llm
    assert c.temperature == 0.7 and c.max_output_tokens == 4096
    assert c.options == {"top_p": 0.8, "top_k": 20, "min_p": 0.0, "repeat_penalty": 1.05}
    assert isinstance(c.options["top_k"], int)


def test_config_default_yaml_matches_the_model():
    from importlib import resources

    from ruamel.yaml import YAML

    text = resources.files("voicevault.data").joinpath("config.default.yaml").read_text(encoding="utf-8")
    data = YAML(typ="safe").load(text)["llm"]
    c = Config().llm
    assert data["temperature"] == c.temperature
    assert data["max_output_tokens"] == c.max_output_tokens
    assert data["options"] == c.options


def test_old_config_without_new_keys_still_loads():
    c = Config.model_validate({"llm": {"temperature": 0.3, "num_ctx": 8192}}).llm
    assert c.temperature == 0.3 and c.max_output_tokens == 4096 and c.options["top_k"] == 20


# --- request bodies -------------------------------------------------------------------------------------


def test_ollama_body_has_cap_and_options(cfg):
    set_llm(cfg, provider="ollama", max_output_tokens=2048, options={"top_k": 40, "presence_penalty": 1.5})
    body = llm.OllamaClient(cfg).build_body(MSGS, None)
    assert body["options"] == {
        "num_ctx": cfg.llm.num_ctx,
        "num_predict": 2048,
        "temperature": cfg.llm.temperature,
        "top_k": 40,
        "presence_penalty": 1.5,
    }


def test_ollama_options_cannot_override_core_settings(cfg):
    set_llm(cfg, provider="ollama", options={"num_predict": -1, "num_ctx": 2048, "temperature": 0.0, "top_p": 0.9})
    opts = llm.OllamaClient(cfg).build_body(MSGS, None, options={"repeat_penalty": 1.2, "num_predict": -1})["options"]
    assert opts["num_predict"] == cfg.llm.max_output_tokens
    assert opts["num_ctx"] == cfg.llm.num_ctx and opts["temperature"] == cfg.llm.temperature
    assert opts["top_p"] == 0.9 and opts["repeat_penalty"] == 1.2


def test_ollama_reads_done_reason_and_tokens(cfg):
    client, _ = ollama_client(cfg, [("本文", "length")])
    assert client.chat(MSGS) == "本文"
    assert client.last_result == llm.ChatInfo(stop_reason="length", output_tokens=4096, prompt_tokens=900)
    assert client.last_result.truncated


def test_ollama_without_done_reason_is_not_truncated(cfg):
    set_llm(cfg, provider="ollama")
    t = httpx.MockTransport(lambda r: httpx.Response(200, json={"message": {"content": "ok"}}))
    client = llm.OllamaClient(cfg, t)
    assert client.chat(MSGS) == "ok" and not client.last_result.truncated


def test_openai_mapping(cfg):
    set_llm(
        cfg,
        provider="openai",
        base_url="http://localhost:1234/v1",
        max_output_tokens=1000,
        options={"top_p": 0.8, "top_k": 20, "min_p": 0.0, "repeat_penalty": 1.05, "presence_penalty": 1.0},
    )
    seen = []

    def handler(req):
        seen.append(json.loads(req.content))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "答え"}, "finish_reason": "length"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 1000},
            },
        )

    client = llm.OpenAIClient(cfg, httpx.MockTransport(handler))
    assert client.chat(MSGS, options={"repeat_penalty": 1.15}) == "答え"
    body = seen[0]
    assert body["max_tokens"] == 1000 and body["top_p"] == 0.8 and body["presence_penalty"] == 1.0
    for ignored in ("top_k", "min_p", "repeat_penalty", "options"):
        assert ignored not in body
    assert client.last_result == llm.ChatInfo(stop_reason="length", output_tokens=1000, prompt_tokens=10)


def test_openai_normal_stop(cfg):
    set_llm(cfg, provider="openai")
    t = httpx.MockTransport(
        lambda r: httpx.Response(200, json={"choices": [{"message": {"content": "x"}, "finish_reason": "stop"}]})
    )
    client = llm.OpenAIClient(cfg, t)
    assert client.chat(MSGS) == "x" and client.last_result.stop_reason == "stop"
    assert not client.last_result.truncated


# --- guarded_chat: retry on truncation ---------------------------------------------------------------


def test_truncation_is_retried_with_adjusted_params(cfg, caplog):
    set_llm(cfg, temperature=0.7, options={"top_p": 0.8, "repeat_penalty": 1.05})
    client, bodies = ollama_client(cfg, [(looping_reply(), "length"), ("### 要点\n- 正常な要約", "stop")])
    with caplog.at_level(logging.DEBUG, logger="voicevault.summarize"):
        out = S.guarded_chat(client, MSGS, cfg, "map 2/5")
    assert out == "### 要点\n- 正常な要約"
    assert len(bodies) == 2
    first, retry = bodies[0]["options"], bodies[1]["options"]
    assert first["temperature"] == 0.7 and first["repeat_penalty"] == 1.05
    assert retry["temperature"] == pytest.approx(0.9) and retry["repeat_penalty"] == 1.15
    assert retry["num_predict"] == cfg.llm.max_output_tokens and retry["top_p"] == 0.8
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1 and "map 2/5" in warnings[0] and "output cap" in warnings[0]
    debug = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG]
    assert any("stop reason length" in m and "4096 output tokens" in m for m in debug)
    # no prompt / reply text in the logs
    assert not any("同じ内容" in r.getMessage() or "正常な要約" in r.getMessage() for r in caplog.records)


def test_retry_temperature_is_capped_at_one(cfg):
    set_llm(cfg, temperature=0.95, options={"repeat_penalty": 1.3})
    client, bodies = ollama_client(cfg, [("a", "length"), ("b", "stop")])
    assert S.guarded_chat(client, MSGS, cfg, "reduce") == "b"
    assert bodies[1]["options"]["temperature"] == 1.0
    assert bodies[1]["options"]["repeat_penalty"] == 1.3  # never weaker than the configured penalty


def test_double_truncation_returns_cleaned_text(cfg, caplog):
    worse = looping_reply(300)
    better = "### 要点\n- 要点A\n- 要点B\n" + "\n".join(["- 要点C"] * 20)
    client, bodies = ollama_client(cfg, [(worse, "length"), (better, "length")])
    with caplog.at_level(logging.WARNING, logger="voicevault.summarize"):
        out = S.guarded_chat(client, MSGS, cfg, "reduce")
    assert len(bodies) == 2
    assert out == "### 要点\n- 要点A\n- 要点B\n- 要点C"
    msgs = [r.getMessage() for r in caplog.records]
    assert len(msgs) == 2 and all("reduce" in m for m in msgs) and "retry was cut" in msgs[1]


def test_double_truncation_prefers_the_less_repetitive_first_reply(cfg):
    first = "### 要点\n- 要点A\n- 要点B\n- 要点C\n- 要点D"
    client, _ = ollama_client(cfg, [(first, "length"), (looping_reply(), "length")])
    assert S.guarded_chat(client, MSGS, cfg, "map 1/2") == first


def test_truncated_with_no_text_left_is_retried(cfg):
    client, bodies = ollama_client(cfg, [("<think>" + "考え中" * 100, "length"), ("### 要点\n- ok", "stop")])
    assert S.guarded_chat(client, MSGS, cfg, "single") == "### 要点\n- ok"
    assert len(bodies) == 2


def test_truncated_twice_with_no_text_is_an_error(cfg):
    client, _ = ollama_client(cfg, [("<think>loop", "length")])
    with pytest.raises(llm.LLMError, match="max_output_tokens"):
        S.guarded_chat(client, MSGS, cfg, "single")


def test_failed_retry_falls_back_to_the_cleaned_first_reply(cfg):
    set_llm(cfg, provider="ollama")
    n = {"calls": 0}

    def handler(req):
        n["calls"] += 1
        if n["calls"] == 1:
            return httpx.Response(200, json={"message": {"content": looping_reply(5)}, "done_reason": "length"})
        return httpx.Response(500, json={"error": "boom"})

    client = llm.OllamaClient(cfg, httpx.MockTransport(handler))
    out = S.guarded_chat(client, MSGS, cfg, "map 1/1")
    assert out == "### 要点\n- 最初の要点（[00:00:01]）\n" + LOOP


def test_normal_reply_is_not_retried(cfg):
    client, bodies = ollama_client(cfg, [("### 要点\n- a\n- b", "stop")])
    assert S.guarded_chat(client, MSGS, cfg, "single") == "### 要点\n- a\n- b"
    assert len(bodies) == 1


def test_summary_with_truncated_map_and_reduce_completes(repo, cfg, paths, make_session, monkeypatch):
    """Map-reduce where every call is cut by the cap: the summary is still stored (cleaned)."""
    from voicevault.models import Segment

    set_llm(cfg, provider="ollama", chunk_chars=800)
    session = make_session(repo, paths, seconds=600.0)
    segs = [Segment(start_ms=i * 5000, end_ms=i * 5000 + 4000, text=f"発言その{i}。" * 6) for i in range(60)]
    repo.replace_segments(session.id, segs)
    bodies, transport = ollama_script([(looping_reply(50), "length")])
    real = llm.make_client
    monkeypatch.setattr(llm, "make_client", lambda c, **kw: real(c, transport=transport))
    summary = S.summarize_session(cfg, repo, session.id)
    assert summary.markdown.count("同じ内容を繰り返しています") == 1
    assert len(bodies) % 2 == 0  # every call was retried once
    assert all(b["options"]["num_predict"] == 4096 for b in bodies)


def test_scripted_clients_without_last_result_work(cfg):
    class Plain:
        def chat(self, messages, *, temperature=None, options=None):
            return "- a\n- a\n- b"

    assert S.guarded_chat(Plain(), MSGS, cfg, "single") == "- a\n- b"


def test_title_uses_the_guard(cfg):
    client, bodies = ollama_client(cfg, [("定例会議" * 50, "length"), ("定例会議のまとめ", "stop")])
    assert S.make_title(client, "### 要点\n- x", cfg) == "定例会議のまとめ"
    assert len(bodies) == 2


def test_summarizer_passes_step_names(cfg, caplog):
    client, _ = ollama_client(cfg, [("x", "length")])
    tpl = load_template(cfg, "general")
    s = S.Summarizer(client, cfg, tpl, {"date": "d", "duration": "1分", "speakers": "a"})
    with caplog.at_level(logging.WARNING, logger="voicevault.summarize"):
        s.run("[00:00:01] a: 短い")
    assert any("LLM single:" in r.getMessage() for r in caplog.records)


# --- collapse_repetition ----------------------------------------------------------------------------------


def test_collapse_consecutive_duplicate_lines():
    assert collapse_repetition("- a\n- a\n- a\n- b") == "- a\n- b"
    assert collapse_repetition("- a\n\n- a\n\n- b") == "- a\n\n- b"


def test_collapse_looping_tail_block():
    text = "### 要点\n- 始まり\n" + "- X について\n- Y について\n" * 30 + "- X について"
    assert collapse_repetition(text) == "### 要点\n- 始まり\n- X について\n- Y について"


def test_collapse_tail_block_cut_mid_line():
    text = "### 要点\n- 始まり\n" + "- X について話した\n- Y について話した\n" * 10 + "- X につ"
    assert collapse_repetition(text) == "### 要点\n- 始まり\n- X について話した\n- Y について話した"


def test_collapse_phrase_loop_inside_the_last_line():
    text = "### 要点\n- 決定：" + "次回も同じ方針で進める。" * 40 + "次回も同"
    assert collapse_repetition(text) == "### 要点\n- 決定：次回も同じ方針で進める。"


@pytest.mark.parametrize(
    "md",
    [
        "### 要点\n- 予算を確認した（[00:01:00] 田中）\n- 日程を決めた（[00:02:00] 佐藤）\n\n"
        "### 決定事項\n- 来週までに見積もり",
        "| 項目 | 担当 | 期限 |\n|---|---|---|\n| 見積もり | 田中 | 来週 |\n| 資料 | 佐藤 | 月末 |",
        "| a | b |\n|---|---|\n| - | - |\n| - | - |",
        "### A\n\n### B\n\n- x\n\n---\n\n---\n",
        "```\nx\nx\n```",
        "- 1. はい\n- 2. はい\n- 3. はい",
        "ーーーーーーーーーーーーーーーーーーーーーーーーーーーーーーーー",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
        "### 要点\n- 次回\n- 次回の会議は月曜日",
        "### 要点\n- A\n- B\n\n### メモ\n- A\n- B\n",
    ],
)
def test_collapse_leaves_normal_markdown_alone(md):
    assert collapse_repetition(md) == md


def test_repeated_lines_counts_duplicates():
    assert repeated_lines("- a\n- b\n- a\n- a\n|---|\n|---|") == 2
    assert repeated_lines("") == 0
