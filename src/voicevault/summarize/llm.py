"""LLM client: Ollama native API, OpenAI-compatible API, and a deterministic fake (owner: D2; design §9, SUM-01).

Providers (``cfg.llm.provider``):

- ``ollama``: ``POST {root}/api/chat`` (``stream: false``, ``think: false``, ``keep_alive``,
  ``options``: ``num_ctx``, ``num_predict`` (= ``llm.max_output_tokens``), ``temperature`` and the
  sampling options of ``llm.options``). ``root`` is ``base_url`` without a trailing ``/v1``.
  The native API is used because the OpenAI-compatible endpoint cannot set ``num_ctx``
  (Ollama would silently truncate long prompts to its default context) or ``keep_alive``.
  Inside :func:`keep_loaded` (one summarization = map calls + reduce + title) a configured
  ``keep_alive: 0`` is replaced by :data:`HOLD_KEEP_ALIVE` so the model is not reloaded for every
  call, and the model is unloaded explicitly at the end (JOB-04: memory is freed after the step).
- ``openai``: ``POST {base_url}/chat/completions`` with an optional bearer token from the
  environment variable named by ``api_key_env`` (LM Studio, llama.cpp server, vLLM, ...).
  ``max_tokens`` = ``llm.max_output_tokens``; of ``llm.options`` only :data:`OPENAI_OPTIONS` are sent.
- ``auto``: ``GET {root}/api/version`` works -> ``ollama``, otherwise ``openai``.
- ``fake``: deterministic Markdown built from the prompt (tests / E2E, no model needed).

After each ``chat`` the HTTP clients set ``last_result`` (:class:`ChatInfo`: stop reason and token
counts), so the summarizer can tell a reply cut by the output cap (``truncated``) from a normal one.

``<think>...</think>`` blocks are always stripped from replies. Error messages are Japanese and say
what to do. Prompt/reply text is never logged above DEBUG.
"""

from __future__ import annotations

import logging
import os
import re
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

import httpx

if TYPE_CHECKING:
    from voicevault.config import Config

log = logging.getLogger("voicevault.summarize.llm")

CONNECT_RETRIES = 2  # retries after the first attempt (3 attempts in total)
RETRY_DELAY_SECONDS = 1.5
DETECT_TIMEOUT_SECONDS = 2.0
TITLE_TASK_TAG = "【タイトル生成】"
"""The title prompt starts with this tag; the fake client uses it to answer title requests."""

OPENAI_OPTIONS = ("top_p", "presence_penalty", "frequency_penalty", "seed")
"""``llm.options`` keys the OpenAI-compatible provider sends (others are Ollama-only and ignored)."""
CORE_OPTIONS = ("num_ctx", "num_predict", "temperature")
"""Ollama options set from dedicated config fields; ``llm.options`` / overrides cannot change them."""

HOLD_KEEP_ALIVE = "2m"
"""keep_alive used between the calls of one summarization when the configured value is 0."""

_TRANSIENT = (httpx.ConnectError, httpx.ConnectTimeout, httpx.RemoteProtocolError)
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.S | re.I)
_TS_LINE = re.compile(r"^\[(\d{2}:\d{2}:\d{2})\]\s*(.*)")
_NOTE_BULLET = re.compile(r"^\s*[-*] .*（\[\d{2}:\d{2}:\d{2}\]")
_SOURCE_TAIL = re.compile(r"（\[\d{2}:\d{2}:\d{2}\].*$")

_sleep = time.sleep  # replaced in tests


class LLMError(RuntimeError):
    """LLM call failed. The message is Japanese and tells the user what to do."""


@dataclass
class ChatInfo:
    """What the server said about the last reply (no text)."""

    stop_reason: str | None = None  # Ollama ``done_reason`` / OpenAI ``finish_reason``
    output_tokens: int | None = None
    prompt_tokens: int | None = None

    @property
    def truncated(self) -> bool:
        """The reply was cut by the output cap (``max_output_tokens``)."""
        return self.stop_reason == "length"


class LLMClient(Protocol):
    def chat(
        self, messages: list[dict], *, temperature: float | None = None, options: dict[str, Any] | None = None
    ) -> str:
        """``options`` overrides sampling options for this call (e.g. ``repeat_penalty`` on a retry)."""
        ...


def _int_or_none(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def strip_think(text: str) -> str:
    """Remove ``<think>`` reasoning (closed blocks, an unclosed trailing block, a stray ``</think>``)."""
    text = _THINK_BLOCK.sub("", text)
    low = text.lower()
    if "<think>" in low:  # unclosed: the reply was cut inside the reasoning
        text = text[: low.index("<think>")]
    elif "</think>" in low:  # closing tag only: reasoning came without an opening tag
        text = text[low.rindex("</think>") + len("</think>") :]
    return text.strip()


def ollama_root(base_url: str) -> str:
    """``http://127.0.0.1:11434/v1`` -> ``http://127.0.0.1:11434``."""
    root = base_url.strip().rstrip("/")
    if root.endswith("/v1"):
        root = root[: -len("/v1")]
    return root.rstrip("/")


def _timeout(cfg: Config) -> httpx.Timeout:
    return httpx.Timeout(cfg.llm.timeout_seconds, connect=10.0)


def _error_text(resp: httpx.Response) -> str:
    try:
        data = resp.json()
        if isinstance(data, dict):
            err = data.get("error")
            if isinstance(err, dict):
                err = err.get("message")
            if err:
                return str(err)
    except ValueError:
        pass
    return resp.text.strip()[:300]


def resolve_provider(cfg: Config, *, transport: httpx.BaseTransport | None = None) -> str:
    """``auto`` -> ``ollama`` when ``{root}/api/version`` answers, else ``openai``."""
    provider = cfg.llm.provider
    if provider != "auto":
        return provider
    try:
        with httpx.Client(transport=transport, timeout=DETECT_TIMEOUT_SECONDS) as c:
            resp = c.get(f"{ollama_root(cfg.llm.base_url)}/api/version")
        if resp.status_code == 200:
            return "ollama"
    except httpx.HTTPError:
        pass
    return "openai"


class _HttpLLM:
    """Shared HTTP plumbing: retries on connection errors and Japanese error messages."""

    provider = ""

    def __init__(self, cfg: Config, transport: httpx.BaseTransport | None = None) -> None:
        self.cfg = cfg
        self.transport = transport
        self.last_result: ChatInfo | None = None

    # --- subclass hooks ---
    def _connect_error(self, url: str) -> str:
        raise NotImplementedError

    def _model_missing(self) -> str:
        raise NotImplementedError

    def _headers(self) -> dict[str, str]:
        return {}

    def _post(self, url: str, body: dict[str, Any]) -> httpx.Response:
        last: Exception | None = None
        for attempt in range(CONNECT_RETRIES + 1):
            try:
                with httpx.Client(transport=self.transport, timeout=_timeout(self.cfg)) as c:
                    return c.post(url, json=body, headers=self._headers())
            except _TRANSIENT as e:
                last = e
                log.warning("LLM connection failed (attempt %d/%d): %s", attempt + 1, CONNECT_RETRIES + 1, e)
                if attempt < CONNECT_RETRIES:
                    _sleep(RETRY_DELAY_SECONDS * (attempt + 1))
            except httpx.TimeoutException as e:
                raise LLMError(
                    f"LLM の応答が {self.cfg.llm.timeout_seconds:.0f} 秒以内に返りませんでした。"
                    "設定 llm.timeout_seconds を増やすか、小さいモデルを使ってください。"
                ) from e
            except httpx.HTTPError as e:
                raise LLMError(f"LLM との通信に失敗しました: {e}") from e
        raise LLMError(self._connect_error(url)) from last

    def _check(self, resp: httpx.Response) -> None:
        if resp.status_code < 400:
            return
        text = _error_text(resp)
        if resp.status_code == 404 and ("model" in text.lower() or not text):
            raise LLMError(self._model_missing())
        raise LLMError(f"LLM がエラーを返しました（HTTP {resp.status_code}）: {text}")


def _is_zero(value: int | str) -> bool:
    return str(value).strip().lower() in ("0", "0s", "0m", "0h")


class OllamaClient(_HttpLLM):
    provider = "ollama"

    def __init__(self, cfg: Config, transport: httpx.BaseTransport | None = None) -> None:
        super().__init__(cfg, transport)
        self.root = ollama_root(cfg.llm.base_url)
        self.keep_alive_override: int | str | None = None

    def hold(self) -> None:
        """Keep the model loaded between calls (only when the configured keep_alive is 0)."""
        if _is_zero(self.cfg.llm.keep_alive):
            self.keep_alive_override = HOLD_KEEP_ALIVE

    def release(self) -> None:
        """End of a :meth:`hold`: unload the model now (``POST /api/generate`` with ``keep_alive: 0``).

        Best effort: a failure is only logged (Ollama unloads it anyway after HOLD_KEEP_ALIVE).
        """
        if self.keep_alive_override is None:
            return
        self.keep_alive_override = None
        try:
            with httpx.Client(transport=self.transport, timeout=httpx.Timeout(30.0, connect=5.0)) as c:
                resp = c.post(
                    f"{self.root}/api/generate",
                    json={"model": self.cfg.llm.model, "keep_alive": self.cfg.llm.keep_alive},
                )
            if resp.status_code >= 400:
                log.warning("unloading the Ollama model failed: HTTP %s", resp.status_code)
        except httpx.HTTPError as e:
            log.warning("unloading the Ollama model failed: %s", e)

    def _connect_error(self, url: str) -> str:
        return (
            f"Ollama に接続できません（{self.root}）。Ollama アプリを起動するか、"
            "ターミナルで `ollama serve` を実行してから、もう一度試してください。"
        )

    def _model_missing(self) -> str:
        m = self.cfg.llm.model
        return (
            f"モデル「{m}」が Ollama にありません。"
            f"`voicevault models pull llm` または `ollama pull {m}` を実行してください。"
        )

    def build_body(
        self,
        messages: list[dict],
        temperature: float | None,
        *,
        think: bool = False,
        options: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        llm = self.cfg.llm
        opts: dict[str, Any] = {k: v for k, v in {**llm.options, **(options or {})}.items() if k not in CORE_OPTIONS}
        opts.update(
            num_ctx=llm.num_ctx,
            num_predict=llm.max_output_tokens,
            temperature=llm.temperature if temperature is None else temperature,
        )
        body: dict[str, Any] = {
            "model": llm.model,
            "messages": messages,
            "stream": False,
            "keep_alive": llm.keep_alive if self.keep_alive_override is None else self.keep_alive_override,
            "options": opts,
        }
        body["think"] = think
        return body

    def chat(
        self, messages: list[dict], *, temperature: float | None = None, options: dict[str, Any] | None = None
    ) -> str:
        self.last_result = None
        url = f"{self.root}/api/chat"
        body = self.build_body(messages, temperature, options=options)
        resp = self._post(url, body)
        if resp.status_code == 400 and "think" in _error_text(resp).lower():
            # An older Ollama or a model that rejects the think flag: retry without it.
            body.pop("think", None)
            resp = self._post(url, body)
        self._check(resp)
        try:
            data = resp.json()
        except ValueError as e:
            raise LLMError("Ollama の応答を読み取れませんでした（JSON ではありません）。") from e
        if isinstance(data, dict) and data.get("error"):
            raise LLMError(f"Ollama がエラーを返しました: {data['error']}")
        if isinstance(data, dict):
            reason = data.get("done_reason")
            self.last_result = ChatInfo(
                stop_reason=str(reason) if reason else None,
                output_tokens=_int_or_none(data.get("eval_count")),
                prompt_tokens=_int_or_none(data.get("prompt_eval_count")),
            )
        try:
            content = data["message"]["content"]
        except (KeyError, TypeError) as e:
            raise LLMError("Ollama の応答に本文がありませんでした。") from e
        return _finish(content)


class OpenAIClient(_HttpLLM):
    provider = "openai"

    def __init__(self, cfg: Config, transport: httpx.BaseTransport | None = None) -> None:
        super().__init__(cfg, transport)
        self.base = cfg.llm.base_url.rstrip("/")

    def _headers(self) -> dict[str, str]:
        env = self.cfg.llm.api_key_env
        key = os.environ.get(env) if env else None
        return {"Authorization": f"Bearer {key}"} if key else {}

    def _connect_error(self, url: str) -> str:
        return (
            f"LLM サーバーに接続できません（{self.base}）。サーバーが起動しているか、"
            "設定 llm.base_url が正しいか確認してください。"
        )

    def _model_missing(self) -> str:
        return (
            f"モデル「{self.cfg.llm.model}」がサーバーにありません。"
            "サーバー側でモデルを読み込むか、設定 llm.model を確認してください。"
        )

    def build_body(
        self, messages: list[dict], temperature: float | None, *, options: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        llm = self.cfg.llm
        body: dict[str, Any] = {
            "model": llm.model,
            "messages": messages,
            "stream": False,
            "temperature": llm.temperature if temperature is None else temperature,
            "max_tokens": llm.max_output_tokens,
        }
        merged = {**llm.options, **(options or {})}
        body.update({k: merged[k] for k in OPENAI_OPTIONS if k in merged})
        return body

    def chat(
        self, messages: list[dict], *, temperature: float | None = None, options: dict[str, Any] | None = None
    ) -> str:
        self.last_result = None
        resp = self._post(f"{self.base}/chat/completions", self.build_body(messages, temperature, options=options))
        self._check(resp)
        try:
            data = resp.json()
            choice = data["choices"][0]
            usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
            reason = choice.get("finish_reason")
            self.last_result = ChatInfo(
                stop_reason=str(reason) if reason else None,
                output_tokens=_int_or_none(usage.get("completion_tokens")),
                prompt_tokens=_int_or_none(usage.get("prompt_tokens")),
            )
            content = choice["message"]["content"]
        except (KeyError, IndexError, TypeError, ValueError, AttributeError) as e:
            raise LLMError("LLM の応答に本文がありませんでした。") from e
        return _finish(content)


def _finish(content: Any) -> str:
    text = strip_think(content if isinstance(content, str) else "")
    if not text:
        raise LLMError(
            "LLM の応答が空でした。モデルが思考だけで終わった可能性があります。"
            "別のモデルを試すか、もう一度実行してください。"
        )
    return text


class FakeClient:
    """Deterministic stand-in: Markdown bullets built from the ``[HH:MM:SS]`` lines of the last user message."""

    provider = "fake"
    MAX_BULLETS = 8

    def __init__(self, cfg: Config | None = None) -> None:
        self.calls: list[list[dict]] = []
        self.last_result: ChatInfo | None = None

    def chat(
        self, messages: list[dict], *, temperature: float | None = None, options: dict[str, Any] | None = None
    ) -> str:
        self.calls.append(messages)
        self.last_result = ChatInfo(stop_reason="stop")
        system = next((m["content"] for m in messages if m["role"] == "system"), "")
        user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        if system.startswith(TITLE_TASK_TAG):
            for ln in user.splitlines():
                if ln.lstrip().startswith("- "):
                    head = _SOURCE_TAIL.sub("", ln.lstrip()[2:]).strip()
                    if head:
                        return "テスト: " + head[:15]
            return "テスト要約"
        bullets: list[str] = []
        n_lines = 0
        for ln in user.splitlines():
            m = _TS_LINE.match(ln)
            if m:  # transcript line "[HH:MM:SS] speaker: text"
                n_lines += 1
                ts, text = m.group(1), m.group(2).strip()
                speaker, sep, body = text.partition(": ")
                if sep and len(speaker) <= 20:
                    bullets.append(f"- {body[:60]}（[{ts}] {speaker}）")
                else:
                    bullets.append(f"- {text[:60]}（[{ts}]）")
            elif _NOTE_BULLET.match(ln):  # partial note that already carries its source
                n_lines += 1
                bullets.append(ln.strip())
        out = [
            "### 要点",
            *bullets[: self.MAX_BULLETS],
            "",
            "### メモ",
            f"- 入力 {len(user)} 文字、{n_lines} 行（fake LLM）",
        ]
        return "\n".join(out)


@contextmanager
def keep_loaded(client: LLMClient) -> Iterator[LLMClient]:
    """Group several ``chat`` calls (map-reduce + title): the model stays loaded between them and is
    unloaded when the block ends. A no-op for clients without ``hold``/``release`` (OpenAI-compatible, fake)."""
    hold = getattr(client, "hold", None)
    release = getattr(client, "release", None)
    if hold is None or release is None:
        yield client
        return
    hold()
    try:
        yield client
    finally:
        release()


def make_client(cfg: Config, *, transport: httpx.BaseTransport | None = None) -> LLMClient:
    """Build the client for ``cfg.llm.provider``. ``transport`` is for tests (``httpx.MockTransport``)."""
    provider = resolve_provider(cfg, transport=transport)
    if provider == "fake":
        return FakeClient(cfg)
    if provider == "ollama":
        return OllamaClient(cfg, transport)
    return OpenAIClient(cfg, transport)


def _model_present(wanted: str, names: list[str]) -> bool:
    if wanted in names:
        return True
    return ":" not in wanted and f"{wanted}:latest" in names


def ensure_model(cfg: Config, *, transport: httpx.BaseTransport | None = None) -> None:
    """Make sure ``cfg.llm.model`` is available: pull it with Ollama if missing (progress on stderr).

    ``openai`` providers can only be checked (``GET /models``); ``fake`` is a no-op.
    """
    provider = resolve_provider(cfg, transport=transport)
    if provider == "fake":
        return
    model = cfg.llm.model
    if provider == "ollama":
        _ensure_ollama(cfg, model, transport)
        return
    client = OpenAIClient(cfg, transport)
    try:
        with httpx.Client(transport=transport, timeout=_timeout(cfg)) as c:
            resp = c.get(f"{client.base}/models", headers=client._headers())
    except httpx.HTTPError as e:
        raise LLMError(client._connect_error(client.base)) from e
    if resp.status_code != 200:
        log.warning("GET /models returned HTTP %s; skipping the model check", resp.status_code)
        return
    try:
        ids = [m.get("id", "") for m in resp.json().get("data", [])]
    except (ValueError, AttributeError):
        return
    if ids and model not in ids:
        raise LLMError(client._model_missing() + f"（利用可能: {', '.join(ids[:10])}）")


def _ensure_ollama(cfg: Config, model: str, transport: httpx.BaseTransport | None) -> None:
    client = OllamaClient(cfg, transport)
    try:
        with httpx.Client(transport=transport, timeout=_timeout(cfg)) as c:
            resp = c.get(f"{client.root}/api/tags")
    except httpx.HTTPError as e:
        raise LLMError(client._connect_error(client.root)) from e
    if resp.status_code != 200:
        raise LLMError(f"Ollama がエラーを返しました（HTTP {resp.status_code}）: {_error_text(resp)}")
    names = [m.get("name") or m.get("model") or "" for m in resp.json().get("models", [])]
    if _model_present(model, names):
        return
    _pull_ollama(cfg, client.root, model, transport)


def _pull_ollama(cfg: Config, root: str, model: str, transport: httpx.BaseTransport | None) -> None:
    import json

    sys.stderr.write(f"モデル「{model}」をダウンロードします（Ollama）。\n")
    last_status = ""
    last_pct = -1
    try:
        timeout = httpx.Timeout(None, connect=10.0)
        with httpx.Client(transport=transport, timeout=timeout) as c:
            with c.stream("POST", f"{root}/api/pull", json={"model": model, "stream": True}) as resp:
                if resp.status_code != 200:
                    resp.read()
                    raise LLMError(f"モデル「{model}」をダウンロードできませんでした: {_error_text(resp)}")
                for raw in resp.iter_lines():
                    if not raw.strip():
                        continue
                    try:
                        ev = json.loads(raw)
                    except ValueError:
                        continue
                    if ev.get("error"):
                        raise LLMError(f"モデル「{model}」をダウンロードできませんでした: {ev['error']}")
                    status = str(ev.get("status", ""))
                    total, done = ev.get("total"), ev.get("completed")
                    if total and done is not None:
                        pct = int(done * 100 / total)
                        if pct != last_pct and (pct % 5 == 0 or pct == 100):
                            sys.stderr.write(f"\r  {status} {pct}%   ")
                            last_pct = pct
                    elif status and status != last_status:
                        sys.stderr.write(f"\n  {status}")
                    last_status = status
    except httpx.HTTPError as e:
        raise LLMError(OllamaClient(cfg, transport)._connect_error(root)) from e
    sys.stderr.write("\n")
