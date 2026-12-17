"""httpx transport that tunnels LLM requests to Ollama on the Colab VM (design §13.5).

Owner: G2.

Each request becomes a JSON file (``{"method", "path", "headers", "body_b64"}``) written to a 0600
temp file under ``run/``, uploaded to ``llm/<id>.request.json`` (audit ``kind="llm_request"``) and
answered by ``vv_worker.http_proxy``, which forwards it to ``http://127.0.0.1:11434`` on the VM and
writes ``llm/<id>.response.json``. Prompts and replies only travel inside these files: nothing of
them appears in the exec code or its output (the Colab CLI history).

``summarize.llm.OllamaClient`` works unchanged on top of it (``POST /api/chat``, and
``POST /api/generate`` from ``release()``).
"""

from __future__ import annotations

import base64
import json
import os
import secrets
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import httpx

from voicevault.colab.errors import ColabError

if TYPE_CHECKING:
    from voicevault.colab.session import ColabSession

REMOTE_DIR = "llm"
CALL_MARGIN_SECONDS = 120.0  # exec / transfer overhead on top of the HTTP read timeout
DEFAULT_TIMEOUT_SECONDS = 3600.0
DROP_REQUEST_HEADERS = {"host", "content-length", "connection", "accept-encoding", "transfer-encoding"}
DROP_RESPONSE_HEADERS = {"content-length", "content-encoding", "transfer-encoding", "connection"}

MSG_OLLAMA_DOWN = (
    "Colab の VM 上の Ollama に接続できませんでした（ollama serve が止まった可能性があります）。"
    "もう一度処理してください。"
)


class ColabTransport(httpx.BaseTransport):
    """``httpx`` transport for clients talking to Ollama on the rented VM.

    Extra keyword arguments (beyond design §13.5):

    - ``fake``: ask ``http_proxy`` for its built-in fake Ollama answers (``llm.provider: fake``)
    - ``tmp_dir``: where the 0600 request/response temp files go (default ``session.paths.run``,
      else the system temp dir)
    - ``default_timeout``: call timeout when the request has no read timeout (default
      ``session.cfg.colab.exec_timeout_seconds``, else 3600 s)
    """

    def __init__(
        self,
        session: ColabSession,
        *,
        session_id: str | None = None,
        fake: bool = False,
        tmp_dir: Path | None = None,
        default_timeout: float | None = None,
    ) -> None:
        self.session = session
        self.session_id = session_id
        self.fake = fake
        if tmp_dir is None:
            paths = getattr(session, "paths", None)
            tmp_dir = getattr(paths, "run", None)
        self.tmp_dir = Path(tmp_dir) if tmp_dir is not None else None
        if default_timeout is None:
            cfg = getattr(session, "cfg", None)
            default_timeout = getattr(getattr(cfg, "colab", None), "exec_timeout_seconds", None)
        self.default_timeout = float(default_timeout or DEFAULT_TIMEOUT_SECONDS)
        self.requests = 0

    def _mkstemp(self, prefix: str) -> tuple[int, Path]:
        if self.tmp_dir is not None:
            self.tmp_dir.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix=prefix, suffix=".json", dir=self.tmp_dir)  # mode 0600
        return fd, Path(name)

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        """Request -> JSON file -> upload (audit kind="llm_request") -> call("http_proxy") -> download the response."""
        body = request.read()
        payload = {
            "method": request.method,
            "path": request.url.raw_path.decode("ascii"),
            "headers": [[k, v] for k, v in request.headers.multi_items() if k.lower() not in DROP_REQUEST_HEADERS],
            "body_b64": base64.b64encode(body).decode("ascii"),
        }
        rid = secrets.token_hex(8)
        req_rel = f"{REMOTE_DIR}/{rid}.request.json"
        resp_rel = f"{REMOTE_DIR}/{rid}.response.json"

        fd, tmp = self._mkstemp(".vv-llm-request-")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False)
            self.session.upload(tmp, req_rel, session_id=self.session_id, kind="llm_request")
        finally:
            tmp.unlink(missing_ok=True)
        self.requests += 1

        timeouts = request.extensions.get("timeout") or {}
        read_timeout = timeouts.get("read") if isinstance(timeouts, dict) else None
        call_timeout = float(read_timeout) + CALL_MARGIN_SECONDS if read_timeout else self.default_timeout
        result = self.session.call(
            "http_proxy",
            {"request": req_rel, "response": resp_rel, "timeout": read_timeout, "fake": self.fake},
            timeout=call_timeout,
            session_id=self.session_id,
        )
        error = result.get("error")
        if error == "timeout":
            raise httpx.ReadTimeout("Ollama on the Colab VM did not answer in time", request=request)
        if error == "connect":
            raise ColabError(MSG_OLLAMA_DOWN)

        fd, tmp = self._mkstemp(".vv-llm-response-")
        os.close(fd)
        try:
            self.session.download(resp_rel, tmp)
            data = json.loads(tmp.read_text(encoding="utf-8"))
        except ValueError as e:
            raise ColabError("Colab の VM から LLM の応答を読み取れませんでした。") from e
        finally:
            tmp.unlink(missing_ok=True)
        try:
            status = int(data["status"])
            headers = [(str(k), str(v)) for k, v in data.get("headers") or [] if k.lower() not in DROP_RESPONSE_HEADERS]
            content = base64.b64decode(data.get("body_b64") or "")
        except (KeyError, TypeError, ValueError) as e:
            raise ColabError("Colab の VM から LLM の応答を読み取れませんでした。") from e
        return httpx.Response(status, headers=headers, content=content, request=request)
