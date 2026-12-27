"""Request guards: loopback Host only (DNS rebinding), custom header on writes (CSRF), response headers."""

from __future__ import annotations

from urllib.parse import urlsplit

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import PlainTextResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

ALLOWED_HOSTNAMES = frozenset({"127.0.0.1", "localhost", "[::1]"})
SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
CSRF_HEADER = "x-voicevault"

# blob: only for media: the trim editor plays a chosen file before it is uploaded (design §23).
CSP = (
    "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; media-src 'self' blob:; "
    "connect-src 'self'; manifest-src 'self'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'"
)
RESPONSE_HEADERS = {
    "content-security-policy": CSP,
    "x-content-type-options": "nosniff",
    "x-frame-options": "DENY",
    "referrer-policy": "no-referrer",
}


def split_hostname(host: str) -> tuple[str, str] | None:
    """``"host:port"`` -> (lowercased host, port). None if malformed. IPv6 literals keep their brackets."""
    host = host.strip().lower()
    if host.startswith("["):
        end = host.find("]")
        if end < 0:
            return None
        name, rest = host[: end + 1], host[end + 1 :]
        if rest == "":
            return name, ""
        if rest.startswith(":") and rest[1:].isdigit():
            return name, rest[1:]
        return None
    if ":" in host:
        name, _, port = host.rpartition(":")
        if not port.isdigit():
            return None
        return name, port
    return host, ""


def is_allowed_host(host: str | None) -> bool:
    if not host:
        return False
    parts = split_hostname(host)
    return parts is not None and parts[0] in ALLOWED_HOSTNAMES


def is_allowed_origin(origin: str) -> bool:
    try:
        netloc = urlsplit(origin).netloc
    except ValueError:
        return False
    return is_allowed_host(netloc)


class SecurityMiddleware:
    """Pure ASGI middleware (does not buffer streaming/file responses)."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        if not is_allowed_host(headers.get("host")):
            await PlainTextResponse("不正な Host ヘッダーです。", status_code=400)(scope, receive, send)
            return
        if scope["method"] not in SAFE_METHODS:
            origin = headers.get("origin")
            if headers.get(CSRF_HEADER) != "1" or (origin is not None and not is_allowed_origin(origin)):
                await PlainTextResponse(
                    "リクエストを拒否しました（X-VoiceVault ヘッダーが必要です）。", status_code=403
                )(scope, receive, send)
                return

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                h = MutableHeaders(scope=message)
                for k, v in RESPONSE_HEADERS.items():
                    h.setdefault(k, v)
            await send(message)

        await self.app(scope, receive, send_with_headers)
