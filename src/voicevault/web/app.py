"""FastAPI web UI (owner: F; design §9). Templates in web/templates, assets in web/static (no CDN).

Binding is the CLI's job (``voicevault ui`` refuses a non-loopback host); this module additionally
rejects foreign Host headers and cross-site writes (see :mod:`voicevault.web.security`).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from fastapi import FastAPI, Request
from fastapi.exception_handlers import http_exception_handler
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.exceptions import HTTPException as StarletteHTTPException

from voicevault import __version__
from voicevault.paths import Paths
from voicevault.web import api, categories, colab_usage, pages, qa_api, queue_api, template_editor
from voicevault.web.render import fmt_datetime, fmt_duration, fmt_timestamp
from voicevault.web.security import SecurityMiddleware

if TYPE_CHECKING:
    from voicevault.config import Config

WEB_DIR = Path(__file__).resolve().parent
STATIC_DIR = WEB_DIR / "static"


def asset_url(name: str) -> str:
    """``/static/<name>?v=<mtime>``: a changed file gets a new URL, so browsers never keep running an old
    script or stylesheet after an update (without ``Cache-Control`` they guess a freshness of up to a day)."""
    try:
        version = f"{(STATIC_DIR / name).stat().st_mtime_ns:x}"
    except OSError:
        return f"/static/{name}"
    return f"/static/{name}?v={version}"


class RevalidatedStaticFiles(StaticFiles):
    """Static files with ``Cache-Control: no-cache``: browsers revalidate (a cheap 304 on localhost)."""

    async def get_response(self, path: str, scope):  # noqa: ANN001, ANN201
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


def create_app(cfg: Config) -> FastAPI:
    app = FastAPI(title="VoiceVault", version=__version__, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.cfg = cfg
    app.state.paths = Paths.from_config(cfg).ensure()

    templates = Jinja2Templates(directory=str(WEB_DIR / "templates"))  # autoescape is on for .html
    templates.env.filters["duration"] = fmt_duration
    templates.env.filters["timestamp"] = fmt_timestamp
    templates.env.filters["datetime"] = fmt_datetime
    templates.env.globals["asset"] = asset_url
    app.state.templates = templates

    @app.exception_handler(NotImplementedError)
    async def _not_implemented(request: Request, exc: NotImplementedError) -> JSONResponse:
        return JSONResponse({"detail": "この機能はまだ実装されていません。"}, status_code=501)

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(request: Request, exc: StarletteHTTPException):  # noqa: ANN202
        if request.url.path.startswith("/api/"):
            return await http_exception_handler(request, exc)
        if exc.status_code == 404:
            message = "ページが見つかりません。"
        else:
            message = exc.detail if isinstance(exc.detail, str) else "エラーが発生しました。"
        return templates.TemplateResponse(
            request, "error.html", {"status": exc.status_code, "message": message}, status_code=exc.status_code
        )

    app.include_router(api.router)
    app.include_router(categories.router)
    app.include_router(colab_usage.router)
    app.include_router(qa_api.router)
    app.include_router(queue_api.router)
    app.include_router(template_editor.router)
    app.include_router(pages.router)
    app.mount("/static", RevalidatedStaticFiles(directory=str(STATIC_DIR)), name="static")
    app.add_middleware(SecurityMiddleware)
    return app
