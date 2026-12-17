"""CLI: ``ui [--port] [--no-browser]`` (owner: F). Serves the web UI on loopback only (SEC-03)."""

from __future__ import annotations

import ipaddress
import threading
import webbrowser
from typing import Annotated

import typer

from voicevault.cli._common import load_cfg


def is_loopback_host(host: str) -> bool:
    """True for ``localhost`` and loopback IP literals (127.0.0.0/8, ::1)."""
    host = host.strip().strip("[]").lower()
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _url_host(host: str) -> str:
    return f"[{host}]" if ":" in host and not host.startswith("[") else host


def _open_browser_later(url: str, delay: float = 1.0) -> None:
    timer = threading.Timer(delay, webbrowser.open, args=(url,))
    timer.daemon = True
    timer.start()


def register(app: typer.Typer) -> None:
    @app.command("ui")
    def ui(
        port: Annotated[
            int | None, typer.Option("--port", "-p", help="待ち受けるポート（省略すると設定の ui.port）。")
        ] = None,
        no_browser: Annotated[bool, typer.Option("--no-browser", help="ブラウザを開きません。")] = False,
    ) -> None:
        """Web UI を起動します。"""
        cfg = load_cfg()
        host = cfg.ui.host
        if not is_loopback_host(host):
            typer.echo(
                f"ui.host が {host!r} です。Phase 1a では 127.0.0.1（ループバック）でのみ起動できます。"
                " 設定の ui.host を 127.0.0.1 に戻してください。",
                err=True,
            )
            raise typer.Exit(1)
        use_port = cfg.ui.port if port is None else port
        if not 1 <= use_port <= 65535:
            typer.echo(f"ポート番号が正しくありません: {use_port}", err=True)
            raise typer.Exit(2)

        import uvicorn

        from voicevault.web.app import create_app

        url = f"http://{_url_host(host)}:{use_port}/"
        typer.echo(f"VoiceVault Web UI: {url}  （終了は Ctrl+C）")
        if not no_browser:
            _open_browser_later(url)
        uvicorn.run(create_app(cfg), host=host, port=use_port, log_level="info", access_log=False)
