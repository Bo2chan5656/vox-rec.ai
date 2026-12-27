"""CLI: ``ask ID "質問"`` — a question about one recording (design §17)."""

from __future__ import annotations

import time
from enum import StrEnum
from typing import Annotated

import typer

from voicevault.cli._common import load_cfg, open_repository
from voicevault.jobs.spawn import spawn_background_runner
from voicevault.models import QaState
from voicevault.paths import Paths

POLL_SECONDS = 1.0
RESPAWN_SECONDS = 15.0  # still pending and no runner: start one again
EXCERPT_NOTE = "（文字起こしが長いため、質問に関係しそうな部分だけを参照しました。）"


class AskLocation(StrEnum):
    local = "local"
    colab = "colab"


def _fail(message: str) -> typer.Exit:
    typer.echo(message, err=True)
    return typer.Exit(1)


def register(app: typer.Typer) -> None:
    @app.command("ask")
    def ask(
        session_id: Annotated[str, typer.Argument(metavar="ID", help="セッションID。")],
        question: Annotated[str, typer.Argument(metavar="質問", help="録音についての質問。")],
        location: Annotated[
            AskLocation | None,
            typer.Option("--location", "-l", help="処理場所（local＝Mac、colab＝Colab）。省略すると要約と同じ場所。"),
        ] = None,
    ) -> None:
        """録音について AI に質問します（その録音の要約と文字起こし、メモをもとに答えます）。"""
        from voicevault.jobs.control import live_runner
        from voicevault.qa import service as qa_service

        cfg = load_cfg()
        paths = Paths.from_config(cfg)
        repo = open_repository(cfg)
        try:
            try:
                m = qa_service.ask(cfg, repo, session_id, question, location.value if location else None)
            except LookupError:
                raise _fail(f"セッションが見つかりません: {session_id}") from None
            except ValueError as e:
                raise _fail(str(e)) from None
            where = qa_service.LOCATION_LABELS.get(m.location, m.location)
            typer.echo(f"質問を登録しました（{where} で回答します）。回答を待っています…", err=True)
            if m.location == "colab":
                typer.echo(
                    "要約と文字起こし、録音のメモのテキストを Google Colab の VM に送ります。"
                    "最初の質問は VM の準備に数分かかります。",
                    err=True,
                )
            spawn_background_runner(cfg.source_path)
            last_spawn = time.monotonic()
            try:
                while True:
                    current = repo.get_question(m.id)
                    if current is None:
                        raise _fail("質問が削除されました。")
                    if current.state in (QaState.done, QaState.failed, QaState.cancelled):
                        m = current
                        break
                    if (
                        current.state is QaState.pending
                        and time.monotonic() - last_spawn >= RESPAWN_SECONDS
                        and live_runner(paths) is None
                    ):
                        spawn_background_runner(cfg.source_path)
                        last_spawn = time.monotonic()
                    time.sleep(POLL_SECONDS)
            except KeyboardInterrupt:
                typer.echo("回答を待つのをやめました（回答は録音のページで確認できます）。", err=True)
                raise typer.Exit(130) from None
        finally:
            repo.close()

        if m.state is not QaState.done:
            raise _fail(m.error or "回答できませんでした。")
        typer.echo(m.answer or "")
        if m.context_mode == "excerpt":
            typer.echo(EXCERPT_NOTE, err=True)
        typer.echo(f"（{qa_service.LOCATION_LABELS.get(m.location, m.location)}・モデル: {m.model}）", err=True)
