"""CLI: ``summarize ID``, ``export ID``, ``templates list`` (owner: D2)."""

from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from voicevault.cli._common import load_cfg, open_repository
from voicevault.paths import Paths, atomic_write_text


def _fail(message: str) -> typer.Exit:
    typer.echo(message, err=True)
    return typer.Exit(1)


def register(app: typer.Typer) -> None:
    @app.command("summarize")
    def summarize(
        session_id: Annotated[str, typer.Argument(metavar="ID", help="セッションID。")],
        template: Annotated[str | None, typer.Option("--template", "-t", help="要約テンプレート名。")] = None,
        model: Annotated[str | None, typer.Option("--model", "-m", help="使う LLM のモデル名。")] = None,
    ) -> None:
        """要約を作り直します（過去の版も残ります）。"""
        from voicevault.export.markdown import write_export
        from voicevault.summarize.llm import LLMError
        from voicevault.summarize.names import summary_text
        from voicevault.summarize.summarize import summarize_session
        from voicevault.summarize.templates import TemplateNotFoundError

        cfg = load_cfg()
        repo = open_repository(cfg)
        try:
            if repo.get_session(session_id) is None:
                raise _fail(f"セッションが見つかりません: {session_id}")
            typer.echo("要約を作成しています（長い録音では数分かかります）…", err=True)
            try:
                summary = summarize_session(cfg, repo, session_id, template=template, model=model)
            except (LLMError, TemplateNotFoundError) as e:
                raise _fail(str(e)) from e
            typer.echo(summary_text(repo, summary))
            target = write_export(repo, Paths.from_config(cfg), session_id)
            typer.echo(
                f"\n要約の版 {summary.version} を保存しました"
                f"（テンプレート: {summary.template}、モデル: {summary.model}）。"
                f"\n書き出しを更新しました: {target}",
                err=True,
            )
        finally:
            repo.close()

    @app.command("export")
    def export(
        session_id: Annotated[str, typer.Argument(metavar="ID", help="セッションID。")],
        output: Annotated[
            Path | None,
            typer.Option("--output", "-o", help="書き出し先（省略するとセッションの export.md）。「-」で標準出力。"),
        ] = None,
    ) -> None:
        """Markdown で書き出します。"""
        from voicevault.export.markdown import render_session, write_export

        cfg = load_cfg()
        repo = open_repository(cfg)
        try:
            if repo.get_session(session_id) is None:
                raise _fail(f"セッションが見つかりません: {session_id}")
            if output is None:
                typer.echo(str(write_export(repo, Paths.from_config(cfg), session_id)))
            elif str(output) == "-":
                typer.echo(render_session(repo, session_id), nl=False)
            else:
                target = output.expanduser()
                atomic_write_text(target, render_session(repo, session_id))
                typer.echo(str(target))
        finally:
            repo.close()

    templates_app = typer.Typer(help="要約テンプレート。", no_args_is_help=True)
    app.add_typer(templates_app, name="templates")

    @templates_app.command("list")
    def list_() -> None:
        """使える要約テンプレートを一覧します。"""
        from voicevault.summarize.templates import list_templates, template_kinds

        cfg = load_cfg()
        table = Table(show_header=True, header_style="bold")
        for col in ("名前", "タイトル", "説明", "種類"):
            table.add_column(col, overflow="fold")
        kinds = template_kinds(cfg)
        labels = {"builtin": "同梱", "user": "ユーザー", "override": "同梱を上書き"}
        for info in list_templates(cfg):
            table.add_row(info.name, info.title, info.description, labels.get(kinds.get(info.name, "user"), "ユーザー"))
        Console().print(table)
        typer.echo(f"ユーザーのテンプレートの置き場所: {cfg.summary.templates_dir}")
