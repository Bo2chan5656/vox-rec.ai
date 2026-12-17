"""CLI: ``ingest [--path DIR]``, ``import FILE...`` (owner: B)."""

from pathlib import Path
from typing import Annotated

import typer

from voicevault.cli._common import load_cfg, open_repository
from voicevault.paths import Paths


def _spawn_runner() -> None:
    from voicevault.jobs.spawn import spawn_background_runner

    spawn_background_runner()


def register(app: typer.Typer) -> None:
    @app.command("ingest")
    def ingest(
        path: Annotated[
            Path | None, typer.Option("--path", help="マウント中の TX の代わりに、このフォルダから取り込みます。")
        ] = None,
    ) -> None:
        """マウント中の TX から新しい録音を取り込みます。"""
        from voicevault.ingest.scan import import_from_directory, import_from_mounted_devices

        cfg = load_cfg()
        paths = Paths.from_config(cfg)
        with open_repository(cfg) as repo:
            if path is not None:
                report = import_from_directory(cfg, repo, paths, path)
            else:
                report = import_from_mounted_devices(cfg, repo, paths)

        if not path and not report.volumes and not report.errors:
            typer.echo(
                "取り込める TX が見つかりません。TX を USB-C で Mac に直接つないでください。"
                "（充電ケース経由ではデータを転送できません。）"
            )
            return
        for vol in report.volumes:
            free = report.free_space.get(vol)
            extra = f"（空き容量 {free / 1e9:.1f} GB）" if free is not None else ""
            typer.echo(f"ボリューム: {vol}{extra}")
        typer.echo(
            f"取り込み: {len(report.sessions)} セッション（{report.files_imported} ファイル）、"
            f"取り込み済みのためスキップ: {report.files_skipped} ファイル"
        )
        for sid in report.sessions:
            typer.echo(f"  {sid}")
        for err in report.errors:
            typer.echo(f"エラー: {err}", err=True)
        if report.sessions and cfg.input.import_.auto_process:
            _spawn_runner()
            typer.echo("処理をバックグラウンドで始めました。進み具合は `voicevault jobs` で確認できます。")
        if report.errors:
            raise typer.Exit(1)

    @app.command("import")
    def import_(
        files: Annotated[list[Path], typer.Argument(help="取り込む音声ファイル（wav・m4a・mp3 など）。")],
        title: Annotated[str | None, typer.Option("--title", help="セッションのタイトル。")] = None,
        move: Annotated[bool, typer.Option("--move", help="コピーではなく移動します。")] = False,
        no_process: Annotated[
            bool, typer.Option("--no-process", help="取り込むだけで、文字起こしなどの処理は始めません。")
        ] = False,
        template: Annotated[
            str | None, typer.Option("--template", help="要約テンプレートの名前（省略すると設定の既定）。")
        ] = None,
        location: Annotated[
            str | None,
            typer.Option(
                "--location",
                help="処理場所（local＝Mac、colab＝Colab（音声を含む）、colab-text＝Colab（要約のみ））。"
                "省略すると設定どおり。",
            ),
        ] = None,
        join: Annotated[
            bool,
            typer.Option(
                "--join",
                help="複数のファイルを1つの録音としてまとめます（30分ごとに分かれた録音など）。録音時刻の順につなげます。",
            ),
        ] = False,
    ) -> None:
        """音声ファイルを取り込みます。"""
        from voicevault.ingest.upload import import_files
        from voicevault.jobs.locations import locations_for_choice
        from voicevault.summarize.templates import list_templates

        try:
            locations = locations_for_choice(location)
        except ValueError:
            typer.echo("--location には local・colab・colab-text のいずれかを指定してください。", err=True)
            raise typer.Exit(2) from None
        cfg = load_cfg()
        if template is not None:
            template = template.strip() or None
        if template is not None:
            names = [t.name for t in list_templates(cfg)]
            if template not in names:
                typer.echo(
                    f"テンプレート「{template}」は見つかりません。（`voicevault templates list` で確認できます）",
                    err=True,
                )
                raise typer.Exit(2)
        if no_process:
            cfg = cfg.model_copy(deep=True)
            cfg.input.import_.auto_process = False
        paths = Paths.from_config(cfg)
        errors: list[str] = []
        notices: list[str] = []
        with open_repository(cfg) as repo:
            try:
                ids = import_files(
                    cfg,
                    repo,
                    paths,
                    files,
                    title=title,
                    move=move,
                    errors=errors,
                    template=template,
                    locations=locations,
                    join=join,
                    notices=notices,
                )
            except ValueError as e:  # join: an unreadable part, overlapping or far-apart files (JoinError)
                typer.echo(str(e), err=True)
                raise typer.Exit(2) from None
            created = repo.get_session(ids[0]) if join and len(ids) == 1 else None
            n_joined = int(created.meta.get("joined") or 0) if created else 0
        if n_joined >= 2:
            typer.echo(f"取り込み: 1 セッション（{n_joined} ファイルを1つにまとめました）")
        if join and len(files) >= 2:
            skipped = len(files) if not ids and not errors else 0
        else:
            skipped = len(files) - len(ids) - len(errors)
        for sid in ids:
            typer.echo(f"取り込みました: {sid}")
        if skipped > 0:
            typer.echo(f"取り込み済みのためスキップ: {skipped} ファイル")
        for notice in notices:
            typer.echo(notice)
        for err in errors:
            typer.echo(f"エラー: {err}", err=True)
        if ids and cfg.input.import_.auto_process:
            _spawn_runner()
            typer.echo("処理をバックグラウンドで始めました。進み具合は `voicevault jobs` で確認できます。")
        elif ids:
            typer.echo("処理は始めていません。`voicevault process ID` で始められます。")
        if errors:
            raise typer.Exit(1)
