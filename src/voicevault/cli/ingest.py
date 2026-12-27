"""CLI: ``ingest [--path DIR]``, ``import FILE...`` (owner: B)."""

from pathlib import Path
from typing import Annotated

import typer

from voicevault.cli._common import load_cfg, open_repository
from voicevault.paths import Paths


def _spawn_runner() -> None:
    from voicevault.jobs.spawn import spawn_background_runner

    spawn_background_runner()


def _fail(message: str) -> typer.Exit:
    typer.echo(message, err=True)
    return typer.Exit(2)


def _elapsed_ms(option: str, spec: str) -> int:
    from voicevault.ingest.cut import parse_elapsed

    try:
        ms = parse_elapsed(spec)
    except ValueError as e:
        raise _fail(f"{option}: {e}") from None
    if ms is None:
        raise _fail(f"{option}: 時間の形式が正しくありません: {spec}（例: 12:30、1:02:03）")
    return ms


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
        from_: Annotated[
            str | None,
            typer.Option(
                "--from",
                help="この位置から取り込みます（12:30、1:02:03 など、先頭からの経過時間）。"
                "ファイルが1つのときだけ使えます。",
            ),
        ] = None,
        to: Annotated[
            str | None,
            typer.Option("--to", help="この位置まで取り込みます。--from と同じ書き方です。片方だけでも使えます。"),
        ] = None,
        memo: Annotated[
            str | None,
            typer.Option(
                "--memo",
                help="録音のメモ（議題・参加者・用語など）。要約と質問のときに参考資料として使います。"
                "要約を Colab で処理するときは、メモも Colab に送られます。",
            ),
        ] = None,
        memo_file: Annotated[
            Path | None, typer.Option("--memo-file", help="メモにするテキストファイル（txt・md など）。")
        ] = None,
    ) -> None:
        """音声ファイルを取り込みます。"""
        from voicevault.ingest.trim import TO_END_MS, Trim, TrimError, check_trim
        from voicevault.ingest.upload import import_files
        from voicevault.jobs.locations import locations_for_choice
        from voicevault.summarize.memo import normalize_memo, read_memo_file
        from voicevault.summarize.templates import list_templates

        try:
            locations = locations_for_choice(location)
        except ValueError:
            typer.echo("--location には local・colab・colab-text のいずれかを指定してください。", err=True)
            raise typer.Exit(2) from None
        trims: dict[int, Trim] = {}
        if from_ is not None or to is not None:
            if len(files) != 1:
                raise _fail("--from と --to は、ファイルが1つのときだけ使えます。")
            if move:
                raise _fail("--from・--to と --move は同時に使えません（範囲の外の音声が失われるため）。")
            trim = Trim(
                0 if from_ is None else _elapsed_ms("--from", from_),
                TO_END_MS if to is None else _elapsed_ms("--to", to),
            )
            if trim.end_ms <= trim.start_ms:
                try:
                    check_trim(trim, 0)
                except TrimError as e:
                    raise _fail(str(e)) from None
            trims[0] = trim
        if memo is not None and memo_file is not None:
            raise _fail("--memo と --memo-file は同時に使えません。")
        try:
            memo = normalize_memo(read_memo_file(memo_file) if memo_file is not None else memo)
        except ValueError as e:
            raise _fail(str(e)) from None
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
                    trims=trims,
                    memo=memo,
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
