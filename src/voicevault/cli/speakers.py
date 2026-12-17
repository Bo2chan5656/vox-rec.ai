"""CLI: ``diarize ID``, ``speakers list|rename`` (owner: D1)."""

from __future__ import annotations

import unicodedata
from typing import Annotated

import typer

from voicevault.cli._common import load_cfg, open_repository
from voicevault.db import Repository
from voicevault.models import JobState, Session, Step, speaker_display


def _width(s: str) -> int:
    return sum(2 if unicodedata.east_asian_width(c) in ("W", "F") else 1 for c in s)


def _pad(s: str, width: int) -> str:
    return s + " " * max(0, width - _width(s))


def format_duration(ms: int) -> str:
    """``M:SS`` or ``H:MM:SS``."""
    total = max(0, int(ms)) // 1000
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _get_session_or_exit(repo: Repository, session_id: str) -> Session:
    session = repo.get_session(session_id)
    if session is None:
        typer.echo(f"セッションが見つかりません: {session_id}", err=True)
        raise typer.Exit(1)
    return session


def _print_speakers(repo: Repository, session_id: str) -> None:
    speakers = repo.list_speakers(session_id)
    if not speakers:
        typer.echo("話者はいません（話者分離をまだ実行していないか、OFF になっています）。")
        return
    rows = [("ラベル", "表示名", "発話時間")]
    for i, sp in enumerate(speakers):
        rows.append((sp.label, speaker_display(sp.label, sp.display_name, i), format_duration(sp.total_ms)))
    widths = [max(_width(r[c]) for r in rows) for c in range(3)]
    for r in rows:
        typer.echo("  ".join(_pad(v, widths[c]) for c, v in enumerate(r)).rstrip())


def _report_jobs(repo: Repository, session_id: str) -> bool:
    """Print failed diarize-related jobs; True if any of them failed."""
    failed = False
    for job in repo.list_jobs(session_id):
        if job.state == JobState.failed:
            failed = True
            typer.echo(f"失敗: {job.step.value}: {job.error or '（詳細なし）'}", err=True)
    return failed


def register(app: typer.Typer) -> None:
    @app.command("diarize")
    def diarize(
        session_id: Annotated[str, typer.Argument(metavar="ID", help="セッションID。")],
        num_speakers: Annotated[
            int | None, typer.Option("--num-speakers", "-n", min=1, help="話者の人数（省略すると自動）。")
        ] = None,
        min_speakers: Annotated[int | None, typer.Option("--min-speakers", min=1, help="話者の最小人数。")] = None,
        max_speakers: Annotated[int | None, typer.Option("--max-speakers", min=1, help="話者の最大人数。")] = None,
    ) -> None:
        """処理済みの録音に、後から話者分離を実行します（文字起こしはやり直しません）。"""
        if num_speakers is not None and (min_speakers is not None or max_speakers is not None):
            typer.echo("--num-speakers と --min-speakers/--max-speakers は同時に指定できません。", err=True)
            raise typer.Exit(1)
        if min_speakers is not None and max_speakers is not None and min_speakers > max_speakers:
            typer.echo("--min-speakers は --max-speakers 以下にしてください。", err=True)
            raise typer.Exit(1)

        from voicevault.jobs.queue import enqueue_session

        cfg = load_cfg()
        with open_repository(cfg) as repo:
            _get_session_or_exit(repo, session_id)
            fields: dict = {"diarization_enabled": True}
            if num_speakers is not None:
                fields.update(num_speakers=num_speakers, min_speakers=None, max_speakers=None)
            elif min_speakers is not None or max_speakers is not None:
                fields.update(num_speakers=None, min_speakers=min_speakers, max_speakers=max_speakers)
            repo.update_session(session_id, **fields)
            enqueue_session(repo, session_id, from_step=Step.diarize)

        typer.echo(f"話者分離を開始します: {session_id}（文字起こしはやり直しません）")
        from voicevault.jobs import runner

        try:
            report = runner.run_pending(cfg, session_id=session_id, ignore_conditions=True)
        except NotImplementedError:
            from voicevault.jobs.spawn import spawn_background_runner

            spawn_background_runner()
            typer.echo("バックグラウンドで処理を開始しました。進み具合は `voicevault jobs` で確認できます。")
            return

        if report.skipped_reason == "already_running":
            typer.echo(
                "別の処理が実行中です。この録音はその処理の中で続けて処理されます（`voicevault jobs` で確認できます）。"
            )
            return
        if report.skipped_reason:
            typer.echo(f"処理を実行しませんでした: {report.skipped_reason}")

        with open_repository(cfg) as repo:
            failed = _report_jobs(repo, session_id) or session_id in report.failed
            if failed:
                typer.echo("話者分離に失敗しました。", err=True)
                raise typer.Exit(1)
            typer.echo("話者分離が完了しました。")
            _print_speakers(repo, session_id)

    speakers_app = typer.Typer(help="話者の一覧と名前の変更。", no_args_is_help=True)
    app.add_typer(speakers_app, name="speakers")

    @speakers_app.command("list")
    def list_(session_id: Annotated[str, typer.Argument(metavar="ID", help="セッションID。")]) -> None:
        """セッションの話者を一覧します。"""
        cfg = load_cfg()
        with open_repository(cfg) as repo:
            _get_session_or_exit(repo, session_id)
            _print_speakers(repo, session_id)

    @speakers_app.command("rename")
    def rename(
        session_id: Annotated[str, typer.Argument(metavar="ID", help="セッションID。")],
        label: Annotated[str, typer.Argument(metavar="LABEL", help="話者ラベル（SPEAKER_00 など）。")],
        name: Annotated[str, typer.Argument(metavar="NAME", help="表示名。")],
    ) -> None:
        """話者に名前を付けます。"""
        from voicevault.jobs.queue import enqueue_session
        from voicevault.jobs.spawn import spawn_background_runner

        cfg = load_cfg()
        with open_repository(cfg) as repo:
            _get_session_or_exit(repo, session_id)
            labels = [s.label for s in repo.list_speakers(session_id)]
            match = next((lab for lab in labels if lab == label), None) or next(
                (lab for lab in labels if lab.lower() == label.lower()), None
            )
            if match is None:
                known = "、".join(labels) if labels else "（なし）"
                typer.echo(f"話者ラベルが見つかりません: {label}（このセッションの話者: {known}）", err=True)
                raise typer.Exit(1)
            repo.rename_speaker(session_id, match, name)  # empty name clears it
            enqueue_session(repo, session_id, only=[Step.export])
        spawn_background_runner()
        if name.strip():
            typer.echo(f"{match} の名前を「{name.strip()}」にしました。書き出し（Markdown）を更新します。")
        else:
            typer.echo(f"{match} の名前を消しました。書き出し（Markdown）を更新します。")
        typer.echo(f"要約に名前を反映するには `voicevault summarize {session_id}` を実行してください")
