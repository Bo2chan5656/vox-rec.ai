"""CLI: ``session list|show|memo|cut|delete`` (owner: B)."""

from __future__ import annotations

import shutil
import unicodedata
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from voicevault.cli._common import load_cfg, open_repository
from voicevault.ids import parse_iso
from voicevault.models import SESSION_STATUS_LABELS, InputType, JobState, SessionStatus, speaker_display
from voicevault.paths import Paths
from voicevault.summarize.memo import memo_hash, normalize_memo, read_memo_file

if TYPE_CHECKING:
    from voicevault.db import Repository
    from voicevault.models import Session

INPUT_LABELS = {
    InputType.import_: "TX取り込み",
    InputType.live_manual: "手動録音",
    InputType.live_auto: "自動録音",
    InputType.upload: "ファイル取り込み",
    InputType.cut: "切り出し",
}
STEP_LABELS = {
    "preprocess": "前処理",
    "transcribe": "文字起こし",
    "diarize": "話者分離",
    "assign": "話者の割り当て",
    "summarize": "要約",
    "export": "書き出し",
}
JOB_STATE_LABELS = {
    JobState.pending: "待機",
    JobState.running: "実行中",
    JobState.done: "完了",
    JobState.failed: "失敗",
    JobState.skipped: "省略",
    JobState.waiting_colab: "Colab待ち",
    JobState.cancelled: "停止",
}
MEMO_PREVIEW_LINES = 3  # ``session show``
MEMO_PREVIEW_WIDTH = 100


def _width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)


def _pad(text: str, width: int) -> str:
    return text + " " * max(0, width - _width(text))


def _truncate(text: str, width: int) -> str:
    out, used = "", 0
    for c in text:
        w = 2 if unicodedata.east_asian_width(c) in "WF" else 1
        if used + w > width - 1:
            return out + "…"
        out += c
        used += w
    return out


def table(headers: list[str], rows: list[list[str]]) -> str:
    cols = list(zip(headers, *rows, strict=False)) if rows else [(h,) for h in headers]
    widths = [max(_width(c) for c in col) for col in cols]
    lines = ["  ".join(_pad(h, w) for h, w in zip(headers, widths, strict=True)).rstrip()]
    lines += ["  ".join(_pad(c, w) for c, w in zip(r, widths, strict=True)).rstrip() for r in rows]
    return "\n".join(lines)


def fmt_duration(ms: int | None) -> str:
    if ms is None:
        return "-"
    s = round(ms / 1000)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def fmt_time(iso: str | None) -> str:
    if not iso:
        return "-"
    try:
        return parse_iso(iso).astimezone().strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return iso


def _resolve(repo: Repository, sid: str) -> Session:
    """Session by exact ID, or by a unique ID prefix."""
    s = repo.get_session(sid)
    if s is not None:
        return s
    matches = [x for x in repo.list_sessions() if x.id.startswith(sid)] if sid else []
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        typer.echo(f"ID が複数のセッションに当てはまります: {', '.join(m.id for m in matches[:5])}", err=True)
    else:
        typer.echo(f"セッションが見つかりません: {sid}", err=True)
    raise typer.Exit(1)


def _memo_section(memo: str | None, sid: str) -> list[str]:
    """The memo part of ``session show``: its length and the first few lines."""
    if not memo:
        return ["\nメモ:", "  なし"]
    lines = [line for line in memo.split("\n") if line.strip()]
    preview = [_truncate(line, MEMO_PREVIEW_WIDTH) for line in lines[:MEMO_PREVIEW_LINES]]
    out = [f"\nメモ（{len(memo):,} 文字）:", *(f"  {line}" for line in preview)]
    if preview != lines:
        out.append(f"  （全文は voicevault session memo {sid} で表示します）")
    return out


def _remove_session_dir(paths: Paths, sid: str) -> None:
    d = paths.session_dir(sid)
    if d.exists():
        shutil.rmtree(d)
    for parent in (d.parent, d.parent.parent):  # empty MM and YYYY directories
        try:
            if parent != paths.sessions:
                parent.rmdir()
        except OSError:
            break


def register(app: typer.Typer) -> None:
    session_app = typer.Typer(help="セッションを一覧・表示・切り出し・削除し、メモを付けます。", no_args_is_help=True)
    app.add_typer(session_app, name="session")

    @session_app.command("list")
    def list_(
        limit: Annotated[int, typer.Option("--limit", "-n", help="表示する最大件数。")] = 20,
        status: Annotated[
            str | None, typer.Option("--status", help="この状態のセッションだけを表示（例: done、failed、imported）。")
        ] = None,
    ) -> None:
        """セッションを新しい順に一覧します。"""
        st: SessionStatus | None = None
        if status:
            try:
                st = SessionStatus(status)
            except ValueError:
                names = "、".join(s.value for s in SessionStatus)
                typer.echo(f"状態は次のどれかを指定してください: {names}", err=True)
                raise typer.Exit(2) from None
        cfg = load_cfg()
        with open_repository(cfg) as repo:
            sessions = repo.list_sessions(limit=limit, status=st)
        if not sessions:
            typer.echo("セッションはありません。")
            return
        rows = [
            [
                s.id,
                fmt_time(s.started_at),
                fmt_duration(s.duration_ms),
                SESSION_STATUS_LABELS.get(s.status, str(s.status)),
                INPUT_LABELS.get(s.input_type, str(s.input_type)),
                _truncate(s.title or "（無題）", 40),
            ]
            for s in sessions
        ]
        typer.echo(table(["ID", "開始", "長さ", "状態", "入力", "タイトル"], rows))

    @session_app.command("show")
    def show(session_id: Annotated[str, typer.Argument(metavar="ID", help="セッションID。")]) -> None:
        """セッションの詳細を表示します。"""
        cfg = load_cfg()
        with open_repository(cfg) as repo:
            s = _resolve(repo, session_id)
            sources = repo.list_source_files(s.id)
            jobs = repo.list_jobs(s.id)
            speakers = repo.list_speakers(s.id)
            summary = repo.latest_summary(s.id)
            n_summaries = len(repo.list_summaries(s.id))
        out = typer.echo
        out(f"セッション {s.id}")
        out(f"  タイトル: {s.title or '（無題）'}")
        out(f"  状態: {SESSION_STATUS_LABELS.get(s.status, str(s.status))}")
        out(f"  開始: {fmt_time(s.started_at)}    終了: {fmt_time(s.ended_at)}    長さ: {fmt_duration(s.duration_ms)}")
        device = f"（{s.input_device}）" if s.input_device else ""
        out(f"  入力: {INPUT_LABELS.get(s.input_type, str(s.input_type))}{device}")
        out(f"  テンプレート: {s.template}    話者分離: {'する' if s.diarization_enabled else 'しない'}")
        if s.parent_session_id:
            out(f"  切り出し元: {s.parent_session_id}（{fmt_duration(s.cut_from_ms)} – {fmt_duration(s.cut_to_ms)}）")
        if s.gaps:
            gaps = ", ".join(f"{fmt_duration(g['start_ms'])}–{fmt_duration(g['end_ms'])}" for g in s.gaps)
            out(f"  途切れた区間: {gaps}")

        out("\n元ファイル:")
        if sources:
            rows = [
                [
                    str(f.seq),
                    Path(f.path).name,
                    fmt_duration(f.offset_ms),
                    fmt_duration(f.duration_ms),
                    f"{(f.sample_rate or 0) // 1000}kHz/{f.channels or '?'}ch/{f.sample_format or '?'}",
                    f.sha256[:12],
                ]
                for f in sources
            ]
            out(table(["#", "ファイル", "開始位置", "長さ", "形式", "SHA-256"], [["  " + r[0], *r[1:]] for r in rows]))
        else:
            out("  なし")

        out("\nジョブ:")
        if jobs:
            rows = [
                [
                    "  " + STEP_LABELS.get(str(j.step), str(j.step)),
                    JOB_STATE_LABELS.get(j.state, str(j.state)),
                    f"{round(j.progress * 100)}%",
                    (j.error or "")[:60],
                ]
                for j in jobs
            ]
            out(table(["ステップ", "状態", "進み", "エラー"], rows))
        else:
            out("  なし（`voicevault process ID` で処理を始められます）")

        out("\n話者:")
        if speakers:
            for i, sp in enumerate(speakers):
                out(f"  {sp.label}: {speaker_display(sp.label, sp.display_name, i)}（{fmt_duration(sp.total_ms)}）")
        else:
            out("  なし")

        for line in _memo_section(s.memo, s.id):
            out(line)

        out("\n要約:")
        if summary:
            out(
                f"  最新 v{summary.version}（全 {n_summaries} 版）  テンプレート: {summary.template}  "
                f"モデル: {summary.model}  作成: {fmt_time(summary.created_at)}"
            )
        else:
            out("  なし")

    @session_app.command("memo")
    def memo(
        session_id: Annotated[str, typer.Argument(metavar="ID", help="セッションID。")],
        text: Annotated[str | None, typer.Option("--text", help="メモの内容（今のメモと置き換えます）。")] = None,
        file: Annotated[
            Path | None, typer.Option("--file", help="テキストのファイル（txt・md など）の内容をメモにします。")
        ] = None,
        clear: Annotated[bool, typer.Option("--clear", help="メモを消します。")] = False,
    ) -> None:
        """録音のメモ（要約と質問のときに LLM に渡す参考資料）を表示・変更します。"""
        if sum((text is not None, file is not None, clear)) > 1:
            typer.echo("--text・--file・--clear は、どれか1つだけを指定してください。", err=True)
            raise typer.Exit(2)
        cfg = load_cfg()
        with open_repository(cfg) as repo:
            s = _resolve(repo, session_id)
            if text is None and file is None and not clear:
                typer.echo(s.memo or "メモはありません。")
                return
            value = None
            if not clear:
                try:
                    value = normalize_memo(read_memo_file(file) if file is not None else text)
                except ValueError as e:
                    typer.echo(str(e), err=True)
                    raise typer.Exit(1) from e
                if value is None:
                    typer.echo("メモが空です。メモを消すときは --clear を指定してください。", err=True)
                    raise typer.Exit(1)
            repo.update_session(s.id, memo=value)
            summary = repo.latest_summary(s.id)
        typer.echo(f"メモを保存しました（{len(value):,} 文字）。" if value else "メモを消しました。")
        if summary and summary.memo_hash != memo_hash(value):
            typer.echo(f"要約はメモを変える前のものです。作り直すには: voicevault summarize {s.id}")

    @session_app.command("cut")
    def cut(
        session_id: Annotated[str, typer.Argument(metavar="ID", help="セッションID。")],
        from_: Annotated[
            str, typer.Option("--from", help="開始（MM:SS・HH:MM:SS＝経過時間、@HH:MM[:SS]・ISO 日時＝時計の時刻）。")
        ],
        to: Annotated[str, typer.Option("--to", help="終了（--from と同じ形式）。")],
        title: Annotated[str | None, typer.Option("--title", help="新しいセッションのタイトル。")] = None,
    ) -> None:
        """範囲を切り出して新しいセッションにします。"""
        from voicevault.ingest.cut import cut_session, parse_time_spec

        cfg = load_cfg()
        paths = Paths.from_config(cfg)
        with open_repository(cfg) as repo:
            s = _resolve(repo, session_id)
            try:
                start_ms = parse_time_spec(from_, s)
                end_ms = parse_time_spec(to, s)
                if start_ms >= end_ms:
                    raise ValueError("開始は終了より前にしてください。")
                new_id = cut_session(cfg, repo, paths, s.id, start_ms, end_ms, title=title)
            except (ValueError, LookupError, RuntimeError, OSError) as e:
                typer.echo(f"切り出せません: {e}", err=True)
                raise typer.Exit(1) from e
        typer.echo(f"切り出しました: {new_id}（{fmt_duration(end_ms - start_ms)}）")
        if cfg.input.import_.auto_process:
            from voicevault.jobs.spawn import spawn_background_runner

            spawn_background_runner()
            typer.echo("処理をバックグラウンドで始めました。")

    @session_app.command("delete")
    def delete(
        session_id: Annotated[str, typer.Argument(metavar="ID", help="セッションID。")],
        yes: Annotated[bool, typer.Option("--yes", "-y", help="確認せずに削除します。")] = False,
    ) -> None:
        """セッションとそのファイルを削除します。"""
        cfg = load_cfg()
        paths = Paths.from_config(cfg)
        with open_repository(cfg) as repo:
            s = _resolve(repo, session_id)
            if any(j.state == JobState.running for j in repo.list_jobs(s.id)):
                typer.echo(
                    "このセッションは処理中のため削除できません。処理が終わってからやり直してください。", err=True
                )
                raise typer.Exit(1)
            if not yes:
                label = f"{s.id}（{s.title}）" if s.title else s.id
                typer.confirm(
                    f"{label} を削除します。元の録音ファイルも消え、元には戻せません。よろしいですか？", abort=True
                )
            repo.delete_session(s.id)
            try:
                _remove_session_dir(paths, s.id)
            except OSError as e:
                typer.echo(f"ファイルを削除できませんでした（DB の記録は削除済み）: {e}", err=True)
                raise typer.Exit(1) from e
        typer.echo(f"削除しました: {s.id}")
