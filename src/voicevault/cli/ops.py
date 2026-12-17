"""CLI: ``run-once``, ``process``, ``stop``, ``jobs``, ``doctor``, ``device probe``, ``install-agent``,
``uninstall-agent``, ``models pull`` (owner: E).
"""

from __future__ import annotations

import json
import threading
import time
import unicodedata
from dataclasses import asdict
from enum import StrEnum
from typing import Annotated

import typer

from voicevault.cli._common import load_cfg, open_repository
from voicevault.config import Config
from voicevault.models import SESSION_STATUS_LABELS, Job, JobState, Step

STATE_LABELS: dict[JobState, str] = {
    JobState.pending: "待機",
    JobState.running: "実行中",
    JobState.done: "完了",
    JobState.failed: "失敗",
    JobState.skipped: "スキップ",
    JobState.waiting_colab: "Colab待ち",
    JobState.cancelled: "停止",
}
WAIT_POLL_SECONDS = 2.0
CHECK_MARKS = {"ok": "✓", "warn": "!", "fail": "✗", "info": "·"}


class ModelKind(StrEnum):
    asr = "asr"
    diarization = "diarization"
    llm = "llm"
    all = "all"


# --- output helpers --------------------------------------------------------------------------


def _width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)


def _pad(text: str, width: int) -> str:
    return text + " " * max(0, width - _width(text))


def format_table(headers: list[str], rows: list[list[str]]) -> str:
    """Plain-text table that aligns full-width (Japanese) characters correctly."""
    cols = [max(_width(h), *(_width(r[i]) for r in rows)) if rows else _width(h) for i, h in enumerate(headers)]
    lines = ["  ".join(_pad(h, cols[i]) for i, h in enumerate(headers)).rstrip()]
    lines.append("  ".join("-" * c for c in cols))
    for r in rows:
        lines.append("  ".join(_pad(c, cols[i]) for i, c in enumerate(r)).rstrip())
    return "\n".join(lines)


def _job_row(job: Job) -> list[str]:
    progress = f"{round(job.progress * 100):3d}%" if job.state is JobState.running else ""
    error = (job.error or "").replace("\n", " ")
    return [
        job.session_id,
        job.step.value,
        STATE_LABELS.get(job.state, job.state.value),
        progress,
        str(job.attempts),
        error[:60] + ("…" if len(error) > 60 else ""),
    ]


def _human_bytes(n: int | None) -> str:
    if n is None:
        return "?"
    size = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{n} B"


def _watch_progress(cfg: Config, session_id: str, stop: threading.Event) -> None:
    """Print job state changes of one session (own DB connection; used by ``process --wait``)."""
    repo = open_repository(cfg)
    last: dict[str, str] = {}
    try:
        while True:
            for job in repo.list_jobs(session_id):
                if job.state is JobState.pending:
                    continue
                label = STATE_LABELS.get(job.state, job.state.value)
                text = f"{label} {round(job.progress * 100)}%" if job.state is JobState.running else label
                if last.get(job.step.value) != text:
                    last[job.step.value] = text
                    typer.echo(f"  {job.step.value}: {text}")
            if stop.wait(1.0):
                break
    finally:
        repo.close()


# --- commands --------------------------------------------------------------------------------


def register(app: typer.Typer) -> None:
    @app.command("run-once")
    def run_once(
        no_ingest: Annotated[
            bool, typer.Option("--no-ingest", help="取り込みをせず、待っているジョブだけ処理します。")
        ] = False,
        force: Annotated[
            bool, typer.Option("--force", help="実行条件（電源・アイドル）を無視して処理します。")
        ] = False,
    ) -> None:
        """取り込みから処理までを1回実行して終了します（launchd から起動されます）。"""
        from voicevault.jobs import runner

        cfg = load_cfg()
        report = runner.run_once(cfg, ingest=not no_ingest, ignore_conditions=force)
        if report.skipped_reason == "already_running":
            typer.echo("別のランナーが処理中のため、何もしませんでした。")
            return
        if report.stopped:
            typer.echo("処理を停止しました（停止したジョブは再処理でやり直せます）。")
        typer.echo(f"処理が完了したセッション: {len(report.processed)} 件、失敗: {len(report.failed)} 件")
        for sid in report.failed:
            typer.echo(f"  失敗: {sid}（voicevault jobs {sid} で詳細を確認できます）")
        if report.skipped_reason:
            typer.echo(f"処理待ちがあります: {report.skipped_reason}（--force で条件を無視して実行できます）")
        if report.failed:
            raise typer.Exit(1)

    @app.command("process")
    def process(
        session_id: Annotated[str, typer.Argument(metavar="ID", help="セッションID。")],
        from_step: Annotated[
            Step | None, typer.Option("--from-step", help="このステップからやり直します（省略すると最初から）。")
        ] = None,
        wait: Annotated[bool, typer.Option("--wait", help="終わるまでこのプロセスで処理します。")] = False,
        location: Annotated[
            str | None,
            typer.Option(
                "--location",
                help="文字起こし・話者分離・要約の処理場所（local か colab）。このセッションに保存します。",
            ),
        ] = None,
    ) -> None:
        """セッションを処理・再処理します。"""
        from voicevault.jobs import queue, runner
        from voicevault.jobs.locations import COLAB_STEPS
        from voicevault.jobs.spawn import spawn_background_runner

        if location is not None and location not in ("local", "colab"):
            typer.echo("--location には local か colab を指定してください。", err=True)
            raise typer.Exit(2)
        cfg = load_cfg()
        repo = open_repository(cfg)
        try:
            if repo.get_session(session_id) is None:
                typer.echo(f"セッションが見つかりません: {session_id}", err=True)
                raise typer.Exit(1)
            if location is not None:
                repo.update_session(session_id, locations={s.value: location for s in COLAB_STEPS})
                where = "Colab（音声を含む）" if location == "colab" else "この Mac"
                typer.echo(f"{session_id}: 文字起こし・話者分離・要約を {where} で処理します。")
                if location == "colab" and not cfg.colab.enabled:
                    typer.echo(
                        "注意: Colab は既定では無効ですが、この録音は明示的に選んだので Colab で処理します。"
                        "（ほかの録音の既定は Mac のままです）"
                    )
            step = from_step or Step.preprocess
            queue.enqueue_session(repo, session_id, from_step=step)
            typer.echo(f"{session_id}: {step.value} 以降を処理待ちにしました。")
        finally:
            repo.close()

        if not wait:
            spawn_background_runner(cfg.source_path)
            typer.echo("バックグラウンドで処理を始めます（実行条件を満たすまで待つことがあります）。")
            typer.echo(f"状況は voicevault jobs {session_id} で確認できます。")
            return

        stop = threading.Event()
        watcher = threading.Thread(target=_watch_progress, args=(cfg, session_id, stop), daemon=True)
        watcher.start()
        try:
            report = runner.run_pending(cfg, session_id=session_id, ignore_conditions=True)
            if report.skipped_reason == "already_running":
                # e.g. the background runner started by `import`: it processes this session too.
                typer.echo("別のランナーが処理中です。終わるのを待ちます（Ctrl-C で待つのをやめても処理は続きます）。")
            while report.skipped_reason == "already_running":
                time.sleep(WAIT_POLL_SECONDS)
                report = runner.run_pending(cfg, session_id=session_id, ignore_conditions=True)
        finally:
            stop.set()
            watcher.join(timeout=5)
        repo = open_repository(cfg)
        try:
            session = repo.get_session(session_id)
            label = SESSION_STATUS_LABELS.get(session.status, session.status.value) if session else "?"
            typer.echo(f"{session_id}: {label}")
            for job in repo.list_jobs(session_id):
                if job.state is JobState.failed:
                    typer.echo(f"  失敗 {job.step.value}: {job.error}", err=True)
        finally:
            repo.close()
        if session_id in report.failed or (session and session.status.value == "failed"):
            raise typer.Exit(1)

    @app.command("stop")
    def stop(
        session_id: Annotated[
            str | None,
            typer.Argument(metavar="[ID]", help="セッションID（省略するとランナーが今している処理だけを止めます）。"),
        ] = None,
        timeout: Annotated[
            float, typer.Option("--timeout", min=1.0, help="停止を待つ秒数（過ぎたら強制終了します）。")
        ] = 15.0,
    ) -> None:
        """処理を停止します（停止したジョブは再処理でやり直せます）。"""
        from voicevault.jobs import control

        cfg = load_cfg()
        if session_id is not None:
            repo = open_repository(cfg)
            try:
                if repo.get_session(session_id) is None:
                    typer.echo(f"セッションが見つかりません: {session_id}", err=True)
                    raise typer.Exit(1)
            finally:
                repo.close()
        typer.echo("停止しています…")
        result = control.request_stop(cfg, session_id=session_id, timeout=timeout)
        typer.echo(result.message)
        if result.cancelled_jobs:
            hint = f"voicevault process {session_id}" if session_id else "voicevault process <ID>"
            typer.echo(f"やり直すには {hint} を実行してください。")

    @app.command("audit")
    def audit(
        session_id: Annotated[
            str | None, typer.Option("--session", help="このセッションの記録だけを表示します。")
        ] = None,
        limit: Annotated[int, typer.Option("--limit", "-n", min=1, help="表示する件数。")] = 50,
    ) -> None:
        """外部（Colab など）へ送ったデータの記録を表示します。"""
        cfg = load_cfg()
        repo = open_repository(cfg)
        try:
            rows = repo.list_audit(session_id=session_id, limit=limit)
        finally:
            repo.close()
        if not rows:
            typer.echo("外部送信の記録はありません。")
            return
        table = [
            [
                str(r["at"]),
                str(r["kind"]),
                str(r["destination"]),
                str(r["session_id"] or "-"),
                f"{r['bytes']:,}" if r.get("bytes") is not None else "-",
                (str(r["sha256"])[:12] if r.get("sha256") else "-"),
            ]
            for r in rows
        ]
        typer.echo(format_table(["日時", "種類", "送信先", "セッション", "バイト数", "SHA-256"], table))

    @app.command("jobs")
    def jobs(
        session_id: Annotated[
            str | None, typer.Argument(metavar="[ID]", help="セッションID（省略すると全体）。")
        ] = None,
    ) -> None:
        """ジョブの状態を表示します。"""
        cfg = load_cfg()
        repo = open_repository(cfg)
        try:
            if session_id is not None:
                if repo.get_session(session_id) is None:
                    typer.echo(f"セッションが見つかりません: {session_id}", err=True)
                    raise typer.Exit(1)
                job_list = repo.list_jobs(session_id)
                if not job_list:
                    typer.echo("このセッションにはジョブがありません（voicevault process で登録できます）。")
                    return
            else:
                all_jobs = repo.list_jobs()
                unfinished = {j.session_id for j in all_jobs if j.state not in (JobState.done, JobState.skipped)}
                job_list = [j for j in all_jobs if j.session_id in unfinished]
                if not job_list:
                    typer.echo("処理待ちのジョブはありません。")
                    return
            typer.echo(
                format_table(
                    ["セッション", "ステップ", "状態", "進捗", "試行", "エラー"], [_job_row(j) for j in job_list]
                )
            )
        finally:
            repo.close()

    @app.command("doctor")
    def doctor(
        json_: Annotated[bool, typer.Option("--json", help="JSON で出力します。")] = False,
        online: Annotated[
            bool, typer.Option("--online", help="通信が必要な確認（モデルの利用条件）も行います。")
        ] = False,
    ) -> None:
        """環境を診断します。"""
        from voicevault import doctor as doctor_mod

        cfg = load_cfg()
        checks = doctor_mod.run_checks(cfg, online=online)
        failed = doctor_mod.has_failures(checks)
        if json_:
            typer.echo(
                json.dumps({"ok": not failed, "checks": [asdict(c) for c in checks]}, ensure_ascii=False, indent=2)
            )
        else:
            for c in checks:
                typer.echo(f"{CHECK_MARKS.get(c.status, '?')} {c.name}: {c.detail}")
                if c.hint and c.status != "ok":
                    typer.echo(f"    → {c.hint}")
            counts = {s: sum(1 for c in checks if c.status == s) for s in ("ok", "warn", "fail")}
            typer.echo(f"\n✓ {counts['ok']}  ! {counts['warn']}  ✗ {counts['fail']}")
        if failed:
            raise typer.Exit(1)

    device_app = typer.Typer(help="録音機器を調べます。", no_args_is_help=True)
    app.add_typer(device_app, name="device")

    @device_app.command("probe")
    def probe(
        json_: Annotated[bool, typer.Option("--json", help="JSON で出力します。")] = False,
        profile: Annotated[bool, typer.Option("--profile", help="デバイスプロファイルの雛形を出力します。")] = False,
    ) -> None:
        """接続中の機器と入力デバイスを調べます。"""
        from voicevault import probe as probe_mod

        cfg = load_cfg()
        result = probe_mod.probe_devices(cfg)
        if json_:
            typer.echo(json.dumps(result, ensure_ascii=False, indent=2, default=str))
        elif profile:
            typer.echo(probe_mod.profile_template(result))
        else:
            _print_probe(result)

    @app.command("install-agent")
    def install_agent() -> None:
        """launchd に登録します（run-once と、自動録音が ON なら監視プロセス）。"""
        from voicevault import launchd

        cfg = load_cfg()
        try:
            installed = launchd.install_agents(cfg)
        except launchd.LaunchctlError as e:
            typer.echo(str(e), err=True)
            raise typer.Exit(1) from e
        if launchd.dry_run():
            typer.echo("（VOICEVAULT_LAUNCHCTL_DRYRUN=1: launchctl は実行していません）")
        for p in installed:
            typer.echo(f"登録しました: {p}")
        if not cfg.input.auto_record.enabled:
            typer.echo("自動録音が OFF のため、監視プロセス（watch）は登録していません。")
        else:
            typer.echo(
                "監視プロセスは launchd から起動するため、マイクの使用許可が別に必要になることがあります。"
                "初回の自動録音で無音にならないか確認してください。"
            )
        typer.echo("確認: voicevault doctor、または launchctl print gui/$(id -u)/" + launchd.RUNONCE_LABEL)

    @app.command("uninstall-agent")
    def uninstall_agent() -> None:
        """launchd の登録を解除します。"""
        from voicevault import launchd

        launchd.uninstall_agents()
        if launchd.dry_run():
            typer.echo("（VOICEVAULT_LAUNCHCTL_DRYRUN=1: launchctl は実行していません）")
        typer.echo(f"登録を解除し、plist を削除しました（{launchd.launch_agents_dir()}）。")
        typer.echo("確認: voicevault doctor")

    models_app = typer.Typer(help="モデルを管理します。", no_args_is_help=True)
    app.add_typer(models_app, name="models")

    @models_app.command("pull")
    def pull(
        kind: Annotated[
            ModelKind, typer.Argument(help="取得するモデル（asr・diarization・llm・all）。")
        ] = ModelKind.all,
    ) -> None:
        """モデルをダウンロードします。"""
        cfg = load_cfg()
        kinds = [ModelKind.asr, ModelKind.diarization, ModelKind.llm] if kind is ModelKind.all else [kind]
        failures = 0
        for k in kinds:
            typer.echo(f"[{k.value}] 取得しています…")
            try:
                if k is ModelKind.asr:
                    from voicevault.pipeline.asr.models import ensure_asr_model

                    typer.echo(f"[asr] 使用するモデル: {ensure_asr_model(cfg, download=True)}")
                elif k is ModelKind.diarization:
                    from voicevault.speakers.diarize import ensure_pipeline

                    ensure_pipeline(cfg)
                    typer.echo("[diarization] 準備ができました。")
                else:
                    from voicevault.summarize.llm import ensure_model

                    ensure_model(cfg)
                    typer.echo("[llm] 準備ができました。")
            except NotImplementedError:
                failures += 1
                typer.echo(f"[{k.value}] まだ実装されていません。", err=True)
            except Exception as e:  # noqa: BLE001 - show any download/auth problem to the user
                failures += 1
                typer.echo(f"[{k.value}] 失敗しました: {e}", err=True)
        if failures:
            raise typer.Exit(1)


def _print_probe(result: dict) -> None:
    typer.echo("== ボリューム（/Volumes） ==")
    volumes = result.get("volumes", [])
    if not volumes:
        typer.echo("  外部ボリュームは見つかりませんでした（TX を USB で接続してください）。")
    for v in volumes:
        typer.echo(
            f"- {v.get('name')}  [{v.get('fs') or '?'}]  合計 {_human_bytes(v.get('total_bytes'))} / "
            f"空き {_human_bytes(v.get('free_bytes'))}  音声ファイル {v.get('audio_file_count', 0)} 件"
        )
        if v.get("error"):
            typer.echo(f"    エラー: {v['error']}")
        for e in v.get("tree", [])[:40]:
            typer.echo(f"    {e['path']}" + (f"  ({_human_bytes(e['size'])})" if e.get("size") is not None else ""))
        for f in v.get("audio_files", []):
            ff = f.get("ffprobe") or {}
            if "error" in ff:
                desc = f"ffprobe エラー: {ff['error']}"
            else:
                desc = (
                    f"{ff.get('codec')} {ff.get('sample_rate')}Hz {ff.get('channels')}ch "
                    f"{ff.get('sample_format')} {(ff.get('duration_ms') or 0) / 1000:.1f}秒"
                )
            typer.echo(f"  * {f['path']}: {desc}")
            bext = f.get("bext")
            typer.echo(f"      bext: {json.dumps(bext, ensure_ascii=False, default=str) if bext else 'なし'}")
    typer.echo("\n== オーディオ入力（PortAudio） ==")
    for d in result.get("audio_inputs", []):
        typer.echo(
            f"- [{d['index']}] {d['name']}  {d.get('max_input_channels')}ch {d.get('default_samplerate')}Hz"
            + ("  (既定)" if d.get("default") else "")
        )
    typer.echo("\n== USB 機器 ==")
    for u in result.get("usb_devices", []):
        typer.echo(f"- {u.get('name')}  {u.get('usb_id') or '-'}" + ("  ← DJI" if u.get("is_dji") else ""))
    if not result.get("usb_devices"):
        typer.echo("  （取得できた USB 機器はありません）")
    typer.echo("\n== Bluetooth（接続中） ==")
    connected = [b for b in result.get("bluetooth", []) if b.get("connected")]
    for b in connected:
        typer.echo(f"- {b['name']}  {b.get('minor_type') or ''}")
    if not connected:
        typer.echo("  （接続中の機器はありません）")
    for err in result.get("errors", []):
        typer.echo(f"! {err}", err=True)
