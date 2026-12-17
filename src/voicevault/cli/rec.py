"""CLI: ``rec start|stop|status|pause|resume|serve``, ``rec auto on|off|status``, ``watch`` (owner: A).

The service-side modules (numpy, soundfile, sounddevice) are imported only by ``rec serve`` and
``watch``; the other commands talk to the service through :mod:`voicevault.recorder.client`.
"""

from __future__ import annotations

from typing import Annotated, Any

import typer

from voicevault.cli._common import load_cfg

STATE_LABELS = {
    "idle": "待機中（録音していません）",
    "waiting": "TX の信号待ち（自動録音）",
    "recording": "録音中",
    "suspended": "一時的に切断中",
    "paused": "一時停止中",
    "error": "エラー",
}
KIND_LABELS = {"auto": "自動", "manual": "手動"}
MODE_LABELS = {"auto": "自動録音（watch）", "manual": "手動録音"}


def _fmt_elapsed(seconds: float | None) -> str:
    if seconds is None:
        return "-"
    s = int(seconds)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def format_status(st: dict[str, Any]) -> list[str]:
    """Human-readable lines for a status dict (Japanese)."""
    state = str(st.get("state") or "")
    label = STATE_LABELS.get(state, state)
    kind = st.get("kind")
    if kind and state in ("recording", "suspended", "paused"):
        label += f"（{KIND_LABELS.get(kind, kind)}）"
    lines = [f"状態: {label}", f"モード: {MODE_LABELS.get(str(st.get('mode')), st.get('mode'))}"]
    device = st.get("device")
    if device:
        trig = st.get("trigger")
        lines.append(f"デバイス: {device}" + (f"（判定: {trig}）" if trig else ""))
    else:
        lines.append("デバイス: -")
    if st.get("recording_id"):
        lines.append(f"録音ID: {st['recording_id']}")
        lines.append(f"開始: {st.get('started_at') or '-'}")
        lines.append(f"経過: {_fmt_elapsed(st.get('elapsed_s'))}")
    level = st.get("level_dbfs")
    if level is None:
        lines.append("入力レベル: -")
    elif level <= -120:
        lines.append("入力レベル: 無音（全サンプルが0）")
    else:
        lines.append(f"入力レベル: {level:.1f} dBFS")
    if st.get("message"):
        lines.append(f"メッセージ: {st['message']}")
    return lines


def _fail(resp: dict) -> None:
    typer.echo(resp.get("error") or "失敗しました", err=True)
    raise typer.Exit(1)


def register(app: typer.Typer) -> None:
    rec_app = typer.Typer(help="ライブ録音を操作します。", no_args_is_help=True)
    auto_app = typer.Typer(help="自動録音（TX の電源と連動）を切り替えます。", no_args_is_help=True)
    rec_app.add_typer(auto_app, name="auto")
    app.add_typer(rec_app, name="rec")

    @rec_app.command("start")
    def start(
        device: Annotated[str | None, typer.Option("--device", "-d", help="入力デバイス名（部分一致）。")] = None,
    ) -> None:
        """録音を開始します。"""
        from voicevault.recorder import client

        cfg = load_cfg()
        resp = client.start_manual(cfg, device)
        if not resp.get("ok"):
            _fail(resp)
        st = resp.get("status") or {}
        if resp.get("message") == "すでに録音中です":
            typer.echo("すでに録音中です。")
        else:
            typer.echo("録音を開始しました。")
        for line in format_status(st):
            typer.echo(line)
        typer.echo("停止するには `voicevault rec stop` を実行してください。")

    @rec_app.command("stop")
    def stop() -> None:
        """録音を停止し、セッションにします。"""
        from voicevault.recorder import client

        cfg = load_cfg()
        resp = client.stop(cfg)
        if not resp.get("ok"):
            _fail(resp)
        sid = resp.get("session_id")
        if sid:
            typer.echo(f"録音を停止しました。セッション {sid} を作成し、処理待ちに入れました。")
        elif resp.get("discarded"):
            typer.echo("録音を停止しました。短すぎるため破棄しました。")
        else:
            typer.echo("録音を停止しました（音声がないか、セッション化を後で再試行します）。")

    @rec_app.command("status")
    def status() -> None:
        """録音サービスの状態を表示します。"""
        from voicevault.recorder import client

        cfg = load_cfg()
        st = client.get_status(cfg)
        if st is None:
            typer.echo(client.NOT_RUNNING)
            return
        for line in format_status(st):
            typer.echo(line)

    @rec_app.command("pause")
    def pause() -> None:
        """録音を一時停止します。"""
        from voicevault.recorder import client

        resp = client.pause(load_cfg())
        if not resp.get("ok"):
            _fail(resp)
        st = resp.get("status") or {}
        if st.get("recording_id"):
            typer.echo("録音を一時停止しました。`voicevault rec resume` で再開します。")
        else:
            typer.echo("自動録音を一時停止しました。`voicevault rec resume` で再開します。")

    @rec_app.command("resume")
    def resume() -> None:
        """一時停止した録音を再開します。"""
        from voicevault.recorder import client

        resp = client.resume(load_cfg())
        if not resp.get("ok"):
            _fail(resp)
        st = resp.get("status") or {}
        if st.get("state") == "suspended":
            typer.echo("再開しましたが、入力が途切れています。入力が戻ると録音を続けます。")
        elif st.get("recording_id"):
            typer.echo("録音を再開しました。")
        else:
            typer.echo("自動録音を再開しました。")

    @rec_app.command("serve", hidden=True)
    def serve(
        manual: Annotated[
            bool, typer.Option("--manual", help="手動録音モードで起動します（録音が終わると終了）。")
        ] = False,
        device: Annotated[
            str | None, typer.Option("--device", "-d", help="入力デバイス名（部分一致。手動録音モードのみ）。")
        ] = None,
    ) -> None:
        """録音サービスを起動します（内部用）。"""
        from voicevault.recorder.service import run_service

        cfg = load_cfg()
        code = run_service(cfg, mode="manual" if manual else "auto", device=device)
        raise typer.Exit(code)

    @auto_app.command("on")
    def auto_on() -> None:
        """自動録音を ON にします。"""
        _set_auto(True)

    @auto_app.command("off")
    def auto_off() -> None:
        """自動録音を OFF にします。"""
        _set_auto(False)

    @auto_app.command("status")
    def auto_status() -> None:
        """自動録音の設定と監視プロセスの状態を表示します。"""
        from voicevault import launchd
        from voicevault.recorder import client

        cfg = load_cfg()
        ar = cfg.input.auto_record
        typer.echo(f"設定: {'ON' if ar.enabled else 'OFF'}（input.auto_record.enabled）")
        try:
            agent = launchd.agent_status()
        except NotImplementedError:
            typer.echo("launchd エージェント: 不明（未実装）")
        except Exception as e:  # noqa: BLE001
            typer.echo(f"launchd エージェント: 取得できません（{e}）")
        else:
            typer.echo(f"launchd エージェント: {_format_agent(agent)}")
        st = client.get_status(cfg)
        if st is None:
            typer.echo(f"録音サービス: {client.NOT_RUNNING}")
        else:
            typer.echo("録音サービス:")
            for line in format_status(st):
                typer.echo(f"  {line}")

    @app.command("watch")
    def watch() -> None:
        """自動録音の監視プロセスを起動します（launchd から起動されます）。"""
        from voicevault.recorder.service import run_service

        cfg = load_cfg()
        raise typer.Exit(run_service(cfg, mode="auto"))


def _format_agent(agent: Any) -> str:
    """The watch agent's entry of ``launchd.agent_status()`` (``{label: {installed, loaded, pid?, last_exit?}}``)."""
    if not isinstance(agent, dict) or not agent:
        return str(agent)
    watch = next((v for k, v in agent.items() if str(k).endswith("watch")), None)
    if not isinstance(watch, dict):
        return "未登録"
    if not watch.get("installed") and not watch.get("loaded"):
        return "未登録"
    parts = ["登録済み" if watch.get("installed") else "plist なし"]
    parts.append("読み込み済み" if watch.get("loaded") else "未読み込み")
    if watch.get("pid"):
        parts.append(f"PID {watch['pid']}")
    if watch.get("last_exit") not in (None, 0):
        parts.append(f"前回の終了コード {watch['last_exit']}")
    return "・".join(parts)


def _set_auto(enabled: bool) -> None:
    from voicevault.recorder import client

    cfg = load_cfg()
    word = "ON" if enabled else "OFF"
    try:
        client.set_auto(cfg, enabled)
    except NotImplementedError:
        typer.echo(
            f"設定は {word} にしましたが、launchd エージェントの{'登録' if enabled else '解除'}は未実装です。", err=True
        )
        raise typer.Exit(1) from None
    except Exception as e:  # noqa: BLE001
        typer.echo(f"自動録音を {word} にできませんでした: {e}", err=True)
        raise typer.Exit(1) from e
    if enabled:
        typer.echo("自動録音を ON にしました。TX の電源を入れると録音が始まります。")
    else:
        typer.echo("自動録音を OFF にしました。")
