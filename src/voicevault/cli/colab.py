"""CLI: ``voicevault colab status|enable|disable|cleanup|test|usage`` (owner: G4; ``usage``: U, design §13.7・§15)."""

from __future__ import annotations

import time
import unicodedata
from typing import Annotated

import typer

from voicevault import config as config_mod
from voicevault.cli._common import load_cfg
from voicevault.colab.cli import ColabCLI
from voicevault.colab.errors import ColabAuthRequired, ColabError
from voicevault.colab.session import ColabSession, cleanup_orphans
from voicevault.colab.usage import fetch_usage, usage_summary
from voicevault.config import Config
from voicevault.db import open_repo
from voicevault.ids import parse_iso
from voicevault.jobs.runner import _runner_lock
from voicevault.paths import Paths

LOW_BALANCE = 10.0
LOGIN_HINT = "ターミナルで colab usage を一度実行し、表示される手順で Google アカウントにログインしてください。"
BUSY_MESSAGE = "処理中のため実行できません。処理が終わってからもう一度実行してください。"
PRESET_LABELS = {
    "local": "local（すべて Mac で処理）",
    "colab": "colab（文字起こし・話者分離・要約を Colab で処理。音声と録音のメモを Google Colab に送ります）",
    "colab-text": "colab-text（要約だけ Colab で処理。テキスト（文字起こしとメモ）だけを送ります）",
}


def _num(value: float | None) -> str:
    return "不明" if value is None else f"{value:g}"


def inspect(cfg: Config, cli: ColabCLI) -> dict:
    """Probe the Colab CLI. Returns a dict with ``binary``, ``login``, ``usage``, ``vms``, ``problems``."""
    info: dict = {"binary": cli.binary(), "login": None, "usage": None, "vms": [], "problems": []}
    if not info["binary"]:
        info["problems"].append(
            "Colab CLI（colab）が見つかりません。uv tool install google-colab-cli で入れてください。"
        )
        return info
    try:
        info["usage"] = cli.usage()
        info["login"] = True
    except ColabAuthRequired:
        info["login"] = False
        info["problems"].append("Colab CLI にログインしていません。" + LOGIN_HINT)
        return info
    except ColabError as e:
        info["login"] = False
        info["problems"].append(f"Colab CLI の状態を取得できません: {e}")
        return info
    balance = (info["usage"] or {}).get("balance")
    if balance is not None and balance < LOW_BALANCE:
        info["problems"].append(f"コンピュートユニットの残りが少なくなっています（{balance:g}）。")
    try:
        prefix = cfg.colab.session_prefix + "-"
        info["vms"] = [n for n in cli.sessions() if n.startswith(prefix)]
    except ColabError as e:
        info["problems"].append(f"稼働中の VM を取得できません: {e}")
    return info


def _show(cfg: Config, info: dict) -> None:
    typer.echo(f"Colab CLI: {info['binary'] or '見つかりません'}")
    if info["login"] is True:
        typer.echo("ログイン: OK")
        usage = info["usage"] or {}
        typer.echo(
            f"残りのコンピュートユニット: {_num(usage.get('balance'))}／消費レート: {_num(usage.get('rate'))} /時間"
        )
    elif info["login"] is False:
        typer.echo("ログイン: 未ログイン")
    vms = info["vms"]
    typer.echo("稼働中の VoiceVault の VM: " + ("、".join(vms) if vms else "なし"))
    if vms:
        typer.echo("  （残っている VM は voicevault colab cleanup で止められます）")
    typer.echo(f"有効: {'はい' if cfg.colab.enabled else 'いいえ'}")
    typer.echo(f"処理の既定: {PRESET_LABELS.get(cfg.processing.preset, cfg.processing.preset)}")
    if cfg.colab.enabled and cfg.processing.preset == "local":
        typer.echo("  （preset が local のため、セッションごとに指定しない限り Colab は使われません）")
    for problem in info["problems"]:
        typer.echo(f"! {problem}")


def _fmt_local(iso: str | None) -> str:
    if not iso:
        return "—"
    try:
        return parse_iso(iso).astimezone().strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return iso


def _pad(text: str, width: int) -> str:
    """Left-justify by display width (full-width characters count as 2)."""
    w = sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)
    return text + " " * max(0, width - w)


def show_usage(cfg: Config, paths: Paths, cli: ColabCLI, days: int) -> None:
    """``voicevault colab usage``: live balance (recorded with source ``cli``), totals and the history."""
    live_error = None
    if cli.binary() is None:
        live_error = "Colab CLI が見つからないため、残高は前回の記録を表示します。"
    else:
        try:
            fetch_usage(cfg, paths, source="cli", cli=cli, timeout=30.0)
        except ColabAuthRequired:
            live_error = "Colab CLI にログインしていないため、残高は前回の記録を表示します。" + LOGIN_HINT
        except ColabError as e:
            live_error = f"残高を取得できませんでした（前回の記録を表示します）: {e}"
    with open_repo(paths) as repo:
        s = usage_summary(repo, cfg, days=days)
    bal = s["balance"]
    if bal and bal.get("balance") is not None:
        typer.echo(f"残高: {bal['balance']:,.2f} CU（{_fmt_local(bal['at'])} 時点）")
    else:
        typer.echo("残高: 不明")
    if live_error:
        typer.echo(f"! {live_error}")
    for label, t in (("今月の推定使用量", s["month"]), (f"過去 {s['days']} 日", s["period"])):
        yen = f"（{t['yen_label']}）" if t["yen_label"] else ""
        typer.echo(f"{label}: {t['cu_label']} CU{yen}・VM {t['vms']} 台・{t['duration_label']}")
    if s["running"]["count"]:
        typer.echo(f"使用中の VM: {s['running']['count']} 台")
    if s["remaining"]:
        parts = [f"{r['gpu']} {r['label']}（{r['rate_kind']} {r['rate_label']}）" for r in s["remaining"]]
        typer.echo("残りの目安: " + "、".join(parts))
    typer.echo("")
    if not s["vms"]:
        typer.echo(f"過去 {s['days']} 日に借りた VM はありません。")
    else:
        typer.echo(f"VM の履歴（過去 {s['days']} 日）")
        header = [("開始日時", 17), ("GPU", 5), ("時間", 11), ("推定 CU", 9), ("レート", 18), ("状態", 14)]
        typer.echo("  ".join(_pad(h, w) for h, w in header) + "  録音")
        for v in s["vms"]:
            recs = "、".join(r["title"] for r in v["sessions"]) or "—"
            cells = [
                _fmt_local(v["opened_at"]),
                v["gpu_label"],
                v["duration_label"],
                v["cu_label"],
                f"{v['rate_label']}（{v['rate_kind']}）",
                v["status_label"],
            ]
            typer.echo("  ".join(_pad(c, w) for c, (_, w) in zip(cells, header, strict=True)) + "  " + recs)
    if s["sessions"]:
        typer.echo("")
        typer.echo("録音ごとの使用量（推定 CU の多い順）")
        for r in s["sessions"][:20]:
            cu, secs = _pad(r["cu_label"], 9), _pad(r["duration_label"], 11)
            typer.echo(f"  {cu} CU  {secs}  {r['gpu_label']}  {r['title']}")
    typer.echo("")
    typer.echo("推定 CU は VM を借りていた時間 × 消費レートの目安です（Colab 側の残高の反映は遅れることがあります）。")


def register(app: typer.Typer) -> None:
    colab_app = typer.Typer(help="Colab（クラウドの GPU）での処理を管理します。", no_args_is_help=True)

    def _cli(cfg: Config) -> ColabCLI:
        return ColabCLI(cfg, Paths.from_config(cfg).ensure())

    @colab_app.command("status")
    def status() -> None:
        """Colab CLI・ログイン・残高・稼働中の VM と、現在の設定を表示します。"""
        cfg = load_cfg()
        _show(cfg, inspect(cfg, _cli(cfg)))

    @colab_app.command("enable")
    def enable(
        preset: Annotated[
            str,
            typer.Option(
                "--preset",
                help="colab（音声を含む）、colab-text（要約のみ）、local（Colab を有効にするが、"
                "処理場所を Colab にしたセッションだけで使う）。",
            ),
        ] = "colab",
    ) -> None:
        """Colab での処理を有効にします（--preset local なら、処理場所を Colab にしたセッションだけで使います）。"""
        if preset not in ("colab", "colab-text", "local"):
            typer.echo("--preset には colab・colab-text・local のどれかを指定してください。", err=True)
            raise typer.Exit(2)
        load_cfg()
        try:
            config_mod.set_config_value("colab.enabled", True)
            cfg = config_mod.set_config_value("processing.preset", preset)
        except Exception as e:  # noqa: BLE001 - validation / file errors
            typer.echo(f"設定を書き込めません: {e}", err=True)
            raise typer.Exit(1) from e
        typer.echo(f"Colab を有効にしました（preset: {preset}）。")
        if preset == "colab":
            typer.echo(
                "注意: 音声データが Google Colab の VM に送られます（録音のメモがあれば、メモも送ります）。"
                "送った記録は voicevault audit で確認できます。"
            )
        elif preset == "local":
            typer.echo(
                "注意: 処理場所を Colab にしたセッション（Web UI の「処理場所」か "
                "voicevault process ID --location colab）以外は、何も送られず Mac で処理します。"
            )
        else:
            typer.echo(
                "注意: 要約のために文字起こしと録音のメモのテキストが Google Colab の VM に送られます"
                "（音声は送りません）。"
            )
        info = inspect(cfg, _cli(cfg))
        _show(cfg, info)
        if info["problems"]:
            typer.echo(
                "Colab を使う準備がまだ整っていません。上の注意を解消してください"
                "（解消するまで処理は待機するか Mac で行います）。"
            )
        else:
            typer.echo("準備できています。voicevault colab test で動作を確認できます。")

    @colab_app.command("disable")
    def disable() -> None:
        """Colab での処理を無効にします（すべて Mac で処理します）。"""
        load_cfg()
        try:
            config_mod.set_config_value("colab.enabled", False)
        except Exception as e:  # noqa: BLE001
            typer.echo(f"設定を書き込めません: {e}", err=True)
            raise typer.Exit(1) from e
        typer.echo("Colab を無効にしました。以後はすべて Mac で処理します。")

    @colab_app.command("cleanup")
    def cleanup() -> None:
        """残っている VoiceVault の Colab VM を止めます。"""
        cfg = load_cfg()
        paths = Paths.from_config(cfg).ensure()
        # Take the runner lock: a running runner owns a VM (run/colab.json) that must not be stopped
        # from here, and a second VM user must not overwrite run/colab.json.
        with _runner_lock(paths) as got:
            if not got:
                typer.echo(BUSY_MESSAGE, err=True)
                raise typer.Exit(1)
            try:
                stopped = cleanup_orphans(cfg, paths, cli=ColabCLI(cfg, paths))
            except ColabError as e:
                typer.echo(f"後片付けできませんでした: {e}", err=True)
                raise typer.Exit(1) from e
        if stopped:
            typer.echo("止めた VM: " + "、".join(stopped))
        else:
            typer.echo("止める VM はありませんでした。")

    @colab_app.command("test")
    def test() -> None:
        """VM を借りて動作を確認します（コンピュートユニットを少し消費します）。"""
        cfg = load_cfg()
        paths = Paths.from_config(cfg).ensure()
        with _runner_lock(paths) as got:  # same lock as the runner: never touch a VM it may be using
            if not got:
                typer.echo(BUSY_MESSAGE, err=True)
                raise typer.Exit(1)
            typer.echo("VM を借りて動作を確認します。コンピュートユニットを少し消費します。")
            session: ColabSession | None = None
            try:
                t0 = time.monotonic()
                session = ColabSession(cfg, paths, cli=ColabCLI(cfg, paths))
                session.open()
                t1 = time.monotonic()
                typer.echo(f"VM を用意しました: {session.name}（{session.accelerator}）— {t1 - t0:.1f} 秒")
                result = session.call("ping", {})
                t2 = time.monotonic()
                typer.echo(f"GPU: {result.get('gpu') or '不明'}")
                typer.echo(f"Python: {result.get('python') or '不明'}")
                typer.echo(f"呼び出し: {t2 - t1:.1f} 秒")
            except ColabAuthRequired as e:
                typer.echo(f"{e}\n{LOGIN_HINT}", err=True)
                raise typer.Exit(1) from e
            except ColabError as e:
                typer.echo(f"テストに失敗しました: {e}", err=True)
                raise typer.Exit(1) from e
            finally:
                if session is not None:
                    try:
                        session.close()
                        typer.echo("VM を停止しました。")
                    except Exception as e:  # noqa: BLE001 - best effort; cleanup can retry
                        typer.echo(f"VM の停止に失敗しました（voicevault colab cleanup で止められます）: {e}", err=True)
        typer.echo("OK: Colab で処理できます。")

    @colab_app.command("usage")
    def usage(
        days: Annotated[int, typer.Option("--days", min=1, max=366, help="集計する日数（今日を含む）。")] = 30,
    ) -> None:
        """Colab の残高と、VM ごと・録音ごとの使用量（推定）を表示します。"""
        cfg = load_cfg()
        paths = Paths.from_config(cfg).ensure()
        show_usage(cfg, paths, _cli(cfg), days)

    app.add_typer(colab_app, name="colab")
