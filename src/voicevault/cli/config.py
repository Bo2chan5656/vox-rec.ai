"""CLI: ``version``, ``config show|path|init|set-secret`` (基盤)."""

import re
from typing import Annotated

import typer

from voicevault import __version__
from voicevault.cli._common import load_cfg
from voicevault.config import default_config_path, dump_config_yaml, write_default_config


def register(app: typer.Typer) -> None:
    @app.command("version")
    def version() -> None:
        """バージョンを表示します。"""
        typer.echo(f"voicevault {__version__}")

    config_app = typer.Typer(help="設定ファイルを表示・作成します。", no_args_is_help=True)
    app.add_typer(config_app, name="config")

    @config_app.command("show")
    def show() -> None:
        """実際に使われる設定（既定値と環境変数を反映したもの）を YAML で表示します。"""
        typer.echo(dump_config_yaml(load_cfg()), nl=False)

    @config_app.command("path")
    def path() -> None:
        """設定ファイルの場所を表示します。"""
        typer.echo(str(default_config_path()))

    @config_app.command("init")
    def init(
        force: Annotated[bool, typer.Option("--force", "-f", help="既にあっても既定の設定で上書きします。")] = False,
    ) -> None:
        """コメント付きの既定の設定ファイルを作成します。"""
        try:
            p = write_default_config(overwrite=force)
        except FileExistsError as e:
            typer.echo(f"設定ファイルは既にあります: {e}（上書きするには --force）", err=True)
            raise typer.Exit(1) from e
        typer.echo(f"設定ファイルを作成しました: {p}")

    @config_app.command("set-secret")
    def set_secret_cmd(
        name: Annotated[str, typer.Argument(metavar="NAME", help="秘密情報の名前（例: hf_token）。")],
        delete: Annotated[bool, typer.Option("--delete", help="キーチェーンから削除します。")] = False,
    ) -> None:
        """秘密情報（Hugging Face のトークンなど）を macOS のキーチェーンに保存します。値は入力を求められます。"""
        from voicevault import secrets

        if not re.fullmatch(r"[a-z][a-z0-9_]{0,63}", name):
            typer.echo("名前は英小文字・数字・_ で指定してください（例: hf_token）。", err=True)
            raise typer.Exit(2)
        try:
            if delete:
                secrets.delete_secret(name)
                typer.echo(f"キーチェーンから削除しました: {name}")
                return
            value = typer.prompt(f"{name} の値（入力は表示されません）", hide_input=True).strip()
            if not value:
                typer.echo("値が空のため保存しませんでした。", err=True)
                raise typer.Exit(1)
            secrets.set_secret(name, value)
        except typer.Exit:
            raise
        except Exception as e:  # noqa: BLE001 - keyring backends raise various errors
            typer.echo(f"キーチェーンに保存できませんでした: {e}", err=True)
            raise typer.Exit(1) from e
        typer.echo(f"キーチェーンに保存しました: {name}（サービス名 {secrets.SERVICE}）")
