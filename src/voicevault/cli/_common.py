"""Helpers shared by the CLI modules."""

import typer

from voicevault.config import Config, load_config
from voicevault.db import Repository, open_repo
from voicevault.paths import Paths


def load_cfg() -> Config:
    """Load the config; on a broken config file print a Japanese error and exit 1."""
    try:
        return load_config()
    except Exception as e:  # noqa: BLE001 - YAML/validation errors are shown to the user
        typer.echo(f"設定ファイルを読み込めません: {e}", err=True)
        raise typer.Exit(1) from e


def open_repository(cfg: Config) -> Repository:
    """Open the database for ``cfg`` (creates the data directory if needed)."""
    return open_repo(Paths.from_config(cfg))
