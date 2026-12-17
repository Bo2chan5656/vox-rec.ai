"""Typer application ``voicevault`` (design §10).

Each ``cli/<module>.py`` exposes ``register(app: typer.Typer) -> None`` that adds its commands
(and sub-apps) to the root app. Owners: config (基盤), rec (A), ingest/session (B),
speakers (D1), summary (D2), ops (E), ui (F).
"""

import typer

from voicevault.cli import colab as _colab
from voicevault.cli import config as _config
from voicevault.cli import ingest as _ingest
from voicevault.cli import ops as _ops
from voicevault.cli import qa as _qa
from voicevault.cli import rec as _rec
from voicevault.cli import session as _session
from voicevault.cli import speakers as _speakers
from voicevault.cli import summary as _summary
from voicevault.cli import ui as _ui

app = typer.Typer(
    name="voicevault",
    help="VoiceVault: 録音 → 文字起こし → 話者分離 → 要約 をローカルで行います。",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)

for _module in (_config, _rec, _ingest, _session, _speakers, _summary, _qa, _ops, _colab, _ui):
    _module.register(app)


def main() -> None:
    """Console-script entry point."""
    app()
