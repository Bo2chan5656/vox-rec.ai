"""Start a detached background runner (design §8).

Set ``VOICEVAULT_NO_SPAWN=1`` to turn :func:`spawn_background_runner` into a no-op
(the test fixtures do this so finalize/import code paths never start real runners).
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path

from voicevault.config import ENV_CONFIG

log = logging.getLogger("voicevault.jobs.spawn")

ENV_NO_SPAWN = "VOICEVAULT_NO_SPAWN"


def runner_command() -> list[str]:
    """argv of the background runner."""
    return [sys.executable, "-m", "voicevault", "run-once", "--no-ingest"]


def spawn_background_runner(config_path: Path | None = None) -> None:
    """Launch ``python -m voicevault run-once --no-ingest`` detached from this process.

    The child gets its own session (survives our exit), no stdio, and inherits the
    environment; ``config_path`` is passed as ``VOICEVAULT_CONFIG``. If another runner is
    already active, the child exits immediately (runner.lock), so calling this often is fine.
    """
    if os.environ.get(ENV_NO_SPAWN):
        log.debug("spawn_background_runner disabled by %s", ENV_NO_SPAWN)
        return
    env = os.environ.copy()
    if config_path is not None:
        env[ENV_CONFIG] = str(Path(config_path).expanduser())
    try:
        subprocess.Popen(
            runner_command(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            close_fds=True,
            cwd="/",
            env=env,
        )
    except OSError as e:
        log.error("failed to start background runner: %s", e)
