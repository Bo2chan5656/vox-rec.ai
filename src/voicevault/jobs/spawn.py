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


def runner_command(force: bool = False) -> list[str]:
    """argv of the background runner (``force``: ignore the power / idle run conditions)."""
    return [sys.executable, "-m", "voicevault", "run-once", "--no-ingest", *(["--force"] if force else [])]


def spawn_background_runner(config_path: Path | None = None, *, force: bool = False) -> None:
    """Launch ``python -m voicevault run-once --no-ingest`` detached from this process.

    The child gets its own session (survives our exit), no stdio, and inherits the
    environment; ``config_path`` is passed as ``VOICEVAULT_CONFIG``. If another runner is
    already active, the child exits immediately (runner.lock), so calling this often is fine.
    ``force`` adds ``--force``: process now, whatever the run conditions say (design §20). It has no
    effect on a runner that is already active.
    """
    if os.environ.get(ENV_NO_SPAWN):
        log.debug("spawn_background_runner disabled by %s", ENV_NO_SPAWN)
        return
    env = os.environ.copy()
    if config_path is not None:
        env[ENV_CONFIG] = str(Path(config_path).expanduser())
    try:
        subprocess.Popen(
            runner_command(force),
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
