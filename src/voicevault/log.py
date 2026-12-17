"""Logging setup (local files only, no telemetry; OPS-05).

Policy: never log transcript or summary text at INFO or above. Content may be logged at DEBUG
only (e.g. a short preview while debugging); INFO logs carry IDs, counts, durations, paths.
"""

from __future__ import annotations

import logging
import logging.handlers
import os
import sys

from voicevault.paths import Paths

ROOT_LOGGER = "voicevault"
LOG_FORMAT = "%(asctime)s %(levelname)s [%(process)d] %(name)s: %(message)s"
_HANDLER_MARK = "_voicevault_handler"


def setup_logging(
    paths: Paths,
    component: str,
    *,
    level: int | None = None,
    stderr_level: int = logging.WARNING,
) -> logging.Logger:
    """Configure the ``voicevault`` logger tree and return ``voicevault.<component>``.

    - ``logs/<component>.log``: rotating (5 MB x 5), level ``level`` (default INFO, or
      ``$VOICEVAULT_LOG_LEVEL``)
    - stderr: ``stderr_level`` (default WARNING)

    Idempotent: handlers added by a previous call are replaced.
    """
    if level is None:
        level = logging.getLevelName(os.environ.get("VOICEVAULT_LOG_LEVEL", "INFO").upper())
        if not isinstance(level, int):
            level = logging.INFO
    root = logging.getLogger(ROOT_LOGGER)
    for h in list(root.handlers):
        if getattr(h, _HANDLER_MARK, False):
            root.removeHandler(h)
            h.close()
    root.setLevel(min(level, stderr_level))
    root.propagate = False
    fmt = logging.Formatter(LOG_FORMAT)

    paths.logs.mkdir(parents=True, exist_ok=True)
    fh = logging.handlers.RotatingFileHandler(
        paths.logs / f"{component}.log", maxBytes=5 * 1024 * 1024, backupCount=5, encoding="utf-8"
    )
    fh.setLevel(level)
    fh.setFormatter(fmt)
    setattr(fh, _HANDLER_MARK, True)
    root.addHandler(fh)

    sh = logging.StreamHandler(sys.stderr)
    sh.setLevel(stderr_level)
    sh.setFormatter(fmt)
    setattr(sh, _HANDLER_MARK, True)
    root.addHandler(sh)

    return logging.getLogger(f"{ROOT_LOGGER}.{component}")
