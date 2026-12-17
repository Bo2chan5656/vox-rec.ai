"""Common interface passed to every pipeline step (design §6.1)."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from voicevault.config import Config
from voicevault.db import Repository
from voicevault.models import Session, SourceFile
from voicevault.paths import Paths

if TYPE_CHECKING:
    from voicevault.colab.session import ColabSession


def _no_progress(_value: float) -> None:
    return None


@dataclass
class StepContext:
    session: Session
    repo: Repository
    paths: Paths
    config: Config
    log: logging.Logger
    progress: Callable[[float], None] = field(default=_no_progress)
    """Report progress 0.0-1.0 (written to jobs.progress by the runner; may be throttled)."""
    colab: Callable[[], ColabSession] | None = None
    """Set by the runner for colab jobs only (design §13.3). Calling it returns the run's ColabSession,
    renting a VM first if needed; may raise ``voicevault.colab.errors.ColabUnavailable``."""

    def session_dir(self) -> Path:
        return self.paths.session_dir(self.session.id)

    def work_dir(self) -> Path:
        """``<session_dir>/work``, created if missing."""
        d = self.paths.work_dir(self.session.id)
        d.mkdir(parents=True, exist_ok=True)
        return d

    def source_files(self) -> list[SourceFile]:
        """The session's source files in seq order."""
        return self.repo.list_source_files(self.session.id)

    def abs_path(self, rel: str) -> Path:
        """Absolute path of a data_dir-relative path (as stored in the DB)."""
        return self.paths.abs(rel)
