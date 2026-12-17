"""Data-directory layout (design §3) and atomic file writes.

Layout under ``data_dir``::

    voicevault.db
    sessions/YYYY/MM/<session_id>/{source,work}/   # YYYY/MM come from the session ID
    recordings/<recording_id>/
    models/
    run/      recorder.sock, recorder.json, recorder.lock, runner.lock, runner.json, colab.json
    logs/
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from voicevault.ids import id_datetime

if TYPE_CHECKING:
    from voicevault.config import Config


@dataclass(frozen=True)
class Paths:
    data_dir: Path

    @classmethod
    def from_config(cls, cfg: Config) -> Paths:
        return cls(data_dir=Path(cfg.data_dir).expanduser())

    # --- top-level locations -------------------------------------------------
    @property
    def db(self) -> Path:
        return self.data_dir / "voicevault.db"

    @property
    def sessions(self) -> Path:
        return self.data_dir / "sessions"

    @property
    def recordings(self) -> Path:
        return self.data_dir / "recordings"

    @property
    def models(self) -> Path:
        return self.data_dir / "models"

    @property
    def run(self) -> Path:
        return self.data_dir / "run"

    @property
    def logs(self) -> Path:
        return self.data_dir / "logs"

    # --- run/ files (design §7, §8) ------------------------------------------
    @property
    def recorder_sock(self) -> Path:
        return self.run / "recorder.sock"

    @property
    def recorder_json(self) -> Path:
        return self.run / "recorder.json"

    @property
    def recorder_lock(self) -> Path:
        return self.run / "recorder.lock"

    @property
    def runner_lock(self) -> Path:
        return self.run / "runner.lock"

    # --- per-session / per-recording -----------------------------------------
    def session_dir(self, sid: str) -> Path:
        """``sessions/YYYY/MM/<sid>`` where YYYY/MM come from the ID's date. Not created."""
        dt = id_datetime(sid)
        return self.sessions / f"{dt.year:04d}" / f"{dt.month:02d}" / sid

    def source_dir(self, sid: str) -> Path:
        return self.session_dir(sid) / "source"

    def work_dir(self, sid: str) -> Path:
        return self.session_dir(sid) / "work"

    def recording_dir(self, rid: str) -> Path:
        return self.recordings / rid

    # --- relative <-> absolute -------------------------------------------------
    def rel(self, path: Path) -> str:
        """Path relative to data_dir as a POSIX string (what the DB stores)."""
        return Path(path).resolve().relative_to(self.data_dir.resolve()).as_posix()

    def abs(self, rel: str) -> Path:
        """Absolute path for a data_dir-relative path stored in the DB."""
        return self.data_dir / rel

    def ensure(self) -> Paths:
        """Create data_dir (mode 0700) and its standard subdirectories. Returns self."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.data_dir, 0o700)
        for d in (self.sessions, self.recordings, self.models, self.run, self.logs):
            d.mkdir(exist_ok=True)
        return self


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write ``data`` to a temp file in the same directory, then ``os.replace`` it into place."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


def atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text."""
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: Path, obj: Any) -> None:
    """Atomically write JSON (UTF-8, non-ASCII kept, 2-space indent)."""
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
