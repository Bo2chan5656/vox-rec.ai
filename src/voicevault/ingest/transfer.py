"""Verified file copy into a session's ``source/`` directory (IN-03, IN-06, SEC-06).

``copy_verified`` streams the source into a temporary file next to the destination while
hashing, checks that hash against the one computed before (so a file that changed or was
read badly is detected), re-reads the written file and compares again, and only then moves it
into place (``os.replace``) and makes it read-only (0444). Nothing is left behind on failure.
"""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path

log = logging.getLogger("voicevault.ingest.transfer")

CHUNK = 1 << 20


class TransferError(OSError):
    """The copy could not be completed or verified."""


def hash_stream(path: Path, *, nocache: bool = False) -> str:
    """SHA-256 of a file. ``nocache`` asks macOS not to serve the read from the page cache (verify what is on disk)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        if nocache:
            try:
                import fcntl

                fcntl.fcntl(f.fileno(), getattr(fcntl, "F_NOCACHE", 48), 1)
            except (ImportError, OSError):
                pass
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


def copy_verified(src: Path, dest: Path, expected_sha256: str) -> str:
    """Copy ``src`` to ``dest`` and verify it. Returns the SHA-256 of the stored file.

    Raises :class:`TransferError` (leaving no ``dest`` and no temp file) if the bytes read from
    ``src`` or the bytes written to ``dest`` do not hash to ``expected_sha256``.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.part")
    h = hashlib.sha256()
    try:
        with open(src, "rb") as fin, open(tmp, "wb") as fout:
            while chunk := fin.read(CHUNK):
                h.update(chunk)
                fout.write(chunk)
            fout.flush()
            os.fsync(fout.fileno())
        if h.hexdigest() != expected_sha256:
            raise TransferError(f"読み取り中にファイルの内容が変わりました: {src.name}")
        if hash_stream(tmp, nocache=True) != expected_sha256:
            raise TransferError(f"コピーの検証に失敗しました（ハッシュ不一致）: {src.name}")
        os.replace(tmp, dest)
        os.chmod(dest, 0o444)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return expected_sha256


def stored_file_ok(path: Path, sha256: str) -> bool:
    """True if ``path`` exists and hashes to ``sha256``."""
    try:
        return path.is_file() and hash_stream(path, nocache=True) == sha256
    except OSError:
        return False


def remove_readonly(path: Path) -> None:
    """Delete a (possibly 0444) file, ignoring a missing one."""
    try:
        os.chmod(path, 0o644)
    except OSError:
        pass
    path.unlink(missing_ok=True)
