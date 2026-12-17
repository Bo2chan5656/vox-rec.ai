"""Socket location and the one-line JSON protocol of the recorder service (owner: A; design §7).

Request ``{"cmd": "status"|"start"|"stop"|"pause"|"resume"|"shutdown", ...}`` and response
``{"ok": true, "status": {...}}`` / ``{"ok": false, "error": "..."}``, one JSON object per line.

Socket path: ``run/recorder.sock``. macOS limits ``AF_UNIX`` paths to 104 bytes (including the
terminating NUL), so when that path is longer than :data:`MAX_SOCK_PATH` bytes (deep data
directories, pytest's tmp dirs) a short fallback is used instead:
``<per-user temp dir>/voicevault-<sha256(data_dir)[:16]>.sock``. The per-user temp dir is
``confstr(CS_DARWIN_USER_TEMP_DIR)`` on macOS (mode 0700, the same for launchd agents and
terminals), else ``/tmp``. Service and clients compute the same path from the data directory.
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from voicevault.paths import Paths

MAX_SOCK_PATH = 103
MAX_LINE = 1 << 20


_CS_DARWIN_USER_TEMP_DIR = 65537  # <unistd.h>; not in os.confstr_names


def _user_temp_dir() -> Path:
    d = None
    if sys.platform == "darwin":
        try:
            d = os.confstr(os.confstr_names.get("CS_DARWIN_USER_TEMP_DIR", _CS_DARWIN_USER_TEMP_DIR))
        except (ValueError, OSError):
            d = None
    if d and len(os.fsencode(d)) < 70:
        return Path(d)
    return Path("/tmp")


def socket_path(paths: Paths) -> Path:
    """Where the service listens (``run/recorder.sock`` unless that path is too long)."""
    p = paths.recorder_sock
    if len(os.fsencode(str(p))) <= MAX_SOCK_PATH:
        return p
    digest = hashlib.sha256(os.fsencode(str(Path(paths.data_dir).expanduser().resolve()))).hexdigest()[:16]
    return _user_temp_dir() / f"voicevault-{digest}.sock"


def recv_line(conn: socket.socket) -> bytes:
    buf = bytearray()
    while b"\n" not in buf:
        chunk = conn.recv(65536)
        if not chunk:
            break
        buf += chunk
        if len(buf) > MAX_LINE:
            raise ValueError("line too long")
    return bytes(buf.split(b"\n", 1)[0])


def send_obj(conn: socket.socket, obj: Any) -> None:
    conn.sendall(json.dumps(obj, ensure_ascii=False).encode("utf-8") + b"\n")


def request(path: Path, payload: dict, *, timeout: float = 10.0) -> dict:
    """Send one request and return the response. Raises OSError if nobody listens."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(timeout)
        s.connect(str(path))
        send_obj(s, payload)
        line = recv_line(s)
    if not line:
        raise ConnectionError("empty response from the recorder service")
    obj = json.loads(line)
    if not isinstance(obj, dict):
        raise ValueError("invalid response from the recorder service")
    return obj
