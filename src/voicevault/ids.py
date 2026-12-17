"""Identifiers and timestamps.

Session and recording IDs have the form ``YYYYMMDD-HHMMSS-xxxx``: the local start time plus
4 random hex digits (design §3). Timestamps stored anywhere (DB, manifests, JSON) are ISO 8601
strings with the local UTC offset, produced by :func:`now_iso` / :func:`to_iso`.
"""

from __future__ import annotations

import re
import secrets
from datetime import datetime

ID_RE = re.compile(r"^(\d{8})-(\d{6})-([0-9a-f]{4})$")
_ID_TIME_FORMAT = "%Y%m%d-%H%M%S"


def now_iso() -> str:
    """Current local time as ISO 8601 with offset, second precision (e.g. ``2026-11-27T14:20:05+09:00``)."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def to_iso(dt: datetime) -> str:
    """Format ``dt`` like :func:`now_iso`. Naive datetimes are taken as local time."""
    return dt.astimezone().isoformat(timespec="seconds")


def parse_iso(value: str) -> datetime:
    """Parse an ISO 8601 string. Naive values are taken as local time; the result is always aware."""
    dt = datetime.fromisoformat(value)
    return dt.astimezone() if dt.tzinfo is None else dt


def _new_id(dt: datetime | None) -> str:
    if dt is None:
        dt = datetime.now()
    if dt.tzinfo is not None:
        dt = dt.astimezone()  # IDs always use local wall-clock time
    return f"{dt.strftime(_ID_TIME_FORMAT)}-{secrets.token_hex(2)}"


def new_session_id(dt: datetime | None = None) -> str:
    """New session ID for a session starting at ``dt`` (default: now)."""
    return _new_id(dt)


def new_recording_id(dt: datetime | None = None) -> str:
    """New live-recording ID for a recording starting at ``dt`` (default: now)."""
    return _new_id(dt)


def is_valid_id(value: str) -> bool:
    """True if ``value`` looks like a session/recording ID."""
    return bool(ID_RE.match(value))


def id_datetime(value: str) -> datetime:
    """Naive local datetime encoded in a session/recording ID. Raises ValueError if malformed."""
    m = ID_RE.match(value)
    if not m:
        raise ValueError(f"invalid id: {value!r}")
    return datetime.strptime(f"{m.group(1)}-{m.group(2)}", _ID_TIME_FORMAT)
