"""Recording start time (IN-04): profile source first, then bext -> filename -> ffprobe -> mtime.

All results are timezone-aware local datetimes. Device clocks write naive local time (bext
origination date/time, file names), which is taken as local time of this Mac.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

from voicevault.ingest.bwf import bext_start_time, read_bext

if TYPE_CHECKING:
    from voicevault.audio import AudioInfo
    from voicevault.ingest.profiles import DeviceProfile

log = logging.getLogger("voicevault.ingest.timestamps")

MIN_PLAUSIBLE_YEAR = 2015  # a device whose clock was never set reports 1970/2000-ish dates
_FALLBACK_ORDER = ("bext", "filename", "ffprobe", "mtime")
_GENERIC_NAME_RE = re.compile(
    r"(?<!\d)(\d{4})[-_.]?(\d{2})[-_.]?(\d{2})[ T_.-]?(\d{2})[-_.:]?(\d{2})[-_.:]?(\d{2})(?!\d)"
)


def _local(dt: datetime) -> datetime:
    return dt.astimezone()  # naive datetimes are taken as local time


def plausible(dt: datetime | None) -> bool:
    if dt is None:
        return False
    try:
        aware = _local(dt)
    except (OverflowError, OSError, ValueError):
        return False
    return aware.year >= MIN_PLAUSIBLE_YEAR and aware <= datetime.now().astimezone() + timedelta(days=1)


def parse_filename_time(name: str, profile: DeviceProfile | None) -> datetime | None:
    """Start time encoded in a file name using the profile's ``timestamp.regex`` / ``filename_regex``.

    The regex needs groups ``date`` (YYYYMMDD) and ``time`` (HHMMSS). Without a usable profile
    regex a generic ``YYYYMMDD[_-]HHMMSS`` search is tried.
    """
    patterns: list[re.Pattern[str]] = []
    if profile is not None:
        patterns = [p for p in (profile.timestamp_regex, profile.filename_regex) if p is not None]
    for pat in patterns:
        m = pat.search(name)
        if m and "date" in pat.groupindex and "time" in pat.groupindex:
            try:
                return datetime.strptime(m.group("date") + m.group("time"), "%Y%m%d%H%M%S")
            except (ValueError, TypeError):
                continue
    m = _GENERIC_NAME_RE.search(name)
    if m:
        try:
            return datetime(*(int(g) for g in m.groups()))
        except ValueError:
            return None
    return None


def _parse_probe_time(value: str | None) -> datetime | None:
    if not value:
        return None
    text = value.strip().replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def resolve_start(path: Path, profile: DeviceProfile | None, info: AudioInfo | None) -> tuple[datetime, str]:
    """Return ``(start, source)``; ``source`` is one of bext / filename / ffprobe / mtime. Always succeeds."""
    first = profile.timestamp_source if profile is not None else "bext"
    order = [first] + [s for s in _FALLBACK_ORDER if s != first]
    for source in order:
        dt: datetime | None = None
        if source == "bext":
            dt = bext_start_time(read_bext(path))
        elif source == "filename":
            dt = parse_filename_time(path.name, profile)
        elif source == "ffprobe" and info is not None:
            dt = _parse_probe_time(info.creation_time)
        elif source == "mtime":
            try:
                end = datetime.fromtimestamp(path.stat().st_mtime).astimezone()
            except OSError:
                break
            # mtime is when the file was last written, i.e. the end of the recording
            dur = timedelta(milliseconds=info.duration_ms) if info is not None else timedelta(0)
            return (end - dur).replace(microsecond=0), "mtime"
        if plausible(dt):
            assert dt is not None
            return _local(dt), source
    return datetime.now().astimezone().replace(microsecond=0), "now"
