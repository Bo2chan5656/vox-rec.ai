"""Minimal, defensive reader for the Broadcast WAV ``bext`` chunk (EBU Tech 3285).

Handles RIFF, RF64 and BW64 containers. :func:`read_bext` never raises: any I/O or format
problem yields ``None``. Only the headers are read (chunks are skipped by seeking), so it is
cheap even for multi-GB files.
"""

from __future__ import annotations

import re
import struct
from datetime import datetime
from pathlib import Path

_MAX_CHUNKS = 2000
_BEXT_FIXED = 602  # size of the bext fields before CodingHistory (version 1; v2 fits in the reserved area)
_DATE_RE = re.compile(r"^(\d{4})[-/.:](\d{1,2})[-/.:](\d{1,2})$")
_TIME_RE = re.compile(r"^(\d{1,2})[-/.:](\d{1,2})(?:[-/.:](\d{1,2}))?$")


def _text(raw: bytes) -> str:
    raw = raw.split(b"\x00", 1)[0]
    return raw.decode("utf-8", errors="replace").strip()


def parse_bext_payload(data: bytes) -> dict | None:
    """Decode the payload of a ``bext`` chunk. Tolerates truncated chunks (missing fields -> defaults)."""
    if not data:
        return None
    data = data.ljust(356, b"\x00")  # make the fixed fields up to Version readable
    time_ref = struct.unpack_from("<II", data, 338)
    version = struct.unpack_from("<H", data, 346)[0]
    return {
        "description": _text(data[0:256]),
        "originator": _text(data[256:288]),
        "originator_reference": _text(data[288:320]),
        "origination_date": _text(data[320:330]),
        "origination_time": _text(data[330:338]),
        "time_reference": time_ref[0] | (time_ref[1] << 32),
        "version": version,
        "coding_history": _text(data[_BEXT_FIXED:]) if len(data) > _BEXT_FIXED else "",
    }


def read_bext(path: Path | str) -> dict | None:
    """Parse the ``bext`` chunk of a WAV file.

    Returns a dict with ``description, originator, originator_reference, origination_date,
    origination_time, time_reference`` (samples since midnight, 64-bit), ``version`` and
    ``coding_history``; ``None`` if the file is not a RIFF/RF64 WAV, has no ``bext`` chunk,
    or cannot be read.
    """
    try:
        return _read_bext(Path(path))
    except (OSError, struct.error, ValueError, OverflowError):
        return None


def _read_bext(path: Path) -> dict | None:
    with open(path, "rb") as f:
        header = f.read(12)
        if len(header) < 12 or header[:4] not in (b"RIFF", b"RF64", b"BW64") or header[8:12] != b"WAVE":
            return None
        f.seek(0, 2)
        file_size = f.tell()
        pos = 12
        ds64_sizes: dict[bytes, int] = {}
        for _ in range(_MAX_CHUNKS):
            if pos + 8 > file_size:
                return None
            f.seek(pos)
            head = f.read(8)
            if len(head) < 8:
                return None
            cid, size = head[:4], struct.unpack("<I", head[4:])[0]
            if cid == b"ds64":
                payload = f.read(min(size, 4096))
                if len(payload) >= 16:
                    riff_size, data_size = struct.unpack_from("<QQ", payload, 0)
                    ds64_sizes[b"RIFF"] = riff_size
                    ds64_sizes[b"data"] = data_size
            elif cid == b"bext":
                payload = f.read(min(size, 1 << 20))
                return parse_bext_payload(payload)
            if size == 0xFFFFFFFF:  # RF64: the real size lives in ds64
                size = ds64_sizes.get(cid, -1)
                if size < 0:
                    return None
            pos += 8 + size + (size & 1)
    return None


def bext_start_time(bext: dict | None) -> datetime | None:
    """Local (naive) origination datetime from a parsed bext dict, or None if absent/invalid."""
    if not bext:
        return None
    dm = _DATE_RE.match(bext.get("origination_date", "") or "")
    tm = _TIME_RE.match(bext.get("origination_time", "") or "")
    if not dm or not tm:
        return None
    try:
        y, mo, d = (int(g) for g in dm.groups())
        h, mi, s = (int(g) if g is not None else 0 for g in tm.groups())
        return datetime(y, mo, d, h, mi, s)
    except ValueError:
        return None
