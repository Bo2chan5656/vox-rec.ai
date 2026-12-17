"""Fixtures for the ingest tests: hand-built BWF files, fake volume roots, notification capture."""

from __future__ import annotations

import io
import struct
import zlib
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from voicevault.audio import sha256_file
from voicevault.ids import new_session_id, to_iso
from voicevault.models import InputType, Session


def synth(seconds: float, *, sr: int = 48000, kind: str = "tone") -> np.ndarray:
    n = int(round(seconds * sr))
    if kind == "silence":
        return np.zeros(n, dtype=np.float32)
    t = np.arange(n, dtype=np.float64) / sr
    return (0.25 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)


def bext_payload(
    date: str = "2026-11-23",
    time: str = "10:15:00",
    *,
    description: str = "DJI Mic Mini 2S",
    originator: str = "DJI",
    time_reference: int = 0,
    version: int = 1,
    coding_history: str = "A=PCM,F=48000,W=24,M=mono,T=DJI\r\n",
) -> bytes:
    def fixed(text: str, n: int) -> bytes:
        return text.encode("ascii", "replace")[:n].ljust(n, b"\x00")

    return (
        fixed(description, 256)
        + fixed(originator, 32)
        + fixed("REF0001", 32)
        + fixed(date, 10)
        + fixed(time, 8)
        + struct.pack("<II", time_reference & 0xFFFFFFFF, time_reference >> 32)
        + struct.pack("<H", version)
        + b"\x00" * 64
        + b"\x00" * 190  # loudness fields + reserved
        + coding_history.encode("ascii")
    )


def _chunk(cid: bytes, payload: bytes) -> bytes:
    pad = b"\x00" if len(payload) & 1 else b""
    return cid + struct.pack("<I", len(payload)) + payload + pad


def build_bwf(
    path: Path,
    seconds: float,
    *,
    date: str = "2026-11-23",
    time: str = "10:15:00",
    subtype: str = "PCM_24",
    sr: int = 48000,
    kind: str = "tone",
    container: str = "riff",  # riff | rf64
    bext_position: str = "before",  # before | after (relative to the data chunk)
    with_bext: bool = True,
    **bext_kwargs,
) -> Path:
    """Write a mono BWF file with a hand-made ``bext`` chunk (RIFF or RF64 container)."""
    buf = io.BytesIO()
    sf.write(buf, synth(seconds, sr=sr, kind=kind), sr, subtype=subtype, format="WAV")
    raw = buf.getvalue()
    fmt = data = b""
    pos = 12
    while pos + 8 <= len(raw):
        cid, size = raw[pos : pos + 4], struct.unpack("<I", raw[pos + 4 : pos + 8])[0]
        body = raw[pos + 8 : pos + 8 + size]
        if cid == b"fmt ":
            fmt = body
        elif cid == b"data":
            data = body
        pos += 8 + size + (size & 1)
    assert fmt and data
    bext = _chunk(b"bext", bext_payload(date, time, **bext_kwargs)) if with_bext else b""
    fmt_chunk = _chunk(b"fmt ", fmt)
    if container == "rf64":
        ds64 = _chunk(b"ds64", struct.pack("<QQQI", 0, len(data), len(data) // 3, 0))
        data_chunk = b"data" + struct.pack("<I", 0xFFFFFFFF) + data + (b"\x00" if len(data) & 1 else b"")
        head = b"RF64" + struct.pack("<I", 0xFFFFFFFF) + b"WAVE"
        body = ds64 + fmt_chunk
    else:
        data_chunk = _chunk(b"data", data)
        head = b"RIFF" + struct.pack("<I", 0) + b"WAVE"  # size patched below
        body = fmt_chunk
    body += (bext + data_chunk) if bext_position == "before" else (data_chunk + bext)
    out = head + body
    if container == "riff":
        out = out[:4] + struct.pack("<I", len(out) - 8) + out[8:]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(out)
    return path


@pytest.fixture
def make_bwf() -> Callable[..., Path]:
    return build_bwf


@pytest.fixture(autouse=True)
def notifications(monkeypatch: pytest.MonkeyPatch) -> list[tuple]:
    """Capture (and suppress) Notification Center messages."""
    calls: list[tuple] = []
    monkeypatch.setattr("voicevault.ingest.scan.notify", lambda *a, **k: calls.append((a, k)) or True)
    return calls


@pytest.fixture
def volumes(tmp_path: Path) -> Path:
    """A fake ``/Volumes`` containing a boot-volume symlink (must be ignored)."""
    root = tmp_path / "Volumes"
    root.mkdir()
    (root / "Macintosh HD").symlink_to("/")
    return root


@pytest.fixture
def make_tx_file() -> Callable[..., Path]:
    """Create ``<volume>/<subdir>/<name>`` as a short mono WAV. Content differs per file name (tone pitch)."""

    def _make(volume: Path, name: str, seconds: float = 3.0, subdir: str = "", **_ignored) -> Path:
        path = volume / subdir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        n = int(round(seconds * 48000))
        t = np.arange(n, dtype=np.float64) / 48000
        freq = 200 + zlib.crc32(name.encode()) % 1500
        sf.write(str(path), (0.2 * np.sin(2 * np.pi * freq * t)).astype(np.float32), 48000, subtype="PCM_24")
        return path

    return _make


@pytest.fixture
def build_session(repo, paths):
    """Session with several source files: ``specs`` = [(offset_ms, seconds, kind)]. Returns the Session."""

    def _build(specs, *, sr: int = 48000, title: str | None = None, start: datetime | None = None) -> Session:
        started = start or datetime(2026, 11, 23, 10, 0, 0).astimezone()
        sid = new_session_id(started)
        repo.create_session(
            started_at=to_iso(started),
            input_type=InputType.import_,
            input_device="dji-mic-mini-2s-tx",
            title=title,
            template="general",
            diarization_enabled=True,
            session_id=sid,
        )
        end = 0
        for i, (offset_ms, seconds, kind) in enumerate(specs):
            f = paths.source_dir(sid) / f"source_{i:04d}.wav"
            f.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(f), synth(seconds, sr=sr, kind=kind), sr, subtype="PCM_24")
            f.chmod(0o444)
            dur = round(seconds * 1000)
            repo.add_source_file(
                sid,
                seq=i,
                path=paths.rel(f),
                sha256=sha256_file(f),
                offset_ms=offset_ms,
                duration_ms=dur,
                sample_rate=sr,
                channels=1,
                sample_format="s24le",
            )
            end = max(end, offset_ms + dur)
        return repo.update_session(sid, duration_ms=end, ended_at=to_iso(started + timedelta(milliseconds=end)))

    return _build
