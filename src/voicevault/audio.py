"""Audio file helpers: ffmpeg/ffprobe lookup, probing and hashing."""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from voicevault.system import which


class ToolNotFoundError(FileNotFoundError):
    """A required external command (ffmpeg, ffprobe, ...) is not installed."""


class AudioProbeError(RuntimeError):
    """ffprobe could not read the file."""


def _require(name: str, hint: str) -> str:
    path = which(name)
    if path is None:
        raise ToolNotFoundError(f"{name} が見つかりません。{hint}")
    return path


def ffmpeg_bin() -> str:
    """Absolute path of ffmpeg (PATH, then Homebrew dirs). Raises ToolNotFoundError."""
    return _require("ffmpeg", "`brew install ffmpeg` でインストールしてください。")


def ffprobe_bin() -> str:
    """Absolute path of ffprobe (installed with ffmpeg). Raises ToolNotFoundError."""
    return _require("ffprobe", "`brew install ffmpeg` でインストールしてください（ffprobe は ffmpeg に含まれます）。")


@dataclass
class AudioInfo:
    duration_ms: int
    sample_rate: int
    channels: int
    codec: str  # e.g. pcm_s24le, flac, aac
    sample_format: str  # pcm: codec suffix (s16le, s24le, f32le); otherwise ffmpeg sample_fmt (s32, fltp, ...)
    creation_time: str | None  # as found in the file's tags (creation_time, or BWF origination date/time)
    bits_per_sample: int | None = None
    tags: dict[str, str] = field(default_factory=dict)  # merged format + stream tags (keys lower-cased)

    @property
    def is_float(self) -> bool:
        return self.sample_format.startswith(("f", "flt", "dbl"))


def _int(v: object) -> int | None:
    try:
        return int(v)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None


def probe(path: Path) -> AudioInfo:
    """Inspect the first audio stream of ``path`` with ``ffprobe -print_format json``."""
    cmd = [
        ffprobe_bin(),
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        "-select_streams",
        "a:0",
        str(path),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
    except subprocess.TimeoutExpired as e:
        raise AudioProbeError(f"ffprobe timed out: {path}") from e
    if res.returncode != 0:
        raise AudioProbeError(f"ffprobe failed for {path}: {res.stderr.strip()}")
    data = json.loads(res.stdout or "{}")
    streams = data.get("streams") or []
    if not streams:
        raise AudioProbeError(f"no audio stream: {path}")
    st = streams[0]
    fmt = data.get("format") or {}

    tags: dict[str, str] = {}
    for src in (fmt.get("tags") or {}, st.get("tags") or {}):
        for k, v in src.items():
            tags.setdefault(str(k).lower(), str(v))

    dur_s = st.get("duration") or fmt.get("duration")
    try:
        duration_ms = round(float(dur_s) * 1000) if dur_s is not None else 0
    except ValueError:
        duration_ms = 0

    codec = str(st.get("codec_name") or "")
    if codec.startswith("pcm_"):
        sample_format = codec[4:]
    else:
        sample_format = str(st.get("sample_fmt") or "")
    bits = _int(st.get("bits_per_raw_sample")) or _int(st.get("bits_per_sample")) or None

    creation = tags.get("creation_time")
    if creation is None and tags.get("origination_date"):
        creation = tags["origination_date"]
        if tags.get("origination_time"):
            creation = f"{creation}T{tags['origination_time'].replace('-', ':')}"

    return AudioInfo(
        duration_ms=duration_ms,
        sample_rate=_int(st.get("sample_rate")) or 0,
        channels=_int(st.get("channels")) or 0,
        codec=codec,
        sample_format=sample_format,
        creation_time=creation,
        bits_per_sample=bits,
        tags=tags,
    )


def sha256_file(path: Path, *, chunk_size: int = 1 << 20) -> str:
    """Hex SHA-256 of a file, read in 1 MiB chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()
