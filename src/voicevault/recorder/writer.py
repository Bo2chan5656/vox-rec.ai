"""Chunked FLAC writer for live recordings (owner: A; design §7, REC-02, REC-10).

Layout of ``recordings/<recording_id>/``::

    manifest.json          # rewritten atomically after every chunk open/close and state change
    chunk_0000.flac        # closed chunks (24-bit FLAC at the device sample rate)
    chunk_0001.flac.part   # the chunk being written; renamed to .flac when closed

Time line: ``offset_ms`` of a chunk is its position on the recording's time line, which counts
the written audio *and* the gaps (suspension / pause). ``gaps`` are ``{start_ms, end_ms}`` on the
same time line. A new chunk starts every ``chunk_seconds`` and after every gap.

Channels (REC-10): when ``downmix`` is on and all input channels of a block are identical (one TX
on the DJI receiver), only the first channel is written (mono). As soon as a block with
different channels arrives, the current chunk is closed and the rest of the recording keeps all
channels (sticky, so chunks do not flap between mono and stereo).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from voicevault.ids import now_iso
from voicevault.paths import atomic_write_json

log = logging.getLogger("voicevault.recorder")

MANIFEST = "manifest.json"
MANIFEST_VERSION = 1
SUBTYPE = "PCM_24"
SAMPLE_FORMAT = "s24"  # what source_files.sample_format records for live chunks
PART_SUFFIX = ".part"


def chunk_name(seq: int) -> str:
    return f"chunk_{seq:04d}.flac"


def channels_identical(block: np.ndarray) -> bool:
    if block.ndim == 1 or block.shape[1] < 2:
        return True
    first = block[:, 0]
    return all(np.array_equal(first, block[:, c]) for c in range(1, block.shape[1]))


class RecordingWriter:
    """Writes one live recording. Not thread-safe (owned by the service thread)."""

    def __init__(
        self,
        rec_dir: Path,
        *,
        recording_id: str,
        mode: str,
        device: str | None,
        trigger: str | None,
        started_at: str,
        sample_rate: int,
        device_channels: int,
        chunk_seconds: float,
        downmix: bool = True,
        pid: int | None = None,
    ):
        self.dir = Path(rec_dir)
        self.dir.mkdir(parents=True, exist_ok=False)
        self.recording_id = recording_id
        self.mode = mode
        self.device = device
        self.trigger = trigger
        self.started_at = started_at
        self.sample_rate = int(sample_rate)
        self.device_channels = int(device_channels)
        self.chunk_frames = max(1, round(float(chunk_seconds) * self.sample_rate))
        self.downmix = downmix
        self.pid = os.getpid() if pid is None else pid

        self.state = "recording"
        self.chunks: list[dict[str, Any]] = []
        self.gaps: list[dict[str, int]] = []
        self.end_reason: str | None = None
        self.ended_at: str | None = None
        self._pos_s = 0.0  # time line position at the end of the written audio (closed gaps included)
        self._audio_s = 0.0
        self._multi = not downmix  # keep all channels
        self._sf: sf.SoundFile | None = None
        self._cur: dict[str, Any] | None = None
        self._cur_frames = 0
        self._cur_offset_s = 0.0
        self._out_channels = 1
        self.write_manifest()

    # --- properties --------------------------------------------------------------------------
    @property
    def manifest_path(self) -> Path:
        return self.dir / MANIFEST

    @property
    def audio_seconds(self) -> float:
        """Audio written so far (gaps excluded)."""
        return self._audio_s + self._cur_frames / self.sample_rate

    @property
    def position_seconds(self) -> float:
        """Current end of the time line (audio + closed gaps)."""
        return self._pos_s + self._cur_frames / self.sample_rate

    # --- writing -------------------------------------------------------------------------------
    def write(self, data: np.ndarray) -> None:
        if data.ndim == 1:
            data = data[:, None]
        if len(data) == 0:
            return
        if not self._multi and data.shape[1] > 1:
            if channels_identical(data):
                out = np.ascontiguousarray(data[:, 0])
            else:
                self._multi = True
                if self._sf is not None and self._out_channels == 1:
                    self._close_chunk()
                out = data
        else:
            out = data if data.shape[1] > 1 else np.ascontiguousarray(data[:, 0])
        channels = 1 if out.ndim == 1 else out.shape[1]
        if self._sf is not None and channels != self._out_channels:
            self._close_chunk()
        while len(out):
            if self._sf is None:
                self._open_chunk(channels)
            room = self.chunk_frames - self._cur_frames
            part = out[:room]
            assert self._sf is not None
            self._sf.write(part)
            self._cur_frames += len(part)
            out = out[room:]
            if self._cur_frames >= self.chunk_frames:
                self._close_chunk()

    def _open_chunk(self, channels: int) -> None:
        seq = len(self.chunks)
        name = chunk_name(seq)
        part = self.dir / (name + PART_SUFFIX)
        self._sf = sf.SoundFile(
            str(part), "w", samplerate=self.sample_rate, channels=channels, subtype=SUBTYPE, format="FLAC"
        )
        self._out_channels = channels
        self._cur_frames = 0
        self._cur_offset_s = self._pos_s
        self._cur = {
            "file": name,
            "seq": seq,
            "offset_ms": round(self._pos_s * 1000),
            "duration_ms": None,
            "sample_rate": self.sample_rate,
            "channels": channels,
            "sample_format": SAMPLE_FORMAT,
            "partial": True,
        }
        self.chunks.append(self._cur)
        self.write_manifest()

    def _close_chunk(self) -> None:
        if self._sf is None or self._cur is None:
            return
        self._sf.close()
        self._sf = None
        name = self._cur["file"]
        os.replace(self.dir / (name + PART_SUFFIX), self.dir / name)
        dur_s = self._cur_frames / self.sample_rate
        self._cur["duration_ms"] = round(self._cur_frames * 1000 / self.sample_rate)
        self._cur["frames"] = self._cur_frames
        self._cur.pop("partial", None)
        self._audio_s += dur_s
        self._pos_s = self._cur_offset_s + dur_s
        self._cur = None
        self._cur_frames = 0
        self.write_manifest()

    # --- state changes ----------------------------------------------------------------------------
    def suspend(self, state: str = "suspended") -> None:
        """Stop writing (input lost or paused). The gap is recorded by :meth:`resume`."""
        self._close_chunk()
        self.state = state
        self.write_manifest()

    def resume(self, gap_s: float) -> None:
        """Continue after a gap of ``gap_s`` seconds; the next block opens a new chunk."""
        self._close_chunk()
        gap_s = max(0.0, float(gap_s))
        start = round(self._pos_s * 1000)
        self._pos_s += gap_s
        end = round(self._pos_s * 1000)
        if end > start:
            self.gaps.append({"start_ms": start, "end_ms": end})
        self.state = "recording"
        self.write_manifest()

    def close(self, state: str = "stopped", reason: str | None = None) -> None:
        """Close the open chunk and mark the recording finished (``stopped`` or ``discarded``)."""
        self._close_chunk()
        self.state = state
        self.end_reason = reason
        self.ended_at = now_iso()
        self.write_manifest()

    def abort(self) -> None:
        """Close the file handle without renaming (used on unexpected errors)."""
        if self._sf is not None:
            try:
                self._sf.close()
            except Exception as e:  # noqa: BLE001
                log.warning("closing chunk failed: %s", e)
            self._sf = None

    # --- manifest -----------------------------------------------------------------------------------
    def manifest(self) -> dict[str, Any]:
        return {
            "version": MANIFEST_VERSION,
            "recording_id": self.recording_id,
            "mode": self.mode,
            "device": self.device,
            "trigger": self.trigger,
            "started_at": self.started_at,
            "state": self.state,
            "pid": self.pid,
            "sample_rate": self.sample_rate,
            "channels": self._out_channels if self.chunks else (1 if not self._multi else self.device_channels),
            "device_channels": self.device_channels,
            "chunks": [dict(c) for c in self.chunks],
            "gaps": [dict(g) for g in self.gaps],
            "end_reason": self.end_reason,
            "ended_at": self.ended_at,
            "updated_at": now_iso(),
        }

    def write_manifest(self) -> None:
        atomic_write_json(self.manifest_path, self.manifest())
