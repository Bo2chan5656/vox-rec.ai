"""Trim an audio file while it is imported, and the waveform to choose the range with (owner: T; design §23).

Everything works on *decoded* samples counted from the first one: the range is cut with ``atrim`` after a
plain decode instead of ``-ss``, whose seek is only a guess for formats without an index (raw AAC, mp3
without a header). The original file is only read.
"""

from __future__ import annotations

import logging
import subprocess
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

from voicevault.audio import ffmpeg_bin, probe
from voicevault.ingest.cut import format_hms

if TYPE_CHECKING:
    from collections.abc import Iterator

    import numpy as np

    from voicevault.audio import AudioInfo

log = logging.getLogger("voicevault.ingest.trim")

MIN_TRIM_MS = 1000
TO_END_MS = 1 << 53
"""``Trim.end_ms`` for "up to the end of the file" (:func:`check_trim` replaces it by the length)."""

WAVEFORM_SR = 8000
_READ_BYTES = 1 << 18
_FINE_BINS = 1 << 16  # peaks kept while the length is still unknown
_DURATION_TOLERANCE_MS = 100  # encoder delay / padding: ffprobe and the decoder still mean the same length

# The FLAC encoder takes one layout per channel count; ffmpeg would *remix* any other (4.0 -> quad).
_FLAC_LAYOUTS = {1: "mono", 2: "stereo", 3: "3.0", 4: "quad", 5: "5.0", 6: "5.1", 7: "6.1", 8: "7.1"}


@dataclass(frozen=True)
class Trim:
    """The part of a file to import: ``[start_ms, end_ms)`` from the start of the audio."""

    start_ms: int
    end_ms: int


class TrimError(ValueError):
    """The range or the file cannot be used; the (Japanese) message is shown to the user as-is."""


def check_trim(trim: Trim, duration_ms: int) -> Trim | None:
    """``trim`` with its end limited to ``duration_ms``, or None if it covers the whole file.

    ``duration_ms <= 0`` means the length is unknown: the range is then only checked for itself.
    Raises :class:`TrimError` if the range lies outside the file or is shorter than :data:`MIN_TRIM_MS`.
    """
    start, end = trim.start_ms, trim.end_ms
    if start < 0:
        raise TrimError("トリミングの開始位置が正しくありません。")
    if end <= start:
        raise TrimError("トリミングの終了位置は開始位置より後にしてください。")
    if duration_ms > 0:
        if start == 0 and end >= duration_ms:
            return None
        if start >= duration_ms:
            raise TrimError(f"トリミングの開始位置が音声の長さ（{format_hms(duration_ms)}）を超えています。")
        end = min(end, duration_ms)
    if end - start < MIN_TRIM_MS:
        raise TrimError(f"トリミングする範囲は {MIN_TRIM_MS // 1000} 秒以上にしてください。")
    return Trim(start, end)


def _seconds(ms: int) -> str:
    return f"{ms // 1000}.{ms % 1000:03d}"


def _output_format(info: AudioInfo) -> tuple[str, list[str]]:
    """``(extension, encoder options)`` that keep every bit of the source (integers up to 24 bits)."""
    if info.codec.startswith("pcm_f") or (info.codec == "wavpack" and info.is_float):
        return ".wav", ["-c:a", "pcm_f32le", "-rf64", "auto"]
    wide = info.sample_format.startswith("s") and (
        info.bits_per_sample > 16 if info.bits_per_sample else info.sample_format.startswith(("s24", "s32", "s64"))
    )
    if info.channels > max(_FLAC_LAYOUTS):  # more channels than FLAC can hold
        return ".wav", ["-c:a", "pcm_s24le" if wide else "pcm_s16le", "-rf64", "auto"]
    if wide:
        return ".flac", ["-c:a", "flac", "-sample_fmt", "s32", "-bits_per_raw_sample", "24"]
    return ".flac", ["-c:a", "flac", "-sample_fmt", "s16"]


def _trim_cmd(src: Path, info: AudioInfo, trim: Trim, dest: Path, encoder: list[str]) -> list[str]:
    # A range that ends at the length of the file takes every remaining sample (the length is rounded to ms).
    end = "" if trim.end_ms == info.duration_ms else f":end={_seconds(trim.end_ms)}"
    filters = ["asetpts=N/SR/TB", f"atrim=start={_seconds(trim.start_ms)}{end}", "asetpts=N/SR/TB"]
    if dest.suffix == ".flac" and info.channels in _FLAC_LAYOUTS:
        channels = "|".join(str(i) for i in range(info.channels))
        filters.append(f"channelmap=map={channels}:channel_layout={_FLAC_LAYOUTS[info.channels]}")
    return [
        ffmpeg_bin(), "-nostdin", "-hide_banner", "-v", "error", "-y", "-i", str(src.absolute()),
        "-map", "0:a:0", "-vn", "-map_metadata", "-1", "-map_chapters", "-1",
        "-af", ",".join(filters), *encoder,
        "-fflags", "+bitexact", "-flags:a", "+bitexact", str(dest.absolute()),
    ]  # fmt: skip


def trim_file(src: Path, info: AudioInfo, trim: Trim, dest_dir: Path) -> Path:
    """Write ``trim`` of ``src`` (probed as ``info``) to ``dest_dir`` and return the new file.

    ``<stem of src>.wav`` with 32-bit float samples for a float source, else ``<stem>.flac`` (16 or 24 bit; a
    WAV if there are more channels than FLAC can hold). Sample rate and channels are kept, metadata is not;
    the same input always gives the same bytes. Raises :class:`TrimError` (leaving no file) if ffmpeg fails.
    """
    src = Path(src)
    ext, encoder = _output_format(info)
    dest = Path(dest_dir) / f"{src.stem}{ext}"
    cmd = _trim_cmd(src, info, trim, dest, encoder)
    try:
        # run() kills ffmpeg if this thread is interrupted
        res = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, check=False)
        if res.returncode != 0:
            log.warning("trimming failed (%d): %s", res.returncode, res.stderr.decode("utf-8", "replace")[-2000:])
            raise TrimError("音声を切り出せませんでした（ffmpeg のエラー）。")
        if not dest.is_file() or dest.stat().st_size == 0:
            raise TrimError("選んだ範囲に音声がありません。")
    except BaseException:
        dest.unlink(missing_ok=True)
        raise
    return dest


def _decode_mono(path: Path, channels: int) -> Iterator[np.ndarray]:
    """Blocks of |x| of ``path`` as 8 kHz mono (the average of the channels). ffmpeg never outlives it."""
    import numpy as np

    filters = [f"aresample={WAVEFORM_SR}"]
    if channels > 1:  # `-ac 1` sums identical channels to +3 dB
        gain = 1.0 / channels
        filters.insert(0, "pan=mono|c0=" + "+".join(f"{gain:.6g}*c{i}" for i in range(channels)))
    cmd = [
        ffmpeg_bin(), "-nostdin", "-hide_banner", "-v", "error", "-i", str(path.absolute()),
        "-map", "0:a:0", "-vn", "-af", ",".join(filters), "-ac", "1", "-f", "f32le", "pipe:1",
    ]  # fmt: skip
    with tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=err)
        assert proc.stdout is not None
        rest = b""
        try:
            while buf := proc.stdout.read(_READ_BYTES):
                buf = rest + buf
                usable = len(buf) - len(buf) % 4
                rest = buf[usable:]
                yield np.abs(np.nan_to_num(np.frombuffer(buf[:usable], dtype="<f4"), nan=0.0))
        except BaseException:  # incl. GeneratorExit: do not leave ffmpeg running
            proc.kill()
            raise
        finally:
            proc.stdout.close()
            code = proc.wait()
        if code != 0:
            err.seek(0)
            log.warning("decoding failed (%d): %s", code, err.read().decode("utf-8", "replace")[-2000:])
            raise TrimError("音声を読み込めませんでした（ffmpeg のエラー）。")


def waveform(path: Path, *, buckets: int = 2000) -> tuple[int, list[float]]:
    """``(duration_ms, peaks)``: the largest \\|x\\| (0 to 1) of up to ``buckets`` equal parts of the audio.

    The whole file is decoded (streamed, in constant memory), so the length is right even if ffprobe reports
    none or a wrong one. Raises :class:`TrimError` or :class:`~voicevault.audio.AudioProbeError` if the file
    cannot be read as audio.
    """
    import numpy as np

    path = Path(path)
    info = probe(path)
    # The length is only known at the end: collect peaks of `size` samples, and double `size` when there are
    # too many of them. There are always far more than `buckets`, or `size` is still 1.
    limit = max(_FINE_BINS, 16 * buckets)
    fine: list[np.ndarray] = []
    count, size, total = 0, 1, 0
    rest = np.empty(0, dtype=np.float32)

    for block in _decode_mono(path, info.channels):
        total += len(block)
        block = np.concatenate([rest, block])
        whole = len(block) - len(block) % size
        rest = block[whole:]
        fine.append(block[:whole].reshape(-1, size).max(axis=1))
        count += whole // size
        while count >= 2 * limit:
            joined = np.concatenate(fine)
            if len(joined) % 2:  # keep the bins aligned: the odd last one goes back to the unfinished samples
                rest = np.concatenate([np.repeat(joined[-1:], size), rest])
                joined = joined[:-1]
            fine = [joined.reshape(-1, 2).max(axis=1)]
            count = len(fine[0])
            size *= 2
    if total == 0:
        raise TrimError("音声が入っていません。")
    if len(rest):
        fine.append(rest.max(keepdims=True))
    bins = np.concatenate(fine)
    n = min(buckets, len(bins))
    starts = np.arange(n) * len(bins) // n
    peaks = np.minimum(np.maximum.reduceat(bins, starts), 1.0)

    duration_ms = max(1, round(total * 1000 / WAVEFORM_SR))
    if info.duration_ms > 0 and abs(info.duration_ms - duration_ms) <= _DURATION_TOLERANCE_MS:
        duration_ms = info.duration_ms
    return duration_ms, peaks.tolist()


def with_real_duration(path: Path, info: AudioInfo) -> AudioInfo:
    """``info`` with the duration :func:`waveform` reports for ``path``.

    PCM and FLAC headers are trusted; for the others ffprobe may give no length (webm from a browser) or an
    estimate (raw AAC, mp3 without a header), which would refuse or cut a valid range.
    """
    if info.duration_ms > 0 and info.codec.startswith(("pcm_", "flac")):
        return info
    return replace(info, duration_ms=waveform(path, buckets=1)[0])
