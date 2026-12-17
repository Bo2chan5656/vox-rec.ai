"""Step ``preprocess``: audio16k.wav, VAD, speech16k.wav, timemap.json (owner: C; design §6.2, PRE-01/02).

1. Decode every source with ffmpeg to 16 kHz mono float32 and place it at its ``offset_ms`` in a
   temporary raw float file covering the whole session timeline (gaps stay exact zero). Streams
   block by block; nothing session-sized is held in memory.
2. Measure integrated loudness (ffmpeg ``ebur128``) on that float timeline and pick one gain for
   the session (PRE-01). The gain is applied in float; residual peaks above -1 dBFS go through a
   soft limiter, so 32-bit float sources above 0 dBFS never hard-clip at the int16 conversion.
   With ``loudnorm: false`` the only gain is an attenuation that keeps the peak at -1 dBFS.
3. Write ``audio16k.wav`` (PCM16), run VAD, build the TimeMap, write ``speech16k.wav`` (speech
   spans joined with ``gap_ms`` of silence) and ``timemap.json``. All outputs are atomic.
"""

from __future__ import annotations

import math
import os
import re
import subprocess
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import soundfile as sf

from voicevault.audio import ffmpeg_bin, probe
from voicevault.timemap import TimeMap

if TYPE_CHECKING:
    from voicevault.models import SourceFile
    from voicevault.pipeline.context import StepContext

SR = 16000
GAP_MS = 200
READ_BLOCK = SR * 4 * 10  # bytes of float32 per pipe read (10 s)
WRITE_BLOCK = SR * 60  # samples per block when converting/copying (60 s)
LIMIT_KNEE = 0.891  # -1 dBFS: soft limiter starts here
LIMIT_CEILING = 0.98  # the limiter output never exceeds this (-0.18 dBFS), so int16 never saturates
MAX_LIMITING = 2.0  # normalization may push peaks at most 6 dB into the limiter; beyond that, less gain
MAX_GAIN_DB = 30.0
MIN_LOUDNESS_LUFS = -70.0  # ebur128 absolute gate; below this there is nothing to normalize

AUDIO16K = "audio16k.wav"
SPEECH16K = "speech16k.wav"
TIMEMAP = "timemap.json"


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------


@contextmanager
def atomic_wav(path: Path) -> Iterator[sf.SoundFile]:
    """A 16 kHz mono PCM16 WAV writer that appears at ``path`` only after a successful close."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        with sf.SoundFile(tmp, "w", samplerate=SR, channels=1, subtype="PCM_16", format="WAV") as f:
            yield f
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


def _decode_cmd(src: Path, channels: int) -> list[str]:
    cmd = [ffmpeg_bin(), "-nostdin", "-hide_banner", "-loglevel", "error", "-i", str(src), "-map", "0:a:0", "-vn"]
    filters = []
    if channels > 1:
        # Average the channels (ffmpeg's default -ac 1 matrix sums identical channels to +3 dB).
        g = 1.0 / channels
        filters.append("pan=mono|c0=" + "+".join(f"{g:.6g}*c{i}" for i in range(channels)))
    filters.append(f"aresample={SR}")
    cmd += ["-af", ",".join(filters), "-ac", "1", "-c:a", "pcm_f32le", "-f", "f32le", "pipe:1"]
    return cmd


def _decode_into(src: Path, raw: Path, offset_samples: int, on_samples: Callable[[int], None]) -> tuple[int, float]:
    """Decode ``src`` into ``raw`` (float32) starting at ``offset_samples``. Returns (samples, peak)."""
    try:
        channels = probe(src).channels or 1
    except Exception:  # noqa: BLE001 - let ffmpeg report unreadable files
        channels = 1
    cmd = _decode_cmd(src, channels)
    written, peak = 0, 0.0
    leftover = b""
    with tempfile.TemporaryFile() as err, open(raw, "r+b") as out:
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=err)
        assert proc.stdout is not None
        out.seek(offset_samples * 4)
        try:
            while True:
                buf = proc.stdout.read(READ_BLOCK)
                if not buf:
                    break
                buf = leftover + buf
                usable = len(buf) - len(buf) % 4
                leftover = buf[usable:]
                x = np.frombuffer(buf[:usable], dtype="<f4")
                if x.size:
                    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
                    peak = max(peak, float(np.max(np.abs(x))))
                    out.write(x.astype("<f4").tobytes())
                    written += x.size
                    on_samples(x.size)
        except BaseException:  # incl. RunnerStopped (voicevault stop): do not leave ffmpeg running
            proc.kill()
            raise
        finally:
            proc.stdout.close()
            rc = proc.wait()
        if rc != 0:
            err.seek(0)
            tail = "\n".join(err.read().decode("utf-8", "replace").strip().splitlines()[-10:])
            raise RuntimeError(f"ffmpeg で音声を読み込めませんでした: {src.name}\n{tail}")
    return written, peak


_LUFS_RE = re.compile(r"Integrated loudness:\s*\n\s*I:\s*(-?inf|-?[\d.]+)\s*LUFS", re.IGNORECASE)


def measure_loudness(raw: Path) -> float | None:
    """Integrated loudness (LUFS) of a 16 kHz mono float32 raw file, or None if silent/unknown."""
    cmd = [
        ffmpeg_bin(),
        "-nostdin",
        "-hide_banner",
        "-nostats",
        "-loglevel",
        "info",
        "-f",
        "f32le",
        "-ar",
        str(SR),
        "-ac",
        "1",
        "-i",
        str(raw),
        "-af",
        "ebur128=framelog=quiet",
        "-f",
        "null",
        "-",
    ]
    res = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace", check=False)
    if res.returncode != 0:
        tail = "\n".join(res.stderr.strip().splitlines()[-10:])
        raise RuntimeError(f"ラウドネスを測定できませんでした。\n{tail}")
    found = _LUFS_RE.findall(res.stderr)
    if not found or "inf" in found[-1].lower():
        return None
    value = float(found[-1])
    return value if value > MIN_LOUDNESS_LUFS else None


def choose_gain(loudness: float | None, peak: float, *, loudnorm: bool, target_lufs: float) -> float:
    """Linear gain for the session."""
    if loudnorm and loudness is not None:
        gain_db = max(-MAX_GAIN_DB, min(MAX_GAIN_DB, target_lufs - loudness))
        gain = 10.0 ** (gain_db / 20.0)
        if peak > 0 and peak * gain > LIMIT_KNEE * MAX_LIMITING:  # e.g. one loud transient
            gain = LIMIT_KNEE * MAX_LIMITING / peak
        return gain
    if peak > LIMIT_KNEE:  # no normalization: only avoid clipping (e.g. float sources > 0 dBFS)
        return LIMIT_KNEE / peak
    return 1.0


def soft_limit(x: np.ndarray, knee: float = LIMIT_KNEE, ceiling: float = LIMIT_CEILING) -> np.ndarray:
    """Identity below ``knee``; above it, a tanh curve that approaches but never exceeds ``ceiling``."""
    a = np.abs(x)
    over = a > knee
    if not over.any():
        return x
    y = x.copy()
    head = ceiling - knee
    y[over] = np.sign(x[over]) * (knee + head * np.tanh((a[over] - knee) / head))
    return y


def to_pcm16(x: np.ndarray) -> np.ndarray:
    return np.clip(np.round(x * 32767.0), -32768, 32767).astype(np.int16)


# ---------------------------------------------------------------------------------------------
# step
# ---------------------------------------------------------------------------------------------


class _Progress:
    """Maps stage-local progress to the overall 0..1 range, throttled to 1% steps."""

    def __init__(self, report: Callable[[float], None]) -> None:
        self.report = report
        self.last = -1.0

    def __call__(self, lo: float, hi: float, frac: float) -> None:
        v = lo + (hi - lo) * min(1.0, max(0.0, frac))
        if v - self.last >= 0.01 or v >= 1.0:
            self.last = v
            self.report(v)


def _source_offset_samples(sf_: SourceFile) -> int:
    return max(0, int(sf_.offset_ms or 0)) * SR // 1000


def run(ctx: StepContext) -> None:
    sources = ctx.source_files()
    if not sources:
        raise RuntimeError(f"セッション {ctx.session.id} にソースファイルがありません。")
    work = ctx.work_dir()
    pcfg = ctx.config.preprocess
    prog = _Progress(ctx.progress)
    prog(0, 1, 0)

    paths = []
    for s in sources:
        p = ctx.abs_path(s.path)
        if not p.is_file():
            raise FileNotFoundError(f"ソースファイルが見つかりません: {s.path}")
        paths.append(p)

    expected = [_source_offset_samples(s) + (int(s.duration_ms) * SR // 1000 if s.duration_ms else 0) for s in sources]
    session_samples = int(ctx.session.duration_ms or 0) * SR // 1000
    est_total = max(1, sum(int(s.duration_ms or 0) for s in sources) * SR // 1000)

    fd, raw_name = tempfile.mkstemp(prefix=".audio16k.", suffix=".f32.tmp", dir=work)
    os.close(fd)
    raw = Path(raw_name)
    try:
        # 1. decode all sources onto the session timeline (float32)
        with open(raw, "r+b") as f:
            f.truncate(max([session_samples, *expected]) * 4)
        done = 0
        peak = 0.0
        end_samples = 0

        def on_samples(k: int) -> None:
            nonlocal done
            done += k
            prog(0.0, 0.45, done / est_total)

        for s, p in zip(sources, paths, strict=True):
            off = _source_offset_samples(s)
            n, pk = _decode_into(p, raw, off, on_samples)
            peak = max(peak, pk)
            end_samples = max(end_samples, off + n)
            ctx.log.info("decoded source %s: %d ms at offset %d ms", s.seq, n * 1000 // SR, s.offset_ms)
        total_samples = max(end_samples, session_samples)
        with open(raw, "r+b") as f:
            f.truncate(total_samples * 4)
        prog(0.0, 0.45, 1.0)

        # 2. loudness and gain
        loudness = measure_loudness(raw) if pcfg.loudnorm else None
        gain = choose_gain(loudness, peak, loudnorm=pcfg.loudnorm, target_lufs=pcfg.target_lufs)
        ctx.log.info(
            "loudness %s LUFS, peak %.1f dBFS, gain %+.1f dB",
            "n/a" if loudness is None else f"{loudness:.1f}",
            20 * math.log10(peak) if peak > 0 else -math.inf,
            20 * math.log10(gain),
        )
        prog(0.45, 0.5, 1.0)

        # 3. audio16k.wav
        audio_path = work / AUDIO16K
        raw_mm = np.memmap(raw, dtype="<f4", mode="r", shape=(total_samples,)) if total_samples else None
        with atomic_wav(audio_path) as out:
            for i in range(0, total_samples, WRITE_BLOCK):
                assert raw_mm is not None
                x = np.asarray(raw_mm[i : i + WRITE_BLOCK], dtype=np.float32) * np.float32(gain)
                out.write(to_pcm16(soft_limit(x)))
                prog(0.5, 0.65, (i + WRITE_BLOCK) / total_samples)
        del raw_mm
    finally:
        try:
            raw.unlink()
        except FileNotFoundError:
            pass

    # 4. VAD -> TimeMap
    from voicevault.pipeline.vad import detect_speech

    ranges = detect_speech(audio_path, ctx.config, progress=lambda f: prog(0.65, 0.9, f))
    tm = TimeMap.from_speech_ranges(
        ranges, gap_ms=GAP_MS, max_chunk_ms=max(1, int(pcfg.vad.max_chunk_minutes * 60_000))
    )
    ctx.log.info(
        "VAD: %d speech spans, %d ms of %d ms, %d chunks",
        len(tm.spans),
        sum(s.duration_ms for s in tm.spans),
        total_samples * 1000 // SR,
        len(tm.chunks),
    )

    # 5. speech16k.wav, then timemap.json last (it marks the step's outputs as consistent)
    write_speech(audio_path, work / SPEECH16K, tm, progress=lambda f: prog(0.9, 1.0, f))
    tm.save(work / TIMEMAP)
    prog(0, 1, 1.0)


def write_speech(
    audio_path: Path, out_path: Path, tm: TimeMap, *, progress: Callable[[float], None] | None = None
) -> None:
    """Concatenate the TimeMap spans of ``audio_path`` with ``tm.gap_ms`` of silence in between."""
    total = max(1, sum(s.duration_ms for s in tm.spans))
    done = 0
    gap = np.zeros(tm.gap_ms * SR // 1000, dtype=np.int16)
    with sf.SoundFile(str(audio_path), "r") as src, atomic_wav(out_path) as out:
        for i, span in enumerate(tm.spans):
            if i > 0:
                out.write(gap)
            start = span.orig_start_ms * SR // 1000
            remaining = span.duration_ms * SR // 1000
            src.seek(min(start, src.frames))
            while remaining > 0:
                x = src.read(min(remaining, WRITE_BLOCK), dtype="int16", always_2d=False)
                if len(x) == 0:
                    break
                out.write(x)
                remaining -= len(x)
            if remaining > 0:  # span beyond the end of the file: keep the timeline exact
                out.write(np.zeros(remaining, dtype=np.int16))
            done += span.duration_ms
            if progress:
                progress(done / total)
