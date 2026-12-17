"""Splitting the session audio into parts for upload (design §13.5).

Owner: G2.

``work/audio16k.wav`` (16 kHz mono PCM16, the session timeline) is cut into parts of at most
``colab.part_minutes``. Each cut sits in the middle of the longest silence (outside the VAD speech
ranges of ``timemap.json``) in the second half of the part, so a word is rarely split; without any
silence there it is a hard cut at the target length. Parts are encoded as FLAC with ffmpeg into
``work/colab/part_NNNN.flac`` (reused while ``audio16k.wav`` is unchanged) and uploaded once per VM
to ``<sid>/part_NNNN.flac`` (``ColabSession.memo()``).
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

import soundfile as sf

from voicevault.audio import ffmpeg_bin
from voicevault.paths import atomic_write_json
from voicevault.timemap import TimeMap

if TYPE_CHECKING:
    from voicevault.colab.session import ColabSession
    from voicevault.pipeline.context import StepContext

SR = 16000
AUDIO_FILE = "audio16k.wav"
TIMEMAP_FILE = "timemap.json"
PARTS_DIR = "colab"
MANIFEST = "parts.json"
MANIFEST_VERSION = 1
MIN_PART_MS = 1_000  # guards against a zero or negative part_minutes
READ_BLOCK = SR * 60


def _merge(ranges: list[tuple[int, int]], total_ms: int) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for s, e in sorted((max(0, int(a)), min(total_ms, int(b))) for a, b in ranges):
        if e <= s:
            continue
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def silences(total_ms: int, speech_ranges_ms: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """The complement of the speech ranges within ``[0, total_ms)``."""
    out: list[tuple[int, int]] = []
    t = 0
    for s, e in _merge(speech_ranges_ms, total_ms):
        if s > t:
            out.append((t, s))
        t = max(t, e)
    if t < total_ms:
        out.append((t, total_ms))
    return out


def plan_parts(total_ms: int, speech_ranges_ms: list[tuple[int, int]], part_ms: int) -> list[tuple[int, int]]:
    """Cover ``[0, total_ms)`` without gaps; each boundary sits in the middle of the longest silence
    before its target position (or at the target position if there is none).

    The silence is looked for in the second half of each part (``[start + part_ms/2, start +
    part_ms]``), so every part but the last is between half and the full ``part_ms`` long; the last
    one may be shorter. Ties go to the later silence.
    """
    if part_ms <= 0:
        raise ValueError("part_ms must be > 0")
    total_ms = int(total_ms)
    if total_ms <= 0:
        return []
    quiet = silences(total_ms, speech_ranges_ms)
    parts: list[tuple[int, int]] = []
    start = 0
    while total_ms - start > part_ms:
        target = start + part_ms
        lo = start + max(1, part_ms // 2)
        best: tuple[int, int] | None = None
        for s, e in quiet:
            a, b = max(s, lo), min(e, target)
            if b <= a:
                continue
            if best is None or (b - a) >= (best[1] - best[0]):
                best = (a, b)
        cut = (best[0] + best[1]) // 2 if best is not None else target
        cut = min(max(cut, start + 1), target)
        parts.append((start, cut))
        start = cut
    parts.append((start, total_ms))
    return parts


# --- encoding / upload -------------------------------------------------------------------------


def _audio_key(audio: Path, plan: list[tuple[int, int]]) -> str:
    st = audio.stat()
    raw = json.dumps([st.st_size, st.st_mtime_ns, plan]).encode()
    return hashlib.sha256(raw).hexdigest()[:12]


def _speech_ranges(work: Path) -> list[tuple[int, int]]:
    tm_path = work / TIMEMAP_FILE
    if not tm_path.is_file():
        return []
    tm = TimeMap.load(tm_path)
    return [(s.orig_start_ms, s.orig_end_ms) for s in tm.spans]


def _encode_part(audio: Path, start_ms: int, end_ms: int, dest: Path) -> None:
    """Samples ``[start_ms, end_ms)`` of a 16 kHz WAV -> FLAC (sample exact: PCM is piped to ffmpeg)."""
    a, b = start_ms * SR // 1000, end_ms * SR // 1000
    tmp = dest.with_name(f".{dest.stem}.tmp.flac")
    cmd = [
        ffmpeg_bin(),
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-f",
        "s16le",
        "-ar",
        str(SR),
        "-ac",
        "1",
        "-i",
        "pipe:0",
        "-c:a",
        "flac",
        str(tmp),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        with sf.SoundFile(str(audio), "r") as src:
            src.seek(min(a, src.frames))
            remaining = b - a
            while remaining > 0:
                x = src.read(min(remaining, READ_BLOCK), dtype="int16", always_2d=False)
                if len(x) == 0:
                    break
                proc.stdin.write(x.astype("<i2").tobytes())
                remaining -= len(x)
        proc.stdin.close()
        err = proc.stderr.read() if proc.stderr is not None else b""
        rc = proc.wait()
    except BaseException:
        proc.kill()
        proc.wait()
        tmp.unlink(missing_ok=True)
        raise
    if rc != 0:
        tmp.unlink(missing_ok=True)
        detail = err.decode("utf-8", "replace")[-300:]
        raise RuntimeError(f"FLAC への変換に失敗しました（ffmpeg 終了コード {rc}）: {detail}")
    os.replace(tmp, dest)


def local_parts(ctx: StepContext) -> tuple[str, list[dict]]:
    """Encode (or reuse) ``work/colab/part_NNNN.flac``. Returns ``(key, [{"file","start_ms","end_ms"}])``."""
    work = ctx.work_dir()
    audio = work / AUDIO_FILE
    if not audio.is_file():
        raise FileNotFoundError(f"前処理済みの音声（{audio}）がありません。先に前処理を実行してください。")
    info = sf.info(str(audio))
    total_ms = int(info.frames * 1000 // info.samplerate) if info.samplerate else 0
    part_ms = max(MIN_PART_MS, int(ctx.config.colab.part_minutes * 60_000))
    plan = plan_parts(total_ms, _speech_ranges(work), part_ms)
    key = _audio_key(audio, plan)
    out_dir = work / PARTS_DIR
    manifest_path = out_dir / MANIFEST
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        manifest = {}
    parts = [{"file": f"part_{i:04d}.flac", "start_ms": s, "end_ms": e} for i, (s, e) in enumerate(plan)]
    if (
        manifest.get("version") == MANIFEST_VERSION
        and manifest.get("key") == key
        and manifest.get("parts") == parts
        and all((out_dir / p["file"]).is_file() for p in parts)
    ):
        return key, parts
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("part_*.flac"):
        old.unlink(missing_ok=True)
    manifest_path.unlink(missing_ok=True)
    for p in parts:
        _encode_part(audio, p["start_ms"], p["end_ms"], out_dir / p["file"])
    atomic_write_json(manifest_path, {"version": MANIFEST_VERSION, "key": key, "parts": parts})
    ctx.log.info("colab: encoded %d FLAC parts (%d ms)", len(parts), total_ms)
    return key, parts


def ensure_parts(
    ctx: StepContext, session: ColabSession, *, progress: Callable[[float], None] | None = None
) -> list[dict]:
    """FLAC parts of ``work/audio16k.wav`` (``work/colab/part_NNNN.flac``), uploaded once per VM.

    Returns ``[{"path": "<sid>/part_NNNN.flac", "offset_ms": ..., "duration_ms": ...}]``.
    ``session.memo()`` remembers ``f"parts:{sid}:{key}"`` (and each uploaded part) where ``key``
    hashes the size / mtime of ``audio16k.wav`` and the plan, so a re-preprocess uploads again.
    """
    sid = ctx.session.id
    key, parts = local_parts(ctx)
    out_dir = ctx.work_dir() / PARTS_DIR
    memo = session.memo()
    all_key = f"parts:{sid}:{key}"
    result = [
        {"path": f"{sid}/{p['file']}", "offset_ms": p["start_ms"], "duration_ms": p["end_ms"] - p["start_ms"]}
        for p in parts
    ]
    if all_key in memo:
        if progress is not None:
            progress(1.0)
        return result
    total = max(1, sum((out_dir / p["file"]).stat().st_size for p in parts))
    done = 0
    sent = 0
    for p, r in zip(parts, result, strict=True):
        part_key = f"part:{sid}:{key}:{p['file']}"
        local = out_dir / p["file"]
        if part_key not in memo:
            session.upload(local, r["path"], session_id=sid, kind="audio")
            memo.add(part_key)
            sent += 1
        done += local.stat().st_size
        if progress is not None:
            progress(done / total)
    memo.add(all_key)
    ctx.log.info("colab: uploaded %d of %d audio parts", sent, len(parts))
    return result
