"""Cut a time range of a session into a new session (owner: B; design §9, PRE-03)."""

from __future__ import annotations

import logging
import os
import re
import subprocess
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING

from voicevault.audio import ffmpeg_bin, sha256_file
from voicevault.ids import new_session_id, parse_iso, to_iso
from voicevault.ingest.transfer import remove_readonly
from voicevault.models import InputType

if TYPE_CHECKING:
    from voicevault.config import Config
    from voicevault.db import Repository
    from voicevault.models import Session
    from voicevault.paths import Paths

log = logging.getLogger("voicevault.ingest.cut")

_ELAPSED_RE = re.compile(r"^(?:(?P<h>\d+):)?(?P<m>\d+):(?P<s>\d+(?:\.\d+)?)$")
_SECONDS_RE = re.compile(r"^\d+(?:\.\d+)?$")
_WALL_RE = re.compile(r"^@(?P<h>\d{1,2}):(?P<m>\d{2})(?::(?P<s>\d{2}(?:\.\d+)?))?$")
_ISO_RE = re.compile(r"^\d{4}-\d{2}-\d{2}")
_DAY_MS = 86_400_000
_BLOCK_SAMPLES = 1 << 18


def format_hms(ms: int) -> str:
    s = max(0, round(ms / 1000))
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def _check_range(ms: int, session: Session, spec: str) -> int:
    if ms < 0:
        raise ValueError(f"「{spec}」はセッションの開始より前です。")
    if session.duration_ms is not None and ms > session.duration_ms:
        raise ValueError(f"「{spec}」はセッションの長さ（{format_hms(session.duration_ms)}）を超えています。")
    return ms


def parse_elapsed(spec: str) -> int | None:
    """Milliseconds of an elapsed time (``MM:SS``, ``HH:MM:SS``, ``H:MM:SS.mmm`` or plain seconds).

    None if ``spec`` is not written as an elapsed time; ``ValueError`` (Japanese message) if it is one with
    impossible minutes or seconds.
    """
    text = spec.strip()
    if m := _ELAPSED_RE.match(text):
        h, mi, sec = int(m["h"] or 0), int(m["m"]), float(m["s"])
        if m["h"] is not None and mi > 59 or sec >= 60:
            raise ValueError(f"時間の形式が正しくありません: {spec}")
        return round(((h * 60 + mi) * 60 + sec) * 1000)
    if _SECONDS_RE.match(text):
        return round(float(text) * 1000)
    return None


def parse_time_spec(spec: str, session: Session) -> int:
    """Convert a time specification to milliseconds from the session start.

    - elapsed time: ``MM:SS``, ``HH:MM:SS``, ``H:MM:SS.mmm`` (or plain seconds such as ``90.5``)
    - wall-clock time on the session's date: ``@HH:MM`` / ``@HH:MM:SS`` (after midnight if it is
      earlier than the session start)
    - full ISO datetime: ``2026-11-27T14:05:00`` (naive = local time)

    Raises ``ValueError`` (Japanese message) for malformed input or a value outside the session.
    """
    text = spec.strip()
    start = parse_iso(session.started_at)
    if m := _WALL_RE.match(text):
        h, mi = int(m["h"]), int(m["m"])
        sec = float(m["s"] or 0)
        if h > 23 or mi > 59 or sec >= 60:
            raise ValueError(f"時刻の形式が正しくありません: {spec}")
        local = start.astimezone()
        base = local.replace(hour=h, minute=mi, second=0, microsecond=0)
        delta = round((base - local).total_seconds() * 1000 + sec * 1000)
        if delta < 0 and session.duration_ms is not None and delta + _DAY_MS <= session.duration_ms:
            delta += _DAY_MS  # the session crossed midnight
        return _check_range(delta, session, spec)
    if _ISO_RE.match(text):
        try:
            dt = parse_iso(text)
        except ValueError as e:
            raise ValueError(f"日時の形式が正しくありません: {spec}") from e
        return _check_range(round((dt - start).total_seconds() * 1000), session, spec)
    elapsed = parse_elapsed(spec)
    if elapsed is not None:
        return _check_range(elapsed, session, spec)
    raise ValueError(f"時間の形式が正しくありません: {spec}（例: 12:30、1:02:03、@14:05、2026-11-27T14:05:00）")


def _decode_segment(path: Path, start_s: float, dur_s: float, sr: int, channels: int):
    """Yield float32 blocks (frames x channels) of ``path[start_s : start_s + dur_s]`` resampled to ``sr``."""
    import numpy as np

    cmd = [
        ffmpeg_bin(), "-v", "error", "-nostdin",
        "-ss", f"{start_s:.6f}", "-t", f"{dur_s:.6f}", "-i", str(path),
        "-vn", "-ac", str(channels), "-ar", str(sr), "-f", "f32le", "-",
    ]  # fmt: skip
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None
    frame_bytes = 4 * channels
    pending = b""
    try:
        while True:
            chunk = proc.stdout.read(_BLOCK_SAMPLES * frame_bytes)
            if not chunk:
                break
            pending += chunk
            usable = len(pending) - len(pending) % frame_bytes
            if usable:
                yield np.frombuffer(pending[:usable], dtype=np.float32).reshape(-1, channels)
                pending = pending[usable:]
    finally:
        proc.stdout.close()
        err = proc.stderr.read().decode("utf-8", "replace") if proc.stderr else ""
        if proc.stderr:
            proc.stderr.close()
        code = proc.wait()
    if code != 0:
        raise RuntimeError(f"ffmpeg が失敗しました: {err.strip()[:300]}")


def _render_range(sources: list, paths: Paths, start_ms: int, end_ms: int, out: Path, sr: int, channels: int) -> int:
    """Write ``[start_ms, end_ms)`` of the session timeline (silence in gaps) to a 24-bit FLAC; returns frames."""
    import numpy as np
    import soundfile as sf

    total = round((end_ms - start_ms) * sr / 1000)
    pos = 0

    def pad_to(w: sf.SoundFile, target: int) -> None:
        nonlocal pos
        while pos < target:
            n = min(_BLOCK_SAMPLES, target - pos)
            w.write(np.zeros((n, channels), dtype=np.float32))
            pos += n

    with sf.SoundFile(str(out), "w", samplerate=sr, channels=channels, format="FLAC", subtype="PCM_24") as w:
        for sf_row in sorted(sources, key=lambda r: (r.offset_ms, r.seq)):
            src_dur = sf_row.duration_ms or 0
            seg_a = max(start_ms, sf_row.offset_ms)
            seg_b = min(end_ms, sf_row.offset_ms + src_dur)
            if seg_b <= seg_a:
                continue
            seg_start_sample = round((seg_a - start_ms) * sr / 1000)
            pad_to(w, seg_start_sample)
            skip = pos - seg_start_sample  # overlap with what was already written
            want = total - pos
            blocks = _decode_segment(
                paths.abs(sf_row.path), (seg_a - sf_row.offset_ms) / 1000, (seg_b - seg_a) / 1000, sr, channels
            )
            try:
                for block in blocks:
                    if skip > 0:
                        drop = min(skip, len(block))
                        block, skip = block[drop:], skip - drop
                    if len(block) > want:
                        block = block[:want]
                    if len(block):
                        w.write(block)
                        pos += len(block)
                        want -= len(block)
                    if want <= 0:
                        break
            finally:
                blocks.close()
        pad_to(w, total)
    return total


def _cut_gaps(gaps: list[dict], start_ms: int, end_ms: int) -> list[dict]:
    out = []
    for g in gaps or []:
        a, b = max(g["start_ms"], start_ms), min(g["end_ms"], end_ms)
        if b > a:
            out.append({"start_ms": a - start_ms, "end_ms": b - start_ms})
    return out


def cut_session(
    cfg: Config,
    repo: Repository,
    paths: Paths,
    session_id: str,
    start_ms: int,
    end_ms: int,
    *,
    title: str | None = None,
) -> str:
    """Create a ``cut`` session from ``[start_ms, end_ms)`` of ``session_id`` and return its ID.

    The range may span several source files; gaps between them become silence. The audio is written
    as one 24-bit FLAC at the parent's sample rate (and channel count) into the new session's
    ``source/``. The parent's memo is inherited. Enqueues the new session if
    ``input.import.auto_process`` (never spawns the runner).
    Raises ``LookupError`` (no such session) or ``ValueError`` (bad range / no audio).
    """
    parent = repo.get_session(session_id)
    if parent is None:
        raise LookupError(f"セッションが見つかりません: {session_id}")
    if not 0 <= start_ms < end_ms:
        raise ValueError("開始は終了より前にしてください。")
    if parent.duration_ms is not None and end_ms > parent.duration_ms:
        raise ValueError(f"終了がセッションの長さ（{format_hms(parent.duration_ms)}）を超えています。")
    sources = repo.list_source_files(session_id)
    if not sources:
        raise ValueError("このセッションには元の音声ファイルがありません。")
    first = min(sources, key=lambda r: r.seq)
    sr = first.sample_rate or 48000
    channels = max(1, min(first.channels or 1, 2))

    started = parse_iso(parent.started_at) + timedelta(milliseconds=start_ms)
    sid = new_session_id(started)
    while repo.get_session(sid) is not None or paths.session_dir(sid).exists():
        sid = new_session_id(started)
    final = paths.source_dir(sid) / "source_0000.flac"
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = final.with_name(f".{final.name}.part")
    try:
        _render_range(sources, paths, start_ms, end_ms, tmp, sr, channels)
        os.replace(tmp, final)
        os.chmod(final, 0o444)
        sha = sha256_file(final)
        label = parent.title or parent.id
        default_title = f"{label}（切り出し {format_hms(start_ms)}–{format_hms(end_ms)}）"
        duration_ms = end_ms - start_ms
        with repo.transaction():
            repo.create_session(
                started_at=to_iso(started),
                input_type=InputType.cut,
                input_device=parent.input_device,
                title=title or default_title,
                template=cfg.summary.default_template,
                diarization_enabled=cfg.diarization.enabled,
                parent_session_id=parent.id,
                cut_from_ms=start_ms,
                cut_to_ms=end_ms,
                gaps=_cut_gaps(parent.gaps, start_ms, end_ms),
                meta={"parent": parent.id},
                session_id=sid,
            )
            repo.add_source_file(
                sid,
                seq=0,
                path=paths.rel(final),
                sha256=sha,
                original_path=None,
                device_id=parent.input_device,
                recorded_at=to_iso(started),
                offset_ms=0,
                duration_ms=duration_ms,
                sample_rate=sr,
                channels=channels,
                sample_format="s24le",
            )
            repo.update_session(
                sid, duration_ms=duration_ms, ended_at=to_iso(started + timedelta(milliseconds=duration_ms))
            )
            if parent.memo:
                repo.update_session(sid, memo=parent.memo)
            if cfg.input.import_.auto_process:
                from voicevault.jobs.queue import enqueue_session

                enqueue_session(repo, sid)
    except BaseException:
        tmp.unlink(missing_ok=True)
        remove_readonly(final)
        for d in (final.parent, final.parent.parent):
            try:
                d.rmdir()
            except OSError:
                break
        raise
    return sid
