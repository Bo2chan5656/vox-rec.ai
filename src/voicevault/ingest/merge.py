"""Group files of one recording into sessions (IN-05) and write a session with its sources (IN-03).

Used by both the device import (``scan``) and the file import (``upload``).
"""

from __future__ import annotations

import itertools
import logging
import re
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING

from voicevault.ids import new_session_id, to_iso
from voicevault.ingest.transfer import copy_verified, remove_readonly
from voicevault.models import InputType

if TYPE_CHECKING:
    from voicevault.audio import AudioInfo
    from voicevault.config import Config
    from voicevault.db import Repository
    from voicevault.paths import Paths

log = logging.getLogger("voicevault.ingest.merge")

GAP_RECORD_MS = 1000  # gaps shorter than this are timestamp rounding noise (clocks have 1 s resolution)


@dataclass
class Prepared:
    """A source file that passed dedupe and probing and is ready to be copied."""

    path: Path
    sha256: str
    start: datetime  # aware, local
    info: AudioInfo
    start_source: str = "filename"  # bext | filename | ffprobe | mtime | now
    original: Path | None = None  # the user's file, if ``path`` is a trimmed copy of it (design §23)
    trim: dict | None = None  # its entry in the session's ``meta["trims"]``

    @property
    def source(self) -> Path:
        """The file the user chose."""
        return self.original or self.path

    @property
    def name(self) -> str:
        """The name to show, to store and to sort by."""
        return self.source.name


def _place(prev_end_ms: int, offset_ms: int) -> int:
    """Offset of a file on the session axis: never overlapping the previous file."""
    return max(offset_ms, prev_end_ms)


def layout(group: list[Prepared]) -> tuple[list[int], int, list[dict]]:
    """``(offsets_ms, duration_ms, gaps)`` for files sorted by start time.

    Offsets follow the clock (so real gaps become silence) but never overlap the previous file
    (clock jitter of up to a second would otherwise overwrite audio).
    """
    t0 = group[0].start
    offsets: list[int] = []
    gaps: list[dict] = []
    end = 0
    for i, p in enumerate(group):
        want = 0 if i == 0 else round((p.start - t0).total_seconds() * 1000)
        off = _place(end, want)
        if i and off - end >= GAP_RECORD_MS:
            gaps.append({"start_ms": end, "end_ms": off})
        offsets.append(off)
        end = off + p.info.duration_ms
    return offsets, end, gaps


def merge_groups(items: list[Prepared], max_gap_seconds: float) -> list[list[Prepared]]:
    """Split ``items`` into sessions: a file continues the previous session if it starts at most
    ``max_gap_seconds`` after that session's end."""
    ordered = sorted(items, key=lambda p: (p.start, p.path.name))
    groups: list[list[Prepared]] = []
    for item in ordered:
        if groups:
            cur = groups[-1]
            cur_end = cur[0].start + timedelta(milliseconds=layout(cur)[1])
            if item.start <= cur_end + timedelta(seconds=max_gap_seconds):
                cur.append(item)
                continue
        groups.append([item])
    return groups


RELIABLE_START_SOURCES = frozenset({"bext", "filename", "ffprobe"})
JOIN_OVERLAP_TOLERANCE_S = 5  # clock jitter / DJI split overlap (~0.15 s) is fine
JOIN_MAX_GAP_S = 3 * 3600  # larger gaps are almost certainly unrelated recordings

_DIGITS = re.compile(r"(\d+)")


class JoinError(ValueError):
    """The files cannot be joined into one recording; the (Japanese) message is shown to the user as-is."""


def natural_key(name: str) -> tuple[str | int, ...]:
    """Sort key for file names: digit runs compare numerically (``part2`` < ``part10``), case-insensitive.

    ``re.split`` with a capturing group alternates text / digits, so every position has one type.
    """
    parts = _DIGITS.split(name.lower())
    return tuple(int(p) if i % 2 else p for i, p in enumerate(parts))


def join_order(items: list[Prepared]) -> tuple[list[Prepared], str]:
    """Order ``items`` for one joined session and return ``(ordered, mode)``.

    - mode ``"time"``: every start time is reliable (bext / filename / ffprobe). Files are sorted by start;
      :func:`layout` then keeps real gaps as silence. Raises :class:`JoinError` if two files overlap by more
      than ``JOIN_OVERLAP_TOLERANCE_S`` (different versions / simultaneous mics) or are more than
      ``JOIN_MAX_GAP_S`` apart (probably unrelated recordings).
    - mode ``"filename"``: some start time is a guess (mtime / now). Files are sorted by name (natural
      order) and placed back to back (copies with adjusted ``start``); no overlap / gap checks.
    """
    if all(p.start_source in RELIABLE_START_SOURCES for p in items):
        ordered = sorted(items, key=lambda p: (p.start, natural_key(p.name)))
        for prev, nxt in itertools.pairwise(ordered):
            prev_end = prev.start + timedelta(milliseconds=prev.info.duration_ms)
            if nxt.start < prev_end - timedelta(seconds=JOIN_OVERLAP_TOLERANCE_S):
                raise JoinError(
                    f"「{prev.name}」と「{nxt.name}」は録音時間が重なっています。"
                    "同じ録音の別バージョン（_orig など）や、別のマイクで同時に録ったファイルは1つにまとめられません。"
                    "続けて録ったファイルだけを選ぶか、まとめずに取り込んでください。"
                )
            gap_s = (nxt.start - prev_end).total_seconds()
            if gap_s > JOIN_MAX_GAP_S:
                hours, minutes = divmod(int(gap_s // 60), 60)
                raise JoinError(
                    f"「{prev.name}」と「{nxt.name}」の間が約{hours}時間{minutes}分空いています。"
                    "別の録音の可能性があるため、まとめずに取り込んでください。"
                )
        return ordered, "time"
    ordered = sorted(items, key=lambda p: natural_key(p.name))
    out: list[Prepared] = []
    t = ordered[0].start
    for p in ordered:
        out.append(replace(p, start=t))
        t += timedelta(milliseconds=p.info.duration_ms)
    return out, "filename"


def _unique_session_id(repo: Repository, paths: Paths, start: datetime) -> str:
    for _ in range(20):
        sid = new_session_id(start)
        if repo.get_session(sid) is None and not paths.session_dir(sid).exists():
            return sid
    raise RuntimeError("could not allocate a unique session id")


def write_session(
    cfg: Config,
    repo: Repository,
    paths: Paths,
    group: list[Prepared],
    *,
    input_type: InputType,
    input_device: str | None,
    title: str | None = None,
    meta: dict | None = None,
    template: str | None = None,
    locations: dict[str, str] | None = None,
    memo: str | None = None,
) -> str:
    """Copy (verified) all files of ``group`` into a new session's ``source/`` and register it.

    The DB rows (session, source files, jobs if ``auto_process``) are written in one
    transaction; on any failure the copied files are removed and nothing is registered.
    ``template`` (default: ``cfg.summary.default_template``) and ``locations`` (per-session 処理場所, stored
    before the jobs are enqueued) are optional; so is ``memo`` (normalized), stored in the same transaction
    so that a runner picking the session up at once already sees it. Never starts a runner. Returns the
    session ID.
    """
    offsets, duration_ms, gaps = layout(group)
    start = group[0].start
    sid = _unique_session_id(repo, paths, start)
    src_dir = paths.source_dir(sid)
    copied: list[Path] = []
    try:
        for i, item in enumerate(group):
            dest = src_dir / f"source_{i:04d}{item.path.suffix.lower()}"
            copy_verified(item.path, dest, item.sha256)
            copied.append(dest)
        with repo.transaction():
            repo.create_session(
                started_at=to_iso(start),
                input_type=input_type,
                input_device=input_device,
                title=title,
                template=template or cfg.summary.default_template,
                diarization_enabled=cfg.diarization.enabled,
                gaps=gaps,
                meta=meta or {},
                session_id=sid,
            )
            for i, (item, dest) in enumerate(zip(group, copied, strict=True)):
                repo.add_source_file(
                    sid,
                    seq=i,
                    path=paths.rel(dest),
                    sha256=item.sha256,
                    original_path=str(item.source),
                    device_id=input_device,
                    recorded_at=to_iso(item.start),
                    offset_ms=offsets[i],
                    duration_ms=item.info.duration_ms,
                    sample_rate=item.info.sample_rate,
                    channels=item.info.channels,
                    sample_format=item.info.sample_format,
                )
            repo.update_session(
                sid, duration_ms=duration_ms, ended_at=to_iso(start + timedelta(milliseconds=duration_ms))
            )
            if locations:
                repo.update_session(sid, locations=dict(locations))
            if memo:
                repo.update_session(sid, memo=memo)
            if cfg.input.import_.auto_process:
                from voicevault.jobs.queue import enqueue_session

                enqueue_session(repo, sid)
    except BaseException:
        for f in copied:
            remove_readonly(f)
        _prune(src_dir)
        raise
    return sid


def _prune(src_dir: Path) -> None:
    """Remove the (empty) source dir and its now-empty session dir."""
    for d in (src_dir, src_dir.parent):
        try:
            d.rmdir()
        except OSError:
            break
