"""Mapping between the condensed (speech-only) timeline and the original session timeline (design §6.3).

``speech16k.wav`` is made by concatenating the VAD speech ranges of ``audio16k.wav`` with
``gap_ms`` of silence *between* consecutive ranges (none before the first or after the last).
Each range becomes a :class:`Span`. ASR runs on the condensed audio in :class:`Chunk` units;
its timestamps are mapped back with :meth:`TimeMap.to_original`.
"""

from __future__ import annotations

import bisect
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from voicevault.paths import atomic_write_json

TIMEMAP_VERSION = 1


@dataclass(frozen=True)
class Span:
    cond_start_ms: int
    orig_start_ms: int
    duration_ms: int

    @property
    def cond_end_ms(self) -> int:
        return self.cond_start_ms + self.duration_ms

    @property
    def orig_end_ms(self) -> int:
        return self.orig_start_ms + self.duration_ms


@dataclass(frozen=True)
class Chunk:
    index: int
    cond_start_ms: int
    cond_end_ms: int

    @property
    def duration_ms(self) -> int:
        return self.cond_end_ms - self.cond_start_ms


def _normalize_ranges(ranges_ms: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Sort, drop empty ranges, clamp negatives to 0, merge overlapping/touching ranges."""
    cleaned = sorted((max(0, int(s)), int(e)) for s, e in ranges_ms)
    merged: list[tuple[int, int]] = []
    for s, e in cleaned:
        if e <= s:
            continue
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


@dataclass
class TimeMap:
    spans: list[Span] = field(default_factory=list)
    chunks: list[Chunk] = field(default_factory=list)
    gap_ms: int = 200

    def __post_init__(self) -> None:
        self._starts = [s.cond_start_ms for s in self.spans]

    @classmethod
    def from_speech_ranges(
        cls, ranges_ms: list[tuple[int, int]], *, gap_ms: int = 200, max_chunk_ms: int = 600_000
    ) -> TimeMap:
        """Build spans from original-timeline speech ranges ``[(start_ms, end_ms), ...]``.

        Ranges may be unsorted/overlapping; they are merged first. Chunks split only at span
        boundaries and are at most ``max_chunk_ms`` long, unless a single span is longer.
        """
        if gap_ms < 0:
            raise ValueError("gap_ms must be >= 0")
        if max_chunk_ms <= 0:
            raise ValueError("max_chunk_ms must be > 0")
        spans: list[Span] = []
        cond = 0
        for s, e in _normalize_ranges(ranges_ms):
            if spans:
                cond += gap_ms
            spans.append(Span(cond_start_ms=cond, orig_start_ms=s, duration_ms=e - s))
            cond += e - s

        chunks: list[Chunk] = []
        start: Span | None = None
        last: Span | None = None
        for span in spans:
            if start is not None and last is not None and span.cond_end_ms - start.cond_start_ms > max_chunk_ms:
                chunks.append(Chunk(len(chunks), start.cond_start_ms, last.cond_end_ms))
                start = None
            if start is None:
                start = span
            last = span
        if start is not None and last is not None:
            chunks.append(Chunk(len(chunks), start.cond_start_ms, last.cond_end_ms))
        return cls(spans=spans, chunks=chunks, gap_ms=gap_ms)

    def total_cond_ms(self) -> int:
        """Length of the condensed audio (0 if there is no speech)."""
        return self.spans[-1].cond_end_ms if self.spans else 0

    def to_original(self, cond_ms: int) -> int:
        """Map a condensed-timeline time to the original timeline.

        - inside a span: linear offset
        - in a gap between spans (or exactly at a span's end): the previous span's original end
        - before the first span (negative): the first span's original start
        - after the last span: the last span's original end
        - no spans at all: returned unchanged
        """
        if not self.spans:
            return int(cond_ms)
        i = bisect.bisect_right(self._starts, cond_ms) - 1
        if i < 0:
            return self.spans[0].orig_start_ms
        span = self.spans[i]
        if cond_ms < span.cond_end_ms:
            return span.orig_start_ms + int(cond_ms - span.cond_start_ms)
        return span.orig_end_ms

    def spans_in_chunk(self, chunk: Chunk) -> list[Span]:
        """Spans that make up ``chunk``."""
        return [s for s in self.spans if s.cond_start_ms >= chunk.cond_start_ms and s.cond_end_ms <= chunk.cond_end_ms]

    def to_dict(self) -> dict:
        return {
            "version": TIMEMAP_VERSION,
            "gap_ms": self.gap_ms,
            "spans": [asdict(s) for s in self.spans],
            "chunks": [asdict(c) for c in self.chunks],
        }

    def save(self, path: Path) -> None:
        """Atomically write ``{"version":1,"gap_ms":..,"spans":[...],"chunks":[...]}``."""
        atomic_write_json(Path(path), self.to_dict())

    @classmethod
    def load(cls, path: Path) -> TimeMap:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("version") != TIMEMAP_VERSION:
            raise ValueError(f"unsupported timemap version: {data.get('version')!r}")
        return cls(
            spans=[Span(**s) for s in data["spans"]],
            chunks=[Chunk(**c) for c in data["chunks"]],
            gap_ms=int(data.get("gap_ms", 200)),
        )
