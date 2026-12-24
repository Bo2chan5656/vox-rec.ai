"""Step ``assign``: build DB segments from asr.json (+ diarization.json) (owner: D1; design §6.1, §6.2).

The step always runs: with diarization it splits/labels the ASR segments by speaker (SPK-03),
without it the ASR segments go to the DB with ``speaker=None``. Because the DB segments are
rebuilt from ``work/asr.json`` every time, diarizing later never re-transcribes (SPK-02).
"""

from __future__ import annotations

import json
from bisect import bisect_left
from collections.abc import Iterable, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from voicevault.models import Segment, Word
from voicevault.speakers.turns import DIARIZATION_FILE, Turn, load_diarization, normalize_turns, speaker_totals

if TYPE_CHECKING:
    from voicevault.pipeline.context import StepContext

ASR_FILE = "asr.json"

NEAREST_TURN_MAX_MS = 1000
"""A word that overlaps no turn takes the nearest turn's speaker if it is at most this far away."""
SMOOTH_MIN_WORDS = 2
SMOOTH_MIN_MS = 600
"""A speaker run with fewer than SMOOTH_MIN_WORDS words AND shorter than SMOOTH_MIN_MS is absorbed
by a neighbouring run."""


# --- turn index -------------------------------------------------------------------------------
class _TurnIndex:
    """Interval lookup over sorted turns (bisect on start + running max of end)."""

    def __init__(self, turns: Sequence[Turn]):
        self.turns = list(turns)  # sorted by start (normalize_turns)
        self.starts = [t.start_ms for t in self.turns]
        self.max_end: list[int] = []
        m = -(1 << 62)
        for t in self.turns:
            m = max(m, t.end_ms)
            self.max_end.append(m)

    def _candidates(self, a: int, b: int) -> Iterable[Turn]:
        """Turns with start < b and end > a (in reverse start order)."""
        i = bisect_left(self.starts, b) - 1
        while i >= 0 and self.max_end[i] > a:
            t = self.turns[i]
            if t.end_ms > a:
                yield t
            i -= 1

    def overlaps(self, a: int, b: int) -> dict[str, int]:
        """Overlap (ms) of ``[a, b)`` with each speaker's turns (speakers with 0 are omitted)."""
        b = max(b, a + 1)  # zero-length words behave like a 1 ms point
        out: dict[str, int] = {}
        for t in self._candidates(a, b):
            ov = min(b, t.end_ms) - max(a, t.start_ms)
            if ov > 0:
                out[t.speaker] = out.get(t.speaker, 0) + ov
        return out

    def nearest(self, a: int, b: int, max_gap: int) -> dict[str, int]:
        """Smallest gap (ms) between ``[a, b)`` and each speaker's turns, for gaps <= max_gap."""
        b = max(b, a + 1)
        out: dict[str, int] = {}
        for t in self._candidates(a - max_gap, b + max_gap):
            gap = max(t.start_ms - b, a - t.end_ms, 0)
            if gap <= max_gap and gap < out.get(t.speaker, max_gap + 1):
                out[t.speaker] = gap
        return out


def _pick_max(scores: dict[str, int], *prefer: str | None) -> str | None:
    """Speaker with the highest score; ties go to the first of ``prefer`` among the tied, else the
    smallest label (deterministic)."""
    if not scores:
        return None
    best = max(scores.values())
    tied = [s for s, v in scores.items() if v == best]
    if len(tied) == 1:
        return tied[0]
    for p in prefer:
        if p in tied:
            return p
    return min(tied)


def _pick_min(scores: dict[str, int], *prefer: str | None) -> str | None:
    return _pick_max({k: -v for k, v in scores.items()}, *prefer)


# --- per-segment assignment -------------------------------------------------------------------
def _segment_speaker(idx: _TurnIndex, start_ms: int, end_ms: int) -> str | None:
    """Max-overlap speaker of an interval, else the nearest turn within NEAREST_TURN_MAX_MS, else None."""
    sp = _pick_max(idx.overlaps(start_ms, end_ms))
    if sp is None:
        sp = _pick_min(idx.nearest(start_ms, end_ms, NEAREST_TURN_MAX_MS))
    return sp


def _word_dur(w: Word) -> int:
    return max(1, w.end_ms - w.start_ms)


def _majority(words: Sequence[Word], labels: Sequence[str | None], *prefer: str | None) -> str | None:
    """Speaker covering the most word time (ties: ``prefer``, then smallest label)."""
    weight: dict[str, int] = {}
    for w, lab in zip(words, labels, strict=True):
        if lab is not None:
            weight[lab] = weight.get(lab, 0) + _word_dur(w)
    return _pick_max(weight, *prefer)


def _word_labels(idx: _TurnIndex, seg: Segment, seg_pref: str | None) -> list[str | None]:
    """Step 1: max overlap per word; else nearest turn within 1 s; else (filled later) majority."""
    labels: list[str | None] = []
    prev: str | None = None
    for w in seg.words:
        lab = _pick_max(idx.overlaps(w.start_ms, w.end_ms), prev, seg_pref)
        if lab is None:
            lab = _pick_min(idx.nearest(w.start_ms, w.end_ms, NEAREST_TURN_MAX_MS), prev, seg_pref)
        labels.append(lab)
        if lab is not None:
            prev = lab
    if any(lab is None for lab in labels):
        fill = _majority(seg.words, labels, seg_pref) or seg_pref
        labels = [fill if lab is None else lab for lab in labels]
    return labels


def _runs(labels: Sequence[str | None]) -> list[tuple[int, int, str | None]]:
    """``[(start_index, end_index_exclusive, label)]`` of consecutive equal labels."""
    runs: list[tuple[int, int, str | None]] = []
    i = 0
    while i < len(labels):
        j = i + 1
        while j < len(labels) and labels[j] == labels[i]:
            j += 1
        runs.append((i, j, labels[i]))
        i = j
    return runs


def _smooth(idx: _TurnIndex, words: Sequence[Word], labels: list[str | None]) -> list[str | None]:
    """Step 2: absorb runs shorter than SMOOTH_MIN_WORDS words AND SMOOTH_MIN_MS into a neighbour.

    When the two neighbours differ, the one whose turns overlap the run's ±1 s window more wins
    (ties: the previous run).
    """
    labels = list(labels)
    while True:
        runs = _runs(labels)
        if len(runs) < 2:
            return labels
        for k, (i0, i1, _lab) in enumerate(runs):
            dur = words[i1 - 1].end_ms - words[i0].start_ms
            if i1 - i0 >= SMOOTH_MIN_WORDS or dur >= SMOOTH_MIN_MS:
                continue
            prev = runs[k - 1][2] if k > 0 else None
            nxt = runs[k + 1][2] if k + 1 < len(runs) else None
            if prev is None or nxt is None or prev == nxt:
                target = prev if prev is not None else nxt
            else:
                window = idx.overlaps(
                    words[i0].start_ms - NEAREST_TURN_MAX_MS, words[i1 - 1].end_ms + NEAREST_TURN_MAX_MS
                )
                target = _pick_max({prev: window.get(prev, 0), nxt: window.get(nxt, 0)}, prev)
            labels[i0:i1] = [target] * (i1 - i0)
            break  # runs changed; rescan
        else:
            return labels


def _align_words(text: str, words: Sequence[Word]) -> list[tuple[int, int]] | None:
    """Character span of each word inside ``text``, ignoring whitespace on both sides.

    Returns None when the concatenated word texts do not reproduce ``text`` (whitespace-insensitive).
    Words without non-space characters get an empty span at the current position.
    """
    spans: list[tuple[int, int]] = []
    pos = 0
    n = len(text)
    for w in words:
        start: int | None = None
        for ch in w.text:
            if ch.isspace():
                continue
            while pos < n and text[pos].isspace():
                pos += 1
            if pos >= n or text[pos] != ch:
                return None
            if start is None:
                start = pos
            pos += 1
        spans.append((pos, pos) if start is None else (start, pos))
    if text[pos:].strip():
        return None
    return spans


def _attach_blank_words(words: Sequence[Word], labels: Sequence[str | None]) -> list[str | None]:
    """Whitespace-only words follow the previous word's speaker (the next one at the start), so
    every speaker run contains visible text."""
    out = list(labels)
    blank = [not w.text.strip() for w in words]
    if all(blank):
        return out
    first = blank.index(False)
    for i in range(first):
        out[i] = out[first]
    for i in range(first + 1, len(out)):
        if blank[i]:
            out[i] = out[i - 1]
    return out


def _confidence(words: Sequence[Word], fallback: float | None) -> float | None:
    ps = [w.p for w in words if w.p is not None]
    return sum(ps) / len(ps) if ps else fallback


def _assign_segment(idx: _TurnIndex, seg: Segment) -> list[Segment]:
    base = replace(seg, id=None, seq=None, words=list(seg.words))
    seg_pref = _segment_speaker(idx, seg.start_ms, seg.end_ms)
    if not seg.words:  # rule 5
        return [replace(base, speaker=seg_pref)]

    raw = _word_labels(idx, seg, seg_pref)
    if all(lab is None for lab in raw):
        return [replace(base, speaker=None)]
    labels = _smooth(idx, seg.words, _attach_blank_words(seg.words, raw))
    runs = _runs(labels)
    if len(runs) == 1:
        return [replace(base, speaker=runs[0][2])]

    spans = _align_words(seg.text, seg.words)
    if spans is None:  # rule 4: cannot split the text safely
        return [replace(base, speaker=_majority(seg.words, raw, seg_pref))]

    out: list[Segment] = []
    for i0, i1, lab in runs:
        words = list(seg.words[i0:i1])
        nonempty = [spans[i] for i in range(i0, i1) if spans[i][1] > spans[i][0]]
        out.append(
            Segment(
                start_ms=words[0].start_ms,
                end_ms=max(words[-1].end_ms, words[0].start_ms),
                text=seg.text[nonempty[0][0] : nonempty[-1][1]].strip() if nonempty else "",
                confidence=_confidence(words, seg.confidence),
                speaker=lab,
                words=words,
                session_id=seg.session_id,
            )
        )
    return out


def assign_speakers(segments: Sequence[Segment], turns: Iterable[Any] | None) -> list[Segment]:
    """Label (and split) ASR segments by speaker. Pure function; inputs are not modified.

    - ``segments``: :class:`~voicevault.models.Segment` objects in time order, times in ms on the
      session axis, each with optional :class:`~voicevault.models.Word` list (ms, ``text``, ``p``).
    - ``turns``: diarization turns, each a :class:`~voicevault.speakers.turns.Turn`, a
      ``{"start_ms","end_ms","speaker"}`` mapping or a ``(start_ms, end_ms, speaker)`` tuple, in any
      order (overlapping turns of different speakers are allowed). ``None``/empty -> every segment
      gets ``speaker=None``.

    Returns new Segments (``id``/``seq`` cleared). Algorithm:

    1. each word gets the speaker with the largest temporal overlap (ties: previous word's speaker,
       then the segment's max-overlap speaker, then the smallest label); with no overlap, the nearest
       turn within 1 s; otherwise the segment-level majority
    2. smoothing: a run of < 2 words AND < 600 ms takes a neighbour's speaker
    3. the segment is split where the speaker changes; a piece's text is its words' text (sliced
       from the segment text so original spacing is kept), its times come from its first/last word,
       its confidence is the mean word ``p`` (segment confidence when no word has one)
    4. if the joined word texts don't reproduce the segment text (whitespace-insensitive), the
       segment is not split and gets the word-time majority speaker
    5. a segment without words gets its max-overlap speaker (nearest turn within 1 s as fallback)
    """
    norm = normalize_turns(turns or [])
    if not norm:
        return [replace(s, id=None, seq=None, speaker=None, words=list(s.words)) for s in segments]
    idx = _TurnIndex(norm)
    out: list[Segment] = []
    for seg in segments:
        out.extend(_assign_segment(idx, seg))
    return out


# --- asr.json ---------------------------------------------------------------------------------
def segments_from_asr(data: dict) -> list[Segment]:
    """Segments of an ``asr.json`` document (design §6.2)."""
    out: list[Segment] = []
    for s in data.get("segments") or []:
        words = [
            Word(
                start_ms=int(round(w["start_ms"])),
                end_ms=int(round(w["end_ms"])),
                text=str(w.get("text", "")),
                p=None if w.get("p") is None else float(w["p"]),
            )
            for w in s.get("words") or []
        ]
        out.append(
            Segment(
                start_ms=int(round(s["start_ms"])),
                end_ms=int(round(s["end_ms"])),
                text=str(s.get("text", "")),
                confidence=None if s.get("confidence") is None else float(s["confidence"]),
                words=words,
            )
        )
    out.sort(key=lambda seg: (seg.start_ms, seg.end_ms))
    return out


def run(ctx: StepContext) -> None:
    """asr.json (+ diarization.json when the session has diarization ON) -> DB segments/speakers.

    Idempotent: segments are replaced (seq renumbered 0..), speakers are upserted from the turns
    (display names kept) and the user's merges are applied again. Without diarization the speakers
    table is cleared.
    """
    sid = ctx.session.id
    work = ctx.work_dir()
    asr_path = work / ASR_FILE
    if not asr_path.exists():
        raise FileNotFoundError(f"文字起こしの結果（{asr_path}）がありません。先に文字起こしを実行してください。")
    segments = segments_from_asr(json.loads(asr_path.read_text(encoding="utf-8")))
    ctx.progress(0.2)

    turns: list[Turn] | None = None
    diar_path = work / DIARIZATION_FILE
    if ctx.session.diarization_enabled:
        if diar_path.exists():
            turns = load_diarization(diar_path)
        else:
            ctx.log.warning("session %s: diarization is ON but %s is missing; speakers left empty", sid, diar_path.name)

    result = assign_speakers(segments, turns)
    ctx.progress(0.8)
    with ctx.repo.transaction():
        ctx.repo.replace_segments(sid, result)
        ctx.repo.upsert_speakers(sid, speaker_totals(turns or []))
        ctx.repo.reapply_speaker_merges(sid)  # speakers the user merged stay merged (design §21)
    ctx.log.info(
        "assign: session %s, %d asr segments -> %d segments, %d speakers",
        sid,
        len(segments),
        len(result),
        len({s.speaker for s in result if s.speaker}),
    )
    ctx.progress(1.0)
