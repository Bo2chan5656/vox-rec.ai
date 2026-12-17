"""Conservative hallucination / repetition filters for ASR output (owner: C; ASR-05).

Every rule is deliberately narrow: it is better to keep a hallucination than to lose speech.

1. :func:`is_hallucination_phrase` - a segment made *only* of a known non-meeting phrase
   (YouTube-style outros, subtitle credits) is dropped. The phrase inside a longer sentence is kept.
2. :func:`collapse_loops` - a unit repeated many times in a row inside one segment is reduced to
   one occurrence (whisper's decoding loops).
3. Consecutive duplicate segments (same long text, close in time) are dropped.
4. Very-low-confidence, very short segments are dropped.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import replace

from voicevault.pipeline.asr.base import AsrSegment, AsrWord

# Whole-segment matches only (after normalization). Keep this list to phrases that practically
# never occur in a meeting/conversation recording. 「ご清聴ありがとうございました」 is NOT here:
# it is a legitimate end of a talk.
_PLEASE = r"(を)?(よろしく)?(お願い(します|いたします|致します))?"
HALLUCINATION_PATTERNS = [
    r"(最後まで)?ご視聴(いただき|頂き)?(まして)?(誠に|本当に)?ありがとうございました",
    r"チャンネル登録" + _PLEASE,
    r"(高評価|グッドボタン)(と)?チャンネル登録" + _PLEASE,
    r"チャンネル登録(と)?(高評価|グッドボタン)" + _PLEASE,
    r"(次回|次の動画)(も|で)(お楽しみに|お会いしましょう)",
    r"字幕(作成|制作|提供|翻訳)(者)?(は)?.{0,20}",
    r"thanks?(you)?forwatching",
    r"pleasesubscribe(tomychannel)?",
    r"subtitles?(by|createdby).{0,30}",
]
_HALLUCINATION_RE = re.compile("^(?:" + "|".join(f"(?:{p})" for p in HALLUCINATION_PATTERNS) + ")+$", re.IGNORECASE)

# Characters ignored when comparing/matching text.
_STRIP_RE = re.compile(r"[\s　、。，．,.!！?？・…「」『』（）()\[\]【】〜~ー\-:：♪]+")

# Loop detection: (min unit chars, min repeats). A unit is a run of chars (or tokens).
MAX_UNIT_ITEMS = 12
LOOP_RULES = ((4, 4), (2, 6), (1, 10))  # unit >= 4 chars repeated >= 4x; 2-3 chars >= 6x; 1 char >= 10x

DUPLICATE_MIN_CHARS = 6
DUPLICATE_MAX_GAP_MS = 2000

LOW_CONF = 0.3
LOW_CONF_MAX_CHARS = 4
LOW_CONF_MAX_MS = 1500


def normalize(text: str) -> str:
    """NFKC, lower-case, without spaces/punctuation (for comparisons only)."""
    return _STRIP_RE.sub("", unicodedata.normalize("NFKC", text)).lower()


def is_hallucination_phrase(text: str) -> bool:
    n = normalize(text)
    return bool(n) and _HALLUCINATION_RE.match(n) is not None


def _min_repeats(unit_chars: int) -> int:
    for min_chars, reps in LOOP_RULES:
        if unit_chars >= min_chars:
            return reps
    return 10**9


def _find_loops(items: list[str]) -> list[tuple[int, int]]:
    """``[(start, end)]`` index ranges to delete so each detected loop keeps one occurrence."""
    drops: list[tuple[int, int]] = []
    i, n = 0, len(items)
    while i < n:
        best: tuple[int, int] | None = None  # (unit_len, repeats)
        for u in range(1, min(MAX_UNIT_ITEMS, (n - i) // 2) + 1):
            unit = items[i : i + u]
            unit_chars = len(normalize("".join(unit)))
            if unit_chars == 0:
                continue
            reps = 1
            while items[i + reps * u : i + (reps + 1) * u] == unit:
                reps += 1
            if reps >= _min_repeats(unit_chars) and (best is None or reps * u > best[0] * best[1]):
                best = (u, reps)
        if best is not None:
            u, reps = best
            drops.append((i + u, i + u * reps))
            i += u * reps
        else:
            i += 1
    return drops


def collapse_loops(seg: AsrSegment) -> AsrSegment:
    """Reduce in-segment repetition loops to one occurrence (words are trimmed accordingly)."""
    if seg.words:
        # Work on characters, remembering which word each char belongs to.
        chars: list[str] = []
        owner: list[int] = []
        for wi, w in enumerate(seg.words):
            for ch in w.text:
                chars.append(ch)
                owner.append(wi)
        drops = _find_loops(chars)
        if not drops:
            return seg
        keep = [True] * len(chars)
        for a, b in drops:
            for k in range(a, b):
                keep[k] = False
        texts = [""] * len(seg.words)
        for k, ch in enumerate(chars):
            if keep[k]:
                texts[owner[k]] += ch
        words = [replace(w, text=t) for w, t in zip(seg.words, texts, strict=True) if t.strip()]
        if not words:
            return replace(seg, text="", words=[])
        text = "".join(w.text for w in words).strip()
        end = max(words[-1].end_ms, words[-1].start_ms)
        ps = [w.p for w in words if w.p is not None]
        conf = sum(ps) / len(ps) if ps else seg.confidence
        return replace(seg, text=text, words=words, end_ms=max(seg.start_ms, end), confidence=conf)
    chars = list(seg.text)
    drops = _find_loops(chars)
    if not drops:
        return seg
    keep = [True] * len(chars)
    for a, b in drops:
        for k in range(a, b):
            keep[k] = False
    return replace(seg, text="".join(c for c, k in zip(chars, keep, strict=True) if k).strip())


def _is_low_conf_tiny(seg: AsrSegment) -> bool:
    if seg.confidence is None:
        return False
    return (
        seg.confidence < LOW_CONF
        and len(normalize(seg.text)) <= LOW_CONF_MAX_CHARS
        and seg.end_ms - seg.start_ms <= LOW_CONF_MAX_MS
    )


def filter_segments(segments: list[AsrSegment]) -> list[AsrSegment]:
    """Apply all ASR-05 rules. Input must be in time order; returns a new list."""
    out: list[AsrSegment] = []
    for seg in segments:
        if is_hallucination_phrase(seg.text):
            continue
        seg = collapse_loops(seg)
        norm = normalize(seg.text)
        if not norm:
            continue
        if _is_low_conf_tiny(seg):
            continue
        if out:
            prev = out[-1]
            if (
                len(norm) >= DUPLICATE_MIN_CHARS
                and normalize(prev.text) == norm
                and seg.start_ms - prev.end_ms <= DUPLICATE_MAX_GAP_MS
            ):
                continue
        out.append(seg)
    return out


__all__ = ["AsrWord", "collapse_loops", "filter_segments", "is_hallucination_phrase", "normalize"]
