"""Clean up degenerate LLM output (owner: D2).

A model that falls into a loop repeats the same line, the same block of lines or the same phrase
until the output cap stops it. :func:`collapse_repetition` keeps the first copy and drops the rest;
it is cheap and applied to every reply, so it must leave normal Markdown alone (distinct bullets,
tables, headings, code fences).
"""

from __future__ import annotations

import re

MIN_UNIT_CHARS = 4  # shortest phrase treated as a loop inside a line
MAX_UNIT_CHARS = 200
MIN_LOOP_REPEATS = 3  # a phrase must appear at least this many times in a row
MIN_LOOP_CHARS = 30  # ... and the looping region must be at least this long

_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_MARKUP_ONLY_RE = re.compile(r"^[\s|:\-=*_#>+.`~]*$")  # table separators, rules, empty bullets
_WORD_RE = re.compile(r"\w")


def _key(line: str) -> str:
    return line.strip()


def _dedupe_lines(lines: list[str]) -> list[str]:
    """Drop a non-blank line equal to the previous non-blank line (blank lines between them go too)."""
    out: list[str] = []
    last: str | None = None
    in_fence = False
    for line in lines:
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            out.append(line)
            last = None
            continue
        k = _key(line)
        if not k:
            out.append(line)
            continue
        if not in_fence and k == last and not _MARKUP_ONLY_RE.match(k):
            while out and not _key(out[-1]):
                out.pop()
            continue
        out.append(line)
        last = k
    return out


def _strip_trailing_blanks(lines: list[str]) -> list[str]:
    lines = list(lines)
    while lines and not _key(lines[-1]):
        lines.pop()
    return lines


def _cut_tail_blocks(lines: list[str]) -> list[str]:
    """Cut a trailing loop of whole lines: the tail has period ``k`` (in lines) over at least two full
    copies -> keep the first copy (``A B A B A`` -> ``A B``)."""
    lines = _strip_trailing_blanks(lines)
    keys = [_key(x) for x in lines]
    n = len(keys)
    best_keep, best_region = n, 0
    for k in range(1, n // 2 + 1):
        j = n - 1 - k
        while j >= 0 and keys[j] == keys[j + k]:
            j -= 1
        region = n - (j + 1)  # keys[j+1:] has period k
        unit = keys[j + 1 : j + 1 + k]
        if region >= 2 * k and region > best_region and any(t and not _MARKUP_ONLY_RE.match(t) for t in unit):
            best_keep, best_region = j + 1 + k, region
    return _strip_trailing_blanks(lines[:best_keep])


def _loop_in_line(s: str) -> str:
    """Collapse a phrase repeated to the end of ``s`` (``ABCABCABCAB`` -> ``ABC``)."""
    if len(s) < MIN_LOOP_CHARS or _MARKUP_ONLY_RE.match(s):
        return s
    n = len(s)
    best_start, best_p, best_len = -1, 0, 0
    for p in range(MIN_UNIT_CHARS, min(MAX_UNIT_CHARS, n // MIN_LOOP_REPEATS) + 1):
        j = n - 1 - p
        while j >= 0 and s[j] == s[j + p]:
            j -= 1
        region = n - (j + 1)  # s[j+1:] has period p
        if region >= MIN_LOOP_REPEATS * p and region >= MIN_LOOP_CHARS and region > best_len:
            unit = s[j + 1 : j + 1 + p]
            if _WORD_RE.search(unit) and len(set(unit)) > 1:  # "ーーーー" is a rule, not a loop
                best_start, best_p, best_len = j + 1, p, region
    if best_start < 0:
        return s
    return s[: best_start + best_p].rstrip()


def _is_partial_of_earlier(lines: list[str]) -> bool:
    """The last line is a strict prefix of an earlier line (a loop cut in the middle of a line)."""
    last = _key(lines[-1])
    return bool(last) and any(_key(x).startswith(last) and _key(x) != last for x in lines[:-1])


def collapse_repetition(text: str) -> str:
    """Drop repeated output: consecutive duplicate lines, a trailing block that repeats the block
    before it (also when the last copy was cut mid-line) and a phrase looping to the end of the last line.
    """
    if not text:
        return text
    original = _strip_trailing_blanks(text.split("\n"))
    lines = _strip_trailing_blanks(_dedupe_lines(original))
    if not lines:
        return ""
    cut = _cut_tail_blocks(lines)
    if len(cut) == len(lines) and len(lines) > 2 and _is_partial_of_earlier(lines):
        # A loop cut in the middle of a line: the partial last line hides the loop / is its remnant.
        head = _strip_trailing_blanks(lines[:-1])
        trial = _cut_tail_blocks(head)
        if len(trial) < len(head) or len(lines) < len(original):
            cut = trial
    lines = cut
    if lines:
        lines[-1] = _loop_in_line(lines[-1])
    out = "\n".join(lines)
    if out == "\n".join(original):
        return text  # nothing removed: keep the reply byte for byte
    return out


def repeated_lines(text: str) -> int:
    """Number of non-blank lines that repeat an earlier line (a measure of how degenerate a reply is)."""
    seen: set[str] = set()
    count = 0
    for line in text.splitlines():
        k = _key(line)
        if not k or _MARKUP_ONLY_RE.match(k):
            continue
        if k in seen:
            count += 1
        seen.add(k)
    return count
