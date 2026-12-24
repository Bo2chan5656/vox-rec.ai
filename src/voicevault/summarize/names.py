"""Show renamed speakers in stored summaries (design §18).

A summary is Markdown written by the LLM from a transcript whose speakers were named by
:func:`voicevault.summarize.summarize.speaker_names` at that moment (「話者1」 for unnamed speakers,
else the display name). The mapping used is stored with the summary (``summaries.speaker_names``).
The stored text is never rewritten: when a summary is shown, copied, exported or sent to the AI,
:func:`summary_text` replaces the names used at summary time with the current ones.

Caveat: Japanese names have no word boundaries, so every occurrence of an old name is replaced
(renaming 「田中」 to 「田中先生」 also changes an unrelated 「田中」 in the text). Names ending/starting
with a digit or an ASCII word character get boundary guards (「話者1」 does not match in 「話者10」,
``Ken`` does not match in ``Kenji``).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING

from voicevault.models import speaker_display

if TYPE_CHECKING:
    from voicevault.db import Repository
    from voicevault.models import Summary

_ASCII_WORD = re.compile(r"[A-Za-z0-9_]")


def _guard(ch: str) -> str:
    """Character class an end character ``ch`` must not touch ("" = no guard)."""
    parts = []
    if _ASCII_WORD.fullmatch(ch):
        parts.append("A-Za-z0-9_")
    if ch.isdigit():
        parts.append(r"\d")  # also full-width digits: 「話者1」 is not 「話者1０」
    return f"[{''.join(parts)}]" if parts else ""


def _pattern_for(name: str) -> str:
    """Regex for ``name`` with boundary guards for digits / ASCII word characters at its ends."""
    before, after = _guard(name[0]), _guard(name[-1])
    return (f"(?<!{before})" if before else "") + re.escape(name) + (f"(?!{after})" if after else "")


def rename_pairs(used: Mapping[str, str], current: Mapping[str, str]) -> dict[str, str]:
    """old name -> new name for labels whose name changed.

    Labels missing on either side, empty names and unchanged names are ignored. An old name used by
    several labels is ambiguous and skipped, unless they all have the same new name (merged speakers).
    """
    news: dict[str, set[str]] = {}
    for label, old in used.items():
        if old and old.strip():
            news.setdefault(old.strip(), set()).add((current.get(label) or "").strip())
    pairs: dict[str, str] = {}
    for old, names in news.items():
        if len(names) == 1:
            new = next(iter(names))
            if new and new != old:
                pairs[old] = new
    return pairs


def apply_speaker_names(text: str, used: Mapping[str, str], current: Mapping[str, str]) -> str:
    """Replace the speaker names ``used`` for the summary with the ``current`` ones (label -> name).

    All replacements happen in one pass, so swaps (話者1 <-> 話者2) and chains (話者1 -> 話者2,
    話者2 -> 田中) do not cascade. Longer old names are tried first.
    """
    pairs = rename_pairs(used, current)
    if not text or not pairs:
        return text
    olds = sorted(pairs, key=lambda n: (-len(n), n))
    regex = re.compile("|".join(f"(?:{_pattern_for(n)})" for n in olds))
    return regex.sub(lambda m: pairs[m.group(0)], text)


def default_names(labels: Iterable[str]) -> dict[str, str]:
    """The names the summarizer gives unnamed speakers: 「話者N」 by sorted label."""
    return {lab: speaker_display(lab, None, i) for i, lab in enumerate(sorted(set(labels)))}


def used_names_for(summary: Summary, labels: Iterable[str]) -> dict[str, str]:
    """label -> name the summary's transcript used.

    The recorded mapping when there is one; for summaries made before it was recorded, the default
    names (「話者N」 by sorted label), which is what the summarizer used for unnamed speakers.
    """
    if summary.speaker_names is not None:
        return dict(summary.speaker_names)
    return default_names(labels)


def with_merged_names(names: Mapping[str, str], merges: Iterable[tuple[str, str]]) -> dict[str, str]:
    """``names`` plus the labels the user merged into another speaker, with that speaker's name (design §21).

    ``merges`` are (label, into_label) pairs; those into a speaker that is not in ``names`` have no effect.
    """
    return {**{label: names[into] for label, into in merges if into in names}, **names}


def merge_pairs(repo: Repository, sid: str) -> list[tuple[str, str]]:
    """(label, into_label) of the session's merged speakers, for :func:`with_merged_names`."""
    return [(m.label, m.into_label) for m in repo.list_speaker_merges(sid)]


def current_speaker_names(repo: Repository, sid: str) -> dict[str, str]:
    """label -> current name, numbered like :func:`voicevault.summarize.summarize.speaker_names`
    (labels from the speakers table and the segments, sorted). Merged speakers have the name of the
    speaker they were merged into. ``web/library.py`` has a batched copy of this."""
    by_label = {
        r["label"]: r["display_name"]
        for r in repo.conn.execute("SELECT label, display_name FROM speakers WHERE session_id = ?", (sid,))
    }
    seg_labels = {
        r[0]
        for r in repo.conn.execute(
            "SELECT DISTINCT speaker FROM segments WHERE session_id = ? AND speaker IS NOT NULL AND speaker != ''",
            (sid,),
        )
    }
    labels = sorted(set(by_label) | seg_labels)
    names = {lab: speaker_display(lab, by_label.get(lab), i) for i, lab in enumerate(labels)}
    return with_merged_names(names, merge_pairs(repo, sid))


def summary_text(repo: Repository, summary: Summary) -> str:
    """The summary's Markdown with the session's current speaker names (for every user-facing use)."""
    current = current_speaker_names(repo, summary.session_id)
    if not current:
        return summary.markdown
    used = used_names_for(summary, current)
    return apply_speaker_names(summary.markdown, used, current)
