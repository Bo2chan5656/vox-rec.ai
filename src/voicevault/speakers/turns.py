"""Speaker turns: the diarization result shared by the diarize and assign steps (design §6.2).

``work/diarization.json``::

    {"pipeline": "<name>", "num_speakers": <int>, "turns": [{"start_ms", "end_ms", "speaker"}, ...]}

Times are integer milliseconds on the session time axis (t=0 is the session start).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, NamedTuple

from voicevault.models import Speaker
from voicevault.paths import atomic_write_json

DIARIZATION_FILE = "diarization.json"


class Turn(NamedTuple):
    """One speaker turn ``[start_ms, end_ms)`` labelled e.g. ``SPEAKER_00``."""

    start_ms: int
    end_ms: int
    speaker: str


def to_turn(item: Any) -> Turn:
    """Coerce a :class:`Turn`, a ``{"start_ms","end_ms","speaker"}`` mapping, a 3-tuple or an object
    with those attributes into a :class:`Turn`."""
    if isinstance(item, Turn):
        return item
    if isinstance(item, Mapping):
        return Turn(int(round(item["start_ms"])), int(round(item["end_ms"])), str(item["speaker"]))
    if isinstance(item, tuple | list) and len(item) == 3:
        return Turn(int(round(item[0])), int(round(item[1])), str(item[2]))
    return Turn(int(round(item.start_ms)), int(round(item.end_ms)), str(item.speaker))


def normalize_turns(items: Iterable[Any]) -> list[Turn]:
    """Coerce, drop empty/negative-length turns and sort by (start, end, speaker)."""
    out = [t for t in (to_turn(i) for i in items) if t.end_ms > t.start_ms and t.speaker]
    out.sort()
    return out


def speaker_labels(turns: Iterable[Turn]) -> list[str]:
    return sorted({t.speaker for t in turns})


def speaker_totals(turns: Iterable[Turn]) -> list[Speaker]:
    """One :class:`Speaker` per label; ``total_ms`` is the length of the union of its turns."""
    by_label: dict[str, list[tuple[int, int]]] = {}
    for t in turns:
        by_label.setdefault(t.speaker, []).append((t.start_ms, t.end_ms))
    speakers: list[Speaker] = []
    for label in sorted(by_label):
        total = 0
        cur_s: int | None = None
        cur_e = 0
        for s, e in sorted(by_label[label]):
            if cur_s is None or s > cur_e:
                if cur_s is not None:
                    total += cur_e - cur_s
                cur_s, cur_e = s, e
            else:
                cur_e = max(cur_e, e)
        if cur_s is not None:
            total += cur_e - cur_s
        speakers.append(Speaker(label=label, total_ms=total))
    return speakers


def diarization_payload(pipeline: str, turns: list[Turn]) -> dict:
    return {
        "pipeline": pipeline,
        "num_speakers": len(speaker_labels(turns)),
        "turns": [{"start_ms": t.start_ms, "end_ms": t.end_ms, "speaker": t.speaker} for t in turns],
    }


def write_diarization(path: Path, pipeline: str, turns: list[Turn]) -> None:
    """Atomically write ``diarization.json``."""
    atomic_write_json(path, diarization_payload(pipeline, turns))


def load_diarization(path: Path) -> list[Turn]:
    """Turns from a ``diarization.json`` (normalized)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return normalize_turns(data.get("turns") or [])
