"""Fixtures for the question tests: a recording with a transcript and a summary, no caffeinate."""

from __future__ import annotations

import contextlib
from collections.abc import Callable

import pytest

from voicevault import system
from voicevault.db import Repository
from voicevault.models import InputType, Segment, Session, Speaker


@pytest.fixture(autouse=True)
def _no_caffeinate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(system, "prevent_sleep", contextlib.nullcontext)


@pytest.fixture
def recording(repo: Repository) -> Callable[..., Session]:
    """``recording(transcript=True, summary=True, **create_kwargs)``: a session with two speakers,
    three segments and one summary (no audio files)."""

    def _make(
        *, transcript: bool = True, summary: bool = True, started_at: str = "2026-12-05T10:00:00+09:00", **kw
    ) -> Session:
        s = repo.create_session(started_at=started_at, input_type=InputType.import_, title="定例", **kw)
        if transcript:
            repo.upsert_speakers(s.id, [Speaker(label="SPEAKER_00", display_name="田中"), Speaker(label="SPEAKER_01")])
            repo.replace_segments(
                s.id,
                [
                    Segment(start_ms=1000, end_ms=3000, text="予算は三千万円です", speaker="SPEAKER_00"),
                    Segment(start_ms=65_000, end_ms=67_000, text="来月に承認します", speaker="SPEAKER_01"),
                    Segment(start_ms=130_000, end_ms=131_000, text="以上です", speaker="SPEAKER_00"),
                ],
            )
        if summary:
            repo.add_summary(s.id, template="general", model="fake", markdown="### 要点\n- 予算は三千万円")
        return repo.get_session(s.id) or s

    return _make
