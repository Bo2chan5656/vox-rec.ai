"""Fixtures for the web UI tests (FastAPI TestClient on a loopback Host)."""

from __future__ import annotations

from collections.abc import Callable, Iterator

import pytest
from fastapi.testclient import TestClient

from voicevault.config import Config
from voicevault.models import Segment, Session, Speaker
from voicevault.web.app import create_app

BASE_URL = "http://127.0.0.1:8765"


@pytest.fixture
def app(cfg: Config):
    return create_app(cfg)


@pytest.fixture
def client(app) -> Iterator[TestClient]:
    """Client that sends the X-VoiceVault header like the UI's JS does."""
    with TestClient(app, base_url=BASE_URL, headers={"X-VoiceVault": "1"}) as c:
        yield c


@pytest.fixture
def raw_client(app) -> Iterator[TestClient]:
    """Client without the CSRF header."""
    with TestClient(app, base_url=BASE_URL) as c:
        yield c


@pytest.fixture
def populated(repo, paths, make_session) -> Callable[..., Session]:
    """Session with two named/unnamed speakers, three segments and two summary versions."""

    def _build(seconds: float = 6.0, title: str | None = "定例ミーティング") -> Session:
        s = make_session(repo, paths, seconds=seconds, title=title)
        repo.upsert_speakers(
            s.id, [Speaker(label="SPEAKER_00", display_name="田中", total_ms=3000), Speaker(label="SPEAKER_01")]
        )
        repo.replace_segments(
            s.id,
            [
                Segment(start_ms=0, end_ms=2000, text="おはようございます", speaker="SPEAKER_00"),
                Segment(start_ms=2500, end_ms=4000, text="<b>こんにちは</b>", speaker="SPEAKER_01"),
                Segment(start_ms=65_000, end_ms=66_000, text="一分後", speaker=None),
            ],
        )
        repo.add_summary(s.id, template="general", model="fake", markdown="# 旧要約\n\nold")
        repo.add_summary(
            s.id, template="general", model="fake", markdown="# 新要約\n\n- 項目A\n\n<script>alert(1)</script>"
        )
        return s

    return _build
