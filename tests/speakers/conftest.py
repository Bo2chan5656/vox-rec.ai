"""Fixtures for the speakers tests (owner: D1)."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path

import pytest

from voicevault.db import Repository
from voicevault.jobs.queue import enqueue_session
from voicevault.models import Session
from voicevault.paths import Paths
from voicevault.pipeline.context import StepContext

# speechlike 10 s layout (tests/conftest.py): bursts at 500-2000, 3000-4500, 5500-7000, 8000-9500 ms
# -> fake diarization: SPEAKER_00, SPEAKER_01, SPEAKER_00, SPEAKER_01
SECONDS = 10.0


def _w(s: int, e: int, text: str, p: float = 0.9) -> dict:
    return {"start_ms": s, "end_ms": e, "text": text, "p": p}


ASR_DOC = {
    "engine": "fake",
    "model": "fake",
    "language": "ja",
    "segments": [
        {
            "start_ms": 600,
            "end_ms": 1900,
            "text": "こんにちは今日は",
            "confidence": 0.9,
            "words": [_w(600, 1200, "こんにちは"), _w(1200, 1900, "今日は")],
        },
        {
            # spans SPEAKER_01 (3000-4500) and SPEAKER_00 (5500-7000) -> split in two
            "start_ms": 3100,
            "end_ms": 6900,
            "text": "はいそうですね では次の議題です",
            "confidence": 0.8,
            "words": [
                _w(3100, 3600, "はい", 0.8),
                _w(3600, 4400, "そうですね", 0.6),
                _w(5600, 6000, " では", 1.0),
                _w(6000, 6400, "次の", 1.0),
                _w(6400, 6900, "議題です", 1.0),
            ],
        },
        {"start_ms": 8100, "end_ms": 9400, "text": "了解です", "confidence": 0.7, "words": []},
    ],
}


@pytest.fixture
def transcribed(repo: Repository, paths: Paths, make_session, make_wav) -> Callable[..., Session]:
    """A session whose preprocess/transcribe are done: work/audio16k.wav + work/asr.json, all jobs done."""

    def _make(*, diarization_enabled: bool = True, asr: dict | None = None) -> Session:
        session = make_session(repo, paths, seconds=SECONDS, diarization_enabled=diarization_enabled)
        work = paths.work_dir(session.id)
        make_wav(work / "audio16k.wav", SECONDS, sr=16000, kind="speechlike", subtype="PCM_16")
        (work / "asr.json").write_text(json.dumps(asr or ASR_DOC, ensure_ascii=False), encoding="utf-8")
        enqueue_session(repo, session.id)
        repo.conn.execute("UPDATE jobs SET state = 'done' WHERE session_id = ?", (session.id,))
        return repo.get_session(session.id)

    return _make


@pytest.fixture
def make_ctx(repo: Repository, paths: Paths, cfg) -> Callable[..., StepContext]:
    def _ctx(session_id: str, *, progress: list | None = None) -> StepContext:
        return StepContext(
            session=repo.get_session(session_id),
            repo=repo,
            paths=paths,
            config=cfg,
            log=logging.getLogger("voicevault.test.speakers"),
            progress=(progress.append if progress is not None else (lambda _v: None)),
        )

    return _ctx


def work(paths: Paths, sid: str) -> Path:
    return paths.work_dir(sid)
