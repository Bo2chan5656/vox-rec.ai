"""Fixtures for the end-to-end tests: the real pipeline with the fake ASR / diarization / LLM engines."""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

import pytest

from voicevault.config import Config
from voicevault.db import Repository
from voicevault.ingest.upload import import_files
from voicevault.jobs import runner
from voicevault.models import JobState, SessionStatus
from voicevault.paths import Paths

SECONDS = 20.0


@pytest.fixture
def speech_wav(tmp_path: Path, make_wav) -> Path:
    """20 s of speech-like audio (bursts and pauses), 48 kHz / 24 bit, stereo with identical channels (like the RX)."""
    return make_wav(tmp_path / "inbox" / "meeting.wav", SECONDS, kind="speechlike", channels=2)


@pytest.fixture
def speech_m4a(tmp_path: Path, speech_wav: Path) -> Path:
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is not installed")
    out = tmp_path / "inbox" / "voice-memo.m4a"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(speech_wav), "-ac", "1", "-c:a", "aac", str(out)],
        check=True,
    )
    return out


@pytest.fixture
def process_all(cfg: Config) -> Callable[[], runner.RunReport]:
    """Run every pending job now (run conditions ignored), as ``run-once --force --no-ingest`` would."""

    def _run() -> runner.RunReport:
        report = runner.run_pending(cfg, ignore_conditions=True)
        assert report.skipped_reason is None, report
        return report

    return _run


@pytest.fixture
def processed(cfg: Config, repo: Repository, paths: Paths, speech_wav: Path, process_all) -> str:
    """A session imported from ``speech_wav`` and processed to ``done``; returns its ID."""
    (sid,) = import_files(cfg, repo, paths, [speech_wav])
    report = process_all()
    assert report.processed == [sid] and report.failed == []
    session = repo.get_session(sid)
    assert session is not None and session.status is SessionStatus.done
    assert all(j.state in (JobState.done, JobState.skipped) for j in repo.list_jobs(sid))
    return sid
