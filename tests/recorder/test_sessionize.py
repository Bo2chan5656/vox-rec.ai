"""finalize_recording / recover_orphans against a real repository (design §7, §9)."""

from __future__ import annotations

import fcntl
import json
import os
import shutil
import stat
import threading

import numpy as np
import pytest
import soundfile as sf

from voicevault.audio import sha256_file
from voicevault.ids import parse_iso
from voicevault.models import InputType, JobState, Step
from voicevault.recorder import sessionize
from voicevault.recorder.sessionize import finalize_recording, recover_orphans
from voicevault.recorder.writer import RecordingWriter
from voicevault.system import which

SR = 8000


def tone(seconds: float) -> np.ndarray:
    t = np.arange(round(seconds * SR)) / SR
    a = (0.25 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    return np.repeat(a[:, None], 2, axis=1)


def make_recording(
    paths,
    *,
    mode: str = "manual",
    rid: str = "20261127-100000-aaaa",
    segments: tuple = (1.5, 4.0, 1.0),  # audio, gap, audio, gap, ...
    chunk_seconds: float = 1.0,
    close: bool = True,
    pid: int | None = None,
) -> RecordingWriter:
    w = RecordingWriter(
        paths.recording_dir(rid),
        recording_id=rid,
        mode=mode,
        device="Wireless Mic Rx",
        trigger="digital_zero",
        started_at="2026-11-27T10:00:00+09:00",
        sample_rate=SR,
        device_channels=2,
        chunk_seconds=chunk_seconds,
        pid=pid,
    )
    for i, seconds in enumerate(segments):
        if i % 2 == 0:
            w.write(tone(seconds))
        else:
            w.suspend()
            w.resume(seconds)
    if close:
        w.close("stopped", "stop")
    return w


@pytest.fixture
def notes(monkeypatch):
    got: list[str] = []
    event = threading.Event()

    def fake_notify(title, message, subtitle=None):
        got.append(message)
        event.set()
        return True

    monkeypatch.setattr("voicevault.notify.notify", fake_notify)
    got_event = event
    return got, got_event


def test_finalize_manual_recording(cfg, paths, repo, notes):
    cfg.diarization.enabled = False
    cfg.summary.default_template = "meeting"
    w = make_recording(paths)
    sid = finalize_recording(cfg, repo, paths, w.dir)
    assert sid is not None and sid.startswith("20261127-100000-")
    s = repo.get_session(sid)
    assert s.input_type is InputType.live_manual
    assert s.input_device == "Wireless Mic Rx"
    assert parse_iso(s.started_at) == parse_iso("2026-11-27T10:00:00+09:00")
    assert s.duration_ms == 6500  # 1.5 s audio + 4 s gap + 1 s audio
    assert s.gaps == [{"start_ms": 1500, "end_ms": 5500}]
    assert s.template == "meeting" and s.diarization_enabled is False
    assert s.meta["recording_id"] == w.recording_id and s.meta["recovered"] is False
    assert parse_iso(s.ended_at) == parse_iso("2026-11-27T10:00:06+09:00")  # second precision

    files = repo.list_source_files(sid)
    assert [(f.seq, f.offset_ms, f.duration_ms) for f in files] == [(0, 0, 1000), (1, 1000, 500), (2, 5500, 1000)]
    for f in files:
        p = paths.abs(f.path)
        assert p.parent == paths.source_dir(sid)
        assert f.sha256 == sha256_file(p)
        assert stat.S_IMODE(p.stat().st_mode) == 0o444
        assert (f.sample_rate, f.channels, f.sample_format) == (SR, 1, "s24")
        assert sf.info(str(p)).channels == 1

    jobs = {j.step: j.state for j in repo.list_jobs(sid)}
    assert len(jobs) == 6 and jobs[Step.preprocess] is JobState.pending
    assert jobs[Step.diarize] is JobState.skipped
    assert not w.dir.exists()
    assert notes[1].wait(5)
    assert "録音を終了しました" in notes[0][0]


def test_auto_recording_shorter_than_min_is_discarded(cfg, paths, repo, notes):
    cfg.input.auto_record.min_session_seconds = 30
    w = make_recording(paths, mode="auto", segments=(3.0,))
    assert finalize_recording(cfg, repo, paths, w.dir) is None
    assert not w.dir.exists()
    assert repo.list_sessions() == []
    assert notes[1].wait(5) and "破棄" in notes[0][0]


def test_auto_recording_counts_audio_not_gaps(cfg, paths, repo):
    cfg.input.auto_record.min_session_seconds = 3
    w = make_recording(paths, mode="auto", segments=(1.0, 100.0, 1.0))  # long timeline, 2 s of audio
    assert finalize_recording(cfg, repo, paths, w.dir) is None
    w = make_recording(paths, mode="auto", rid="20261127-100000-bbbb", segments=(2.0, 1.0, 1.5))
    sid = finalize_recording(cfg, repo, paths, w.dir)
    assert repo.get_session(sid).input_type is InputType.live_auto


def test_manual_recording_is_never_discarded_but_empty_is_dropped(cfg, paths, repo):
    cfg.input.auto_record.min_session_seconds = 30
    w = make_recording(paths, segments=(0.5,))
    assert finalize_recording(cfg, repo, paths, w.dir) is not None
    empty = make_recording(paths, rid="20261127-100000-cccc", segments=())
    assert finalize_recording(cfg, repo, paths, empty.dir) is None
    assert not empty.dir.exists()


def test_manifest_state_discarded(cfg, paths, repo):
    w = make_recording(paths, mode="auto", segments=(60.0,), chunk_seconds=600, close=False)
    w.close("discarded", "stop")
    assert finalize_recording(cfg, repo, paths, w.dir) is None
    assert repo.list_sessions() == []


def test_missing_manifest_raises(cfg, paths, repo):
    d = paths.recording_dir("20261127-100000-dddd")
    d.mkdir(parents=True)
    with pytest.raises(FileNotFoundError):
        finalize_recording(cfg, repo, paths, d)


def test_db_failure_moves_chunks_back(cfg, paths, repo, monkeypatch):
    w = make_recording(paths)

    def boom(*a, **k):
        raise RuntimeError("db down")

    with monkeypatch.context() as m:  # not monkeypatch.undo(): that would also drop cfg's env (NO_SPAWN, data dir)
        m.setattr(repo, "add_source_file", boom)
        with pytest.raises(RuntimeError):
            finalize_recording(cfg, repo, paths, w.dir)
    assert sorted(p.name for p in w.dir.glob("chunk_*")) == ["chunk_0000.flac", "chunk_0001.flac", "chunk_0002.flac"]
    assert repo.list_sessions() == []
    planned = json.loads(w.manifest_path.read_text())["session_id"]
    assert finalize_recording(cfg, repo, paths, w.dir) == planned  # the retry keeps the planned session ID
    assert len(repo.list_source_files(planned)) == 3


def test_resume_after_crash_between_move_and_commit(cfg, paths, repo):
    w = make_recording(paths)
    m = json.loads(w.manifest_path.read_text())
    sid = "20261127-100000-eeee"
    m["session_id"] = sid
    w.manifest_path.write_text(json.dumps(m))
    src = paths.source_dir(sid)
    src.mkdir(parents=True)
    shutil.move(str(w.dir / "chunk_0000.flac"), src / "chunk_0000.flac")  # moved before the crash
    assert finalize_recording(cfg, repo, paths, w.dir) == sid
    assert len(repo.list_source_files(sid)) == 3


def test_already_sessionized_recording_is_cleaned_up(cfg, paths, repo):
    w = make_recording(paths)
    copy = paths.recordings / "copy"
    shutil.copytree(w.dir, copy)
    sid = finalize_recording(cfg, repo, paths, w.dir)
    assert finalize_recording(cfg, repo, paths, copy) == sid  # same recording_id
    assert not copy.exists()
    assert len(repo.list_sessions()) == 1


# --- recover_orphans --------------------------------------------------------------------------------


def _crash_copy(w: RecordingWriter) -> None:
    """Simulate a crash: keep the open chunk exactly as it is on disk while still open."""
    part = next(w.dir.glob("*.part"))
    w._sf.flush()
    snapshot = part.read_bytes()
    w.abort()
    part.write_bytes(snapshot)


@pytest.mark.skipif(which("ffmpeg") is None, reason="ffmpeg not installed")
def test_recover_orphan_salvages_part_file(cfg, paths, repo):
    w = make_recording(paths, segments=(2.6,), chunk_seconds=1.0, close=False, pid=999_999)
    _crash_copy(w)
    assert sorted(p.name for p in w.dir.glob("chunk_*")) == [
        "chunk_0000.flac",
        "chunk_0001.flac",
        "chunk_0002.flac.part",
    ]
    sids = recover_orphans(cfg, repo, paths)
    assert len(sids) == 1
    files = repo.list_source_files(sids[0])
    assert [f.offset_ms for f in files] == [0, 1000, 2000]
    assert 0 < files[2].duration_ms <= 600
    assert repo.get_session(sids[0]).meta["recovered"] is True
    assert not w.dir.exists()


def test_recover_orphan_drops_unreadable_part(cfg, paths, repo):
    w = make_recording(paths, segments=(2.5,), close=False, pid=999_999)
    w.abort()
    next(w.dir.glob("*.part")).write_bytes(os.urandom(3000))
    sids = recover_orphans(cfg, repo, paths)
    assert len(sids) == 1
    assert [f.duration_ms for f in repo.list_source_files(sids[0])] == [1000, 1000]


def test_recover_skips_live_recording(cfg, paths, repo):
    w = make_recording(paths, segments=(1.5,), close=False, pid=os.getpid())
    fd = os.open(paths.recorder_lock, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        os.write(fd, f"{os.getpid()}\n".encode())
        assert recover_orphans(cfg, repo, paths) == []
        assert w.dir.exists()
        # a different (dead) owner while another service holds the lock is an orphan
        m = json.loads(w.manifest_path.read_text())
        m["pid"] = 999_999
        w.manifest_path.write_text(json.dumps(m))
        w.abort()
        assert len(recover_orphans(cfg, repo, paths)) == 1
    finally:
        os.close(fd)


def test_recover_when_lock_is_free_even_if_pid_matches(cfg, paths, repo):
    w = make_recording(paths, segments=(1.5,), pid=os.getpid())
    w.manifest_path.write_text(w.manifest_path.read_text().replace('"stopped"', '"recording"'))
    assert len(recover_orphans(cfg, repo, paths)) == 1


def test_recover_removes_empty_dir_without_manifest(cfg, paths, repo):
    d = paths.recording_dir("20261127-100000-ffff")
    d.mkdir(parents=True)
    keep = paths.recording_dir("20261127-100000-9999")
    keep.mkdir(parents=True)
    (keep / "chunk_0000.flac.part").write_bytes(b"x")
    assert recover_orphans(cfg, repo, paths) == []
    assert not d.exists() and keep.exists()


def test_recover_without_recordings_dir(cfg, paths, repo):
    shutil.rmtree(paths.recordings)
    assert recover_orphans(cfg, repo, paths) == []


def test_format_duration():
    assert sessionize.format_duration(5) == "5秒"
    assert sessionize.format_duration(65) == "1分5秒"
    assert sessionize.format_duration(3725) == "1時間2分5秒"
