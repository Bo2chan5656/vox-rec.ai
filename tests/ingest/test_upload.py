from __future__ import annotations

import os
import stat
import subprocess
from datetime import datetime

import pytest

from voicevault.audio import ffmpeg_bin, probe, sha256_file
from voicevault.ingest.upload import import_files
from voicevault.models import InputType


def encode(src, dest, *extra):
    subprocess.run([ffmpeg_bin(), "-v", "error", "-y", "-i", str(src), *extra, str(dest)], check=True)
    return dest


@pytest.fixture
def m4a(tmp_path, make_wav):
    return encode(make_wav(tmp_path / "in.wav", 2.0), tmp_path / "Voice Memo.m4a")


def test_import_m4a_keeps_extension_and_creates_upload_session(cfg, repo, paths, m4a):
    ids = import_files(cfg, repo, paths, [m4a], title="朝会")
    assert len(ids) == 1
    s = repo.get_session(ids[0])
    assert s.input_type == InputType.upload and s.title == "朝会"
    assert s.input_device is None and s.template == cfg.summary.default_template
    assert abs(s.duration_ms - 2000) < 100
    (src,) = repo.list_source_files(s.id)
    stored = paths.abs(src.path)
    assert stored.suffix == ".m4a" and stored.name == "source_0000.m4a"
    assert stat.S_IMODE(stored.stat().st_mode) == 0o444
    assert sha256_file(stored) == src.sha256 == sha256_file(m4a)
    assert src.original_path == str(m4a) and src.sample_rate and src.channels
    assert m4a.exists()  # copied, not moved
    assert repo.list_jobs(s.id)  # enqueued


@pytest.mark.parametrize(
    "ext,extra",
    [("mp3", []), ("flac", []), ("ogg", ["-c:a", "libopus"]), ("opus", []), ("aac", []), ("webm", ["-c:a", "libopus"])],
)
def test_other_formats(cfg, repo, paths, tmp_path, make_wav, ext, extra):
    try:
        f = encode(make_wav(tmp_path / "in.wav", 1.0), tmp_path / f"clip.{ext}", *extra)
    except subprocess.CalledProcessError:
        pytest.skip(f"ffmpeg cannot encode {ext} here")
    ids = import_files(cfg, repo, paths, [f])
    assert len(ids) == 1
    assert paths.abs(repo.list_source_files(ids[0])[0].path).suffix == f".{ext}"


def test_duplicates_are_skipped_and_not_returned(cfg, repo, paths, tmp_path, m4a):
    twin = tmp_path / "copy of memo.m4a"
    twin.write_bytes(m4a.read_bytes())
    assert len(import_files(cfg, repo, paths, [m4a, twin])) == 1  # duplicate within the batch
    assert import_files(cfg, repo, paths, [m4a]) == []  # already imported
    assert len(repo.list_sessions()) == 1


def test_one_session_per_file(cfg, repo, paths, tmp_path, make_wav):
    a = make_wav(tmp_path / "a.wav", 1.0)
    b = make_wav(tmp_path / "b.wav", 1.5)
    ids = import_files(cfg, repo, paths, [a, b])
    assert len(ids) == 2 and len(set(ids)) == 2


def test_move_deletes_original_after_verified_copy(cfg, repo, paths, tmp_path, make_wav):
    f = make_wav(tmp_path / "mv.wav", 1.0)
    (sid,) = import_files(cfg, repo, paths, [f], move=True)
    assert not f.exists()
    assert paths.abs(repo.list_source_files(sid)[0].path).exists()


def test_unreadable_file_raises_without_errors_list(cfg, repo, paths, tmp_path, make_wav):
    good = make_wav(tmp_path / "ok.wav", 1.0)
    bad = tmp_path / "notes.txt"
    bad.write_text("not audio")
    with pytest.raises(ValueError, match="notes.txt"):
        import_files(cfg, repo, paths, [good, bad])
    assert repo.list_sessions() == []  # nothing imported before validation


def test_unreadable_file_collected_in_errors(cfg, repo, paths, tmp_path, make_wav):
    good = make_wav(tmp_path / "ok.wav", 1.0)
    bad = tmp_path / "notes.txt"
    bad.write_text("not audio")
    errors: list[str] = []
    ids = import_files(cfg, repo, paths, [good, bad, tmp_path / "missing.wav"], errors=errors)
    assert len(ids) == 1 and len(errors) == 2


def test_start_time_chain(cfg, repo, paths, tmp_path, make_wav, make_bwf):
    named = make_wav(tmp_path / "Meeting 20261101_093000.wav", 1.0)
    (a,) = import_files(cfg, repo, paths, [named])
    assert datetime.fromisoformat(repo.get_session(a).started_at).replace(tzinfo=None) == datetime(
        2026, 11, 1, 9, 30, 0
    )
    bwf = make_bwf(tmp_path / "REC.wav", 1.0, date="2026-10-05", time="07:08:09")
    (b,) = import_files(cfg, repo, paths, [bwf])  # bext beats everything
    assert datetime.fromisoformat(repo.get_session(b).started_at).replace(tzinfo=None) == datetime(2026, 10, 5, 7, 8, 9)
    plain = make_wav(tmp_path / "plain.wav", 4.0)
    mtime = datetime(2026, 9, 1, 12, 0, 10).timestamp()
    os.utime(plain, (mtime, mtime))
    (c,) = import_files(cfg, repo, paths, [plain])  # mtime is the END of the recording
    assert datetime.fromisoformat(repo.get_session(c).started_at).replace(tzinfo=None) == datetime(2026, 9, 1, 12, 0, 6)
    assert probe(paths.abs(repo.list_source_files(c)[0].path)).duration_ms == pytest.approx(4000, abs=5)


def test_auto_process_off(cfg, repo, paths, tmp_path, make_wav):
    cfg.input.import_.auto_process = False
    (sid,) = import_files(cfg, repo, paths, [make_wav(tmp_path / "x.wav", 1.0)])
    assert repo.list_jobs(sid) == []


def test_template_and_locations_are_stored_and_jobs_enqueued(cfg, repo, paths, m4a):
    locs = {"transcribe": "colab", "diarize": "colab", "summarize": "colab"}
    (sid,) = import_files(cfg, repo, paths, [m4a], template="meeting", locations=locs)
    s = repo.get_session(sid)
    assert s.template == "meeting" and s.locations == locs
    assert repo.list_jobs(sid)


def test_defaults_without_template_and_locations(cfg, repo, paths, m4a):
    (sid,) = import_files(cfg, repo, paths, [m4a], template=None, locations={})
    s = repo.get_session(sid)
    assert s.template == cfg.summary.default_template and s.locations == {}


def test_locations_are_stored_when_auto_process_is_off(cfg, repo, paths, m4a):
    cfg.input.import_.auto_process = False
    (sid,) = import_files(cfg, repo, paths, [m4a], locations={"summarize": "colab"})
    assert repo.get_session(sid).locations == {"summarize": "colab"}
    assert repo.list_jobs(sid) == []
