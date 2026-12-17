from __future__ import annotations

import stat
from datetime import datetime, timedelta

import numpy as np
import pytest
import soundfile as sf

from voicevault.ingest.cut import cut_session, parse_time_spec
from voicevault.models import InputType, Session, SessionStatus


def fake_session(started="2026-11-23T23:30:00+09:00", duration_ms=3_600_000) -> Session:
    return Session(
        id="20261123-233000-abcd", title=None, started_at=started, ended_at=None, duration_ms=duration_ms,
        input_type=InputType.import_, input_device=None, template="general", status=SessionStatus.imported,
        diarization_enabled=True,
        num_speakers=None, min_speakers=None, max_speakers=None,
    )  # fmt: skip


@pytest.fixture
def tz(monkeypatch):
    """Make wall-clock parsing deterministic: +09:00 local time."""
    import time

    monkeypatch.setenv("TZ", "Asia/Tokyo")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


@pytest.mark.parametrize(
    "spec,ms",
    [
        ("00:00", 0),
        ("0:30", 30_000),
        ("12:34", 754_000),
        ("75:00", 4_500_000),
        ("1:02:03", 3_723_000),
        ("0:00:01.500", 1_500),
        ("00:59:59.999", 3_599_999),
        ("90", 90_000),
        ("90.25", 90_250),
        (" 05:00 ", 300_000),
    ],
)
def test_elapsed_formats(spec, ms):
    assert parse_time_spec(spec, fake_session(duration_ms=10_000_000)) == ms


def test_wall_clock_formats(tz):
    s = fake_session("2026-11-23T23:30:00+09:00")
    assert parse_time_spec("@23:30", s) == 0
    assert parse_time_spec("@23:45", s) == 15 * 60_000
    assert parse_time_spec("@23:45:30", s) == 15 * 60_000 + 30_000
    assert parse_time_spec("@00:10", s) == 40 * 60_000  # rolled over midnight
    assert parse_time_spec("@0:10", s) == 40 * 60_000


def test_wall_clock_just_before_start_is_rejected_not_rolled(tz):
    with pytest.raises(ValueError):
        parse_time_spec("@23:00", fake_session("2026-11-23T23:30:00+09:00", duration_ms=600_000))


def test_iso_datetimes(tz):
    s = fake_session("2026-11-23T23:30:00+09:00")
    assert parse_time_spec("2026-11-23T23:40:00", s) == 600_000
    assert parse_time_spec("2026-11-23 23:40:05", s) == 605_000
    assert parse_time_spec("2026-11-24T00:00:00+09:00", s) == 1_800_000
    assert parse_time_spec("2026-11-23T14:40:00+00:00", s) == 600_000  # explicit UTC offset


@pytest.mark.parametrize(
    "spec", ["", "abc", "1:2:3:4", "12:75", "1:61:00", "@25:00", "@12:61", "2026-13-01T00:00:00", "-5:00", "5:00:"]
)
def test_bad_specs(spec):
    with pytest.raises(ValueError):
        parse_time_spec(spec, fake_session())


def test_range_validation():
    s = fake_session(duration_ms=60_000)
    assert parse_time_spec("1:00", s) == 60_000  # end of the session is allowed
    with pytest.raises(ValueError, match="超えて"):
        parse_time_spec("1:01", s)
    with pytest.raises(ValueError, match="開始より前"):
        parse_time_spec("2026-11-23T23:29:00+09:00", s)


# --- cut_session ----------------------------------------------------------------------------------


def read(paths, repo, sid):
    (src,) = repo.list_source_files(sid)
    data, sr = sf.read(str(paths.abs(src.path)), dtype="float32")
    return src, data, sr


def test_cut_across_two_files(cfg, repo, paths, build_session):
    parent = build_session([(0, 10.0, "tone"), (10_000, 10.0, "silence")], title="定例会議")
    sid = cut_session(cfg, repo, paths, parent.id, 8_000, 13_000)
    child = repo.get_session(sid)
    assert child.input_type == InputType.cut and child.parent_session_id == parent.id
    assert (child.cut_from_ms, child.cut_to_ms) == (8_000, 13_000)
    assert child.title == "定例会議（切り出し 00:00:08–00:00:13）"
    assert child.duration_ms == 5_000
    started, ended = datetime.fromisoformat(child.started_at), datetime.fromisoformat(child.ended_at)
    assert started == datetime.fromisoformat(parent.started_at) + timedelta(seconds=8)
    assert ended - started == timedelta(seconds=5)
    src, data, sr = read(paths, repo, sid)
    assert src.path.endswith("source_0000.flac") and sr == 48000
    assert abs(len(data) / sr * 1000 - 5000) <= 20
    assert len(data) == 5 * 48000  # sample exact
    assert np.abs(data[: 2 * sr - 480]).max() > 0.1  # 2 s of tone from file 1
    assert np.abs(data[2 * sr + 480 :]).max() == 0.0  # then silence from file 2 (a different file)
    assert stat.S_IMODE(paths.abs(src.path).stat().st_mode) == 0o444
    assert sf.info(str(paths.abs(src.path))).subtype == "PCM_24"
    assert src.sample_rate == 48000 and src.duration_ms == 5000
    assert repo.list_jobs(sid)  # enqueued
    assert repo.get_session(parent.id).title == "定例会議"  # parent untouched


def test_cut_boundary_is_continuous_tone(cfg, repo, paths, build_session):
    parent = build_session([(0, 4.0, "tone"), (4_000, 4.0, "tone")])
    sid = cut_session(cfg, repo, paths, parent.id, 3_500, 4_500)
    _, data, sr = read(paths, repo, sid)
    assert len(data) == sr
    assert np.abs(data).min() >= 0.0 and np.abs(data[sr // 2 - 50 : sr // 2 + 50]).max() > 0.1  # no hole at the seam


def test_cut_fills_gap_between_files_with_silence(cfg, repo, paths, build_session):
    parent = build_session([(0, 5.0, "tone"), (7_000, 5.0, "tone")])
    sid = cut_session(cfg, repo, paths, parent.id, 4_000, 9_000, title="gap")
    child = repo.get_session(sid)
    assert child.title == "gap"
    _, data, sr = read(paths, repo, sid)
    assert len(data) == 5 * sr
    assert np.abs(data[: sr - 480]).max() > 0.1  # 4-5 s: tone
    assert np.abs(data[sr + 480 : 3 * sr - 480]).max() == 0.0  # 5-7 s: the gap
    assert np.abs(data[3 * sr + 480 :]).max() > 0.1  # 7-9 s: tone of file 2


def test_cut_inside_one_file_and_tail_beyond_audio(cfg, repo, paths, build_session):
    parent = build_session([(0, 6.0, "tone")])
    sid = cut_session(cfg, repo, paths, parent.id, 1_250, 2_750)
    _, data, sr = read(paths, repo, sid)
    assert len(data) == round(1.5 * sr)
    sid2 = cut_session(cfg, repo, paths, parent.id, 5_000, 6_000)  # up to the very end
    assert len(read(paths, repo, sid2)[1]) == sr


def test_cut_of_a_cut_and_gap_mapping(cfg, repo, paths, build_session):
    parent = build_session([(0, 5.0, "tone"), (7_000, 5.0, "tone")])
    repo.update_session(parent.id, gaps=[{"start_ms": 5_000, "end_ms": 7_000}])
    sid = cut_session(cfg, repo, paths, parent.id, 4_000, 9_000)
    assert repo.get_session(sid).gaps == [{"start_ms": 1_000, "end_ms": 3_000}]
    grandchild = cut_session(cfg, repo, paths, sid, 500, 1_500)
    assert repo.get_session(grandchild).parent_session_id == sid


def test_cut_resamples_other_sources_to_first_rate(cfg, repo, paths, build_session):
    parent = build_session([(0, 3.0, "tone")], sr=44100)
    sid = cut_session(cfg, repo, paths, parent.id, 0, 2_000)
    src, data, sr = read(paths, repo, sid)
    assert sr == 44100 and len(data) == 88200 and src.sample_rate == 44100


def test_cut_validation_errors(cfg, repo, paths, build_session):
    parent = build_session([(0, 5.0, "tone")])
    with pytest.raises(ValueError):
        cut_session(cfg, repo, paths, parent.id, 3_000, 3_000)
    with pytest.raises(ValueError):
        cut_session(cfg, repo, paths, parent.id, 4_000, 6_000)
    with pytest.raises(ValueError):
        cut_session(cfg, repo, paths, parent.id, -1, 1_000)
    with pytest.raises(LookupError):
        cut_session(cfg, repo, paths, "20200101-000000-aaaa", 0, 1_000)
    assert len(repo.list_sessions()) == 1
    assert not any(".part" in p.name for p in paths.sessions.rglob("*"))


def test_cut_auto_process_off(cfg, repo, paths, build_session):
    cfg.input.import_.auto_process = False
    parent = build_session([(0, 3.0, "tone")])
    sid = cut_session(cfg, repo, paths, parent.id, 0, 1_000)
    assert repo.list_jobs(sid) == []


def test_default_title_uses_id_when_parent_untitled(cfg, repo, paths, build_session):
    parent = build_session([(0, 5.0, "tone")])
    sid = cut_session(cfg, repo, paths, parent.id, 1_000, 3_000)
    assert repo.get_session(sid).title == f"{parent.id}（切り出し 00:00:01–00:00:03）"
