"""Join mode of the file import: several files (e.g. a DJI recording split every 30 min) -> one session."""

from __future__ import annotations

import os
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from voicevault.audio import AudioInfo
from voicevault.ingest.merge import JoinError, Prepared, join_order, natural_key
from voicevault.ingest.upload import import_files

A = "TX01_MIC001_20261126_130000_orig.wav"
B = "TX01_MIC002_20261126_130002_orig.wav"


def _sources(repo, sid):
    return repo.list_source_files(sid)


def _stored_files(paths) -> list[Path]:
    return list(paths.data_dir.rglob("source_*"))


def test_contiguous_files_become_one_session_in_time_order(cfg, repo, paths, tmp_path, make_wav):
    a = make_wav(tmp_path / A, 2.0)
    b = make_wav(tmp_path / B, 2.5)
    notices: list[str] = []
    (sid,) = import_files(cfg, repo, paths, [b, a], join=True, notices=notices, title="長い会議")
    s = repo.get_session(sid)
    assert s.title == "長い会議" and abs(s.duration_ms - 4500) < 100
    assert s.gaps == []
    srcs = _sources(repo, sid)
    assert [Path(x.original_path).name for x in srcs] == [A, B]
    assert [x.seq for x in srcs] == [0, 1]
    assert srcs[0].offset_ms == 0 and abs(srcs[1].offset_ms - 2000) < 5
    assert s.meta["joined"] == 2 and s.meta["join_order"] == "time"
    assert s.meta["original_names"] == [A, B] and s.meta["original_name"] == A
    assert s.meta["start_source"] == "filename"
    assert datetime.fromisoformat(s.started_at).replace(tzinfo=None) == datetime(2026, 11, 26, 13, 0, 0)
    assert notices == []
    assert a.exists() and b.exists()  # copied, not moved
    assert repo.list_jobs(sid)


def test_overlapping_files_raise_and_import_nothing(cfg, repo, paths, tmp_path, make_wav):
    a = make_wav(tmp_path / A, 10.0)  # 13:00:00-13:00:10, B starts 8 s before its end
    b = make_wav(tmp_path / B, 3.0)
    with pytest.raises(JoinError, match="重なっています") as exc:
        import_files(cfg, repo, paths, [a, b], join=True, errors=[])
    assert A in str(exc.value) and B in str(exc.value)
    assert isinstance(exc.value, ValueError)
    assert repo.list_sessions() == [] and _stored_files(paths) == []


def test_small_overlap_is_tolerated(cfg, repo, paths, tmp_path, make_wav):
    a = make_wav(tmp_path / A, 3.0)  # ends 1 s after B starts (< 5 s tolerance)
    b = make_wav(tmp_path / B, 2.0)
    (sid,) = import_files(cfg, repo, paths, [a, b], join=True)
    srcs = _sources(repo, sid)
    assert srcs[1].offset_ms >= srcs[0].duration_ms  # layout pushes it behind the first file


def test_gap_over_three_hours_raises(cfg, repo, paths, tmp_path, make_wav):
    a = make_wav(tmp_path / "REC_20261126_130000.wav", 1.0)
    b = make_wav(tmp_path / "REC_20261126_170000.wav", 1.5)
    with pytest.raises(JoinError, match="約3時間59分空いています"):
        import_files(cfg, repo, paths, [a, b], join=True)
    assert repo.list_sessions() == []


def test_real_small_gap_is_kept_as_silence(cfg, repo, paths, tmp_path, make_wav):
    a = make_wav(tmp_path / "REC_20261126_130000.wav", 2.0)
    b = make_wav(tmp_path / "REC_20261126_130012.wav", 1.5)
    (sid,) = import_files(cfg, repo, paths, [a, b], join=True)
    s = repo.get_session(sid)
    srcs = _sources(repo, sid)
    assert abs(srcs[1].offset_ms - 12000) < 5
    assert len(s.gaps) == 1 and abs(s.gaps[0]["start_ms"] - 2000) < 5 and abs(s.gaps[0]["end_ms"] - 12000) < 5
    assert abs(s.duration_ms - 13500) < 100


def test_files_without_time_are_joined_in_natural_name_order(cfg, repo, paths, tmp_path, make_wav):
    p10 = make_wav(tmp_path / "part10.wav", 1.0)
    p2 = make_wav(tmp_path / "Part2.wav", 1.5)
    # mtimes say part10 came first; the name order must win
    t = datetime(2026, 11, 1, 12, 0, 0).timestamp()
    os.utime(p10, (t, t))
    os.utime(p2, (t + 3600, t + 3600))
    notices: list[str] = []
    (sid,) = import_files(cfg, repo, paths, [p10, p2], join=True, notices=notices)
    s = repo.get_session(sid)
    srcs = _sources(repo, sid)
    assert [Path(x.original_path).name for x in srcs] == ["Part2.wav", "part10.wav"]
    assert srcs[0].offset_ms == 0 and abs(srcs[1].offset_ms - 1500) < 5
    assert s.gaps == [] and abs(s.duration_ms - 2500) < 100
    assert s.meta["join_order"] == "filename" and s.meta["start_source"] == "mtime"
    assert notices == ["録音時刻がわからないファイルがあるため、ファイル名の順につなげました。"]


def test_already_imported_part_is_included_with_notice(cfg, repo, paths, tmp_path, make_wav):
    a = make_wav(tmp_path / A, 2.0)
    b = make_wav(tmp_path / B, 2.5)
    (old,) = import_files(cfg, repo, paths, [a], title="前半だけ")
    notices: list[str] = []
    (sid,) = import_files(cfg, repo, paths, [a, b], join=True, notices=notices)
    assert sid != old and len(_sources(repo, sid)) == 2
    assert notices == [
        f"「{A}」は取り込み済みの録音「前半だけ」にも含まれています。"
        "新しい録音にまとめたので、古い録音が不要なら削除してください。"
    ]
    # the same set again -> nothing new (even though A is also in the single-file session)
    assert import_files(cfg, repo, paths, [b, a], join=True) == []
    assert len(repo.list_sessions()) == 2


def test_notice_uses_session_id_without_title(cfg, repo, paths, tmp_path, make_wav):
    a = make_wav(tmp_path / A, 2.0)
    b = make_wav(tmp_path / B, 2.5)
    (old,) = import_files(cfg, repo, paths, [a])
    notices: list[str] = []
    import_files(cfg, repo, paths, [a, b], join=True, notices=notices)
    assert len(notices) == 1 and f"「{old}」" in notices[0]


def test_duplicate_in_batch_is_used_once(cfg, repo, paths, tmp_path, make_wav):
    a = make_wav(tmp_path / A, 2.0)
    twin = tmp_path / "copy.wav"
    twin.write_bytes(a.read_bytes())
    b = make_wav(tmp_path / B, 2.5)
    notices: list[str] = []
    (sid,) = import_files(cfg, repo, paths, [a, twin, b], join=True, notices=notices)
    assert len(_sources(repo, sid)) == 2 and repo.get_session(sid).meta["joined"] == 2
    assert notices == ["「copy.wav」は同じ内容のファイルが重ねて選ばれていたため、1つだけ使いました。"]


def test_unreadable_file_aborts_join_even_with_errors_list(cfg, repo, paths, tmp_path, make_wav):
    a = make_wav(tmp_path / A, 2.0)
    bad = tmp_path / "notes.txt"
    bad.write_text("not audio")
    b = make_wav(tmp_path / B, 2.5)
    errors: list[str] = []
    with pytest.raises(ValueError) as exc:
        import_files(cfg, repo, paths, [a, bad, b], join=True, errors=errors)
    msg = str(exc.value)
    assert msg.startswith("notes.txt: ") and msg.endswith("まとめて取り込むため、ほかのファイルも取り込んでいません。")
    assert repo.list_sessions() == [] and _stored_files(paths) == []


def test_join_with_one_file_behaves_like_normal_import(cfg, repo, paths, tmp_path, make_wav):
    a = make_wav(tmp_path / A, 2.0)
    (sid,) = import_files(cfg, repo, paths, [a], join=True)
    assert "joined" not in repo.get_session(sid).meta
    assert import_files(cfg, repo, paths, [a], join=True) == []  # already imported -> skipped as usual


def test_join_of_identical_files_falls_back_to_normal_import(cfg, repo, paths, tmp_path, make_wav):
    a = make_wav(tmp_path / A, 2.0)
    twin = tmp_path / "copy.wav"
    twin.write_bytes(a.read_bytes())
    (sid,) = import_files(cfg, repo, paths, [a, twin], join=True)
    assert "joined" not in repo.get_session(sid).meta


def test_join_move_deletes_every_original(cfg, repo, paths, tmp_path, make_wav):
    a = make_wav(tmp_path / A, 2.0)
    b = make_wav(tmp_path / B, 2.5)
    (sid,) = import_files(cfg, repo, paths, [a, b], join=True, move=True)
    assert not a.exists() and not b.exists()
    assert all(paths.abs(x.path).exists() for x in _sources(repo, sid))


def test_non_join_still_one_session_per_file(cfg, repo, paths, tmp_path, make_wav):
    a = make_wav(tmp_path / A, 2.0)
    b = make_wav(tmp_path / B, 2.5)
    notices: list[str] = []
    assert len(import_files(cfg, repo, paths, [a, b], notices=notices)) == 2
    assert notices == []


# --- join_order (pure) ------------------------------------------------------------------------------


def _item(name: str, start: datetime, seconds: float, source: str = "filename") -> Prepared:
    info = AudioInfo(
        duration_ms=round(seconds * 1000),
        sample_rate=48000,
        channels=1,
        codec="pcm_s24le",
        sample_format="s24le",
        creation_time=None,
    )
    return Prepared(path=Path(name), sha256=name, start=start.astimezone(), info=info, start_source=source)


def test_join_order_by_time_and_bounds():
    t = datetime(2026, 12, 2, 15, 13, 18)
    first = _item("TX01_MIC013_20261202_151318_orig.wav", t, 1800.15)
    second = _item("TX01_MIC014_20261202_154318_orig.wav", t + timedelta(seconds=1800), 600)
    ordered, mode = join_order([second, first])
    assert mode == "time" and ordered == [first, second]
    # 5 s overlap is fine, more is not
    ok = replace(second, start=first.start + timedelta(seconds=1795.2))
    assert join_order([first, ok])[1] == "time"
    with pytest.raises(JoinError):
        join_order([first, replace(second, start=first.start + timedelta(seconds=1790))])
    # exactly 3 h apart is fine, more is not
    end = first.start + timedelta(milliseconds=first.info.duration_ms)
    assert join_order([first, replace(second, start=end + timedelta(hours=3))])[1] == "time"
    with pytest.raises(JoinError, match="約3時間1分"):
        join_order([first, replace(second, start=end + timedelta(hours=3, minutes=1, seconds=5))])


def test_join_order_by_name_when_a_time_is_guessed():
    t = datetime(2026, 12, 2, 15, 0, 0)
    a = _item("rec 10.m4a", t, 5, source="mtime")
    b = _item("REC 9.m4a", t + timedelta(hours=9), 3, source="filename")
    ordered, mode = join_order([a, b])
    assert mode == "filename"
    assert [p.path.name for p in ordered] == ["REC 9.m4a", "rec 10.m4a"]
    assert ordered[0].start == b.start and ordered[1].start == b.start + timedelta(seconds=3)
    assert b.start == t.astimezone() + timedelta(hours=9)  # inputs are not modified


def test_natural_key():
    names = ["part10.wav", "Part2.wav", "part1.wav", "part1b.wav"]
    assert sorted(names, key=natural_key) == ["part1.wav", "part1b.wav", "Part2.wav", "part10.wav"]
