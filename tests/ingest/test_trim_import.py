"""Importing part of a file and importing with a memo (design §22, §23)."""

from __future__ import annotations

import os
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from voicevault.audio import AudioInfo, ffmpeg_bin, probe, sha256_file
from voicevault.ingest import upload as upload_mod
from voicevault.ingest.cut import cut_session, parse_elapsed
from voicevault.ingest.merge import JoinError
from voicevault.ingest.trim import TO_END_MS, Trim, TrimError
from voicevault.ingest.upload import import_files
from voicevault.summarize.memo import MAX_MEMO_CHARS


def noise(path, seconds, *, seed=1, subtype="PCM_24"):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.random.default_rng(seed).uniform(-0.5, 0.5, round(seconds * 48000)), 48000, subtype=subtype)
    return path


def read(path):
    return sf.read(str(path), dtype="int32")[0]


def naive(iso):
    return datetime.fromisoformat(iso).replace(tzinfo=None)


def left_in_run(paths):
    return [p.name for p in paths.run.iterdir() if p.name.startswith("trim")]


def test_only_the_range_is_stored(cfg, repo, paths, tmp_path):
    src = noise(tmp_path / "会議 20261101_093000.wav", 6.0)
    (sid,) = import_files(cfg, repo, paths, [src], trims={0: Trim(2000, 5000)})
    s = repo.get_session(sid)
    assert s.duration_ms == 3000 and s.gaps == []
    assert naive(s.started_at) == datetime(2026, 11, 1, 9, 30, 2)
    assert naive(s.ended_at) == datetime(2026, 11, 1, 9, 30, 5)
    (row,) = repo.list_source_files(sid)
    stored = paths.abs(row.path)
    np.testing.assert_array_equal(read(stored), read(src)[96_000:240_000])
    assert stored.name == "source_0000.flac" and row.sha256 == sha256_file(stored) != sha256_file(src)
    assert (row.duration_ms, row.sample_rate, row.channels) == (3000, 48000, 1)
    assert row.original_path == str(src)
    assert s.meta["original_name"] == src.name and s.meta["start_source"] == "filename"
    assert s.meta["trims"] == [
        {
            "name": src.name,
            "start_ms": 2000,
            "end_ms": 5000,
            "original_ms": 6000,
            "original_sha256": sha256_file(src),
        }
    ]
    assert src.exists() and left_in_run(paths) == []
    assert repo.list_jobs(sid)


def test_start_time_comes_from_the_original(cfg, repo, paths, tmp_path, make_bwf):
    bwf = make_bwf(tmp_path / "REC.wav", 5.0, date="2026-10-05", time="07:08:09")
    (a,) = import_files(cfg, repo, paths, [bwf], trims={0: Trim(3000, 5000)})
    assert naive(repo.get_session(a).started_at) == datetime(2026, 10, 5, 7, 8, 12)
    assert repo.get_session(a).meta["start_source"] == "bext"
    plain = noise(tmp_path / "plain.wav", 10.0)
    end = datetime(2026, 9, 1, 12, 0, 10).timestamp()
    os.utime(plain, (end, end))
    (b,) = import_files(cfg, repo, paths, [plain], trims={0: Trim(4000, 6000)})
    assert naive(repo.get_session(b).started_at) == datetime(2026, 9, 1, 12, 0, 4)
    assert repo.get_session(b).meta["start_source"] == "mtime"


def test_duplicates_are_judged_by_the_trimmed_audio(cfg, repo, paths, tmp_path):
    src = noise(tmp_path / "a.wav", 6.0)
    assert len(import_files(cfg, repo, paths, [src])) == 1
    assert len(import_files(cfg, repo, paths, [src], trims={0: Trim(1000, 3000)})) == 1
    assert import_files(cfg, repo, paths, [src], trims={0: Trim(1000, 3000)}) == []
    assert len(import_files(cfg, repo, paths, [src], trims={0: Trim(1000, 3001)})) == 1
    # one file twice in a batch, with two ranges
    assert len(import_files(cfg, repo, paths, [src, src], trims={0: Trim(0, 2500), 1: Trim(2500, 6000)})) == 2


def test_the_whole_file_is_a_plain_copy(cfg, repo, paths, tmp_path):
    src = noise(tmp_path / "a.wav", 2.0)
    (sid,) = import_files(cfg, repo, paths, [src], trims={0: Trim(0, TO_END_MS)})
    (row,) = repo.list_source_files(sid)
    assert paths.abs(row.path).read_bytes() == src.read_bytes()
    assert "trims" not in repo.get_session(sid).meta
    assert import_files(cfg, repo, paths, [src]) == []


def test_only_the_listed_files_are_trimmed(cfg, repo, paths, tmp_path):
    a, b = noise(tmp_path / "a.wav", 3.0), noise(tmp_path / "b.wav", 3.0, seed=2)
    ids = import_files(cfg, repo, paths, [a, b], trims={1: Trim(1000, 2000)})
    assert [repo.get_session(i).duration_ms for i in ids] == [3000, 1000]
    assert "trims" not in repo.get_session(ids[0]).meta


def test_move_deletes_the_original(cfg, repo, paths, tmp_path):
    src = noise(tmp_path / "a.wav", 3.0)
    errors: list[str] = []
    ids = import_files(cfg, repo, paths, [src], trims={0: Trim(1000, 2000)}, move=True, errors=errors)
    assert len(ids) == 1 and errors == [] and not src.exists() and left_in_run(paths) == []


@pytest.mark.parametrize("probed_ms", [0, 2000])
def test_wrong_length_from_ffprobe_does_not_refuse_the_range(cfg, repo, paths, tmp_path, monkeypatch, probed_ms):
    src = tmp_path / "rec_20261101_093000.webm"
    wav = noise(tmp_path / "in.wav", 6.0)
    subprocess.run([ffmpeg_bin(), "-v", "error", "-i", str(wav), "-c:a", "libopus", str(src)], check=True)

    def fake(path) -> AudioInfo:
        info = probe(path)
        if Path(path) == src:
            info.duration_ms = probed_ms
        return info

    monkeypatch.setattr(upload_mod, "probe", fake)
    monkeypatch.setattr("voicevault.ingest.trim.probe", fake)
    (sid,) = import_files(cfg, repo, paths, [src], trims={0: Trim(3000, 5000)})
    s = repo.get_session(sid)
    assert s.duration_ms == 2000
    assert s.meta["trims"][0]["original_ms"] == pytest.approx(6000, abs=30)


def test_bad_range_is_a_per_file_error(cfg, repo, paths, tmp_path):
    a, b = noise(tmp_path / "a.wav", 3.0), noise(tmp_path / "b.wav", 3.0, seed=2)
    errors: list[str] = []
    ids = import_files(cfg, repo, paths, [a, b], trims={0: Trim(5000, 9000)}, errors=errors)
    assert len(ids) == 1
    assert errors == ["a.wav: トリミングの開始位置が音声の長さ（00:00:03）を超えています。"]
    with pytest.raises(ValueError, match="a.wav: .*1 秒以上"):
        import_files(cfg, repo, paths, [a], trims={0: Trim(2500, 9000)})
    with pytest.raises(ValueError, match="指定が正しくありません"):
        import_files(cfg, repo, paths, [a], trims={1: Trim(0, 1000)})
    assert len(repo.list_sessions()) == 1 and left_in_run(paths) == []


def test_ffmpeg_failure_and_interruption_clean_up(cfg, repo, paths, tmp_path, monkeypatch):
    src = noise(tmp_path / "a.wav", 3.0)

    def broken(src, info, trim, dest_dir):
        (dest_dir / "a.flac").write_bytes(b"half")
        raise error

    monkeypatch.setattr(upload_mod, "trim_file", broken)
    error: BaseException = TrimError("音声を切り出せませんでした（ffmpeg のエラー）。")
    errors: list[str] = []
    assert import_files(cfg, repo, paths, [src], trims={0: Trim(0, 1000)}, errors=errors, move=True) == []
    assert errors == ["a.wav: 音声を切り出せませんでした（ffmpeg のエラー）。"] and src.exists()
    error = KeyboardInterrupt()
    with pytest.raises(KeyboardInterrupt):
        import_files(cfg, repo, paths, [src], trims={0: Trim(0, 1000)}, errors=errors)
    assert left_in_run(paths) == [] and repo.list_sessions() == []


# --- join ----------------------------------------------------------------------------------------

A = "REC_20261126_130000.wav"
B = "REC_20261126_130006.wav"


def test_join_in_time_order_keeps_removed_parts_as_silence(cfg, repo, paths, tmp_path):
    a, b = noise(tmp_path / A, 6.0), noise(tmp_path / B, 5.0, seed=2)
    trims = {0: Trim(1000, 5000), 1: Trim(1500, 4000)}  # files are given as [b, a]
    (sid,) = import_files(cfg, repo, paths, [b, a], trims=trims, join=True)
    s = repo.get_session(sid)
    # a: 13:00:01.5-04, b: 13:00:07-11
    assert naive(s.started_at) == datetime(2026, 11, 26, 13, 0, 1)
    assert s.gaps == [{"start_ms": 2500, "end_ms": 5500}] and s.duration_ms == 9500
    rows = repo.list_source_files(sid)
    assert [(r.offset_ms, r.duration_ms) for r in rows] == [(0, 2500), (5500, 4000)]
    assert [Path(r.original_path).name for r in rows] == [A, B]
    np.testing.assert_array_equal(read(paths.abs(rows[1].path)), read(b)[48_000:240_000])
    assert s.meta["original_names"] == [A, B] and s.meta["join_order"] == "time"
    assert [(t["name"], t["start_ms"]) for t in s.meta["trims"]] == [(A, 1500), (B, 1000)]
    assert left_in_run(paths) == []
    # the same files and ranges again are that session; other ranges are not
    assert import_files(cfg, repo, paths, [b, a], trims=trims, join=True) == []
    assert len(import_files(cfg, repo, paths, [b, a], trims={0: Trim(1000, 5000)}, join=True)) == 1


def test_join_by_file_name_is_back_to_back(cfg, repo, paths, tmp_path):
    a, b = noise(tmp_path / "part2.wav", 4.0), noise(tmp_path / "part10.wav", 4.0, seed=2)
    (sid,) = import_files(cfg, repo, paths, [b, a], trims={1: Trim(1000, 3000)}, join=True)
    s = repo.get_session(sid)
    assert s.meta["original_names"] == ["part2.wav", "part10.wav"] and s.gaps == []
    assert s.duration_ms == 6000 and [t["name"] for t in s.meta["trims"]] == ["part2.wav"]


def test_join_checks_and_names_use_the_trimmed_files(cfg, repo, paths, tmp_path):
    a = noise(tmp_path / A, 20.0)  # overlaps b by 14 s ...
    b = noise(tmp_path / B, 5.0, seed=2)
    with pytest.raises(JoinError, match=f"「{A}」と「{B}」"):
        import_files(cfg, repo, paths, [a, b], trims={0: Trim(1000, 20_000)}, join=True)
    assert len(import_files(cfg, repo, paths, [a, b], trims={0: Trim(0, 6000)}, join=True)) == 1  # ... cut away


def test_join_aborts_on_a_bad_range(cfg, repo, paths, tmp_path):
    a, b = noise(tmp_path / A, 6.0), noise(tmp_path / B, 5.0, seed=2)
    with pytest.raises(ValueError, match="ほかのファイルも取り込んでいません"):
        import_files(cfg, repo, paths, [a, b], trims={1: Trim(9000, 12_000)}, join=True, errors=[])
    assert repo.list_sessions() == [] and left_in_run(paths) == []


# --- memo ----------------------------------------------------------------------------------------


def test_memo_is_stored_with_every_session(cfg, repo, paths, tmp_path):
    files = [noise(tmp_path / A, 6.0), noise(tmp_path / B, 5.0, seed=2)]
    ids = import_files(cfg, repo, paths, files, memo="  議題：予算\r\n参加者：田中 \n")
    assert [repo.get_session(i).memo for i in ids] == ["議題：予算\n参加者：田中"] * 2
    (joined,) = import_files(cfg, repo, paths, files, memo="まとめ", trims={0: Trim(0, 2000)}, join=True)
    assert repo.get_session(joined).memo == "まとめ"
    (blank,) = import_files(cfg, repo, paths, files[:1], memo=" \n", trims={0: Trim(0, 3000)})
    assert repo.get_session(blank).memo is None


def test_too_long_memo_imports_nothing(cfg, repo, paths, tmp_path):
    with pytest.raises(ValueError, match="文字以内"):
        import_files(cfg, repo, paths, [noise(tmp_path / "a.wav", 1.0)], memo="あ" * (MAX_MEMO_CHARS + 1))
    assert repo.list_sessions() == []


def test_memo_is_in_the_transaction_that_queues_the_jobs(cfg, repo, paths, tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(
        "voicevault.jobs.queue.enqueue_session", lambda r, sid, **k: seen.append(r.get_session(sid).memo)
    )
    import_files(cfg, repo, paths, [noise(tmp_path / "a.wav", 1.0)], memo="メモ")
    assert seen == ["メモ"]


def test_cut_inherits_the_memo(cfg, repo, paths, tmp_path):
    (sid,) = import_files(cfg, repo, paths, [noise(tmp_path / "a.wav", 5.0)], memo="議題：予算")
    assert repo.get_session(cut_session(cfg, repo, paths, sid, 1000, 3000)).memo == "議題：予算"
    repo.update_session(sid, memo=None)
    assert repo.get_session(cut_session(cfg, repo, paths, sid, 1000, 2000)).memo is None


def test_parse_elapsed():
    assert parse_elapsed(" 12:30 ") == 750_000
    assert parse_elapsed("1:02:03.5") == 3_723_500
    assert parse_elapsed("90.5") == 90_500
    assert parse_elapsed("@14:05") is None and parse_elapsed("2026-11-27T14:05:00") is None
    assert parse_elapsed("-5") is None and parse_elapsed("abc") is None
    for bad in ("1:75:00", "0:60"):
        with pytest.raises(ValueError, match="形式が正しくありません"):
            parse_elapsed(bad)
