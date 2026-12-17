from __future__ import annotations

import stat
import time
from datetime import datetime

import pytest

from voicevault.audio import sha256_file
from voicevault.ingest import merge as merge_mod
from voicevault.ingest import scan as scan_mod
from voicevault.ingest import transfer
from voicevault.ingest.scan import import_from_directory, import_from_mounted_devices
from voicevault.models import InputType, JobState, SessionStatus

ORIG = "TX01_MIC001_20261123_101500_orig.wav"
EDITED = "TX01_MIC001_20261123_101500.wav"


@pytest.fixture
def tx(volumes, make_tx_file):
    """A DJI-like volume with one recording in two variants (orig + NC-processed)."""
    vol = volumes / "DJI_TX"
    make_tx_file(vol, ORIG, 3.0, subdir="MIC")
    make_tx_file(vol, EDITED, 3.0, subdir="MIC")
    return vol


def run(cfg, repo, paths, volumes):
    return import_from_mounted_devices(cfg, repo, paths, volumes_root=volumes)


def test_no_volumes_is_a_cheap_noop(cfg, repo, paths, tmp_path, notifications):
    rep = import_from_mounted_devices(cfg, repo, paths, volumes_root=tmp_path / "does-not-exist")
    assert rep.sessions == [] and rep.errors == [] and rep.volumes == []
    assert notifications == []


def test_boot_volume_and_foreign_files_are_ignored(cfg, repo, paths, volumes, make_wav):
    # a file that looks like audio on an unrelated stick, and one inside the boot-volume symlink target
    make_wav(volumes / "STICK" / "song.wav", 1.0)
    make_wav(volumes / "STICK" / "IMG_20261123_101500.wav", 1.0)
    rep = run(cfg, repo, paths, volumes)
    assert rep.sessions == [] and rep.volumes == []
    assert repo.list_sessions() == []


def test_import_picks_orig_variant_and_sets_session_fields(cfg, repo, paths, volumes, tx, notifications):
    rep = run(cfg, repo, paths, volumes)
    assert rep.errors == []
    assert rep.volumes == ["DJI_TX"] and len(rep.sessions) == 1
    assert rep.files_imported == 1 and rep.files_skipped == 0
    s = repo.get_session(rep.sessions[0])
    assert s.input_type == InputType.import_
    assert s.input_device == "dji-mic-mini-2s-tx"
    assert s.template == cfg.summary.default_template
    assert s.diarization_enabled == cfg.diarization.enabled
    assert s.status == SessionStatus.imported
    assert s.duration_ms is not None and abs(s.duration_ms - 3000) < 5
    assert datetime.fromisoformat(s.started_at).replace(tzinfo=None) == datetime(2026, 11, 23, 10, 15, 0)
    assert s.ended_at is not None
    assert s.meta["volume"] == "DJI_TX"
    (src,) = repo.list_source_files(s.id)
    stored = paths.abs(src.path)
    assert stored.name == "source_0000.wav" and stored.parent == paths.source_dir(s.id)
    assert stat.S_IMODE(stored.stat().st_mode) == 0o444  # SEC-06
    assert src.sha256 == sha256_file(volumes / "DJI_TX" / "MIC" / ORIG)  # the orig variant, not the NC one
    assert src.original_path.endswith(ORIG)
    assert src.offset_ms == 0 and src.sample_rate == 48000 and src.channels == 1
    # jobs were enqueued, nothing was spawned
    assert [j.state for j in repo.list_jobs(s.id)].count(JobState.pending) >= 1
    # notification mentions the remaining space
    assert len(notifications) == 1
    assert "空き" in notifications[0][0][1]


def test_prefer_edited_and_both(cfg, repo, paths, volumes, tx):
    cfg.input.import_.prefer_variant = "edited"
    rep = run(cfg, repo, paths, volumes)
    (src,) = repo.list_source_files(rep.sessions[0])
    assert src.sha256 == sha256_file(tx / "MIC" / EDITED)


def test_prefer_both_makes_one_session_per_variant(cfg, repo, paths, volumes, tx):
    cfg.input.import_.prefer_variant = "both"
    rep = run(cfg, repo, paths, volumes)
    assert len(rep.sessions) == 2 and rep.files_imported == 2
    variants = sorted(repo.get_session(s).meta["variant"] for s in rep.sessions)
    assert variants == ["edited", "orig"]


def test_orig_missing_falls_back_to_edited(cfg, repo, paths, volumes, make_tx_file):
    make_tx_file(volumes / "DJI_TX", EDITED, 2.0)
    rep = run(cfg, repo, paths, volumes)
    assert len(rep.sessions) == 1


def test_idempotent_second_run_imports_nothing(cfg, repo, paths, volumes, tx, notifications):
    first = run(cfg, repo, paths, volumes)
    assert len(first.sessions) == 1
    n_notes = len(notifications)
    second = run(cfg, repo, paths, volumes)
    assert second.sessions == [] and second.files_imported == 0 and second.files_skipped == 1
    assert len(repo.list_sessions()) == 1
    assert len(notifications) == n_notes  # nothing new -> no notification


def test_known_files_are_not_rehashed(cfg, repo, paths, volumes, tx, monkeypatch):
    run(cfg, repo, paths, volumes)

    def boom(_p):
        raise AssertionError("device file was hashed again")

    monkeypatch.setattr(scan_mod, "sha256_file", boom)
    assert run(cfg, repo, paths, volumes).files_skipped == 1


def test_dedupe_by_content_even_if_renamed(cfg, repo, paths, volumes, tx):
    run(cfg, repo, paths, volumes)
    (tx / "MIC" / EDITED).unlink()
    (tx / "MIC" / ORIG).rename(tx / "MIC" / "TX01_MIC009_20261123_101500_orig.wav")
    rep = run(cfg, repo, paths, volumes)
    assert rep.sessions == [] and rep.files_skipped == 1


def test_duplicate_content_in_same_run_imported_once(cfg, repo, paths, volumes, make_tx_file):
    vol = volumes / "DJI_TX"
    a = make_tx_file(vol, "TX01_MIC001_20261123_090000_orig.wav", 2.0)
    (vol / "TX01_MIC002_20261123_120000_orig.wav").write_bytes(a.read_bytes())
    rep = run(cfg, repo, paths, volumes)
    assert rep.files_imported == 1 and rep.files_skipped == 1


def test_merge_with_gaps(cfg, repo, paths, volumes, make_tx_file):
    vol = volumes / "DJI_TX"
    cfg.input.import_.merge_max_gap_seconds = 2
    make_tx_file(vol, "TX01_MIC001_20261123_100000_orig.wav", 10.0)  # ends 10:00:10
    make_tx_file(vol, "TX01_MIC002_20261123_100011_orig.wav", 10.0)  # gap 1 s -> merged, ends 10:00:21
    make_tx_file(vol, "TX01_MIC003_20261123_100022_orig.wav", 5.0)  # gap 1 s -> merged, ends 10:00:27
    make_tx_file(vol, "TX01_MIC004_20261123_100040_orig.wav", 5.0)  # gap 13 s -> new session
    rep = run(cfg, repo, paths, volumes)
    assert rep.errors == [] and rep.files_imported == 4 and len(rep.sessions) == 2
    first, second = sorted(rep.sessions)
    srcs = repo.list_source_files(first)
    assert [f.seq for f in srcs] == [0, 1, 2]
    assert [f.offset_ms for f in srcs] == [0, 11000, 22000]
    s = repo.get_session(first)
    assert abs(s.duration_ms - 27000) < 5
    assert s.gaps == [{"start_ms": 10000, "end_ms": 11000}, {"start_ms": 21000, "end_ms": 22000}]
    assert (datetime.fromisoformat(s.ended_at) - datetime.fromisoformat(s.started_at)).total_seconds() == 27
    assert len(repo.list_source_files(second)) == 1
    assert [p.name for p in sorted(paths.source_dir(first).iterdir())] == [f"source_{i:04d}.wav" for i in range(3)]


def test_merge_gap_threshold_is_configurable(cfg, repo, paths, volumes, make_tx_file):
    vol = volumes / "DJI_TX"
    make_tx_file(vol, "TX01_MIC001_20261123_100000_orig.wav", 10.0)
    make_tx_file(vol, "TX01_MIC002_20261123_100015_orig.wav", 10.0)  # 5 s gap
    assert len(run(cfg, repo, paths, volumes).sessions) == 2
    cfg.input.import_.merge_max_gap_seconds = 6
    # (already imported -> nothing) so use a fresh data state
    for s in repo.list_sessions():
        repo.delete_session(s.id)
    assert len(run(cfg, repo, paths, volumes).sessions) == 1


def test_overlapping_timestamps_never_overlap_audio(cfg, repo, paths, volumes, make_tx_file):
    vol = volumes / "DJI_TX"
    make_tx_file(vol, "TX01_MIC001_20261123_100000_orig.wav", 10.4)
    make_tx_file(vol, "TX01_MIC002_20261123_100010_orig.wav", 5.0)  # starts 0.4 s "before" the previous ends
    rep = run(cfg, repo, paths, volumes)
    (sid,) = rep.sessions
    a, b = repo.list_source_files(sid)
    assert b.offset_ms == a.duration_ms
    assert repo.get_session(sid).gaps == []


def test_auto_process_off_enqueues_nothing(cfg, repo, paths, volumes, tx):
    cfg.input.import_.auto_process = False
    rep = run(cfg, repo, paths, volumes)
    assert len(rep.sessions) == 1 and repo.list_jobs(rep.sessions[0]) == []


def test_files_that_cannot_be_probed_are_reported(cfg, repo, paths, volumes, make_tx_file):
    vol = volumes / "DJI_TX"
    make_tx_file(vol, "TX01_MIC001_20261123_100000_orig.wav", 2.0)
    (vol / "TX01_MIC002_20261123_110000_orig.wav").write_bytes(b"RIFF broken")
    rep = run(cfg, repo, paths, volumes)
    assert rep.files_imported == 1 and len(rep.errors) == 1 and "MIC002" in rep.errors[0]


# --- hash verification and deletion (IN-03, IN-06) -------------------------------------------------


def test_copy_verified_detects_source_change(tmp_path):
    src = tmp_path / "a.wav"
    src.write_bytes(b"x" * 5000)
    dest = tmp_path / "out" / "a.wav"
    with pytest.raises(transfer.TransferError):
        transfer.copy_verified(src, dest, "0" * 64)  # wrong expected hash
    assert not dest.exists() and list(dest.parent.iterdir()) == []  # no leftovers (.part)


def test_copy_verified_detects_corrupt_destination(tmp_path, monkeypatch):
    src = tmp_path / "a.wav"
    src.write_bytes(b"y" * 5000)
    good = sha256_file(src)
    dest = tmp_path / "out" / "a.wav"
    real = transfer.hash_stream
    monkeypatch.setattr(transfer, "hash_stream", lambda p, **k: "f" * 64)
    with pytest.raises(transfer.TransferError, match="検証"):
        transfer.copy_verified(src, dest, good)
    assert not dest.exists() and list(dest.parent.iterdir()) == []
    monkeypatch.setattr(transfer, "hash_stream", real)
    assert transfer.copy_verified(src, dest, good) == good
    assert stat.S_IMODE(dest.stat().st_mode) == 0o444


def test_delete_after_import_removes_only_verified_files(cfg, repo, paths, volumes, tx):
    cfg.input.import_.delete_after_import = True
    rep = run(cfg, repo, paths, volumes)
    assert len(rep.sessions) == 1
    assert not (tx / "MIC" / ORIG).exists()  # imported + verified -> deleted
    assert (tx / "MIC" / EDITED).exists()  # the variant that was not imported is untouched


def test_delete_after_import_is_off_by_default(cfg, repo, paths, volumes, tx):
    run(cfg, repo, paths, volumes)
    assert (tx / "MIC" / ORIG).exists()


def test_failed_verification_keeps_device_file_and_registers_nothing(cfg, repo, paths, volumes, tx, monkeypatch):
    cfg.input.import_.delete_after_import = True

    def bad_copy(src, dest, sha):
        raise transfer.TransferError("ハッシュ不一致")

    monkeypatch.setattr(merge_mod, "copy_verified", bad_copy)
    rep = run(cfg, repo, paths, volumes)
    assert rep.sessions == [] and len(rep.errors) == 1
    assert (tx / "MIC" / ORIG).exists()
    assert repo.list_sessions() == []
    assert not paths.sessions.exists() or not any(p.is_file() for p in paths.sessions.rglob("*"))


def test_db_failure_rolls_back_and_removes_copies(cfg, repo, paths, volumes, tx, monkeypatch):
    cfg.input.import_.delete_after_import = True

    def boom(*a, **k):
        raise RuntimeError("db exploded")

    monkeypatch.setattr(repo, "add_source_file", boom)
    rep = run(cfg, repo, paths, volumes)
    assert rep.sessions == [] and rep.errors
    assert repo.list_sessions() == []  # the transaction rolled back
    assert (tx / "MIC" / ORIG).exists()
    assert not any(p.is_file() for p in paths.sessions.rglob("*"))


def test_known_file_is_deleted_later_when_option_turned_on(cfg, repo, paths, volumes, tx):
    run(cfg, repo, paths, volumes)
    cfg.input.import_.delete_after_import = True
    rep = run(cfg, repo, paths, volumes)
    assert rep.sessions == [] and rep.files_skipped == 1
    assert not (tx / "MIC" / ORIG).exists()


def test_known_file_is_kept_if_stored_copy_is_damaged(cfg, repo, paths, volumes, tx):
    rep = run(cfg, repo, paths, volumes)
    (src,) = repo.list_source_files(rep.sessions[0])
    stored = paths.abs(src.path)
    stored.chmod(0o644)
    with open(stored, "r+b") as f:  # flip bytes but keep the size
        f.seek(100)
        f.write(b"\xde\xad\xbe\xef")
    cfg.input.import_.delete_after_import = True
    run(cfg, repo, paths, volumes)
    assert (tx / "MIC" / ORIG).exists()


# --- directories ----------------------------------------------------------------------------------


def test_import_from_directory_with_tx_names(cfg, repo, paths, tmp_path, make_tx_file):
    folder = tmp_path / "copied-from-tx"
    make_tx_file(folder, ORIG, 2.0, subdir="a/b")
    rep = import_from_directory(cfg, repo, paths, folder)
    assert len(rep.sessions) == 1 and repo.get_session(rep.sessions[0]).input_device == "dji-mic-mini-2s-tx"


def test_import_from_directory_generic_never_deletes(cfg, repo, paths, tmp_path, make_wav):
    folder = tmp_path / "misc"
    f = make_wav(folder / "meeting_20261123_141500.wav", 2.0)
    cfg.input.import_.delete_after_import = True
    rep = import_from_directory(cfg, repo, paths, folder)
    assert len(rep.sessions) == 1 and f.exists()
    s = repo.get_session(rep.sessions[0])
    assert s.input_device == "generic"
    assert datetime.fromisoformat(s.started_at).replace(tzinfo=None) == datetime(2026, 11, 23, 14, 15, 0)


def test_import_from_missing_directory(cfg, repo, paths, tmp_path):
    rep = import_from_directory(cfg, repo, paths, tmp_path / "nope")
    assert rep.errors and rep.sessions == []


def test_depth_is_bounded(cfg, repo, paths, volumes, make_tx_file):
    make_tx_file(volumes / "DJI_TX", ORIG, 1.0, subdir="a/b/c/d/e/f")  # deeper than max_depth=4
    assert run(cfg, repo, paths, volumes).sessions == []


def test_hidden_and_appledouble_files_are_skipped(cfg, repo, paths, volumes, make_tx_file):
    make_tx_file(volumes / "DJI_TX", "._" + ORIG, 1.0)
    make_tx_file(volumes / "DJI_TX", ORIG, 1.0, subdir=".Trashes")
    assert run(cfg, repo, paths, volumes).sessions == []


def test_bext_start_when_profile_prefers_bext(cfg, repo, paths, volumes, make_bwf):
    d = cfg.input.profiles_dir
    d.mkdir(parents=True, exist_ok=True)
    (d / "p.yaml").write_text("id: dji-mic-mini-2s-tx\nstorage:\n  timestamp:\n    source: bext\n")
    make_bwf(volumes / "DJI_TX" / ORIG, 2.0, date="2026-11-22", time="08:05:09", subtype="FLOAT")
    rep = run(cfg, repo, paths, volumes)
    s = repo.get_session(rep.sessions[0])
    assert datetime.fromisoformat(s.started_at).replace(tzinfo=None) == datetime(2026, 11, 22, 8, 5, 9)
    assert s.meta["start_source"] == "bext"
    assert repo.list_source_files(s.id)[0].sample_format == "f32le"


def test_no_match_run_is_fast(cfg, repo, paths, volumes):
    for i in range(30):
        (volumes / f"disk{i}").mkdir()
    t = time.perf_counter()
    rep = run(cfg, repo, paths, volumes)  # all 30 volumes match ".*" but contain nothing
    assert time.perf_counter() - t < 2.0
    assert rep.sessions == [] and rep.volumes == []
