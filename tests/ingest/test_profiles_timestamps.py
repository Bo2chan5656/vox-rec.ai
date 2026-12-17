from __future__ import annotations

import os
from datetime import datetime, timedelta

import pytest

from voicevault.audio import probe
from voicevault.ingest.profiles import (
    deep_merge,
    generic_profile,
    glob_to_regex,
    load_profiles,
    profile_from_dict,
)
from voicevault.ingest.scan import classify
from voicevault.ingest.timestamps import parse_filename_time, plausible, resolve_start


@pytest.fixture
def tx_profile(cfg):
    return next(p for p in load_profiles(cfg) if p.id == "dji-mic-mini-2s-tx")


# --- profiles -------------------------------------------------------------------------------------


def test_builtin_profile_loads(tx_profile):
    assert tx_profile.glob_regex.match("MIC/TX01_MIC003_20261123_101500_orig.wav")
    assert tx_profile.max_depth >= 1
    assert tx_profile.raw["audio_input"]["receiver"]["usb_id"] == "2ca3:4011"
    assert tx_profile.matches_volume("NO NAME") and tx_profile.matches_volume("DJI_MIC")


def test_user_profile_overrides_by_id_and_adds_new(cfg):
    d = cfg.input.profiles_dir
    d.mkdir(parents=True, exist_ok=True)
    (d / "override.yaml").write_text(
        "id: dji-mic-mini-2s-tx\nstorage:\n  volume_name_regex: '^DJI_TX$'\n  glob: 'RECORD/*.wav'\n"
    )
    (d / "other.yml").write_text("id: my-recorder\nname: Mine\nstorage:\n  glob: '*.flac'\n")
    (d / "broken.yaml").write_text("id: [unclosed\n  - : :")
    (d / "noid.yaml").write_text("storage: {glob: '*.wav'}\n")
    profiles = {p.id: p for p in load_profiles(cfg)}
    assert set(profiles) == {"dji-mic-mini-2s-tx", "my-recorder"}
    tx = profiles["dji-mic-mini-2s-tx"]
    assert tx.matches_volume("DJI_TX") and not tx.matches_volume("OTHER")
    assert tx.glob == "RECORD/*.wav"
    assert tx.filename_regex is not None  # keys not overridden survive the deep merge
    assert tx.raw["merge"]["max_gap_seconds"] == 2
    assert profiles["my-recorder"].name == "Mine"


def test_deep_merge_does_not_mutate():
    base = {"a": {"b": 1, "c": 2}, "d": [1]}
    out = deep_merge(base, {"a": {"b": 9}, "d": [2]})
    assert out == {"a": {"b": 9, "c": 2}, "d": [2]} and base["a"]["b"] == 1


def test_invalid_regex_and_missing_id():
    p = profile_from_dict({"id": "x", "storage": {"filename_regex": "(", "timestamp": {"source": "bogus"}}})
    assert p.filename_regex is None and p.timestamp_source == "filename"
    with pytest.raises(ValueError):
        profile_from_dict({"name": "no id"})


@pytest.mark.parametrize(
    "pattern,path,expected",
    [
        ("**/*.wav", "a.wav", True),
        ("**/*.wav", "x/y/A.WAV", True),
        ("**/*.wav", "x/y/a.mp3", False),
        ("*.wav", "x/a.wav", False),
        ("DCIM/**/*.wav", "DCIM/a.wav", True),
        ("DCIM/**/*.wav", "DCIM/100/a.wav", True),
        ("**/*.{wav,flac}", "q/a.flac", True),
        ("**/TX0?_*.wav", "TX01_a.wav", True),
        ("**/[ab]*.wav", "c.wav", False),
    ],
)
def test_glob_to_regex(pattern, path, expected):
    assert bool(glob_to_regex(pattern).match(path)) is expected


# --- file names -----------------------------------------------------------------------------------


def test_classify_variants(tx_profile):
    assert classify("TX01_MIC003_20261123_101500_orig.wav", tx_profile) == ("tx01_mic003_20261123_101500", "orig")
    assert classify("TX01_MIC003_20261123_101500.wav", tx_profile) == ("tx01_mic003_20261123_101500", "edited")
    assert classify("TX01_MIC003_20261123_101500_nc.wav", tx_profile) == ("tx01_mic003_20261123_101500", "edited")
    assert classify("tx01_mic003_20261123_101500_ORIG.WAV", tx_profile) is not None
    assert classify("holiday.wav", tx_profile) is None  # not a TX name: never imported from foreign volumes
    assert classify("IMG_20261123_101500.wav", tx_profile) is None


def test_classify_without_filename_regex():
    key, variant = classify("Some Memo.m4a", generic_profile())
    assert key == "some memo" and variant == "edited"


def test_parse_filename_time(tx_profile):
    assert parse_filename_time("TX01_MIC003_20261123_101500_orig.wav", tx_profile) == datetime(2026, 11, 23, 10, 15, 0)
    assert parse_filename_time("rec 2026-11-23 10.15.00.m4a", None) == datetime(2026, 11, 23, 10, 15, 0)
    assert parse_filename_time("TX01_MIC003_20261340_101500.wav", tx_profile) is None  # month 13
    assert parse_filename_time("notes.wav", tx_profile) is None


def test_plausible():
    assert plausible(datetime(2026, 11, 23, 10, 0))
    assert not plausible(datetime(1970, 1, 1))
    assert not plausible(datetime(2000, 1, 1))
    assert not plausible(datetime.now() + timedelta(days=30))
    assert not plausible(None)


# --- start time chain -------------------------------------------------------------------------------


def test_start_prefers_profile_source_then_falls_back(tmp_path, make_bwf, tx_profile):
    f = make_bwf(tmp_path / "TX01_MIC003_20261123_101500_orig.wav", 2.0, date="2026-11-23", time="11:00:00")
    # profile says filename -> filename wins over the (different) bext time
    start, src = resolve_start(f, tx_profile, probe(f))
    assert src == "filename" and start.replace(tzinfo=None) == datetime(2026, 11, 23, 10, 15, 0)
    assert start.tzinfo is not None
    # a profile preferring bext uses it
    bext_profile = profile_from_dict({"id": "b", "storage": {"timestamp": {"source": "bext"}}})
    start, src = resolve_start(f, bext_profile, probe(f))
    assert src == "bext" and start.replace(tzinfo=None) == datetime(2026, 11, 23, 11, 0, 0)


def test_start_falls_back_to_bext_when_filename_has_no_time(tmp_path, make_bwf, tx_profile):
    f = make_bwf(tmp_path / "REC0001.wav", 2.0, time="09:30:00")
    start, src = resolve_start(f, tx_profile, probe(f))
    assert src == "bext" and start.replace(tzinfo=None) == datetime(2026, 11, 23, 9, 30, 0)


def test_start_ignores_implausible_bext_and_uses_ffprobe_or_mtime(tmp_path, make_bwf, tx_profile):
    f = make_bwf(tmp_path / "REC0001.wav", 2.0, date="2000-01-01", time="00:00:00")
    mtime = datetime(2026, 11, 23, 12, 0, 0).timestamp()
    os.utime(f, (mtime, mtime))
    start, src = resolve_start(f, tx_profile, probe(f))
    # ffprobe reports the same bogus bext date, so the chain ends at mtime - duration
    assert src == "mtime"
    assert start.replace(tzinfo=None) == datetime(2026, 11, 23, 11, 59, 58)


def test_start_from_ffprobe_creation_time(tmp_path, make_wav, tx_profile):
    import subprocess

    from voicevault.audio import ffmpeg_bin

    src_wav = make_wav(tmp_path / "in.wav", 1.0)
    m4a = tmp_path / "memo.m4a"
    subprocess.run(
        [ffmpeg_bin(), "-v", "error", "-i", str(src_wav), "-metadata", "creation_time=2026-11-20T08:00:00Z", str(m4a)],
        check=True,
    )
    start, src = resolve_start(m4a, generic_profile(), probe(m4a))
    assert src == "ffprobe"
    assert start.timestamp() == datetime.fromisoformat("2026-11-20T08:00:00+00:00").timestamp()
