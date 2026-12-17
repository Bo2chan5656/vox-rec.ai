from __future__ import annotations

from datetime import datetime

import pytest

from voicevault.audio import probe
from voicevault.ingest.bwf import bext_start_time, parse_bext_payload, read_bext


@pytest.mark.parametrize("subtype,bits_float", [("PCM_24", False), ("FLOAT", True)])
def test_read_bext_24bit_and_float(tmp_path, make_bwf, subtype, bits_float):
    f = make_bwf(
        tmp_path / "a.wav", 1.0, subtype=subtype, date="2026-11-23", time="10:15:30", time_reference=48000 * 3661
    )
    b = read_bext(f)
    assert b is not None
    assert b["origination_date"] == "2026-11-23"
    assert b["origination_time"] == "10:15:30"
    assert b["description"] == "DJI Mic Mini 2S"
    assert b["originator"] == "DJI"
    assert b["originator_reference"] == "REF0001"
    assert b["time_reference"] == 48000 * 3661
    assert b["version"] == 1
    assert b["coding_history"].startswith("A=PCM,F=48000,W=24")
    assert bext_start_time(b) == datetime(2026, 11, 23, 10, 15, 30)
    info = probe(f)  # the hand-built file is still valid audio
    assert info.sample_rate == 48000 and abs(info.duration_ms - 1000) < 5
    assert info.is_float is bits_float


def test_time_reference_beyond_32bit(tmp_path, make_bwf):
    ref = (1 << 32) + 12345
    assert read_bext(make_bwf(tmp_path / "a.wav", 0.2, time_reference=ref))["time_reference"] == ref


@pytest.mark.parametrize("position", ["before", "after"])
def test_read_bext_rf64(tmp_path, make_bwf, position):
    f = make_bwf(tmp_path / "big.wav", 0.5, container="rf64", bext_position=position, time="23:59:58")
    assert f.read_bytes()[:4] == b"RF64"
    b = read_bext(f)
    assert b is not None and b["origination_time"] == "23:59:58"
    assert abs(probe(f).duration_ms - 500) < 5


def test_bext_after_data_riff(tmp_path, make_bwf):
    b = read_bext(make_bwf(tmp_path / "a.wav", 0.5, bext_position="after"))
    assert b is not None and b["origination_date"] == "2026-11-23"


def test_no_bext_returns_none(tmp_path, make_bwf):
    assert read_bext(make_bwf(tmp_path / "a.wav", 0.2, with_bext=False)) is None


def test_odd_files_never_crash(tmp_path, make_bwf):
    assert read_bext(tmp_path / "missing.wav") is None
    empty = tmp_path / "empty.wav"
    empty.write_bytes(b"")
    assert read_bext(empty) is None
    junk = tmp_path / "junk.wav"
    junk.write_bytes(b"\xff" * 5000)
    assert read_bext(junk) is None
    text = tmp_path / "x.mp3"
    text.write_bytes(b"ID3" + b"\x00" * 100)
    assert read_bext(text) is None
    good = make_bwf(tmp_path / "good.wav", 0.5).read_bytes()
    for cut in (13, 30, 100, 300):  # truncated inside the headers / bext
        t = tmp_path / f"cut{cut}.wav"
        t.write_bytes(good[:cut])
        read_bext(t)  # must not raise
    # a chunk header claiming a huge size
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"RIFF" + b"\x00" * 4 + b"WAVE" + b"zzzz" + b"\xff\xff\xff\x7f" + b"\x00" * 16)
    assert read_bext(bad) is None


def test_truncated_bext_payload_is_tolerated():
    b = parse_bext_payload(b"hello\x00" + b"\x00" * 10)
    assert b is not None and b["description"] == "hello" and b["time_reference"] == 0 and b["coding_history"] == ""
    assert parse_bext_payload(b"") is None


@pytest.mark.parametrize(
    "date,time,expected",
    [
        ("2026-11-23", "10:15:30", datetime(2026, 11, 23, 10, 15, 30)),
        ("2026/11/23", "10-15-30", datetime(2026, 11, 23, 10, 15, 30)),
        ("", "10:15:30", None),
        ("2026-13-45", "10:15:30", None),
        ("2026-11-23", "", None),
        ("2026-11-23", "25:61:61", None),
    ],
)
def test_bext_start_time(date, time, expected):
    assert bext_start_time({"origination_date": date, "origination_time": time}) == expected


def test_bext_start_time_none():
    assert bext_start_time(None) is None
