import json

import pytest

from voicevault.timemap import Chunk, Span, TimeMap


def test_spans_and_mapping():
    tm = TimeMap.from_speech_ranges([(1000, 2000), (5000, 5500)], gap_ms=200)
    assert tm.spans == [Span(0, 1000, 1000), Span(1200, 5000, 500)]
    assert tm.total_cond_ms() == 1700
    assert tm.to_original(0) == 1000
    assert tm.to_original(999) == 1999
    assert tm.to_original(1200) == 5000
    assert tm.to_original(1699) == 5499
    # gap and span end -> previous span's original end
    assert tm.to_original(1000) == 2000
    assert tm.to_original(1100) == 2000
    assert tm.to_original(1199) == 2000
    # out of range
    assert tm.to_original(-50) == 1000
    assert tm.to_original(1700) == 5500
    assert tm.to_original(99999) == 5500


def test_normalizes_ranges():
    tm = TimeMap.from_speech_ranges([(5000, 6000), (100, 300), (250, 400), (400, 500), (700, 700), (-10, 50)])
    assert [(s.orig_start_ms, s.orig_end_ms) for s in tm.spans] == [(0, 50), (100, 500), (5000, 6000)]
    assert [s.cond_start_ms for s in tm.spans] == [0, 250, 850]


def test_empty():
    tm = TimeMap.from_speech_ranges([])
    assert tm.spans == [] and tm.chunks == [] and tm.total_cond_ms() == 0
    assert tm.to_original(123) == 123


def test_zero_gap():
    tm = TimeMap.from_speech_ranges([(0, 100), (200, 300)], gap_ms=0)
    assert tm.total_cond_ms() == 200
    assert tm.to_original(100) == 200


def test_chunking_at_span_boundaries():
    ranges = [(i * 1000, i * 1000 + 400) for i in range(10)]  # 10 spans of 400 ms
    tm = TimeMap.from_speech_ranges(ranges, gap_ms=100, max_chunk_ms=1400)
    # 3 spans = 400*3 + 100*2 = 1400 fits; the 4th would exceed
    assert tm.chunks[0] == Chunk(0, 0, 1400)
    assert [c.index for c in tm.chunks] == [0, 1, 2, 3]
    assert len(tm.spans_in_chunk(tm.chunks[0])) == 3
    assert sum(len(tm.spans_in_chunk(c)) for c in tm.chunks) == 10
    for c in tm.chunks:
        assert c.duration_ms <= 1400
        # boundaries coincide with span starts/ends
        assert any(s.cond_start_ms == c.cond_start_ms for s in tm.spans)
        assert any(s.cond_end_ms == c.cond_end_ms for s in tm.spans)
    assert tm.chunks[-1].cond_end_ms == tm.total_cond_ms()


def test_long_single_span_exceeds_max():
    tm = TimeMap.from_speech_ranges([(0, 100), (1000, 5000), (6000, 6100)], gap_ms=200, max_chunk_ms=1000)
    durations = [c.duration_ms for c in tm.chunks]
    assert durations == [100, 4000, 100]


def test_invalid_args():
    with pytest.raises(ValueError):
        TimeMap.from_speech_ranges([(0, 1)], gap_ms=-1)
    with pytest.raises(ValueError):
        TimeMap.from_speech_ranges([(0, 1)], max_chunk_ms=0)


def test_save_load(tmp_path):
    tm = TimeMap.from_speech_ranges([(1000, 2000), (5000, 5500)], gap_ms=300, max_chunk_ms=1000)
    p = tmp_path / "work" / "timemap.json"
    tm.save(p)
    data = json.loads(p.read_text())
    assert data["version"] == 1 and data["gap_ms"] == 300
    assert data["spans"][0] == {"cond_start_ms": 0, "orig_start_ms": 1000, "duration_ms": 1000}
    assert set(data["chunks"][0]) == {"index", "cond_start_ms", "cond_end_ms"}
    tm2 = TimeMap.load(p)
    assert tm2 == tm
    assert tm2.to_original(1350) == 5050


def test_load_rejects_unknown_version(tmp_path):
    p = tmp_path / "t.json"
    p.write_text(json.dumps({"version": 99, "spans": [], "chunks": []}))
    with pytest.raises(ValueError):
        TimeMap.load(p)
