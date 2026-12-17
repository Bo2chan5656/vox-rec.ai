from __future__ import annotations

import json

import pytest

from voicevault.pipeline import preprocess, transcribe
from voicevault.pipeline.asr import base
from voicevault.pipeline.asr.base import AsrSegment, AsrWord
from voicevault.pipeline.asr.fake import FakeEngine
from voicevault.system import which
from voicevault.timemap import Chunk, TimeMap

needs_ffmpeg = pytest.mark.skipif(which("ffmpeg") is None, reason="ffmpeg not installed")


class CountingFake(FakeEngine):
    instances: list[CountingFake] = []

    def __init__(self) -> None:
        super().__init__()
        self.closed = 0
        CountingFake.instances.append(self)

    def close(self) -> None:
        self.closed += 1


@pytest.fixture
def counting_engine(monkeypatch):
    CountingFake.instances = []
    monkeypatch.setattr(base, "get_engine", lambda cfg: CountingFake())
    return CountingFake.instances


def _inside_spans(tm: TimeMap, t: int) -> bool:
    return any(s.orig_start_ms <= t <= s.orig_end_ms for s in tm.spans)


@needs_ffmpeg
def test_fake_engine_round_trip_lands_on_original_timeline(repo, paths, make_session, step_ctx, counting_engine):
    s = make_session(repo, paths, seconds=20.0)
    ctx = step_ctx(s)
    preprocess.run(ctx)
    transcribe.run(ctx)
    work = ctx.work_dir()
    tm = TimeMap.load(work / "timemap.json")
    data = json.loads((work / "asr.json").read_text(encoding="utf-8"))
    assert (data["engine"], data["model"], data["language"]) == ("fake", "fake", "ja")
    segs = data["segments"]
    assert segs and all(seg["text"].startswith("テスト発話です") for seg in segs)
    for seg in segs:
        assert seg["start_ms"] <= seg["end_ms"]
        assert _inside_spans(tm, seg["start_ms"]) and _inside_spans(tm, seg["end_ms"])
        for w in seg["words"]:
            assert seg["start_ms"] <= w["start_ms"] <= w["end_ms"] <= seg["end_ms"]
            assert _inside_spans(tm, w["start_ms"]) and _inside_spans(tm, w["end_ms"])
            assert set(w) == {"start_ms", "end_ms", "text", "p"}
    starts = [seg["start_ms"] for seg in segs]
    assert starts == sorted(starts)
    # the condensed audio is much shorter than the session; times must reach the original end
    assert tm.total_cond_ms() < 18000 and segs[-1]["end_ms"] > 18000
    assert segs[-1]["end_ms"] == tm.spans[-1].orig_end_ms
    eng = counting_engine[0]
    assert eng.closed == 1 and len(eng.calls) == len(tm.chunks)
    assert ctx.progress_values[-1] == 1.0


@needs_ffmpeg
def test_resume_reuses_existing_chunks(repo, paths, make_session, step_ctx, cfg, counting_engine):
    cfg.preprocess.vad.max_chunk_minutes = 0.1  # 6 s chunks -> several chunks
    s = make_session(repo, paths, seconds=25.0)
    ctx = step_ctx(s)
    preprocess.run(ctx)
    tm = TimeMap.load(ctx.work_dir() / "timemap.json")
    assert len(tm.chunks) >= 3
    transcribe.run(ctx)
    assert len(counting_engine[-1].calls) == len(tm.chunks)

    # tamper with chunk 0 to prove it is reused, delete chunk 1 to force recomputation
    c0 = transcribe.chunk_path(ctx.work_dir(), 0)
    d = json.loads(c0.read_text(encoding="utf-8"))
    d["segments"][0]["text"] = "再開テスト用の保存済みの結果"
    c0.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    transcribe.chunk_path(ctx.work_dir(), 1).unlink()

    transcribe.run(ctx)
    eng = counting_engine[-1]
    assert len(eng.calls) == 1 and eng.closed == 1
    texts = [x["text"] for x in json.loads((ctx.work_dir() / "asr.json").read_text(encoding="utf-8"))["segments"]]
    assert "再開テスト用の保存済みの結果" in texts

    # a different model invalidates every chunk
    monkey_model = CountingFake.model_name
    try:
        CountingFake.model_name = "other-model"
        transcribe.run(ctx)
        assert len(counting_engine[-1].calls) == len(tm.chunks)
    finally:
        CountingFake.model_name = monkey_model


@needs_ffmpeg
def test_no_speech_writes_empty_asr(repo, paths, make_session, step_ctx, counting_engine):
    s = make_session(repo, paths, seconds=3.0, kind="silence")
    ctx = step_ctx(s)
    preprocess.run(ctx)
    transcribe.run(ctx)
    data = json.loads((ctx.work_dir() / "asr.json").read_text(encoding="utf-8"))
    assert data["segments"] == [] and data["engine"] == "fake"
    assert counting_engine == []  # no engine was created


def test_transcribe_requires_timemap(repo, paths, make_session, step_ctx):
    s = make_session(repo, paths, seconds=1.0)
    with pytest.raises(RuntimeError, match="preprocess"):
        transcribe.run(step_ctx(s))


def test_map_segments_gap_handling():
    tm = TimeMap.from_speech_ranges([(1000, 2000), (5000, 6000)], gap_ms=200)
    chunk = Chunk(0, 0, tm.total_cond_ms())  # cond: [0,1000) span0, gap [1000,1200), [1200,2200) span1
    raw = [
        AsrSegment(100, 1100, "a", 0.9, [AsrWord(100, 500, "a", 0.9), AsrWord(1050, 1100, "b", 0.9)]),
        AsrSegment(1100, 1500, "c", 0.9, [AsrWord(1100, 1300, "c", 0.9)]),
        AsrSegment(2100, 9999, "d", 0.9, []),  # beyond the chunk end -> clamped
    ]
    out = transcribe.map_segments(raw, tm, chunk)
    assert (out[0].start_ms, out[0].end_ms) == (1100, 2000)
    assert [(w.start_ms, w.end_ms) for w in out[0].words] == [(1100, 1500), (2000, 2000)]
    # a start inside the gap snaps forward to the next span's start
    assert (out[1].start_ms, out[1].end_ms) == (5000, 5300)
    assert (out[2].start_ms, out[2].end_ms) == (5900, 6000)
