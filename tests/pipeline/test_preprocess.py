from __future__ import annotations

from datetime import datetime

import numpy as np
import pytest
import soundfile as sf

from voicevault.audio import sha256_file
from voicevault.pipeline import preprocess
from voicevault.system import which
from voicevault.timemap import TimeMap

pytestmark = pytest.mark.skipif(which("ffmpeg") is None, reason="ffmpeg not installed")

SR = 16000


def _add_source(repo, paths, session, path, *, seq, offset_ms, duration_ms, sr, channels, fmt):
    repo.add_source_file(
        session.id,
        seq=seq,
        path=paths.rel(path),
        sha256=sha256_file(path),
        offset_ms=offset_ms,
        duration_ms=duration_ms,
        sample_rate=sr,
        channels=channels,
        sample_format=fmt,
    )


def _single_source_session(repo, paths, make_session, signal, sr, subtype="FLOAT"):
    """A session whose only source is ``signal`` (replacing make_session's synthetic file)."""
    s = make_session(repo, paths, seconds=len(signal) / sr, sr=sr)
    src = paths.abs(repo.list_source_files(s.id)[0].path)
    src.chmod(0o644)
    sf.write(str(src), signal, sr, subtype=subtype)
    return s


def _measure_wav_loudness(wav, tmp_path):
    x, _ = sf.read(str(wav), dtype="float32")
    raw = tmp_path / "m.f32"
    x.astype("<f4").tofile(raw)
    return preprocess.measure_loudness(raw)


def test_multi_source_offsets_gap_and_outputs(repo, paths, make_session, make_wav, step_ctx, speechlike_regions):
    # source 0: 6 s, 48 kHz stereo 24-bit at offset 0
    s = make_session(repo, paths, seconds=6.0, channels=2, started_at=datetime(2026, 11, 20, 10, 0, 0))
    # source 1: 5 s, 44.1 kHz 32-bit float at offset 9 s -> 3 s hole in between
    src1 = make_wav(paths.source_dir(s.id) / "source_0001.wav", 5.0, sr=44100, kind="speechlike", subtype="FLOAT")
    _add_source(repo, paths, s, src1, seq=1, offset_ms=9000, duration_ms=5000, sr=44100, channels=1, fmt="f32le")
    repo.update_session(s.id, duration_ms=14000)
    ctx = step_ctx(s)

    preprocess.run(ctx)
    work = ctx.work_dir()

    info = sf.info(str(work / "audio16k.wav"))
    assert (info.samplerate, info.channels, info.subtype) == (16000, 1, "PCM_16")
    assert info.frames == 14 * SR
    audio, _ = sf.read(str(work / "audio16k.wav"), dtype="int16")
    assert not audio[int(6.05 * SR) : int(8.95 * SR)].any()  # the hole is exact digital zero
    assert np.abs(audio[: 6 * SR]).max() > 1000 and np.abs(audio[9 * SR :]).max() > 1000

    tm = TimeMap.load(work / "timemap.json")
    pad = ctx.config.preprocess.vad.pad_ms
    expected = [(a, b) for a, b in speechlike_regions(6.0)] + [(a + 9000, b + 9000) for a, b in speechlike_regions(5.0)]
    assert len(tm.spans) == len(expected)
    for span, (a, b) in zip(tm.spans, expected, strict=True):
        assert abs(span.orig_start_ms - max(0, a - pad)) <= 150
        assert abs(span.orig_end_ms - (b + pad)) <= 150
        assert not (6300 < span.orig_start_ms < 9200)  # nothing starts in the hole
    sp = sf.info(str(work / "speech16k.wav"))
    assert sp.samplerate == SR and sp.frames == tm.total_cond_ms() * SR // 1000
    # speech16k is audio16k's spans glued with 200 ms of silence
    speech, _ = sf.read(str(work / "speech16k.wav"), dtype="int16")
    s1 = tm.spans[1]
    a = s1.cond_start_ms * SR // 1000
    o = s1.orig_start_ms * SR // 1000
    assert np.array_equal(speech[a : a + 8000], audio[o : o + 8000])
    gap = speech[tm.spans[0].cond_end_ms * SR // 1000 : s1.cond_start_ms * SR // 1000]
    assert len(gap) == 200 * SR // 1000 and not gap.any()

    assert ctx.progress_values[-1] == 1.0
    assert ctx.progress_values == sorted(ctx.progress_values)
    assert not list(work.glob(".*tmp"))  # temp files cleaned up

    # idempotent: a second run gives identical outputs
    before = {n: (work / n).read_bytes() for n in ("audio16k.wav", "speech16k.wav", "timemap.json")}
    preprocess.run(step_ctx(s))
    assert before == {n: (work / n).read_bytes() for n in before}


def test_float_source_above_full_scale_is_not_clipped(repo, paths, make_session, step_ctx, tmp_path):
    sr = 48000
    t = np.arange(sr * 4) / sr
    hot = (2.0 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)  # +6 dBFS peaks
    s = _single_source_session(repo, paths, make_session, hot, sr)
    ctx = step_ctx(s)
    preprocess.run(ctx)
    y, _ = sf.read(str(ctx.work_dir() / "audio16k.wav"), dtype="int16")
    body = y[SR // 2 : -SR // 2].astype(np.float64)
    assert np.abs(y).max() < 32767
    crest = np.abs(body).max() / np.sqrt(np.mean(body**2))
    assert crest == pytest.approx(np.sqrt(2), rel=0.02)  # still a sine, no flat tops
    assert _measure_wav_loudness(ctx.work_dir() / "audio16k.wav", tmp_path) == pytest.approx(-18.0, abs=1.0)


def test_float_source_without_loudnorm_is_attenuated(repo, paths, make_session, step_ctx, cfg):
    cfg.preprocess.loudnorm = False
    sr = 48000
    t = np.arange(sr * 3) / sr
    hot = (2.0 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
    s = _single_source_session(repo, paths, make_session, hot, sr)
    ctx = step_ctx(s)
    preprocess.run(ctx)
    y, _ = sf.read(str(ctx.work_dir() / "audio16k.wav"), dtype="int16")
    assert np.abs(y).max() == pytest.approx(preprocess.LIMIT_KNEE * 32767, rel=0.01)


def test_loud_transient_goes_through_soft_limiter(repo, paths, make_session, step_ctx):
    sr = 48000
    rng = np.random.default_rng(0)
    quiet = (0.003 * rng.standard_normal(sr * 6)).astype(np.float32)  # ~ -50 dBFS
    quiet[3 * sr : 3 * sr + 200] = 3.0  # +9.5 dBFS click in a float file
    s = _single_source_session(repo, paths, make_session, quiet, sr)
    ctx = step_ctx(s)
    preprocess.run(ctx)
    y, _ = sf.read(str(ctx.work_dir() / "audio16k.wav"), dtype="int16")
    assert np.abs(y).max() <= int(preprocess.LIMIT_CEILING * 32767) + 1


def test_soft_limit_and_gain_helpers():
    x = np.array([0.0, 0.5, -0.5, 0.9, 1.5, -4.0, 100.0], dtype=np.float32)
    y = preprocess.soft_limit(x)
    assert np.array_equal(y[:3], x[:3])
    assert np.all(np.abs(y) <= preprocess.LIMIT_CEILING)
    assert np.all(np.diff(preprocess.soft_limit(np.linspace(0, 5, 100))) >= 0)  # monotonic
    assert preprocess.choose_gain(-38.0, 0.05, loudnorm=True, target_lufs=-18) == pytest.approx(10.0)
    assert preprocess.choose_gain(None, 0.5, loudnorm=True, target_lufs=-18) == 1.0
    g = preprocess.choose_gain(None, 2.0, loudnorm=False, target_lufs=-18)
    assert g == pytest.approx(preprocess.LIMIT_KNEE / 2)
    # a single huge transient caps the gain (at most 6 dB into the limiter)
    g = preprocess.choose_gain(-50.0, 1.0, loudnorm=True, target_lufs=-18)
    assert g == pytest.approx(preprocess.LIMIT_KNEE * preprocess.MAX_LIMITING)


def test_silent_session_gives_empty_timemap(repo, paths, make_session, step_ctx):
    s = make_session(repo, paths, seconds=4.0, kind="silence")
    ctx = step_ctx(s)
    preprocess.run(ctx)
    work = ctx.work_dir()
    assert sf.info(str(work / "audio16k.wav")).frames == 4 * SR
    tm = TimeMap.load(work / "timemap.json")
    assert tm.spans == [] and tm.chunks == []
    assert sf.info(str(work / "speech16k.wav")).frames == 0


def test_missing_source_raises(repo, paths, make_session, step_ctx):
    s = make_session(repo, paths, seconds=1.0)
    p = paths.abs(repo.list_source_files(s.id)[0].path)
    p.chmod(0o644)
    p.unlink()
    with pytest.raises(FileNotFoundError):
        preprocess.run(step_ctx(s))
