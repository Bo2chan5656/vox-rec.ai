"""trim.py on its own: the range check, sample-exact output per format, and the waveform (real ffmpeg)."""

from __future__ import annotations

import subprocess

import numpy as np
import pytest
import soundfile as sf

from voicevault.audio import AudioProbeError, ffmpeg_bin, probe, sha256_file
from voicevault.ingest import trim as trim_mod
from voicevault.ingest.trim import (
    TO_END_MS,
    Trim,
    TrimError,
    check_trim,
    trim_file,
    waveform,
    with_real_duration,
)


def encode(src, dest, *extra, before=()):
    subprocess.run([ffmpeg_bin(), "-v", "error", "-y", *before, "-i", str(src), *extra, str(dest)], check=True)
    return dest


def noise(path, seconds, *, sr=48000, channels=1, subtype="PCM_24", scale=0.5, seed=1):
    """White noise: a cut that is off by one sample does not match."""
    data = np.random.default_rng(seed).uniform(-scale, scale, (round(seconds * sr), channels))
    sf.write(str(path), data, sr, subtype=subtype)
    return path


@pytest.fixture
def out(tmp_path):
    d = tmp_path / "out"
    d.mkdir()
    return d


# --- check_trim ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "trim,duration,expected",
    [
        (Trim(1000, 5000), 10_000, Trim(1000, 5000)),
        (Trim(1000, 99_000), 10_000, Trim(1000, 10_000)),  # limited to the length
        (Trim(1000, TO_END_MS), 10_000, Trim(1000, 10_000)),
        (Trim(0, 10_000), 10_000, None),  # everything
        (Trim(0, 12_000), 10_000, None),
        (Trim(0, 500), 500, None),  # everything, although under a second
        (Trim(9000, 10_000), 10_000, Trim(9000, 10_000)),
        (Trim(5000, 9000), 0, Trim(5000, 9000)),  # unknown length
        (Trim(0, 9000), 0, Trim(0, 9000)),
    ],
)
def test_check_trim(trim, duration, expected):
    assert check_trim(trim, duration) == expected


@pytest.mark.parametrize(
    "trim,duration,message",
    [
        (Trim(-1, 5000), 10_000, "開始位置が正しくありません"),
        (Trim(5000, 5000), 10_000, "終了位置は開始位置より後"),
        (Trim(5000, 4000), 0, "終了位置は開始位置より後"),
        (Trim(10_000, 20_000), 10_000, "00:00:10）を超えています"),
        (Trim(1000, 1999), 10_000, "1 秒以上"),
        (Trim(9500, 20_000), 10_000, "1 秒以上"),  # too short after limiting the end
    ],
)
def test_check_trim_errors(trim, duration, message):
    with pytest.raises(TrimError, match=message):
        check_trim(trim, duration)


# --- trim_file -----------------------------------------------------------------------------------


@pytest.mark.parametrize("sr", [48000, 44100])
@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("subtype,fmt,bits", [("PCM_16", "s16", 16), ("PCM_24", "s32", 24)])
@pytest.mark.parametrize("container", ["wav", "flac"])
def test_integer_sources_are_cut_to_the_sample(tmp_path, out, sr, channels, subtype, fmt, bits, container):
    src = noise(tmp_path / f"録音 1.{container}", 4.0, sr=sr, channels=channels, subtype=subtype)
    before = sha256_file(src)
    dest = trim_file(src, probe(src), Trim(1234, 3210), out)
    assert dest == out / "録音 1.flac"
    info = probe(dest)
    assert (info.codec, info.sample_format, info.bits_per_sample) == ("flac", fmt, bits)
    assert (info.sample_rate, info.channels) == (sr, channels)
    full, _ = sf.read(str(src), dtype="int32", always_2d=True)
    cut, _ = sf.read(str(dest), dtype="int32", always_2d=True)
    np.testing.assert_array_equal(cut, full[round(1234 * sr / 1000) : round(3210 * sr / 1000)])
    assert sha256_file(src) == before


def test_float_above_full_scale_survives(tmp_path, out):
    src = noise(tmp_path / "hot.wav", 3.0, subtype="FLOAT", scale=4.0)
    dest = trim_file(src, probe(src), Trim(500, 2500), out)
    assert dest.name == "hot.wav" and probe(dest).codec == "pcm_f32le"
    full, _ = sf.read(str(src), dtype="float32")
    cut, _ = sf.read(str(dest), dtype="float32")
    assert np.abs(cut).max() > 3.9
    np.testing.assert_array_equal(cut, full[24_000:120_000])


def test_32_bit_integers_become_24_bit(tmp_path, out):
    src = noise(tmp_path / "x.wav", 2.0, subtype="PCM_32")
    dest = trim_file(src, probe(src), Trim(0, 1500), out)
    assert probe(dest).bits_per_sample == 24
    full, _ = sf.read(str(src), dtype="int32")
    cut, _ = sf.read(str(dest), dtype="int32")
    assert len(cut) == 72_000 and np.abs(cut.astype(np.int64) - full[:72_000]).max() <= 256


@pytest.mark.parametrize("channels", [3, 4, 6, 8, 10])
def test_channels_are_never_mixed(tmp_path, out, channels):
    src = noise(tmp_path / "multi.wav", 2.0, channels=channels, sr=16000)
    dest = trim_file(src, probe(src), Trim(500, 1500), out)
    assert dest.suffix == (".flac" if channels <= 8 else ".wav")
    full, _ = sf.read(str(src), dtype="int32")
    cut, _ = sf.read(str(dest), dtype="int32")
    np.testing.assert_array_equal(cut, full[8000:24_000])


def test_mono_wav_with_a_speaker_position_keeps_its_level(tmp_path, out):
    plain = noise(tmp_path / "plain.wav", 2.0)
    src = encode(plain, tmp_path / "fl.wav", "-af", "channelmap=map=0:channel_layout=FL", "-c:a", "pcm_s24le")
    cut, _ = sf.read(str(trim_file(src, probe(src), Trim(0, 1000), out)), dtype="int32")
    np.testing.assert_array_equal(cut, sf.read(str(plain), dtype="int32")[0][:48_000])


def _decoded(path):
    raw = subprocess.run(
        [ffmpeg_bin(), "-v", "error", "-i", str(path), "-map", "0:a:0", "-f", "s16le", "-"],
        check=True,
        capture_output=True,
    ).stdout
    return np.frombuffer(raw, dtype="<i2")


@pytest.mark.parametrize("ext,extra", [("m4a", []), ("mp3", []), ("aac", []), ("webm", ["-c:a", "libopus"])])
def test_compressed_sources_become_16_bit_flac_of_the_decoded_audio(tmp_path, out, ext, extra):
    src = encode(noise(tmp_path / "in.wav", 6.0, subtype="PCM_16"), tmp_path / f"memo.{ext}", *extra)
    dest = trim_file(src, probe(src), Trim(2000, 5000), out)
    info = probe(dest)
    assert (info.codec, info.sample_format, info.duration_ms) == ("flac", "s16", 3000)
    np.testing.assert_array_equal(_decoded(dest), _decoded(src)[96_000:240_000])


def test_video_and_cover_art_are_ignored(tmp_path, out):
    wav = noise(tmp_path / "in.wav", 3.0, subtype="PCM_16")
    mp4 = tmp_path / "meeting.mp4"
    cmd = [ffmpeg_bin(), "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=d=3:s=64x64:r=10", "-i", str(wav)]
    subprocess.run([*cmd, "-c:v", "mpeg4", "-c:a", "aac", str(mp4)], check=True)
    png = tmp_path / "c.png"
    subprocess.run([ffmpeg_bin(), "-v", "error", "-i", str(mp4), "-frames:v", "1", str(png)], check=True)
    mp3 = tmp_path / "song.mp3"
    cmd = [ffmpeg_bin(), "-v", "error", "-i", str(wav), "-i", str(png), "-map", "0", "-map", "1"]
    subprocess.run([*cmd, "-c:v", "copy", "-disposition:v", "attached_pic", str(mp3)], check=True)
    for src in (mp4, mp3):
        dest = trim_file(src, probe(src), Trim(1000, 2500), out)
        assert probe(dest).duration_ms == 1500
        streams = subprocess.run([ffmpeg_bin(), "-i", str(dest)], capture_output=True, text=True).stderr
        assert "Video:" not in streams
        assert waveform(src)[0] == pytest.approx(3000, abs=60)


@pytest.mark.parametrize("subtype", ["PCM_16", "PCM_24", "FLOAT"])
def test_output_is_deterministic_and_carries_no_metadata(tmp_path, out, make_bwf, subtype):
    src = make_bwf(tmp_path / "REC.wav", 3.0, subtype=subtype)
    first = trim_file(src, probe(src), Trim(500, 2000), out)
    digest = sha256_file(first)
    other = tmp_path / "other"
    other.mkdir()
    assert sha256_file(trim_file(src, probe(src), Trim(500, 2000), other)) == digest
    assert b"DJI" not in first.read_bytes() and b"Lavf" not in first.read_bytes()
    assert "origination_date" not in probe(first).tags


def test_a_range_to_the_end_keeps_every_sample(tmp_path, out):
    src = tmp_path / "odd.wav"
    sf.write(str(src), np.linspace(-0.5, 0.5, 96_017), 48000, subtype="PCM_24")  # 2000.35 ms
    info = probe(src)
    dest = trim_file(src, info, check_trim(Trim(500, TO_END_MS), info.duration_ms), out)
    assert sf.info(str(dest)).frames == 96_017 - 24_000


def test_failures_are_japanese_and_leave_nothing(tmp_path, out, monkeypatch):
    src = noise(tmp_path / "a.wav", 2.0)
    info = probe(src)
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"RIFF nonsense")
    with pytest.raises(TrimError, match="切り出せませんでした"):
        trim_file(bad, info, Trim(0, 1000), out)

    def interrupted(cmd, **_):
        (out / "a.flac").write_bytes(b"half")
        raise KeyboardInterrupt

    monkeypatch.setattr(trim_mod.subprocess, "run", interrupted)
    with pytest.raises(KeyboardInterrupt):
        trim_file(src, info, Trim(0, 1000), out)
    assert list(out.iterdir()) == []


# --- waveform ------------------------------------------------------------------------------------


def test_waveform_shows_where_the_sound_is(tmp_path):
    sr = 48000
    t = np.arange(sr) / sr
    tone = np.sin(2 * np.pi * 440 * t)
    src = tmp_path / "steps.wav"
    sf.write(str(src), np.concatenate([0.0 * tone, 0.25 * tone, 0.5 * tone, 0.0 * tone]), sr, subtype="PCM_24")
    duration, peaks = waveform(src, buckets=400)
    assert duration == 4000 and len(peaks) == 400
    assert max(peaks[:95]) < 0.01 and max(peaks[305:]) < 0.01
    assert all(p == pytest.approx(0.25, abs=0.01) for p in peaks[105:195])
    assert all(p == pytest.approx(0.5, abs=0.01) for p in peaks[205:295])


@pytest.mark.parametrize("fine_bins", [16, 1 << 16])
def test_waveform_peaks_match_the_decoded_signal(tmp_path, monkeypatch, fine_bins):
    """Every peak is the maximum of its own part, also after the bins were merged many times."""
    src = noise(tmp_path / "n.wav", 37.0, sr=8000, subtype="FLOAT")
    x = np.abs(sf.read(str(src), dtype="float32")[0])
    monkeypatch.setattr(trim_mod, "_FINE_BINS", fine_bins)
    n = 50
    _, peaks = waveform(src, buckets=n)
    assert len(peaks) == n
    slack = len(x) // n // 8 + 1  # the parts are equal up to one internal bin
    for i, p in enumerate(peaks):
        a, b = i * len(x) // n, (i + 1) * len(x) // n
        assert x[a + slack : b - slack].max() <= p <= x[max(0, a - slack) : b + slack].max()


def test_waveform_clips_and_does_not_add_channels_up(tmp_path, make_wav):
    hot = noise(tmp_path / "hot.wav", 2.0, subtype="FLOAT", scale=4.0)
    assert max(waveform(hot)[1]) == 1.0
    stereo = make_wav(tmp_path / "st.wav", 2.0, channels=2)
    assert max(waveform(stereo)[1]) == pytest.approx(0.25, abs=0.01)
    assert max(waveform(noise(tmp_path / "ten.wav", 1.0, channels=10))[1]) <= 1.0


def test_waveform_of_a_file_shorter_than_the_buckets(tmp_path):
    src = noise(tmp_path / "s.wav", 0.01, sr=8000)
    duration, peaks = waveform(src, buckets=2000)
    assert duration == 10 and len(peaks) == 80
    assert all(0 <= p <= 1 for p in peaks)


def test_waveform_measures_what_ffprobe_does_not_know(tmp_path, monkeypatch):
    src = encode(noise(tmp_path / "in.wav", 5.0), tmp_path / "x.webm", "-c:a", "libopus")
    real = probe(src)
    for probed in (0, 2000, 60_000):
        monkeypatch.setattr(trim_mod, "probe", lambda p, d=probed: trim_mod.replace(real, duration_ms=d))
        duration, peaks = waveform(src)
        assert duration == pytest.approx(5000, abs=30) and len(peaks) == 2000
        assert min(peaks[:1950]) > 0  # sound all the way: nothing is stretched or missing
        info = with_real_duration(src, trim_mod.replace(real, duration_ms=probed))
        assert info.duration_ms == duration


def test_waveform_errors(tmp_path):
    text = tmp_path / "memo.txt"
    text.write_text("hello")
    with pytest.raises((TrimError, AudioProbeError)):
        waveform(text)
    empty = tmp_path / "empty.wav"
    sf.write(str(empty), np.zeros(0), 48000)
    with pytest.raises((TrimError, AudioProbeError)):
        waveform(empty)


def test_abandoned_decoder_is_killed(tmp_path, monkeypatch):
    procs = []
    real = subprocess.Popen

    def spy(*a, **k):
        procs.append(real(*a, **k))
        return procs[-1]

    monkeypatch.setattr(trim_mod.subprocess, "Popen", spy)
    blocks = trim_mod._decode_mono(noise(tmp_path / "long.wav", 120.0), 1)
    next(blocks)
    blocks.close()
    assert procs[-1].returncode is not None
