"""Chunked FLAC writer: rollover, mono downmix (REC-10), gaps and the manifest."""

from __future__ import annotations

import json

import numpy as np
import pytest
import soundfile as sf

from voicevault.recorder.writer import RecordingWriter, channels_identical

SR = 8000


def tone(seconds: float, ch: int = 2, freq: float = 440.0) -> np.ndarray:
    t = np.arange(round(seconds * SR)) / SR
    a = (0.25 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    return np.repeat(a[:, None], ch, axis=1)


def stereo(seconds: float) -> np.ndarray:
    x = tone(seconds)
    x[:, 1] = tone(seconds, ch=1, freq=660.0)[:, 0]
    return x


def make_writer(tmp_path, **kw) -> RecordingWriter:
    args = dict(
        recording_id="20261127-120000-abcd",
        mode="auto",
        device="Wireless Mic Rx",
        trigger="digital_zero",
        started_at="2026-11-27T12:00:00+09:00",
        sample_rate=SR,
        device_channels=2,
        chunk_seconds=1.0,
        downmix=True,
    )
    args.update(kw)
    return RecordingWriter(tmp_path / "rec", **args)


def manifest(w: RecordingWriter) -> dict:
    return json.loads(w.manifest_path.read_text())


def test_manifest_written_at_creation(tmp_path):
    w = make_writer(tmp_path)
    m = manifest(w)
    assert m["recording_id"] == "20261127-120000-abcd"
    assert m["mode"] == "auto" and m["state"] == "recording" and m["chunks"] == [] and m["gaps"] == []
    assert m["started_at"] == "2026-11-27T12:00:00+09:00"
    assert m["device"] == "Wireless Mic Rx" and m["pid"] > 0


def test_rollover_part_files_and_offsets(tmp_path):
    w = make_writer(tmp_path)
    for _ in range(25):  # 2.5 s in 0.1 s blocks, chunks of 1 s
        w.write(tone(0.1))
    files = sorted(p.name for p in w.dir.iterdir() if p.name.startswith("chunk_"))
    assert files == ["chunk_0000.flac", "chunk_0001.flac", "chunk_0002.flac.part"]
    m = manifest(w)
    assert [c["offset_ms"] for c in m["chunks"]] == [0, 1000, 2000]
    assert [c["duration_ms"] for c in m["chunks"]] == [1000, 1000, None]
    assert m["chunks"][2]["partial"] is True
    w.close("stopped", "stop")
    m = manifest(w)
    assert m["state"] == "stopped" and m["end_reason"] == "stop" and m["ended_at"]
    assert [c["duration_ms"] for c in m["chunks"]] == [1000, 1000, 500]
    assert not list(w.dir.glob("*.part"))
    info = sf.info(str(w.dir / "chunk_0000.flac"))
    assert info.samplerate == SR and info.subtype == "PCM_24" and info.frames == SR


def test_block_spanning_chunk_boundary_is_split(tmp_path):
    w = make_writer(tmp_path)
    w.write(tone(2.5))
    w.close()
    m = manifest(w)
    assert [c["duration_ms"] for c in m["chunks"]] == [1000, 1000, 500]
    data = np.concatenate([sf.read(str(w.dir / c["file"]), dtype="float32")[0] for c in m["chunks"]])
    assert len(data) == round(2.5 * SR)
    assert np.allclose(data, tone(2.5)[:, 0], atol=1e-6)


def test_identical_channels_downmixed_to_mono(tmp_path):
    w = make_writer(tmp_path)
    w.write(tone(0.5))
    w.close()
    info = sf.info(str(w.dir / "chunk_0000.flac"))
    assert info.channels == 1
    assert manifest(w)["channels"] == 1 and manifest(w)["chunks"][0]["channels"] == 1


def test_downmix_off_keeps_channels(tmp_path):
    w = make_writer(tmp_path, downmix=False)
    w.write(tone(0.5))
    w.close()
    assert sf.info(str(w.dir / "chunk_0000.flac")).channels == 2


def test_different_channels_switch_to_stereo_for_the_rest(tmp_path):
    w = make_writer(tmp_path, chunk_seconds=10)
    w.write(tone(0.5))
    w.write(stereo(0.5))
    w.write(tone(0.5))  # identical again: stays stereo (sticky), same chunk
    w.close()
    m = manifest(w)
    assert [c["channels"] for c in m["chunks"]] == [1, 2]
    assert [c["offset_ms"] for c in m["chunks"]] == [0, 500]
    assert [c["duration_ms"] for c in m["chunks"]] == [500, 1000]


def test_channels_identical_helper():
    assert channels_identical(tone(0.1))
    assert not channels_identical(stereo(0.1))
    assert channels_identical(tone(0.1, ch=1))


def test_suspend_resume_records_gap_and_starts_new_chunk(tmp_path):
    w = make_writer(tmp_path, chunk_seconds=10)
    w.write(tone(1.5))
    w.suspend("suspended")
    assert manifest(w)["state"] == "suspended"
    w.resume(4.0)
    w.write(tone(0.5))
    w.suspend("paused")
    assert manifest(w)["state"] == "paused"
    w.resume(1.25)
    w.write(tone(0.25))
    w.close()
    m = manifest(w)
    assert m["gaps"] == [{"start_ms": 1500, "end_ms": 5500}, {"start_ms": 6000, "end_ms": 7250}]
    assert [(c["offset_ms"], c["duration_ms"]) for c in m["chunks"]] == [(0, 1500), (5500, 500), (7250, 250)]
    assert w.audio_seconds == pytest.approx(2.25)
    assert w.position_seconds == pytest.approx(7.5)


def test_resume_without_audio_in_between(tmp_path):
    w = make_writer(tmp_path)
    w.suspend()
    w.resume(2.0)
    w.write(tone(0.5))
    w.close()
    m = manifest(w)
    assert m["gaps"] == [{"start_ms": 0, "end_ms": 2000}]
    assert m["chunks"][0]["offset_ms"] == 2000


def test_existing_directory_is_refused(tmp_path):
    make_writer(tmp_path)
    with pytest.raises(FileExistsError):
        make_writer(tmp_path)
