from __future__ import annotations

import importlib.machinery
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from voicevault.paths import Paths
from voicevault.pipeline import vad
from voicevault.pipeline.vad import detect_speech, postprocess, resolve_backend

TOL_MS = 120


def _close(a: tuple[int, int], b: tuple[int, int], tol: int = TOL_MS) -> bool:
    return abs(a[0] - b[0]) <= tol and abs(a[1] - b[1]) <= tol


def _padded(regions, pad, total):
    return [(max(0, a - pad), min(total, b + pad)) for a, b in regions]


@pytest.fixture
def energy_cfg(cfg):
    cfg.preprocess.vad.backend = "energy"
    return cfg


def test_energy_matches_speechlike_regions(tmp_path, energy_cfg, make_wav, speechlike_regions):
    seconds = 20.0
    wav = make_wav(tmp_path / "a.wav", seconds, sr=16000, kind="speechlike", subtype="PCM_16")
    got = detect_speech(wav, energy_cfg)
    pad = energy_cfg.preprocess.vad.pad_ms
    expected = _padded(speechlike_regions(seconds), pad, int(seconds * 1000))
    assert len(got) == len(expected), (got, expected)
    for g, e in zip(got, expected, strict=True):
        assert _close(g, e), (g, e)


def test_energy_without_padding_is_tight(tmp_path, energy_cfg, make_wav, speechlike_regions):
    energy_cfg.preprocess.vad.pad_ms = 0
    wav = make_wav(tmp_path / "a.wav", 12.0, sr=16000, kind="speechlike", subtype="PCM_16")
    got = detect_speech(wav, energy_cfg)
    expected = speechlike_regions(12.0)
    assert len(got) == len(expected)
    for g, e in zip(got, expected, strict=True):
        assert _close(g, e, 100), (g, e)


def test_energy_realistic_levels_and_digital_zero(tmp_path, energy_cfg, write16k, realistic_signal):
    x, speech, zero = realistic_signal()
    wav = write16k(tmp_path / "r.wav", x)
    got = detect_speech(wav, energy_cfg)
    pad = energy_cfg.preprocess.vad.pad_ms
    expected = _padded(speech, pad, 40000)
    assert len(got) == len(expected), (got, expected)
    for g, e in zip(got, expected, strict=True):
        assert _close(g, e, 150), (g, e)
    # nothing inside the TX-off stretch
    for a, b in got:
        assert b <= zero[0] + pad or a >= zero[1] - pad


def test_energy_silence_and_noise_only(tmp_path, energy_cfg, write16k, make_wav):
    zero = make_wav(tmp_path / "z.wav", 5.0, sr=16000, kind="silence", subtype="PCM_16")
    assert detect_speech(zero, energy_cfg) == []
    rng = np.random.default_rng(3)
    noise = write16k(tmp_path / "n.wav", rng.normal(0, 10 ** (-66 / 20), 16000 * 10))
    assert detect_speech(noise, energy_cfg) == []


def test_energy_continuous_tone_is_speech(tmp_path, energy_cfg, make_wav):
    """No pauses at all (e.g. one long utterance): the capped floor still detects it."""
    wav = make_wav(tmp_path / "t.wav", 5.0, sr=16000, kind="tone", subtype="PCM_16")
    assert detect_speech(wav, energy_cfg) == [(0, 5000)]


def test_energy_rejects_wrong_format(tmp_path, energy_cfg, make_wav):
    wav = make_wav(tmp_path / "x.wav", 1.0, sr=48000)
    with pytest.raises(ValueError):
        detect_speech(wav, energy_cfg)


def test_postprocess_rules():
    fm = 10.0
    frames = np.zeros(300, dtype=bool)
    frames[10:20] = True  # 100 ms burst -> dropped (min_speech 250)
    frames[50:100] = True  # 500 ms
    frames[105:150] = True  # 50 ms pause -> merged with previous
    frames[250:290] = True  # separate
    got = postprocess(frames, frame_ms=fm, total_ms=3000, min_speech_ms=250, min_silence_ms=600, pad_ms=0)
    # 100..200 ms burst is closer than 600 ms to 500 ms -> merged, so the short burst survives as part of it
    assert got == [(100, 1500), (2500, 2900)]
    got = postprocess(frames, frame_ms=fm, total_ms=3000, min_speech_ms=250, min_silence_ms=200, pad_ms=0)
    assert got == [(500, 1500), (2500, 2900)]
    got = postprocess(frames, frame_ms=fm, total_ms=2950, min_speech_ms=250, min_silence_ms=200, pad_ms=100)
    assert got == [(400, 1600), (2400, 2950)]


# --- silero (with a fake onnxruntime: no extra installed, no weights) ------------------------


class _FakeInput:
    def __init__(self, name, shape):
        self.name = name
        self.shape = shape


def _fake_ort(mode: str, calls: list) -> types.ModuleType:
    mod = types.ModuleType("onnxruntime")
    mod.__spec__ = importlib.machinery.ModuleSpec("onnxruntime", None)

    class SessionOptions:
        pass

    class InferenceSession:
        def __init__(self, path, providers=None, sess_options=None):
            self.path = path

        def get_inputs(self):
            if mode == "v5":
                return [_FakeInput("input", [None, None]), _FakeInput("state", [2, None, 128]), _FakeInput("sr", [])]
            return [_FakeInput("input", [None, 576]), _FakeInput("h", [1, 1, 128]), _FakeInput("c", [1, 1, 128])]

        def run(self, _out, feed):
            x = feed["input"]
            calls.append(x.shape)
            rms = np.sqrt(np.mean(x[:, -512:] ** 2, axis=1))
            prob = (rms > 0.01).astype(np.float32)[:, None]
            if mode == "v5":
                return [prob, feed["state"]]
            return [prob, feed["h"], feed["c"]]

    mod.SessionOptions = SessionOptions
    mod.InferenceSession = InferenceSession
    return mod


@pytest.mark.parametrize("mode", ["v5", "batched"])
def test_silero_with_fake_runtime(tmp_path, cfg, make_wav, speechlike_regions, monkeypatch, mode):
    calls: list = []
    monkeypatch.setitem(sys.modules, "onnxruntime", _fake_ort(mode, calls))
    monkeypatch.setattr(vad, "_faster_whisper_vad_onnx", lambda: None)
    model = Paths.from_config(cfg).models / "vad" / "silero_vad.onnx"
    model.parent.mkdir(parents=True, exist_ok=True)
    model.write_bytes(b"fake")
    cfg.preprocess.vad.backend = "silero"
    wav = make_wav(tmp_path / "a.wav", 10.0, sr=16000, kind="speechlike", subtype="PCM_16")
    got = detect_speech(wav, cfg)
    expected = _padded(speechlike_regions(10.0), cfg.preprocess.vad.pad_ms, 10000)
    assert len(got) == len(expected)
    for g, e in zip(got, expected, strict=True):
        assert _close(g, e, 150), (g, e)
    if mode == "v5":
        assert calls and all(s == (1, 576) for s in calls)
    else:
        assert calls and all(s[1] == 576 for s in calls)


def test_auto_never_downloads(cfg, monkeypatch):
    monkeypatch.setattr(vad, "_faster_whisper_vad_onnx", lambda: None)

    def boom(*a, **k):
        raise AssertionError("must not download")

    monkeypatch.setattr(vad, "_download", boom)
    cfg.preprocess.vad.backend = "auto"
    monkeypatch.setattr(vad, "_onnxruntime_available", lambda: True)
    assert resolve_backend(cfg) == "energy"  # runtime present but no model on disk
    monkeypatch.setattr(vad, "_onnxruntime_available", lambda: False)
    assert resolve_backend(cfg) == "energy"


def test_auto_uses_bundled_model(cfg, monkeypatch, tmp_path):
    onnx = tmp_path / "silero_vad_v6.onnx"
    onnx.write_bytes(b"x")
    monkeypatch.setattr(vad, "_faster_whisper_vad_onnx", lambda: onnx)
    monkeypatch.setattr(vad, "_onnxruntime_available", lambda: True)
    cfg.preprocess.vad.backend = "auto"
    assert resolve_backend(cfg) == "silero"
    assert vad.silero_model_path(cfg) == onnx


def test_explicit_silero_downloads_and_requires_runtime(cfg, monkeypatch):
    monkeypatch.setattr(vad, "_faster_whisper_vad_onnx", lambda: None)
    got: list[Path] = []
    monkeypatch.setattr(vad, "_download", lambda url, dest: got.append(dest))
    p = vad.silero_model_path(cfg, download=True)
    assert got == [Paths.from_config(cfg).models / "vad" / "silero_vad.onnx"] and p == got[0]
    cfg.preprocess.vad.backend = "silero"
    monkeypatch.setattr(vad, "_onnxruntime_available", lambda: False)
    with pytest.raises(RuntimeError, match="onnxruntime"):
        resolve_backend(cfg)
