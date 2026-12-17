from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

from voicevault.paths import Paths
from voicevault.pipeline.asr import base, models
from voicevault.pipeline.asr.base import AsrSegment, get_engine, select_engine_name
from voicevault.pipeline.asr.fake import FakeEngine
from voicevault.pipeline.asr.faster_whisper import FasterWhisperEngine, resolve_device
from voicevault.pipeline.asr.whisper_cpp import WhisperCppEngine


def _model_file(cfg) -> Path:
    p = Paths.from_config(cfg).models / "whisper" / cfg.asr.whisper_cpp.model_file
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"ggml")
    return p


def _which(found: bool):
    return lambda name: f"/opt/homebrew/bin/{name}" if found else None


@pytest.fixture
def auto_cfg(cfg):
    cfg.asr.engine = "auto"
    return cfg


def test_fake_engine(cfg, tmp_path, make_wav):
    eng = get_engine(cfg)
    assert isinstance(eng, FakeEngine) and eng.name == "fake"
    wav = make_wav(tmp_path / "a.wav", 7.0, sr=16000, subtype="PCM_16")
    segs = eng.transcribe(wav, language="ja", initial_prompt=None)
    assert [s.text for s in segs] == ["テスト発話です（1）", "テスト発話です（2）", "テスト発話です（3）"]
    assert segs[-1].end_ms == 7000
    assert "".join(w.text for w in segs[0].words) == segs[0].text
    assert all(isinstance(s, AsrSegment) for s in segs)
    # deterministic: a fresh engine gives the same output
    assert FakeEngine().transcribe(wav, language="ja", initial_prompt=None) == segs


def test_auto_prefers_whisper_cpp(auto_cfg, monkeypatch):
    model = _model_file(auto_cfg)
    monkeypatch.setattr(base, "which", _which(True))
    monkeypatch.setattr(base, "faster_whisper_available", lambda: True)
    eng = get_engine(auto_cfg)
    assert isinstance(eng, WhisperCppEngine)
    assert eng.model_path == model and eng.binary == "/opt/homebrew/bin/whisper-cli"


def test_auto_falls_back_to_faster_whisper(auto_cfg, monkeypatch):
    monkeypatch.setattr(base, "which", _which(True))  # binary present but no model file
    monkeypatch.setattr(base, "faster_whisper_available", lambda: True)
    assert select_engine_name(auto_cfg) == "faster_whisper"
    eng = get_engine(auto_cfg)
    assert isinstance(eng, FasterWhisperEngine)
    assert eng.model_name == auto_cfg.asr.faster_whisper.model


def test_auto_without_any_engine_raises_hint(auto_cfg, monkeypatch):
    _model_file(auto_cfg)
    monkeypatch.setattr(base, "which", _which(False))
    monkeypatch.setattr(base, "faster_whisper_available", lambda: False)
    with pytest.raises(RuntimeError) as ei:
        get_engine(auto_cfg)
    msg = str(ei.value)
    assert "voicevault doctor" in msg and "voicevault models pull asr" in msg and "brew install whisper-cpp" in msg


def test_explicit_engines_report_missing_pieces(cfg, monkeypatch):
    cfg.asr.engine = "whisper_cpp"
    monkeypatch.setattr(base, "which", _which(False))
    with pytest.raises(RuntimeError, match="brew install whisper-cpp"):
        get_engine(cfg)
    monkeypatch.setattr(base, "which", _which(True))
    with pytest.raises(RuntimeError, match="models pull asr"):
        get_engine(cfg)
    cfg.asr.engine = "faster_whisper"
    monkeypatch.setattr(base, "faster_whisper_available", lambda: False)
    with pytest.raises(RuntimeError, match="faster-whisper"):
        get_engine(cfg)


def test_resolve_device_auto(monkeypatch):
    from voicevault.pipeline.asr import faster_whisper as fw

    monkeypatch.setattr(fw, "_cuda_available", lambda: False)
    assert resolve_device("auto", "auto") == ("cpu", "int8")
    monkeypatch.setattr(fw, "_cuda_available", lambda: True)
    assert resolve_device("auto", "auto") == ("cuda", "float16")
    assert resolve_device("cpu", "float32") == ("cpu", "float32")


def test_faster_whisper_engine_with_stub_module(monkeypatch, tmp_path):
    created: list = []

    class W:
        def __init__(self, word, start, end, probability):
            self.word, self.start, self.end, self.probability = word, start, end, probability

    class Seg:
        def __init__(self):
            self.start, self.end, self.text, self.avg_logprob = 1.0, 2.0, " こんにちは", -0.2
            self.words = [W("こんにち", 1.0, 1.6, 0.8), W("は", 1.6, 2.0, 0.6)]

    class WhisperModel:
        def __init__(self, name, device, compute_type):
            created.append((name, device, compute_type))

        def transcribe(self, path, **kw):
            created.append(kw)
            return iter([Seg()]), None

    mod = types.ModuleType("faster_whisper")
    mod.WhisperModel = WhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", mod)
    eng = FasterWhisperEngine(model="kotoba-tech/kotoba-whisper-v2.0-faster", device="cpu", compute_type="int8")
    segs = eng.transcribe(tmp_path / "x.wav", language="ja", initial_prompt="")
    assert created[0] == ("kotoba-tech/kotoba-whisper-v2.0-faster", "cpu", "int8")
    kw = created[1]
    assert kw["word_timestamps"] is True and kw["vad_filter"] is False
    assert kw["condition_on_previous_text"] is False and kw["initial_prompt"] is None and kw["language"] == "ja"
    assert segs[0].text == "こんにちは" and (segs[0].start_ms, segs[0].end_ms) == (1000, 2000)
    assert [(w.text, w.start_ms, w.end_ms) for w in segs[0].words] == [("こんにち", 1000, 1600), ("は", 1600, 2000)]
    assert segs[0].confidence == pytest.approx(0.7)
    eng.close()
    assert eng._model is None


# --- models.py ----------------------------------------------------------------------------


def test_resolve_whisper_cpp_model(cfg, tmp_path):
    assert models.resolve_whisper_cpp_model(cfg) is None
    p = _model_file(cfg)
    assert models.resolve_whisper_cpp_model(cfg) == p
    explicit = tmp_path / "my.bin"
    cfg.asr.whisper_cpp.model_path = explicit
    assert models.resolve_whisper_cpp_model(cfg) is None  # explicit path wins even if missing
    explicit.write_bytes(b"x")
    assert models.resolve_whisper_cpp_model(cfg) == explicit


def test_ensure_asr_model(cfg, monkeypatch):
    assert models.ensure_asr_model(cfg) == "fake"
    cfg.asr.engine = "whisper_cpp"
    with pytest.raises(FileNotFoundError, match="models pull asr"):
        models.ensure_asr_model(cfg, download=False)
    calls: list = []

    def fake_download(repo_id, filename, local_dir):
        calls.append((repo_id, filename, local_dir))
        p = Path(local_dir) / filename
        p.write_bytes(b"ggml")
        return str(p)

    hub = types.ModuleType("huggingface_hub")
    hub.hf_hub_download = fake_download
    hub.snapshot_download = lambda repo_id: calls.append(("snapshot", repo_id))
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    got = models.ensure_asr_model(cfg)
    wdir = Paths.from_config(cfg).models / "whisper"
    assert calls == [("kotoba-tech/kotoba-whisper-v2.0-ggml", "ggml-kotoba-whisper-v2.0-q5_0.bin", str(wdir))]
    assert got == str(wdir / "ggml-kotoba-whisper-v2.0-q5_0.bin")
    assert models.ensure_asr_model(cfg, download=False) == got  # now on disk, no second download
    assert len(calls) == 1
    cfg.asr.engine = "faster_whisper"
    assert models.ensure_asr_model(cfg, download=False) == "kotoba-tech/kotoba-whisper-v2.0-faster"
    assert models.ensure_asr_model(cfg) == "kotoba-tech/kotoba-whisper-v2.0-faster"
    assert calls[-1] == ("snapshot", "kotoba-tech/kotoba-whisper-v2.0-faster")
