"""pyannote backend without pyannote/torch installed: output adapter, API-version shims, errors."""

from __future__ import annotations

import json
import sys
import types
from dataclasses import dataclass

import numpy as np
import pytest

from voicevault.speakers import diarize, pyannote_backend
from voicevault.speakers.pyannote_backend import (
    DiarizationError,
    ProgressHook,
    load_pipeline,
    output_to_turns,
    require_token,
    token_kwarg,
)
from voicevault.speakers.turns import Turn

A, B = "SPEAKER_00", "SPEAKER_01"


# --- mimics of pyannote.core / pyannote.audio objects -----------------------------------------------
@dataclass(frozen=True)
class FakeSegment:  # pyannote.core.Segment: seconds
    start: float
    end: float


class FakeAnnotation:  # pyannote.core.Annotation (3.x output)
    def __init__(self, tracks: list[tuple[float, float, str]]):
        self._tracks = tracks

    def itertracks(self, yield_label: bool = False):
        for i, (s, e, lab) in enumerate(self._tracks):
            yield (FakeSegment(s, e), f"t{i}", lab) if yield_label else (FakeSegment(s, e), f"t{i}")


@dataclass
class FakeDiarizeOutput:  # pyannote.audio 4.x DiarizeOutput
    speaker_diarization: FakeAnnotation
    exclusive_speaker_diarization: FakeAnnotation | None = None
    speaker_embeddings: object = None


def test_annotation_3x():
    ann = FakeAnnotation([(1.5, 3.0004, B), (0.0, 1.2346, A), (2.0, 2.0, A)])
    assert output_to_turns(ann) == [Turn(0, 1235, A), Turn(1500, 3000, B)]


def test_diarize_output_4x_prefers_exclusive():
    regular = FakeAnnotation([(0.0, 2.0, A), (1.5, 3.0, B)])
    exclusive = FakeAnnotation([(0.0, 1.5, A), (1.5, 3.0, B)])
    assert output_to_turns(FakeDiarizeOutput(regular, exclusive)) == [Turn(0, 1500, A), Turn(1500, 3000, B)]
    assert output_to_turns(FakeDiarizeOutput(regular)) == [Turn(0, 2000, A), Turn(1500, 3000, B)]


def test_iterable_without_itertracks():
    class PairIter:
        def __iter__(self):
            yield FakeSegment(0.0, 1.0), A
            yield FakeSegment(1.0, 2.0), "t", 7  # (segment, track, label); non-str labels become str

    assert output_to_turns(types.SimpleNamespace(speaker_diarization=PairIter())) == [
        Turn(0, 1000, A),
        Turn(1000, 2000, "7"),
    ]


def test_token_kwarg_detects_api_version():
    def v3(checkpoint_path, hparams_file=None, use_auth_token=None, cache_dir=None): ...
    def v4(checkpoint, revision=None, hparams_file=None, token=None, cache_dir=None): ...
    def unknown(checkpoint, **kwargs): ...

    assert token_kwarg(v3) == "use_auth_token"
    assert token_kwarg(v4) == "token"
    assert token_kwarg(unknown) == "token"


class _Pipe:
    def __init__(self, calls):
        self.calls = calls


def _pipeline_cls(behaviour, *, v3: bool = False):
    calls: list = []

    class P:
        if v3:

            @classmethod
            def from_pretrained(cls, checkpoint_path, hparams_file=None, use_auth_token=None, cache_dir=None):
                calls.append({"name": checkpoint_path, "use_auth_token": use_auth_token})
                return behaviour()

        else:

            @classmethod
            def from_pretrained(cls, checkpoint, revision=None, token=None, cache_dir=None):
                calls.append({"name": checkpoint, "token": token})
                return behaviour()

    P.calls = calls
    return P


def test_load_pipeline_passes_token_by_version():
    p4 = _pipeline_cls(lambda: "ok")
    assert load_pipeline(p4, "pyannote/speaker-diarization-community-1", "hf_x") == "ok"
    assert p4.calls == [{"name": "pyannote/speaker-diarization-community-1", "token": "hf_x"}]
    p3 = _pipeline_cls(lambda: "ok", v3=True)
    load_pipeline(p3, "pyannote/speaker-diarization-3.1", "hf_y")
    assert p3.calls == [{"name": "pyannote/speaker-diarization-3.1", "use_auth_token": "hf_y"}]


def test_load_pipeline_none_means_gated():
    p = _pipeline_cls(lambda: None)
    with pytest.raises(DiarizationError) as ei:
        load_pipeline(p, "pyannote/speaker-diarization-3.1", "hf_x")
    msg = str(ei.value)
    assert "https://huggingface.co/pyannote/speaker-diarization-3.1" in msg
    assert "segmentation-3.0" in msg and "利用条件" in msg


class GatedRepoError(Exception):  # same class name as huggingface_hub.errors.GatedRepoError
    pass


class HTTPErr(Exception):
    def __init__(self, status):
        super().__init__(f"HTTP {status}")
        self.response = types.SimpleNamespace(status_code=status)


class LocalEntryNotFoundError(Exception):
    pass


def _raise(exc):
    def f():
        raise exc

    return f


@pytest.mark.parametrize(
    ("exc", "needle"),
    [
        (GatedRepoError("gated"), "利用条件に同意"),
        (HTTPErr(401), "トークンが無効"),
        (LocalEntryNotFoundError("offline"), "ネットワーク"),
    ],
)
def test_load_pipeline_maps_hub_errors(exc, needle):
    name = "pyannote/speaker-diarization-community-1"
    with pytest.raises(DiarizationError, match=needle) as ei:
        load_pipeline(_pipeline_cls(_raise(exc)), name, "hf_x")
    assert name in str(ei.value)


def test_load_pipeline_maps_chained_errors():
    def f():
        try:
            raise GatedRepoError("inner")
        except GatedRepoError as e:
            raise RuntimeError("wrapped") from e

    with pytest.raises(DiarizationError, match="利用条件"):
        load_pipeline(_pipeline_cls(f), "pyannote/x", "hf")


def test_load_pipeline_other_errors_propagate():
    with pytest.raises(ValueError):
        load_pipeline(_pipeline_cls(_raise(ValueError("bad config"))), "pyannote/x", "hf")


def test_require_token(monkeypatch, tmp_path):
    monkeypatch.setattr(pyannote_backend, "get_secret", lambda name: None)
    with pytest.raises(DiarizationError) as ei:
        require_token("pyannote/speaker-diarization-community-1")
    msg = str(ei.value)
    assert "HF_TOKEN" in msg and "set_secret" in msg and "huggingface.co/settings/tokens" in msg
    # a local pipeline directory needs no token
    assert require_token(str(tmp_path)) is None
    monkeypatch.setattr(pyannote_backend, "get_secret", lambda name: "hf_abc" if name == "hf_token" else None)
    assert require_token("pyannote/x") == "hf_abc"


def test_not_installed_message(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "pyannote", None)
    monkeypatch.setitem(sys.modules, "pyannote.audio", None)
    with pytest.raises(DiarizationError, match="uv sync --extra diarize"):
        pyannote_backend.import_pyannote()


def test_ensure_pipeline_not_installed(cfg, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setitem(sys.modules, "pyannote.audio", None)
    cfg.diarization.pipeline = "pyannote/speaker-diarization-community-1"
    with pytest.raises(DiarizationError, match="uv sync --extra diarize"):
        diarize.ensure_pipeline(cfg)


def test_progress_hook_monotonic_and_safe():
    seen: list[float] = []
    hook = ProgressHook(seen.append)
    hook("segmentation", None, file={}, total=10, completed=0)
    hook("segmentation", None, file={}, total=10, completed=5)
    hook("segmentation", None, file={}, total=10, completed=10)
    hook("unknown_step", None)
    hook("embeddings", None, file={}, total=4, completed=2)
    hook("segmentation", None)  # going backwards is ignored
    hook("discrete_diarization", None)
    assert seen == sorted(seen) and len(seen) == len(set(seen))
    assert seen[-1] == pytest.approx(0.97)

    def boom(_v):
        raise RuntimeError("db locked")

    ProgressHook(boom)("segmentation", None, total=1, completed=1)  # must not raise


# --- full backend run with fake torch / Pipeline ------------------------------------------------------
class FakeTensor:
    def __init__(self, arr):
        self.arr = arr

    def unsqueeze(self, dim):
        return FakeTensor(np.expand_dims(self.arr, dim))

    @property
    def shape(self):
        return self.arr.shape


@dataclass
class FakeDevice:
    type: str

    def __str__(self):
        return self.type


def fake_torch(mps: bool):
    t = types.SimpleNamespace()
    t.device = FakeDevice
    t.from_numpy = FakeTensor
    t.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: mps))
    t.emptied = 0

    def empty_cache():
        t.emptied += 1

    t.mps = types.SimpleNamespace(empty_cache=empty_cache)
    return t


class FakePipeline:
    instances: list[FakePipeline] = []
    fail_on_mps = False

    def __init__(self):
        self.devices: list[str] = []
        self.calls: list[dict] = []
        FakePipeline.instances.append(self)

    @classmethod
    def from_pretrained(cls, checkpoint, revision=None, token=None, cache_dir=None):
        assert token == "hf_test"
        return cls()

    def to(self, device):
        self.devices.append(device.type)
        return self

    def __call__(self, file, hook=None, **kwargs):
        self.calls.append({"file": file, **kwargs})
        hook("segmentation", None, file=file, total=2, completed=2)
        if self.fail_on_mps and self.devices[-1] == "mps":
            raise RuntimeError("MPS backend out of memory")
        hook("embeddings", None, file=file, total=2, completed=2)
        return FakeDiarizeOutput(FakeAnnotation([(0.5, 2.0, A), (3.0, 4.5, B)]))


@pytest.fixture
def fake_backend(monkeypatch):
    FakePipeline.instances = []
    FakePipeline.fail_on_mps = False
    holder = {}

    def install(*, mps: bool):
        torch = fake_torch(mps)
        holder["torch"] = torch
        monkeypatch.setattr(pyannote_backend, "import_pyannote", lambda: (torch, FakePipeline))
        monkeypatch.setattr(pyannote_backend, "get_secret", lambda name: "hf_test")
        return torch

    return install


def test_diarize_file_on_mps_with_counts(fake_backend, make_wav, tmp_path):
    torch = fake_backend(mps=True)
    wav = make_wav(tmp_path / "a.wav", 2.0, sr=16000, channels=2, kind="tone", subtype="PCM_16")
    seen: list[float] = []
    turns = pyannote_backend.diarize_file(
        "pyannote/speaker-diarization-community-1", "auto", wav, {"num_speakers": 2}, progress=seen.append
    )
    assert turns == [Turn(500, 2000, A), Turn(3000, 4500, B)]
    (pipe,) = FakePipeline.instances
    assert pipe.devices == ["mps"]
    call = pipe.calls[0]
    assert call["num_speakers"] == 2 and call["file"]["sample_rate"] == 16000
    assert call["file"]["waveform"].shape == (1, 32000)  # stereo downmixed to (1, n)
    assert call["file"]["waveform"].arr.dtype == np.float32
    assert seen and seen == sorted(seen)
    assert torch.emptied >= 1  # memory released


def test_diarize_file_retries_on_cpu_after_mps_error(fake_backend, make_wav, tmp_path):
    fake_backend(mps=True)
    FakePipeline.fail_on_mps = True
    wav = make_wav(tmp_path / "a.wav", 1.0, sr=16000, subtype="PCM_16")
    turns = pyannote_backend.diarize_file("pyannote/x", "auto", wav, {}, progress=lambda v: None)
    assert len(turns) == 2
    (pipe,) = FakePipeline.instances
    assert pipe.devices == ["mps", "cpu"] and len(pipe.calls) == 2


def test_diarize_file_cpu_error_is_not_retried(fake_backend, make_wav, tmp_path):
    fake_backend(mps=False)
    wav = make_wav(tmp_path / "a.wav", 1.0, sr=16000, subtype="PCM_16")

    def boom(self, file, hook=None, **kw):
        raise RuntimeError("cpu failure")

    FakePipeline.__call__, orig = boom, FakePipeline.__call__
    try:
        with pytest.raises(RuntimeError, match="cpu failure"):
            pyannote_backend.diarize_file("pyannote/x", "auto", wav, {}, progress=lambda v: None)
    finally:
        FakePipeline.__call__ = orig
    assert FakePipeline.instances[0].devices == ["cpu"]


@pytest.mark.parametrize(
    ("pref", "mps", "expected"),
    [("auto", True, "mps"), ("auto", False, "cpu"), ("cpu", True, "cpu"), ("mps", False, "cpu"), ("mps", True, "mps")],
)
def test_select_device(pref, mps, expected):
    assert pyannote_backend.select_device(fake_torch(mps), pref).type == expected


def test_diarize_step_with_pyannote_backend(fake_backend, transcribed, make_ctx, repo, paths, cfg):
    fake_backend(mps=False)
    s = transcribed()
    repo.update_session(s.id, min_speakers=2, max_speakers=3)
    cfg.diarization.pipeline = "pyannote/speaker-diarization-community-1"
    diarize.run(make_ctx(s.id))
    doc = json.loads((paths.work_dir(s.id) / "diarization.json").read_text())
    assert doc == {
        "pipeline": "pyannote/speaker-diarization-community-1",
        "num_speakers": 2,
        "turns": [
            {"start_ms": 500, "end_ms": 2000, "speaker": A},
            {"start_ms": 3000, "end_ms": 4500, "speaker": B},
        ],
    }
    assert FakePipeline.instances[0].calls[0]["min_speakers"] == 2
    assert FakePipeline.instances[0].calls[0]["max_speakers"] == 3
    assert {x.label: x.total_ms for x in repo.list_speakers(s.id)} == {A: 1500, B: 1500}


def test_ensure_pipeline_loads_once(fake_backend, cfg):
    torch = fake_backend(mps=True)
    cfg.diarization.pipeline = "pyannote/speaker-diarization-community-1"
    diarize.ensure_pipeline(cfg)
    assert len(FakePipeline.instances) == 1 and FakePipeline.instances[0].calls == []
    assert torch.emptied >= 1
