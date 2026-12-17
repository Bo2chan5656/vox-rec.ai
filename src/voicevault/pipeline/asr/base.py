"""ASR engine interface and engine selection (owner: C; ASR-01, ASR-04).

Engines transcribe one 16 kHz mono WAV and return segments whose times are relative to that
file. Mapping to the session timeline is done by ``pipeline.transcribe``.
"""

from __future__ import annotations

import importlib.util
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from voicevault.system import which

if TYPE_CHECKING:
    from voicevault.config import Config


@dataclass
class AsrWord:
    start_ms: int
    end_ms: int
    text: str
    p: float | None = None


@dataclass
class AsrSegment:
    start_ms: int
    end_ms: int
    text: str
    confidence: float | None = None
    words: list[AsrWord] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> AsrSegment:
        return cls(
            start_ms=int(d["start_ms"]),
            end_ms=int(d["end_ms"]),
            text=str(d.get("text", "")),
            confidence=None if d.get("confidence") is None else float(d["confidence"]),
            words=[
                AsrWord(
                    start_ms=int(w["start_ms"]),
                    end_ms=int(w["end_ms"]),
                    text=str(w.get("text", "")),
                    p=None if w.get("p") is None else float(w["p"]),
                )
                for w in d.get("words") or []
            ],
        )


@runtime_checkable
class ASREngine(Protocol):
    name: str
    model_name: str

    def transcribe(self, wav_path: Path, *, language: str, initial_prompt: str | None) -> list[AsrSegment]: ...

    def close(self) -> None: ...


NO_ENGINE_HINT = (
    "文字起こしエンジンが見つかりません。`voicevault doctor` で状態を確認し、"
    "`brew install whisper-cpp` と `voicevault models pull asr` でモデルを用意してください"
    "（NVIDIA・CPU 環境では `uv sync --extra faster` で faster-whisper も使えます）。"
)


def faster_whisper_available() -> bool:
    """True if the ``faster_whisper`` package is installed (checked without importing it)."""
    try:
        return importlib.util.find_spec("faster_whisper") is not None
    except (ImportError, ValueError):
        return False


def _make_whisper_cpp(cfg: Config) -> ASREngine:
    from voicevault.pipeline.asr.models import resolve_whisper_cpp_model
    from voicevault.pipeline.asr.whisper_cpp import WhisperCppEngine

    wc = cfg.asr.whisper_cpp
    binary = which(wc.binary)
    if binary is None:
        raise RuntimeError(
            f"whisper.cpp の実行ファイル（{wc.binary}）が見つかりません。"
            "`brew install whisper-cpp` でインストールし、`voicevault doctor` で確認してください。"
        )
    model = resolve_whisper_cpp_model(cfg)
    if model is None:
        raise RuntimeError(
            f"whisper.cpp のモデル（{wc.model_file}）が見つかりません。"
            "`voicevault models pull asr` でダウンロードしてください。"
        )
    return WhisperCppEngine(binary=binary, model_path=model, threads=wc.threads, extra_args=list(wc.extra_args))


def _make_faster_whisper(cfg: Config) -> ASREngine:
    if not faster_whisper_available():
        raise RuntimeError(
            "faster-whisper がインストールされていません。`uv sync --extra faster` でインストールするか、"
            "asr.engine を whisper_cpp にしてください（`voicevault doctor` で確認できます）。"
        )
    from voicevault.pipeline.asr.faster_whisper import FasterWhisperEngine

    fw = cfg.asr.faster_whisper
    return FasterWhisperEngine(model=fw.model, device=fw.device, compute_type=fw.compute_type)


def select_engine_name(cfg: Config) -> str:
    """The engine ``get_engine`` would use: whisper_cpp | faster_whisper | fake. Raises RuntimeError if none."""
    from voicevault.pipeline.asr.models import resolve_whisper_cpp_model

    engine = cfg.asr.engine
    if engine != "auto":
        return engine
    if which(cfg.asr.whisper_cpp.binary) and resolve_whisper_cpp_model(cfg) is not None:
        return "whisper_cpp"
    if faster_whisper_available():
        return "faster_whisper"
    raise RuntimeError(NO_ENGINE_HINT)


def get_engine(cfg: Config) -> ASREngine:
    """Create the configured engine (cheap: heavy models load on first ``transcribe``)."""
    name = select_engine_name(cfg)
    if name == "fake":
        from voicevault.pipeline.asr.fake import FakeEngine

        return FakeEngine()
    if name == "whisper_cpp":
        return _make_whisper_cpp(cfg)
    if name == "faster_whisper":
        return _make_faster_whisper(cfg)
    raise RuntimeError(f"未知の文字起こしエンジンです: {name}")
