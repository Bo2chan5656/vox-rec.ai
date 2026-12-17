"""faster-whisper engine (CTranslate2) for NVIDIA / CPU environments (owner: C; ASR-04).

``faster_whisper`` is an optional extra (``faster``) and is imported lazily.
"""

from __future__ import annotations

import gc
import logging
import math
from pathlib import Path
from typing import Any

from voicevault.pipeline.asr.base import AsrSegment, AsrWord

log = logging.getLogger("voicevault.asr.faster_whisper")


def _cuda_available() -> bool:
    try:
        import ctranslate2  # type: ignore[import-not-found]

        return ctranslate2.get_cuda_device_count() > 0
    except Exception:  # noqa: BLE001 - any failure means no CUDA
        return False


def resolve_device(device: str, compute_type: str) -> tuple[str, str]:
    """``auto`` -> cuda/float16 when CUDA is available, else cpu/int8."""
    if device == "auto":
        device = "cuda" if _cuda_available() else "cpu"
    if compute_type == "auto":
        compute_type = "float16" if device == "cuda" else "int8"
    return device, compute_type


def _ms(seconds: float | None) -> int:
    return int(round((seconds or 0.0) * 1000))


class FasterWhisperEngine:
    name = "faster_whisper"

    def __init__(self, *, model: str, device: str = "auto", compute_type: str = "auto") -> None:
        self.model_name = model
        self.device, self.compute_type = resolve_device(device, compute_type)
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            from faster_whisper import WhisperModel  # type: ignore[import-not-found]

            log.info("loading faster-whisper model %s (%s/%s)", self.model_name, self.device, self.compute_type)
            self._model = WhisperModel(self.model_name, device=self.device, compute_type=self.compute_type)
        return self._model

    def transcribe(
        self, wav_path: Path, *, language: str = "ja", initial_prompt: str | None = None
    ) -> list[AsrSegment]:
        model = self._load()
        segments, _info = model.transcribe(
            str(wav_path),
            language=language or None,
            initial_prompt=initial_prompt or None,
            word_timestamps=True,
            vad_filter=False,
            condition_on_previous_text=False,
        )
        out: list[AsrSegment] = []
        for seg in segments:
            text = (seg.text or "").strip()
            if not text:
                continue
            words = [
                AsrWord(start_ms=_ms(w.start), end_ms=_ms(w.end), text=w.word, p=float(w.probability))
                for w in (seg.words or [])
                if (w.word or "").strip()
            ]
            if words:
                conf: float | None = sum(w.p for w in words if w.p is not None) / len(words)
            elif getattr(seg, "avg_logprob", None) is not None:
                conf = math.exp(float(seg.avg_logprob))
            else:
                conf = None
            out.append(
                AsrSegment(start_ms=_ms(seg.start), end_ms=_ms(seg.end), text=text, confidence=conf, words=words)
            )
        return out

    def close(self) -> None:
        """Free the model (JOB-04: one model at a time)."""
        self._model = None
        gc.collect()
