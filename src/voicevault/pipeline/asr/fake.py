"""Deterministic fake ASR engine for tests and CI (design §1, §11.4)."""

from __future__ import annotations

from pathlib import Path

import soundfile as sf

from voicevault.pipeline.asr.base import AsrSegment, AsrWord

SEGMENT_MS = 3000  # one placeholder segment per this much audio
MIN_SEGMENT_MS = 300


class FakeEngine:
    """Emits 「テスト発話です（n）」 segments spread over the file, with per-character words.

    ``n`` counts up across calls on the same instance, so consecutive chunks do not produce
    identical (and thus filtered) text.
    """

    name = "fake"
    model_name = "fake"

    def __init__(self) -> None:
        self._n = 0
        self.calls: list[Path] = []

    def transcribe(
        self, wav_path: Path, *, language: str = "ja", initial_prompt: str | None = None
    ) -> list[AsrSegment]:
        self.calls.append(Path(wav_path))
        info = sf.info(str(wav_path))
        total_ms = int(info.frames * 1000 // info.samplerate) if info.samplerate else 0
        out: list[AsrSegment] = []
        t = 0
        while total_ms - t >= MIN_SEGMENT_MS:
            end = min(t + SEGMENT_MS, total_ms)
            self._n += 1
            text = f"テスト発話です（{self._n}）"
            step = (end - t) / len(text)
            words = [
                AsrWord(start_ms=t + int(i * step), end_ms=t + int((i + 1) * step), text=ch, p=0.9)
                for i, ch in enumerate(text)
            ]
            out.append(AsrSegment(start_ms=t, end_ms=end, text=text, confidence=0.9, words=words))
            t = end
        return out

    def close(self) -> None:
        return None
