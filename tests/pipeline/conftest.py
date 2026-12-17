"""Fixtures for the preprocess / VAD / ASR tests (owner: C)."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from voicevault.config import Config
from voicevault.db import Repository
from voicevault.models import Session
from voicevault.paths import Paths
from voicevault.pipeline.context import StepContext


@pytest.fixture
def step_ctx(repo: Repository, paths: Paths, cfg: Config) -> Callable[..., StepContext]:
    """``step_ctx(session)`` -> StepContext; reported progress values go to ``ctx.progress_values``."""

    def _make(session: Session) -> StepContext:
        values: list[float] = []
        ctx = StepContext(
            session=repo.get_session(session.id) or session,
            repo=repo,
            paths=paths,
            config=cfg,
            log=logging.getLogger("voicevault.test.pipeline"),
            progress=values.append,
        )
        ctx.progress_values = values  # type: ignore[attr-defined]
        return ctx

    return _make


@pytest.fixture
def write16k() -> Callable[[Path, np.ndarray], Path]:
    """Write a float signal as a 16 kHz mono PCM16 WAV."""

    def _write(path: Path, x: np.ndarray) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(path), np.clip(x, -1, 1), 16000, subtype="PCM_16")
        return path

    return _write


def dbfs_noise(rng: np.random.Generator, n: int, db: float) -> np.ndarray:
    return rng.normal(0.0, 10 ** (db / 20.0), n)


@pytest.fixture
def realistic_signal() -> Callable[..., tuple[np.ndarray, list[tuple[int, int]], tuple[int, int]]]:
    """DJI-like levels: room noise -66 dBFS, speech bursts at about -36 dBFS RMS, and one stretch
    of exact digital zero (TX off). Returns (signal, speech ranges ms, zero range ms)."""

    def _make(seed: int = 1) -> tuple[np.ndarray, list[tuple[int, int]], tuple[int, int]]:
        sr = 16000
        rng = np.random.default_rng(seed)
        seconds = 40
        x = dbfs_noise(rng, seconds * sr, -66.0)
        speech = [(2000, 5000), (6500, 9000), (15000, 18500), (30000, 34000)]
        for a, b in speech:
            i, j = a * sr // 1000, b * sr // 1000
            t = np.arange(j - i) / sr
            env = 0.6 + 0.4 * np.abs(np.sin(2 * np.pi * 2.0 * t))  # syllable-ish modulation, no full dips
            f0 = 120 + 15 * np.sin(2 * np.pi * 0.5 * t)
            voice = sum(np.sin(2 * np.pi * k * f0 * t) / k for k in range(1, 6))
            sig = env * (0.7 * voice + rng.normal(0.0, 0.5, j - i))
            sig *= 10 ** (-36 / 20.0) / np.sqrt(np.mean(sig**2))
            x[i:j] += sig
        zero = (20000, 27000)
        x[zero[0] * sr // 1000 : zero[1] * sr // 1000] = 0.0
        return x, speech, zero

    return _make
