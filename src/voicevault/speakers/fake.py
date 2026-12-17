"""Deterministic fake diarization for tests and CI (``diarization.pipeline: fake``; design §1, §11.4).

Energy bursts in the audio (frame RMS above about -45 dBFS, gaps < 400 ms merged) become turns
whose labels cycle ``SPEAKER_00``, ``SPEAKER_01``, ... (two speakers unless the count is fixed).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from voicevault.speakers.turns import Turn

FRAME_MS = 20
THRESHOLD_RMS = 10 ** (-45 / 20)
MERGE_GAP_MS = 400
MIN_BURST_MS = 200
DEFAULT_SPEAKERS = 2


def detect_bursts(path: Path) -> list[tuple[int, int]]:
    """``[(start_ms, end_ms)]`` of loud regions, read block-wise (bounded memory)."""
    active: list[bool] = []
    with sf.SoundFile(str(path)) as f:
        frame = max(1, int(f.samplerate * FRAME_MS / 1000))
        for block in f.blocks(blocksize=frame * 500, dtype="float32", always_2d=True):
            mono = block.mean(axis=1)
            n = len(mono) // frame * frame
            if n:
                rms = np.sqrt(np.mean(mono[:n].reshape(-1, frame) ** 2, axis=1))
                active.extend(bool(x) for x in rms > THRESHOLD_RMS)
            if len(mono) > n:  # trailing partial frame (only at EOF since blocksize is a multiple)
                tail = mono[n:]
                active.append(bool(np.sqrt(np.mean(tail**2)) > THRESHOLD_RMS))

    bursts: list[list[int]] = []
    for i, on in enumerate(active):
        if not on:
            continue
        s, e = i * FRAME_MS, (i + 1) * FRAME_MS
        if bursts and s - bursts[-1][1] < MERGE_GAP_MS:
            bursts[-1][1] = e
        else:
            bursts.append([s, e])
    return [(s, e) for s, e in bursts if e - s >= MIN_BURST_MS]


def diarize_file(
    path: Path,
    *,
    num_speakers: int | None = None,
    min_speakers: int | None = None,
    max_speakers: int | None = None,
) -> list[Turn]:
    """Turns alternating between speakers, one per energy burst."""
    n = num_speakers or max(DEFAULT_SPEAKERS, min_speakers or 1)
    if num_speakers is None and max_speakers is not None:
        n = min(n, max_speakers)
    n = max(1, n)
    return [Turn(s, e, f"SPEAKER_{i % n:02d}") for i, (s, e) in enumerate(detect_bursts(path))]
