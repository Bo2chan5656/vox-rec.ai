"""Step ``diarize``: pyannote (or fake) -> work/diarization.json (owner: D1; design §6.2, §9).

Input is ``work/audio16k.wav`` (the full session timeline, 16 kHz mono, written by preprocess), so
turn times are already on the session axis. The pipeline comes from ``diarization.pipeline``:
``"fake"`` is the deterministic test implementation, anything else is a pyannote pipeline
(Hugging Face id or local path).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from voicevault.speakers.turns import (
    DIARIZATION_FILE,
    normalize_turns,
    speaker_labels,
    speaker_totals,
    write_diarization,
)

if TYPE_CHECKING:
    from voicevault.config import Config, DiarizationConfig
    from voicevault.models import Session
    from voicevault.pipeline.context import StepContext

AUDIO_FILE = "audio16k.wav"
FAKE_PIPELINE = "fake"


@dataclass(frozen=True)
class SpeakerCounts:
    num_speakers: int | None = None
    min_speakers: int | None = None
    max_speakers: int | None = None

    def kwargs(self) -> dict[str, int]:
        """Keyword arguments for the pipeline call (a fixed count excludes min/max)."""
        if self.num_speakers is not None:
            return {"num_speakers": self.num_speakers}
        out: dict[str, int] = {}
        if self.min_speakers is not None:
            out["min_speakers"] = self.min_speakers
        if self.max_speakers is not None:
            out["max_speakers"] = self.max_speakers
        return out


def resolve_speaker_counts(session: Session, dcfg: DiarizationConfig) -> SpeakerCounts:
    """Session values override the config (SPK-05). ``num_speakers: auto`` in the config is None.

    If min > max after merging, the value the session set wins (the other is clamped to it).
    """
    num = session.num_speakers
    if num is None and dcfg.num_speakers != "auto":
        num = int(dcfg.num_speakers)
    if num is not None:
        return SpeakerCounts(num_speakers=num)
    lo = session.min_speakers if session.min_speakers is not None else dcfg.min_speakers
    hi = session.max_speakers if session.max_speakers is not None else dcfg.max_speakers
    if lo is not None and hi is not None and lo > hi:
        if session.max_speakers is not None and session.min_speakers is None:
            lo = hi
        else:
            hi = lo
    return SpeakerCounts(min_speakers=lo, max_speakers=hi)


def run(ctx: StepContext) -> None:
    """audio16k.wav -> diarization.json (atomic) -> speakers table (display names kept)."""
    sid = ctx.session.id
    work = ctx.work_dir()
    audio = work / AUDIO_FILE
    if not audio.exists():
        raise FileNotFoundError(f"前処理済みの音声（{audio}）がありません。先に前処理を実行してください。")
    dcfg = ctx.config.diarization
    counts = resolve_speaker_counts(ctx.session, dcfg)
    name = dcfg.pipeline
    ctx.progress(0.0)
    if name == FAKE_PIPELINE:
        from voicevault.speakers import fake

        turns = fake.diarize_file(audio, **counts.kwargs())
    else:
        from voicevault.speakers import pyannote_backend

        turns = pyannote_backend.diarize_file(
            name, dcfg.device, audio, counts.kwargs(), progress=ctx.progress, logger=ctx.log
        )
    turns = normalize_turns(turns)
    write_diarization(work / DIARIZATION_FILE, name, turns)
    with ctx.repo.transaction():
        ctx.repo.clear_speaker_merges(sid)  # the labels may mean other people now (design §21)
        ctx.repo.upsert_speakers(sid, speaker_totals(turns))
    ctx.log.info(
        "diarize: session %s, pipeline %s, %d turns, %d speakers", sid, name, len(turns), len(speaker_labels(turns))
    )
    ctx.progress(1.0)


def ensure_pipeline(cfg: Config) -> None:
    """Check the HF token / license acceptance and download the weights (loads the pipeline once).

    No-op for the fake pipeline. Raises ``pyannote_backend.DiarizationError`` with a Japanese
    message when the extra is missing, the token is missing, or the gated terms are not accepted.
    """
    name = cfg.diarization.pipeline
    if name == FAKE_PIPELINE:
        return
    from voicevault.speakers import pyannote_backend

    pyannote_backend.ensure_pipeline(name)
