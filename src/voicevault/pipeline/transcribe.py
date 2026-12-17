"""Step ``transcribe``: chunked, resumable ASR -> work/asr.json (owner: C; design §6.2, ASR-01〜05).

For each TimeMap chunk, the chunk is cut out of ``speech16k.wav`` and transcribed. Its times are
shifted by the chunk's ``cond_start_ms`` and mapped back to the session timeline, then stored in
``work/asr/chunk_NNNN.json``. A chunk file is reused (ASR-02 resume) only if it was made by the
same engine/model/language/prompt for the same chunk spans. Finally all chunks are merged,
filtered (ASR-05) and written to ``work/asr.json``.
"""

from __future__ import annotations

import bisect
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import soundfile as sf

from voicevault.paths import atomic_write_json
from voicevault.pipeline.asr.base import AsrSegment, AsrWord
from voicevault.timemap import Chunk, TimeMap

if TYPE_CHECKING:
    from voicevault.pipeline.asr.base import ASREngine
    from voicevault.pipeline.context import StepContext

SR = 16000
CHUNK_VERSION = 1


def chunk_path(work: Path, index: int) -> Path:
    return work / "asr" / f"chunk_{index:04d}.json"


def _spans_key(tm: TimeMap, chunk: Chunk) -> str:
    spans = [[s.cond_start_ms, s.orig_start_ms, s.duration_ms] for s in tm.spans_in_chunk(chunk)]
    return hashlib.sha256(json.dumps(spans).encode()).hexdigest()[:16]


class _Mapper:
    """Condensed -> original time mapping. Starts in a gap snap forward to the next span's start;
    ends (and everything else) use :meth:`TimeMap.to_original` (previous span's end)."""

    def __init__(self, tm: TimeMap) -> None:
        self.tm = tm
        self.starts = [s.cond_start_ms for s in tm.spans]

    def start(self, cond_ms: int) -> int:
        i = bisect.bisect_right(self.starts, cond_ms) - 1
        if i >= 0 and cond_ms >= self.tm.spans[i].cond_end_ms and i + 1 < len(self.tm.spans):
            return self.tm.spans[i + 1].orig_start_ms
        return self.tm.to_original(cond_ms)

    def end(self, cond_ms: int) -> int:
        return self.tm.to_original(cond_ms)


def map_segments(segs: list[AsrSegment], tm: TimeMap, chunk: Chunk) -> list[AsrSegment]:
    """Chunk-relative engine output -> original session timeline."""
    m = _Mapper(tm)
    lo, hi = chunk.cond_start_ms, chunk.cond_end_ms

    def cond(t: int) -> int:
        return min(max(lo + int(t), lo), hi)

    out: list[AsrSegment] = []
    for seg in segs:
        s = m.start(cond(seg.start_ms))
        e = max(s, m.end(cond(max(seg.end_ms, seg.start_ms))))
        words: list[AsrWord] = []
        prev = s
        for w in seg.words:
            ws = min(max(m.start(cond(w.start_ms)), prev, s), e)
            we = min(max(m.end(cond(max(w.end_ms, w.start_ms))), ws), e)
            words.append(AsrWord(start_ms=ws, end_ms=we, text=w.text, p=w.p))
            prev = ws
        out.append(AsrSegment(start_ms=s, end_ms=e, text=seg.text, confidence=seg.confidence, words=words))
    return out


def _slice_chunk(speech: Path, chunk: Chunk, dest: Path) -> None:
    a = chunk.cond_start_ms * SR // 1000
    b = chunk.cond_end_ms * SR // 1000
    with (
        sf.SoundFile(str(speech), "r") as src,
        sf.SoundFile(str(dest), "w", samplerate=SR, channels=1, subtype="PCM_16", format="WAV") as out,
    ):
        src.seek(min(a, src.frames))
        remaining = b - a
        while remaining > 0:
            x = src.read(min(remaining, SR * 60), dtype="int16", always_2d=False)
            if len(x) == 0:
                break
            out.write(x)
            remaining -= len(x)


def _load_chunk(path: Path, meta: dict) -> list[AsrSegment] | None:
    """Stored segments if ``path`` exists and matches ``meta``; otherwise None."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if data.get("version") != CHUNK_VERSION:
        return None
    for k, v in meta.items():
        if data.get(k) != v:
            return None
    try:
        return [AsrSegment.from_dict(s) for s in data.get("segments") or []]
    except (KeyError, TypeError, ValueError):
        return None


def run(ctx: StepContext) -> None:
    from voicevault.pipeline.asr.filters import filter_segments

    cfg = ctx.config
    work = ctx.work_dir()
    tm_path = work / "timemap.json"
    speech = work / "speech16k.wav"
    if not tm_path.is_file():
        raise RuntimeError("timemap.json がありません。先に前処理（preprocess）を実行してください。")
    tm = TimeMap.load(tm_path)
    if tm.chunks and not speech.is_file():
        raise RuntimeError("speech16k.wav がありません。前処理（preprocess）をやり直してください。")
    language = cfg.asr.language
    prompt = cfg.asr.initial_prompt or None

    ctx.progress(0.0)
    if not tm.chunks:
        # No speech: no model needed. Record what would have been used, if it can be determined.
        try:
            from voicevault.pipeline.asr.base import select_engine_name

            engine_name = select_engine_name(cfg)
        except RuntimeError:
            engine_name = cfg.asr.engine
        _write_asr(work, engine_name, cfg.asr.model, language, [])
        ctx.log.info("no speech in session %s; wrote empty asr.json", ctx.session.id)
        ctx.progress(1.0)
        return

    from voicevault.pipeline.asr import base

    engine: ASREngine = base.get_engine(cfg)  # once per run (JOB-04); closed below
    all_segments: list[AsrSegment] = []
    total = max(1, sum(c.duration_ms for c in tm.chunks))
    done = 0
    reused = 0
    try:
        (work / "asr").mkdir(exist_ok=True)
        for chunk in tm.chunks:
            meta = {
                "engine": engine.name,
                "model": engine.model_name,
                "language": language,
                "initial_prompt": prompt or "",
                "chunk": {"index": chunk.index, "cond_start_ms": chunk.cond_start_ms, "cond_end_ms": chunk.cond_end_ms},
                "spans_key": _spans_key(tm, chunk),
            }
            cpath = chunk_path(work, chunk.index)
            segs = _load_chunk(cpath, meta)
            if segs is not None:
                reused += 1
            else:
                fd, tmp = tempfile.mkstemp(prefix=f".chunk_{chunk.index:04d}.", suffix=".wav", dir=work / "asr")
                os.close(fd)
                try:
                    _slice_chunk(speech, chunk, Path(tmp))
                    raw = engine.transcribe(Path(tmp), language=language, initial_prompt=prompt)
                finally:
                    try:
                        os.unlink(tmp)
                    except FileNotFoundError:
                        pass
                segs = map_segments(raw, tm, chunk)
                atomic_write_json(cpath, {"version": CHUNK_VERSION, **meta, "segments": [s.to_dict() for s in segs]})
            all_segments.extend(segs)
            done += chunk.duration_ms
            ctx.progress(min(0.99, done / total))
    finally:
        engine.close()

    all_segments.sort(key=lambda s: (s.start_ms, s.end_ms))
    n_raw = len(all_segments)
    if cfg.asr.hallucination_filter:
        all_segments = filter_segments(all_segments)
    _write_asr(work, engine.name, engine.model_name, language, all_segments)
    ctx.log.info(
        "transcribed %d chunks (%d reused): %d segments (%d after filtering)",
        len(tm.chunks),
        reused,
        n_raw,
        len(all_segments),
    )
    ctx.progress(1.0)


def _write_asr(work: Path, engine: str, model: str, language: str, segments: list[AsrSegment]) -> None:
    atomic_write_json(
        work / "asr.json",
        {"engine": engine, "model": model, "language": language, "segments": [s.to_dict() for s in segments]},
    )
