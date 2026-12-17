"""Voice activity detection on a 16 kHz mono WAV (owner: C; design §6.2, PRE-02).

``detect_speech(wav16k_path, cfg)`` returns speech ranges ``[(start_ms, end_ms)]`` on the file's
own timeline. Both backends read the file block by block (memory stays bounded for 3 h files)
and produce per-frame speech decisions that go through the same post-processing:
merge pauses shorter than ``min_silence_ms`` -> drop bursts shorter than ``min_speech_ms`` ->
pad by ``pad_ms`` on both sides (clamped to the file) -> merge overlaps.

Backends (``preprocess.vad.backend``):

- ``energy``: numpy only. Frame RMS (dBFS) against an adaptive noise floor (low percentile of
  the surrounding ~30 s), with hysteresis. Frames that are exact digital zero (TX off) never
  count as speech and are ignored when estimating the floor. Tuned for the DJI Mic Mini 2S
  levels (speech -29〜-43 dBFS, room silence -64〜-69 dBFS; ~30 dB apart).
- ``silero``: Silero VAD via onnxruntime (``vad`` extra). The model is the onnx bundled with an
  installed faster-whisper, else ``models/vad/silero_vad.onnx`` (downloaded only when the backend
  is explicitly ``silero``).
- ``auto``: silero if onnxruntime and a model are already on disk, otherwise energy. Never downloads.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import tempfile
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import soundfile as sf

from voicevault.paths import Paths

if TYPE_CHECKING:
    from voicevault.config import Config

log = logging.getLogger("voicevault.vad")

SR = 16000
FRAME = 512  # 32 ms at 16 kHz (also silero's window)
FRAME_MS = FRAME * 1000 / SR
BLOCK_FRAMES = 1875  # 60 s per read

# --- energy backend tuning ---
BIN_FRAMES = 32  # ~1 s bins for the noise-floor estimate
FLOOR_WINDOW_BINS = 15  # +-15 bins (~30 s) around each bin
BIN_LOW_PERCENTILE = 10
FLOOR_PERCENTILE = 20
FLOOR_MIN_DB = -90.0  # below 16-bit resolution: treat as digital near-silence
FLOOR_MAX_DB = -40.0  # cap so all-speech stretches (no pauses) are still detected
START_MARGIN_DB = 12.0  # a frame this far above the floor starts speech
KEEP_MARGIN_DB = 7.0  # ... and speech continues while frames stay this far above it
ABS_MIN_SPEECH_DB = -75.0

# --- silero ---
SILERO_URL = "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx"
SILERO_THRESHOLD = 0.5
SILERO_NEG_THRESHOLD = 0.35
SILERO_CONTEXT = 64

Progress = Callable[[float], None] | None


# ---------------------------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------------------------


def detect_speech(wav16k_path: Path, cfg: Config, *, progress: Progress = None) -> list[tuple[int, int]]:
    """Speech ranges (ms) of a 16 kHz mono WAV, after min_speech/min_silence/pad post-processing."""
    vc = cfg.preprocess.vad
    backend = resolve_backend(cfg)
    log.info("VAD backend: %s", backend)
    if backend == "silero":
        model_path = silero_model_path(cfg, download=vc.backend == "silero")
        if model_path is None:
            raise RuntimeError("Silero VAD のモデルが見つかりません。")
        speech, n_frames = _silero_frames(Path(wav16k_path), model_path, progress)
    else:
        speech, n_frames = _energy_frames(Path(wav16k_path), progress)
    total_ms = _file_ms(Path(wav16k_path))
    return postprocess(
        speech,
        frame_ms=FRAME_MS,
        total_ms=total_ms,
        min_speech_ms=vc.min_speech_ms,
        min_silence_ms=vc.min_silence_ms,
        pad_ms=vc.pad_ms,
    )


def resolve_backend(cfg: Config) -> str:
    """``energy`` or ``silero`` for the configured backend. Explicit silero without onnxruntime raises."""
    backend = cfg.preprocess.vad.backend
    if backend == "energy":
        return "energy"
    has_ort = _onnxruntime_available()
    if backend == "silero":
        if not has_ort:
            raise RuntimeError(
                "Silero VAD には onnxruntime が必要です。`uv sync --extra vad` でインストールするか、"
                "preprocess.vad.backend を energy にしてください。"
            )
        return "silero"
    if has_ort and silero_model_path(cfg, download=False) is not None:
        return "silero"
    return "energy"


def silero_model_path(cfg: Config, *, download: bool = False) -> Path | None:
    """Bundled faster-whisper onnx, else ``models/vad/silero_vad.onnx`` (downloaded if allowed)."""
    bundled = _faster_whisper_vad_onnx()
    if bundled is not None:
        return bundled
    local = Paths.from_config(cfg).models / "vad" / "silero_vad.onnx"
    if local.is_file():
        return local
    if not download:
        return None
    _download(SILERO_URL, local)
    return local


# ---------------------------------------------------------------------------------------------
# post-processing (shared)
# ---------------------------------------------------------------------------------------------


def frames_to_ranges(speech: np.ndarray, frame_ms: float) -> list[tuple[int, int]]:
    """Runs of True frames -> ``[(start_ms, end_ms)]``."""
    if speech.size == 0:
        return []
    s = np.concatenate([[False], speech.astype(bool), [False]])
    d = np.diff(s.astype(np.int8))
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    return [(int(round(a * frame_ms)), int(round(b * frame_ms))) for a, b in zip(starts, ends, strict=True)]


def postprocess(
    speech: np.ndarray,
    *,
    frame_ms: float,
    total_ms: int,
    min_speech_ms: int,
    min_silence_ms: int,
    pad_ms: int,
) -> list[tuple[int, int]]:
    ranges = frames_to_ranges(speech, frame_ms)
    merged: list[list[int]] = []
    for a, b in ranges:  # 1. close short pauses
        if merged and a - merged[-1][1] < min_silence_ms:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    kept = [(a, b) for a, b in merged if b - a >= min_speech_ms]  # 2. drop short bursts
    out: list[tuple[int, int]] = []
    for a, b in kept:  # 3. pad and merge overlaps
        a, b = max(0, a - pad_ms), min(total_ms, b + pad_ms)
        if b <= a:
            continue
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


# ---------------------------------------------------------------------------------------------
# energy backend
# ---------------------------------------------------------------------------------------------


def _file_ms(path: Path) -> int:
    info = sf.info(str(path))
    return int(info.frames * 1000 // info.samplerate) if info.samplerate else 0


def _check_format(path: Path) -> int:
    info = sf.info(str(path))
    if info.samplerate != SR or info.channels != 1:
        raise ValueError(f"VAD expects 16 kHz mono audio, got {info.samplerate} Hz x {info.channels}: {path}")
    return info.frames


def frame_levels(path: Path, progress: Progress = None) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame RMS in dBFS and an exact-digital-zero mask, read block by block."""
    n = _check_format(path)
    n_frames = -(-n // FRAME) if n else 0
    db = np.empty(n_frames, dtype=np.float32)
    zero = np.empty(n_frames, dtype=bool)
    k = 0
    for block in sf.blocks(str(path), blocksize=FRAME * BLOCK_FRAMES, dtype="float32", always_2d=False):
        m = -(-len(block) // FRAME)
        x = np.zeros(m * FRAME, dtype=np.float32)
        x[: len(block)] = block
        x = x.reshape(m, FRAME)
        rms = np.sqrt(np.mean(np.square(x, dtype=np.float64), axis=1))
        db[k : k + m] = 20.0 * np.log10(np.maximum(rms, 1e-10))
        zero[k : k + m] = ~np.any(x != 0.0, axis=1)
        k += m
        if progress and n_frames:
            progress(min(1.0, k / n_frames))
    return db[:k], zero[:k]


def noise_floor(db: np.ndarray, zero: np.ndarray) -> np.ndarray:
    """Adaptive per-frame noise floor (dBFS); NaN where there is only digital zero nearby."""
    n = db.size
    if n == 0:
        return db.copy()
    n_bins = -(-n // BIN_FRAMES)
    padded = np.full(n_bins * BIN_FRAMES, np.nan, dtype=np.float64)
    vals = db.astype(np.float64)
    vals[zero] = np.nan
    padded[:n] = vals
    bins = padded.reshape(n_bins, BIN_FRAMES)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN windows (digital zero) -> NaN
        bin_low = np.nanpercentile(bins, BIN_LOW_PERCENTILE, axis=1)
        w = FLOOR_WINDOW_BINS
        ext = np.concatenate([np.full(w, np.nan), bin_low, np.full(w, np.nan)])
        windows = np.lib.stride_tricks.sliding_window_view(ext, 2 * w + 1)
        floor_bins = np.nanpercentile(windows, FLOOR_PERCENTILE, axis=1)
    floor_bins = np.clip(floor_bins, FLOOR_MIN_DB, FLOOR_MAX_DB)
    return np.repeat(floor_bins, BIN_FRAMES)[:n]


def energy_decisions(db: np.ndarray, zero: np.ndarray) -> np.ndarray:
    floor = noise_floor(db, zero)
    valid = ~np.isnan(floor) & ~zero
    f = np.where(np.isnan(floor), np.inf, floor)
    start = valid & (db > f + START_MARGIN_DB) & (db > ABS_MIN_SPEECH_DB)
    keep = valid & (db > f + KEEP_MARGIN_DB) & (db > ABS_MIN_SPEECH_DB)
    # Hysteresis: a run of "keep" frames is speech if it contains at least one "start" frame.
    out = np.zeros(db.size, dtype=bool)
    if not keep.any():
        return out
    s = np.concatenate([[False], keep, [False]]).astype(np.int8)
    d = np.diff(s)
    starts = np.flatnonzero(d == 1)
    ends = np.flatnonzero(d == -1)
    cs = np.concatenate([[0], np.cumsum(start)])
    for a, b in zip(starts, ends, strict=True):
        if cs[b] - cs[a] > 0:
            out[a:b] = True
    return out


def _energy_frames(path: Path, progress: Progress) -> tuple[np.ndarray, int]:
    db, zero = frame_levels(path, progress)
    return energy_decisions(db, zero), db.size


# ---------------------------------------------------------------------------------------------
# silero backend
# ---------------------------------------------------------------------------------------------


def _onnxruntime_available() -> bool:
    try:
        return importlib.util.find_spec("onnxruntime") is not None
    except (ImportError, ValueError):
        return False


def _faster_whisper_vad_onnx() -> Path | None:
    """The silero onnx shipped in faster_whisper/assets (found without importing faster_whisper)."""
    try:
        spec = importlib.util.find_spec("faster_whisper")
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    for loc in spec.submodule_search_locations:
        assets = Path(loc) / "assets"
        cands = sorted(assets.glob("silero_vad*.onnx"), reverse=True)
        if cands:
            return cands[0]
    return None


def _download(url: str, dest: Path) -> None:
    import httpx

    dest.parent.mkdir(parents=True, exist_ok=True)
    log.info("downloading Silero VAD model to %s", dest)
    fd, tmp = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=dest.parent)
    try:
        with os.fdopen(fd, "wb") as f, httpx.stream("GET", url, follow_redirects=True, timeout=60) as r:
            r.raise_for_status()
            for chunk in r.iter_bytes():
                f.write(chunk)
        if os.path.getsize(tmp) == 0:
            raise RuntimeError("empty download")
        os.replace(tmp, dest)
    except BaseException as e:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        if isinstance(e, Exception):
            raise RuntimeError(f"Silero VAD のモデルをダウンロードできませんでした: {e}") from e
        raise


class SileroRunner:
    """Adapts the different silero onnx signatures to ``probs(windows) -> per-window speech prob``.

    - official v5/v6 (``input``, ``state`` (2,1,128), ``sr``): one 512-sample window per call with
      64 samples of context
    - faster-whisper bundle (``input``, ``h``, ``c``): batched windows with 64 samples of context
    - legacy v4 (``input``, ``sr``, ``h``, ``c`` (2,1,64)): one window per call, no context
    """

    def __init__(self, model_path: Path) -> None:
        import onnxruntime  # type: ignore[import-not-found]

        opts = onnxruntime.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        opts.log_severity_level = 4
        self.session: Any = onnxruntime.InferenceSession(
            str(model_path), providers=["CPUExecutionProvider"], sess_options=opts
        )
        inputs = {i.name: i for i in self.session.get_inputs()}
        names = set(inputs)
        if {"input", "state", "sr"} <= names:
            self.mode = "v5"
            self.state = np.zeros((2, 1, 128), dtype=np.float32)
        elif {"input", "h", "c", "sr"} <= names:
            self.mode = "v4"
            self.h = np.zeros(_shape(inputs["h"], (2, 1, 64)), dtype=np.float32)
            self.c = np.zeros(_shape(inputs["c"], (2, 1, 64)), dtype=np.float32)
        elif {"input", "h", "c"} <= names:
            self.mode = "batched"
            self.h = np.zeros(_shape(inputs["h"], (1, 1, 128)), dtype=np.float32)
            self.c = np.zeros(_shape(inputs["c"], (1, 1, 128)), dtype=np.float32)
        else:
            raise RuntimeError(f"unsupported Silero VAD model inputs: {sorted(names)}")
        self.context = np.zeros(SILERO_CONTEXT, dtype=np.float32)

    def probs(self, windows: np.ndarray) -> np.ndarray:
        """Speech probability for each row of ``windows`` (shape (n, 512), float32), in order."""
        n = windows.shape[0]
        if n == 0:
            return np.zeros(0, dtype=np.float32)
        sr = np.array(SR, dtype=np.int64)
        out = np.empty(n, dtype=np.float32)
        if self.mode == "batched":
            ctx = np.concatenate([self.context[None, :], windows[:-1, -SILERO_CONTEXT:]], axis=0)
            batch = np.concatenate([ctx, windows], axis=1).astype(np.float32)
            res, self.h, self.c = self.session.run(None, {"input": batch, "h": self.h, "c": self.c})
            out[:] = np.asarray(res, dtype=np.float32).reshape(-1)[:n]
        elif self.mode == "v5":
            for i in range(n):
                x = np.concatenate([self.context, windows[i]])[None, :].astype(np.float32)
                res, self.state = self.session.run(None, {"input": x, "state": self.state, "sr": sr})
                out[i] = float(np.asarray(res).reshape(-1)[0])
                self.context = windows[i, -SILERO_CONTEXT:]
        else:
            for i in range(n):
                x = windows[i][None, :].astype(np.float32)
                res, self.h, self.c = self.session.run(None, {"input": x, "sr": sr, "h": self.h, "c": self.c})
                out[i] = float(np.asarray(res).reshape(-1)[0])
        self.context = windows[-1, -SILERO_CONTEXT:].copy()
        return out


def _shape(inp: Any, default: tuple[int, ...]) -> tuple[int, ...]:
    shape = getattr(inp, "shape", None)
    if shape and all(isinstance(d, int) and d > 0 for d in shape):
        return tuple(shape)
    return default


def _silero_frames(path: Path, model_path: Path, progress: Progress) -> tuple[np.ndarray, int]:
    n = _check_format(path)
    n_frames = -(-n // FRAME) if n else 0
    runner = SileroRunner(model_path)
    probs = np.empty(n_frames, dtype=np.float32)
    zero = np.empty(n_frames, dtype=bool)
    k = 0
    for block in sf.blocks(str(path), blocksize=FRAME * BLOCK_FRAMES, dtype="float32", always_2d=False):
        m = -(-len(block) // FRAME)
        x = np.zeros(m * FRAME, dtype=np.float32)
        x[: len(block)] = block
        w = x.reshape(m, FRAME)
        probs[k : k + m] = runner.probs(w)
        zero[k : k + m] = ~np.any(w != 0.0, axis=1)
        k += m
        if progress and n_frames:
            progress(min(1.0, k / n_frames))
    probs, zero = probs[:k], zero[:k]
    probs[zero] = 0.0  # digital zero is never speech
    out = np.zeros(k, dtype=bool)
    on = False
    for i in range(k):  # hysteresis like silero's get_speech_timestamps
        p = probs[i]
        if not on and p >= SILERO_THRESHOLD:
            on = True
        elif on and p < SILERO_NEG_THRESHOLD:
            on = False
        out[i] = on
    return out, k
