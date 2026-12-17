"""Shared fixtures (design §11).

- ``cfg``: Config whose data_dir and config_dir live in tmp_path. ``VOICEVAULT_DATA_DIR``,
  ``VOICEVAULT_CONFIG_DIR`` and ``VOICEVAULT_CONFIG`` point there, ``VOICEVAULT_NO_SPAWN=1``
  (no background runners), and the config file is written with asr.engine,
  diarization.pipeline and llm.provider set to ``fake`` (so CLI invocations see them too).
- ``paths``: Paths for ``cfg`` (directories created).
- ``repo``: an open Repository (closed after the test).
- ``make_wav(path, seconds, *, sr=48000, channels=1, kind="tone"|"silence"|"speechlike", subtype="PCM_24")``
- ``make_session(repo, paths, seconds=10.0, input_type=InputType.import_, ...)``
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from voicevault.audio import sha256_file
from voicevault.config import Config, load_config, save_config
from voicevault.db import Repository, open_repo
from voicevault.ids import new_session_id, to_iso
from voicevault.models import InputType, Session
from voicevault.paths import Paths

# speechlike layout: LEAD silence, then repeated (SPEECH burst, PAUSE silence)
SPEECHLIKE_LEAD_S = 0.5
SPEECHLIKE_SPEECH_S = 1.5
SPEECHLIKE_PAUSE_S = 1.0


def speechlike_regions_ms(seconds: float) -> list[tuple[int, int]]:
    """Expected speech regions (ms) of a ``kind="speechlike"`` file of the given length."""
    out: list[tuple[int, int]] = []
    t = SPEECHLIKE_LEAD_S
    while t < seconds:
        end = min(t + SPEECHLIKE_SPEECH_S, seconds)
        out.append((round(t * 1000), round(end * 1000)))
        t += SPEECHLIKE_SPEECH_S + SPEECHLIKE_PAUSE_S
    return out


def synth(seconds: float, *, sr: int = 48000, kind: str = "tone", seed: int = 0) -> np.ndarray:
    """Mono float32 signal in [-1, 1].

    - ``tone``: 440 Hz sine at -12 dBFS
    - ``silence``: exact digital zero (what the receiver outputs when the TX is off)
    - ``speechlike``: :func:`speechlike_regions_ms` bursts of syllable-rate (4 Hz) amplitude-modulated
      noise + harmonic tone at about -15 dBFS, separated by near-silence (-80 dBFS noise)
    """
    n = int(round(seconds * sr))
    t = np.arange(n, dtype=np.float64) / sr
    if kind == "silence":
        return np.zeros(n, dtype=np.float32)
    if kind == "tone":
        return (0.25 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    if kind == "speechlike":
        rng = np.random.default_rng(seed)
        sig = rng.normal(0.0, 1e-4, n)  # background ~ -80 dBFS
        for start_ms, end_ms in speechlike_regions_ms(seconds):
            a, b = int(start_ms * sr / 1000), int(end_ms * sr / 1000)
            tt = t[a:b]
            f0 = 140.0 + 20.0 * np.sin(2 * np.pi * 0.7 * tt)
            voice = sum(np.sin(2 * np.pi * k * f0 * tt) / k for k in range(1, 6))
            noise = rng.normal(0.0, 0.3, b - a)
            envelope = 0.5 * (1 - np.cos(2 * np.pi * 4.0 * (tt - tt[0])))  # 4 Hz syllables
            sig[a:b] += 0.12 * envelope * (0.8 * voice + noise)
        return np.clip(sig, -1.0, 1.0).astype(np.float32)
    raise ValueError(f"unknown kind: {kind}")


def write_wav(
    path: Path,
    seconds: float,
    *,
    sr: int = 48000,
    channels: int = 1,
    kind: str = "tone",
    subtype: str = "PCM_24",
) -> Path:
    """Write a synthetic WAV (all channels identical, like one TX on the receiver)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mono = synth(seconds, sr=sr, kind=kind)
    data = np.repeat(mono[:, None], channels, axis=1) if channels > 1 else mono
    sf.write(str(path), data, sr, subtype=subtype)
    return path


@pytest.fixture(autouse=True)
def _no_side_effects() -> Iterator[None]:
    """Every test: no real macOS notifications and no detached background runners.

    Uses its own MonkeyPatch, so a test calling ``monkeypatch.undo()`` (which also reverts the ``cfg``
    fixture's environment) still cannot start a real runner pointed at ~/VoiceVault.
    """
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("VOICEVAULT_NO_NOTIFY", "1")
        mp.setenv("VOICEVAULT_NO_SPAWN", "1")
        yield


@pytest.fixture
def cfg(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Config:
    data_dir = tmp_path / "data"
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    monkeypatch.setenv("VOICEVAULT_DATA_DIR", str(data_dir))
    monkeypatch.setenv("VOICEVAULT_CONFIG_DIR", str(config_dir))
    monkeypatch.setenv("VOICEVAULT_CONFIG", str(config_dir / "config.yaml"))
    monkeypatch.setenv("VOICEVAULT_NO_SPAWN", "1")
    for var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    c = load_config()
    c.asr.engine = "fake"
    c.diarization.pipeline = "fake"
    c.llm.provider = "fake"
    save_config(c)
    return load_config()


@pytest.fixture
def paths(cfg: Config) -> Paths:
    return Paths.from_config(cfg).ensure()


@pytest.fixture
def repo(paths: Paths) -> Iterator[Repository]:
    r = open_repo(paths)
    try:
        yield r
    finally:
        r.close()


@pytest.fixture
def make_wav() -> Callable[..., Path]:
    return write_wav


@pytest.fixture
def make_session() -> Callable[..., Session]:
    def _make(
        repo: Repository,
        paths: Paths,
        seconds: float = 10.0,
        input_type: InputType = InputType.import_,
        *,
        kind: str = "speechlike",
        sr: int = 48000,
        channels: int = 1,
        started_at: datetime | None = None,
        title: str | None = None,
        diarization_enabled: bool = True,
    ) -> Session:
        """Session with one source WAV at ``source/source_0000.wav`` (mode 0444, offset 0)."""
        start = started_at or (datetime.now().replace(microsecond=0) - timedelta(seconds=seconds))
        sid = new_session_id(start)
        wav = write_wav(paths.source_dir(sid) / "source_0000.wav", seconds, sr=sr, channels=channels, kind=kind)
        wav.chmod(0o444)
        duration_ms = round(seconds * 1000)
        session = repo.create_session(
            started_at=to_iso(start),
            input_type=input_type,
            title=title,
            template="general",
            diarization_enabled=diarization_enabled,
            session_id=sid,
        )
        repo.add_source_file(
            sid,
            seq=0,
            path=paths.rel(wav),
            sha256=sha256_file(wav),
            recorded_at=to_iso(start),
            offset_ms=0,
            duration_ms=duration_ms,
            sample_rate=sr,
            channels=channels,
            sample_format="s24le",
        )
        return repo.update_session(
            session.id, duration_ms=duration_ms, ended_at=to_iso(start + timedelta(seconds=seconds))
        )

    return _make


@pytest.fixture
def speechlike_regions() -> Callable[[float], list[tuple[int, int]]]:
    """``speechlike_regions(seconds)`` -> expected speech ranges (ms) of a speechlike WAV."""
    return speechlike_regions_ms
