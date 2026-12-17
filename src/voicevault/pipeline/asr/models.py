"""ASR model resolution and download (owner: C; design §9).

Verified against the Hugging Face metadata API (2026-11): ``kotoba-tech/kotoba-whisper-v2.0-ggml``
ships ``ggml-kotoba-whisper-v2.0.bin`` and ``ggml-kotoba-whisper-v2.0-q5_0.bin`` (the default).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from voicevault.paths import Paths

if TYPE_CHECKING:
    from voicevault.config import Config


def whisper_models_dir(cfg: Config) -> Path:
    """``<data_dir>/models/whisper`` (not created)."""
    return Paths.from_config(cfg).models / "whisper"


def resolve_whisper_cpp_model(cfg: Config) -> Path | None:
    """The ggml model file whisper.cpp will use, or None if it is not on disk.

    An explicit ``asr.whisper_cpp.model_path`` wins; otherwise ``models/whisper/<model_file>``.
    """
    wc = cfg.asr.whisper_cpp
    if wc.model_path is not None:
        p = Path(wc.model_path).expanduser()
        return p if p.is_file() else None
    p = whisper_models_dir(cfg) / wc.model_file
    return p if p.is_file() else None


def _engine_for_models(cfg: Config) -> str:
    """Which engine's model to fetch. ``auto`` prefers whisper.cpp (the Mac default) unless only
    faster-whisper is usable."""
    from voicevault.pipeline.asr.base import faster_whisper_available
    from voicevault.system import which

    engine = cfg.asr.engine
    if engine != "auto":
        return engine
    if which(cfg.asr.whisper_cpp.binary) is None and faster_whisper_available():
        return "faster_whisper"
    return "whisper_cpp"


def ensure_asr_model(cfg: Config, *, download: bool = True) -> str:
    """Path or name of the model that will be used, downloading it if needed and allowed.

    - whisper_cpp: the ggml file path (``hf_hub_download`` into ``models/whisper/``)
    - faster_whisper: the model id or local directory (``snapshot_download`` into the HF cache)
    - fake: ``"fake"``

    Raises FileNotFoundError if a whisper.cpp model is missing and ``download`` is False (or an
    explicit ``model_path`` does not exist).
    """
    engine = _engine_for_models(cfg)
    if engine == "fake":
        return "fake"

    if engine == "whisper_cpp":
        wc = cfg.asr.whisper_cpp
        found = resolve_whisper_cpp_model(cfg)
        if found is not None:
            return str(found)
        if wc.model_path is not None:
            raise FileNotFoundError(f"asr.whisper_cpp.model_path のファイルが見つかりません: {wc.model_path}")
        if not download:
            raise FileNotFoundError(
                f"whisper.cpp のモデル（{wc.model_file}）がありません。"
                "`voicevault models pull asr` でダウンロードしてください。"
            )
        from huggingface_hub import hf_hub_download

        dest = whisper_models_dir(cfg)
        dest.mkdir(parents=True, exist_ok=True)
        return str(hf_hub_download(repo_id=wc.model_repo, filename=wc.model_file, local_dir=str(dest)))

    if engine == "faster_whisper":
        model = cfg.asr.faster_whisper.model
        local = Path(model).expanduser()
        if local.is_dir():
            return str(local)
        if download:
            from huggingface_hub import snapshot_download

            snapshot_download(repo_id=model)
        return model

    raise ValueError(f"unknown ASR engine: {engine}")
