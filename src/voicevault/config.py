"""Configuration (design §4).

The config is a tree of pydantic v2 models that mirrors ``data/config.default.yaml``.
YAML is read and written with ruamel.yaml in round-trip mode, so comments in the user's
file survive :func:`save_config` and :func:`set_config_value`. Unknown keys are logged as
warnings and ignored.

Environment variables:

- ``VOICEVAULT_CONFIG``: path of the config file (default ``<config_dir>/config.yaml``)
- ``VOICEVAULT_CONFIG_DIR``: config directory (default ``~/.config/voicevault``)
- ``VOICEVAULT_DATA_DIR``: overrides ``data_dir`` (applied by :func:`load_config`; never written back)

``~`` is expanded in all path fields. When ``input.profiles_dir`` / ``summary.templates_dir``
are left at their defaults (``~/.config/voicevault/...``) they follow ``config_dir()``,
so ``VOICEVAULT_CONFIG_DIR`` relocates them too.
"""

from __future__ import annotations

import io
import logging
import os
from importlib import resources
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, PrivateAttr, model_validator
from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap, CommentedSeq

from voicevault.paths import atomic_write_text

log = logging.getLogger("voicevault.config")

ENV_CONFIG = "VOICEVAULT_CONFIG"
ENV_CONFIG_DIR = "VOICEVAULT_CONFIG_DIR"
ENV_DATA_DIR = "VOICEVAULT_DATA_DIR"

_DEFAULT_CONFIG_DIR = "~/.config/voicevault"


def _expand(p: Path) -> Path:
    return Path(os.path.expanduser(str(p)))


ExpandedPath = Annotated[Path, AfterValidator(_expand)]


class _Section(BaseModel):
    """Base for all config sections: ignores unknown keys with a warning."""

    model_config = ConfigDict(extra="ignore", validate_by_name=True, validate_by_alias=True)

    @model_validator(mode="before")
    @classmethod
    def _warn_unknown_keys(cls, data: Any) -> Any:
        if isinstance(data, dict):
            known: set[str] = set()
            for name, f in cls.model_fields.items():
                known.add(name)
                if f.alias:
                    known.add(f.alias)
            for key in data:
                if key not in known:
                    log.warning("unknown config key ignored: %s (in %s)", key, cls.__name__)
        return data


# --- input ---------------------------------------------------------------------


class LiveInputConfig(_Section):
    devices: list[str] = Field(default_factory=lambda: ["Wireless Mic Rx"])
    chunk_minutes: float = 5
    downmix_identical_channels: bool = True
    block_ms: int = 100


class AutoRecordConfig(_Section):
    enabled: bool = False
    trigger: Literal["auto", "digital_zero", "device_presence"] = "auto"
    zero_seconds: float = 1.0
    on_confirm_seconds: float = 0.2
    preroll_seconds: float = 3
    min_session_seconds: float = 30
    reconnect_grace_seconds: float = 120
    poll_seconds: float = 2.0
    notify: bool = True


class ImportConfig(_Section):
    auto_process: bool = True
    merge_max_gap_seconds: float = 2
    delete_after_import: bool = False
    prefer_variant: Literal["orig", "edited", "both"] = "orig"


class InputConfig(_Section):
    live: LiveInputConfig = Field(default_factory=LiveInputConfig)
    auto_record: AutoRecordConfig = Field(default_factory=AutoRecordConfig)
    import_: ImportConfig = Field(default_factory=ImportConfig, alias="import")
    profiles_dir: ExpandedPath = Field(default=Path(f"{_DEFAULT_CONFIG_DIR}/devices"), validate_default=True)


# --- preprocess ----------------------------------------------------------------------


class VadConfig(_Section):
    backend: Literal["auto", "silero", "energy"] = "auto"
    min_speech_ms: int = 250
    min_silence_ms: int = 600
    pad_ms: int = 200
    max_chunk_minutes: float = 10


class PreprocessConfig(_Section):
    loudnorm: bool = True
    target_lufs: float = -18
    vad: VadConfig = Field(default_factory=VadConfig)


# --- asr -------------------------------------------------------------------------


class WhisperCppConfig(_Section):
    binary: str = "whisper-cli"
    model_path: ExpandedPath | None = None
    model_repo: str = "kotoba-tech/kotoba-whisper-v2.0-ggml"
    model_file: str = "ggml-kotoba-whisper-v2.0-q5_0.bin"
    threads: int | None = None
    extra_args: list[str] = Field(default_factory=list)


class FasterWhisperConfig(_Section):
    model: str = "kotoba-tech/kotoba-whisper-v2.0-faster"
    device: str = "auto"
    compute_type: str = "auto"


class AsrConfig(_Section):
    engine: Literal["auto", "whisper_cpp", "faster_whisper", "fake"] = "auto"
    model: str = "kotoba-whisper-v2.0"
    language: str = "ja"
    initial_prompt: str = ""
    hallucination_filter: bool = True
    whisper_cpp: WhisperCppConfig = Field(default_factory=WhisperCppConfig)
    faster_whisper: FasterWhisperConfig = Field(default_factory=FasterWhisperConfig)


# --- diarization / llm / summary -------------------------------------------------------


class DiarizationConfig(_Section):
    enabled: bool = True
    pipeline: str = "pyannote/speaker-diarization-community-1"
    device: Literal["auto", "mps", "cpu"] = "auto"
    num_speakers: Literal["auto"] | Annotated[int, Field(ge=1)] = "auto"
    min_speakers: int = Field(default=1, ge=1)
    max_speakers: int = Field(default=6, ge=1)


DEFAULT_LLM_OPTIONS: dict[str, float | int] = {"top_p": 0.8, "top_k": 20, "min_p": 0.0, "repeat_penalty": 1.05}
"""Qwen3 non-thinking recommendations (top_p 0.8, top_k 20, min_p 0) plus a mild repeat penalty."""


class LlmConfig(_Section):
    provider: Literal["auto", "ollama", "openai", "fake"] = "auto"
    base_url: str = "http://127.0.0.1:11434/v1"
    model: str = "qwen3:8b"
    num_ctx: int = 16384
    # Qwen3 loops endlessly with greedy / low-temperature decoding: use its recommended sampling.
    temperature: float = 0.7
    # Output cap per call (Ollama options.num_predict / OpenAI max_tokens). Without it a looping
    # model keeps generating until the timeout (Ollama shifts the context instead of stopping).
    max_output_tokens: int = Field(default=4096, ge=1)
    # Extra sampling options passed to Ollama ``options`` (the OpenAI-compatible provider sends only
    # top_p / presence_penalty / frequency_penalty / seed). num_ctx / num_predict / temperature
    # are set from the fields above and cannot be overridden here.
    options: dict[str, float | int] = Field(default_factory=lambda: dict(DEFAULT_LLM_OPTIONS))
    keep_alive: int | str = 0
    api_key_env: str | None = None
    chunk_chars: int = 6000
    timeout_seconds: float = 900


class SummaryConfig(_Section):
    default_template: str = "general"
    templates_dir: ExpandedPath = Field(default=Path(f"{_DEFAULT_CONFIG_DIR}/templates"), validate_default=True)
    auto_title: bool = True
    memo_max_chars: int = Field(default=4000, ge=0)  # part of the recording's memo sent with each request (0 = none)


class QaConfig(_Section):
    """Questions about a recording (design §17)."""

    keep_alive: int | str = "5m"  # Ollama keep_alive after an answer (the next question needs no reload)
    colab_idle_minutes: float = Field(default=10, ge=0)  # keep the Colab VM this long for the next question
    max_question_chars: int = Field(default=2000, ge=1)
    history_turns: int = Field(default=3, ge=0)
    summary_max_chars: int = Field(default=4000, ge=0)
    memo_max_chars: int = Field(default=3000, ge=0)  # part of the recording's memo in the prompt (0 = none)


# --- processing / colab / misc ----------------------------------------------------------


class ProcessingConfig(_Section):
    """Where each step runs (design §13.2). See :mod:`voicevault.jobs.locations`."""

    preset: Literal["local", "colab", "colab-text"] = "local"
    steps: dict[str, Literal["local", "colab"]] = Field(default_factory=dict)
    colab_fallback_hours: float = 24  # 0 = never fall back to local (keep waiting for Colab)


class ColabAsrConfig(_Section):
    model: str = "large-v3"
    compute_type: str = "float16"
    beam_size: int = 5
    vad_filter: bool = True


class ColabLlmConfig(_Section):
    model: str = "qwen3:30b-a3b-instruct-2507-q4_K_M"
    num_ctx: int = 16384
    # accelerator name (case-insensitive) -> model used instead of ``model`` on that GPU
    models_by_accelerator: dict[str, str] = Field(default_factory=lambda: {"T4": "qwen3:14b"})

    def model_for(self, accelerator: str | None) -> str:
        """Model for the VM's accelerator: its ``models_by_accelerator`` entry, else ``model``."""
        key = (accelerator or "").strip().lower()
        for name, model in self.models_by_accelerator.items():
            if name.strip().lower() == key and key:
                return model
        return self.model


class ColabConfig(_Section):
    enabled: bool = False
    cli: str = "colab"
    accelerators: list[str] = Field(default_factory=lambda: ["L4", "T4"])
    allocate_rounds: int = Field(default=3, ge=1)
    allocate_backoff_seconds: float = Field(default=20, ge=0)
    session_prefix: str = "voicevault"
    command_timeout_seconds: float = 300
    exec_timeout_seconds: float = 3600
    purge_cli_history: bool = True
    part_minutes: float = 10
    upload_format: Literal["flac", "opus"] = "flac"  # only flac is supported by the colab steps
    asr: ColabAsrConfig = Field(default_factory=ColabAsrConfig)
    llm: ColabLlmConfig = Field(default_factory=ColabLlmConfig)
    # GPU name (case-insensitive) -> compute units per hour. Rough third-party estimates, used for the
    # usage page when no measured rate is known (design §15).
    cu_rates: dict[str, float] = Field(default_factory=lambda: {"T4": 1.19, "L4": 1.71, "A100": 5.40})
    yen_per_cu: float | None = Field(default=None, ge=0)  # yen per compute unit (None: no yen estimate)
    # Legacy (Drive-based design): still accepted so old config files load, but unused.
    drive_dir: str = ""
    delete_after_pull: bool = True
    view_export: bool = False

    def cu_rate_for(self, accelerator: str | None) -> float | None:
        """``cu_rates`` entry for the accelerator (case-insensitive), or None."""
        key = (accelerator or "").strip().lower()
        if not key:
            return None
        for name, rate in self.cu_rates.items():
            if name.strip().lower() == key:
                return float(rate)
        return None


class PrivacyConfig(_Section):
    default_allow_external_text: bool = False


class UiConfig(_Section):
    host: str = "127.0.0.1"
    port: int = 8765


class ExperimentalConfig(_Section):
    dji_usb_control: bool = False


class Config(_Section):
    mode: str = "local"
    data_dir: ExpandedPath = Field(default=Path("~/VoiceVault"), validate_default=True)
    run_condition: Literal["immediate", "on_power", "on_idle"] = "on_power"
    idle_minutes: float = 5
    input: InputConfig = Field(default_factory=InputConfig)
    preprocess: PreprocessConfig = Field(default_factory=PreprocessConfig)
    asr: AsrConfig = Field(default_factory=AsrConfig)
    diarization: DiarizationConfig = Field(default_factory=DiarizationConfig)
    llm: LlmConfig = Field(default_factory=LlmConfig)
    summary: SummaryConfig = Field(default_factory=SummaryConfig)
    qa: QaConfig = Field(default_factory=QaConfig)
    processing: ProcessingConfig = Field(default_factory=ProcessingConfig)
    colab: ColabConfig = Field(default_factory=ColabConfig)
    privacy: PrivacyConfig = Field(default_factory=PrivacyConfig)
    ui: UiConfig = Field(default_factory=UiConfig)
    experimental: ExperimentalConfig = Field(default_factory=ExperimentalConfig)

    _source_path: Path | None = PrivateAttr(default=None)

    @property
    def source_path(self) -> Path | None:
        """File this config was loaded from (None if built in memory)."""
        return self._source_path


# --- locations -------------------------------------------------------------------------


def config_dir() -> Path:
    """``$VOICEVAULT_CONFIG_DIR`` or ``~/.config/voicevault``."""
    env = os.environ.get(ENV_CONFIG_DIR)
    return _expand(Path(env)) if env else _expand(Path(_DEFAULT_CONFIG_DIR))


def default_config_path() -> Path:
    """``$VOICEVAULT_CONFIG`` if set, else ``config_dir()/config.yaml``."""
    env = os.environ.get(ENV_CONFIG)
    return _expand(Path(env)) if env else config_dir() / "config.yaml"


def _default_yaml_text() -> str:
    return resources.files("voicevault").joinpath("data/config.default.yaml").read_text(encoding="utf-8")


# --- YAML helpers ------------------------------------------------------------------------


def _yaml() -> YAML:
    y = YAML()  # round-trip
    y.preserve_quotes = True
    y.width = 4096
    y.indent(mapping=2, sequence=4, offset=2)
    y.representer.add_representer(type(None), _represent_none)
    return y


def _represent_none(representer: Any, _data: None) -> Any:
    return representer.represent_scalar("tag:yaml.org,2002:null", "null")


def _load_doc(path: Path) -> CommentedMap:
    text = path.read_text(encoding="utf-8")
    doc = _yaml().load(text)
    if doc is None:
        return CommentedMap()
    if not isinstance(doc, dict):
        raise ValueError(f"設定ファイルの形式が正しくありません（トップレベルがマッピングではありません）: {path}")
    return doc


def _dump_doc(doc: Any) -> str:
    buf = io.StringIO()
    _yaml().dump(doc, buf)
    return buf.getvalue()


def _finalize(cfg: Config) -> Config:
    """Apply environment overrides and default-dir rebasing (in place)."""
    env_data = os.environ.get(ENV_DATA_DIR)
    if env_data:
        cfg.data_dir = _expand(Path(env_data))
    cdir = config_dir()
    default_cdir = _expand(Path(_DEFAULT_CONFIG_DIR))
    if cdir != default_cdir:
        if cfg.input.profiles_dir == default_cdir / "devices":
            cfg.input.profiles_dir = cdir / "devices"
        if cfg.summary.templates_dir == default_cdir / "templates":
            cfg.summary.templates_dir = cdir / "templates"
    return cfg


def _from_data(data: Any) -> Config:
    return _finalize(Config.model_validate(data or {}))


# --- public API ------------------------------------------------------------------------------


def load_config(path: Path | None = None) -> Config:
    """Load the config file (defaults if missing), expand ``~`` and apply env overrides."""
    path = _expand(Path(path)) if path is not None else default_config_path()
    data = _load_doc(path) if path.exists() else {}
    cfg = _from_data(data)
    cfg._source_path = path
    return cfg


def write_default_config(path: Path | None = None, *, overwrite: bool = False) -> Path:
    """Copy the bundled commented default config to ``path``.

    Raises FileExistsError if the file exists and ``overwrite`` is false.
    """
    path = _expand(Path(path)) if path is not None else default_config_path()
    if path.exists() and not overwrite:
        raise FileExistsError(str(path))
    atomic_write_text(path, _default_yaml_text())
    return path


def _contract_home(p: Path) -> str:
    home = Path.home()
    try:
        return "~/" + p.relative_to(home).as_posix()
    except ValueError:
        return str(p)


def _to_yaml_value(value: Any, existing: Any = None) -> Any:
    if isinstance(value, Path):
        return _contract_home(value)
    if isinstance(value, list):
        if isinstance(existing, CommentedSeq):
            existing.clear()
            existing.extend(_to_yaml_value(v) for v in value)
            return existing
        return [_to_yaml_value(v) for v in value]
    if isinstance(value, dict):
        return {k: _to_yaml_value(v) for k, v in value.items()}
    return value


def _merge_into_doc(doc: CommentedMap, new: BaseModel, current: BaseModel | None) -> None:
    """Write fields of ``new`` that differ from ``current`` into ``doc``, keeping everything else."""
    for name, f in type(new).model_fields.items():
        key = f.alias or name
        new_val = getattr(new, name)
        cur_val = getattr(current, name) if current is not None else None
        if isinstance(new_val, BaseModel):
            sub = doc.get(key)
            if not isinstance(sub, dict):
                sub = CommentedMap()
                doc[key] = sub
                cur_val = None
            _merge_into_doc(sub, new_val, cur_val)
        elif key not in doc or current is None or new_val != cur_val:
            doc[key] = _to_yaml_value(new_val, doc.get(key))


def save_config(cfg: Config, path: Path | None = None) -> None:
    """Write ``cfg`` to YAML, changing only values that differ from the file (comments kept).

    If the file does not exist, the bundled default (with comments) is used as the base.
    Env overrides (e.g. VOICEVAULT_DATA_DIR) are not written back.
    """
    path = _expand(Path(path)) if path is not None else (cfg.source_path or default_config_path())
    doc = _load_doc(path) if path.exists() else _yaml().load(_default_yaml_text())
    current = _from_data(doc)
    _merge_into_doc(doc, cfg, current)
    atomic_write_text(path, _dump_doc(doc))


def _resolve_field(dotted_key: str) -> list[tuple[str, str]]:
    """Return [(attr_name, yaml_key), ...] for ``dotted_key``. Raises KeyError if unknown."""
    model: type[BaseModel] = Config
    out: list[tuple[str, str]] = []
    parts = dotted_key.split(".")
    for i, part in enumerate(parts):
        match = None
        for name, f in model.model_fields.items():
            if part in (name, f.alias):
                match = (name, f.alias or name, f)
                break
        if match is None:
            raise KeyError(f"未知の設定項目です: {dotted_key}")
        name, key, f = match
        out.append((name, key))
        ann = f.annotation
        is_section = isinstance(ann, type) and issubclass(ann, BaseModel)
        if i < len(parts) - 1:
            if not is_section:
                raise KeyError(f"未知の設定項目です: {dotted_key}")
            model = ann
        elif is_section:
            raise KeyError(f"セクションではなく項目を指定してください: {dotted_key}")
    return out


def set_config_value(dotted_key: str, value: Any, path: Path | None = None) -> Config:
    """Set one value (e.g. ``"input.auto_record.enabled"``) in the YAML file, keeping comments.

    The value is validated (and coerced, e.g. ``"5"`` -> 5) against the model before writing.
    Creates the file from the bundled default if missing. Returns the reloaded config.
    """
    path = _expand(Path(path)) if path is not None else default_config_path()
    if not path.exists():
        write_default_config(path)
    fields = _resolve_field(dotted_key)
    doc = _load_doc(path)
    parent = doc
    for _, key in fields[:-1]:
        sub = parent.get(key)
        if not isinstance(sub, dict):
            sub = CommentedMap()
            parent[key] = sub
        parent = sub
    leaf_key = fields[-1][1]
    old = parent.get(leaf_key)
    parent[leaf_key] = _to_yaml_value(value) if isinstance(value, Path) else value
    validated = Config.model_validate(doc)  # raises pydantic.ValidationError on bad values
    obj: Any = validated
    for name, _ in fields:
        obj = getattr(obj, name)
    parent[leaf_key] = _to_yaml_value(obj, old)
    atomic_write_text(path, _dump_doc(doc))
    return load_config(path)


def dump_config_yaml(cfg: Config) -> str:
    """Effective config as YAML text (for ``voicevault config show``)."""
    return _dump_doc(cfg.model_dump(mode="json", by_alias=True))
