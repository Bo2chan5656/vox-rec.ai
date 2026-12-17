"""pyannote.audio backend (optional extra ``diarize``; SPK-01).

Nothing here imports torch/pyannote at module level. Supported APIs:

- pyannote.audio 3.x: ``Pipeline.from_pretrained(name, use_auth_token=...)``; calling the pipeline
  returns a ``pyannote.core.Annotation``; hub failures print a message and return ``None``
- pyannote.audio 4.x: ``Pipeline.from_pretrained(name, token=...)``; calling the pipeline returns a
  ``DiarizeOutput`` with ``.speaker_diarization`` and ``.exclusive_speaker_diarization`` (Annotations)

Audio is passed in memory (``{"waveform": (1, n) float32 tensor, "sample_rate": sr}``) so no
torchaudio/torchcodec/ffmpeg decoding is involved. Telemetry (pyannote 4.x) is disabled.
"""

from __future__ import annotations

import gc
import inspect
import logging
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from voicevault.secrets import get_secret
from voicevault.speakers.turns import Turn, normalize_turns

log = logging.getLogger("voicevault.speakers.pyannote")

HF_TOKEN_SECRET = "hf_token"

# Progress ranges per pyannote SpeakerDiarization hook step (unknown steps are ignored).
HOOK_STEP_RANGES: dict[str, tuple[float, float]] = {
    "segmentation": (0.0, 0.35),
    "speaker_counting": (0.35, 0.4),
    "embeddings": (0.4, 0.9),
    "discrete_diarization": (0.9, 0.97),
}


class DiarizationError(RuntimeError):
    """User-facing (Japanese) diarization setup/run error."""


MSG_NOT_INSTALLED = (
    "話者分離に必要なパッケージ（pyannote.audio・torch）が入っていません。"
    "`uv sync --extra diarize` を実行してから、もう一度試してください。"
    "話者分離を使わない場合は、設定の diarization.enabled を false にしてください。"
)

MSG_NO_TOKEN = (
    "Hugging Face のアクセストークンが設定されていません。\n"
    "1. https://huggingface.co/settings/tokens で読み取り（Read）用のトークンを作成します\n"
    "2. 次のどちらかで設定します\n"
    "   ・キーチェーンに保存（推奨。トークンの入力を求められます）:\n"
    "     voicevault config set-secret hf_token\n"
    '     （uv run python -c "import getpass; from voicevault.secrets import set_secret; '
    "set_secret('hf_token', getpass.getpass('HF token: '))\" でも保存できます）\n"
    "   ・環境変数: export HF_TOKEN=hf_...\n"
    "3. モデルのページで利用条件に同意してから、`voicevault models pull diarization` を実行します"
)


def _model_page(name: str) -> str:
    return f"https://huggingface.co/{name}"


def msg_gated(name: str) -> str:
    extra = ""
    if "3.1" in name:
        extra = f"（{name} は https://huggingface.co/pyannote/segmentation-3.0 への同意も必要です）"
    return (
        f"話者分離モデル {name} をダウンロードできません。利用条件に同意していないか、トークンが無効です。\n"
        f"トークンと同じ Hugging Face アカウントでログインし、{_model_page(name)} を開いて"
        f"利用条件に同意してください{extra}。\n"
        "トークンは https://huggingface.co/settings/tokens で確認できます。"
    )


def msg_network(name: str) -> str:
    return (
        f"話者分離モデル {name} をダウンロードできません"
        "（ネットワークに接続できないか、まだダウンロードしていません）。"
        "ネットワークにつないで `voicevault models pull diarization` を実行してください。"
    )


# --- imports / token / loading ------------------------------------------------------------------
def import_pyannote() -> tuple[Any, Any]:
    """``(torch, Pipeline)``. Disables pyannote telemetry; raises DiarizationError if not installed."""
    os.environ["PYANNOTE_METRICS_ENABLED"] = "0"  # no telemetry (design §1)
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # CPU fallback for ops missing on MPS
    try:
        import torch
        from pyannote.audio import Pipeline
    except ImportError as e:
        raise DiarizationError(MSG_NOT_INSTALLED) from e
    try:
        from pyannote.audio.telemetry import set_telemetry_metrics

        set_telemetry_metrics(False)
    except Exception:  # noqa: BLE001 - absent in 3.x; env var already set
        pass
    return torch, Pipeline


def is_local_pipeline(name: str) -> bool:
    return Path(name).expanduser().exists()


def require_token(name: str) -> str | None:
    """HF token (env HF_TOKEN first, then keychain). Optional for a local pipeline directory/file."""
    token = get_secret(HF_TOKEN_SECRET)
    if not token and not is_local_pipeline(name):
        raise DiarizationError(MSG_NO_TOKEN)
    return token or None


def token_kwarg(from_pretrained: Callable) -> str:
    """``token`` (pyannote 4.x) or ``use_auth_token`` (3.x)."""
    try:
        params = inspect.signature(from_pretrained).parameters
    except (TypeError, ValueError):
        return "token"
    if "token" in params:
        return "token"
    if "use_auth_token" in params:
        return "use_auth_token"
    return "token"


def _exc_chain(e: BaseException) -> list[BaseException]:
    out: list[BaseException] = []
    cur: BaseException | None = e
    while cur is not None and cur not in out:
        out.append(cur)
        cur = cur.__cause__ or cur.__context__
    return out


def map_hub_error(e: BaseException, name: str) -> DiarizationError | None:
    """Translate huggingface_hub errors (matched by class name, version-independent)."""
    for exc in _exc_chain(e):
        names = {c.__name__ for c in type(exc).__mro__}
        if names & {"GatedRepoError", "RepositoryNotFoundError"}:
            return DiarizationError(msg_gated(name))
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status in (401, 403):
            return DiarizationError(msg_gated(name))
        if names & {"LocalEntryNotFoundError", "OfflineModeIsEnabled", "ConnectionError", "ConnectTimeout"}:
            return DiarizationError(msg_network(name))
    return None


def load_pipeline(Pipeline: Any, name: str, token: str | None) -> Any:
    """``Pipeline.from_pretrained`` for 3.x and 4.x, with Japanese errors."""
    kwargs: dict[str, Any] = {}
    if token:
        kwargs[token_kwarg(Pipeline.from_pretrained)] = token
    try:
        pipeline = Pipeline.from_pretrained(name, **kwargs)
    except Exception as e:
        mapped = map_hub_error(e, name)
        if mapped is not None:
            raise mapped from e
        raise
    if pipeline is None:  # 3.x/4.x print the hub error and return None
        raise DiarizationError(msg_gated(name))
    return pipeline


# --- device / audio / progress ------------------------------------------------------------------
def mps_available(torch: Any) -> bool:
    try:
        return bool(torch.backends.mps.is_available())
    except Exception:  # noqa: BLE001
        return False


def select_device(torch: Any, preference: str) -> Any:
    """``auto``: mps if available else cpu. ``mps`` without MPS falls back to cpu with a warning."""
    if preference == "cpu":
        return torch.device("cpu")
    if mps_available(torch):
        return torch.device("mps")
    if preference == "mps":
        log.warning("diarization.device=mps but MPS is not available; using cpu")
    return torch.device("cpu")


def empty_cache(torch: Any) -> None:
    try:
        if mps_available(torch) and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def load_waveform(torch: Any, path: Path) -> dict:
    """``{"waveform": (1, n) float32 tensor, "sample_rate": sr}`` via soundfile (downmixed to mono)."""
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = data.mean(axis=1) if data.shape[1] > 1 else data[:, 0]
    tensor = torch.from_numpy(np.ascontiguousarray(mono, dtype=np.float32)).unsqueeze(0)
    return {"waveform": tensor, "sample_rate": int(sr)}


class ProgressHook:
    """pyannote hook ``hook(step_name, step_artifact, file=None, total=None, completed=None)`` that
    maps the diarization steps onto ``progress(0.0..1.0)`` (monotonic, throttled, never raises)."""

    def __init__(self, progress: Callable[[float], None]):
        self._progress = progress
        self._last = -1.0

    def reset(self) -> None:
        self._last = -1.0

    def __call__(
        self,
        step_name: str,
        step_artifact: Any = None,
        file: Any = None,
        total: int | None = None,
        completed: int | None = None,
        **_: Any,
    ) -> None:
        rng = HOOK_STEP_RANGES.get(step_name)
        if rng is None:
            return
        lo, hi = rng
        frac = 1.0
        if total and completed is not None:
            frac = min(max(completed / total, 0.0), 1.0)
        value = lo + (hi - lo) * frac
        if value < self._last + 0.01 and frac < 1.0:
            return
        if value <= self._last:
            return
        self._last = value
        try:
            self._progress(value)
        except Exception:  # noqa: BLE001 - progress reporting must not break diarization
            log.debug("progress callback failed", exc_info=True)


# --- output adapter -------------------------------------------------------------------------------
def output_to_turns(output: Any) -> list[Turn]:
    """Turns from a 3.x ``Annotation`` or a 4.x ``DiarizeOutput``.

    For ``DiarizeOutput`` the *exclusive* diarization (one speaker at a time, recommended by
    pyannote for aligning with transcription timestamps) is used when present, else
    ``speaker_diarization``. Annotations are read with ``itertracks(yield_label=True)``; objects
    without it are iterated as ``(segment, label)`` / ``(segment, track, label)`` tuples.
    Segment times are seconds (``.start``/``.end``) and become integer ms.
    """
    ann = output
    for attr in ("exclusive_speaker_diarization", "speaker_diarization"):
        candidate = getattr(output, attr, None)
        if candidate is not None:
            ann = candidate
            break
    if hasattr(ann, "itertracks"):
        pairs = ((seg, label) for seg, _track, label in ann.itertracks(yield_label=True))
    else:
        pairs = ((item[0], item[-1]) for item in ann)
    raw = [
        Turn(int(round(float(seg.start) * 1000)), int(round(float(seg.end) * 1000)), str(label)) for seg, label in pairs
    ]
    return normalize_turns(raw)


# --- entry points -----------------------------------------------------------------------------------
def _release(torch: Any) -> None:
    gc.collect()
    empty_cache(torch)


def diarize_file(
    name: str,
    device_pref: str,
    audio_path: Path,
    count_kwargs: dict[str, int],
    *,
    progress: Callable[[float], None],
    logger: logging.Logger | None = None,
) -> list[Turn]:
    """Run the pyannote pipeline ``name`` on a 16 kHz mono WAV. MPS errors retry once on cpu."""
    lg = logger or log
    torch, Pipeline = import_pyannote()
    token = require_token(name)
    pipeline = None
    output = None
    audio = None
    try:
        pipeline = load_pipeline(Pipeline, name, token)
        device = select_device(torch, device_pref)
        pipeline.to(device)
        lg.info("pyannote pipeline %s on %s (%s)", name, device, count_kwargs or "auto speakers")
        audio = load_waveform(torch, audio_path)
        hook = ProgressHook(progress)
        try:
            output = pipeline(dict(audio), hook=hook, **count_kwargs)
        except (RuntimeError, NotImplementedError) as e:
            if getattr(device, "type", str(device)) != "mps":
                raise
            lg.warning("pyannote failed on MPS (%s: %s); retrying on cpu", type(e).__name__, e)
            empty_cache(torch)
            pipeline.to(torch.device("cpu"))
            hook.reset()
            output = pipeline(dict(audio), hook=hook, **count_kwargs)
        return output_to_turns(output)
    finally:
        del pipeline, output, audio
        _release(torch)


def ensure_pipeline(name: str) -> None:
    """Validate the token / license and download the weights by loading the pipeline once."""
    torch, Pipeline = import_pyannote()
    token = require_token(name)
    pipeline = load_pipeline(Pipeline, name, token)
    del pipeline
    _release(torch)
