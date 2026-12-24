"""Pipeline steps that run on Colab: transcribe, diarize, summarize (design §13.5).

Owner: G2. Each step writes the same files / DB rows as its local counterpart:

- ``transcribe``: ``work/asr.json`` (engine ``faster-whisper@colab``, session timeline, filtered)
- ``diarize``: ``work/diarization.json`` and the ``speakers`` table
- ``summarize``: a new ``summaries`` version with ``location="colab"`` (and the title)

``ctx.colab()`` returns the run's :class:`~voicevault.colab.session.ColabSession` (renting a VM if
needed) and may raise ``ColabUnavailable``; it is left to the runner. Nothing is sent when there is
nothing to process (no speech / empty transcript).

Fake switches (tests / E2E without GPU or network): ``asr.engine: fake``, ``diarization.pipeline:
fake`` (no HF token needed) and ``llm.provider: fake`` make the worker return deterministic results.
"""

from __future__ import annotations

import json
import os
import secrets
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from voicevault.colab.errors import ColabError, RemoteError
from voicevault.colab.parts import PARTS_DIR, ensure_parts
from voicevault.colab.transport import ColabTransport
from voicevault.summarize import llm

if TYPE_CHECKING:
    from voicevault.colab.session import ColabSession
    from voicevault.config import Config
    from voicevault.pipeline.context import StepContext

ENGINE = "faster-whisper@colab"
OLLAMA_BASE_URL = "http://127.0.0.1:11434"
REMOTE_SECRETS = "secrets"


def _session(ctx: StepContext) -> ColabSession:
    if ctx.colab is None:
        raise ColabError("内部エラー: Colab で処理するジョブなのに、Colab の VM が渡されていません。")
    return ctx.colab()


def _span(progress: Callable[[float], None], lo: float, hi: float) -> Callable[[float], None]:
    def report(value: float) -> None:
        progress(lo + (hi - lo) * min(1.0, max(0.0, float(value))))

    return report


def _download_json(ctx: StepContext, session: ColabSession, remote_rel: str) -> Any:
    """Download a result file into a temp file under ``work/colab`` and parse it."""
    tmp_dir = ctx.work_dir() / PARTS_DIR
    tmp_dir.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{Path(remote_rel).stem}.", suffix=".json", dir=tmp_dir)
    os.close(fd)
    tmp = Path(name)
    try:
        session.download(remote_rel, tmp)
        return json.loads(tmp.read_text(encoding="utf-8"))
    except ValueError as e:
        raise ColabError(f"Colab の VM から受け取った結果（{Path(remote_rel).name}）を読めませんでした。") from e
    finally:
        tmp.unlink(missing_ok=True)


def _items(data: Any, key: str) -> list:
    if isinstance(data, dict):
        data = data.get(key)
    if not isinstance(data, list):
        raise ColabError(f"Colab の VM から受け取った結果の形式が正しくありません（{key}）。")
    return data


# --- transcribe ----------------------------------------------------------------------------------


def transcribe(ctx: StepContext) -> None:
    """timemap without speech -> empty asr.json (no VM). Otherwise parts -> ``asr_transcribe`` ->
    hallucination filter (``asr.hallucination_filter``) -> ``asr.json`` (engine ``faster-whisper@colab``)."""
    from voicevault.pipeline.asr.base import AsrSegment
    from voicevault.pipeline.asr.filters import filter_segments
    from voicevault.pipeline.transcribe import _write_asr
    from voicevault.timemap import TimeMap

    cfg = ctx.config
    sid = ctx.session.id
    work = ctx.work_dir()
    tm_path = work / "timemap.json"
    if not tm_path.is_file():
        raise RuntimeError("timemap.json がありません。先に前処理（preprocess）を実行してください。")
    tm = TimeMap.load(tm_path)
    acfg = cfg.colab.asr
    language = cfg.asr.language
    prompt = cfg.asr.initial_prompt or ""
    ctx.progress(0.0)
    if not tm.spans:
        _write_asr(work, ENGINE, acfg.model, language, [])
        ctx.log.info("no speech in session %s; wrote empty asr.json without using Colab", sid)
        ctx.progress(1.0)
        return

    session = _session(ctx)
    parts = ensure_parts(ctx, session, progress=_span(ctx.progress, 0.0, 0.2))
    out_rel = f"{sid}/asr.json"
    result = session.call(
        "asr_transcribe",
        {
            "parts": parts,
            "language": language,
            "model": acfg.model,
            "compute_type": acfg.compute_type,
            "beam_size": acfg.beam_size,
            "vad_filter": acfg.vad_filter,
            "initial_prompt": prompt,
            "out": out_rel,
            "fake": cfg.asr.engine == "fake",
        },
        progress=_span(ctx.progress, 0.2, 0.97),
        timeout=cfg.colab.exec_timeout_seconds,
        session_id=sid,
    )
    try:
        segments = [AsrSegment.from_dict(d) for d in _items(_download_json(ctx, session, out_rel), "segments")]
    except (KeyError, TypeError, ValueError) as e:
        raise ColabError("Colab の VM から受け取った文字起こしの形式が正しくありません。") from e
    segments.sort(key=lambda s: (s.start_ms, s.end_ms))
    n_raw = len(segments)
    if cfg.asr.hallucination_filter:
        segments = filter_segments(segments)
    _write_asr(work, ENGINE, str(result.get("model") or acfg.model), language, segments)
    ctx.log.info(
        "colab transcribe: session %s, %d parts, %d segments (%d after filtering)",
        sid,
        len(parts),
        n_raw,
        len(segments),
    )
    ctx.progress(1.0)


# --- diarize -------------------------------------------------------------------------------------


def _msg_network(name: str) -> str:
    return (
        f"Colab の VM で話者分離モデル {name} をダウンロードできませんでした。"
        "しばらくしてから、もう一度処理してください。"
    )


def _msg_local_pipeline(name: str) -> str:
    return (
        f"話者分離のパイプライン（{name}）はこの Mac 上のファイルなので、Colab では使えません。"
        "Hugging Face のモデル名を設定するか、話者分離を Mac で実行してください。"
    )


def send_secret(ctx: StepContext, session: ColabSession, value: str, remote_rel: str) -> None:
    """Upload a secret as a 0600 temp file under ``run/`` (removed right after; audit ``kind="secret"``)."""
    run_dir = ctx.paths.run
    run_dir.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".vv-secret-", dir=run_dir)
    path = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(value)
        session.upload(path, remote_rel, session_id=ctx.session.id, kind="secret")
    finally:
        path.unlink(missing_ok=True)


def diarize(ctx: StepContext) -> None:
    """HF token as a file (0600 temp file, removed after sending; audit ``kind="secret"`` without sha256)
    -> ``diarize`` -> normalize_turns -> diarization.json -> upsert_speakers (same as the local step)."""
    from voicevault.secrets import get_secret
    from voicevault.speakers.diarize import AUDIO_FILE, FAKE_PIPELINE, resolve_speaker_counts
    from voicevault.speakers.pyannote_backend import HF_TOKEN_SECRET, MSG_NO_TOKEN, is_local_pipeline, msg_gated
    from voicevault.speakers.turns import (
        DIARIZATION_FILE,
        normalize_turns,
        speaker_labels,
        speaker_totals,
        write_diarization,
    )

    cfg = ctx.config
    sid = ctx.session.id
    work = ctx.work_dir()
    if not (work / AUDIO_FILE).exists():
        raise FileNotFoundError(f"前処理済みの音声（{work / AUDIO_FILE}）がありません。先に前処理を実行してください。")
    dcfg = cfg.diarization
    counts = resolve_speaker_counts(ctx.session, dcfg)
    name = dcfg.pipeline
    fake = name == FAKE_PIPELINE
    token: str | None = None
    if not fake:
        if is_local_pipeline(name):
            raise ColabError(_msg_local_pipeline(name))
        token = get_secret(HF_TOKEN_SECRET)
        if not token:
            raise ColabError(MSG_NO_TOKEN)
    ctx.progress(0.0)

    session = _session(ctx)
    parts = ensure_parts(ctx, session, progress=_span(ctx.progress, 0.0, 0.2))
    token_rel = None
    if token:
        token_rel = f"{REMOTE_SECRETS}/{secrets.token_hex(8)}.token"
        send_secret(ctx, session, token, token_rel)
        token = None
    out_rel = f"{sid}/diarization.json"
    try:
        session.call(
            "diarize",
            {
                "parts": parts,
                "pipeline": name,
                "kwargs": counts.kwargs(),
                "token_path": token_rel,
                "out": out_rel,
                "fake": fake,
            },
            progress=_span(ctx.progress, 0.2, 0.97),
            timeout=cfg.colab.exec_timeout_seconds,
            session_id=sid,
        )
    except RemoteError as e:
        if "HubAccessError" in str(e):
            raise ColabError(msg_gated(name)) from e
        if "HubNetworkError" in str(e):
            raise ColabError(_msg_network(name)) from e
        raise
    try:
        turns = normalize_turns(_items(_download_json(ctx, session, out_rel), "turns"))
    except (KeyError, TypeError, ValueError, AttributeError) as e:
        raise ColabError("Colab の VM から受け取った話者分離の結果の形式が正しくありません。") from e
    write_diarization(work / DIARIZATION_FILE, name, turns)
    with ctx.repo.transaction():
        ctx.repo.clear_speaker_merges(sid)  # like the local step (design §21)
        ctx.repo.upsert_speakers(sid, speaker_totals(turns))
    ctx.log.info(
        "colab diarize: session %s, pipeline %s, %d turns, %d speakers",
        sid,
        name,
        len(turns),
        len(speaker_labels(turns)),
    )
    ctx.progress(1.0)


# --- summarize -----------------------------------------------------------------------------------


class ColabOllamaClient(llm.OllamaClient):
    """OllamaClient for Ollama on the VM: Colab-specific messages; unloading never fails the step."""

    def release(self) -> None:
        try:
            super().release()
        except ColabError as e:
            llm.log.warning("unloading the model on the Colab VM failed: %s", e)

    def _connect_error(self, url: str) -> str:
        return "Colab の VM 上の Ollama に接続できませんでした。もう一度処理してください。"

    def _model_missing(self) -> str:
        return (
            f"モデル「{self.cfg.llm.model}」が Colab の VM 上の Ollama にありません。"
            "設定の colab.llm.model を確認してください。"
        )


def overrides_for(cfg: Config, model: str | None = None) -> dict:
    """``run_cfg.llm`` settings for Ollama on the VM (``colab.llm``); ``model`` is the one chosen for the
    VM's accelerator (default: ``colab.llm.model``)."""
    c = cfg.colab.llm
    return {"provider": "ollama", "base_url": OLLAMA_BASE_URL, "model": model or c.model, "num_ctx": c.num_ctx}


def llm_overrides(ctx: StepContext, model: str | None = None) -> dict:
    """:func:`overrides_for` with the step's config."""
    return overrides_for(ctx.config, model)


@dataclass
class ColabLlm:
    """Ollama on the rented VM, ready to answer (see :func:`prepare_llm`)."""

    session: ColabSession
    model: str
    memo_key: str
    overrides: dict
    run_cfg: Config
    transport: ColabTransport
    client: ColabOllamaClient

    def forget(self) -> None:
        """Ollama may have died: set it up again on the next use of this VM."""
        self.session.memo().discard(self.memo_key)


def setup_llm(
    cfg: Config,
    session: ColabSession,
    *,
    session_id: str | None,
    progress: Callable[[float], None] | None = None,
) -> str:
    """``llm_setup`` for the model of the VM's accelerator, once per VM (memo ``llm:<model>``).

    Returns the model name. Shared by the summarize step and questions about a recording (design §17).
    """
    accelerator = getattr(session, "accelerator", "") or ""
    model = cfg.colab.llm.model_for(accelerator)
    key = f"llm:{model}"
    memo = session.memo()
    if key not in memo:
        info = session.call(
            "llm_setup",
            {"model": model, "fake": cfg.llm.provider == "fake"},
            progress=progress,
            timeout=cfg.colab.exec_timeout_seconds,
            session_id=session_id,
        )
        memo.add(key)
        llm.log.info("colab: ollama %s ready with %s", info.get("ollama") or "?", model)
    return model


def prepare_llm(
    cfg: Config,
    session: ColabSession,
    *,
    session_id: str | None,
    tmp_dir: Path | None = None,
    progress: Callable[[float], None] | None = None,
    llm_settings: dict | None = None,
) -> ColabLlm:
    """:func:`setup_llm`, then an Ollama client that talks to the VM through :class:`ColabTransport`.

    ``llm_settings`` sets further ``run_cfg.llm`` fields (e.g. ``keep_alive``) on top of the overrides.
    """
    model = setup_llm(cfg, session, session_id=session_id, progress=progress)
    overrides = overrides_for(cfg, model)
    run_cfg = cfg.model_copy(deep=True)
    for k, v in {**overrides, **(llm_settings or {})}.items():
        setattr(run_cfg.llm, k, v)
    transport = ColabTransport(
        session,
        session_id=session_id,
        fake=cfg.llm.provider == "fake",
        tmp_dir=tmp_dir,
        default_timeout=cfg.colab.exec_timeout_seconds,
    )
    return ColabLlm(
        session=session,
        model=model,
        memo_key=f"llm:{model}",
        overrides=overrides,
        run_cfg=run_cfg,
        transport=transport,
        client=ColabOllamaClient(run_cfg, transport),
    )


def summarize(ctx: StepContext) -> None:
    """``llm_setup`` (once per VM) -> ``summarize_session(..., client=OllamaClient(run_cfg,
    transport=ColabTransport), location="colab")``. An empty transcript is stored without the VM."""
    from voicevault.summarize.summarize import format_transcript, summarize_session

    cfg = ctx.config
    sid = ctx.session.id
    ctx.progress(0.0)
    if not format_transcript(ctx.repo.list_segments(sid), ctx.repo.list_speakers(sid)).strip():
        # Nothing to send: the placeholder summary is made here, without the LLM.
        summary = summarize_session(cfg, ctx.repo, sid, progress=ctx.progress, location="local")
        ctx.progress(1.0)
        ctx.log.info("empty transcript: summary version %d stored without using Colab", summary.version)
        return

    session = _session(ctx)
    accelerator = getattr(session, "accelerator", "") or ""
    ctx.log.info("colab summarize: model %s (accelerator %s)", cfg.colab.llm.model_for(accelerator), accelerator or "?")
    vm_llm = prepare_llm(cfg, session, session_id=sid, tmp_dir=ctx.paths.run, progress=_span(ctx.progress, 0.0, 0.3))
    ctx.progress(0.3)
    try:
        summary = summarize_session(
            cfg,
            ctx.repo,
            sid,
            progress=_span(ctx.progress, 0.3, 0.99),
            client=vm_llm.client,
            location="colab",
            llm_overrides=vm_llm.overrides,
        )
    except ColabError:
        vm_llm.forget()  # Ollama may have died: set it up again next time
        raise
    ctx.progress(1.0)
    ctx.log.info(
        "colab summarize: summary version %d stored (template=%s, model=%s, %d requests)",
        summary.version,
        summary.template,
        summary.model,
        vm_llm.transport.requests,
    )
