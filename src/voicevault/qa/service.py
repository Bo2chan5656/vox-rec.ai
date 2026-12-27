"""Questions about a recording: registering, answering, and what the UI shows (design §17).

The web UI and ``voicevault ask`` call :func:`ask` (validates and stores a ``pending`` question) and
start the runner, which owns the only Colab VM and answers questions before pipeline jobs with
:func:`answer_pending`. LLM and Colab errors fail the question with a short Japanese message (no
retries). Question, answer, memo and prompt text are never logged: only ids, counts, lengths and modes.
"""

from __future__ import annotations

import logging
import traceback
from typing import TYPE_CHECKING, Literal

from voicevault.ids import now_iso
from voicevault.jobs.locations import resolve_location
from voicevault.models import QA_STATE_LABELS, QaMessage, QaState, Step
from voicevault.paths import atomic_write_text
from voicevault.qa.prompt import (
    MSG_NO_MATERIAL,
    PromptTooLarge,
    build_prompt,
    history_pairs,
    session_info,
)
from voicevault.summarize import llm
from voicevault.summarize.names import summary_text
from voicevault.summarize.summarize import format_transcript, guarded_chat

if TYPE_CHECKING:
    from pathlib import Path

    from voicevault.config import Config
    from voicevault.db import Repository
    from voicevault.models import Session
    from voicevault.paths import Paths

log = logging.getLogger("voicevault.qa")

Location = Literal["local", "colab"]
LOCATIONS: tuple[str, ...] = ("local", "colab")
LOCATION_LABELS: dict[str, str] = {"local": "Mac", "colab": "Colab"}
RELEASE_FILE = "qa_release"  # run/qa_release: asks the runner to return the VM kept for questions
QA_STEP = "qa"  # runner.json "step" while a question is being answered
MAX_ERROR_CHARS = 300

MSG_EMPTY_QUESTION = "質問を入力してください。"
MSG_BAD_LOCATION = "処理場所は local（Mac）か colab（Colab）で指定してください。"
MSG_COLAB_UNAVAILABLE = "Colab の VM を借りられませんでした。Mac で質問するか、時間をおいてもう一度お試しください。"
MSG_STOPPED = "回答を中止しました。"
MSG_SESSION_GONE = "録音が見つかりません。"


def msg_too_long(limit: int) -> str:
    return f"質問が長すぎます（{limit} 文字まで）。"


def _short(text: str) -> str:
    text = text.strip().splitlines()[0] if text.strip() else ""
    return text if len(text) <= MAX_ERROR_CHARS else text[: MAX_ERROR_CHARS - 1] + "…"


# --- registering -----------------------------------------------------------------------------------


def default_location(cfg: Config, session: Session | None) -> Location:
    """Where questions about ``session`` are answered by default: where its summary is made."""
    return resolve_location(cfg, session, Step.summarize)


def has_material(repo: Repository, sid: str) -> bool:
    """Whether the recording has transcript segments or a summary to answer from."""
    row = repo.conn.execute("SELECT 1 FROM segments WHERE session_id = ? AND trim(text) != '' LIMIT 1", (sid,))
    if row.fetchone() is not None:
        return True
    latest = repo.latest_summary(sid)
    return latest is not None and bool(latest.markdown.strip())


def ask(cfg: Config, repo: Repository, sid: str, question: str, location: str | None) -> QaMessage:
    """Validate and store a ``pending`` question. ``location`` None means :func:`default_location`.

    Raises ``LookupError`` if the recording does not exist and ``ValueError`` (Japanese) otherwise.
    """
    session = repo.get_session(sid)
    if session is None:
        raise LookupError(MSG_SESSION_GONE)
    text = (question or "").strip()
    if not text:
        raise ValueError(MSG_EMPTY_QUESTION)
    limit = cfg.qa.max_question_chars
    if len(text) > limit:
        raise ValueError(msg_too_long(limit))
    loc = default_location(cfg, session) if location is None else location
    if loc not in LOCATIONS:
        raise ValueError(MSG_BAD_LOCATION)
    if not has_material(repo, sid):
        raise ValueError(MSG_NO_MATERIAL)
    m = repo.add_question(sid, text, loc)
    log.info("question %d registered for session %s (%s, %d chars)", m.id, sid, loc, len(text))
    return m


# --- answering ---------------------------------------------------------------------------------------


def local_client(cfg: Config) -> tuple[llm.LLMClient, str]:
    """The Mac's LLM (``llm.*``) with ``keep_alive = qa.keep_alive``, and its model name."""
    run_cfg = cfg.model_copy(deep=True)
    run_cfg.llm.keep_alive = cfg.qa.keep_alive
    return llm.make_client(run_cfg), run_cfg.llm.model


class _Unanswerable(Exception):  # noqa: N818
    """The question cannot be answered (Japanese message): the recording or its material is gone."""


def _fail(repo: Repository, qid: int, error: str) -> QaMessage | None:
    return repo.update_question(qid, state=QaState.failed, error=_short(error), answered_at=now_iso())


def answer_pending(
    cfg: Config,
    repo: Repository,
    qid: int,
    client: llm.LLMClient,
    *,
    location: str,
    model: str,
    num_ctx: int | None = None,
) -> QaMessage:
    """Answer question ``qid`` with ``client``: prompt -> ``guarded_chat`` -> stored as ``done``.

    The question becomes ``running`` first (if it is still pending). ``num_ctx`` is the context of the
    model that answers (default ``llm.num_ctx``; ``colab.llm.num_ctx`` on Colab). LLM / Colab errors
    and a prompt that cannot be built make it ``failed`` with a short Japanese ``error``; other
    exceptions are failed too (the traceback goes to the log). ``BaseException`` such as the runner's
    stop passes through, and so does ``ColabUnavailable`` (the caller fails the question with
    :data:`MSG_COLAB_UNAVAILABLE`). Raises ``LookupError`` if the question does not exist.
    """
    from voicevault.colab.errors import ColabError, ColabUnavailable

    m = repo.get_question(qid)
    if m is None:
        raise LookupError(f"question not found: {qid}")
    if m.state is QaState.pending:
        repo.claim_question(qid)
    sid = m.session_id
    ctx = int(num_ctx or cfg.llm.num_ctx)
    try:
        session = repo.get_session(sid)
        if session is None:
            raise _Unanswerable(MSG_SESSION_GONE)
        segments = repo.list_segments(sid)
        speakers = repo.list_speakers(sid)
        latest = repo.latest_summary(sid)
        transcript = format_transcript(segments, speakers)
        if not transcript.strip() and not (latest and latest.markdown.strip()):
            raise _Unanswerable(MSG_NO_MATERIAL)
        history = history_pairs(repo.list_questions(sid), before_id=qid, turns=cfg.qa.history_turns)
        prompt = build_prompt(
            m.question,
            transcript=transcript,
            summary=summary_text(repo, latest) if latest else None,  # current speaker names (design §18)
            info=session_info(session, segments, speakers),
            num_ctx=ctx,
            history=history,
            summary_max_chars=cfg.qa.summary_max_chars,
            previous_question=history[-1][0] if history else None,
            memo=session.memo,
            memo_max_chars=cfg.qa.memo_max_chars,
        )
        log.info(
            "question %d (session %s): %s on %s, mode %s, ~%d/%d tokens, transcript %d chars, summary %d chars, "
            "memo %d chars, %d earlier turns",
            qid, sid, model, location, prompt.context_mode, prompt.tokens, prompt.budget,
            prompt.transcript_chars, prompt.summary_chars, prompt.memo_chars, prompt.history_turns,
        )  # fmt: skip
        answer = guarded_chat(client, prompt.messages, cfg, "qa").strip()
        if not answer:
            raise llm.LLMError("LLM の応答が空でした。もう一度質問してください。")
    except ColabUnavailable:
        raise  # the runner fails the question with MSG_COLAB_UNAVAILABLE and stops using Colab
    except (llm.LLMError, ColabError, PromptTooLarge, _Unanswerable) as e:
        log.warning("question %d (session %s) failed: %s", qid, sid, type(e).__name__)
        return _fail(repo, qid, str(e) or type(e).__name__) or m
    except Exception as e:  # noqa: BLE001 - a question must end in a state, never stay running
        log.error("question %d (session %s) failed:\n%s", qid, sid, traceback.format_exc())
        return _fail(repo, qid, f"回答の作成中にエラーが起きました（{type(e).__name__}）。") or m
    done = repo.update_question(
        qid,
        state=QaState.done,
        answer=answer,
        model=model,
        context_mode=prompt.context_mode,
        error=None,
        answered_at=now_iso(),
    )
    log.info("question %d (session %s) answered: %d chars", qid, sid, len(answer))
    return done or m


def mark_failed(repo: Repository, qid: int, error: str) -> QaMessage | None:
    """Fail a question without asking the LLM (e.g. Colab could not be rented)."""
    return _fail(repo, qid, error)


def mark_cancelled(repo: Repository, qid: int, error: str = MSG_STOPPED) -> QaMessage | None:
    return repo.update_question(qid, state=QaState.cancelled, error=error, answered_at=now_iso())


# --- display ---------------------------------------------------------------------------------------------


def message_dict(m: QaMessage) -> dict:
    """A question for the API and the session page."""
    state = QaState(m.state)
    return {
        "id": m.id,
        "question": m.question,
        "answer": m.answer,
        "state": state.value,
        "state_label": QA_STATE_LABELS.get(state, state.value),
        "location": m.location,
        "location_label": LOCATION_LABELS.get(m.location, m.location),
        "model": m.model,
        "error": m.error,
        "context_mode": m.context_mode,
        "created_at": m.created_at,
        "answered_at": m.answered_at,
    }


def release_path(paths: Paths) -> Path:
    return paths.run / RELEASE_FILE


def vm_status(paths: Paths) -> dict:
    """The Colab VM kept for questions: ``{"open", "accelerator", "idle_until"}`` (from ``runner.json``)."""
    from voicevault.jobs.control import live_runner

    info = live_runner(paths)
    vm = info.get("qa_vm") if info else None
    if not isinstance(vm, dict):
        return {"open": False, "accelerator": None, "idle_until": None}
    return {"open": True, "accelerator": vm.get("accelerator"), "idle_until": vm.get("idle_until")}


def runner_status(paths: Paths) -> dict:
    """What the runner is doing: ``{"running", "session_id", "step"}``."""
    from voicevault.jobs.control import live_runner

    info = live_runner(paths)
    if info is None:
        return {"running": False, "session_id": None, "step": None}
    return {"running": True, "session_id": info.get("session_id"), "step": info.get("step")}


def request_release(paths: Paths) -> None:
    """Ask the runner to return the VM it keeps for questions now (``run/qa_release``)."""
    paths.run.mkdir(parents=True, exist_ok=True)
    atomic_write_text(release_path(paths), now_iso() + "\n")
    log.info("release of the question VM requested")


__all__ = [
    "LOCATION_LABELS",
    "MSG_COLAB_UNAVAILABLE",
    "MSG_STOPPED",
    "QA_STEP",
    "RELEASE_FILE",
    "answer_pending",
    "ask",
    "default_location",
    "has_material",
    "local_client",
    "mark_cancelled",
    "mark_failed",
    "message_dict",
    "release_path",
    "request_release",
    "runner_status",
    "vm_status",
]
