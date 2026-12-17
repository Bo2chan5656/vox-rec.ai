"""JSON API for questions about a recording (design §17). Writes need ``X-VoiceVault: 1`` like the rest."""

from __future__ import annotations

import time

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from voicevault.config import Config
from voicevault.jobs.spawn import spawn_background_runner
from voicevault.qa import service as qa
from voicevault.web.deps import cfg_of, log, open_db, paths_of, require_session

router = APIRouter(prefix="/api")

MAX_BODY_QUESTION_CHARS = 100_000  # hard cap of the request body; qa.max_question_chars gives the 400
RESPAWN_INTERVAL_SECONDS = 10.0  # safety net in GET: at most one extra runner start per this many seconds
_monotonic = time.monotonic  # module-level so tests can fake the clock of the throttle only


class QaBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(max_length=MAX_BODY_QUESTION_CHARS)
    location: str | None = None  # local | colab; None = where the recording's summary is made


def _spawn(cfg: Config) -> None:
    spawn_background_runner(cfg.source_path)


@router.get("/sessions/{sid}/qa")
def list_qa(request: Request, sid: str) -> dict:
    cfg = cfg_of(request)
    paths = paths_of(request)
    with open_db(request) as repo:
        session = require_session(repo, sid)
        messages = [qa.message_dict(m) for m in repo.list_questions(sid)]
    runner = qa.runner_status(paths)
    if not runner["running"] and any(m["state"] == "pending" for m in messages):
        _respawn(request, cfg)
    return {
        "messages": messages,
        "vm": qa.vm_status(paths),
        "runner": runner,
        "default_location": qa.default_location(cfg, session),
    }


def _respawn(request: Request, cfg: Config) -> None:
    """A question waits but no runner is alive (e.g. it exited just as the question arrived): start one.

    Starting a runner while another holds the lock is harmless (the new one exits at once); the interval
    only keeps the 2-second UI poll from starting processes in a loop.
    """
    now = _monotonic()
    last = getattr(request.app.state, "qa_last_respawn", None)
    if last is not None and now - last < RESPAWN_INTERVAL_SECONDS:
        return
    request.app.state.qa_last_respawn = now
    log.info("questions are waiting but no runner is alive: starting one")
    _spawn(cfg)


@router.post("/sessions/{sid}/qa")
def post_qa(request: Request, sid: str, body: QaBody) -> dict:
    cfg = cfg_of(request)
    with open_db(request) as repo:
        require_session(repo, sid)
        try:
            m = qa.ask(cfg, repo, sid, body.question, body.location)
        except LookupError:
            raise HTTPException(404, "セッションが見つかりません。") from None
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
    _spawn(cfg)
    return {"message": qa.message_dict(m)}


@router.delete("/sessions/{sid}/qa")
def delete_qa(request: Request, sid: str) -> dict:
    with open_db(request) as repo:
        require_session(repo, sid)
        deleted = repo.delete_questions(sid)
    log.info("session %s: %d question(s) deleted", sid, deleted)
    return {"deleted": deleted}


@router.post("/qa/release")
def release_vm(request: Request) -> dict:
    qa.request_release(paths_of(request))
    return {"ok": True}
