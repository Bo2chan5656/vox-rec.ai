"""JSON API for the processing queue: what runs, what waits and why (design §20).

Writes need ``X-VoiceVault: 1`` like the rest."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Body, HTTPException, Request
from pydantic import BaseModel, ConfigDict

from voicevault.config import Config
from voicevault.ids import parse_iso
from voicevault.jobs.overview import QueueOverview, queue_overview
from voicevault.jobs.spawn import spawn_background_runner
from voicevault.web.deps import cfg_of, log, open_db, paths_of
from voicevault.web.render import queue_item_dict

router = APIRouter(prefix="/api")

START_GRACE_S = 10.0  # after queuing, a runner is on its way: do not say yet that nothing will start

MSG_NOTHING = "待っている処理はありません。"
MSG_ALREADY = "すでに処理中です。待っている録音は順番に処理します。"
MSG_ALREADY_FORCE = "今の処理が終わってから、もう一度押してください。"
MSG_STARTED = "処理を始めます。"
MSG_STARTED_BLOCKED = "処理を始めます。実行条件を満たしていない録音は待ったままです。"


class RunBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    force: bool = False  # ignore the power / idle run condition


def summary_label(ov: QueueOverview) -> str:
    """Text of the header indicator."""
    running = int(ov.running is not None) + int(ov.question is not None)
    waiting = len(ov.waiting) + ov.questions_waiting
    parts = []
    if running:
        parts.append(f"処理中 {running}")
    if waiting:
        parts.append(f"待ち {waiting}")
    return "・".join(parts) or "処理なし"


def _just_queued(ov: QueueOverview) -> bool:
    now = datetime.now().astimezone()
    for item in ov.waiting:
        try:
            if item.queued_at and 0 <= (now - parse_iso(item.queued_at)).total_seconds() < START_GRACE_S:
                return True
        except ValueError:
            continue
    return False


def hint_for(cfg: Config, ov: QueueOverview) -> str | None:
    """What the user has to do for the waiting work to go on; None while it goes on by itself.

    The run-once agent starts a runner every 15 minutes (``launchd.RUNONCE_INTERVAL_S``). Without it
    nothing does, not even connecting the charger.
    """
    if not ov.can_start:
        return None
    idle = cfg.run_condition == "on_idle"
    if ov.agent_installed:
        if not ov.blocked_by_condition:
            return None
        if idle:
            return f"{cfg.idle_minutes:g} 分以上操作しないでいると、15 分ごとの自動実行のときに処理を始めます。"
        return "電源につなぐと、15 分以内に自動で処理を始めます。"
    if ov.blocked_by_condition:
        if idle:
            return (
                "待っている処理は自動では始まりません。処理するには「条件を待たずに今すぐ処理する」を押してください。"
            )
        return (
            "電源につないだだけでは始まりません。つないでから「今すぐ処理する」を押してください。"
            "電池のまま処理するときは「条件を待たずに今すぐ処理する」を押してください。"
        )
    if _just_queued(ov):
        return None
    return "待っている処理は自動では始まりません。「今すぐ処理する」を押してください。"


def overview_dict(cfg: Config, ov: QueueOverview) -> dict:
    return {
        "runner_active": ov.runner_active,
        "running": queue_item_dict(ov.running) if ov.running else None,
        "waiting": [queue_item_dict(i) for i in ov.waiting],
        "question": {**ov.question, "url": f"/sessions/{ov.question['session_id']}#qa-card"} if ov.question else None,
        "questions_waiting": ov.questions_waiting,
        "failed": ov.failed,
        "stopped": ov.stopped,
        "can_start": ov.can_start,
        "blocked_by_condition": ov.blocked_by_condition,
        "agent_installed": ov.agent_installed,
        "summary_label": summary_label(ov),
        "hint": hint_for(cfg, ov),
    }


@router.get("/queue")
def get_queue(request: Request) -> dict:
    cfg = cfg_of(request)
    with open_db(request) as repo:
        return overview_dict(cfg, queue_overview(cfg, repo, paths_of(request)))


@router.post("/queue/run")
def run_queue(request: Request, body: Annotated[RunBody | None, Body()] = None) -> dict:
    """Start one runner for what waits. Only on the user's request: nothing here starts one by itself (§14)."""
    cfg = cfg_of(request)
    force = body.force if body else False
    with open_db(request) as repo:
        ov = queue_overview(cfg, repo, paths_of(request))
    if not ov.waiting and not ov.questions_waiting:
        raise HTTPException(409, MSG_NOTHING)
    if ov.runner_active:
        return {"started": False, "message": MSG_ALREADY_FORCE if force else MSG_ALREADY}
    spawn_background_runner(cfg.source_path, force=force)
    log.info("queue: runner started from the web UI (force=%s)", force)
    return {"started": True, "message": MSG_STARTED_BLOCKED if ov.blocked_by_condition and not force else MSG_STARTED}
