"""Request-scoped helpers: config, paths, a per-request repository, and shared lookups."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager

from fastapi import HTTPException, Request

from voicevault.config import Config
from voicevault.db import Repository, open_repo
from voicevault.ids import is_valid_id
from voicevault.models import JobState, Session
from voicevault.paths import Paths
from voicevault.summarize import templates as summarize_templates

log = logging.getLogger("voicevault.web")


def cfg_of(request: Request) -> Config:
    return request.app.state.cfg


def paths_of(request: Request) -> Paths:
    return request.app.state.paths


@contextmanager
def open_db(request: Request) -> Iterator[Repository]:
    """Open a repository for this request and always close it."""
    repo = open_repo(paths_of(request))
    try:
        yield repo
    finally:
        repo.close()


def require_session(repo: Repository, sid: str) -> Session:
    """The session, or a 404. Malformed IDs are 404 as well (they never reach the file system)."""
    session = repo.get_session(sid) if is_valid_id(sid) else None
    if session is None:
        raise HTTPException(404, "セッションが見つかりません。")
    return session


def has_running_job(repo: Repository, sid: str) -> bool:
    return any(JobState(j.state) is JobState.running for j in repo.list_jobs(sid))


def require_idle(repo: Repository, sid: str) -> None:
    if has_running_job(repo, sid):
        raise HTTPException(409, "処理中のため実行できません。完了してからやり直してください。")


def template_names(cfg: Config) -> list[str] | None:
    """Names of the available summary templates, or None when the template module is not available."""
    try:
        return [t.name for t in summarize_templates.list_templates(cfg)]
    except NotImplementedError:
        return None
    except Exception:  # noqa: BLE001 - a broken user template must not break the UI
        log.exception("listing templates failed")
        return None


def check_template(cfg: Config, name: str) -> str:
    """Validate a template name against the installed templates (400 if unknown)."""
    name = name.strip()
    if not name or len(name) > 100 or "/" in name or "\\" in name or ".." in name:
        raise HTTPException(400, "テンプレート名が正しくありません。")
    names = template_names(cfg)
    if names is not None and name not in names:
        raise HTTPException(400, f"テンプレート「{name}」は見つかりません。")
    return name
