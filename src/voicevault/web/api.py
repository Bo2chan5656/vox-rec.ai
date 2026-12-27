"""JSON API of the web UI (design: web owner F). Every handler opens its own repository."""

from __future__ import annotations

import json
import logging
import mimetypes
import re
import shutil
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, Body, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, StrictInt
from starlette.datastructures import UploadFile
from starlette.requests import ClientDisconnect

from voicevault.audio import AudioProbeError
from voicevault.config import Config
from voicevault.db import Repository
from voicevault.export import markdown as export_markdown
from voicevault.ingest import cut as ingest_cut
from voicevault.ingest import trim as ingest_trim
from voicevault.ingest import upload as ingest_upload
from voicevault.jobs import control
from voicevault.jobs.locations import COLAB_STEPS, locations_for_choice
from voicevault.jobs.overview import queue_overview
from voicevault.jobs.queue import enqueue_session
from voicevault.jobs.spawn import spawn_background_runner
from voicevault.models import JobState, SessionStatus, Step
from voicevault.recorder import client as recorder_client
from voicevault.summarize.memo import normalize_memo
from voicevault.summarize.names import summary_text
from voicevault.web.deps import (
    cfg_of,
    check_template,
    open_db,
    paths_of,
    require_idle,
    require_session,
)
from voicevault.web.library import MAX_DB_ID
from voicevault.web.render import (
    display_status,
    job_dict,
    jobs_active,
    jobs_stoppable,
    memo_stale,
    merged_speakers_list,
    queue_item_dict,
    segment_dict,
    session_dict,
    session_summary_dict,
    speaker_names,
    speakers_list,
    status_label,
    summary_dict,
    summary_meta,
)

log = logging.getLogger("voicevault.web.api")
router = APIRouter(prefix="/api")

UPLOAD_CHUNK = 1024 * 1024
MAX_FORM_FIELD = 8 * 1024 * 1024  # a much too long memo should get our message, not the form parser's
MAX_SPEAKERS = 20
STEP_NAMES = {s.value for s in Step}
COLAB_STEP_NAMES = {s.value for s in COLAB_STEPS}


def _spawn(cfg: Config) -> None:
    spawn_background_runner(cfg.source_path)


# --------------------------------------------------------------------------- request bodies
class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SessionPatch(_Body):
    title: str | None = Field(default=None, max_length=200)
    template: str | None = None
    diarization_enabled: bool | None = None
    num_speakers: int | None = Field(default=None, ge=1, le=MAX_SPEAKERS)
    min_speakers: int | None = Field(default=None, ge=1, le=MAX_SPEAKERS)
    max_speakers: int | None = Field(default=None, ge=1, le=MAX_SPEAKERS)
    locations: dict[str, str] | None = None
    allow_external: bool | None = None
    category_id: StrictInt | None = None  # null = 未分類
    memo: str | None = None  # null or blank = no memo


class ReprocessBody(_Body):
    from_step: Step
    location: Literal["local", "colab"] | None = None


class SummarizeBody(_Body):
    template: str | None = None
    location: Literal["local", "colab"] | None = None


class DiarizeBody(_Body):
    location: Literal["local", "colab"] | None = None


class SpeakerBody(_Body):
    name: str = Field(max_length=100)


class MergeBody(_Body):
    into: str = Field(min_length=1, max_length=100)


class CutBody(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    from_: str = Field(alias="from", max_length=40)
    to: str = Field(max_length=40)
    title: str | None = Field(default=None, max_length=200)


class AutoBody(_Body):
    enabled: bool


class StartBody(_Body):
    device: str | None = Field(default=None, max_length=200)


def _category_exists(repo, cid: int) -> bool:  # noqa: ANN001
    return 0 < cid <= MAX_DB_ID and repo.get_category(cid) is not None


def _checked_memo(text: str | None) -> str | None:
    """The memo as stored; 400 if it is too long."""
    try:
        return normalize_memo(text)
    except ValueError as e:
        raise HTTPException(400, str(e)) from None


def _form_memo(value: object) -> str | None:
    """The ``memo`` field of the upload form (empty/absent = none)."""
    if value is not None and not isinstance(value, str):
        raise HTTPException(400, "メモは文章で送ってください。")
    return _checked_memo(value)


BAD_TRIMS = "トリミングの指定が正しくありません。画面を読み込み直してください。"


def _form_trims(value: object, names: list[str]) -> dict[int, ingest_trim.Trim]:
    """The ``trims`` field of the upload form (empty/absent = none) by index in ``names``; 400 if it is wrong.

    Only what needs no audio is checked here: a range beyond the end of its file is found by the import.
    """
    if value is None or value == "":
        return {}
    try:
        items = json.loads(value) if isinstance(value, str) else None
    except (ValueError, RecursionError):
        items = None
    if not isinstance(items, list):
        raise HTTPException(400, BAD_TRIMS)
    trims: dict[int, ingest_trim.Trim] = {}
    for item in items:
        if not isinstance(item, dict) or set(item) != {"index", "start_ms", "end_ms"}:
            raise HTTPException(400, BAD_TRIMS)
        index = item["index"]
        if any(type(v) is not int for v in item.values()) or not 0 <= index < len(names) or index in trims:
            raise HTTPException(400, BAD_TRIMS)
        trim = ingest_trim.Trim(item["start_ms"], item["end_ms"])
        if trim.start_ms != 0 or trim.end_ms <= 0:  # from 0, even under 1 s may be the whole file: see the import
            try:
                ingest_trim.check_trim(trim, 0)
            except ingest_trim.TrimError as e:
                raise HTTPException(400, f"{names[index]}: {e}") from None
        trims[index] = trim
    return trims


def _form_category(request: Request, value: object) -> int | None:
    """The ``category`` field of the upload form (empty/absent = 未分類); 400 for anything else unknown."""
    text = value.strip() if isinstance(value, str) else ""
    if not text:
        return None
    if re.fullmatch(r"[0-9]{1,19}", text):
        with open_db(request) as repo:
            if _category_exists(repo, int(text)):
                return int(text)
    raise HTTPException(400, "カテゴリが見つかりません。画面を読み込み直してください。")


# --------------------------------------------------------------------------- sessions
@router.get("/sessions")
def list_sessions(request: Request, limit: int = 200, offset: int = 0, status: SessionStatus | None = None) -> dict:
    limit = max(1, min(limit, 1000))
    with open_db(request) as repo:
        sessions = repo.list_sessions(limit=limit, offset=max(0, offset), status=status)
        return {"sessions": [session_summary_dict(s, cfg_of(request)) for s in sessions]}


@router.get("/sessions/{sid}")
def get_session(request: Request, sid: str) -> dict:
    with open_db(request) as repo:
        session = require_session(repo, sid)
        speakers = repo.list_speakers(sid)
        names = speaker_names(speakers)
        latest = repo.latest_summary(sid)
        return {
            "session": session_dict(session, cfg_of(request)),
            "speakers": speakers_list(speakers),
            "merged": merged_speakers_list(repo.list_speaker_merges(sid), speakers),
            "segments": [segment_dict(seg, names) for seg in repo.list_segments(sid)],
            "summary": summary_dict(latest, summary_text(repo, latest)) if latest else None,
            "summaries": [summary_meta(s) for s in repo.list_summaries(sid)],
            "jobs": [job_dict(j) for j in repo.list_jobs(sid)],
            "memo_stale": memo_stale(session, latest),
        }


def _jobs_state(request: Request, sid: str) -> dict:
    """The recording's processing state: ``status`` is the stored one, ``display_status`` what the badge shows
    (a recording that only waits is 「待機中」), ``queue`` its place in the queue or None (design §20)."""
    with open_db(request) as repo:
        session = require_session(repo, sid)
        jobs = repo.list_jobs(sid)
        item = queue_overview(cfg_of(request), repo, paths_of(request)).items().get(sid)
    code, label = display_status(session, item)
    return {
        "status": SessionStatus(session.status).value,
        "status_label": status_label(session.status),
        "display_status": code,
        "display_label": label,
        "active": jobs_active(jobs),
        "stoppable": jobs_stoppable(jobs),
        "jobs": [job_dict(j) for j in jobs],
        "queue": queue_item_dict(item) if item else None,
    }


@router.get("/sessions/{sid}/jobs")
def get_jobs(request: Request, sid: str) -> dict:
    """Light-weight status for polling."""
    return _jobs_state(request, sid)


@router.get("/sessions/{sid}/summaries/{version}")
def get_summary(request: Request, sid: str, version: int) -> dict:
    with open_db(request) as repo:
        require_session(repo, sid)
        for sm in repo.list_summaries(sid):
            if sm.version == version:
                return summary_dict(sm, summary_text(repo, sm))
    raise HTTPException(404, "その版の要約は見つかりません。")


@router.patch("/sessions/{sid}")
def patch_session(request: Request, sid: str, body: SessionPatch) -> dict:
    cfg = cfg_of(request)
    given = body.model_dump(exclude_unset=True)
    fields: dict = {}
    with open_db(request) as repo:
        session = require_session(repo, sid)
        if "title" in given:
            title = (given["title"] or "").strip()
            fields["title"] = title or None
        if given.get("template") is not None:
            fields["template"] = check_template(cfg, given["template"])
        if given.get("diarization_enabled") is not None:
            fields["diarization_enabled"] = given["diarization_enabled"]
        if given.get("allow_external") is not None:
            fields["allow_external"] = given["allow_external"]
        for key in ("num_speakers", "min_speakers", "max_speakers"):
            if key in given:
                fields[key] = given[key]
        lo = fields.get("min_speakers", session.min_speakers)
        hi = fields.get("max_speakers", session.max_speakers)
        if lo is not None and hi is not None and lo > hi:
            raise HTTPException(400, "話者数の最小値は最大値以下にしてください。")
        if given.get("locations") is not None:
            locations = given["locations"]
            if any(k not in STEP_NAMES for k in locations):
                raise HTTPException(400, "処理場所の指定が正しくありません。")
            if any(k not in COLAB_STEP_NAMES for k in locations):
                raise HTTPException(400, "Colab で処理できるのは文字起こし・話者分離・要約だけです。")
            if any(v not in ("local", "colab") for v in locations.values()):
                raise HTTPException(400, "処理場所は local か colab で指定してください。")
            fields["locations"] = locations
        if "memo" in given:
            fields["memo"] = _checked_memo(given["memo"])
        with repo.transaction():  # the category must not disappear between the check and the update
            if "category_id" in given:
                cid = given["category_id"]
                if cid is not None and not _category_exists(repo, cid):
                    raise HTTPException(400, "カテゴリが見つかりません。")
                fields["category_id"] = cid
            updated = repo.update_session(sid, **fields) if fields else session
        return {"session": session_dict(updated, cfg), "memo_stale": memo_stale(updated, repo.latest_summary(sid))}


def _rmtree(path: Path) -> bool:
    """Remove a directory tree, making read-only entries writable when needed."""

    def onerror(func, p, _exc):  # noqa: ANN001
        Path(p).parent.chmod(0o700)
        Path(p).chmod(0o600)
        func(p)

    try:
        shutil.rmtree(path, onerror=onerror)
    except OSError:
        log.exception("failed to remove %s", path)
        return False
    return True


@router.delete("/sessions/{sid}")
def delete_session(request: Request, sid: str) -> dict:
    paths = paths_of(request)
    with open_db(request) as repo:
        require_session(repo, sid)
        require_idle(repo, sid)
        repo.delete_session(sid)
    session_dir = paths.session_dir(sid)
    removed = True
    if session_dir.exists():
        # Never follow a symlink out of the sessions tree.
        if session_dir.is_symlink() or not session_dir.resolve().is_relative_to(paths.sessions.resolve()):
            raise HTTPException(500, "セッションのフォルダが想定外の場所にあるため、ファイルは削除しませんでした。")
        removed = _rmtree(session_dir)
    return {"deleted": True, "files_removed": removed}


# --------------------------------------------------------------------------- processing
def _enqueue(request: Request, sid: str, from_step: Step, *, before=None) -> dict:
    cfg = cfg_of(request)
    with open_db(request) as repo:
        require_session(repo, sid)
        require_idle(repo, sid)
        if before is not None:
            before(repo)
        enqueue_session(repo, sid, from_step=from_step)
        status = repo.get_session(sid).status  # type: ignore[union-attr]
    _spawn(cfg)
    return {"queued": True, "from_step": from_step.value, "status": SessionStatus(status).value}


def _set_locations(sid: str, location: str | None, steps: tuple[Step, ...]):  # noqa: ANN202
    """A ``before`` hook that stores an explicit per-session choice for ``steps`` (no-op without one)."""

    def before(repo) -> None:  # noqa: ANN001
        if location is None:
            return
        session = repo.get_session(sid)
        merged = dict(session.locations) if session and isinstance(session.locations, dict) else {}
        merged.update({s.value: location for s in steps})
        repo.update_session(sid, locations=merged)

    return before


@router.post("/sessions/{sid}/reprocess")
def reprocess(request: Request, sid: str, body: ReprocessBody) -> dict:
    return _enqueue(request, sid, body.from_step, before=_set_locations(sid, body.location, COLAB_STEPS))


@router.post("/sessions/{sid}/diarize")
def diarize(request: Request, sid: str, body: Annotated[DiarizeBody | None, Body()] = None) -> dict:
    set_location = _set_locations(sid, body.location if body else None, (Step.diarize,))

    def before(repo) -> None:  # noqa: ANN001
        repo.update_session(sid, diarization_enabled=True)
        set_location(repo)

    return _enqueue(request, sid, Step.diarize, before=before)


@router.post("/sessions/{sid}/summarize")
def summarize(request: Request, sid: str, body: Annotated[SummarizeBody | None, Body()] = None) -> dict:
    cfg = cfg_of(request)
    template = check_template(cfg, body.template) if body and body.template else None
    set_location = _set_locations(sid, body.location if body else None, (Step.summarize,))

    def before(repo) -> None:  # noqa: ANN001
        if template is not None:
            repo.update_session(sid, template=template)
        set_location(repo)

    return _enqueue(request, sid, Step.summarize, before=before)


@router.post("/sessions/{sid}/stop")
def stop(request: Request, sid: str) -> dict:
    """Stop this session's processing (design §14). Runs in the worker thread pool (may wait ~15 s)."""
    cfg = cfg_of(request)
    with open_db(request) as repo:
        require_session(repo, sid)
    try:
        result = control.request_stop(cfg, session_id=sid)
    except LookupError:
        raise HTTPException(404, "セッションが見つかりません。") from None
    return {**result.to_dict(), **_jobs_state(request, sid)}


# --------------------------------------------------------------------------- speakers, cut, export
def _requeue_export(repo: Repository, sid: str) -> bool:
    """Queue export.md again after the speakers changed, like `speakers rename` (False: never processed)."""
    if not repo.list_jobs(sid):
        return False
    enqueue_session(repo, sid, only=[Step.export])
    return True


@router.put("/sessions/{sid}/speakers/{label}")
def rename_speaker(request: Request, sid: str, label: str, body: SpeakerBody) -> dict:
    with open_db(request) as repo:
        require_session(repo, sid)
        try:
            repo.rename_speaker(sid, label, body.name)
        except LookupError:
            raise HTTPException(404, "話者が見つかりません。") from None
        speakers = speakers_list(repo.list_speakers(sid))
        refresh_export = _requeue_export(repo, sid)
    if refresh_export:
        _spawn(cfg_of(request))
    return {"speakers": speakers}


def _change_merge(request: Request, sid: str, change: Callable[[Repository], object], missing: str) -> dict:
    """Merge or unmerge speakers and answer with the new state, all in one transaction (design §21)."""
    with open_db(request) as repo:
        require_session(repo, sid)
        with repo.transaction():
            # These steps would undo the change or overwrite it when they finish.
            unfinished = (JobState.pending, JobState.running, JobState.waiting_colab)
            if any(j.step in (Step.diarize, Step.assign) and j.state in unfinished for j in repo.list_jobs(sid)):
                raise HTTPException(
                    409,
                    "話者分離の処理中（または順番待ち）のため、今は変更できません。終わってからやり直してください。",
                )
            try:
                change(repo)
            except LookupError:
                raise HTTPException(404, missing) from None
            refresh_export = _requeue_export(repo, sid)
            speakers = repo.list_speakers(sid)
            rows = repo.conn.execute("SELECT speaker FROM segments WHERE session_id = ? ORDER BY seq", (sid,))
            result = {
                "speakers": speakers_list(speakers),
                "merged": merged_speakers_list(repo.list_speaker_merges(sid), speakers),
                "segment_speakers": [r["speaker"] for r in rows],
            }
    if refresh_export:
        _spawn(cfg_of(request))
    return result


@router.post("/sessions/{sid}/speakers/{label}/merge")
def merge_speaker(request: Request, sid: str, label: str, body: MergeBody) -> dict:
    if label == body.into:
        raise HTTPException(400, "同じ話者どうしは統合できません。")
    return _change_merge(
        request,
        sid,
        lambda repo: repo.merge_speakers(sid, label, body.into),
        "話者が見つかりません。ほかの画面で変更された可能性があります。",
    )


@router.delete("/sessions/{sid}/speakers/{label}/merge")
def unmerge_speaker(request: Request, sid: str, label: str) -> dict:
    return _change_merge(
        request,
        sid,
        lambda repo: repo.unmerge_speaker(sid, label),
        "統合した話者が見つかりません。ほかの画面で変更された可能性があります。",
    )


@router.post("/sessions/{sid}/cut")
def cut(request: Request, sid: str, body: CutBody) -> dict:
    cfg = cfg_of(request)
    paths = paths_of(request)
    title = (body.title or "").strip() or None
    with open_db(request) as repo:
        session = require_session(repo, sid)
        try:
            start_ms = ingest_cut.parse_time_spec(body.from_, session)
            end_ms = ingest_cut.parse_time_spec(body.to, session)
            if start_ms >= end_ms:
                raise HTTPException(400, "終了位置は開始位置より後にしてください。")
            new_sid = ingest_cut.cut_session(cfg, repo, paths, sid, start_ms, end_ms, title=title)
        except NotImplementedError:
            raise HTTPException(501, "切り出し機能はまだ実装されていません。") from None
        except ValueError as e:
            raise HTTPException(400, str(e) or "範囲の指定が正しくありません。") from None
        if not repo.list_jobs(new_sid):  # cut_session may already have queued it
            enqueue_session(repo, new_sid)
    _spawn(cfg)
    return {"session_id": new_sid, "start_ms": start_ms, "end_ms": end_ms}


@router.get("/sessions/{sid}/export.md")
def export_md(request: Request, sid: str) -> Response:
    with open_db(request) as repo:
        require_session(repo, sid)
        try:
            text = export_markdown.render_session(repo, sid)
        except NotImplementedError:
            raise HTTPException(501, "書き出し機能はまだ実装されていません。") from None
    return Response(
        text,
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{sid}.md"'},
    )


# --------------------------------------------------------------------------- audio
@router.get("/sessions/{sid}/audio")
def audio(request: Request, sid: str) -> Response:
    """Serve work/audio16k.wav, else the first source file. Range requests are handled by FileResponse."""
    paths = paths_of(request)
    with open_db(request) as repo:
        require_session(repo, sid)
        sources = repo.list_source_files(sid)
    candidate = paths.work_dir(sid) / "audio16k.wav"
    if not candidate.is_file() and sources:
        candidate = paths.abs(sources[0].path)
    if not candidate.is_file() or not candidate.resolve().is_relative_to(paths.data_dir.resolve()):
        raise HTTPException(404, "音声ファイルが見つかりません。")
    media_type = mimetypes.guess_type(candidate.name)[0] or "application/octet-stream"
    return FileResponse(candidate, media_type=media_type, headers={"Cache-Control": "private, no-cache"})


# --------------------------------------------------------------------------- upload
_UNSAFE = re.compile(r"[^\w.\- ()（）・ー]")


def safe_filename(name: str | None) -> str:
    """Base name only (no directories), with odd characters replaced and a bounded length."""
    base = Path((name or "").replace("\\", "/")).name.strip().lstrip(".")
    base = _UNSAFE.sub("_", base)
    if not base:
        return "upload"
    stem, dot, ext = base.rpartition(".")
    if dot and len(base) > 150:
        return stem[: 150 - len(ext) - 1] + "." + ext
    return base[:150]


def picked_filename(name: str | None) -> str:
    """The file name as the user knows it, for messages (:func:`safe_filename` is what it is saved as)."""
    base = "".join(c for c in (name or "").replace("\\", "/").rpartition("/")[2] if c.isprintable())
    return base[:255] or safe_filename(name)


async def _save_upload(item: UploadFile, slot: Path) -> Path:
    """Write one uploaded file into its own new directory ``slot``."""
    await run_in_threadpool(slot.mkdir, 0o700, True)
    dest = slot / safe_filename(item.filename)
    with dest.open("wb") as out:
        while chunk := await item.read(UPLOAD_CHUNK):
            await run_in_threadpool(out.write, chunk)
    return dest


def _run_import(
    cfg: Config,
    paths,  # noqa: ANN001
    files: list[Path],
    title: str | None,
    template: str | None = None,
    locations: dict[str, str] | None = None,
    join: bool = False,
    category: int | None = None,
    trims: dict[int, ingest_trim.Trim] | None = None,
    memo: str | None = None,
) -> tuple[list[str], list[str], list[str], int]:
    """Import the saved uploads -> ``(session ids, errors, notices, joined)``.

    ``joined`` is the number of files that really went into one joined session (0 otherwise, e.g. when
    ``join`` fell back to a single-file import because the files were identical).

    Unreadable files are reported per file instead of failing the batch (except when joining, where
    ``import_files`` raises ``ValueError`` so no part is silently left out).
    """
    from voicevault.db import open_repo

    errors: list[str] = []
    notices: list[str] = []
    repo = open_repo(paths)
    try:
        ids = ingest_upload.import_files(
            cfg,
            repo,
            paths,
            files,
            title=title,
            move=True,
            errors=errors,
            template=template,
            locations=locations,
            join=join,
            notices=notices,
            trims=trims,
            memo=memo,
        )
        created = repo.get_session(ids[0]) if join and len(ids) == 1 else None
        joined = int(created.meta.get("joined") or 0) if created else 0
        if category is not None:
            with repo.transaction():
                if repo.get_category(category) is not None:  # deleted while uploading: stay 未分類
                    for sid in ids:
                        repo.update_session(sid, category_id=category)
    finally:
        repo.close()
    return ids, errors, notices, joined


def _rename_in(message: str, shown: dict[str, str]) -> str:
    """Show the name the user picked wherever a saved upload's name appears in ``message``."""
    for saved_name, name in shown.items():
        if saved_name != name:
            message = message.replace(saved_name, name)
    return message


def _form_flag(value: object) -> bool:
    return isinstance(value, str) and value.strip().lower() in {"1", "true", "on"}


@router.post("/upload")
async def upload(request: Request) -> JSONResponse:
    cfg = cfg_of(request)
    paths = paths_of(request)
    form = await request.form(max_part_size=MAX_FORM_FIELD)
    upload_dir = paths.run / "uploads" / uuid.uuid4().hex
    try:
        items = [f for f in form.getlist("files") if isinstance(f, UploadFile)]
        if not items:
            raise HTTPException(400, "ファイルが選択されていません。")
        title_raw = form.get("title")
        title = title_raw.strip() if isinstance(title_raw, str) and title_raw.strip() else None
        template_raw = form.get("template")
        template = check_template(cfg, template_raw) if isinstance(template_raw, str) and template_raw.strip() else None
        location_raw = form.get("location")
        try:
            locations = locations_for_choice(location_raw.strip() if isinstance(location_raw, str) else None)
        except ValueError:
            raise HTTPException(400, "処理場所の指定が正しくありません。") from None
        join = _form_flag(form.get("join"))
        category = _form_category(request, form.get("category"))
        memo = _form_memo(form.get("memo"))
        trims = _form_trims(form.get("trims"), [picked_filename(item.filename) for item in items])
        saved: list[Path] = []
        shown: dict[str, str] = {}  # saved name -> name the user picked (for error messages)
        for i, item in enumerate(items):
            # one dir per file: keeps the user's file name (order, messages)
            dest = await _save_upload(item, upload_dir / f"{i:03d}")
            saved.append(dest)
            shown[dest.name] = picked_filename(item.filename)
        try:
            ids, errors, notices, joined = await run_in_threadpool(
                _run_import, cfg, paths, saved, title, template, locations, join, category, trims, memo
            )
        except NotImplementedError:
            raise HTTPException(501, "取り込み機能はまだ実装されていません。") from None
        except ValueError as e:
            raise HTTPException(400, _rename_in(str(e), shown) or "このファイルは取り込めません。") from None
        errors = [_rename_in(msg, shown) for msg in errors]
        notices = [_rename_in(msg, shown) for msg in notices]
        joining = join and len(saved) >= 2
        if joining:  # nothing new: these files are exactly an already imported recording
            skipped = len(saved) if not ids and not errors else 0
        else:
            skipped = max(0, len(saved) - len(ids) - len(errors))  # duplicates of already imported files
        if not ids and errors:
            raise HTTPException(400, "\n".join(errors))
        if ids and cfg.input.import_.auto_process:
            _spawn(cfg)
        return JSONResponse(
            {
                "sessions": ids,
                "errors": errors,
                "skipped": skipped,
                "notices": notices,
                "joined": joined,
            }
        )
    finally:
        await form.close()
        shutil.rmtree(upload_dir, ignore_errors=True)


@router.post("/upload/preview", response_model=None)
async def upload_preview(request: Request) -> dict | Response:
    """Length and waveform of one file, for choosing what to import of it (design §23). Keeps nothing."""
    try:
        form = await request.form()
    except ClientDisconnect:  # the trim editor was closed while the file was being sent
        return Response(status_code=499)
    upload_dir = paths_of(request).run / "uploads" / uuid.uuid4().hex
    try:
        items = [f for f in form.getlist("file") if isinstance(f, UploadFile)]
        if len(items) != 1:
            raise HTTPException(400, "ファイルを1つ選択してください。")
        name = picked_filename(items[0].filename)
        saved = await _save_upload(items[0], upload_dir)
        try:
            duration_ms, peaks = await run_in_threadpool(ingest_trim.waveform, saved)
        except AudioProbeError as e:
            log.info("no waveform: %s", e)
            raise HTTPException(400, f"{name}: 音声として読み込めません。") from None
        except (ValueError, OSError) as e:  # TrimError, or ffmpeg is not installed
            raise HTTPException(400, f"{name}: 波形を作れません（{e}）") from None
        return {"duration_ms": duration_ms, "peaks": [round(p, 4) for p in peaks]}
    finally:
        shutil.rmtree(upload_dir, ignore_errors=True)  # first and without awaiting: also when cancelled
        await form.close()


# --------------------------------------------------------------------------- recorder
def _recorder_call(what: str, func, *args):  # noqa: ANN001, ANN202
    try:
        return func(*args)
    except NotImplementedError:
        raise HTTPException(501, "録音機能はまだ実装されていません。") from None
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001 - surface the recorder's message to the user
        log.warning("recorder %s failed: %s", what, e)
        raise HTTPException(502, f"録音サービスのエラー（{what}）: {e}") from None


_ACTION_LABELS = {"stop": "停止", "pause": "一時停止", "resume": "再開"}


@router.get("/recorder")
def recorder_status(request: Request) -> dict:
    cfg = cfg_of(request)
    status = _recorder_call("状態取得", recorder_client.get_status, cfg)
    auto = bool(status.get("auto_enabled")) if status else cfg.input.auto_record.enabled
    return {"running": status is not None, "status": status, "auto_enabled": auto}


@router.post("/recorder/auto")
def recorder_auto(request: Request, body: AutoBody) -> dict:
    cfg = cfg_of(request)
    _recorder_call("自動録音", recorder_client.set_auto, cfg, body.enabled)
    cfg.input.auto_record.enabled = body.enabled
    return {"ok": True, "auto_enabled": body.enabled}


@router.post("/recorder/{action}")
def recorder_action(
    request: Request,
    action: Literal["start", "stop", "pause", "resume"],
    body: Annotated[StartBody | None, Body()] = None,
) -> dict:
    cfg = cfg_of(request)
    if action == "start":
        result = _recorder_call("録音開始", recorder_client.start_manual, cfg, body.device if body else None)
    else:
        result = _recorder_call(_ACTION_LABELS[action], getattr(recorder_client, action), cfg)
    # The client answers {"ok": bool, "status": {...}, "error": "..."}; ok:false is an error for the UI.
    if isinstance(result, dict) and "ok" in result:
        if not result.get("ok"):
            raise HTTPException(409, result.get("error") or "録音サービスがこの操作を受け付けませんでした。")
        result = result.get("status")
    return {"ok": True, "status": result}
