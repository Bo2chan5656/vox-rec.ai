"""Server-rendered pages: session list and session detail."""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse

from voicevault.colab.usage import session_usage
from voicevault.config import Config
from voicevault.db import Repository
from voicevault.jobs.locations import default_location_choice
from voicevault.jobs.overview import QueueItem, queue_overview
from voicevault.models import Session, Step
from voicevault.paths import Paths
from voicevault.qa import service as qa_service
from voicevault.summarize import templates as summarize_templates
from voicevault.summarize.memo import MAX_MEMO_CHARS
from voicevault.summarize.names import summary_text
from voicevault.web.deps import cfg_of, log, open_db, paths_of, require_session
from voicevault.web.library import library_context, parse_query
from voicevault.web.render import (
    STEP_LABELS,
    default_effective_label,
    display_status,
    effective_all_label,
    effective_locations,
    job_dict,
    jobs_active,
    jobs_stoppable,
    memo_stale,
    merged_speakers_list,
    queue_item_dict,
    render_markdown,
    segment_dict,
    session_dict,
    session_summary_dict,
    speaker_names,
    speakers_list,
    strip_summary_timestamps,
    summary_meta,
    trim_label,
)

router = APIRouter()
LIST_LIMIT = 200


def template_choices(cfg: Config, current: str) -> list[dict]:
    """[{name, title}] for the template selects. Falls back to known names if the module is unavailable."""
    try:
        items = [{"name": t.name, "title": t.title or t.name} for t in summarize_templates.list_templates(cfg)]
    except NotImplementedError:
        items = []
    except Exception:  # noqa: BLE001
        log.exception("listing templates failed")
        items = []
    known = {i["name"] for i in items}
    for name in (current, cfg.summary.default_template):
        if name and name not in known:
            items.append({"name": name, "title": name})
            known.add(name)
    return items


def colab_usage_of(repo: Repository, cfg: Config, sid: str) -> dict | None:
    """Colab usage of the recording for the 「処理状況」 card (None if it never used Colab or on error)."""
    try:
        return session_usage(repo, cfg, sid)
    except Exception:  # noqa: BLE001 - the usage line must never break the page
        log.exception("reading the Colab usage of %s failed", sid)
        return None


def _whole(value: float) -> int | float:
    """``10.0`` -> ``10`` (for display); fractions are kept."""
    return int(value) if float(value).is_integer() else value


def speaker_mode(session: Session) -> str:
    if session.num_speakers is not None:
        return "fixed"
    if session.min_speakers is not None or session.max_speakers is not None:
        return "range"
    return "auto"


def import_location_options(cfg: Config) -> list[dict]:
    """The 処理場所 options of the import form; 「設定どおり」 only while the config matches no fixed option."""
    options = [
        {"value": "local", "label": "Mac"},
        {"value": "colab", "label": "Colab（音声を含む）"},
        {"value": "colab-text", "label": "Colab（要約のみ）"},
    ]
    if default_location_choice(cfg) == "default":
        options.insert(0, {"value": "default", "label": f"設定どおり（{default_effective_label(cfg)}）"})
    return options


def template_titles(cfg: Config, session: Session, summaries: list) -> dict[str, str]:
    """name -> title for the session's template and every template its summaries used (name if unknown)."""
    titles = {t["name"]: t["title"] for t in template_choices(cfg, session.template)}
    for s in summaries:
        titles.setdefault(s.template, s.template)
    return titles


def queue_items(cfg: Config, repo: Repository, paths: Paths) -> dict[str, QueueItem]:
    """Queue entries by session id, for the status badges (empty on error: the list must still show)."""
    try:
        return queue_overview(cfg, repo, paths).items()
    except Exception:  # noqa: BLE001
        log.exception("reading the processing queue failed")
        return {}


@router.get("/", response_class=HTMLResponse)
def index(request: Request):
    cfg = cfg_of(request)
    with open_db(request) as repo:
        query = parse_query(request.query_params, repo.list_categories())
        items = queue_items(cfg, repo, paths_of(request))
        library = library_context(repo, cfg, query, limit=LIST_LIMIT, items=items)
    context = {
        **library,
        "templates": template_choices(cfg, cfg.summary.default_template),
        "default_template": cfg.summary.default_template,
        "location_options": import_location_options(cfg),
        "default_location": default_location_choice(cfg),
        "colab_enabled": cfg.colab.enabled,
        "memo_max_store": MAX_MEMO_CHARS,
        "memo_max_summary": cfg.summary.memo_max_chars,
    }
    return request.app.state.templates.TemplateResponse(request, "index.html", context)


@router.get("/sessions/{sid}", response_class=HTMLResponse)
def session_page(request: Request, sid: str, v: int | None = None):
    cfg = cfg_of(request)
    paths = paths_of(request)
    with open_db(request) as repo:
        session = require_session(repo, sid)
        speakers = repo.list_speakers(sid)
        names = speaker_names(speakers)
        merged_speakers = merged_speakers_list(repo.list_speaker_merges(sid), speakers)
        speaker_index = {sp.label: i for i, sp in enumerate(speakers)}
        segments = [segment_dict(seg, names) for seg in repo.list_segments(sid)]
        summaries = repo.list_summaries(sid)
        jobs = repo.list_jobs(sid)
        queue_item = queue_items(cfg, repo, paths).get(sid)
        sources = repo.list_source_files(sid)
        parent = repo.get_session(session.parent_session_id) if session.parent_session_id else None
        categories = repo.list_categories()
        colab_usage = colab_usage_of(repo, cfg, sid)
        qa_messages = [qa_service.message_dict(m) for m in repo.list_questions(sid)]
        chosen = next((s for s in summaries if s.version == v), None) if v is not None else None
        chosen = chosen or (summaries[-1] if summaries else None)
        # Stored text with the current speaker names (design §18); the copy button drops the timestamps.
        shown = summary_text(repo, chosen) if chosen else ""
    copy_markdown = strip_summary_timestamps(shown) if chosen else ""

    audio_ok = (paths.work_dir(sid) / "audio16k.wav").is_file()
    audio_offset_ms = 0
    if not audio_ok and sources and paths.abs(sources[0].path).is_file():
        audio_ok = True
        audio_offset_ms = sources[0].offset_ms
    for seg in segments:
        seg["speaker_index"] = speaker_index.get(seg["speaker"], len(speaker_index)) if seg["speaker"] else None

    shown_status, shown_label = display_status(session, queue_item)
    context = {
        "session": session_dict(session, cfg),
        "display_status": shown_status,
        "display_label": shown_label,
        "queue": queue_item_dict(queue_item) if queue_item else None,
        "categories": categories,
        "raw": session,
        "speakers": speakers_list(speakers),
        "merged_speakers": merged_speakers,
        "segments": segments,
        "summary": chosen,
        "summary_html": render_markdown(shown) if chosen else "",
        "summary_copy_markdown": copy_markdown,
        "summary_copy_html": render_markdown(copy_markdown) if chosen else "",
        "summaries": [summary_meta(s) for s in summaries],
        "jobs": [job_dict(j) for j in jobs],
        "jobs_active": jobs_active(jobs),
        "jobs_stoppable": jobs_stoppable(jobs),
        "templates": template_choices(cfg, session.template),
        "template_titles": template_titles(cfg, session, summaries),
        "latest_summary_template": summaries[-1].template if summaries else None,
        "speaker_mode": speaker_mode(session),
        "audio_ok": audio_ok,
        "audio_offset_ms": audio_offset_ms,
        "steps": [{"value": s.value, "label": STEP_LABELS[s.value]} for s in Step],
        "steps_labels": STEP_LABELS,
        "effective_locations": effective_locations(cfg, session),
        "effective_all_label": effective_all_label(effective_locations(cfg, session)),
        "colab_enabled": cfg.colab.enabled,
        "parent": session_summary_dict(parent, cfg) if parent else None,
        "colab_usage": colab_usage,
        "source_count": len(sources),
        "qa_messages": qa_messages,
        "qa_default_location": qa_service.default_location(cfg, session),
        "qa_colab_idle_minutes": _whole(cfg.qa.colab_idle_minutes),
        "memo_stale": memo_stale(session, summaries[-1] if summaries else None),
        "memo_max_store": MAX_MEMO_CHARS,
        "memo_max_summary": cfg.summary.memo_max_chars,
        "trim_label": trim_label(session.meta),
    }
    return request.app.state.templates.TemplateResponse(request, "session.html", context)
