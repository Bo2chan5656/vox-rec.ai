"""Display helpers and JSON serializers for the web UI (labels are Japanese)."""

from __future__ import annotations

import re
from datetime import datetime

from markdown_it import MarkdownIt

from voicevault.config import Config
from voicevault.ids import parse_iso
from voicevault.jobs.locations import (
    COLAB_STEPS,
    EXTERNAL_SCOPE_LABELS,
    LOCATION_CHOICES,
    external_scope,
    resolve_location,
)
from voicevault.jobs.overview import QueueItem
from voicevault.jobs.queue import MAX_ATTEMPTS
from voicevault.models import (
    SESSION_STATUS_LABELS,
    InputType,
    Job,
    JobState,
    Segment,
    Session,
    SessionStatus,
    Speaker,
    SpeakerMerge,
    Step,
    Summary,
    speaker_display,
)
from voicevault.summarize.memo import memo_hash

INPUT_LABELS: dict[str, str] = {
    InputType.import_.value: "取り込み",
    InputType.live_manual.value: "手動録音",
    InputType.live_auto.value: "自動録音",
    InputType.upload.value: "アップロード",
    InputType.cut.value: "切り出し",
}

STEP_LABELS: dict[str, str] = {
    Step.preprocess.value: "前処理",
    Step.transcribe.value: "文字起こし",
    Step.diarize.value: "話者分離",
    Step.assign.value: "話者の割り当て",
    Step.summarize.value: "要約",
    Step.export.value: "書き出し",
}

JOB_STATE_LABELS: dict[str, str] = {
    JobState.pending.value: "待機中",
    JobState.running.value: "実行中",
    JobState.done.value: "完了",
    JobState.failed.value: "失敗",
    JobState.skipped.value: "スキップ",
    JobState.waiting_colab.value: "Colab待ち",
    JobState.cancelled.value: "停止",
}

RECORDER_STATE_LABELS: dict[str, str] = {
    "idle": "待機中",
    "waiting": "待機中",
    "recording": "録音中",
    "paused": "一時停止",
    "suspended": "切断中",
    "stopped": "停止中",
    "error": "エラー",
}

ACTIVE_JOB_STATES = (JobState.pending.value, JobState.running.value)
STOPPABLE_JOB_STATES = (JobState.pending.value, JobState.running.value, JobState.waiting_colab.value)

_md = MarkdownIt("commonmark", {"html": False}).enable("table").enable("strikethrough")


def render_markdown(text: str) -> str:
    """Markdown to HTML. Raw HTML in the source is escaped, and unsafe link schemes are dropped."""
    return _md.render(text or "")


_TS = r"\d{1,2}:\d{2}(?::\d{2})?"
_TS_ONE = rf"[\[［]\s*{_TS}(?:\s*[-–—〜~]\s*{_TS})?\s*[\]］]"
# a bracketed time or range, or two bracketed times joined as a range: [00:12:34]–[00:13:00]
_TS_BRACKET = rf"{_TS_ONE}(?:\s*[-–—〜~]\s*[\[［]\s*{_TS}\s*[\]］])?"
_TS_LINK_RE = re.compile(rf"([ \t\u3000]*)\[\s*{_TS}(?:\s*[-–—〜~]\s*{_TS})?\s*\]\([^()\n]*\)[ \t\u3000]*")
_TS_BRACKET_RE = re.compile(rf"[ \t\u3000]*{_TS_BRACKET}[ \t\u3000]*")
_PAREN_RE = re.compile(r"([ \t\u3000]*)[（(]([^()（）\n]*)[）)]")
_SEPS = "、,，・/"
_SEP_RUN_RE = re.compile(rf"([{_SEPS}])[{_SEPS} \t\u3000]*")


def _remove_ts(m: re.Match[str]) -> str:
    """Drop a timestamp match plus surrounding blanks, leaving one space only if text remains on both sides."""
    text, start, end, whole = m.string, m.start(), m.end(), m.group(0)
    lead = whole[: len(whole) - len(whole.lstrip(" \t\u3000"))]
    after_ok = end < len(text) and text[end] != "\n"
    if start == 0 or text[start - 1] == "\n":  # begins the line: keep its indentation
        return lead if after_ok else ""
    had_blank = bool(lead) or whole[-1] in " \t\u3000"
    return " " if after_ok and had_blank else ""


def _tidy_paren(m: re.Match[str]) -> str:
    lead, inner = m.group(1), m.group(2)
    if not re.search(_TS_BRACKET, inner):
        return m.group(0)
    inner = re.sub(rf"{_TS_BRACKET}[ \t\u3000]*", "", inner)
    inner = _SEP_RUN_RE.sub(r"\1", inner)
    inner = re.sub(r"[ \t\u3000]{2,}", " ", inner).strip(_SEPS + " \t\u3000")
    if not inner:
        return ""
    return f"{lead}{m.group(0)[len(lead)]}{inner}{m.group(0)[-1]}"


def strip_summary_timestamps(markdown: str) -> str:
    """Remove bracketed ``[HH:MM:SS]`` / ``[MM:SS]`` times (and ranges) from a summary, for copying.

    Parentheses that held them are tidied (``（[00:12:34] 田中）`` -> ``（田中）``; emptied ones vanish).
    Bare times (``16:00``), other links and parentheses are left alone.
    """
    if not markdown:
        return markdown or ""
    text = _TS_LINK_RE.sub(_remove_ts, markdown)
    text = _PAREN_RE.sub(_tidy_paren, text)
    return _TS_BRACKET_RE.sub(_remove_ts, text)


def fmt_duration(ms: int | None) -> str:
    if ms is None:
        return "—"
    total = max(0, int(ms)) // 1000
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def fmt_timestamp(ms: int | None) -> str:
    """``[HH:MM:SS]`` for a transcript line."""
    total = max(0, int(ms or 0)) // 1000
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"[{h:02d}:{m:02d}:{s:02d}]"


def fmt_datetime(iso: str | None) -> str:
    if not iso:
        return "—"
    try:
        return parse_iso(iso).astimezone().strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return iso


def status_label(status: SessionStatus | str) -> str:
    try:
        return SESSION_STATUS_LABELS[SessionStatus(status)]
    except ValueError:
        return str(status)


def display_status(session: Session, item: QueueItem | None) -> tuple[str, str]:
    """``(badge code, label)`` shown for a recording (design §20).

    ``sessions.status`` keeps the name of the last finished step while the next one only waits
    (「文字起こし中」 although nothing runs), so a waiting recording is shown as 「待機中」.
    """
    if item is not None and item.state == "waiting" and item.reason != "colab":
        return ("waiting", "再試行待ち" if item.reason == "retry" else "待機中")
    return SessionStatus(session.status).value, status_label(session.status)


LOCATION_LABELS: dict[str, str] = {"local": "Mac", "colab": "Colab"}


def scope_of(session: Session, cfg: Config | None) -> str:
    """SEC-01 scope (``none``/``text``/``audio``); without a config only ``allow_external`` counts."""
    if cfg is not None:
        return external_scope(cfg, session)
    return "text" if session.allow_external else "none"


def external_label(session: Session, cfg: Config | None = None) -> str:
    """SEC-01 level shown per recording."""
    return EXTERNAL_SCOPE_LABELS[scope_of(session, cfg)]


def location_choice(session: Session) -> str:
    """Which 処理場所 option matches ``session.locations`` (``default`` if none or not a known pattern)."""
    loc = session.locations if isinstance(session.locations, dict) else {}
    if not loc:
        return "default"
    values = {s.value: loc.get(s.value) for s in COLAB_STEPS}
    for name, mapping in LOCATION_CHOICES.items():
        if values == mapping:
            return name
    return "custom"


def effective_locations(cfg: Config, session: Session) -> dict[str, str]:
    """step -> Mac/Colab label for the COLAB_STEPS as actually used (see :func:`resolve_location`)."""
    return {s.value: LOCATION_LABELS[resolve_location(cfg, session, s)] for s in COLAB_STEPS}


def title_display(session: Session) -> str:
    return session.title.strip() if session.title and session.title.strip() else "（無題）"


def default_effective_label(cfg: Config) -> str:
    """:func:`effective_all_label` for a new session (no per-session locations), e.g. ``Mac``."""
    return effective_all_label({s.value: LOCATION_LABELS[resolve_location(cfg, None, s)] for s in COLAB_STEPS})


def effective_all_label(eff: dict[str, str]) -> str:
    """``Mac`` / ``Colab`` when every Colab-capable step agrees, else ``文字起こし＝Mac／…``."""
    values = set(eff.values())
    if len(values) == 1:
        return values.pop()
    return "／".join(f"{STEP_LABELS[step]}＝{label}" for step, label in eff.items())


def session_summary_dict(s: Session, cfg: Config | None = None) -> dict:
    """Row of the session list."""
    return {
        "id": s.id,
        "title": s.title,
        "title_display": title_display(s),
        "started_at": s.started_at,
        "duration_ms": s.duration_ms,
        "status": SessionStatus(s.status).value,
        "status_label": status_label(s.status),
        "input_type": InputType(s.input_type).value,
        "input_label": INPUT_LABELS.get(InputType(s.input_type).value, str(s.input_type)),
        "allow_external": s.allow_external,
        "external_scope": scope_of(s, cfg),
        "external_label": external_label(s, cfg),
        "diarization_enabled": s.diarization_enabled,
        "template": s.template,
        "category_id": s.category_id,
    }


def session_dict(s: Session, cfg: Config | None = None) -> dict:
    d = session_summary_dict(s, cfg)
    d.update(
        {
            "ended_at": s.ended_at,
            "input_device": s.input_device,
            "num_speakers": s.num_speakers,
            "min_speakers": s.min_speakers,
            "max_speakers": s.max_speakers,
            "locations": s.locations,
            "location_choice": location_choice(s),
            "effective_locations": effective_locations(cfg, s) if cfg is not None else None,
            "effective_all_label": effective_all_label(effective_locations(cfg, s)) if cfg is not None else None,
            "parent_session_id": s.parent_session_id,
            "cut_from_ms": s.cut_from_ms,
            "cut_to_ms": s.cut_to_ms,
            "gaps": s.gaps,
            "memo": s.memo,
            "created_at": s.created_at,
            "updated_at": s.updated_at,
        }
    )
    return d


def memo_stale(session: Session, latest: Summary | None) -> bool:
    """Whether the latest summary was made with another memo than the recording has now (design §22)."""
    return latest is not None and memo_hash(session.memo) != latest.memo_hash


def trim_label(meta: object) -> str | None:
    """What was trimmed when the recording was imported (design §23), or None.

    ``トリミング 0:12〜34:56（元は 45:00）``; only the number of files if several were trimmed or joined.
    """
    trims = meta.get("trims") if isinstance(meta, dict) else None
    trims = [t for t in trims if isinstance(t, dict)] if isinstance(trims, list) else []
    if not trims:
        return None
    if len(trims) > 1 or meta.get("joined"):  # type: ignore[union-attr]
        return f"{len(trims)} ファイルをトリミング"
    start, end, original = (trims[0].get(k) for k in ("start_ms", "end_ms", "original_ms"))
    if type(start) is not int or type(end) is not int:
        return None
    label = f"トリミング {fmt_duration(start)}〜{fmt_duration(end)}"
    return f"{label}（元は {fmt_duration(original)}）" if type(original) is int and original > 0 else label


def speaker_names(speakers: list[Speaker]) -> dict[str, str]:
    """label -> display name (「話者N」 by position among the sorted labels when unnamed)."""
    return {sp.label: speaker_display(sp.label, sp.display_name, i) for i, sp in enumerate(speakers)}


def speakers_list(speakers: list[Speaker]) -> list[dict]:
    names = speaker_names(speakers)
    return [
        {"label": sp.label, "display_name": sp.display_name, "name": names[sp.label], "total_ms": sp.total_ms}
        for sp in speakers
    ]


def merged_speakers_list(merges: list[SpeakerMerge], speakers: list[Speaker]) -> list[dict]:
    """The merged speakers for the 「分ける」 list (design §21).

    An unnamed one is called by its number before any merge; 「元の話者1」 if a speaker of today has that name.
    """
    names = speaker_names(speakers)
    everyone = sorted({*names, *(m.label for m in merges)})
    out = []
    for m in merges:
        if m.into_label not in names:
            continue  # without effect at the moment (diarization switched off)
        name = speaker_display(m.label, m.display_name, everyone.index(m.label))
        if not m.display_name and name in names.values():
            name = f"元の{name}"
        out.append({"label": m.label, "name": name, "into": m.into_label, "into_name": names[m.into_label]})
    return out


def segment_dict(seg: Segment, names: dict[str, str]) -> dict:
    name = None
    if seg.speaker is not None:
        name = names.get(seg.speaker) or speaker_display(seg.speaker, None, len(names))
    return {
        "id": seg.id,
        "seq": seg.seq,
        "start_ms": seg.start_ms,
        "end_ms": seg.end_ms,
        "text": seg.text,
        "speaker": seg.speaker,
        "speaker_name": name,
    }


def summary_meta(sm: Summary) -> dict:
    return {
        "version": sm.version,
        "template": sm.template,
        "model": sm.model,
        "location": sm.location,
        "created_at": sm.created_at,
    }


def summary_dict(sm: Summary, text: str) -> dict:
    """A summary for the API. ``text`` is the Markdown to show: the stored text with the current speaker
    names (:func:`voicevault.summarize.names.summary_text`, design §18).

    ``markdown``/``html`` are names-applied, ``original_markdown`` is the stored text and
    ``copy_markdown``/``copy_html`` are what the copy button puts on the clipboard (no timestamps)."""
    copy_markdown = strip_summary_timestamps(text)
    d = summary_meta(sm)
    d["markdown"] = text
    d["html"] = render_markdown(text)
    d["original_markdown"] = sm.markdown
    d["copy_markdown"] = copy_markdown
    d["copy_html"] = render_markdown(copy_markdown)
    return d


def elapsed_seconds(start: str | None, end: str | None = None) -> int | None:
    """Whole seconds from ``start`` to ``end`` (default: now); None if unknown."""
    if not start:
        return None
    try:
        stop = parse_iso(end) if end else datetime.now().astimezone()
        return max(0, int((stop - parse_iso(start)).total_seconds()))
    except ValueError:
        return None


def _job_elapsed(j: Job) -> int | None:
    """How long the step has been running, or took (None unless running or done)."""
    if j.state is JobState.running:
        return elapsed_seconds(j.started_at)
    if j.state is JobState.done and j.finished_at:
        return elapsed_seconds(j.started_at, j.finished_at)
    return None


def job_dict(j: Job) -> dict:
    step = Step(j.step).value
    state = JobState(j.state).value
    return {
        "step": step,
        "step_label": STEP_LABELS.get(step, step),
        "state": state,
        "state_label": JOB_STATE_LABELS.get(state, state),
        "location": j.location,
        "location_label": LOCATION_LABELS.get(j.location, j.location),
        "progress": j.progress,
        "error": j.error,
        "attempts": j.attempts,
        "rerun": j.rerun,
        "started_at": j.started_at,
        "finished_at": j.finished_at,
        "elapsed_s": _job_elapsed(j),
        "updated_at": j.updated_at,
    }


def jobs_active(jobs: list[Job]) -> bool:
    return any(JobState(j.state).value in ACTIVE_JOB_STATES for j in jobs)


def jobs_stoppable(jobs: list[Job]) -> bool:
    """Whether the 「停止」 button makes sense: something is running, queued or waiting for Colab."""
    return any(JobState(j.state).value in STOPPABLE_JOB_STATES for j in jobs)


# --------------------------------------------------------------------------- processing queue (design §20)
def queue_kind_label(item: QueueItem) -> str:
    if item.kind == "refresh":
        return "書き出しの更新"
    if item.kind == "rerun":
        return f"再処理（{STEP_LABELS[Step(item.from_step).value]}から）"
    return "新規"


def queue_reason_label(item: QueueItem) -> str | None:
    """Why the recording waits (None for the running one)."""
    if item.reason == "retry":
        return f"前回失敗（{item.attempts}/{MAX_ATTEMPTS} 回）。次の実行で再試行"
    return {
        "colab": "Colab を使えないため待機",
        "interrupted": "前回の処理が途中で終わりました",
        "power": "電源につながっていません",
        "idle": "操作中のため待機",
        "queue": "前の処理が終わるのを待っています",
        "not_started": "まだ始まっていません",
    }.get(item.reason or "")


def queue_status_line(item: QueueItem) -> str:
    """One line about a recording, e.g. ``再処理中（要約から）1/2：要約`` or ``待ち 2 番目：電源に…``."""
    if item.state == "running":
        doing = "処理中"
        if item.kind == "refresh":
            doing = "書き出しを更新中 "
        elif item.kind == "rerun":
            doing = f"再処理中（{STEP_LABELS[Step(item.from_step).value]}から）"
        else:
            doing += " "
        return f"{doing}{item.step_index}/{item.step_total}：{STEP_LABELS[Step(item.step).value]}"
    prefix = "" if item.kind == "new" else f"{queue_kind_label(item)}・"
    return f"{prefix}待ち {item.position} 番目：{queue_reason_label(item)}"


def queue_item_dict(item: QueueItem) -> dict:
    """A running or waiting recording for ``/api/queue`` and the session page."""
    step = Step(item.step).value
    return {
        "session_id": item.session_id,
        "url": f"/sessions/{item.session_id}",
        "title": item.title,
        "recorded_at_label": fmt_datetime(item.recorded_at),
        "state": item.state,
        "kind": item.kind,
        "kind_label": queue_kind_label(item),
        "from_step": Step(item.from_step).value,
        "step": step,
        "step_label": STEP_LABELS[step],
        "step_index": item.step_index,
        "step_total": item.step_total,
        "location": item.location,
        "location_label": LOCATION_LABELS.get(item.location, item.location),
        "progress": item.progress,
        "started_at": item.started_at,
        "queued_at": item.queued_at,
        "elapsed_s": elapsed_seconds(item.started_at) if item.state == "running" else None,
        "position": item.position,
        "reason": item.reason,
        "reason_label": queue_reason_label(item),
        "detail": item.detail,
        "attempts": item.attempts,
        "blocked": item.blocked,
        "status_line": queue_status_line(item),
    }
