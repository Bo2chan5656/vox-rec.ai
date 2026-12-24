"""Step ``export``: write sessions/.../export.md (owner: D2; design §6.1, §9; UI-06).

The file is Obsidian-friendly: YAML front matter, ``# title``, ``## 要約`` (latest summary, headings
nested under ``##``) and ``## 文字起こし`` (same-speaker segments merged under ``**[HH:MM:SS] name**``).
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from voicevault.paths import Paths, atomic_write_text
from voicevault.summarize.names import apply_speaker_names, merge_pairs, used_names_for, with_merged_names
from voicevault.summarize.summarize import (
    demote_headings,
    format_ts,
    merge_segments,
    speaker_names,
)

if TYPE_CHECKING:
    from voicevault.db import Repository
    from voicevault.pipeline.context import StepContext

NO_SUMMARY = "（要約はまだありません。`voicevault summarize` で作れます。）"
NO_TRANSCRIPT = "（文字起こしはありません。）"


def _q(value: str) -> str:
    """YAML double-quoted scalar (JSON strings are valid YAML)."""
    return json.dumps(value, ensure_ascii=False)


def _fallback_title(started_at: str) -> str:
    try:
        return "録音 " + datetime.fromisoformat(started_at).strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return "録音 " + started_at


def render_session(repo: Repository, session_id: str) -> str:
    """Render the session as Markdown (front matter, title, latest summary, transcript)."""
    session = repo.get_session(session_id)
    if session is None:
        raise LookupError(f"セッションが見つかりません: {session_id}")
    segments = repo.list_segments(session_id)
    speakers = repo.list_speakers(session_id)
    summary = repo.latest_summary(session_id)

    names = speaker_names(segments, speakers)
    used = [names[lab] for lab in sorted({s.speaker for s in segments if s.speaker})]
    duration_ms = session.duration_ms or max((s.end_ms for s in segments), default=0)
    title = (session.title or "").strip() or _fallback_title(session.started_at)

    front = [
        "---",
        f"title: {_q(title)}",
        f"date: {_q(session.started_at)}",
        f"duration: {_q(format_ts(duration_ms))}",
        f"speakers: [{', '.join(_q(n) for n in used)}]",
        f"template: {_q(summary.template if summary else session.template)}",
        f"summary_version: {summary.version if summary else 'null'}",
        "tags: [voicevault]",
        "---",
    ]

    body = [f"# {title}", "", "## 要約", ""]
    if summary:
        # Current speaker names in the stored summary (design §18, §21), the same ones as in summary_text.
        current = with_merged_names(names, merge_pairs(repo, session_id))
        text = apply_speaker_names(summary.markdown, used_names_for(summary, current), current)
        body.append(demote_headings(text.strip()))
    else:
        body.append(NO_SUMMARY)
    body += ["", "## 文字起こし", ""]
    blocks = merge_segments(segments, speakers)
    if not blocks:
        body.append(NO_TRANSCRIPT)
    for b in blocks:
        head = f"**[{format_ts(b.start_ms)}] {b.name}**" if b.name else f"**[{format_ts(b.start_ms)}]**"
        body += [head, b.text, ""]
    return "\n".join(front + [""] + body).rstrip("\n") + "\n"


def export_path(paths: Paths, session_id: str) -> Path:
    return paths.session_dir(session_id) / "export.md"


def write_export(repo: Repository, paths: Paths, session_id: str) -> Path:
    """Write ``export.md`` into the session directory (atomically) and return its path."""
    target = export_path(paths, session_id)
    atomic_write_text(target, render_session(repo, session_id))
    return target


def run(ctx: StepContext) -> None:
    """Pipeline step ``export``."""
    target = write_export(ctx.repo, ctx.paths, ctx.session.id)
    ctx.progress(1.0)
    ctx.log.info("exported %s", target)
