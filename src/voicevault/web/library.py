"""「過去の要約」 on the home page: filters, sort order, excerpts and the template context (design §19).

Filtering and sorting happen here, from the URL query, so the list works without JS and covers more
recordings than the page shows.
"""

from __future__ import annotations

import json
import re
from collections.abc import Collection, Iterable, Mapping
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from itertools import groupby
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlencode

from markdown_it import MarkdownIt

from voicevault.db import SESSION_SORTS
from voicevault.models import SessionStatus, speaker_display
from voicevault.summarize.names import apply_speaker_names, used_names_for, with_merged_names
from voicevault.web.render import display_status, session_summary_dict, strip_summary_timestamps

if TYPE_CHECKING:
    from voicevault.config import Config
    from voicevault.db import Repository
    from voicevault.jobs.overview import QueueItem
    from voicevault.models import Category, Summary

MAX_QUERY_TEXT = 100
EXCERPT_LIMIT = 140
MAX_DB_ID = 2**63 - 1  # larger values do not fit SQLite's integers

STATUS_FILTERS: dict[str, tuple[SessionStatus, ...]] = {
    "active": (
        SessionStatus.imported,
        SessionStatus.preprocessing,
        SessionStatus.transcribing,
        SessionStatus.diarizing,
        SessionStatus.summarizing,
        SessionStatus.colab_waiting,
    ),
    "done": (SessionStatus.done,),
    "failed": (SessionStatus.failed, SessionStatus.stopped),
}
STATUS_OPTIONS = (("", "すべて"), ("active", "未完了"), ("done", "完了"), ("failed", "失敗・停止"))
SORT_OPTIONS = (
    ("new", "新しい順"),
    ("old", "古い順"),
    ("category", "カテゴリ順"),
    ("title", "タイトル順"),
    ("long", "長い順"),
)
COLOR_NAMES = ("青", "緑", "橙", "紫", "赤", "青緑", "桃", "灰")
"""Names of the category colors 0..7 (the CSS classes ``.cat-0`` ... ``.cat-7``)."""


@dataclass(frozen=True)
class LibraryQuery:
    category: int | Literal["none"] | None = None
    status: str = ""  # "" or a key of STATUS_FILTERS
    q: str = ""
    sort: str = "new"

    @property
    def category_param(self) -> str:
        return "" if self.category is None else str(self.category)

    @property
    def filtered(self) -> bool:
        return self.category is not None or bool(self.status) or bool(self.q)


def parse_query(params: Mapping[str, str], categories: Iterable[Category]) -> LibraryQuery:
    """The query of ``/?category=&status=&q=&sort=``. Never raises: invalid values and deleted
    categories fall back to the default, so an old bookmark still shows the list."""
    raw = (params.get("category") or "").strip()
    category: int | Literal["none"] | None = None
    if raw == "none":
        category = "none"
    elif raw:  # compared as text: no int() of arbitrary input
        category = next((c.id for c in categories if str(c.id) == raw), None)
    status = (params.get("status") or "").strip()
    sort = (params.get("sort") or "").strip()
    return LibraryQuery(
        category=category,
        status=status if status in STATUS_FILTERS else "",
        q=" ".join((params.get("q") or "").split())[:MAX_QUERY_TEXT].strip(),
        sort=sort if sort in SESSION_SORTS else "new",
    )


def query_url(query: LibraryQuery, **changes: Any) -> str:
    """``/?…`` for ``query`` with ``changes`` applied; default values are left out."""
    q = replace(query, **changes)
    params = [("category", q.category_param), ("status", q.status), ("q", q.q), ("sort", q.sort)]
    encoded = urlencode([(k, v) for k, v in params if v and not (k == "sort" and v == "new")])
    return f"/?{encoded}" if encoded else "/"


# --------------------------------------------------------------------------- excerpts
_md = MarkdownIt("commonmark", {"html": False}).enable("table").enable("strikethrough")
_TASK_BOX_RE = re.compile(r"^\[[ xX]\]\s*")


def _plain_text(markdown: str) -> str:
    """Paragraph and list text as one line; headings, tables and code blocks are left out."""
    parts: list[str] = []
    skipping = 0
    for token in _md.parse(markdown):
        if token.type in ("heading_open", "table_open"):
            skipping += 1
        elif token.type in ("heading_close", "table_close"):
            skipping -= 1
        elif token.type == "inline" and not skipping:
            words = []
            for child in token.children or []:
                if child.type == "text":
                    # CommonMark leaves 「**結論：**次」 unparsed (no word boundary), so drop the marks.
                    words.append(child.content.replace("**", ""))
                elif child.type == "code_inline":
                    words.append(child.content)
                elif child.type in ("softbreak", "hardbreak"):
                    words.append(" ")
            parts.append(_TASK_BOX_RE.sub("", "".join(words)))
    return " ".join(" ".join(parts).split())


def summary_excerpt(markdown: str, limit: int = EXCERPT_LIMIT) -> str:
    """The beginning of a summary as plain text for the list (timestamps and Markdown marks removed)."""
    markdown = markdown or ""
    text = ""
    for size in (600, 4000, 20_000):  # the beginning is almost always enough; parsing everything is slow
        chunk = markdown[:size]
        if len(markdown) > size:  # cut between lines, so no link or emphasis is left half open
            chunk = chunk[: chunk.rfind("\n") + 1] or chunk
        text = _plain_text(strip_summary_timestamps(chunk))
        if len(text) >= limit or len(markdown) <= size:
            break
    return text if len(text) <= limit else text[:limit].rstrip() + "…"


@lru_cache(maxsize=1000)
def _cached_excerpt(markdown: str, used: tuple[tuple[str, str], ...], current: tuple[tuple[str, str], ...]) -> str:
    """Excerpt with the current speaker names. The list is fetched every few seconds, hence the cache; it
    is keyed by the content itself, so a new summary or a renamed speaker can never show a stale one."""
    return summary_excerpt(apply_speaker_names(markdown, dict(used), dict(current)) if current else markdown)


def current_names_for(repo: Repository, sids: Collection[str]) -> dict[str, dict[str, str]]:
    """``current_speaker_names`` (summarize/names.py) for many sessions with three queries instead of 3 per session."""
    if not sids:
        return {}
    ids = json.dumps(list(sids))
    display: dict[str, dict[str, str | None]] = {sid: {} for sid in sids}
    for r in repo.conn.execute(
        "SELECT session_id, label, display_name FROM speakers WHERE session_id IN (SELECT value FROM json_each(?))",
        (ids,),
    ):
        display[r["session_id"]][r["label"]] = r["display_name"]
    for r in repo.conn.execute(
        """SELECT DISTINCT session_id, speaker FROM segments
           WHERE session_id IN (SELECT value FROM json_each(?)) AND speaker IS NOT NULL AND speaker != ''""",
        (ids,),
    ):
        display[r["session_id"]].setdefault(r["speaker"], None)
    merges: dict[str, list[tuple[str, str]]] = {sid: [] for sid in sids}
    for r in repo.conn.execute(
        """SELECT session_id, label, into_label FROM speaker_merges
           WHERE session_id IN (SELECT value FROM json_each(?))""",
        (ids,),
    ):
        merges[r["session_id"]].append((r["label"], r["into_label"]))
    return {
        sid: with_merged_names(
            {label: speaker_display(label, names[label], i) for i, label in enumerate(sorted(names))}, merges[sid]
        )
        for sid, names in display.items()
    }


def excerpts_for(repo: Repository, sids: Collection[str]) -> dict[str, str]:
    """session id -> excerpt of its latest summary (sessions without a summary are left out)."""
    summaries: dict[str, Summary] = repo.latest_summaries(sids)
    names = current_names_for(repo, list(summaries))
    out: dict[str, str] = {}
    for sid, summary in summaries.items():
        current = names.get(sid) or {}
        used = used_names_for(summary, current) if current else {}
        out[sid] = _cached_excerpt(summary.markdown, tuple(sorted(used.items())), tuple(sorted(current.items())))
    return out


# --------------------------------------------------------------------------- page context
def library_context(
    repo: Repository,
    cfg: Config,
    query: LibraryQuery,
    *,
    limit: int,
    items: Mapping[str, QueueItem] | None = None,
) -> dict:
    """Everything the 「過去の要約」 card of ``index.html`` needs.

    ``items`` are the queue entries by session id (for the 「待機中」 badge).
    """
    items = items or {}
    counts = repo.category_counts()
    categories = [{**asdict(c), "count": counts.get(c.id, 0)} for c in repo.list_categories()]
    by_id = {c["id"]: c for c in categories}
    filters: dict[str, Any] = {
        "category": query.category,
        "statuses": STATUS_FILTERS.get(query.status),
        "text": query.q,
    }
    sessions = repo.search_sessions(**filters, sort=query.sort, limit=limit)
    matched = repo.count_sessions(**filters)
    excerpts = excerpts_for(repo, [s.id for s in sessions])

    rows = []
    for s in sessions:
        row = session_summary_dict(s, cfg)
        row["status_code"], row["status_label"] = display_status(s, items.get(s.id))
        row["excerpt"] = excerpts.get(s.id)  # None = no summary yet
        row["category"] = by_id.get(s.category_id)
        rows.append(row)

    truncated = matched > len(rows)
    groups = []
    if query.sort == "category":
        for cid, members in groupby(rows, key=lambda r: r["category_id"]):
            members = list(members)
            count = len(members)
            if truncated:
                count = repo.count_sessions(**{**filters, "category": "none" if cid is None else cid})
            groups.append({"category": by_id.get(cid), "count": count, "rows": members})

    chips = [{"value": "", "name": "すべて", "color": None, "count": sum(counts.values())}]
    chips += [{"value": str(c["id"]), "name": c["name"], "color": c["color"], "count": c["count"]} for c in categories]
    chips.append({"value": "none", "name": "未分類", "color": None, "count": counts.get(None, 0)})
    for chip in chips:
        value = chip["value"]
        category = None if value == "" else "none" if value == "none" else int(value)
        chip["url"] = query_url(query, category=category)
        chip["current"] = category == query.category

    return {
        "rows": rows,
        "groups": groups,
        "categories": categories,
        "uncategorized": counts.get(None, 0),
        "chips": chips,
        "total": repo.count_sessions(),
        "matched": matched,
        "truncated": truncated,
        "limit": limit,
        "query": query,
        "clear_url": query_url(LibraryQuery(sort=query.sort)),
        "status_options": STATUS_OPTIONS,
        "sort_options": SORT_OPTIONS,
        "color_names": COLOR_NAMES,
    }
