"""Categories, session search and the v5 migration (design §19, §20): repository methods only."""

from __future__ import annotations

import sqlite3

import pytest

from voicevault.db import (
    _SCHEMA_V1,
    _SCHEMA_V2,
    _SCHEMA_V3,
    _SCHEMA_V4,
    SCHEMA_VERSION,
    SESSION_SORTS,
    Repository,
)
from voicevault.jobs.queue import enqueue_session
from voicevault.models import CATEGORY_COLORS, MAX_CATEGORY_NAME, InputType, JobState, SessionStatus


def _session(repo, day=1, *, category=None, duration_ms=None, **kw):
    s = repo.create_session(started_at=f"2026-11-{day:02d}T10:00:00+09:00", input_type=InputType.import_, **kw)
    return repo.update_session(s.id, category_id=category, duration_ms=duration_ms)


def _summary(repo, s, markdown):
    return repo.add_summary(s.id, template="general", model="fake", markdown=markdown)


def _titles(sessions):
    return [s.title for s in sessions]


# --- categories -------------------------------------------------------------------------------------


def test_add_list_get(repo):
    assert repo.list_categories() == []
    a = repo.add_category("会議")
    b = repo.add_category("講義", color=5)
    assert (a.name, a.color, a.position) == ("会議", 0, 0) and a.created_at
    assert (b.name, b.color, b.position) == ("講義", 5, 1)
    assert repo.list_categories() == [a, b]
    assert repo.get_category(b.id) == b and repo.get_category(999) is None


def test_default_color_is_the_least_used(repo):
    assert repo.add_category("a", color=1).color == 1
    assert [repo.add_category(f"c{i}").color for i in range(CATEGORY_COLORS - 1)] == [0, 2, 3, 4, 5, 6, 7]
    assert repo.add_category("next round").color == 0
    assert repo.add_category("and the next").color == 1


def test_name_is_normalised(repo):
    assert repo.add_category(" \u3000週次 \u3000\t 定例\n").name == "週次 定例"
    assert repo.add_category("あ" * MAX_CATEGORY_NAME + "  ").name == "あ" * MAX_CATEGORY_NAME


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("", "名前を入力"),
        (" \u3000\n", "名前を入力"),
        ("あ" * (MAX_CATEGORY_NAME + 1), "40 文字以内"),
        ("work", "同じ名前"),
        ("  WORK ", "同じ名前"),
        ("ｗｏｒｋ２", "同じ名前"),  # full-width letters differ in case too, which NOCASE does not see
    ],
)
def test_invalid_names(repo, name, message):
    repo.add_category("Work")
    other = repo.add_category("ＷＯＲＫ２")
    third = repo.add_category("その他")
    with pytest.raises(ValueError, match=message):
        repo.add_category(name)
    with pytest.raises(ValueError, match=message):
        repo.update_category(third.id, name=name)
    assert [c.name for c in repo.list_categories()] == ["Work", other.name, "その他"]


@pytest.mark.parametrize("color", [-1, CATEGORY_COLORS, True, "1"])
def test_invalid_color(repo, color):
    c = repo.add_category("a")
    with pytest.raises(ValueError, match="色"):
        repo.add_category("b", color=color)
    with pytest.raises(ValueError, match="色"):
        repo.update_category(c.id, color=color)
    assert repo.list_categories() == [c]


def test_update(repo):
    a, b = repo.add_category("work"), repo.add_category("b")
    assert repo.update_category(a.id, name=" Work ").name == "Work"  # only the case of its own name changes
    got = repo.update_category(a.id, color=7)
    assert (got.name, got.color, got.position) == ("Work", 7, 0)
    assert repo.update_category(a.id) == got
    assert repo.get_category(b.id) == b
    with pytest.raises(LookupError):
        repo.update_category(999, name="x")


def test_delete_uncategorises_sessions_and_closes_the_gap(repo):
    a, b, c = (repo.add_category(n) for n in "abc")
    s1, s2 = _session(repo, 1, category=b.id), _session(repo, 2, category=b.id)
    s3 = _session(repo, 3, category=c.id)
    assert repo.delete_category(b.id) == 2
    assert [(x.id, x.position) for x in repo.list_categories()] == [(a.id, 0), (c.id, 1)]
    assert [repo.get_session(s.id).category_id for s in (s1, s2, s3)] == [None, None, c.id]
    assert repo.delete_category(a.id) == 0
    with pytest.raises(LookupError):
        repo.delete_category(b.id)
    assert repo.add_category("d").position == 1


def test_reorder(repo):
    a, b, c = (repo.add_category(n) for n in "abc")
    got = repo.reorder_categories([c.id, a.id, b.id])
    assert [(x.name, x.position) for x in got] == [("c", 0), ("a", 1), ("b", 2)]
    assert repo.list_categories() == got
    for ids in ([], [a.id, b.id], [a.id, b.id, b.id], [a.id, b.id, 999], [a.id, b.id, c.id, c.id]):
        with pytest.raises(ValueError, match="読み込み直して"):
            repo.reorder_categories(ids)
    assert repo.list_categories() == got


def test_counts_include_empty_categories(repo):
    assert repo.category_counts() == {None: 0}
    a, b = repo.add_category("a"), repo.add_category("b")
    repo.reorder_categories([b.id, a.id])
    _session(repo, 1, category=a.id)
    _session(repo, 2, category=a.id)
    _session(repo, 3)
    counts = repo.category_counts()
    assert counts == {a.id: 2, b.id: 0, None: 1}
    assert list(counts) == [b.id, a.id, None]


def test_session_category_id(repo):
    c = repo.add_category("a")
    s = repo.create_session(started_at="2026-11-01T10:00:00+09:00", input_type=InputType.import_)
    assert s.category_id is None
    assert repo.update_session(s.id, category_id=c.id).category_id == c.id
    assert repo.list_sessions()[0].category_id == c.id
    assert repo.update_session(s.id, category_id=None).category_id is None
    with pytest.raises(sqlite3.IntegrityError):
        repo.update_session(s.id, category_id=999)


# --- search: sorting --------------------------------------------------------------------------------


def test_sorts(repo):
    a, b = repo.add_category("a"), repo.add_category("b")
    repo.reorder_categories([b.id, a.id])
    _session(repo, 1, title="beta", category=a.id, duration_ms=100)
    _session(repo, 2, title="Alpha", duration_ms=300)
    _session(repo, 3, title="gamma", category=b.id)
    _session(repo, 4, title="  Delta", category=a.id, duration_ms=200)
    assert SESSION_SORTS == ("new", "old", "category", "title", "long")
    expected = {
        "new": ["  Delta", "gamma", "Alpha", "beta"],
        "old": ["beta", "Alpha", "gamma", "  Delta"],
        "category": ["gamma", "  Delta", "beta", "Alpha"],  # position order, newest first, uncategorised last
        "title": ["Alpha", "beta", "  Delta", "gamma"],
        "long": ["Alpha", "  Delta", "beta", "gamma"],  # unknown length last
    }
    for sort in SESSION_SORTS:
        assert _titles(repo.search_sessions(sort=sort)) == expected[sort], sort
    assert _titles(repo.search_sessions()) == expected["new"]
    for sort in ("", "newest", "started_at"):
        with pytest.raises(ValueError):
            repo.search_sessions(sort=sort)


def test_untitled_sessions_come_last_newest_first(repo):
    ids = [_session(repo, i + 1, title=t).id for i, t in enumerate([None, "\u3000 ", "z", ""])]
    assert [s.id for s in repo.search_sessions(sort="title")] == [ids[2], ids[3], ids[1], ids[0]]


@pytest.mark.parametrize("sort", SESSION_SORTS)
def test_ties_are_stable_across_pages(repo, sort):
    ids = [
        repo.create_session(
            started_at="2026-11-01T10:00:00+09:00",
            input_type=InputType.import_,
            title="same",
            session_id=f"20261101-100000-000{i}",
        ).id
        for i in range(5)
    ]
    pages = [s.id for off in (0, 2, 4) for s in repo.search_sessions(sort=sort, limit=2, offset=off)]
    assert pages == sorted(ids, reverse=True)


# --- search: filters --------------------------------------------------------------------------------


def _search(repo, **kw):
    """Titles found, after checking that count_sessions agrees."""
    found = repo.search_sessions(sort="old", **kw)
    assert repo.count_sessions(**kw) == len(found)
    return _titles(found)


def test_category_and_status_filters(repo):
    a, b = repo.add_category("a"), repo.add_category("b")
    _session(repo, 1, title="1", category=a.id, status=SessionStatus.done)
    _session(repo, 2, title="2", category=a.id, status=SessionStatus.failed)
    _session(repo, 3, title="3", status=SessionStatus.done)
    assert _search(repo) == ["1", "2", "3"]
    assert _search(repo, category=a.id) == ["1", "2"]
    assert _search(repo, category=b.id) == [] == _search(repo, category=999)
    assert _search(repo, category="none") == ["3"]
    assert _search(repo, statuses={SessionStatus.done}) == ["1", "3"]
    assert _search(repo, statuses=[SessionStatus.failed, SessionStatus.stopped]) == ["2"]
    assert _search(repo, statuses=[]) == []
    assert _search(repo, category=a.id, statuses=(SessionStatus.done,)) == ["1"]
    assert repo.count_sessions() == 3
    with pytest.raises(ValueError):
        repo.search_sessions(category="all")


def test_text_filter_title_and_latest_summary(repo):
    s1 = _session(repo, 1, title="予算会議 Budget")
    s2 = _session(repo, 2, title="定例")
    _session(repo, 3)
    _summary(repo, s1, "来期の計画")
    _summary(repo, s2, "古い版：採用")
    _summary(repo, s2, "新しい版：予算の確認")
    assert _search(repo, text="予算") == ["予算会議 Budget", "定例"]
    assert _search(repo, text="採用") == []  # only the latest version counts
    assert _search(repo, text="budget") == ["予算会議 Budget"]
    assert _search(repo, text=" 予算\u3000確認 ") == ["定例"]  # AND
    assert _search(repo, text="budget 計画") == ["予算会議 Budget"]  # one in the title, one in the summary
    for blank in (None, "", " \u3000"):
        assert len(_search(repo, text=blank)) == 3


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("%", ["100%達成"]),
        ("0%達", ["100%達成"]),
        ("_", ["a_b"]),
        ("a_b", ["a_b"]),
        ("\\", ["C:\\tmp"]),
        ("\\t", ["C:\\tmp"]),
        ("\\%", []),
        ("'", ["it's"]),
    ],
)
def test_text_filter_special_characters_are_literal(repo, text, expected):
    titles = ["100%達成", "a_b", "axb", "C:\\tmp", "it's"]
    for i, title in enumerate(titles):
        _session(repo, i + 1, title=title)
    assert _search(repo, text=text) == expected
    # the same rules for summaries
    for s in repo.search_sessions():
        _summary(repo, s, s.title)
        repo.update_session(s.id, title=None)
    found = repo.search_sessions(text=text)
    assert [repo.latest_summary(s.id).markdown for s in found] == expected


# --- latest_summaries -------------------------------------------------------------------------------


def test_latest_summaries(repo):
    s1, s2, s3 = (_session(repo, d) for d in (1, 2, 3))
    _summary(repo, s1, "v1")
    _summary(repo, s1, "v2")
    repo.add_summary(s2.id, template="general", model="fake", markdown="x", speaker_names={"A": "田中"})
    got = repo.latest_summaries([s1.id, s2.id, s3.id])
    assert got == {s1.id: repo.latest_summary(s1.id), s2.id: repo.latest_summary(s2.id)}
    assert got[s1.id].version == 2 and got[s2.id].speaker_names == {"A": "田中"}
    assert repo.latest_summaries([]) == {}
    assert set(repo.latest_summaries({s2.id})) == {s2.id}


def test_latest_summaries_many_ids_in_one_query(repo):
    s = _session(repo)
    _summary(repo, s, "x")
    statements = []
    repo.conn.set_trace_callback(statements.append)
    got = repo.latest_summaries([f"missing-{i}" for i in range(40_000)] + [s.id])
    repo.conn.set_trace_callback(None)
    assert set(got) == {s.id} and len(statements) == 1


# --- migration v4 -> v5 -----------------------------------------------------------------------------


def test_migration_from_v4_keeps_existing_rows(tmp_path):
    db = tmp_path / "old.db"
    sid = "20261212-100000-abcd"
    conn = sqlite3.connect(db, isolation_level=None)
    conn.executescript(
        f"BEGIN;\n{_SCHEMA_V1}\n{_SCHEMA_V2}\n{_SCHEMA_V3}\n{_SCHEMA_V4}\nPRAGMA user_version = 4;\nCOMMIT;"
    )
    conn.execute(
        """INSERT INTO sessions (id, title, started_at, input_type, template, status, diarization_enabled, created_at,
             updated_at) VALUES (?, '会議', '2026-12-12T10:00:00+09:00', 'import', 'general', 'done', 1, 'x', 'x')""",
        (sid,),
    )
    conn.execute(
        """INSERT INTO jobs (session_id, step, seq, state, attempts, started_at, finished_at, updated_at)
           VALUES (?, 'preprocess', 0, 'done', 1, 's', 'f', 'u')""",
        (sid,),
    )
    conn.close()
    with Repository(db) as repo:
        assert repo.conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION >= 5
        old = repo.get_session(sid)
        assert old.title == "会議" and old.category_id is None
        (job,) = repo.list_jobs(sid)
        assert job.state is JobState.done and (job.started_at, job.finished_at) == ("s", "f")
        assert job.queued_at is None and job.rerun is False
        c = repo.add_category("仕事")
        assert repo.update_session(sid, category_id=c.id).category_id == c.id
        enqueue_session(repo, sid)
        assert all(j.rerun and j.queued_at for j in repo.list_jobs(sid))
    with Repository(db) as repo:  # reopening does not migrate again
        assert [x.name for x in repo.list_categories()] == ["仕事"]
