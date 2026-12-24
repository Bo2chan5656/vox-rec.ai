"""「過去の要約」 on the home page: filters, sorting, excerpts, upload category (design §19)."""

from __future__ import annotations

import re
from datetime import datetime

import pytest

from voicevault.models import Segment, SessionStatus, Speaker
from voicevault.summarize.names import current_speaker_names
from voicevault.web import pages
from voicevault.web.library import (
    LibraryQuery,
    current_names_for,
    parse_query,
    query_url,
    summary_excerpt,
)


@pytest.fixture
def library(repo, paths, make_session):
    """Two categories and four recordings: title -> Session."""
    work = repo.add_category("仕事", color=0)
    home = repo.add_category("私用", color=1)

    def add(title, day, *, category=None, status=SessionStatus.done, seconds=1.0, summary=None):
        s = make_session(repo, paths, seconds=seconds, title=title, started_at=datetime(2026, 12, day, 9, 0))
        repo.update_session(s.id, status=status, category_id=category)
        if summary:
            repo.add_summary(s.id, template="general", model="fake", markdown=summary)
        return repo.get_session(s.id)

    return {
        "work": work,
        "home": home,
        "alpha": add("alpha 朝会", 1, category=work.id, seconds=3.0, summary="予算を決めた"),
        "bravo": add("bravo", 2, category=home.id, status=SessionStatus.failed),
        "charlie": add("charlie", 3, status=SessionStatus.imported, seconds=2.0),
        "delta": add("delta", 4, category=work.id, status=SessionStatus.stopped),
    }


def _listed(html: str) -> list[str]:
    """Titles in the order of the list."""
    part = html.split('id="session-list"')[1]
    return [t.split()[0] for t in re.findall(r'<a href="/sessions/[^"]+">([^<]*)</a>', part)]


def _count(html: str) -> str:
    return re.search(r"\d+ 件中 \d+ 件", html).group(0)


def test_filters(client, library):
    work, home = library["work"], library["home"]
    html = client.get("/").text
    assert _listed(html) == ["delta", "charlie", "bravo", "alpha"] and _count(html) == "4 件中 4 件"
    assert "絞り込みを解除" not in html and "過去の要約" in html
    for query, expected in (
        (f"category={work.id}", ["delta", "alpha"]),
        (f"category={home.id}", ["bravo"]),
        ("category=none", ["charlie"]),
        ("status=done", ["alpha"]),
        ("status=active", ["charlie"]),
        ("status=failed", ["delta", "bravo"]),
        (f"status=failed&category={work.id}", ["delta"]),
        ("q=alpha", ["alpha"]),
        ("q=予算", ["alpha"]),  # the latest summary
        ("q=朝会 予算", ["alpha"]),
    ):
        html = client.get(f"/?{query}").text
        assert _listed(html) == expected, query
        assert _count(html) == f"4 件中 {len(expected)} 件" and "絞り込みを解除" in html, query


def test_no_match_differs_from_no_recordings(client, library):
    html = client.get("/?q=存在しない語").text
    assert "条件に合う録音はありません" in html and "まだ録音がありません" not in html
    assert _count(html) == "4 件中 0 件" and 'href="/"' in html


def test_sorts(client, library):
    for sort, expected in (
        ("new", ["delta", "charlie", "bravo", "alpha"]),
        ("old", ["alpha", "bravo", "charlie", "delta"]),
        ("title", ["alpha", "bravo", "charlie", "delta"]),
        ("long", ["alpha", "charlie", "delta", "bravo"]),
        ("category", ["delta", "alpha", "bravo", "charlie"]),
    ):
        assert _listed(client.get(f"/?sort={sort}").text) == expected, sort


def test_category_sort_has_group_headings(client, library):
    html = client.get("/?sort=category").text
    heads = [
        " ".join(re.sub(r"<[^>]+>", " ", block).split()) for block in re.findall(r"<th colspan.*?</th>", html, re.S)
    ]
    assert heads == ["仕事 2 件", "私用 1 件", "未分類 1 件"]
    assert "group-row" not in client.get("/?sort=new").text


def test_chips_show_totals_and_the_active_one(client, library):
    work = library["work"]
    html = client.get(f"/?category={work.id}&status=done&sort=old").text
    chips = re.findall(r'<a class="cat-chip[^"]*" href="([^"]*)" data-category="([^"]*)"([^>]*)>(.*?)</a>', html, re.S)
    text = {value: " ".join(re.sub(r"<[^>]+>", " ", body).split()) for _, value, _, body in chips}
    assert text == {"": "すべて 4", str(work.id): "仕事 2", str(library["home"].id): "私用 1", "none": "未分類 1"}
    assert [value for _, value, attrs, _ in chips if "aria-current" in attrs] == [str(work.id)]
    assert chips[0][0] == "/?status=done&amp;sort=old"  # the other filters are kept
    assert f'<input type="hidden" name="category" value="{work.id}">' in html
    assert '<option value="done" selected>' in html and '<option value="old" selected>' in html


def test_limit_is_announced(client, library, monkeypatch):
    assert "件まで表示しています" not in client.get("/").text
    monkeypatch.setattr(pages, "LIST_LIMIT", 2)
    html = client.get("/").text
    assert _listed(html) == ["delta", "charlie"] and _count(html) == "4 件中 4 件"
    assert "4 件のうち、並び順の先頭から 2 件まで表示しています" in html
    html = client.get("/?sort=category").text  # group counts are of all matches, not only the shown rows
    assert _listed(html) == ["delta", "alpha"] and re.search(r'<span class="cat-count">2 件</span>', html)


@pytest.mark.parametrize(
    "query",
    [
        "category=abc&sort=x&status=nope",
        "category=999999",
        f"category={10**40}",
        f"category={'9' * 5000}",
        "category=1&category=abc&sort=new&sort=zz",
        "category=%20%20&status=%20&q=%20%E3%80%80&sort=%20",
        "category=-1",
        "q=%00%25_%5C%27%22",
        "q=" + "a+" * 400,
    ],
)
def test_junk_query_never_fails(client, library, query):
    r = client.get(f"/?{query}")
    assert r.status_code == 200


def test_parse_query_and_urls(repo):
    c = repo.add_category("x")
    cats = repo.list_categories()
    assert parse_query({}, cats) == LibraryQuery()
    assert parse_query({"category": "77", "status": "x", "sort": "id"}, cats) == LibraryQuery()
    q = parse_query({"category": f" {c.id} ", "status": "done", "q": "  a　 b ", "sort": "long"}, cats)
    assert q == LibraryQuery(category=c.id, status="done", q="a b", sort="long")
    assert len(parse_query({"q": "x" * 500}, cats).q) == 100
    assert query_url(LibraryQuery()) == "/"
    assert query_url(q, category="none", status="", q="") == "/?category=none&sort=long"
    assert query_url(q) == f"/?category={c.id}&status=done&q=a+b&sort=long"


def test_titles_names_and_queries_are_escaped(client, repo, paths, make_session):
    c = repo.add_category('<b>"cat"</b>')
    s = make_session(repo, paths, title='<i>"x"</i>')
    repo.update_session(s.id, category_id=c.id)
    repo.add_summary(s.id, template="general", model="fake", markdown="<img src=x onerror=alert(1)> 本文")
    for url in ("/", "/?sort=category", '/?q="><script>alert(1)</script>', f"/sessions/{s.id}"):
        html = client.get(url).text
        for raw in ("<b>", "<i>", "<img", "<script>alert"):
            assert raw not in html, (url, raw)
    assert "&lt;b&gt;" in client.get("/").text and "&lt;img" in client.get("/").text
    assert " style=" not in client.get("/").text  # CSP: no inline styles


def test_excerpt_is_plain_text():
    md = (
        "# 見出し\n\n## 概要\n\n- **結論：**予算を [00:12:34] 決めた（[00:13:00] 田中）\n- [ ] `make` を実行\n\n"
        "| 担当 | 期限 |\n|---|---|\n| 佐藤 | 金曜 |\n\n```\nsecret = 1\n```\n\n詳しくは [資料](https://example.com) と"
        " *強調* ~~取消~~\n"
    )
    assert summary_excerpt(md) == "結論：予算を 決めた（田中） make を実行 詳しくは 資料 と 強調 取消"
    assert summary_excerpt("") == "" and summary_excerpt("# 見出しだけ") == ""
    long = summary_excerpt("あ" * 500)
    assert long == "あ" * 140 + "…"
    table = "| a | b |\n|---|---|\n" + "| x | y |\n" * 1000 + "\n本文です"
    assert summary_excerpt(table) == "本文です"  # found beyond the first chunk


def test_list_shows_excerpts_of_the_latest_summary(client, repo, paths, make_session):
    s = make_session(repo, paths, title="a")
    assert "要約はまだありません" in client.get("/").text
    repo.add_summary(s.id, template="general", model="fake", markdown="古い本文")
    repo.add_summary(s.id, template="general", model="fake", markdown="# 題\n\n新しい本文")
    html = client.get("/").text
    assert "新しい本文" in html and "古い本文" not in html and "要約はまだありません" not in html


def test_excerpts_use_the_current_speaker_names(client, repo, paths, make_session):
    s = make_session(repo, paths, title="a")
    repo.upsert_speakers(s.id, [Speaker(label="SPEAKER_00"), Speaker(label="SPEAKER_01")])
    repo.replace_segments(s.id, [Segment(start_ms=0, end_ms=1000, text="x", speaker="SPEAKER_00")])
    repo.add_summary(
        s.id,
        template="general",
        model="fake",
        markdown="話者1が話者2に依頼した",
        speaker_names={"SPEAKER_00": "話者1", "SPEAKER_01": "話者2"},
    )
    assert "話者1が話者2に依頼した" in client.get("/").text
    repo.rename_speaker(s.id, "SPEAKER_00", "佐藤")
    assert "佐藤が話者2に依頼した" in client.get("/").text
    repo.rename_speaker(s.id, "SPEAKER_00", "鈴木")
    assert "鈴木が話者2に依頼した" in client.get("/").text


def test_batched_names_match_the_per_session_ones(repo, paths, make_session):
    a, b, c = (make_session(repo, paths) for _ in range(3))
    repo.upsert_speakers(a.id, [Speaker(label="SPEAKER_01", display_name="田中")])
    repo.replace_segments(
        a.id,
        [
            Segment(start_ms=0, end_ms=1, text="x", speaker="SPEAKER_00"),
            Segment(start_ms=2, end_ms=3, text="y", speaker=None),
        ],
    )
    repo.upsert_speakers(b.id, [Speaker(label="SPEAKER_00")])
    names = current_names_for(repo, [a.id, b.id, c.id])
    assert names == {s.id: current_speaker_names(repo, s.id) for s in (a, b, c)}
    assert names[a.id] == {"SPEAKER_00": "話者1", "SPEAKER_01": "田中"} and names[c.id] == {}


def test_category_selects_on_the_pages(client, library):
    work, alpha, charlie = library["work"], library["alpha"], library["charlie"]
    html = client.get("/").text
    row = html.split(f'<tr data-sid="{alpha.id}"')[1].split("</tr>")[0]
    assert f'<option value="{work.id}" data-color="0" selected>仕事</option>' in row
    assert 'aria-label="「alpha 朝会」のカテゴリ"' in row and "cat-cell cat-0" in row
    assert 'id="category-manager"' in html and "「仕事」を削除" in html and 'data-role="open-manager"' not in html
    upload = re.search(r'<select id="upload-category".*?</select>', html, re.S).group(0)
    assert '<option value="">未分類</option>' in upload and "selected" not in upload
    upload = re.search(r'<select id="upload-category".*?</select>', client.get(f"/?category={work.id}").text, re.S)
    assert f'<option value="{work.id}" selected>仕事</option>' in upload.group(0)

    edit = client.get(f"/sessions/{alpha.id}").text.split('id="edit-form"')[1].split("</form>")[0]
    assert f'<option value="{work.id}" selected>仕事</option>' in edit and 'name="category_id"' in edit
    edit = client.get(f"/sessions/{charlie.id}").text.split('id="edit-form"')[1].split("</form>")[0]
    select = edit.split('name="category_id"')[1].split("</select>")[0]
    assert "未分類" in select and "selected" not in select


def test_hint_without_categories(client):
    html = client.get("/").text
    assert 'data-role="open-manager"' in html and 'id="category-add"' in html
    assert "まだ録音がありません" in html and "upload-compact" not in html


# --- upload -------------------------------------------------------------------------------------------
@pytest.fixture
def spawned(monkeypatch):
    calls = []
    monkeypatch.setattr("voicevault.web.api.spawn_background_runner", lambda *a, **k: calls.append(a))
    return calls


def _wav(make_wav, tmp_path, name, seconds):
    path = make_wav(tmp_path / name, seconds, kind="speechlike")
    return ("files", (name, path.read_bytes(), "audio/wav"))


def test_upload_sets_the_category_on_every_session(client, repo, spawned, make_wav, tmp_path):
    c = repo.add_category("仕事")
    files = [_wav(make_wav, tmp_path, "a.wav", 2.0), _wav(make_wav, tmp_path, "b.wav", 3.0)]
    r = client.post("/api/upload", files=files, data={"category": str(c.id)})
    assert r.status_code == 200, r.text
    ids = r.json()["sessions"]
    assert len(ids) == 2 and [repo.get_session(i).category_id for i in ids] == [c.id, c.id]
    r = client.post("/api/upload", files=[_wav(make_wav, tmp_path, "c.wav", 4.0)], data={"category": ""})
    assert repo.get_session(r.json()["sessions"][0]).category_id is None


@pytest.mark.parametrize("category", ["999", "abc", "-1", "0", "1.5", str(10**30), "none"])
def test_upload_unknown_category_saves_nothing(client, repo, paths, spawned, make_wav, tmp_path, category):
    r = client.post("/api/upload", files=[_wav(make_wav, tmp_path, "a.wav", 2.0)], data={"category": category})
    assert r.status_code == 400 and "カテゴリ" in r.json()["detail"]
    assert repo.list_sessions() == [] and spawned == []
    assert not (paths.run / "uploads").exists()


# --- status badges ------------------------------------------------------------------------------------
def test_waiting_recordings_are_shown_as_waiting(client, repo, paths, make_session, monkeypatch):
    from voicevault.jobs.overview import QueueItem, QueueOverview
    from voicevault.models import Step

    s = make_session(repo, paths, title="a")
    item = QueueItem(s.id, "a", "waiting", "new", Step.preprocess, Step.preprocess, 1, 6, "local", reason="power")
    monkeypatch.setattr(pages, "queue_overview", lambda *a, **k: QueueOverview(waiting=[item]))
    assert '<span class="badge st-waiting">待機中</span>' in client.get("/").text


def test_list_still_shows_when_the_queue_cannot_be_read(client, repo, paths, make_session, monkeypatch):
    s = make_session(repo, paths, title="a")

    def broken(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(pages, "queue_overview", broken)
    r = client.get("/")
    assert r.status_code == 200 and f"/sessions/{s.id}" in r.text
