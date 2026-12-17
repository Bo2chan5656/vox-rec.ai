import json
import re

import pytest

from voicevault.web.render import strip_summary_timestamps as strip


@pytest.mark.parametrize(
    ("src", "want"),
    [
        ("見積を出す（[00:12:34] 田中）", "見積を出す（田中）"),
        ("見積を出す（[00:12:34]）", "見積を出す"),
        ("見積を出す （[00:12:34]）。", "見積を出す。"),
        ("（[00:12:34] 田中、[00:15:01] 佐藤）", "（田中、佐藤）"),
        ("（[00:12:34]、[00:15:01] 田中）", "（田中）"),
        ("([00:12:34] Tanaka)", "(Tanaka)"),
        ("(Tanaka, [00:12:34])", "(Tanaka)"),
        ("[00:12:34] 田中: 発言", "田中: 発言"),
        ("  - [01:02] 田中: 発言", "  - 田中: 発言"),
        ("x（[0:12:34] 田中）", "x（田中）"),
        ("x（［00:12:34］ 田中）", "x（田中）"),
        ("x（[00:12:34–00:13:10] 田中）", "x（田中）"),
        ("x（[00:12:34 - 00:13:10]）", "x"),
        ("x（[00:12:34〜00:13:10] 田中）", "x（田中）"),
        ("x [00:12:34] y", "x y"),
        ("- a [00:12:34]\n- b", "- a\n- b"),
        ("[00:12:34](http://x) 発言", "発言"),
    ],
)
def test_strip_examples(src, want):
    assert strip(src) == want


@pytest.mark.parametrize(
    "text",
    [
        "16:00から会議",
        "12:30 に集合",
        "2026-12-12 の件",
        "[資料](http://example.com/a:b) を参照",
        "（田中）と(Tanaka)と (注意)",
        "a  b",
    ],
)
def test_strip_leaves_other_text(text):
    assert strip(text) == text


def test_strip_multiline_and_idempotent():
    src = (
        "## 決定事項\n\n- 来週までに見積を出す（[00:12:34] 田中）\n- 予算は据え置き（[00:15:01]）\n"
        "- 16:00から再開（[01:00:00–01:02:00] 佐藤、[01:05:00] 鈴木）\n\n## 経過\n[00:00:10] 田中: はじめます\n"
    )
    want = (
        "## 決定事項\n\n- 来週までに見積を出す（田中）\n- 予算は据え置き\n"
        "- 16:00から再開（佐藤、鈴木）\n\n## 経過\n田中: はじめます\n"
    )
    assert strip(src) == want
    assert strip(strip(src)) == strip(src)
    assert strip("") == ""


def _copy_data(html: str) -> dict:
    m = re.search(r'<script type="application/json" id="summary-copy-data">(.*?)</script>', html, re.S)
    assert m
    return json.loads(m.group(1))


def test_page_has_copy_button_and_data(client, repo, paths, make_session):
    s = make_session(repo, paths)
    repo.add_summary(s.id, template="general", model="fake", markdown="- 見積を出す（[00:12:34] 田中）")
    r = client.get(f"/sessions/{s.id}")
    assert 'id="summary-copy"' in r.text
    assert "要約をコピーします（時刻は省きます）" in r.text
    data = _copy_data(r.text)
    assert "[00:" not in data["markdown"] and "田中" in data["markdown"]
    assert "[00:" not in data["html"]
    assert "[00:12:34]" in r.text.split('id="summary-copy-data"')[0]  # displayed summary keeps times
    assert r.context["summary_copy_markdown"] == "- 見積を出す（田中）"


def test_page_without_summary_has_no_copy(client, repo, paths, make_session):
    s = make_session(repo, paths)
    r = client.get(f"/sessions/{s.id}")
    assert 'id="summary-copy"' not in r.text
    assert 'id="summary-copy-data"' not in r.text
    assert r.context["summary_copy_markdown"] == "" and r.context["summary_copy_html"] == ""


def test_copy_data_cannot_break_out_of_script(client, repo, paths, make_session):
    s = make_session(repo, paths)
    repo.add_summary(s.id, template="general", model="fake", markdown="x </script><b>y</b> [00:01:02] z")
    r = client.get(f"/sessions/{s.id}")
    inner = r.text.split('id="summary-copy-data">', 1)[1].split("</script>", 1)[0]
    assert "<" not in inner
    assert "</script>" in _copy_data(r.text)["markdown"]


@pytest.mark.parametrize(
    "src,expected",
    [
        ("1. 締め切りは 12:30（[00:12:34]–[00:13:00] 田中）", "1. 締め切りは 12:30（田中）"),
        ("- 説明（[00:01:00] 〜 [00:02:30]）", "- 説明"),
        ("[00:01:00]-[00:02:00] 田中: 冒頭", "田中: 冒頭"),
    ],
)
def test_two_bracketed_times_joined_as_a_range(src, expected):
    assert strip(src) == expected
    assert strip(expected) == expected
