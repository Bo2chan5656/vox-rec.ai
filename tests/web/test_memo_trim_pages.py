"""Pages for the memo (design §22) and for trimming at import (design §23): markup and the script contract."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from voicevault import web
from voicevault.summarize.memo import MAX_MEMO_CHARS, memo_hash

STATIC = Path(web.__file__).parent / "static"
PURPOSE = "参加者・議題・用語・重視してほしい点などを書いておくと、要約と「AI に質問」の参考にします。"


def _tag(html: str, element_id: str) -> str:
    m = re.search(rf'<[^>]*id="{element_id}"[^>]*>', html)
    assert m, element_id
    return m.group(0)


def _js(name: str) -> str:
    return (STATIC / name).read_text(encoding="utf-8")


def _hidden(tag: str) -> bool:
    return tag.endswith(" hidden>")


# --------------------------------------------------------------------------- import form
def test_import_form_has_a_closed_memo_box(client, cfg):
    cfg.summary.memo_max_chars = 1234
    html = client.get("/").text
    form = re.search(r'<form id="upload-form".*?</form>', html, re.S).group(0)
    assert "open" not in _tag(form, "upload-memo-box") and "メモを追加（任意）" in form
    assert PURPOSE in form and "テキストファイルを読み込む" in form
    field = _tag(form, "upload-memo")
    assert f'data-max-store="{MAX_MEMO_CHARS}"' in field and 'data-max-summary="1234"' in field
    assert re.search(r'<textarea id="upload-memo-text"[^>]*></textarea>', form)


def test_import_form_says_what_is_sent_and_what_trimming_does(client):
    html = client.get("/").text
    assert "文字起こしとメモに加えて録音の音声も Google Colab に送ります" in html
    assert "文字起こしとメモのテキストだけを送ります" in html
    assert "トリミングで間を除いた部分は無音になります" in html


def test_scripts_are_loaded_before_the_page_script(client, populated):
    home = client.get("/").text
    assert home.index("/static/memo.js") < home.index("/static/index.js")
    assert home.index("/static/trim.js") < home.index("/static/index.js")
    assert "/static/trim.css" in home and "/static/memo.css" in home
    page = client.get(f"/sessions/{populated().id}").text
    assert page.index("/static/memo.js") < page.index("/static/session.js") and "/static/memo.css" in page
    assert "/static/trim.js" not in page


# --------------------------------------------------------------------------- recording page
def test_memo_card_between_summary_and_questions(client, populated, repo):
    s = populated()
    repo.update_session(s.id, memo="</textarea><script>alert(1)</script>\n議題")
    html = client.get(f"/sessions/{s.id}").text
    assert html.index("要約</h2>") < html.index('id="memo-card"') < html.index('id="qa-card"')
    assert "&lt;/textarea&gt;&lt;script&gt;alert(1)&lt;/script&gt;\n議題</textarea>" in html
    assert "</textarea><script>" not in html
    assert PURPOSE in html and "メモを保存" in html
    assert "disabled" in _tag(html, "memo-save")
    assert _hidden(_tag(html, "memo-dirty")) and _hidden(_tag(html, "results-notice"))
    assert "新しい結果があります" in html


def test_memo_field_is_empty_without_a_memo(client, populated):
    html = client.get(f"/sessions/{populated().id}").text
    assert re.search(r'<textarea id="memo-text"[^>]*></textarea>', html)


@pytest.mark.parametrize("other_template", [False, True])
@pytest.mark.parametrize("other_memo", [False, True])
def test_summary_notice_for_template_and_memo(client, populated, repo, other_template, other_memo):
    s = populated()  # the summaries were made with "general" and without a memo
    if other_template:
        repo.update_session(s.id, template="meeting")
    if other_memo:
        repo.update_session(s.id, memo="用語：ミライ")
    html = client.get(f"/sessions/{s.id}").text
    assert _hidden(_tag(html, "summary-notice")) is not (other_template or other_memo)
    assert _hidden(_tag(html, "notice-template")) is not other_template
    assert _hidden(_tag(html, "notice-memo")) is not other_memo
    assert html.count('id="resummarize-btn"') == 1


def test_no_memo_notice_when_the_summary_used_the_memo(client, populated, repo):
    s = populated()
    repo.update_session(s.id, memo="用語：ミライ")
    repo.add_summary(s.id, template="general", model="fake", markdown="x", memo_hash=memo_hash("用語：ミライ"))
    assert _hidden(_tag(client.get(f"/sessions/{s.id}").text, "summary-notice"))


def test_trim_label_in_the_meta_line(client, populated, repo):
    s = populated()
    assert 'id="trim-label"' not in client.get(f"/sessions/{s.id}").text
    trim = {"name": "a.wav", "start_ms": 12_000, "end_ms": 60_000, "original_ms": 90_000, "original_sha256": "0"}
    repo.update_session(s.id, meta={"trims": [trim]})
    meta = re.search(r'<p class="meta">.*?</p>', client.get(f"/sessions/{s.id}").text, re.S).group(0)
    assert re.search(r'<span id="trim-label">トリミング 0:12〜1:00（元は 1:30）</span>', meta)


# --------------------------------------------------------------------------- scripts
def test_confirmations_mention_the_memo():
    for name in ("index.js", "session.js"):
        assert "この録音の音声とメモを Google Colab に送って" in _js(name)
    assert "文字起こしの本文とメモを Google Colab に送って" in _js("session.js")


def test_upload_sends_memo_and_trims():
    js = _js("index.js")
    assert 'form.append("memo"' in js and 'form.append("trims"' in js and "取り込んでいます…" in js


def test_trim_editor_leaves_decoding_to_the_server():
    js = _js("trim.js")
    assert "/api/upload/preview" in js and "AbortController" in js
    assert "decodeAudioData" not in js and "AudioContext" not in js
    assert "URL.createObjectURL" in js and "URL.revokeObjectURL" in js
    for text in (
        "再生位置を開始にする",
        "再生位置を終了にする",
        "全体に戻す",
        "波形を作っています…",
        "波形を作れませんでした",
    ):
        assert text in js


@pytest.mark.parametrize("name", ["memo.js", "trim.js"])
def test_new_scripts_insert_text_only(client, name):
    js = client.get(f"/static/{name}").text
    assert "innerHTML" not in js and "insertAdjacentHTML" not in js


def test_no_inline_styles_or_scripts(client, populated):
    for url in ("/", f"/sessions/{populated().id}"):
        html = client.get(url).text
        assert " style=" not in html and not re.search(r"<script(?![^>]*(?:src=|application/json))", html)


def test_csp_allows_blob_for_media_only(client):
    csp = client.get("/").headers["content-security-policy"]
    rules = dict(part.strip().split(" ", 1) for part in csp.split(";"))
    assert rules["media-src"] == "'self' blob:"
    assert [name for name, value in rules.items() if "blob:" in value] == ["media-src"]
    assert "unsafe" not in csp and rules["default-src"] == "'none'"
