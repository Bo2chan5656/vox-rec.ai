"""Session page: the 「AI に質問」 card (design.md section 17, UI side)."""

from __future__ import annotations

import re
from pathlib import Path

import jinja2
import pytest

from voicevault import web

HINT = "この録音の要約・文字起こし・メモをもとに AI が答えます。答えの中の時刻を押すと、その位置から再生します。"
STATIC = Path(web.__file__).parent / "static"


def _card_template() -> jinja2.Template:
    """The qa card alone, autoescaped like the app's Jinja environment."""
    src = (Path(web.__file__).parent / "templates" / "session.html").read_text(encoding="utf-8")
    m = re.search(r"\{% set _qa_msgs.*?id=\"qa-card\".*?</section>", src, re.S)
    assert m
    return jinja2.Environment(autoescape=True).from_string(m.group(0))


def _msg(**kw) -> dict:
    base = {
        "id": 1,
        "question": "結論は？",
        "answer": "結論は A です。[00:01:05] を参照。",
        "state": "done",
        "state_label": "完了",
        "location": "local",
        "location_label": "Mac",
        "model": "qwen3:8b",
        "error": None,
        "context_mode": "full",
    }
    return base | kw


def _card_html(*, colab_enabled=False, **ctx) -> str:
    ctx.setdefault("effective_locations", {"summarize": "Mac"})
    return _card_template().render(colab_enabled=colab_enabled, **ctx)


def _tag(html: str, element_id: str) -> str:
    m = re.search(rf'<[^>]*id="{element_id}"[^>]*>', html)
    assert m, element_id
    return m.group(0)


def test_session_page_has_qa_card(client, populated):
    s = populated()
    html = client.get(f"/sessions/{s.id}").text
    assert 'id="qa-card"' in html and '<h2 id="qa-title">AI に質問</h2>' in html
    assert HINT in html
    assert 'id="qa-form"' in html and 'id="qa-question"' in html and 'id="qa-location"' in html
    assert 'maxlength="2000"' in _tag(html, "qa-question")
    assert "例：結論は何でしたか？" in html and "質問する" in html and "履歴を消す" in html
    assert 'aria-live="polite"' in _tag(html, "qa-list")
    assert re.search(r'<script src="/static/qa\.js\?v=[0-9a-f]+" defer></script>', html)
    # placed right after the summary card, before the transcript card
    assert html.index("要約</h2>") < html.index('id="qa-card"') < html.index("文字起こし</h2>")


def test_qa_location_select_offers_colab_only_when_enabled(client, populated, cfg):
    s = populated()
    html = client.get(f"/sessions/{s.id}").text
    select = re.search(r'<select[^>]*id="qa-location".*?</select>', html, re.S).group(0)
    assert ">Mac</option>" in select and "Colab" not in select
    assert 'data-colab-enabled="false"' in _tag(html, "qa-card")
    assert 'id="qa-colab-hint"' in html and "hidden" in _tag(html, "qa-colab-hint")

    cfg.colab.enabled = True
    html = client.get(f"/sessions/{s.id}").text
    select = re.search(r'<select[^>]*id="qa-location".*?</select>', html, re.S).group(0)
    assert ">Mac</option>" in select and '<option value="colab">Colab</option>' in select
    assert 'data-colab-enabled="true"' in _tag(html, "qa-card")


def test_qa_card_data_attributes_and_colab_hint(client, populated, cfg):
    s = populated()
    cfg.colab.enabled = True
    html = client.get(f"/sessions/{s.id}").text
    card = _tag(html, "qa-card")
    assert 'data-summarize-location="local"' in card
    assert 'data-default-location="' in card and 'data-idle-minutes="' in card
    assert "Colab を選ぶと、要約・文字起こし・メモのテキストを Google Colab の VM に送ります。" in html
    assert "最初の質問は VM の準備に数分かかります。" in html and "分たつと VM を自動で返します。" in html

    cfg.processing.preset = "colab-text"  # summarize runs on Colab -> no confirmation needed
    html = client.get(f"/sessions/{s.id}").text
    assert 'data-summarize-location="colab"' in _tag(html, "qa-card")


def test_card_renders_without_backend_context():
    html = _card_html()
    assert 'data-default-location="local"' in html and 'data-idle-minutes="10"' in html
    assert "まだ質問はありません。" in html and "10分たつと" in html
    assert 'id="qa-clear"' in html and "hidden" in _tag(html, "qa-clear")


def test_card_renders_messages_and_escapes_text():
    msgs = [
        _msg(answer="<script>alert(1)</script> [00:01:05]", question="<b>x</b>?"),
        _msg(id=2, state="pending", answer=None, question="次は？", location_label="Colab", model=None),
        _msg(id=3, state="failed", answer=None, error="Colab の VM を借りられませんでした。", question="失敗"),
        _msg(id=4, state="done", answer="長い", context_mode="excerpt", question="抜粋"),
    ]
    html = _card_html(qa_messages=msgs, qa_default_location="colab", qa_colab_idle_minutes=7, colab_enabled=True)
    assert "<script>alert(1)</script>" not in html and "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "&lt;b&gt;x&lt;/b&gt;?" in html and "<b>x</b>" not in html
    assert 'data-state="pending"' in html and "順番待ち…" in html
    assert "Colab の VM を借りられませんでした。" in html
    assert "文字起こしが長いため、質問に関係しそうな部分だけを参照しました。" in html
    assert "Mac・qwen3:8b" in html
    assert "7分たつと VM を自動で返します。" in html
    assert 'data-default-location="colab"' in html
    assert '<option value="colab" selected>Colab</option>' in html
    assert "まだ質問はありません。" in html and "hidden" in _tag(html, "qa-empty")
    assert "hidden" not in _tag(html, "qa-clear")


def test_card_hint_when_idle_minutes_is_zero():
    html = _card_html(qa_colab_idle_minutes=0, colab_enabled=True)
    assert "分たつと" not in html and "VM はすぐに返します。" in html


def test_session_page_shows_stored_questions_when_backend_present(client, populated, repo):
    if not hasattr(repo, "add_question"):
        pytest.skip("backend (Q1) not landed yet")
    s = populated()
    m = repo.add_question(s.id, "<i>誰が話した？</i>", "local")
    repo.update_question(m.id, state="done", answer="<script>x</script> 田中 [00:00:02]", model="fake")
    html = client.get(f"/sessions/{s.id}").text
    assert "&lt;i&gt;誰が話した？&lt;/i&gt;" in html
    assert "<script>x</script>" not in html and "&lt;script&gt;x&lt;/script&gt;" in html


def test_qa_js_never_inserts_model_output_as_html():
    js = (STATIC / "qa.js").read_text(encoding="utf-8")
    assert "innerHTML" not in js and "insertAdjacentHTML" not in js and "outerHTML" not in js
    assert "X-VoiceVault" not in js  # sent by window.VV.api
    for text in (
        "順番待ち…",
        "回答を作成中…",
        "中止しました",
        "もう一度",
        "ほかの処理が終わってから回答します。",
        "最初の質問は Colab の VM の準備に数分かかります。",
        "文字起こしが長いため、質問に関係しそうな部分だけを参照しました。",
        "この録音の質問と答えをすべて消します。よろしいですか？",
        "この録音の要約・文字起こし・メモのテキストを Google Colab に送って回答を作ります。よろしいですか？",
    ):
        assert text in js
    assert "Colab の VM を使用中" in js and "ごろ自動で返却" in js
    assert "/api/qa/release" in js and "visibilitychange" in js


def test_qa_js_is_served(client):
    r = client.get("/static/qa.js")
    assert r.status_code == 200 and "qa-card" in r.text
