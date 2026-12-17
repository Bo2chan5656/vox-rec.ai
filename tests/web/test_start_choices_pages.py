"""Pages for choosing template/location at import and the 「要約し直す」 notice on the session page."""

from __future__ import annotations

import re


def _tag(html: str, element_id: str) -> str:
    m = re.search(rf'<[^>]*id="{element_id}"[^>]*>', html)
    assert m, element_id
    return m.group(0)


def _select(html: str, element_id: str) -> str:
    m = re.search(rf'<select[^>]*id="{element_id}".*?</select>', html, re.S)
    assert m, element_id
    return m.group(0)


def test_index_renders_template_and_location_selects(client, cfg):
    html = client.get("/").text
    form = re.search(r'<form id="upload-form".*?</form>', html, re.S).group(0)
    assert 'name="template"' in form and 'name="location"' in form
    assert "要約テンプレート" in form and "処理場所" in form
    assert "取り込んで処理を開始" in form and "取り消し" in form
    template_select = _select(html, "upload-template")
    assert f'<option value="{cfg.summary.default_template}" selected>' in template_select
    assert "汎用" in template_select and "会議" in template_select
    location_select = _select(html, "upload-location")
    assert len(re.findall(r"\bselected\b", location_select)) == 1
    for label in ("Mac", "Colab（音声を含む）", "Colab（要約のみ）"):
        assert label in location_select
    assert "音声も Google Colab に送ります" in form and "テキストだけを送ります" in form


def test_session_notice_shown_when_template_differs(client, populated, repo):
    s = populated()  # summaries were made with "general"
    repo.update_session(s.id, template="meeting")
    html = client.get(f"/sessions/{s.id}").text
    notice = _tag(html, "summary-notice")
    assert "hidden" not in notice and 'data-summary-template="general"' in notice
    assert 'この要約は「<span id="notice-old">汎用</span>」テンプレートで作られています' in html
    assert '現在のテンプレートは「<span id="notice-new">会議</span>」です' in html
    assert "要約し直す" in html and 'id="resummarize-btn"' in html
    # meta line shows the template title, not the name
    assert "版 2／テンプレート 汎用／" in html


def test_session_notice_hidden_when_template_matches(client, populated):
    s = populated()
    html = client.get(f"/sessions/{s.id}").text
    notice = _tag(html, "summary-notice")
    assert " hidden" in notice and 'data-summary-template="general"' in notice
    assert "版 2／テンプレート 汎用／" in html


def test_session_notice_hidden_without_summary(client, repo, paths, make_session):
    s = make_session(repo, paths)
    html = client.get(f"/sessions/{s.id}").text
    notice = _tag(html, "summary-notice")
    assert " hidden" in notice and 'data-summary-template=""' in notice


def test_index_renders_join_option_checked_in_form(client):
    html = client.get("/").text
    form = re.search(r'<form id="upload-form".*?</form>', html, re.S).group(0)
    tag = _tag(form, "upload-join")
    assert 'type="checkbox"' in tag and 'name="join"' in tag and 'value="1"' in tag and "checked" in tag
    assert "1つの録音としてまとめる" in form
    assert "30分ごとに分かれた録音など、続けて録ったファイルを録音時刻の順につなげて1つとして処理します。" in form
    assert "hidden" in _tag(form, "upload-join-row")


def test_session_meta_source_count_snippet():
    from pathlib import Path

    import jinja2

    import voicevault.web as web

    src = (Path(web.__file__).parent / "templates" / "session.html").read_text(encoding="utf-8")
    m = re.search(r"\{% if \(source_count.*?\{% endif %\}", src, re.S)
    assert m
    tpl = jinja2.Template(m.group(0))
    assert "2 ファイルをつなげた録音" in tpl.render(source_count=2)
    assert "つなげた録音" not in tpl.render(source_count=1)
    assert "つなげた録音" not in tpl.render()


def test_session_page_has_no_join_label_for_single_file(client, populated):
    s = populated()
    assert "ファイルをつなげた録音" not in client.get(f"/sessions/{s.id}").text
