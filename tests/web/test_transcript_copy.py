"""The transcript's copy button. The text is put together in the browser from the shown segments, so these
tests cover the button and the elements that session.js reads."""

from __future__ import annotations

import re


def test_page_has_copy_button_and_the_parts_it_reads(client, populated):
    s = populated()
    html = client.get(f"/sessions/{s.id}").text
    assert html.count('id="transcript-copy"') == 1
    assert "文字起こしをコピーします（時刻は省きます）" in html
    transcript = html.split('id="transcript">', 1)[1].split("</ol>", 1)[0]
    assert transcript.count('class="seg"') == transcript.count('class="txt"') == 3
    assert re.findall(r'class="spk spk-\d" data-label="(\w+)">([^<]+)<', transcript) == [
        ("SPEAKER_00", "田中"),
        ("SPEAKER_01", "話者2"),
    ]


def test_page_without_transcript_has_no_copy(client, repo, paths, make_session):
    s = make_session(repo, paths)
    repo.add_summary(s.id, template="general", model="fake", markdown="要約だけ")
    html = client.get(f"/sessions/{s.id}").text
    assert 'id="summary-copy"' in html
    assert 'id="transcript-copy"' not in html


def test_session_js_handles_the_button(client):
    js = client.get("/static/session.js").text
    assert "#transcript-copy" in js and "#summary-copy" in js
