from __future__ import annotations

import re


def test_summary_hooks_present(client, populated):
    s = populated()
    html = client.get(f"/sessions/{s.id}").text
    m = re.search(r'<div class="md" id="summary-body" data-summary-version="(\d+)"', html)
    assert m and m.group(1) == "2"
    assert 'id="summary-copy-data"' in html
    v1 = client.get(f"/sessions/{s.id}?v=1").text
    assert 'data-summary-version="1"' in v1


def test_no_summary_has_no_hooks(client, repo, paths, make_session):
    s = make_session(repo, paths, seconds=3.0, title="空")
    html = client.get(f"/sessions/{s.id}").text
    assert "summary-body" not in html and "data-summary-version" not in html


def test_speakers_js_refetches_summary(client):
    js = client.get("/static/speakers.js").text
    assert '"/summaries/"' in js and "#summary-body" in js and "#summary-copy-data" in js
