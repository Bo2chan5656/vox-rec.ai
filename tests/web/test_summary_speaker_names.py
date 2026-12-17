"""Renamed speakers show up in the summary on the page and in the API (design §18)."""

from __future__ import annotations

import json
import re

from voicevault.models import Segment, Speaker

USED = {"SPEAKER_00": "話者1", "SPEAKER_01": "話者2"}
MD = "### 要点\n- 見積を出す（[00:00:01] 話者1）\n- 承認（[00:00:03] 話者2）"


def _session(repo, paths, make_session):
    s = make_session(repo, paths, seconds=6.0, title="定例")
    repo.upsert_speakers(s.id, [Speaker(label="SPEAKER_00"), Speaker(label="SPEAKER_01")])
    repo.replace_segments(
        s.id,
        [
            Segment(start_ms=1000, end_ms=2000, text="見積を出します", speaker="SPEAKER_00"),
            Segment(start_ms=3000, end_ms=4000, text="承認します", speaker="SPEAKER_01"),
        ],
    )
    repo.add_summary(s.id, template="general", model="fake", markdown=MD, speaker_names=USED)
    return s


def _copy_data(html: str) -> dict:
    m = re.search(r'<script type="application/json" id="summary-copy-data">(.*?)</script>', html, re.S)
    assert m
    return json.loads(m.group(1))


def test_page_shows_renamed_speaker(client, repo, paths, make_session):
    s = _session(repo, paths, make_session)
    repo.rename_speaker(s.id, "SPEAKER_00", "田中")
    r = client.get(f"/sessions/{s.id}")
    body = r.text.split('id="summary-body"')[1].split("</div>")[0]
    assert "見積を出す（[00:00:01] 田中）" in body and "話者1" not in body and "話者2" in body
    data = _copy_data(r.text)
    assert data["markdown"] == "### 要点\n- 見積を出す（田中）\n- 承認（話者2）"
    assert "田中" in data["html"] and "[00:" not in data["html"]
    assert r.context["summary_copy_markdown"] == data["markdown"]


def test_api_summary_has_names_applied_and_copy_keys(client, repo, paths, make_session):
    s = _session(repo, paths, make_session)
    r = client.put(f"/api/sessions/{s.id}/speakers/SPEAKER_01", json={"name": "佐藤"})
    assert r.status_code == 200 and set(r.json()) == {"speakers"}
    d = client.get(f"/api/sessions/{s.id}/summaries/1").json()
    assert {"version", "template", "model", "location", "created_at"} <= set(d)
    assert d["markdown"] == MD.replace("話者2", "佐藤")
    assert "承認（[00:00:03] 佐藤）" in d["html"]
    assert d["original_markdown"] == MD
    assert d["copy_markdown"] == "### 要点\n- 見積を出す（話者1）\n- 承認（佐藤）"
    assert "佐藤" in d["copy_html"] and "[00:" not in d["copy_html"]
    latest = client.get(f"/api/sessions/{s.id}").json()["summary"]
    assert latest["markdown"] == d["markdown"] and latest["original_markdown"] == MD


def test_swap_names_via_api(client, repo, paths, make_session):
    s = _session(repo, paths, make_session)
    client.put(f"/api/sessions/{s.id}/speakers/SPEAKER_00", json={"name": "話者2"})
    client.put(f"/api/sessions/{s.id}/speakers/SPEAKER_01", json={"name": "話者1"})
    d = client.get(f"/api/sessions/{s.id}/summaries/1").json()
    assert d["markdown"] == "### 要点\n- 見積を出す（[00:00:01] 話者2）\n- 承認（[00:00:03] 話者1）"
