"""Merging speakers in the web UI (design §21): the API, the session page and its script."""

from __future__ import annotations

import html
import re

import pytest

from voicevault.jobs.queue import enqueue_session
from voicevault.models import JobState, Segment, Speaker, Step
from voicevault.web import api

A, B, C = "SPEAKER_00", "SPEAKER_01", "SPEAKER_02"
EVIL = '"><img src=x onerror=alert(1)>'


@pytest.fixture
def spawned(monkeypatch):
    calls: list = []
    monkeypatch.setattr(api, "spawn_background_runner", lambda *a, **k: calls.append(a))
    return calls


@pytest.fixture
def three(repo, paths, make_session, spawned):
    def _make(a: str | None = None, b: str | None = None, c: str | None = None, *, jobs: bool = True) -> str:
        sid = make_session(repo, paths, seconds=4.0, title="定例").id
        repo.upsert_speakers(sid, [Speaker(A, a, 1000), Speaker(B, b, 200), Speaker(C, c, 30)])
        repo.replace_segments(
            sid, [Segment(i * 1000, i * 1000 + 900, f"発言{i}", speaker=x) for i, x in enumerate((A, B, None, C))]
        )
        used = {A: "話者1", B: "話者2", C: "話者3"}
        repo.add_summary(sid, template="general", model="fake", markdown="- 決定（話者1）", speaker_names=used)
        if jobs:
            enqueue_session(repo, sid)
            repo.conn.execute("UPDATE jobs SET state = 'done' WHERE session_id = ?", (sid,))
        return sid

    return _make


def url(sid: str, label: str) -> str:
    return f"/api/sessions/{sid}/speakers/{label}/merge"


def states(repo, sid):
    return {j.step: j.state for j in repo.list_jobs(sid)}


# --- API ------------------------------------------------------------------------------------------


def test_merge_and_unmerge(client, repo, three, spawned):
    sid = three("田中")
    r = client.post(url(sid, A), json={"into": C})
    assert r.status_code == 200
    assert r.json() == {
        "speakers": [
            {"label": B, "display_name": None, "name": "話者1", "total_ms": 200},
            {"label": C, "display_name": "田中", "name": "田中", "total_ms": 1030},
        ],
        "merged": [{"label": A, "name": "田中", "into": C, "into_name": "田中"}],
        "segment_speakers": [C, B, None, C],
    }
    assert states(repo, sid)[Step.export] is JobState.pending and len(spawned) == 1
    assert states(repo, sid)[Step.summarize] is JobState.done
    d = client.get(f"/api/sessions/{sid}").json()
    assert d["merged"] == r.json()["merged"] and d["speakers"] == r.json()["speakers"]
    assert [s["speaker_name"] for s in d["segments"]] == ["田中", "話者1", None, "田中"]
    assert d["summary"]["markdown"] == "- 決定（田中）"
    assert "田中" in client.get(f"/api/sessions/{sid}/export.md").text

    repo.conn.execute("UPDATE jobs SET state = 'done' WHERE session_id = ?", (sid,))
    r = client.delete(url(sid, A))
    assert r.status_code == 200 and r.json()["merged"] == []
    assert [s["name"] for s in r.json()["speakers"]] == ["田中", "話者2", "話者3"]
    assert r.json()["segment_speakers"] == [A, B, None, C]
    assert states(repo, sid)[Step.export] is JobState.pending and len(spawned) == 2


def test_names_of_unnamed_merged_speakers(client, three):
    sid = three(c="田中")
    r = client.post(url(sid, B), json={"into": C}).json()
    assert r["merged"] == [{"label": B, "name": "話者2", "into": C, "into_name": "田中"}]
    client.delete(url(sid, B))
    r = client.post(url(sid, A), json={"into": B}).json()  # the remaining one is 話者1 now
    assert r["merged"] == [{"label": A, "name": "元の話者1", "into": B, "into_name": "話者1"}]


def test_never_processed_recording_queues_nothing(client, repo, three, spawned):
    sid = three(jobs=False)
    assert client.post(url(sid, A), json={"into": B}).status_code == 200
    assert repo.list_jobs(sid) == [] and spawned == []


def test_invalid_requests(client, repo, three, spawned):
    sid = three()
    r = client.post(url(sid, A), json={"into": A})
    assert r.status_code == 400 and "同じ話者" in r.json()["detail"]
    for body in ({}, {"into": ""}, {"into": None}, {"into": B, "x": 1}):
        assert client.post(url(sid, A), json=body).status_code == 422
    for source, target in ((A, "SPEAKER_09"), ("SPEAKER_09", A)):
        r = client.post(url(sid, source), json={"into": target})
        assert r.status_code == 404 and "話者が見つかりません" in r.json()["detail"]
    r = client.delete(url(sid, A))
    assert r.status_code == 404 and "統合した話者が見つかりません" in r.json()["detail"]
    missing = "20260101-000000-abcd"
    assert client.post(url(missing, A), json={"into": B}).status_code == 404
    assert client.delete(url(missing, A)).status_code == 404
    assert [s.label for s in repo.list_speakers(sid)] == [A, B, C]
    assert spawned == [] and states(repo, sid)[Step.export] is JobState.done


def test_second_window_gets_404(client, three):
    sid = three()
    assert client.post(url(sid, A), json={"into": B}).status_code == 200
    assert client.post(url(sid, A), json={"into": B}).status_code == 404
    assert client.post(url(sid, C), json={"into": A}).status_code == 404
    assert client.delete(url(sid, A)).status_code == 200
    assert client.delete(url(sid, A)).status_code == 404


@pytest.mark.parametrize("step", ["diarize", "assign"])
@pytest.mark.parametrize("state", ["pending", "running", "waiting_colab"])
def test_conflict_while_diarization_is_not_finished(client, repo, three, spawned, step, state):
    sid = three()
    assert client.post(url(sid, A), json={"into": B}).status_code == 200
    spawned.clear()
    repo.conn.execute("UPDATE jobs SET state = 'done' WHERE session_id = ?", (sid,))
    repo.conn.execute("UPDATE jobs SET state = ? WHERE session_id = ? AND step = ?", (state, sid, step))
    for r in (client.post(url(sid, B), json={"into": C}), client.delete(url(sid, A))):
        assert r.status_code == 409 and "話者分離" in r.json()["detail"]
    assert [s.label for s in repo.list_speakers(sid)] == [B, C]
    assert spawned == [] and states(repo, sid)[Step.export] is JobState.done


@pytest.mark.parametrize(("step", "state"), [("summarize", "running"), ("diarize", "failed"), ("assign", "cancelled")])
def test_other_job_states_do_not_block(client, repo, three, step, state):
    sid = three()
    repo.conn.execute("UPDATE jobs SET state = ? WHERE session_id = ? AND step = ?", (state, sid, step))
    assert client.post(url(sid, A), json={"into": B}).status_code == 200


def test_csrf_header_is_required(raw_client, repo, three):
    sid = three()
    assert raw_client.post(url(sid, A), json={"into": B}).status_code == 403
    repo.merge_speakers(sid, A, B)
    assert raw_client.delete(url(sid, A)).status_code == 403
    assert len(repo.list_speaker_merges(sid)) == 1


# --- page -----------------------------------------------------------------------------------------


def transcript(text: str) -> list[tuple[str, str, str]]:
    return re.findall(r'<span class="spk spk-(\d)" data-label="([^"]*)">([^<]*)</span>', text)


def test_page_without_merges(client, three):
    text = client.get(f"/sessions/{three('田中')}").text
    assert '<div class="merged" id="merged-speakers" hidden>' in text
    assert '<p class="muted small" id="speakers-help">' in text
    assert f'data-label="{A}" data-name="田中" data-display-name="田中"' in text
    assert f'data-label="{B}" data-name="話者2" data-display-name=""' in text
    assert "/static/speakers.css" in text and "/static/speakers.js" in text
    assert "style=" not in text


def test_page_after_merges(client, repo, three):
    sid = three(c="田中")
    repo.merge_speakers(sid, A, C)
    text = client.get(f"/sessions/{sid}").text
    assert '<div class="merged" id="merged-speakers">' in text
    item = re.search(rf'<li data-label="{A}" data-into="{C}">(.*?)</li>', text).group(1)
    assert '<span class="merged-name">元の話者1</span> → <span class="merged-into">田中</span>' in item
    assert "分ける</button>" in item
    assert transcript(text) == [("1", C, "田中"), ("0", B, "話者1"), ("1", C, "田中")]
    # the script colors by the same order as the page
    order = [s["label"] for s in client.get(f"/api/sessions/{sid}").json()["speakers"]]
    assert [order.index(label) % 6 for _, label, _ in transcript(text)] == [1, 0, 1]


def test_single_speaker_has_nobody_to_merge_with(client, repo, three):
    sid = three()
    repo.merge_speakers(sid, A, C)
    repo.merge_speakers(sid, B, C)
    text = client.get(f"/sessions/{sid}").text
    assert '<p class="muted small" id="speakers-help" hidden>' in text
    assert text.count('class="speaker-form"') == 1 and text.count("分ける</button>") == 2


def test_names_are_escaped(client, repo, three):
    sid = three(EVIL, None, EVIL)
    repo.merge_speakers(sid, A, B)
    text = client.get(f"/sessions/{sid}").text
    assert "<img src=x" not in text
    assert f'<span class="merged-name">{html.escape(EVIL)}'.replace("&quot;", "&#34;") in text


def test_no_speakers_no_list(client, repo, paths, make_session):
    text = client.get(f"/sessions/{make_session(repo, paths, seconds=1.0).id}").text
    assert 'id="speakers"' not in text and "merged-speakers" not in text


def test_script_uses_a_private_drag_type_and_no_html(client):
    js = client.get("/static/speakers.js").text
    assert "application/x-voicevault-speaker" in js and "text/plain" not in js
    assert js.count("innerHTML") == 1  # the summary, rendered by the server
