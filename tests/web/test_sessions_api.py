from __future__ import annotations

import pytest

from voicevault.models import JobState, SessionStatus, Step


def test_list_sessions(client, populated):
    s = populated()
    data = client.get("/api/sessions").json()
    assert [x["id"] for x in data["sessions"]] == [s.id]
    row = data["sessions"][0]
    assert row["status_label"] == "取り込み済"
    assert row["input_label"] == "取り込み"
    assert row["external_label"] == "送信なし"


def test_get_session_detail_json(client, populated, repo):
    from voicevault.jobs.queue import enqueue_session

    s = populated()
    enqueue_session(repo, s.id)
    d = client.get(f"/api/sessions/{s.id}").json()
    assert d["session"]["id"] == s.id
    assert [sp["name"] for sp in d["speakers"]] == ["田中", "話者2"]
    assert [seg["speaker_name"] for seg in d["segments"]] == ["田中", "話者2", None]
    assert d["summary"]["version"] == 2
    assert "<script>" not in d["summary"]["html"]
    assert [x["version"] for x in d["summaries"]] == [1, 2]
    assert [j["step"] for j in d["jobs"]] == [st.value for st in Step]
    assert d["jobs"][0]["state_label"] == "待機中"


def test_get_summary_version(client, populated):
    s = populated()
    r = client.get(f"/api/sessions/{s.id}/summaries/1")
    assert r.status_code == 200 and "旧要約" in r.json()["markdown"]
    assert client.get(f"/api/sessions/{s.id}/summaries/9").status_code == 404
    assert client.get("/api/sessions/nonexistent").status_code == 404


def test_patch_session(client, populated, repo):
    s = populated()
    r = client.patch(
        f"/api/sessions/{s.id}",
        json={
            "title": "  新しい題名  ",
            "diarization_enabled": False,
            "num_speakers": 2,
            "allow_external": True,
            "locations": {"transcribe": "local"},
        },
    )
    assert r.status_code == 200, r.text
    got = repo.get_session(s.id)
    assert got.title == "新しい題名"
    assert got.diarization_enabled is False
    assert got.num_speakers == 2
    assert got.allow_external is True
    assert got.locations == {"transcribe": "local"}
    # explicit null clears (auto), empty title clears the title
    client.patch(f"/api/sessions/{s.id}", json={"title": "", "num_speakers": None})
    got = repo.get_session(s.id)
    assert got.title is None and got.num_speakers is None


def test_patch_validation(client, populated):
    s = populated()
    url = f"/api/sessions/{s.id}"
    assert client.patch(url, json={"locations": {"preprocess": "colab"}}).status_code == 400
    assert client.patch(url, json={"locations": {"export": "local"}}).status_code == 400
    assert client.patch(url, json={"locations": {"transcribe": "mars"}}).status_code == 400
    assert client.patch(url, json={"locations": {"bogus": "local"}}).status_code == 400
    assert client.patch(url, json={"min_speakers": 4, "max_speakers": 2}).status_code == 400
    assert client.patch(url, json={"num_speakers": 0}).status_code == 422
    assert client.patch(url, json={"id": "x"}).status_code == 422  # unknown fields are refused
    assert client.patch(url, json={"template": "../../etc/passwd"}).status_code == 400
    assert client.patch("/api/sessions/nonexistent", json={"title": "x"}).status_code == 404


def test_patch_template_checked_against_list(client, populated, repo, monkeypatch):
    from voicevault.summarize.templates import TemplateInfo

    monkeypatch.setattr(
        "voicevault.summarize.templates.list_templates",
        lambda cfg: [TemplateInfo("general", "汎用", "", None), TemplateInfo("meeting", "会議", "", None)],
    )
    s = populated()
    assert client.patch(f"/api/sessions/{s.id}", json={"template": "meeting"}).status_code == 200
    assert repo.get_session(s.id).template == "meeting"
    assert client.patch(f"/api/sessions/{s.id}", json={"template": "nope"}).status_code == 400
    assert [t["name"] for t in client.get("/api/templates").json()["templates"]] == ["general", "meeting"]


def _raise_ni(*args, **kwargs):
    raise NotImplementedError


def test_templates_501_when_not_implemented(client, populated, monkeypatch):
    # API says 501, pages still render (template select falls back to known names)
    monkeypatch.setattr("voicevault.summarize.templates.list_templates", _raise_ni)
    assert client.get("/api/templates").status_code == 501
    s = populated()
    assert client.get(f"/sessions/{s.id}").status_code == 200


def _states(repo, sid):
    return {j.step.value: j.state for j in repo.list_jobs(sid)}


@pytest.fixture
def spawned(monkeypatch):
    calls = []
    monkeypatch.setattr("voicevault.web.api.spawn_background_runner", lambda *a, **k: calls.append(a))
    return calls


def test_reprocess_enqueues_and_spawns(client, populated, repo, spawned):
    s = populated()
    r = client.post(f"/api/sessions/{s.id}/reprocess", json={"from_step": "transcribe"})
    assert r.status_code == 200, r.text
    st = _states(repo, s.id)
    assert st["transcribe"] == JobState.pending and st["summarize"] == JobState.pending
    assert len(spawned) == 1
    assert client.post(f"/api/sessions/{s.id}/reprocess", json={"from_step": "bogus"}).status_code == 422


def test_diarize_enables_and_enqueues(client, populated, repo, spawned):
    s = populated()
    repo.update_session(s.id, diarization_enabled=False)
    r = client.post(f"/api/sessions/{s.id}/diarize")
    assert r.status_code == 200
    assert repo.get_session(s.id).diarization_enabled is True
    assert _states(repo, s.id)["diarize"] == JobState.pending
    assert len(spawned) == 1


def test_summarize_sets_template_and_enqueues(client, populated, repo, spawned):
    from voicevault.jobs.queue import enqueue_session

    s = populated()
    enqueue_session(repo, s.id)
    for job in repo.list_jobs(s.id):  # pretend everything has finished
        repo.conn.execute("UPDATE jobs SET state='done' WHERE id=?", (job.id,))
    r = client.post(f"/api/sessions/{s.id}/summarize", json={"template": "meeting"})
    assert r.status_code == 200
    st = _states(repo, s.id)
    assert st["summarize"] == JobState.pending and st["export"] == JobState.pending
    assert st["transcribe"] == JobState.done
    assert repo.get_session(s.id).template == "meeting"
    assert len(spawned) == 1
    # no body at all is fine too
    assert client.post(f"/api/sessions/{s.id}/summarize").status_code == 200


def test_processing_refused_while_running(client, populated, repo, spawned):
    from voicevault.jobs.queue import enqueue_session, mark_running

    s = populated()
    enqueue_session(repo, s.id)
    mark_running(repo, repo.list_jobs(s.id)[0].id)
    assert client.post(f"/api/sessions/{s.id}/reprocess", json={"from_step": "preprocess"}).status_code == 409
    assert client.post(f"/api/sessions/{s.id}/diarize").status_code == 409
    assert client.post(f"/api/sessions/{s.id}/summarize").status_code == 409
    assert spawned == []


def test_jobs_polling_endpoint(client, populated, repo):
    from voicevault.jobs.queue import enqueue_session

    s = populated()
    d = client.get(f"/api/sessions/{s.id}/jobs").json()
    assert d["active"] is False and d["jobs"] == []
    enqueue_session(repo, s.id)
    d = client.get(f"/api/sessions/{s.id}/jobs").json()
    assert d["active"] is True and len(d["jobs"]) == 6


def test_rename_speaker(client, populated, repo):
    s = populated()
    r = client.put(f"/api/sessions/{s.id}/speakers/SPEAKER_01", json={"name": "佐藤"})
    assert r.status_code == 200
    assert {sp["label"]: sp["name"] for sp in r.json()["speakers"]}["SPEAKER_01"] == "佐藤"
    assert [sp.display_name for sp in repo.list_speakers(s.id)] == ["田中", "佐藤"]
    # empty clears the name -> back to 「話者N」
    r = client.put(f"/api/sessions/{s.id}/speakers/SPEAKER_00", json={"name": ""})
    assert {sp["label"]: sp["name"] for sp in r.json()["speakers"]}["SPEAKER_00"] == "話者1"
    assert client.put(f"/api/sessions/{s.id}/speakers/NOPE", json={"name": "x"}).status_code == 404
    assert client.get(f"/sessions/{s.id}").text.count("佐藤") >= 1


def test_export_download(client, populated, monkeypatch):
    s = populated()
    monkeypatch.setattr("voicevault.export.markdown.render_session", lambda repo, sid: f"# {sid}\n本文")
    r = client.get(f"/api/sessions/{s.id}/export.md")
    assert r.status_code == 200
    assert r.headers["content-disposition"].startswith("attachment;")
    assert s.id + ".md" in r.headers["content-disposition"]
    assert r.headers["content-type"].startswith("text/markdown")
    assert r.content.decode() == f"# {s.id}\n本文"


def test_export_501(client, populated, monkeypatch):
    s = populated()

    monkeypatch.setattr("voicevault.export.markdown.render_session", _raise_ni)
    r = client.get(f"/api/sessions/{s.id}/export.md")
    assert r.status_code == 501 and "実装" in r.json()["detail"]


def test_cut(client, populated, repo, spawned, monkeypatch):
    s = populated()
    seen = {}

    def parse(spec, session):
        if spec == "bad":
            raise ValueError("形式が正しくありません")
        return {"00:01": 1000, "00:04": 4000}[spec]

    def cut_session(cfg, repo_, paths, sid, start_ms, end_ms, *, title=None):
        seen["args"] = (sid, start_ms, end_ms, title)
        new = repo_.create_session(
            started_at=s.started_at, input_type="cut", parent_session_id=sid, session_id="20260101-000000-aaaa"
        )
        return new.id

    monkeypatch.setattr("voicevault.ingest.cut.parse_time_spec", parse)
    monkeypatch.setattr("voicevault.ingest.cut.cut_session", cut_session)
    r = client.post(f"/api/sessions/{s.id}/cut", json={"from": "00:01", "to": "00:04", "title": "抜粋"})
    assert r.status_code == 200, r.text
    assert r.json()["session_id"] == "20260101-000000-aaaa"
    assert seen["args"] == (s.id, 1000, 4000, "抜粋")
    assert len(repo.list_jobs("20260101-000000-aaaa")) == 6  # queued for processing
    assert len(spawned) == 1
    # reversed range / bad spec / unknown field
    assert client.post(f"/api/sessions/{s.id}/cut", json={"from": "00:04", "to": "00:01"}).status_code == 400
    bad = client.post(f"/api/sessions/{s.id}/cut", json={"from": "bad", "to": "00:04"})
    assert bad.status_code == 400 and "形式" in bad.json()["detail"]
    assert (
        client.post(f"/api/sessions/{s.id}/cut", json={"from": "00:01", "to": "00:04", "path": "/x"}).status_code == 422
    )


def test_cut_501(client, populated, monkeypatch):
    s = populated()
    monkeypatch.setattr("voicevault.ingest.cut.parse_time_spec", _raise_ni)
    r = client.post(f"/api/sessions/{s.id}/cut", json={"from": "00:01", "to": "00:04"})
    assert r.status_code == 501


def test_delete_removes_files_and_rows(client, populated, repo, paths):
    s = populated()
    d = paths.session_dir(s.id)
    assert d.exists()
    r = client.delete(f"/api/sessions/{s.id}")
    assert r.status_code == 200 and r.json() == {"deleted": True, "files_removed": True}
    assert repo.get_session(s.id) is None
    assert not d.exists()
    assert client.delete(f"/api/sessions/{s.id}").status_code == 404


def test_delete_refused_while_running(client, populated, repo, paths):
    from voicevault.jobs.queue import enqueue_session, mark_running

    s = populated()
    enqueue_session(repo, s.id)
    mark_running(repo, repo.list_jobs(s.id)[0].id)
    r = client.delete(f"/api/sessions/{s.id}")
    assert r.status_code == 409
    assert repo.get_session(s.id) is not None and paths.session_dir(s.id).exists()
    assert repo.get_session(s.id).status is SessionStatus.preprocessing


def test_patch_locations_colab_accepted(client, populated, repo):
    s = populated()
    url = f"/api/sessions/{s.id}"
    loc = {"transcribe": "colab", "diarize": "colab", "summarize": "colab"}
    r = client.patch(url, json={"locations": loc})
    assert r.status_code == 200 and r.json()["session"]["locations"] == loc
    assert r.json()["session"]["location_choice"] == "colab"
    assert repo.get_session(s.id).locations == loc
    r = client.patch(url, json={"locations": {"summarize": "colab", "transcribe": "local", "diarize": "local"}})
    assert r.json()["session"]["location_choice"] == "colab-text"
    assert client.patch(url, json={"locations": {}}).json()["session"]["location_choice"] == "default"


def test_reprocess_with_location_sets_all_colab_steps(client, populated, repo, spawned):
    s = populated()
    r = client.post(f"/api/sessions/{s.id}/reprocess", json={"from_step": "transcribe", "location": "colab"})
    assert r.status_code == 200, r.text
    assert repo.get_session(s.id).locations == {"transcribe": "colab", "diarize": "colab", "summarize": "colab"}
    assert _states(repo, s.id)["transcribe"] == JobState.pending and len(spawned) == 1
    assert client.get(f"/api/sessions/{s.id}").json()["session"]["external_scope"] == "audio"


def test_diarize_with_location_sets_only_diarize(client, populated, repo, spawned):
    s = populated()
    repo.update_session(s.id, locations={"summarize": "local"})
    r = client.post(f"/api/sessions/{s.id}/diarize", json={"location": "colab"})
    assert r.status_code == 200, r.text
    assert repo.get_session(s.id).locations == {"summarize": "local", "diarize": "colab"}
    assert _states(repo, s.id)["diarize"] == JobState.pending and len(spawned) == 1


def test_summarize_with_location_sets_only_summarize(client, populated, repo, spawned):
    s = populated()
    r = client.post(f"/api/sessions/{s.id}/summarize", json={"template": "meeting", "location": "colab"})
    assert r.status_code == 200, r.text
    assert repo.get_session(s.id).locations == {"summarize": "colab"}
    assert repo.get_session(s.id).template == "meeting"
    assert client.get(f"/api/sessions/{s.id}").json()["session"]["external_scope"] == "text"
    assert client.post(f"/api/sessions/{s.id}/summarize", json={"location": "local"}).status_code == 200
    assert repo.get_session(s.id).locations == {"summarize": "local"}


def test_processing_location_validation_and_no_change_without_it(client, populated, repo, spawned):
    s = populated()
    repo.update_session(s.id, locations={"diarize": "colab"})
    for path, body in (
        ("reprocess", {"from_step": "transcribe", "location": "mars"}),
        ("diarize", {"location": "mars"}),
        ("summarize", {"location": "mars"}),
    ):
        assert client.post(f"/api/sessions/{s.id}/{path}", json=body).status_code == 422
    assert repo.get_session(s.id).locations == {"diarize": "colab"} and spawned == []
    # no location: locations untouched; no body for diarize still works
    assert client.post(f"/api/sessions/{s.id}/diarize").status_code == 200
    assert repo.get_session(s.id).locations == {"diarize": "colab"}


def test_processing_with_location_refused_while_running(client, populated, repo, spawned):
    from voicevault.jobs.queue import enqueue_session, mark_running

    s = populated()
    enqueue_session(repo, s.id)
    mark_running(repo, repo.list_jobs(s.id)[0].id)
    assert client.post(f"/api/sessions/{s.id}/diarize", json={"location": "colab"}).status_code == 409
    assert client.post(f"/api/sessions/{s.id}/summarize", json={"location": "colab"}).status_code == 409
    assert (
        client.post(
            f"/api/sessions/{s.id}/reprocess", json={"from_step": "preprocess", "location": "colab"}
        ).status_code
        == 409
    )
    assert repo.get_session(s.id).locations == {}
