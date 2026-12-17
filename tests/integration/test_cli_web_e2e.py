"""End-to-end through the user interfaces: the CLI (CliRunner) and the web app (TestClient)."""

from __future__ import annotations

import re

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from voicevault.cli import app as cli_app
from voicevault.export.markdown import render_session
from voicevault.web.app import create_app

runner = CliRunner()
SID = re.compile(r"\d{8}-\d{6}-[0-9a-f]{4}")


def invoke(*args: str):
    res = runner.invoke(cli_app, list(args))
    assert res.exit_code == 0, (args, res.output)
    return res


# --------------------------------------------------------------------------- (g) CLI


def test_cli_import_process_show_export_speakers(cfg, repo, speech_wav, monkeypatch):
    spawned = []
    monkeypatch.setattr("voicevault.jobs.spawn.spawn_background_runner", lambda *a, **k: spawned.append(a))

    out = invoke("import", str(speech_wav)).output
    (sid,) = SID.findall(out)
    assert "取り込みました" in out and len(spawned) == 1  # import hands the work to a background runner

    out = invoke("process", sid, "--wait").output
    assert f"{sid}: 完了" in out
    assert len(spawned) == 1  # --wait runs in this process

    out = invoke("session", "show", sid[:15]).output  # an unambiguous prefix is accepted
    assert f"セッション {sid}" in out and "最新 v1" in out
    assert "SPEAKER_00" in out and "話者1" in out

    out = invoke("export", sid, "-o", "-").output
    assert out == render_session(repo, sid)
    assert "## 文字起こし" in out and re.search(r"\*\*\[00:00:\d\d\] 話者1\*\*", out)

    out = invoke("speakers", "list", sid).output
    assert "SPEAKER_00" in out and "SPEAKER_01" in out and "話者2" in out

    out = invoke("speakers", "rename", sid, "speaker_00", "佐藤").output
    assert "佐藤" in out and len(spawned) == 2  # export is re-queued for the background runner
    invoke("run-once", "--no-ingest", "--force")
    assert "佐藤" in invoke("export", sid, "-o", "-").output

    out = invoke("session", "list").output
    assert sid in out and "完了" in out
    out = invoke("jobs", sid).output
    assert "export" in out and "完了" in out


def test_cli_process_waits_for_a_running_runner(cfg, repo, paths, speech_wav, monkeypatch):
    """`process --wait` while another runner holds runner.lock waits instead of failing."""
    from voicevault.jobs import runner as jobs_runner

    monkeypatch.setattr("voicevault.cli.ops.WAIT_POLL_SECONDS", 0.0)
    out = invoke("import", "--no-process", str(speech_wav)).output
    (sid,) = SID.findall(out)
    real = jobs_runner.run_pending
    calls = []

    def busy_then_real(cfg_, **kw):
        calls.append(kw)
        if len(calls) < 3:
            return jobs_runner.RunReport(skipped_reason="already_running")
        return real(cfg_, **kw)

    monkeypatch.setattr(jobs_runner, "run_pending", busy_then_real)
    out = invoke("process", sid, "--wait").output
    assert "終わるのを待ちます" in out and f"{sid}: 完了" in out and len(calls) == 3


# --------------------------------------------------------------------------- (h) web


@pytest.fixture
def web(cfg):
    with TestClient(create_app(cfg), base_url="http://127.0.0.1:8765", headers={"X-VoiceVault": "1"}) as c:
        yield c


def test_web_renders_processed_session(cfg, repo, paths, processed, web):
    sid = processed
    session = repo.get_session(sid)
    summary = repo.latest_summary(sid)
    segments = repo.list_segments(sid)

    r = web.get("/")
    assert r.status_code == 200 and sid in r.text and session.title in r.text

    r = web.get(f"/sessions/{sid}")
    assert r.status_code == 200
    page = r.text
    assert "要点" in page  # summary markdown rendered (### 要点 -> <h3>)
    assert segments[0].text in page and segments[-1].text in page
    assert "話者1" in page and "話者2" in page

    d = web.get(f"/api/sessions/{sid}").json()
    assert d["session"]["id"] == sid and d["session"]["status"] == "done"
    assert d["summary"]["version"] == summary.version and d["summary"]["markdown"] == summary.markdown
    assert [(s["start_ms"], s["end_ms"], s["text"], s["speaker"]) for s in d["segments"]] == [
        (s.start_ms, s.end_ms, s.text, s.speaker) for s in segments
    ]
    assert {s["label"] for s in d["speakers"]} == {s.label for s in repo.list_speakers(sid)}
    assert {j["step"]: j["state"] for j in d["jobs"]} == {j.step.value: j.state.value for j in repo.list_jobs(sid)}
    assert web.get(f"/api/sessions/{sid}/jobs").json()["status"] == "done"

    r = web.get(f"/api/sessions/{sid}/audio")
    assert r.status_code == 200 and r.content == (paths.work_dir(sid) / "audio16k.wav").read_bytes()
    assert r.headers["content-type"].startswith("audio/")
    r = web.get(f"/api/sessions/{sid}/audio", headers={"Range": "bytes=0-99"})
    assert r.status_code == 206 and len(r.content) == 100

    r = web.get(f"/api/sessions/{sid}/export.md")
    assert r.status_code == 200 and r.text == render_session(repo, sid)


def test_web_rename_and_reprocess_round_trip(cfg, repo, paths, processed, web, monkeypatch, process_all):
    sid = processed
    spawned = []
    monkeypatch.setattr("voicevault.web.api.spawn_background_runner", lambda *a, **k: spawned.append(a))

    r = web.put(f"/api/sessions/{sid}/speakers/SPEAKER_01", json={"name": "鈴木"})
    assert r.status_code == 200 and len(spawned) == 1
    process_all()  # the export step the rename queued
    assert "鈴木" in (paths.session_dir(sid) / "export.md").read_text(encoding="utf-8")

    r = web.post(f"/api/sessions/{sid}/summarize", json={"template": "meeting"})
    assert r.status_code == 200 and len(spawned) == 2
    process_all()
    d = web.get(f"/api/sessions/{sid}").json()
    assert d["summary"]["version"] == 2 and d["summary"]["template"] == "meeting"
    assert sorted(s["version"] for s in d["summaries"]) == [1, 2]
    assert "鈴木" in web.get(f"/sessions/{sid}").text


def test_web_upload_then_process(cfg, repo, paths, speech_wav, web, monkeypatch, process_all):
    spawned = []
    monkeypatch.setattr("voicevault.web.api.spawn_background_runner", lambda *a, **k: spawned.append(a))
    r = web.post("/api/upload", files=[("files", ("会議.wav", speech_wav.read_bytes(), "audio/wav"))])
    assert r.status_code == 200, r.text
    (sid,) = r.json()["sessions"]
    assert len(spawned) == 1
    process_all()
    assert web.get(f"/api/sessions/{sid}/jobs").json()["status"] == "done"
    assert repo.get_session(sid).meta["original_name"].endswith("会議.wav")
