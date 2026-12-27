"""A trimmed upload with a memo goes through the whole (fake) pipeline."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from voicevault.audio import probe
from voicevault.models import SessionStatus
from voicevault.web.app import create_app


def test_trimmed_upload_is_processed(cfg, repo, paths, speech_m4a, process_all):
    trims = json.dumps([{"index": 0, "start_ms": 3000, "end_ms": 15_000}])
    with TestClient(create_app(cfg), base_url="http://127.0.0.1:8765", headers={"X-VoiceVault": "1"}) as web:
        r = web.post(
            "/api/upload",
            files={"files": (speech_m4a.name, speech_m4a.read_bytes())},
            data={"trims": trims, "memo": "議題：予算"},
        )
        assert r.status_code == 200, r.text
        (sid,) = r.json()["sessions"]
        assert process_all().processed == [sid]
        d = web.get(f"/api/sessions/{sid}").json()
    session = repo.get_session(sid)
    assert session.status is SessionStatus.done and session.duration_ms == 12_000
    assert probe(paths.work_dir(sid) / "audio16k.wav").duration_ms == pytest.approx(12_000, abs=2)
    assert d["segments"] and all(0 <= s["start_ms"] < s["end_ms"] <= 12_000 for s in d["segments"])
    assert d["summary"] and d["session"]["memo"] == "議題：予算" and d["memo_stale"] is False
