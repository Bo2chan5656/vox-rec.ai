"""A summary made on Colab carries the recording's memo too (design §22)."""

from __future__ import annotations

import base64
import json
from pathlib import Path

from voicevault.colab import steps
from voicevault.speakers import assign
from voicevault.summarize.memo import memo_hash
from voicevault.summarize.summarize import MEMO_HEADER, MEMO_RULES

MEMO = "参加者：高橋\n用語：VoiceVault"


def test_colab_summary_gets_the_memo(preprocessed_session, colab_ctx, colab_vm, repo, monkeypatch):
    s = preprocessed_session(8.0)
    steps.transcribe(colab_ctx(s, colab_vm))
    steps.diarize(colab_ctx(s, colab_vm))
    assign.run(colab_ctx(s, colab_vm))
    repo.update_session(s.id, memo=MEMO)

    chat_bodies = []
    real_upload = colab_vm.upload

    def spy(local, remote_rel, *, session_id, kind):
        if kind == "llm_request":
            payload = json.loads(Path(local).read_text(encoding="utf-8"))
            if payload["path"] == "/api/chat":
                chat_bodies.append(json.loads(base64.b64decode(payload["body_b64"])))
        real_upload(local, remote_rel, session_id=session_id, kind=kind)

    monkeypatch.setattr(colab_vm, "upload", spy)
    steps.summarize(colab_ctx(s, colab_vm))

    summary = repo.latest_summary(s.id)
    assert summary.location == "colab" and summary.memo_hash == memo_hash(MEMO)
    request, title = (body["messages"] for body in chat_bodies)
    assert f"\n\n{MEMO_HEADER}\n{MEMO}\n" in request[1]["content"] and request[1]["content"].endswith(MEMO_RULES)
    assert "高橋" not in json.dumps(title, ensure_ascii=False)
