"""Fixtures for the summarize/export tests (no real LLM, no network)."""

from __future__ import annotations

import pytest

from voicevault.models import Segment, Speaker
from voicevault.summarize import llm


class ScriptedClient:
    """Records every request; answers with ``reply(messages, n)`` (default: a short Markdown note)."""

    def __init__(self, reply=None):
        self.calls: list[list[dict]] = []
        self.reply = reply

    def chat(self, messages, *, temperature=None, options=None):
        self.calls.append(messages)
        if self.reply is not None:
            return self.reply(messages, len(self.calls))
        return f"- メモ{len(self.calls)}（[00:00:01] 話者1）"

    @property
    def users(self) -> list[str]:
        return [next(m["content"] for m in reversed(c) if m["role"] == "user") for c in self.calls]


@pytest.fixture
def scripted(monkeypatch):
    """Install a ScriptedClient as the client returned by ``llm.make_client``."""

    def install(reply=None) -> ScriptedClient:
        client = ScriptedClient(reply)
        monkeypatch.setattr(llm, "make_client", lambda cfg, **kw: client)
        return client

    return install


@pytest.fixture
def add_transcript():
    """add_transcript(repo, sid, [(start_ms, end_ms, text, speaker_label_or_None), ...], names={label: name})"""

    def _add(repo, sid, rows, names=None):
        segs = [Segment(start_ms=a, end_ms=b, text=t, speaker=sp) for a, b, t, sp in rows]
        repo.replace_segments(sid, segs)
        labels = sorted({sp for *_x, sp in rows if sp})
        repo.upsert_speakers(sid, [Speaker(label=lab) for lab in labels])
        for lab, name in (names or {}).items():
            repo.rename_speaker(sid, lab, name)

    return _add


@pytest.fixture
def session(repo, paths, make_session):
    return make_session(repo, paths, seconds=120.0)
