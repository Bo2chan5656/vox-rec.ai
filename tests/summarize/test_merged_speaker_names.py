"""Merged speakers in stored summaries (design §21): names, the home list, export and a new summary."""

from __future__ import annotations

import pytest

from voicevault.export import markdown as E
from voicevault.models import Segment, Speaker
from voicevault.summarize import summarize as S
from voicevault.summarize.names import current_speaker_names, rename_pairs, summary_text
from voicevault.web.library import current_names_for, excerpts_for, summary_excerpt

A, B, C = "SPEAKER_00", "SPEAKER_01", "SPEAKER_02"
USED = {A: "話者1", B: "話者2", C: "話者3"}
MD = "- 見積（[00:00:00] 話者1）\n- 承認（[00:00:01] 話者2）\n- 確認（[00:00:02] 話者3）"


@pytest.fixture
def summarized(repo, session):
    """Session id with three speakers and a summary that calls them 話者1〜3."""

    def _make(used: dict | None = USED, **names: str) -> str:
        repo.upsert_speakers(session.id, [Speaker(x, names.get(x)) for x in (A, B, C)])
        repo.replace_segments(
            session.id, [Segment(i * 1000, i * 1000 + 900, f"発言{x}。", speaker=x) for i, x in enumerate((A, B, C))]
        )
        repo.add_summary(session.id, template="general", model="fake", markdown=MD, speaker_names=used)
        return session.id

    return _make


def shown(repo, sid):
    text = summary_text(repo, repo.latest_summary(sid))
    return [line.split("] ")[1].rstrip("）") for line in text.splitlines()]


@pytest.mark.parametrize("used", [USED, None], ids=["recorded", "legacy"])
def test_summary_follows_merge_and_unmerge(repo, summarized, used):
    sid = summarized(used, **{C: "田中"})
    assert shown(repo, sid) == ["話者1", "話者2", "田中"]
    repo.merge_speakers(sid, A, C)
    assert current_speaker_names(repo, sid) == {A: "田中", B: "話者1", C: "田中"}  # numbers: remaining speakers only
    assert shown(repo, sid) == ["田中", "話者1", "田中"]
    repo.rename_speaker(sid, C, "佐藤")
    assert shown(repo, sid) == ["佐藤", "話者1", "佐藤"]
    repo.unmerge_speaker(sid, A)
    assert shown(repo, sid) == ["話者1", "話者2", "佐藤"]


def test_chain_in_the_summary(repo, summarized):
    sid = summarized()
    repo.merge_speakers(sid, A, B)
    assert shown(repo, sid) == ["話者1", "話者1", "話者2"]
    repo.merge_speakers(sid, B, C)
    assert shown(repo, sid) == ["話者1"] * 3
    repo.unmerge_speaker(sid, B)
    assert shown(repo, sid) == ["話者2", "話者1", "話者2"]


def test_same_old_name_is_replaced_once_both_are_one_person():
    used = {A: "田中", B: "田中"}
    assert rename_pairs(used, {A: "佐藤", B: "佐藤"}) == {"田中": "佐藤"}
    assert rename_pairs(used, {A: "佐藤", B: "田中"}) == {}
    assert rename_pairs(used, {A: "佐藤"}) == {}


def test_summary_made_while_merged(repo, cfg, summarized, monkeypatch):
    sid = summarized(**{A: "田中"})
    repo.merge_speakers(sid, A, B)
    transcripts = []

    def fake_generate(client, cfg, tpl, transcript, values, *, progress=None, memo=None):
        transcripts.append(transcript)
        return "- 決定（[00:00:00] 田中）", type("R", (), {"chunks": 1, "calls": 1})()

    monkeypatch.setattr(S, "generate_summary", fake_generate)
    monkeypatch.setattr(S, "make_title", lambda *a, **k: "")
    summary = S.summarize_session(cfg, repo, sid, client=object())
    assert "田中" in transcripts[0] and "話者2" in transcripts[0] and "話者3" not in transcripts[0]
    assert summary.speaker_names == {A: "田中", B: "田中", C: "話者2"}
    repo.rename_speaker(sid, B, "佐藤")
    assert shown(repo, sid) == ["佐藤"]
    repo.rename_speaker(sid, B, "田中")
    repo.unmerge_speaker(sid, A)  # nobody knows whose 田中 it was: left alone, not turned into 話者2
    assert shown(repo, sid) == ["田中"]


def test_home_list_uses_the_same_names(repo, paths, make_session, summarized):
    sid = summarized(**{A: "田中"})
    other = make_session(repo, paths, seconds=1.0).id
    repo.merge_speakers(sid, A, B)
    repo.merge_speakers(sid, B, C)
    sids = [sid, other]
    for label in (A, B):
        assert current_names_for(repo, sids) == {s: current_speaker_names(repo, s) for s in sids}
        assert excerpts_for(repo, sids) == {sid: summary_excerpt(summary_text(repo, repo.latest_summary(sid)))}
        repo.unmerge_speaker(sid, label)
    assert current_names_for(repo, sids) == {s: current_speaker_names(repo, s) for s in sids}
    # a merge without effect: diarization switched off
    repo.merge_speakers(sid, A, B)
    repo.upsert_speakers(sid, [])
    repo.replace_segments(sid, [Segment(0, 900, "x")])
    assert current_names_for(repo, sids) == {sid: {}, other: {}} == {s: current_speaker_names(repo, s) for s in sids}


def test_export_after_a_merge(repo, summarized):
    sid = summarized(**{C: "田中"})
    repo.merge_speakers(sid, A, C)
    md = E.render_session(repo, sid)
    summary, transcript = md.split("## 要約")[1].split("## 文字起こし")
    assert summary.strip() == summary_text(repo, repo.latest_summary(sid))
    assert transcript.count("田中**") == 2 and transcript.count("話者1**") == 1 and "話者2" not in md
    assert 'speakers: ["話者1", "田中"]' in md
