"""Renamed speakers in stored summaries (design §18): replacement rules, storage, export and CLI."""

from __future__ import annotations

import sqlite3

from typer.testing import CliRunner

from voicevault.cli import app
from voicevault.db import _SCHEMA_V1, _SCHEMA_V2, _SCHEMA_V3, SCHEMA_VERSION, Repository
from voicevault.export import markdown as E
from voicevault.models import Summary
from voicevault.summarize import summarize as S
from voicevault.summarize.names import (
    apply_speaker_names,
    current_speaker_names,
    summary_text,
    used_names_for,
)

runner = CliRunner()

ROWS = [
    (0, 2000, "こんにちは。", "SPEAKER_00"),
    (2100, 4000, "予算の話です。", "SPEAKER_01"),
]


def _summary(markdown: str, names: dict | None, sid: str = "x") -> Summary:
    return Summary(
        id=1,
        session_id=sid,
        version=1,
        template="general",
        model="fake",
        location="local",
        markdown=markdown,
        created_at="",
        speaker_names=names,
    )


# --- apply_speaker_names ------------------------------------------------------------------------------


def test_default_to_custom():
    out = apply_speaker_names("- 見積（[00:00:01] 話者1）\n話者1: はい", {"A": "話者1"}, {"A": "田中"})
    assert out == "- 見積（[00:00:01] 田中）\n田中: はい"


def test_speaker1_does_not_match_inside_speaker10():
    used = {f"L{i:02d}": f"話者{i + 1}" for i in range(10)}
    current = dict(used, L00="田中")
    assert apply_speaker_names("話者1と話者10と話者1。", used, current) == "田中と話者10と田中。"
    assert apply_speaker_names("話者1０、話者1さん", used, current) == "話者1０、田中さん"  # full-width digit
    # and 話者10 renamed: 話者1 is untouched
    current = dict(used, L09="佐藤")
    assert apply_speaker_names("話者1と話者10", used, current) == "話者1と佐藤"


def test_simultaneous_swap():
    used = {"A": "話者1", "B": "話者2"}
    current = {"A": "話者2", "B": "話者1"}
    assert apply_speaker_names("話者1→話者2", used, current) == "話者2→話者1"


def test_chain_does_not_cascade():
    used = {"A": "話者1", "B": "話者2"}
    current = {"A": "話者2", "B": "田中"}
    assert apply_speaker_names("話者1、話者2", used, current) == "話者2、田中"


def test_ambiguous_old_name_is_skipped():
    used = {"A": "田中", "B": "田中", "C": "話者3"}
    current = {"A": "田中一郎", "B": "田中次郎", "C": "佐藤"}
    assert apply_speaker_names("田中と話者3", used, current) == "田中と佐藤"


def test_ascii_boundary():
    used = {"A": "Ken", "B": "話者2"}
    current = {"A": "Taro", "B": "話者2"}
    assert apply_speaker_names("Ken, Kenji, McKen, Ken_x, (Ken)", used, current) == "Taro, Kenji, McKen, Ken_x, (Taro)"
    # an ASCII name next to Japanese text is still replaced
    assert apply_speaker_names("Kenさんが説明", used, current) == "Taroさんが説明"


def test_digit_start_boundary():
    used = {"A": "1号"}
    current = {"A": "田中"}
    assert apply_speaker_names("1号と21号", used, current) == "田中と21号"


def test_unchanged_when_names_equal_or_missing():
    text = "話者1と田中"
    assert apply_speaker_names(text, {"A": "話者1"}, {"A": "話者1"}) == text
    assert apply_speaker_names(text, {"A": "話者1"}, {"B": "佐藤"}) == text  # label gone
    assert apply_speaker_names(text, {"A": ""}, {"A": "佐藤"}) == text
    assert apply_speaker_names("", {"A": "話者1"}, {"A": "佐藤"}) == ""


def test_longest_old_name_first():
    used = {"A": "田中", "B": "田中先生"}
    current = {"A": "山田", "B": "鈴木"}
    assert apply_speaker_names("田中先生と田中", used, current) == "鈴木と山田"


# --- used_names_for / current names / summary_text ---------------------------------------------------


def test_legacy_inference_without_recorded_names():
    sm = _summary("話者1と話者2", None)
    assert used_names_for(sm, ["SPEAKER_01", "SPEAKER_00"]) == {"SPEAKER_00": "話者1", "SPEAKER_01": "話者2"}
    assert used_names_for(_summary("", {"SPEAKER_00": "田中"}), ["SPEAKER_00"]) == {"SPEAKER_00": "田中"}


def test_legacy_summary_shows_current_names(repo, session, add_transcript):
    add_transcript(repo, session.id, ROWS)
    sm = repo.add_summary(session.id, template="general", model="fake", markdown="話者1と話者2")
    assert sm.speaker_names is None
    repo.rename_speaker(session.id, "SPEAKER_01", "佐藤")
    assert summary_text(repo, sm) == "話者1と佐藤"


def test_recorded_names_respected_after_two_renames(repo, cfg, session, add_transcript):
    add_transcript(repo, session.id, ROWS)
    sm = S.summarize_session(cfg, repo, session.id)
    assert sm.speaker_names == {"SPEAKER_00": "話者1", "SPEAKER_01": "話者2"}
    assert "話者1" in sm.markdown
    repo.rename_speaker(session.id, "SPEAKER_00", "田中")
    assert "田中" in summary_text(repo, sm) and "話者1" not in summary_text(repo, sm)
    repo.rename_speaker(session.id, "SPEAKER_00", "山田")
    latest = repo.latest_summary(session.id)
    shown = summary_text(repo, latest)
    assert "山田" in shown and "田中" not in shown and "話者1" not in shown
    assert latest.markdown == sm.markdown  # stored text is unchanged
    repo.rename_speaker(session.id, "SPEAKER_00", None)  # cleared again -> back to 話者1
    assert summary_text(repo, latest) == sm.markdown


def test_current_speaker_names_match_the_summarizer(repo, session, add_transcript):
    add_transcript(repo, session.id, ROWS + [(5000, 6000, "どうも", "SPEAKER_02")], {"SPEAKER_01": "佐藤"})
    want = S.speaker_names(repo.list_segments(session.id), repo.list_speakers(session.id))
    assert want == {"SPEAKER_00": "話者1", "SPEAKER_01": "佐藤", "SPEAKER_02": "話者3"}
    assert current_speaker_names(repo, session.id) == want


def test_summarize_session_stores_speaker_names(repo, cfg, session, add_transcript):
    add_transcript(repo, session.id, ROWS, {"SPEAKER_00": "田中"})
    sm = S.summarize_session(cfg, repo, session.id)
    assert sm.speaker_names == {"SPEAKER_00": "田中", "SPEAKER_01": "話者2"}
    assert repo.latest_summary(session.id).speaker_names == sm.speaker_names


def test_empty_transcript_placeholder_stores_speaker_names(repo, cfg, session):
    sm = S.summarize_session(cfg, repo, session.id)
    assert sm.markdown == S.EMPTY_SUMMARY and sm.speaker_names == {}


# --- migration --------------------------------------------------------------------------------------


def test_migration_from_previous_version(tmp_path):
    db = tmp_path / "old.db"
    conn = sqlite3.connect(db, isolation_level=None)
    conn.executescript(f"BEGIN;\n{_SCHEMA_V1}\n{_SCHEMA_V2}\n{_SCHEMA_V3}\nPRAGMA user_version = 3;\nCOMMIT;")
    conn.execute(
        """INSERT INTO sessions (id, started_at, input_type, template, status, diarization_enabled, created_at,
             updated_at) VALUES ('20261205-100000-abcd', '2026-12-05T10:00:00+09:00', 'import', 'general',
             'done', 1, 'x', 'x')"""
    )
    conn.execute(
        """INSERT INTO summaries (session_id, version, template, model, location, markdown, created_at)
           VALUES ('20261205-100000-abcd', 1, 'general', 'fake', 'local', '話者1', 'x')"""
    )
    conn.close()
    with Repository(db) as repo:
        assert repo.conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION >= 4
        old = repo.latest_summary("20261205-100000-abcd")
        assert old.markdown == "話者1" and old.speaker_names is None
        new = repo.add_summary(
            "20261205-100000-abcd", template="general", model="fake", markdown="x", speaker_names={"A": "田中"}
        )
        assert new.version == 2 and new.speaker_names == {"A": "田中"}
        assert repo.list_summaries("20261205-100000-abcd")[1].speaker_names == {"A": "田中"}


def test_fresh_db_has_the_column(repo):
    cols = {r[1] for r in repo.conn.execute("PRAGMA table_info(summaries)")}
    assert "speaker_names" in cols


# --- export / CLI -----------------------------------------------------------------------------------


def test_export_uses_current_names(repo, cfg, session, add_transcript):
    add_transcript(repo, session.id, ROWS)
    repo.add_summary(
        session.id,
        template="general",
        model="fake",
        markdown="- 予算（[00:00:02] 話者2）",
        speaker_names={"SPEAKER_00": "話者1", "SPEAKER_01": "話者2"},
    )
    repo.rename_speaker(session.id, "SPEAKER_01", "佐藤")
    md = E.render_session(repo, session.id)
    summary_part = md.split("## 要約")[1].split("## 文字起こし")[0]
    assert "- 予算（[00:00:02] 佐藤）" in summary_part and "話者2" not in summary_part


def test_cli_summarize_prints_current_names(cfg, repo, session, add_transcript, monkeypatch):
    add_transcript(repo, session.id, ROWS, {"SPEAKER_01": "佐藤"})

    def fake_summarize(cfg, repo, sid, **kw):  # a summary made before the rename
        return repo.add_summary(
            sid,
            template="general",
            model="fake",
            markdown="- 予算（話者2）",
            speaker_names={"SPEAKER_00": "話者1", "SPEAKER_01": "話者2"},
        )

    monkeypatch.setattr(S, "summarize_session", fake_summarize)
    res = runner.invoke(app, ["summarize", session.id])
    assert res.exit_code == 0, res.output
    assert "- 予算（佐藤）" in res.output and "話者2" not in res.output
