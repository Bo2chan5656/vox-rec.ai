"""Merged speakers (design §21): repository, the assign / diarize steps and the CLI list."""

from __future__ import annotations

import json
import sqlite3

import pytest
from typer.testing import CliRunner

from voicevault.cli import app
from voicevault.db import _SCHEMA_V1, _SCHEMA_V2, _SCHEMA_V3, _SCHEMA_V4, _SCHEMA_V5, SCHEMA_VERSION, Repository
from voicevault.models import Segment, Speaker
from voicevault.speakers import assign, diarize

A, B, C, D = "SPEAKER_00", "SPEAKER_01", "SPEAKER_02", "SPEAKER_03"


@pytest.fixture
def three(repo, paths, make_session):
    """Session id with speakers A, B, C (100 / 20 / 3 ms) and the segments A B C A."""

    def _make(a: str | None = None, b: str | None = None, c: str | None = None) -> str:
        sid = make_session(repo, paths, seconds=1.0).id
        repo.upsert_speakers(sid, [Speaker(A, a, 100), Speaker(B, b, 20), Speaker(C, c, 3)])
        labels = [A, B, C, A]
        repo.replace_segments(sid, [Segment(i * 10, i * 10 + 5, f"t{i}", speaker=x) for i, x in enumerate(labels)])
        return sid

    return _make


def speakers(repo, sid):
    return {s.label: (s.display_name, s.total_ms) for s in repo.list_speakers(sid)}


def labels(repo, sid):
    return [(s.speaker, s.merged_from) for s in repo.list_segments(sid)]


def snapshot(repo, sid):
    merges = [(m.label, m.into_label, m.display_name, m.name_moved, m.total_ms) for m in repo.list_speaker_merges(sid)]
    segs = [(s.start_ms, s.end_ms, s.text, s.speaker, s.merged_from) for s in repo.list_segments(sid)]
    return speakers(repo, sid), segs, merges


# --- merge ----------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("source", "target", "result", "moved"),
    [
        (None, None, None, False),
        ("田中", None, "田中", True),
        (None, "佐藤", "佐藤", False),
        ("田中", "佐藤", "佐藤", False),
    ],
)
def test_name_after_a_merge_and_back(repo, three, source, target, result, moved):
    sid = three(source, target)
    before = snapshot(repo, sid)
    kept = repo.merge_speakers(sid, A, B)
    assert (kept.label, kept.display_name, kept.total_ms) == (B, result, 120)
    assert speakers(repo, sid) == {B: (result, 120), C: (None, 3)}
    assert labels(repo, sid) == [(B, A), (B, None), (C, None), (B, A)]
    (m,) = repo.list_speaker_merges(sid)
    assert (m.session_id, m.label, m.into_label, m.display_name, m.name_moved, m.total_ms) == (
        sid, A, B, source, moved, 100,
    )  # fmt: skip
    assert m.created_at

    back = repo.unmerge_speaker(sid, A)
    assert (back.label, back.display_name, back.total_ms) == (A, source, 100)
    assert snapshot(repo, sid) == before


def test_chain_and_splitting_the_middle_one(repo, three):
    sid = three("田中", None, "佐藤")
    repo.merge_speakers(sid, A, B)
    repo.merge_speakers(sid, B, C)
    assert speakers(repo, sid) == {C: ("佐藤", 123)}
    assert labels(repo, sid) == [(C, A), (C, B), (C, None), (C, A)]
    assert [(m.label, m.into_label, m.total_ms) for m in repo.list_speaker_merges(sid)] == [(A, C, 100), (B, C, 20)]

    repo.unmerge_speaker(sid, B)  # A stays with C; the name B had taken over stays with A
    assert speakers(repo, sid) == {B: (None, 20), C: ("佐藤", 103)}
    assert labels(repo, sid) == [(C, A), (B, None), (C, None), (C, A)]
    repo.unmerge_speaker(sid, A)
    assert speakers(repo, sid) == {A: ("田中", 100), B: (None, 20), C: ("佐藤", 3)}
    assert labels(repo, sid) == [(A, None), (B, None), (C, None), (A, None)]


def test_a_name_passed_on_twice_goes_back_to_its_owner(repo, three):
    sid = three("田中")
    repo.merge_speakers(sid, A, B)
    repo.merge_speakers(sid, B, C)
    assert speakers(repo, sid) == {C: ("田中", 123)}
    assert [(m.label, m.display_name, m.name_moved) for m in repo.list_speaker_merges(sid)] == [
        (A, "田中", True),
        (B, None, False),
    ]
    repo.unmerge_speaker(sid, B)
    assert speakers(repo, sid) == {B: (None, 20), C: ("田中", 103)}  # 田中 (A) is still in C
    repo.unmerge_speaker(sid, A)
    assert speakers(repo, sid) == {A: ("田中", 100), B: (None, 20), C: (None, 3)}


def test_renamed_target_keeps_its_name_when_split(repo, three):
    sid = three("田中")
    repo.merge_speakers(sid, A, B)
    repo.rename_speaker(sid, B, "鈴木")
    repo.unmerge_speaker(sid, A)
    assert speakers(repo, sid) == {A: ("田中", 100), B: ("鈴木", 20), C: (None, 3)}


def test_renamed_target_owns_the_new_name_in_the_next_merge(repo, three):
    sid = three("田中")
    repo.merge_speakers(sid, A, B)
    repo.rename_speaker(sid, B, "鈴木")
    repo.merge_speakers(sid, B, C)
    repo.unmerge_speaker(sid, B)
    assert speakers(repo, sid) == {B: ("鈴木", 20), C: (None, 103)}


def test_two_sources_and_merging_again(repo, three):
    sid = three("田中", "佐藤")
    repo.merge_speakers(sid, A, C)
    repo.merge_speakers(sid, B, C)
    assert speakers(repo, sid) == {C: ("田中", 123)}
    repo.unmerge_speaker(sid, A)
    assert speakers(repo, sid) == {A: ("田中", 100), C: (None, 23)}
    repo.merge_speakers(sid, C, A)  # the other way round; B follows
    assert speakers(repo, sid) == {A: ("田中", 123)}
    assert [(m.label, m.into_label) for m in repo.list_speaker_merges(sid)] == [(B, A), (C, A)]


def test_errors_change_nothing(repo, three):
    sid = three("田中")
    repo.merge_speakers(sid, A, B)
    state = snapshot(repo, sid)
    with pytest.raises(ValueError, match="itself"):
        repo.merge_speakers(sid, B, B)
    for source, target in ((A, C), (C, A), ("x", B), (B, "x")):  # A is gone: another window merged it
        with pytest.raises(LookupError):
            repo.merge_speakers(sid, source, target)
    for label in (B, C, "x"):
        with pytest.raises(LookupError):
            repo.unmerge_speaker(sid, label)
    with pytest.raises(LookupError):
        repo.merge_speakers("20260101-000000-abcd", A, B)
    assert snapshot(repo, sid) == state


def test_merge_is_rolled_back_as_a_whole(repo, three, monkeypatch):
    sid = three("田中")
    state = snapshot(repo, sid)

    def boom(*args):
        raise RuntimeError("boom")

    monkeypatch.setattr(repo, "_absorb_speaker", boom)
    with pytest.raises(RuntimeError):
        repo.merge_speakers(sid, A, B)
    assert snapshot(repo, sid) == state


def test_segments_round_trip_and_session_delete(repo, three):
    sid = three()
    repo.merge_speakers(sid, A, B)
    before = labels(repo, sid)
    repo.replace_segments(sid, repo.list_segments(sid))
    assert labels(repo, sid) == before
    repo.delete_session(sid)
    assert repo.conn.execute("SELECT COUNT(*) FROM speaker_merges").fetchone()[0] == 0


def test_migration_from_v5_keeps_rows(tmp_path):
    db = tmp_path / "old.db"
    sid = "20261224-100000-abcd"
    conn = sqlite3.connect(db, isolation_level=None)
    schema = "\n".join([_SCHEMA_V1, _SCHEMA_V2, _SCHEMA_V3, _SCHEMA_V4, _SCHEMA_V5])
    conn.executescript(f"BEGIN;\n{schema}\nPRAGMA user_version = 5;\nCOMMIT;")
    conn.execute(
        """INSERT INTO sessions (id, started_at, input_type, template, status, diarization_enabled, created_at,
             updated_at) VALUES (?, '2026-12-24T10:00:00+09:00', 'import', 'general', 'done', 1, 'x', 'x')""",
        (sid,),
    )
    conn.executemany("INSERT INTO speakers VALUES (?,?,?,?)", [(sid, A, "田中", 5), (sid, B, None, 7)])
    conn.execute(
        "INSERT INTO segments (session_id, seq, start_ms, end_ms, text, speaker) VALUES (?,0,0,5,'x',?)", (sid, A)
    )
    conn.close()
    with Repository(db) as repo:
        assert repo.conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION >= 6
        assert repo.list_speaker_merges(sid) == [] and labels(repo, sid) == [(A, None)]
        repo.merge_speakers(sid, A, B)
        assert speakers(repo, sid) == {B: ("田中", 12)} and labels(repo, sid) == [(B, A)]


# --- steps ----------------------------------------------------------------------------------------


def _three_turns(paths, sid):
    """Relabel the fake diarization of the test audio: A, B, C, B."""
    path = paths.work_dir(sid) / "diarization.json"
    doc = json.loads(path.read_text())
    for turn, label in zip(doc["turns"], (A, B, C, B), strict=True):
        turn["speaker"] = label
    path.write_text(json.dumps(doc))


@pytest.mark.parametrize("pairs", [[(A, B)], [(B, A)], [(A, B), (B, C)], [(C, B), (B, A)], [(A, C), (B, C)]])
def test_assign_again_gives_the_same_result(transcribed, make_ctx, repo, paths, pairs):
    sid = transcribed().id
    diarize.run(make_ctx(sid))
    _three_turns(paths, sid)
    diar = (paths.work_dir(sid) / "diarization.json").read_bytes()
    assign.run(make_ctx(sid))
    assert [s.speaker for s in repo.list_segments(sid)] == [A, B, C, B]
    unmerged = snapshot(repo, sid)
    repo.rename_speaker(sid, B, "田中")
    for source, target in pairs:
        repo.merge_speakers(sid, source, target)
    merged = snapshot(repo, sid)

    assign.run(make_ctx(sid))
    assign.run(make_ctx(sid))
    assert snapshot(repo, sid) == merged
    assert (paths.work_dir(sid) / "diarization.json").read_bytes() == diar

    for source, _ in pairs:
        repo.unmerge_speaker(sid, source)
    names = {label: name for label, (name, _) in speakers(repo, sid).items()}
    assert names == {A: None, B: "田中", C: None}
    repo.rename_speaker(sid, B, None)
    assert snapshot(repo, sid) == unmerged


def test_reapply_keeps_a_name_given_later(transcribed, make_ctx, repo):
    sid = transcribed().id
    diarize.run(make_ctx(sid))
    assign.run(make_ctx(sid))
    repo.rename_speaker(sid, A, "田中")
    repo.merge_speakers(sid, A, B)
    repo.rename_speaker(sid, B, "鈴木")
    assign.run(make_ctx(sid))
    assert [s.display_name for s in repo.list_speakers(sid)] == ["鈴木"]
    assert repo.unmerge_speaker(sid, A).display_name == "田中"


def test_diarization_off_and_on_again(transcribed, make_ctx, repo):
    sid = transcribed().id
    diarize.run(make_ctx(sid))
    assign.run(make_ctx(sid))
    repo.merge_speakers(sid, A, B)
    repo.update_session(sid, diarization_enabled=False)
    assign.run(make_ctx(sid))
    assert repo.list_speakers(sid) == [] and len(repo.list_speaker_merges(sid)) == 1
    with pytest.raises(LookupError):
        repo.unmerge_speaker(sid, A)
    repo.update_session(sid, diarization_enabled=True)
    assign.run(make_ctx(sid))
    assert [s.label for s in repo.list_speakers(sid)] == [B]


def test_diarize_clears_the_merges(transcribed, make_ctx, repo):
    sid = transcribed().id
    diarize.run(make_ctx(sid))
    assign.run(make_ctx(sid))
    fresh = snapshot(repo, sid)
    repo.merge_speakers(sid, A, B)
    diarize.run(make_ctx(sid))
    assert repo.list_speaker_merges(sid) == [] and [s.label for s in repo.list_speakers(sid)] == [A, B]
    assert all(s.merged_from is None for s in repo.list_segments(sid))
    assign.run(make_ctx(sid))
    assert snapshot(repo, sid) == fresh


def test_diarize_clears_in_the_transaction_that_stores_the_speakers(transcribed, make_ctx, repo, monkeypatch):
    sid = transcribed().id
    diarize.run(make_ctx(sid))
    assign.run(make_ctx(sid))
    repo.merge_speakers(sid, A, B)
    merged = snapshot(repo, sid)

    def boom(*args):
        raise RuntimeError("boom")

    monkeypatch.setattr(repo, "upsert_speakers", boom)
    with pytest.raises(RuntimeError):
        diarize.run(make_ctx(sid))
    assert snapshot(repo, sid) == merged


# --- CLI ------------------------------------------------------------------------------------------


def test_cli_list_shows_the_remaining_speakers(cfg, repo, three):
    sid = three("田中")
    repo.merge_speakers(sid, A, B)
    out = CliRunner().invoke(app, ["speakers", "list", sid]).output
    assert A not in out
    rows = [line.split() for line in out.splitlines()[1:]]
    assert [r[:2] for r in rows] == [[B, "田中"], [C, "話者2"]]
