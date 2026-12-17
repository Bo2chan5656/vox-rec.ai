import sqlite3

import pytest

from voicevault.db import SCHEMA_VERSION, open_repo
from voicevault.ids import is_valid_id
from voicevault.models import InputType, Segment, SessionStatus, Speaker, Word


def _session(repo, started="2026-11-27T10:00:00+09:00", **kw):
    return repo.create_session(started_at=started, input_type=InputType.live_manual, **kw)


def test_pragmas_and_schema(repo):
    c = repo.conn
    assert c.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
    assert c.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    assert c.execute("PRAGMA foreign_keys").fetchone()[0] == 1
    assert c.execute("PRAGMA busy_timeout").fetchone()[0] == 5000
    tables = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {
        "sessions",
        "source_files",
        "segments",
        "speakers",
        "summaries",
        "jobs",
        "highlights",
        "audit_log",
    } <= tables


def test_reopen_is_idempotent(paths, repo):
    _session(repo)
    r2 = open_repo(paths)
    assert len(r2.list_sessions()) == 1
    r2.close()


def test_session_crud_and_json(repo):
    s = _session(repo, title="会議", gaps=[{"start_ms": 1000, "end_ms": 2000}], meta={"k": "値"})
    assert is_valid_id(s.id) and s.id.startswith("20261127-100000-")
    assert s.input_type is InputType.live_manual
    assert s.status is SessionStatus.imported
    assert s.template == "general"
    assert s.diarization_enabled is True and s.allow_external is False
    assert s.gaps == [{"start_ms": 1000, "end_ms": 2000}]
    assert s.meta == {"k": "値"} and s.locations == {}
    assert s.created_at == s.updated_at

    s2 = repo.update_session(
        s.id, locations={"diarize": "colab"}, allow_external=True, status=SessionStatus.done, duration_ms=5000
    )
    assert s2.locations == {"diarize": "colab"}
    assert s2.allow_external is True
    assert s2.status is SessionStatus.done
    assert repo.get_session(s.id).duration_ms == 5000
    raw = repo.conn.execute("SELECT locations, allow_external FROM sessions").fetchone()
    assert raw["locations"] == '{"diarize":"colab"}' and raw["allow_external"] == 1

    with pytest.raises(ValueError):
        repo.update_session(s.id, bogus=1)
    with pytest.raises(LookupError):
        repo.update_session("20990101-000000-0000", title="x")
    assert repo.get_session("nope") is None


def test_list_sessions_order_filter_paging(repo):
    a = _session(repo, "2026-11-01T10:00:00+09:00")
    b = _session(repo, "2026-11-03T10:00:00+09:00")
    c = _session(repo, "2026-11-02T10:00:00+09:00")
    repo.update_session(c.id, status=SessionStatus.done)
    assert [s.id for s in repo.list_sessions()] == [b.id, c.id, a.id]
    assert [s.id for s in repo.list_sessions(limit=1, offset=1)] == [c.id]
    assert [s.id for s in repo.list_sessions(status=SessionStatus.done)] == [c.id]


def test_source_files(repo):
    s = _session(repo)
    repo.add_source_file(s.id, seq=1, path="sessions/2026/11/x/source/b.wav", sha256="bb", offset_ms=60000)
    f0 = repo.add_source_file(s.id, seq=0, path="sessions/2026/11/x/source/a.wav", sha256="aa", sample_rate=48000)
    assert f0.id and f0.imported_at and f0.sample_rate == 48000
    assert [f.seq for f in repo.list_source_files(s.id)] == [0, 1]
    assert repo.find_source_by_sha256("bb").offset_ms == 60000
    assert repo.find_source_by_sha256("zz") is None


def test_segments_replace_and_words(repo):
    s = _session(repo)
    segs = [
        Segment(0, 1000, "こんにちは", 0.9, "SPEAKER_00", [Word(0, 500, "こん", 0.8), Word(500, 1000, "にちは")]),
        Segment(1200, 2000, "はい", speaker=None),
    ]
    repo.replace_segments(s.id, segs)
    got = repo.list_segments(s.id)
    assert [g.seq for g in got] == [0, 1]
    assert got[0].words == [Word(0, 500, "こん", 0.8), Word(500, 1000, "にちは", None)]
    assert got[0].session_id == s.id and got[0].id is not None
    assert got[1].speaker is None and got[1].words == []
    repo.replace_segments(s.id, [Segment(5, 6, "x")])
    assert [g.text for g in repo.list_segments(s.id)] == ["x"]


def test_speakers_upsert_keeps_names(repo):
    s = _session(repo)
    repo.upsert_speakers(s.id, [Speaker("SPEAKER_00", total_ms=100), Speaker("SPEAKER_01", total_ms=50)])
    repo.rename_speaker(s.id, "SPEAKER_00", "田中")
    repo.upsert_speakers(
        s.id, [Speaker("SPEAKER_00", display_name="別名", total_ms=300), Speaker("SPEAKER_02", "佐藤", 10)]
    )
    sp = {x.label: x for x in repo.list_speakers(s.id)}
    assert set(sp) == {"SPEAKER_00", "SPEAKER_02"}
    assert sp["SPEAKER_00"].display_name == "田中" and sp["SPEAKER_00"].total_ms == 300
    assert sp["SPEAKER_02"].display_name == "佐藤"
    repo.rename_speaker(s.id, "SPEAKER_00", "  ")
    assert repo.list_speakers(s.id)[0].display_name is None
    with pytest.raises(LookupError):
        repo.rename_speaker(s.id, "SPEAKER_09", "x")
    repo.upsert_speakers(s.id, [])
    assert repo.list_speakers(s.id) == []


def test_summary_versioning(repo):
    s = _session(repo)
    assert repo.latest_summary(s.id) is None
    v1 = repo.add_summary(s.id, template="general", model="m1", markdown="# a")
    v2 = repo.add_summary(s.id, template="meeting", model="m2", location="colab", markdown="# b")
    assert (v1.version, v2.version) == (1, 2)
    assert repo.latest_summary(s.id).markdown == "# b"
    assert [x.version for x in repo.list_summaries(s.id)] == [1, 2]
    assert repo.list_summaries(s.id)[1].location == "colab"


def test_cascade_delete(repo):
    parent = _session(repo)
    child = _session(repo, "2026-11-27T11:00:00+09:00", parent_session_id=parent.id)
    repo.add_source_file(parent.id, seq=0, path="p", sha256="h")
    repo.replace_segments(parent.id, [Segment(0, 1, "t")])
    repo.upsert_speakers(parent.id, [Speaker("SPEAKER_00")])
    repo.add_summary(parent.id, template="g", model="m", markdown="x")
    repo.delete_session(parent.id)
    for table in ("source_files", "segments", "speakers", "summaries"):
        assert repo.conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0
    assert repo.get_session(child.id).parent_session_id is None


def test_foreign_key_enforced(repo):
    with pytest.raises(sqlite3.IntegrityError):
        repo.add_source_file("missing", seq=0, path="p", sha256="h")


def test_transaction_rollback(repo):
    s = _session(repo)
    with pytest.raises(RuntimeError):
        with repo.transaction():
            repo.update_session(s.id, title="changed")
            raise RuntimeError
    assert repo.get_session(s.id).title is None


def test_make_session_fixture(repo, paths, make_session):
    s = make_session(repo, paths, seconds=3.0)
    files = repo.list_source_files(s.id)
    assert len(files) == 1 and files[0].duration_ms == 3000
    p = paths.abs(files[0].path)
    assert p.exists() and p.parent == paths.source_dir(s.id)
    assert s.duration_ms == 3000 and s.input_type is InputType.import_


def test_audit_log(repo):
    assert repo.list_audit() == []
    repo.add_audit(kind="audio_part", destination="colab:voicevault-0000abcd", session_id="s1", bytes=123, sha256="ab")
    repo.add_audit(kind="secret", destination="colab:voicevault-0000abcd", session_id="s1", bytes=40)
    repo.add_audit(kind="llm_request", destination="colab:voicevault-0000abcd", session_id="s2", detail="x")
    repo.add_audit(kind="worker", destination="colab:voicevault-0000abcd")
    rows = repo.list_audit()
    assert [r["kind"] for r in rows] == ["worker", "llm_request", "secret", "audio_part"]  # newest first
    first = rows[-1]
    assert first["destination"] == "colab:voicevault-0000abcd"
    assert first["session_id"] == "s1" and first["bytes"] == 123 and first["sha256"] == "ab"
    assert first["detail"] is None and first["at"] and isinstance(first["id"], int)
    assert rows[-2]["sha256"] is None
    assert [r["kind"] for r in repo.list_audit(session_id="s1")] == ["secret", "audio_part"]
    assert [r["kind"] for r in repo.list_audit(limit=2)] == ["worker", "llm_request"]
    assert repo.list_audit(session_id="nope") == []
