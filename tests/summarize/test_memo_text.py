"""The memo text itself: normalisation, hash, files, storage and the v7 migration (design §22)."""

from __future__ import annotations

import sqlite3

import pytest

from voicevault import db as D
from voicevault.config import load_config
from voicevault.summarize.memo import MAX_MEMO_CHARS, memo_hash, normalize_memo, read_memo_file


def test_normalize_memo():
    assert normalize_memo("  議題\r\n- A\r- B\x00 \n") == "議題\n- A\n- B"
    assert normalize_memo(None) is None and normalize_memo(" \n　") is None
    assert normalize_memo("あ" * MAX_MEMO_CHARS) == "あ" * MAX_MEMO_CHARS
    with pytest.raises(ValueError, match="20,000 文字以内.*20,001 文字"):
        normalize_memo("あ" * (MAX_MEMO_CHARS + 1))


def test_memo_hash():
    assert memo_hash(None) is None and memo_hash("") is None and memo_hash(" \n") is None
    assert memo_hash("a") == memo_hash("a") != memo_hash("b")


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp932", "utf-16"])
def test_read_memo_file(tmp_path, encoding):
    p = tmp_path / "memo.txt"
    p.write_bytes("参加者：髙橋・渡辺\n".replace("髙", "高").encode(encoding))
    assert read_memo_file(p) == "参加者：高橋・渡辺\n"


def test_read_memo_file_rejects_what_is_not_text(tmp_path):
    p = tmp_path / "x.pdf"
    p.write_bytes(b"%PDF-1.7\n\x00\x01\x02\xff")
    with pytest.raises(ValueError, match="x.pdf: テキストとして読み込めません"):
        read_memo_file(p)
    with pytest.raises(ValueError, match="none.txt: 読み込めません"):
        read_memo_file(tmp_path / "none.txt")
    p.write_bytes(b"a" * 1_000_001)
    with pytest.raises(ValueError, match="大きすぎます"):
        read_memo_file(p)


def test_memo_is_stored_with_the_session_and_summary(repo, paths, make_session):
    s = make_session(repo, paths, seconds=1.0)
    assert s.memo is None
    assert repo.update_session(s.id, memo="議題").memo == "議題"
    assert repo.get_session(s.id).memo == "議題"
    assert repo.add_summary(s.id, template="general", model="m", markdown="x").memo_hash is None
    repo.add_summary(s.id, template="general", model="m", markdown="y", memo_hash=memo_hash("議題"))
    assert repo.latest_summary(s.id).memo_hash == memo_hash("議題")
    assert repo.update_session(s.id, memo=None).memo is None


def test_migration_from_v6(tmp_path):
    path = tmp_path / "old.db"
    conn = sqlite3.connect(path, isolation_level=None)
    conn.executescript("BEGIN;\n" + "\n".join(D.MIGRATIONS[:6]) + "\nPRAGMA user_version = 6;\nCOMMIT;")
    conn.execute(
        """INSERT INTO sessions (id, started_at, input_type, template, status, diarization_enabled, created_at,
             updated_at) VALUES ('20261205-100000-abcd', '2026-12-05T10:00:00+09:00', 'import', 'general',
             'done', 1, 'x', 'x')"""
    )
    conn.execute(
        """INSERT INTO summaries (session_id, version, template, model, location, markdown, created_at)
           VALUES ('20261205-100000-abcd', 1, 'general', 'fake', 'local', '要約', 'x')"""
    )
    conn.close()
    with D.Repository(path) as repo:
        assert repo.conn.execute("PRAGMA user_version").fetchone()[0] == D.SCHEMA_VERSION >= 7
        assert repo.get_session("20261205-100000-abcd").memo is None
        assert repo.latest_summary("20261205-100000-abcd").memo_hash is None


def test_config_defaults(cfg):
    c = load_config()
    assert (c.summary.memo_max_chars, c.qa.memo_max_chars) == (4000, 3000)
