"""``voicevault session memo`` and the memo in ``session show`` (design §22)."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from voicevault.cli import app
from voicevault.summarize.memo import MAX_MEMO_CHARS, memo_hash

cli = CliRunner()


def run(*args):
    return cli.invoke(app, ["session", *args])


def add_summary(repo, sid, memo=None):
    repo.add_summary(sid, template="general", model="m", markdown="x", memo_hash=memo_hash(memo))


def test_show_set_and_clear(cfg, repo, session):
    res = run("memo", session.id)
    assert res.exit_code == 0 and res.output == "メモはありません。\n"

    res = run("memo", session.id, "--text", "  議題：予算\r\n参加者：高橋  ")
    assert res.exit_code == 0, res.output
    assert repo.get_session(session.id).memo == "議題：予算\n参加者：高橋"
    assert "メモを保存しました（12 文字）。" in res.output and "summarize" not in res.output  # no summary yet

    assert run("memo", session.id).output == "議題：予算\n参加者：高橋\n"

    res = run("memo", session.id, "--clear")
    assert res.exit_code == 0 and "メモを消しました。" in res.output
    assert repo.get_session(session.id).memo is None


def test_file_and_id_prefix(cfg, repo, session, tmp_path):
    path = tmp_path / "memo.txt"
    path.write_bytes("用語：波形\r\n".encode("cp932"))
    res = run("memo", session.id[:-2], "--file", str(path))
    assert res.exit_code == 0, res.output
    assert repo.get_session(session.id).memo == "用語：波形"


def test_hint_when_the_summary_used_another_memo(cfg, repo, session):
    add_summary(repo, session.id)
    hint = f"voicevault summarize {session.id}"
    assert hint in run("memo", session.id, "--text", "議題").output
    add_summary(repo, session.id, "議題")
    assert hint not in run("memo", session.id, "--text", "議題").output
    assert hint in run("memo", session.id, "--clear").output
    add_summary(repo, session.id)
    assert hint not in run("memo", session.id, "--clear").output


@pytest.mark.parametrize("options", [["--text", "a", "--clear"], ["--text", "a", "--file", "x.txt"]])
def test_only_one_option(cfg, repo, session, options):
    res = run("memo", session.id, *options)
    assert res.exit_code == 2 and "どれか1つだけ" in res.output
    assert repo.get_session(session.id).memo is None


def test_bad_input_keeps_the_memo(cfg, repo, session, tmp_path):
    repo.update_session(session.id, memo="残る")
    binary = tmp_path / "a.pdf"
    binary.write_bytes(b"\x00\x01\x02")
    blank = tmp_path / "blank.txt"
    blank.write_text(" \n", encoding="utf-8")
    for options, message in [
        (["--text", "あ" * (MAX_MEMO_CHARS + 1)], "文字以内にしてください"),
        (["--text", "   "], "--clear"),
        (["--file", str(blank)], "--clear"),
        (["--file", str(binary)], "テキストとして読み込めません"),
        (["--file", str(tmp_path / "none.txt")], "読み込めません"),
    ]:
        res = run("memo", session.id, *options)
        assert res.exit_code == 1 and message in res.output, options
    assert repo.get_session(session.id).memo == "残る"
    res = run("memo", "20990101-000000-abcd")
    assert res.exit_code == 1 and "セッションが見つかりません" in res.output


def test_session_show(cfg, repo, session):
    assert "\nメモ:\n  なし\n" in run("show", session.id).output

    repo.update_session(session.id, memo="一行目\n二行目")
    out = run("show", session.id).output
    assert "メモ（7 文字）:\n  一行目\n  二行目\n\n要約:" in out

    repo.update_session(session.id, memo="一行目\n\n二行目\n三行目\n四行目\n" + "長" * 300)
    out = run("show", session.id).output
    assert "  一行目\n  二行目\n  三行目\n" in out and "四行目" not in out
    assert f"voicevault session memo {session.id}" in out
