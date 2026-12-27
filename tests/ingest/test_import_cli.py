"""``voicevault import`` with --from / --to and --memo / --memo-file (design §22, §23)."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from voicevault.cli import app


@pytest.fixture
def run(cfg):
    def _run(*args):
        return CliRunner().invoke(app, ["import", "--no-process", *map(str, args)])

    return _run


@pytest.fixture
def wav(tmp_path, make_wav):
    return make_wav(tmp_path / "a.wav", 6.0)


@pytest.mark.parametrize(
    "args,duration",
    [
        (["--from", "0:02", "--to", "0:05"], 3000),
        (["--from", "2.5"], 3500),
        (["--to", "0:04"], 4000),
        (["--from", "0:01", "--to", "1:00:00"], 5000),  # the end is limited to the file
        (["--from", "0", "--to", "0:06"], 6000),
    ],
)
def test_range(run, repo, wav, args, duration):
    res = run(wav, *args)
    assert res.exit_code == 0, res.output
    (s,) = repo.list_sessions()
    assert s.duration_ms == duration and wav.exists()
    assert ("trims" in s.meta) == (duration != 6000)


@pytest.mark.parametrize(
    "args,message",
    [
        (["--from", "abc"], "--from: 時間の形式が正しくありません: abc"),
        (["--to", "@14:05"], "--to: 時間の形式が正しくありません"),
        (["--to", "0:75"], "--to: 時間の形式が正しくありません"),
        (["--from", "0:05", "--to", "0:02"], "終了位置は開始位置より後"),
        (["--from", "0:02", "--move"], "--move は同時に使えません"),
        (["--memo", "x", "--memo-file", "y.txt"], "同時に使えません"),
        (["--memo-file", "/nonexistent/y.txt"], "読み込めません"),
        (["--memo", "あ" * 20_001], "文字以内"),
    ],
)
def test_usage_errors(run, repo, wav, args, message):
    res = run(wav, *args)
    assert res.exit_code == 2 and message in res.output
    assert repo.list_sessions() == [] and wav.exists()


def test_range_needs_a_single_file(run, repo, wav, tmp_path, make_wav):
    res = run(wav, make_wav(tmp_path / "b.wav", 2.0), "--from", "0:01")
    assert res.exit_code == 2 and "ファイルが1つのときだけ" in res.output
    assert repo.list_sessions() == []


def test_range_outside_the_file(run, repo, wav):
    res = run(wav, "--from", "1:00")
    assert res.exit_code == 1 and "a.wav: トリミングの開始位置" in res.output
    assert repo.list_sessions() == []


def test_memo(run, repo, wav, tmp_path, make_wav):
    assert run(wav, "--memo", " 議題：予算 ").exit_code == 0
    assert repo.list_sessions()[0].memo == "議題：予算"
    memo = tmp_path / "m.txt"
    memo.write_bytes("参加者：田中\r\n".encode("cp932"))
    assert run(wav, "--from", "0:01", "--memo-file", memo).exit_code == 0
    assert {s.memo for s in repo.list_sessions()} == {"議題：予算", "参加者：田中"}
