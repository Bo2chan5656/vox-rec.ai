"""CLI: diarize / speakers list / speakers rename (runner and spawn monkeypatched)."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

from voicevault.cli import app
from voicevault.jobs import runner as runner_mod
from voicevault.jobs import spawn as spawn_mod
from voicevault.jobs.runner import RunReport
from voicevault.models import JobState, Speaker, Step
from voicevault.speakers import assign, diarize

cli = CliRunner()
A, B = "SPEAKER_00", "SPEAKER_01"


@pytest.fixture
def spawned(monkeypatch):
    calls: list = []
    monkeypatch.setattr(spawn_mod, "spawn_background_runner", lambda *a, **k: calls.append(1))
    return calls


@pytest.fixture
def fake_runner(monkeypatch, repo, make_ctx):
    """run_pending stand-in: runs the pending diarize/assign steps synchronously, marks jobs done."""
    seen: dict = {}

    def run_pending(cfg, *, session_id=None, ignore_conditions=False):
        seen.update(session_id=session_id, ignore_conditions=ignore_conditions)
        seen["states"] = {j.step: j.state for j in repo.list_jobs(session_id)}
        seen["session"] = repo.get_session(session_id)
        for step, fn in ((Step.diarize, diarize.run), (Step.assign, assign.run)):
            fn(make_ctx(session_id))
            repo.conn.execute(
                "UPDATE jobs SET state = 'done' WHERE session_id = ? AND step = ?", (session_id, step.value)
            )
        return RunReport(processed=[session_id])

    monkeypatch.setattr(runner_mod, "run_pending", run_pending)
    return seen


def test_diarize_runs_in_foreground(transcribed, fake_runner, repo):
    s = transcribed(diarization_enabled=False)
    res = cli.invoke(app, ["diarize", s.id, "--num-speakers", "2"])
    assert res.exit_code == 0, res.output
    assert fake_runner["session_id"] == s.id and fake_runner["ignore_conditions"] is True
    states = fake_runner["states"]
    assert states[Step.preprocess] == JobState.done and states[Step.transcribe] == JobState.done
    for step in (Step.diarize, Step.assign, Step.summarize, Step.export):
        assert states[step] == JobState.pending
    sess = fake_runner["session"]
    assert sess.diarization_enabled and sess.num_speakers == 2
    assert "話者分離が完了しました" in res.output
    assert "SPEAKER_00" in res.output and "話者1" in res.output and "話者2" in res.output
    assert {x.speaker for x in repo.list_segments(s.id)} == {A, B}


def test_diarize_min_max_clear_fixed_count(transcribed, fake_runner, repo):
    s = transcribed()
    repo.update_session(s.id, num_speakers=3)
    res = cli.invoke(app, ["diarize", s.id, "--min-speakers", "2", "--max-speakers", "4"])
    assert res.exit_code == 0, res.output
    sess = fake_runner["session"]
    assert (sess.num_speakers, sess.min_speakers, sess.max_speakers) == (None, 2, 4)


def test_diarize_without_options_keeps_session_counts(transcribed, fake_runner, repo):
    s = transcribed()
    repo.update_session(s.id, min_speakers=2, max_speakers=5)
    assert cli.invoke(app, ["diarize", s.id]).exit_code == 0
    sess = fake_runner["session"]
    assert (sess.num_speakers, sess.min_speakers, sess.max_speakers) == (None, 2, 5)


@pytest.mark.parametrize(
    "args",
    [["--num-speakers", "2", "--min-speakers", "1"], ["--min-speakers", "4", "--max-speakers", "2"]],
)
def test_diarize_rejects_bad_counts(transcribed, fake_runner, args):
    s = transcribed()
    res = cli.invoke(app, ["diarize", s.id, *args])
    assert res.exit_code == 1
    assert "session_id" not in fake_runner


def test_diarize_unknown_session(cfg, fake_runner):
    res = cli.invoke(app, ["diarize", "20261127-000000-ffff"])
    assert res.exit_code == 1 and "セッションが見つかりません" in res.output


def test_diarize_falls_back_to_background(transcribed, monkeypatch, spawned, repo):
    def not_impl(*a, **k):
        raise NotImplementedError

    monkeypatch.setattr(runner_mod, "run_pending", not_impl)
    s = transcribed()
    res = cli.invoke(app, ["diarize", s.id])
    assert res.exit_code == 0
    assert spawned == [1] and "バックグラウンド" in res.output
    assert {j.step: j.state for j in repo.list_jobs(s.id)}[Step.diarize] == JobState.pending


def test_diarize_already_running(transcribed, monkeypatch):
    monkeypatch.setattr(runner_mod, "run_pending", lambda cfg, **k: RunReport(skipped_reason="already_running"))
    s = transcribed()
    res = cli.invoke(app, ["diarize", s.id])
    assert res.exit_code == 0 and "別の処理が実行中" in res.output


def test_diarize_failure_exit_1(transcribed, monkeypatch, repo):
    s = transcribed()

    def failing(cfg, *, session_id=None, ignore_conditions=False):
        repo.conn.execute(
            "UPDATE jobs SET state = 'failed', error = ? WHERE session_id = ? AND step = 'diarize'",
            ("pyannote が入っていません", session_id),
        )
        return RunReport(failed=[session_id])

    monkeypatch.setattr(runner_mod, "run_pending", failing)
    res = cli.invoke(app, ["diarize", s.id])
    assert res.exit_code == 1
    assert "diarize" in res.output and "pyannote が入っていません" in res.output


def test_speakers_list(transcribed, repo):
    s = transcribed()
    repo.upsert_speakers(s.id, [Speaker(label=A, total_ms=65_000), Speaker(label=B, total_ms=3_725_000)])
    repo.rename_speaker(s.id, B, "佐藤")
    res = cli.invoke(app, ["speakers", "list", s.id])
    assert res.exit_code == 0, res.output
    lines = res.output.strip().splitlines()
    assert lines[0].split() == ["ラベル", "表示名", "発話時間"]
    assert lines[1].split() == [A, "話者1", "1:05"]
    assert lines[2].split() == [B, "佐藤", "1:02:05"]


def test_speakers_list_empty_and_unknown(transcribed):
    s = transcribed()
    res = cli.invoke(app, ["speakers", "list", s.id])
    assert res.exit_code == 0 and "話者はいません" in res.output
    assert cli.invoke(app, ["speakers", "list", "20261127-000000-ffff"]).exit_code == 1


def test_speakers_rename(transcribed, repo, spawned):
    s = transcribed()
    repo.upsert_speakers(s.id, [Speaker(label=A), Speaker(label=B)])
    res = cli.invoke(app, ["speakers", "rename", s.id, "speaker_01", " 田中 "])
    assert res.exit_code == 0, res.output
    assert {x.label: x.display_name for x in repo.list_speakers(s.id)} == {A: None, B: "田中"}
    states = {j.step: j.state for j in repo.list_jobs(s.id)}
    assert states[Step.export] == JobState.pending
    assert all(st == JobState.done for step, st in states.items() if step != Step.export)
    assert spawned == [1]
    assert f"要約に名前を反映するには `voicevault summarize {s.id}` を実行してください" in res.output


def test_speakers_rename_unknown_label(transcribed, repo, spawned):
    s = transcribed()
    repo.upsert_speakers(s.id, [Speaker(label=A)])
    res = cli.invoke(app, ["speakers", "rename", s.id, "SPEAKER_09", "誰か"])
    assert res.exit_code == 1
    assert "SPEAKER_09" in res.output and A in res.output
    assert spawned == []
    assert {j.step: j.state for j in repo.list_jobs(s.id)}[Step.export] == JobState.done


def test_speakers_rename_empty_clears(transcribed, repo, spawned):
    s = transcribed()
    repo.upsert_speakers(s.id, [Speaker(label=A, display_name="田中")])
    res = cli.invoke(app, ["speakers", "rename", s.id, A, ""])
    assert res.exit_code == 0 and "消しました" in res.output
    assert repo.list_speakers(s.id)[0].display_name is None
