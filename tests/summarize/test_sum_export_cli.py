"""render_session / export step and the summarize / export / templates CLI."""

from __future__ import annotations

import logging

import pytest
from typer.testing import CliRunner

from voicevault.cli import app
from voicevault.export import markdown as E
from voicevault.pipeline.context import StepContext
from voicevault.summarize import summarize as S

runner = CliRunner()

ROWS = [
    (0, 2000, "こんにちは。", "SPEAKER_00"),
    (2100, 4000, "予算の話です。", "SPEAKER_00"),
    (83_000, 85_000, "了解です。", "SPEAKER_01"),
]


def front_matter(md: str) -> dict:
    head = md.split("---\n")[1]
    return dict(line.split(": ", 1) for line in head.strip().splitlines())


def test_render_with_summary(repo, cfg, session, add_transcript):
    add_transcript(repo, session.id, ROWS, {"SPEAKER_00": "田中"})
    repo.update_session(session.id, title="予算会議")
    repo.add_summary(session.id, template="general", model="m", markdown="# 概要\n要約です\n## 詳細\n- a")
    summary = repo.add_summary(
        session.id, template="meeting", model="m", markdown="### 概要\n新しい要約\n#### 小見出し"
    )
    md = E.render_session(repo, session.id)

    assert md.startswith("---\n")
    fm = front_matter(md)
    assert fm["title"] == '"予算会議"'
    assert fm["date"] == f'"{session.started_at}"'
    assert fm["duration"] == '"00:02:00"'
    assert fm["speakers"] == '["田中", "話者2"]'
    assert fm["template"] == '"meeting"'
    assert fm["summary_version"] == str(summary.version) == "2"
    assert fm["tags"] == "[voicevault]"

    lines = md.split("\n")
    assert "# 予算会議" in lines and "## 要約" in lines and "## 文字起こし" in lines
    assert lines.index("## 要約") < lines.index("### 概要") < lines.index("## 文字起こし")
    assert "新しい要約" in md and "要約です" not in md  # latest version only
    assert "**[00:00:00] 田中**\nこんにちは。予算の話です。" in md  # consecutive segments merged
    assert "**[00:01:23] 話者2**\n了解です。" in md
    assert md.endswith("\n") and not md.endswith("\n\n")


def test_render_demotes_headings_under_h2(repo, cfg, session, add_transcript):
    add_transcript(repo, session.id, ROWS)
    repo.add_summary(session.id, template="general", model="m", markdown="# A\n## B\n### C\ntext")
    md = E.render_session(repo, session.id)
    assert "\n### A\n#### B\n##### C\n" in md
    body = md.split("## 要約")[1].split("## 文字起こし")[0]
    assert not any(ln.startswith(("# ", "## ")) for ln in body.splitlines())


def test_render_without_summary_or_segments(repo, cfg, session):
    md = E.render_session(repo, session.id)
    assert "summary_version: null" in md
    assert E.NO_SUMMARY in md and E.NO_TRANSCRIPT in md
    assert "speakers: []" in md
    assert "# 録音 " in md  # fallback title from the start time


def test_render_without_diarization_omits_names(repo, cfg, session, add_transcript):
    add_transcript(repo, session.id, [(0, 1000, "あ", None), (75_000, 76_000, "い", None)])
    md = E.render_session(repo, session.id)
    assert "**[00:00:00]**\nあ" in md and "**[00:01:15]**\nい" in md


def test_title_with_quotes_stays_valid_yaml(repo, cfg, session):
    repo.update_session(session.id, title='「A」: "b"')
    md = E.render_session(repo, session.id)
    assert 'title: "「A」: \\"b\\""' in md


def test_unknown_session(repo):
    with pytest.raises(LookupError):
        E.render_session(repo, "20990101-000000-abcd")


def test_export_step_writes_atomically(repo, paths, cfg, session, add_transcript):
    add_transcript(repo, session.id, ROWS)
    ctx = StepContext(
        session=repo.get_session(session.id), repo=repo, paths=paths, config=cfg, log=logging.getLogger("t")
    )
    E.run(ctx)
    target = paths.session_dir(session.id) / "export.md"
    assert target.read_text(encoding="utf-8") == E.render_session(repo, session.id)
    assert not list(target.parent.glob(".export.md.*"))


# --- CLI ----------------------------------------------------------------------------------------------


@pytest.fixture
def cli_session(cfg, repo, session, add_transcript):
    add_transcript(repo, session.id, ROWS, {"SPEAKER_00": "田中"})
    return session


def test_cli_summarize_prints_and_updates_export(cfg, repo, paths, cli_session):
    res = runner.invoke(app, ["summarize", cli_session.id, "--template", "meeting", "--model", "mx"])
    assert res.exit_code == 0, res.output
    assert "### 要点" in res.output and "予算の話です" in res.output
    latest = repo.latest_summary(cli_session.id)
    assert (latest.version, latest.template, latest.model) == (1, "meeting", "mx")
    export = (paths.session_dir(cli_session.id) / "export.md").read_text(encoding="utf-8")
    assert "## 要約" in export and "予算の話です" in export
    res = runner.invoke(app, ["summarize", cli_session.id])
    assert res.exit_code == 0 and repo.latest_summary(cli_session.id).version == 2


def test_cli_summarize_errors(cfg, cli_session):
    res = runner.invoke(app, ["summarize", "20990101-000000-abcd"])
    assert res.exit_code == 1 and "見つかりません" in res.output
    res = runner.invoke(app, ["summarize", cli_session.id, "-t", "zzz"])
    assert res.exit_code == 1 and "zzz" in res.output and "general" in res.output


def test_cli_summarize_llm_error(cfg, cli_session, monkeypatch):
    from voicevault.summarize import llm

    def boom(c, **kw):
        raise llm.LLMError("Ollama に接続できません。`ollama serve` を実行してください。")

    monkeypatch.setattr(llm, "make_client", boom)
    res = runner.invoke(app, ["summarize", cli_session.id])
    assert res.exit_code == 1 and "ollama serve" in res.output


def test_cli_export_default_path(cfg, repo, paths, cli_session):
    res = runner.invoke(app, ["export", cli_session.id])
    assert res.exit_code == 0, res.output
    target = paths.session_dir(cli_session.id) / "export.md"
    assert res.output.strip() == str(target)
    assert target.read_text(encoding="utf-8").startswith("---\n")


def test_cli_export_output_file_and_stdout(cfg, repo, cli_session, tmp_path):
    out = tmp_path / "sub" / "note.md"
    res = runner.invoke(app, ["export", cli_session.id, "-o", str(out)])
    assert res.exit_code == 0 and res.output.strip() == str(out)
    assert "**[00:00:00] 田中**" in out.read_text(encoding="utf-8")
    res = runner.invoke(app, ["export", cli_session.id, "-o", "-"])
    assert res.exit_code == 0 and res.output == out.read_text(encoding="utf-8")


def test_cli_export_unknown_session(cfg):
    res = runner.invoke(app, ["export", "20990101-000000-abcd"])
    assert res.exit_code == 1 and "見つかりません" in res.output


def test_cli_templates_list(cfg):
    d = cfg.summary.templates_dir
    d.mkdir(parents=True)
    (d / "mine.md").write_text(
        "---\nname: mine\ntitle: 私の\ndescription: d\n---\n"
        "=== system ===\na\n=== single ===\nb\n=== map ===\nc\n=== reduce ===\nd\n",
        encoding="utf-8",
    )
    res = runner.invoke(app, ["templates", "list"])
    assert res.exit_code == 0, res.output
    for word in ("general", "meeting", "lecture", "1on1", "mine", "汎用", "会議", "講義", "ユーザー", "同梱"):
        assert word in res.output, word


def test_pipeline_summarize_then_export_steps(repo, paths, cfg, cli_session):
    ctx = StepContext(
        session=repo.get_session(cli_session.id), repo=repo, paths=paths, config=cfg, log=logging.getLogger("t")
    )
    S.run(ctx)
    E.run(ctx)
    text = (paths.session_dir(cli_session.id) / "export.md").read_text(encoding="utf-8")
    assert "summary_version: 1" in text
    assert repo.get_session(cli_session.id).title  # auto title applied before the export
