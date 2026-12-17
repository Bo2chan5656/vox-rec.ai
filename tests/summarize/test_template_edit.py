"""Creating, saving and deleting user templates (design §16)."""

from __future__ import annotations

import logging

import pytest

from voicevault.summarize import summarize as S
from voicevault.summarize import templates as T


def make(name="mine", **over) -> T.Template:
    fields = {
        "name": name,
        "title": "マイ",
        "description": "説明",
        "system": "規則 {date}",
        "structure": "### 概要",
        "single": "{structure}\n{transcript}",
        "map": "{part}\n{transcript}",
        "reduce": "{notes}",
    }
    fields.update(over)
    return T.Template(path=None, **fields)


@pytest.fixture
def tdir(cfg, tmp_path):
    cfg.summary.templates_dir = tmp_path / "tpl"  # not created yet
    return cfg.summary.templates_dir


def test_validate_name():
    assert T.validate_name(" a-b_1 ") == "a-b_1"
    for bad in ("", "A", "-a", "a b", "a/b", "../x", "あ", "a" * 51, "a.md"):
        with pytest.raises(T.TemplateError):
            T.validate_name(bad)
    assert T.validate_name("a" * 50)


@pytest.mark.parametrize(
    "title",
    ["会議: 週次", '"引用"', "'single'", 'He said "hi"', "a: b: c", "  # not a comment", '"', "x'"],
)
def test_front_matter_values_round_trip(title):
    tpl = T.normalize_template(make(title=title, description=title))
    back = T.parse_template(T.serialize_template(tpl), default_name="mine")
    assert back.title == tpl.title and back.description == tpl.description


def test_serialize_round_trip_and_header(cfg):
    tpl = make(structure="")
    text = T.serialize_template(tpl)
    assert text.startswith("<!--") and "data/templates" in text
    assert "\n=== structure ===\n" not in text
    back = T.parse_template(text, default_name="zzz")
    assert (back.name, back.title, back.structure, back.map) == ("mine", "マイ", "", "{part}\n{transcript}")


def test_bundled_templates_round_trip(cfg):
    for info in T.list_templates(cfg):
        tpl = T.load_template(cfg, info.name)
        back = T.parse_template(T.serialize_template(T.normalize_template(tpl)), default_name="x")
        assert back.system == tpl.system and back.structure == tpl.structure
        assert back.single == tpl.single and back.map == tpl.map and back.reduce == tpl.reduce


def test_marker_line_in_body_is_rejected(tdir, cfg):
    with pytest.raises(T.TemplateError, match="区切り"):
        T.save_user_template(cfg, make(system="a\n=== foo ===\nb"), create=True)
    with pytest.raises(T.TemplateError, match="区切り"):
        T.save_user_template(cfg, make(single="x\n===map===\n{transcript}"), create=True)
    assert not tdir.exists()
    # an inline "===" is fine
    T.save_user_template(cfg, make(system="a === b ===\nc"), create=True)


def test_length_and_required_validation(tdir, cfg):
    with pytest.raises(T.TemplateError, match="20000"):
        T.save_user_template(cfg, make(system="x" * (T.MAX_SECTION_CHARS + 1)), create=True)
    T.save_user_template(cfg, make(system="x" * T.MAX_SECTION_CHARS), create=True)
    with pytest.raises(T.TemplateError, match="100"):
        T.normalize_template(make(title="あ" * 101))
    with pytest.raises(T.TemplateError, match="300"):
        T.normalize_template(make(description="あ" * 301))
    with pytest.raises(T.TemplateError, match="1行"):
        T.normalize_template(make(title="a\nb"))
    with pytest.raises(T.TemplateError, match="reduce"):
        T.normalize_template(make(reduce="  \n"))
    assert T.normalize_template(make(title="", structure="")).title == "mine"


def test_create_writes_file_and_kind(tdir, cfg):
    path = T.save_user_template(cfg, make(), create=True)
    assert path == tdir / "mine.md" and path.is_file()
    assert T.template_kind(cfg, "mine") == "user"
    assert T.template_kind(cfg, "general") == "builtin"
    assert T.load_template(cfg, "mine").path == path
    assert not list(tdir.glob("*.tmp")) and [p.name for p in tdir.iterdir()] == ["mine.md"]
    with pytest.raises(T.TemplateNotFoundError):
        T.template_kind(cfg, "nope")


def test_create_conflicts(tdir, cfg):
    T.save_user_template(cfg, make(), create=True)
    with pytest.raises(T.TemplateConflictError):
        T.save_user_template(cfg, make(), create=True)
    with pytest.raises(T.TemplateConflictError):
        T.save_user_template(cfg, make("general"), create=True)  # bundled name


def test_save_builtin_creates_override_and_delete_restores(tdir, cfg):
    original = T.load_template(cfg, "general")
    assert T.save_user_template(cfg, make("general", title="改"), create=False) == tdir / "general.md"
    assert T.template_kind(cfg, "general") == "override"
    assert T.load_template(cfg, "general").title == "改"
    assert T.builtin_template("general").title == original.title
    assert T.delete_user_template(cfg, "general") == tdir / "general.md"
    assert T.template_kind(cfg, "general") == "builtin"
    assert T.load_template(cfg, "general").title == original.title


def test_delete_rules(tdir, cfg):
    with pytest.raises(T.TemplateError, match="同梱"):
        T.delete_user_template(cfg, "meeting")
    with pytest.raises(T.TemplateNotFoundError):
        T.delete_user_template(cfg, "nope")
    T.save_user_template(cfg, make(), create=True)
    T.delete_user_template(cfg, "mine")
    assert not (tdir / "mine.md").exists()


def test_save_unknown_template_without_create(tdir, cfg):
    with pytest.raises(T.TemplateNotFoundError):
        T.save_user_template(cfg, make("ghost"), create=False)


def test_saving_rewrites_the_file_that_defines_the_name(tdir, cfg):
    tdir.mkdir()
    other = tdir / "weekly-notes.md"
    other.write_text(T.serialize_template(make("mine")), encoding="utf-8")
    assert T.save_user_template(cfg, make("mine", title="新"), create=False) == other
    assert T.load_template(cfg, "mine").title == "新"
    assert [p.name for p in tdir.iterdir()] == ["weekly-notes.md"]


def test_refuses_name_file_defining_another_name(tdir, cfg):
    tdir.mkdir()
    (tdir / "mine.md").write_text(T.serialize_template(make("other")), encoding="utf-8")
    with pytest.raises(T.TemplateConflictError, match="mine.md"):
        T.save_user_template(cfg, make("mine"), create=True)
    # a broken file with that name is not overwritten either
    (tdir / "broken.md").write_text("junk", encoding="utf-8")
    with pytest.raises(T.TemplateConflictError):
        T.save_user_template(cfg, make("broken"), create=True)
    assert (tdir / "broken.md").read_text(encoding="utf-8") == "junk"


def test_warnings():
    assert T.template_warnings(make()) == []
    w = T.template_warnings(make(single="なし", map="なし", reduce="なし"))
    assert any("single" in x and "{transcript}" in x for x in w)
    assert any("map" in x for x in w)
    assert any("reduce" in x and "{notes}" in x for x in w)
    assert any("structure が空" in x for x in T.template_warnings(make(structure="")))
    assert any("{foo}" in x for x in T.template_warnings(make(system="{foo} {foo} {date}")))
    assert sum("{foo}" in x for x in T.template_warnings(make(system="{foo} {foo}"))) == 1
    assert any("{structure} がない" in x for x in T.template_warnings(make(single="{transcript}")))


def test_warnings_for_bundled_templates_are_empty(cfg):
    for info in T.list_templates(cfg):
        assert T.template_warnings(T.load_template(cfg, info.name)) == [], info.name


# ---------------------------------------------------------------- summarize fallback
def test_missing_session_template_falls_back_to_default(repo, cfg, session, add_transcript, caplog):
    add_transcript(repo, session.id, [(0, 2000, "あ", None)])
    repo.update_session(session.id, template="deleted-one")
    with caplog.at_level(logging.WARNING, logger="voicevault.summarize"):
        summary = S.summarize_session(cfg, repo, session.id)
    assert summary.template == cfg.summary.default_template
    assert "deleted-one" in caplog.text


def test_explicit_missing_template_still_raises(repo, cfg, session, add_transcript):
    add_transcript(repo, session.id, [(0, 2000, "あ", None)])
    repo.update_session(session.id, template="lecture")
    with pytest.raises(T.TemplateNotFoundError):
        S.summarize_session(cfg, repo, session.id, template="zzz")


def test_missing_default_template_raises(repo, cfg, session, add_transcript):
    add_transcript(repo, session.id, [(0, 2000, "あ", None)])
    cfg.summary.default_template = "gone"
    repo.update_session(session.id, template="gone")
    with pytest.raises(T.TemplateNotFoundError):
        S.summarize_session(cfg, repo, session.id)


def test_cli_templates_list_shows_override_kind(cfg):
    from typer.testing import CliRunner

    from voicevault.cli import app

    T.save_user_template(cfg, make("general", title="私の汎用"), create=False)
    T.save_user_template(cfg, make("mine"), create=True)
    out = CliRunner().invoke(app, ["templates", "list"], terminal_width=200).output
    lines = {
        name: next(ln for ln in out.splitlines() if name in ln and "│" in ln) for name in ("general", "mine", "meeting")
    }
    assert "同梱を上書き" in lines["general"]
    assert "ユーザー" in lines["mine"]
    assert "同梱を上書き" not in lines["meeting"] and "同梱" in lines["meeting"]
