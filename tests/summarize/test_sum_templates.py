"""Template loading, listing and override."""

from __future__ import annotations

import pytest

from voicevault.summarize import templates as T

VALID = """<!-- doc -->
---
name: {name}
title: マイ
description: 説明です
---
=== system ===
SYS {{date}}
=== structure ===
### 見出し {{speakers}}
=== single ===
S {{structure}} / {{transcript}}
=== map ===
M {{part}} {{transcript}}
=== reduce ===
R {{notes}}
"""


def test_builtin_templates_listed_in_order(cfg):
    infos = T.list_templates(cfg)
    assert [i.name for i in infos[:4]] == ["general", "meeting", "lecture", "1on1"]
    assert all(i.title and i.description and i.path and i.path.exists() for i in infos)
    assert all(T.is_builtin(i) for i in infos)
    titles = {i.name: i.title for i in infos}
    assert titles["general"] == "汎用" and titles["meeting"] == "会議" and titles["lecture"] == "講義"


@pytest.mark.parametrize("name", ["general", "meeting", "lecture", "1on1"])
def test_builtin_prompts_demand_sources_and_japanese_and_no_invention(cfg, name):
    tpl = T.load_template(cfg, name)
    for text in (tpl.system, tpl.map, tpl.reduce):
        assert "[HH:MM:SS]" in text
    assert "日本語" in tpl.system and "作らない" in tpl.system
    assert "話者名" in tpl.system and "###" in tpl.system
    assert "{transcript}" in tpl.single and "{transcript}" in tpl.map and "{notes}" in tpl.reduce
    assert "{structure}" in tpl.single and "{structure}" in tpl.reduce
    assert tpl.structure.lstrip().startswith("###")
    assert "\n# " not in "\n" + tpl.structure and "\n## " not in "\n" + tpl.structure


def test_meeting_structure_sections(cfg):
    s = T.load_template(cfg, "meeting").structure
    for word in ("決定事項", "ToDo", "論点", "次回", "担当者"):
        assert word in s


def test_lecture_and_1on1_structure(cfg):
    lec = T.load_template(cfg, "lecture").structure
    assert all(w in lec for w in ("要点", "キーワード", "疑問点"))
    one = T.load_template(cfg, "1on1").structure
    assert all(w in one for w in ("話題", "合意事項", "フォローアップ"))


def test_user_template_added_and_overrides(cfg):
    d = cfg.summary.templates_dir
    d.mkdir(parents=True)
    (d / "mine.md").write_text(VALID.format(name="mine"), encoding="utf-8")
    (d / "general.md").write_text(VALID.format(name="general"), encoding="utf-8")
    infos = {i.name: i for i in T.list_templates(cfg)}
    assert "mine" in infos
    assert infos["general"].title == "マイ" and infos["general"].path == d / "general.md"
    assert not T.is_builtin(infos["general"])
    assert T.is_builtin(infos["meeting"])
    tpl = T.load_template(cfg, "general")
    assert tpl.system.startswith("SYS")
    assert len([i for i in T.list_templates(cfg) if i.name == "general"]) == 1


def test_default_name_is_file_stem_and_broken_files_are_skipped(cfg):
    d = cfg.summary.templates_dir
    d.mkdir(parents=True)
    (d / "stem.md").write_text(
        "=== system ===\na\n=== single ===\nb\n=== map ===\nc\n=== reduce ===\nd\n", encoding="utf-8"
    )
    (d / "broken.md").write_text("no sections here", encoding="utf-8")
    names = [i.name for i in T.list_templates(cfg)]
    assert "stem" in names and "broken" not in names
    assert T.load_template(cfg, "stem").title == "stem"


def test_unknown_template_message_lists_names(cfg):
    with pytest.raises(T.TemplateNotFoundError) as ei:
        T.load_template(cfg, "nope")
    assert "nope" in str(ei.value) and "general" in str(ei.value)


def test_parse_missing_sections():
    with pytest.raises(T.TemplateError, match="map"):
        T.parse_template("=== system ===\na\n=== single ===\nb\n=== reduce ===\nc", default_name="x")


def test_render_single_pass_and_unknown_placeholders():
    out = T.render("{a} {b} {c}", {"a": "{b}", "b": "B"})
    assert out == "{b} B {c}"
