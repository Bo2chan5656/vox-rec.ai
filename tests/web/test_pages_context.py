"""Context helpers of the index / session pages (not the HTML itself)."""

from __future__ import annotations

from voicevault.config import Config
from voicevault.web.pages import import_location_options, template_titles

BASE = [
    {"value": "local", "label": "Mac"},
    {"value": "colab", "label": "Colab（音声を含む）"},
    {"value": "colab-text", "label": "Colab（要約のみ）"},
]


def _cfg(*, enabled=True, preset="local", steps=None) -> Config:
    c = Config()
    c.colab.enabled = enabled
    c.processing.preset = preset
    c.processing.steps = dict(steps or {})
    return c


def test_location_options_without_default_entry_when_config_matches_a_choice():
    assert import_location_options(_cfg()) == BASE
    assert import_location_options(_cfg(preset="colab")) == BASE
    assert import_location_options(_cfg(enabled=False, preset="colab")) == BASE


def test_location_options_prepend_default_for_custom_steps():
    opts = import_location_options(_cfg(steps={"transcribe": "colab"}))
    assert opts[1:] == BASE
    assert opts[0]["value"] == "default"
    assert opts[0]["label"] == "設定どおり（文字起こし＝Colab／話者分離＝Mac／要約＝Mac）"


def test_template_titles_include_unknown_summary_templates(cfg, repo, paths, make_session):
    s = make_session(repo, paths)
    repo.add_summary(s.id, template="gone-template", model="fake", markdown="x")
    titles = template_titles(cfg, s, repo.list_summaries(s.id))
    assert titles["general"] and titles["gone-template"] == "gone-template"


def test_session_page_context_has_source_count(client, repo, paths, make_session):
    s = make_session(repo, paths)
    r = client.get(f"/sessions/{s.id}")
    assert r.status_code == 200
    assert r.context["source_count"] == 1
    repo.add_source_file(
        s.id, seq=1, path="x.wav", sha256="0" * 64, recorded_at=s.started_at, offset_ms=10_000, duration_ms=1000
    )
    assert client.get(f"/sessions/{s.id}").context["source_count"] == 2
