"""Processing locations (design §13.2): precedence, the colab.enabled gate and external_scope."""

import pytest

from voicevault.config import Config
from voicevault.jobs.locations import (
    COLAB_STEPS,
    EXTERNAL_SCOPE_LABELS,
    LOCATION_CHOICES,
    PRESETS,
    configured_location,
    default_location_choice,
    external_scope,
    locations_for_choice,
    resolve_location,
)
from voicevault.models import InputType, Session, SessionStatus, Step

ALL_STEPS = list(Step)


def _session(locations=None, allow_external=False) -> Session:
    return Session(
        id="20261127-100000-abcd",
        title=None,
        started_at="2026-11-27T10:00:00+09:00",
        ended_at=None,
        duration_ms=None,
        input_type=InputType.import_,
        input_device=None,
        template="general",
        status=SessionStatus.imported,
        diarization_enabled=True,
        num_speakers=None,
        min_speakers=None,
        max_speakers=None,
        locations=dict(locations or {}),
        allow_external=allow_external,
    )


def _cfg(*, enabled=True, preset="local", steps=None) -> Config:
    c = Config()
    c.colab.enabled = enabled
    c.processing.preset = preset
    c.processing.steps = dict(steps or {})
    return c


def _where(cfg, session, fn=resolve_location):
    return {s: fn(cfg, session, s) for s in ALL_STEPS}


def test_constants():
    assert COLAB_STEPS == (Step.transcribe, Step.diarize, Step.summarize)
    assert PRESETS["local"] == {}
    assert PRESETS["colab"] == {Step.transcribe: "colab", Step.diarize: "colab", Step.summarize: "colab"}
    assert PRESETS["colab-text"] == {Step.summarize: "colab"}
    assert EXTERNAL_SCOPE_LABELS == {"none": "送信なし", "text": "テキストのみ", "audio": "音声を含む"}


def test_defaults_are_local():
    assert set(_where(Config(), _session()).values()) == {"local"}
    assert set(_where(Config(), _session(), configured_location).values()) == {"local"}


@pytest.mark.parametrize(
    ("preset", "colab_steps"),
    [
        ("local", set()),
        ("colab", {Step.transcribe, Step.diarize, Step.summarize}),
        ("colab-text", {Step.summarize}),
    ],
)
def test_presets(preset, colab_steps):
    where = _where(_cfg(preset=preset), _session())
    assert {s for s, loc in where.items() if loc == "colab"} == colab_steps


def test_precedence_session_over_steps_over_preset():
    cfg = _cfg(preset="colab", steps={"diarize": "local", "summarize": "local"})
    s = _session({"summarize": "colab"})
    assert resolve_location(cfg, s, Step.transcribe) == "colab"  # preset
    assert resolve_location(cfg, s, Step.diarize) == "local"  # steps override preset
    assert resolve_location(cfg, s, Step.summarize) == "colab"  # session overrides steps

    cfg = _cfg(preset="local", steps={"transcribe": "colab"})
    assert resolve_location(cfg, _session(), Step.transcribe) == "colab"
    assert resolve_location(cfg, _session({"transcribe": "local"}), Step.transcribe) == "local"


def test_step_accepts_strings():
    cfg = _cfg(preset="colab")
    assert resolve_location(cfg, _session(), "transcribe") == "colab"
    assert resolve_location(cfg, _session(), "preprocess") == "local"


def test_colab_enabled_gates_only_the_defaults():
    cfg = _cfg(enabled=False, preset="colab", steps={"summarize": "colab"})
    # defaults (preset / steps) are ignored while disabled
    assert set(_where(cfg, _session()).values()) == {"local"}
    # an explicit per-session colab is honoured even when disabled
    s = _session({"diarize": "colab"})
    assert resolve_location(cfg, s, Step.diarize) == "colab"
    assert resolve_location(cfg, s, Step.transcribe) == "local"
    assert resolve_location(cfg, s, Step.summarize) == "local"
    # explicit local always wins, enabled or not
    for enabled in (True, False):
        c = _cfg(enabled=enabled, preset="colab")
        assert resolve_location(c, _session({"transcribe": "local"}), Step.transcribe) == "local"
    # configured_location ignores the switch
    assert configured_location(cfg, _session(), Step.transcribe) == "colab"
    assert configured_location(cfg, s, Step.summarize) == "colab"


def test_explicit_colab_ignores_enabled_for_non_colab_steps_and_bad_values():
    cfg = _cfg(enabled=False)
    s = _session({"export": "colab", "transcribe": "gpu"})
    assert resolve_location(cfg, s, Step.export) == "local"
    assert resolve_location(cfg, s, Step.transcribe) == "local"


def test_non_colab_steps_always_local():
    cfg = _cfg(preset="colab", steps={"preprocess": "colab", "assign": "colab", "export": "colab"})
    s = _session({"preprocess": "colab", "assign": "colab", "export": "colab"})
    for step in (Step.preprocess, Step.assign, Step.export):
        assert configured_location(cfg, s, step) == "local"
        assert resolve_location(cfg, s, step) == "local"


def test_bad_values_are_treated_as_unset():
    # invalid session values fall through to the config
    cfg = _cfg(preset="colab")
    s = _session({"transcribe": "gpu", "diarize": None, "summarize": 3})
    assert resolve_location(cfg, s, Step.transcribe) == "colab"
    assert resolve_location(cfg, s, Step.diarize) == "colab"
    assert resolve_location(cfg, s, Step.summarize) == "colab"
    # invalid values that bypass validation (model_construct / assignment) do not crash
    cfg = Config()
    cfg.colab.enabled = True
    cfg.processing.preset = "cloud"  # type: ignore[assignment]  (no validate_assignment)
    cfg.processing.steps = {"transcribe": "gpu", "bogus": "colab"}  # type: ignore[dict-item]
    assert set(_where(cfg, _session()).values()) == {"local"}
    s = _session({"transcribe": "colab"})
    s.locations = "not a dict"  # type: ignore[assignment]
    assert resolve_location(cfg, s, Step.transcribe) == "local"
    # unknown step names
    assert resolve_location(_cfg(preset="colab"), _session(), "nope") == "local"


def test_session_none_uses_config():
    assert resolve_location(_cfg(preset="colab"), None, Step.diarize) == "colab"
    assert external_scope(_cfg(preset="colab-text"), None) == "text"


@pytest.mark.parametrize(
    ("kw", "locations", "allow_external", "expected"),
    [
        ({}, {}, False, "none"),
        ({}, {}, True, "text"),
        ({"preset": "colab"}, {}, False, "audio"),
        ({"preset": "colab-text"}, {}, False, "text"),
        ({"preset": "colab"}, {"transcribe": "local", "diarize": "local"}, False, "text"),
        ({"preset": "colab"}, {"transcribe": "local", "diarize": "local", "summarize": "local"}, False, "none"),
        ({"preset": "colab"}, {"transcribe": "local", "diarize": "local", "summarize": "local"}, True, "text"),
        ({"steps": {"diarize": "colab"}}, {}, False, "audio"),
        ({}, {"transcribe": "colab"}, False, "audio"),
        ({"preset": "colab", "enabled": False}, {}, False, "none"),
        ({"preset": "colab", "enabled": False}, {}, True, "text"),
        ({"enabled": False}, {"summarize": "colab"}, False, "text"),
        ({"enabled": False}, {"diarize": "colab"}, False, "audio"),
        ({"preset": "colab", "enabled": False}, {"transcribe": "local"}, False, "none"),
    ],
)
def test_external_scope(kw, locations, allow_external, expected):
    assert external_scope(_cfg(**kw), _session(locations, allow_external)) == expected


def test_location_choices_mapping():
    assert LOCATION_CHOICES == {
        "local": {"transcribe": "local", "diarize": "local", "summarize": "local"},
        "colab": {"transcribe": "colab", "diarize": "colab", "summarize": "colab"},
        "colab-text": {"transcribe": "local", "diarize": "local", "summarize": "colab"},
    }


@pytest.mark.parametrize("choice", [None, "", "default"])
def test_locations_for_choice_default_is_empty(choice):
    assert locations_for_choice(choice) == {}


@pytest.mark.parametrize("choice", ["local", "colab", "colab-text"])
def test_locations_for_choice_returns_a_copy(choice):
    got = locations_for_choice(choice)
    assert got == LOCATION_CHOICES[choice]
    got["transcribe"] = "x"
    assert LOCATION_CHOICES[choice] != got


@pytest.mark.parametrize("choice", ["custom", "Colab", "remote", " local"])
def test_locations_for_choice_rejects_unknown(choice):
    with pytest.raises(ValueError):
        locations_for_choice(choice)


@pytest.mark.parametrize("preset", ["local", "colab", "colab-text"])
def test_default_location_choice_follows_the_preset(preset):
    assert default_location_choice(_cfg(preset=preset)) == preset


def test_default_location_choice_colab_disabled_is_local():
    assert default_location_choice(_cfg(enabled=False, preset="colab")) == "local"


def test_default_location_choice_custom_steps_is_default():
    assert default_location_choice(_cfg(steps={"transcribe": "colab"})) == "default"
    assert default_location_choice(_cfg(steps={"summarize": "colab"})) == "colab-text"
