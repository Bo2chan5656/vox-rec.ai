"""Where each pipeline step runs: on this Mac (``local``) or on a Colab VM (``colab``) (design §13.2).

Precedence for a step: ``session.locations[step]`` > ``cfg.processing.steps[step]`` >
``PRESETS[cfg.processing.preset]`` > ``local``. Only :data:`COLAB_STEPS` can run on Colab; every
other step is always local. Unknown or invalid values anywhere in the chain are ignored (treated as
not set), so a bad value never crashes the runner or the UI.

``colab.enabled`` gates only the defaults (``processing.steps`` and ``processing.preset``): an explicit
per-session ``session.locations[step] == "colab"`` is honoured even while it is false, because choosing
Colab for one recording is explicit consent. An explicit ``"local"`` always wins.

:func:`configured_location` ignores ``colab.enabled``; :func:`resolve_location` applies it and is what
the runner and the UI use.
"""

from __future__ import annotations

from typing import Literal

from voicevault.config import Config
from voicevault.models import Session, Step

Location = Literal["local", "colab"]
ExternalScope = Literal["none", "text", "audio"]

_LOCATIONS: tuple[str, ...] = ("local", "colab")

COLAB_STEPS: tuple[Step, ...] = (Step.transcribe, Step.diarize, Step.summarize)

PRESETS: dict[str, dict[Step, Location]] = {
    "local": {},
    "colab": {Step.transcribe: "colab", Step.diarize: "colab", Step.summarize: "colab"},
    "colab-text": {Step.summarize: "colab"},
}

# The per-session 処理場所 choices of the UI / CLI (``default`` = no per-session locations, not listed).
LOCATION_CHOICES: dict[str, dict[str, str]] = {
    "local": {"transcribe": "local", "diarize": "local", "summarize": "local"},
    "colab": {"transcribe": "colab", "diarize": "colab", "summarize": "colab"},
    "colab-text": {"transcribe": "local", "diarize": "local", "summarize": "colab"},
}

EXTERNAL_SCOPE_LABELS: dict[str, str] = {
    "none": "送信なし",
    "text": "テキストのみ",
    "audio": "音声を含む",
}


def _as_step(step: Step | str) -> Step | None:
    try:
        return Step(step)
    except ValueError:
        return None


def _valid(value: object) -> Location | None:
    return value if isinstance(value, str) and value in _LOCATIONS else None  # type: ignore[return-value]


def configured_location(cfg: Config, session: Session | None, step: Step | str) -> Location:
    """The location chosen for ``step`` by the session, the config and the preset (ignores ``colab.enabled``)."""
    s = _as_step(step)
    if s is None or s not in COLAB_STEPS:
        return "local"
    if session is not None and isinstance(session.locations, dict):
        loc = _valid(session.locations.get(s.value))
        if loc is not None:
            return loc
    steps = cfg.processing.steps if isinstance(cfg.processing.steps, dict) else {}
    loc = _valid(steps.get(s.value))
    if loc is not None:
        return loc
    return PRESETS.get(str(cfg.processing.preset), {}).get(s, "local")


def resolve_location(cfg: Config, session: Session | None, step: Step | str) -> Location:
    """The effective location: an explicit session choice always counts; the config/preset defaults only
    count while ``colab.enabled`` is true (otherwise ``local``)."""
    s = _as_step(step)
    if s is None or s not in COLAB_STEPS:
        return "local"
    if session is not None and isinstance(session.locations, dict):
        loc = _valid(session.locations.get(s.value))
        if loc is not None:
            return loc
    if not cfg.colab.enabled:
        return "local"
    return configured_location(cfg, session, step)


def external_scope(cfg: Config, session: Session | None) -> ExternalScope:
    """What leaves this Mac for ``session`` (SEC-01): ``audio`` > ``text`` > ``none``.

    ``audio`` if transcribe or diarize runs on Colab; ``text`` if summarize runs on Colab or the
    session allows sending text to an external AI (``allow_external``); otherwise ``none``.
    """
    if any(resolve_location(cfg, session, s) == "colab" for s in (Step.transcribe, Step.diarize)):
        return "audio"
    if resolve_location(cfg, session, Step.summarize) == "colab":
        return "text"
    if session is not None and session.allow_external:
        return "text"
    return "none"


def locations_for_choice(choice: str | None) -> dict[str, str]:
    """``session.locations`` for a 処理場所 choice; ``None``/``""``/``"default"`` -> ``{}`` (use the config).

    Raises ``ValueError`` for any other value.
    """
    if choice is None or choice in ("", "default"):
        return {}
    if choice not in LOCATION_CHOICES:
        raise ValueError(f"unknown location choice: {choice!r}")
    return dict(LOCATION_CHOICES[choice])


def default_location_choice(cfg: Config) -> str:
    """The choice matching what a NEW session would use today (``default`` if it matches none of them)."""
    effective = {s.value: resolve_location(cfg, None, s) for s in COLAB_STEPS}
    for name, mapping in LOCATION_CHOICES.items():
        if mapping == effective:
            return name
    return "default"
