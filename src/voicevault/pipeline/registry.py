"""Step implementations, resolved lazily from ``"module:function"`` strings (design §6.1).

Lazy resolution keeps heavy optional dependencies (torch, pyannote, ...) out of the import
graph until a step actually runs.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable

from voicevault.models import Step

STEP_IMPLS: dict[Step, str] = {
    Step.preprocess: "voicevault.pipeline.preprocess:run",
    Step.transcribe: "voicevault.pipeline.transcribe:run",
    Step.diarize: "voicevault.speakers.diarize:run",
    Step.assign: "voicevault.speakers.assign:run",
    Step.summarize: "voicevault.summarize.summarize:run",
    Step.export: "voicevault.export.markdown:run",
}

STEP_IMPLS_COLAB: dict[Step, str] = {
    Step.transcribe: "voicevault.colab.steps:transcribe",
    Step.diarize: "voicevault.colab.steps:diarize",
    Step.summarize: "voicevault.colab.steps:summarize",
}
"""Colab implementations (design §13.3). Steps not listed here cannot run on Colab."""

StepFn = Callable[..., None]  # def run(ctx: StepContext) -> None


def resolve(spec: str) -> Callable:
    """Import ``"package.module:attr"`` and return the attribute."""
    module_name, sep, attr = spec.partition(":")
    if not sep or not module_name or not attr:
        raise ValueError(f"invalid spec (expected 'module:function'): {spec!r}")
    module = importlib.import_module(module_name)
    try:
        return getattr(module, attr)
    except AttributeError as e:
        raise ImportError(f"{module_name} has no attribute {attr!r}") from e


def get_step(step: Step | str, location: str = "local") -> StepFn:
    """The ``run(ctx)`` function implementing ``step`` at ``location`` (``"local"`` or ``"colab"``).

    Raises ValueError for an unknown location or a step that cannot run on Colab.
    """
    step = Step(step)
    if location == "local":
        return resolve(STEP_IMPLS[step])
    if location == "colab":
        spec = STEP_IMPLS_COLAB.get(step)
        if spec is None:
            raise ValueError(f"step {step.value!r} cannot run on colab")
        return resolve(spec)
    raise ValueError(f"unknown location: {location!r}")
