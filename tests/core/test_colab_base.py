"""Phase 1b foundation: step registry by location, StepContext.colab, colab errors and stubs (design §13.3)."""

import ast
import importlib
from pathlib import Path

import httpx
import pytest

from voicevault.colab import errors
from voicevault.models import Step
from voicevault.pipeline import registry
from voicevault.pipeline.context import StepContext


def test_get_step_local_and_colab(monkeypatch):
    seen = []
    monkeypatch.setattr(registry, "resolve", lambda spec: seen.append(spec) or (lambda ctx: None))
    registry.get_step(Step.transcribe)
    registry.get_step("diarize", "local")
    registry.get_step(Step.transcribe, "colab")
    registry.get_step("summarize", location="colab")
    assert seen == [
        "voicevault.pipeline.transcribe:run",
        "voicevault.speakers.diarize:run",
        "voicevault.colab.steps:transcribe",
        "voicevault.colab.steps:summarize",
    ]


def test_get_step_colab_rejects_local_only_steps():
    for step in (Step.preprocess, Step.assign, Step.export):
        with pytest.raises(ValueError):
            registry.get_step(step, "colab")
    with pytest.raises(ValueError):
        registry.get_step(Step.transcribe, "cloud")


def test_colab_step_specs_resolve():
    assert set(registry.STEP_IMPLS_COLAB) == {Step.transcribe, Step.diarize, Step.summarize}
    for step in registry.STEP_IMPLS_COLAB:
        assert callable(registry.get_step(step, "colab"))


def test_step_context_colab_defaults_to_none(cfg, paths, repo, make_session):
    import logging

    s = make_session(repo, paths, 1.0)
    ctx = StepContext(session=s, repo=repo, paths=paths, config=cfg, log=logging.getLogger("t"))
    assert ctx.colab is None
    sentinel = object()
    ctx2 = StepContext(
        session=s, repo=repo, paths=paths, config=cfg, log=logging.getLogger("t"), colab=lambda: sentinel
    )
    assert ctx2.colab() is sentinel


def test_error_hierarchy():
    assert issubclass(errors.ColabError, RuntimeError)
    assert issubclass(errors.ColabUnavailable, errors.ColabError)
    assert issubclass(errors.ColabAuthRequired, errors.ColabUnavailable)
    assert issubclass(errors.RemoteError, errors.ColabError)
    assert not issubclass(errors.RemoteError, errors.ColabUnavailable)
    e = errors.RemoteError("VM 上で失敗しました", remote_traceback="Traceback ...")
    assert str(e) == "VM 上で失敗しました" and e.remote_traceback == "Traceback ..."
    assert errors.RemoteError().remote_traceback == ""
    for cls in (errors.ColabError, errors.ColabUnavailable, errors.ColabAuthRequired, errors.RemoteError):
        assert str(cls())  # default Japanese message
    assert str(errors.ColabUnavailable("GPU が空いていません")) == "GPU が空いていません"


@pytest.mark.parametrize(
    "module",
    [
        "voicevault.colab",
        "voicevault.colab.cli",
        "voicevault.colab.session",
        "voicevault.colab.parts",
        "voicevault.colab.transport",
        "voicevault.colab.steps",
        "voicevault.colab.remote",
        "voicevault.colab.remote.vv_worker",
    ],
)
def test_colab_modules_import(module):
    importlib.import_module(module)


def test_stub_api_shape():
    from voicevault.colab import cli, parts, session, steps, transport
    from voicevault.colab.remote import vv_worker

    assert session.REMOTE_ROOT == "/content/vv"
    assert issubclass(transport.ColabTransport, httpx.BaseTransport)
    assert cli.CliResult(0, "o", "e").stdout == "o"
    for name in ("binary", "usage", "sessions", "new", "upload", "download", "exec_code", "stop", "purge_history"):
        assert callable(getattr(cli.ColabCLI, name))
    for name in ("open", "close", "upload", "download", "call", "memo", "__enter__", "__exit__"):
        assert callable(getattr(session.ColabSession, name))
    for name in ("get", "close"):
        assert callable(getattr(session.ColabPool, name))
    assert callable(session.cleanup_orphans)
    assert callable(parts.plan_parts) and callable(parts.ensure_parts)
    assert all(callable(getattr(steps, n)) for n in ("transcribe", "diarize", "summarize"))
    assert callable(vv_worker.dispatch)


def test_vv_worker_imports_only_stdlib():
    import sys

    import voicevault.colab.remote.vv_worker as mod

    tree = ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))
    top_level = set()
    for node in tree.body:  # module level only; function-level imports are allowed
        if isinstance(node, ast.Import):
            top_level.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            top_level.add(node.module.split(".")[0])
    top_level.discard("__future__")
    assert top_level <= set(sys.stdlib_module_names), top_level - set(sys.stdlib_module_names)
