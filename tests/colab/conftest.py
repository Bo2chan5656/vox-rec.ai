"""Fixtures for the Colab tests (G2; reusable by G3 and the integration tests).

No colab CLI, network or GPU: :class:`LocalColabSession` plays the rented VM with a local
directory and runs the real ``vv_worker.dispatch`` in a subprocess (``VV_COLAB_ROOT`` = that
directory), exactly as ``ColabSession.call`` execs it on Colab. With the ``cfg`` fixture's fake
settings (``asr.engine``, ``diarization.pipeline`` and ``llm.provider`` = ``fake``) the colab steps
ask the worker for its deterministic fake results.

Fixtures:

- ``colab_vm``: a :class:`LocalColabSession` (audit rows go to the test's ``repo``)
- ``make_colab_vm(**kwargs)``: more of them (e.g. a "new VM", ``force_fake=True``, ``env=...``)
- ``preprocessed_session(seconds=20.0, *, kind="speechlike", ...)``: a session whose preprocess is
  done (``work/audio16k.wav``, ``speech16k.wav``, ``timemap.json``; no ffmpeg needed)
- ``colab_ctx(session, vm=None)``: a StepContext for a colab job. ``ctx.colab()`` returns ``vm``
  (or raises ColabUnavailable when ``vm`` is None); ``ctx.colab_opened`` counts those calls and
  ``ctx.progress_values`` holds the reported progress
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import secrets
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import voicevault.colab.remote as remote_pkg
from voicevault.colab.errors import ColabError, ColabUnavailable, RemoteError
from voicevault.config import Config
from voicevault.db import Repository
from voicevault.models import Session
from voicevault.paths import Paths
from voicevault.pipeline.context import StepContext
from voicevault.pipeline.preprocess import write_speech
from voicevault.timemap import TimeMap

WORKER = Path(remote_pkg.__file__).with_name("vv_worker.py")
CALL_CODE = (
    'import os, sys; sys.path.insert(0, os.environ.get("VV_COLAB_ROOT", "/content/vv")); '
    'import vv_worker; vv_worker.dispatch("{callid}")'
)
PROTOCOL_LINE = re.compile(r"^VV(PROGRESS [0-9.]+|LOG .*|DONE [0-9a-f]+)$")


class LocalColabSession:
    """Stand-in for :class:`voicevault.colab.session.ColabSession` (design §13.4) backed by a directory.

    - ``upload``/``download`` copy files under ``root`` (= the VM's ``/content/vv``); ``upload`` adds
      one ``audit_log`` row like ColabSession (``destination="colab:<name>"``, no sha256 for
      ``kind="secret"``) and is recorded in ``uploads``
    - ``call`` uploads ``io/<callid>.args.json`` and runs the same exec code as ColabSession in a
      subprocess with ``VV_COLAB_ROOT=root``. Every stdout line is kept in ``outputs`` (what the
      Colab CLI history would store); ``VVPROGRESS`` goes to ``progress``. ``ok: false`` raises
      RemoteError with ColabSession's message
    - ``force_fake=True`` adds ``"fake": True`` to every call (e.g. a real pipeline name with the fake
      worker, to test the HF token path); ``env`` adds environment variables for the worker
    - ``before_call`` / ``after_call``: ``{func: callable(vm, args[, result])}`` hooks, e.g. to inspect
      or tamper with remote files; ``fail_calls``: ``{func: exception}`` raised instead of running
    - ``memo()`` is a live set (like ColabSession)
    """

    def __init__(
        self,
        root: Path,
        *,
        repo: Repository | None = None,
        name: str = "voicevault-0000test",
        accelerator: str = "T4",
        force_fake: bool = False,
        env: dict[str, str] | None = None,
        cfg: Config | None = None,
        paths: Paths | None = None,
    ) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "io").mkdir(exist_ok=True)
        shutil.copy2(WORKER, self.root / "vv_worker.py")
        self.repo = repo
        self.name = name
        self.accelerator = accelerator
        self.gpu = "fake"
        self.force_fake = force_fake
        self.env = dict(env or {})
        self.cfg = cfg
        self.paths = paths
        self.uploads: list[dict[str, Any]] = []
        self.calls: list[tuple[str, dict]] = []
        self.outputs: list[str] = []
        self.before_call: dict[str, Callable[..., None]] = {}
        self.after_call: dict[str, Callable[..., None]] = {}
        self.fail_calls: dict[str, BaseException] = {}
        self._memo: set[str] = set()

    # --- ColabSession surface ------------------------------------------------------------------
    def memo(self) -> set[str]:
        return self._memo

    def remote(self, remote_rel: str) -> Path:
        rel = Path(remote_rel)
        assert not rel.is_absolute() and ".." not in rel.parts, remote_rel
        return self.root / rel

    def upload(self, local: Path, remote_rel: str, *, session_id: str | None, kind: str) -> None:
        local = Path(local)
        data = local.read_bytes()
        dest = self.remote(remote_rel)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        digest = None if kind == "secret" else hashlib.sha256(data).hexdigest()
        self.uploads.append(
            {"remote": remote_rel, "kind": kind, "session_id": session_id, "bytes": len(data), "local": str(local)}
        )
        if self.repo is not None:
            self.repo.add_audit(
                kind=kind, destination=f"colab:{self.name}", session_id=session_id, bytes=len(data), sha256=digest
            )

    def download(self, remote_rel: str, local: Path) -> None:
        src = self.remote(remote_rel)
        if not src.is_file():
            raise ColabError(f"Colab の VM からファイルを受け取れませんでした: {remote_rel}")
        local = Path(local)
        local.parent.mkdir(parents=True, exist_ok=True)
        tmp = local.with_name(f".{local.name}.part")
        shutil.copyfile(src, tmp)
        os.replace(tmp, local)

    def call(
        self,
        func: str,
        args: dict,
        *,
        progress: Callable[[float], None] | None = None,
        timeout: float | None = None,
        session_id: str | None = None,
    ) -> dict:
        args = dict(args)
        if self.force_fake:
            args["fake"] = True
        self.calls.append((func, args))
        if func in self.before_call:
            self.before_call[func](self, args)
        if func in self.fail_calls:
            raise self.fail_calls[func]
        callid = secrets.token_hex(6)
        (self.root / "io" / f"{callid}.args.json").write_text(
            json.dumps({"func": func, "args": args}, ensure_ascii=False), encoding="utf-8"
        )
        env = dict(os.environ, VV_COLAB_ROOT=str(self.root), **self.env)
        proc = subprocess.Popen(
            [sys.executable, "-c", CALL_CODE.format(callid=callid)],
            cwd=str(self.root),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        try:
            out, err = proc.communicate(timeout=timeout or 120)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            raise ColabError(f"Colab の VM 上の処理（{func}）が時間内に終わりませんでした") from None
        for line in out.splitlines():
            self.outputs.append(line)
            if line.startswith("VVPROGRESS ") and progress is not None:
                progress(min(1.0, max(0.0, float(line.split()[1]))))
        result_path = self.root / "io" / f"{callid}.result.json"
        if not result_path.is_file():
            raise ColabError(f"Colab の VM 上の処理（{func}）が結果を返しませんでした: {err[-2000:]}")
        data = json.loads(result_path.read_text(encoding="utf-8"))
        if not data.get("ok"):
            raise RemoteError(
                f"Colab の VM 上でエラーが起きました（{func}）: {data.get('error')}",
                remote_traceback=str(data.get("traceback") or ""),
            )
        result = data.get("result") or {}
        if func in self.after_call:
            self.after_call[func](self, args, result)
        return result

    def close(self) -> None:
        self._memo.clear()

    # --- helpers for tests -----------------------------------------------------------------------
    def funcs(self) -> list[str]:
        return [f for f, _ in self.calls]

    def stdout_text(self) -> str:
        return "\n".join(self.outputs)

    def non_protocol_lines(self) -> list[str]:
        """Output lines other than ``VVPROGRESS`` / ``VVLOG`` / ``VVDONE`` (should be none)."""
        return [ln for ln in self.outputs if not PROTOCOL_LINE.match(ln)]

    def remote_files(self) -> list[str]:
        return sorted(p.relative_to(self.root).as_posix() for p in self.root.rglob("*") if p.is_file())


@pytest.fixture
def make_colab_vm(tmp_path: Path, repo: Repository, cfg: Config, paths: Paths) -> Callable[..., LocalColabSession]:
    """``make_colab_vm(**kwargs)`` -> a new LocalColabSession with its own VM root."""
    count = [0]

    def _make(**kwargs: Any) -> LocalColabSession:
        count[0] += 1
        kwargs.setdefault("repo", repo)
        kwargs.setdefault("name", f"voicevault-{count[0]:08x}")
        kwargs.setdefault("cfg", cfg)
        kwargs.setdefault("paths", paths)
        return LocalColabSession(tmp_path / f"vm{count[0]}" / "content" / "vv", **kwargs)

    return _make


@pytest.fixture
def colab_vm(make_colab_vm: Callable[..., LocalColabSession]) -> LocalColabSession:
    return make_colab_vm()


@pytest.fixture
def preprocessed_session(
    repo: Repository, paths: Paths, make_session, make_wav, speechlike_regions
) -> Callable[..., Session]:
    """``preprocessed_session(seconds=20.0, *, kind="speechlike"|"silence"|"tone", **make_session_kwargs)``.

    Writes the preprocess outputs directly (16 kHz PCM16 ``audio16k.wav``, ``speech16k.wav`` and
    ``timemap.json`` whose speech ranges are the speechlike bursts; none for silence, everything
    for a tone).
    """

    def _make(seconds: float = 20.0, *, kind: str = "speechlike", **kwargs: Any) -> Session:
        session = make_session(repo, paths, seconds=seconds, kind=kind, **kwargs)
        work = paths.work_dir(session.id)
        audio = make_wav(work / "audio16k.wav", seconds, sr=16000, kind=kind, subtype="PCM_16")
        if kind == "speechlike":
            ranges = speechlike_regions(seconds)
        elif kind == "silence":
            ranges = []
        else:
            ranges = [(0, round(seconds * 1000))]
        tm = TimeMap.from_speech_ranges(ranges)
        write_speech(audio, work / "speech16k.wav", tm)
        tm.save(work / "timemap.json")
        return repo.get_session(session.id) or session

    return _make


@pytest.fixture
def colab_ctx(repo: Repository, paths: Paths, cfg: Config) -> Callable[..., StepContext]:
    """``colab_ctx(session, vm=None)`` -> StepContext whose ``colab()`` returns ``vm`` (None: ColabUnavailable)."""

    def _make(session: Session, vm: LocalColabSession | None = None) -> StepContext:
        values: list[float] = []
        opened: list[int] = []

        def get_vm() -> Any:
            opened.append(1)
            if vm is None:
                raise ColabUnavailable("テスト: Colab は使えません")
            return vm

        ctx = StepContext(
            session=repo.get_session(session.id) or session,
            repo=repo,
            paths=paths,
            config=cfg,
            log=logging.getLogger("voicevault.test.colab"),
            progress=values.append,
            colab=get_vm,
        )
        ctx.progress_values = values  # type: ignore[attr-defined]
        ctx.colab_opened = opened  # type: ignore[attr-defined]
        return ctx

    return _make
