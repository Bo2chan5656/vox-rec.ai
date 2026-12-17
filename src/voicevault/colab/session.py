"""One rented Colab VM (:class:`ColabSession`) and the per-run pool (:class:`ColabPool`) (design §13.4).

Owner: G1.

Remote layout (absolute paths only: the CLI resolves relative upload/download paths from ``/``)::

    /content/vv/vv_worker.py          # uploaded by open()
    /content/vv/io/<callid>.args.json # call() arguments
    /content/vv/io/<callid>.result.json
    /content/vv/<anything else>       # files sent with upload(local, remote_rel, ...)

The CLI's contents API does not create parent directories, so :meth:`ColabSession.upload` creates
missing remote directories first (one small ``exec`` per new directory; paths only, no data).

``run/colab.json`` (``{"name", "accelerator", "opened_at", "pid"}``) exists while a VM may be
rented, so a crashed run's VM is stopped by the next :func:`cleanup_orphans`.

Usage history (design §15, :mod:`voicevault.colab.usage`): a ``colab_vm`` row and a ``colab usage``
snapshot right after ``new`` succeeds, closed_at/status (+ balance after a successful stop) in
:meth:`ColabSession.close`, one ``colab_call`` row per :meth:`ColabSession.call`, and
``orphan_stopped`` for VMs stopped by :func:`cleanup_orphans`. Recording never raises.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import secrets
import tempfile
import time
from collections.abc import Callable
from contextlib import ExitStack
from importlib import resources
from pathlib import Path, PurePosixPath

from voicevault.colab import usage as usage_log
from voicevault.colab.cli import ColabCLI
from voicevault.colab.errors import ColabAuthRequired, ColabError, ColabUnavailable, RemoteError
from voicevault.config import Config
from voicevault.db import Repository, open_repo
from voicevault.ids import now_iso
from voicevault.paths import Paths, atomic_write_json

log = logging.getLogger(__name__)

REMOTE_ROOT = "/content/vv"
IO_DIR = "io"
WORKER_REMOTE = "vv_worker.py"
COLAB_JSON = "colab.json"

_CALL_CODE = (
    'import os, sys; sys.path.insert(0, os.environ.get("VV_COLAB_ROOT", "/content/vv")); '
    'import vv_worker; vv_worker.dispatch("{callid}")'
)
_MKDIR_CODE = (
    'import os; root = os.environ.get("VV_COLAB_ROOT", "/content/vv")\n'
    "for rel in {rels}:\n"
    "    os.makedirs(os.path.join(root, rel), exist_ok=True)\n"
    'print("VVMKDIR ok")\n'
)
_SAFE_REL = re.compile(r"^[A-Za-z0-9_.@:+=-]+$")


def colab_json_path(paths: Paths) -> Path:
    return paths.run / COLAB_JSON


def _read_colab_json(paths: Paths) -> dict | None:
    try:
        data = json.loads(colab_json_path(paths).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _remove_colab_json(paths: Paths, name: str | None = None) -> None:
    """Remove run/colab.json (only if it names ``name``, when given)."""
    if name is not None:
        data = _read_colab_json(paths)
        if data is not None and data.get("name") != name:
            return
    try:
        colab_json_path(paths).unlink()
    except FileNotFoundError:
        pass


def _pid_alive(pid: object) -> bool:
    if not isinstance(pid, int) or pid <= 0 or pid == os.getpid():
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def remote_path(remote_rel: str) -> str:
    """``REMOTE_ROOT/<remote_rel>`` after checking ``remote_rel`` is a plain relative path."""
    parts = (remote_rel or "").split("/")
    if not remote_rel or any(p in ("", ".", "..") or not _SAFE_REL.match(p) for p in parts):
        raise ValueError(f"invalid remote path: {remote_rel!r}")
    return f"{REMOTE_ROOT}/{remote_rel}"


def default_worker_path() -> Path:
    """Path of ``voicevault/colab/remote/vv_worker.py`` in the installed package."""
    return Path(str(resources.files("voicevault.colab.remote").joinpath("vv_worker.py")))


def _sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def new_vm_name(prefix: str) -> str:
    return f"{prefix}-{secrets.token_hex(4)}"


class ColabSession:
    """One Colab VM rented through the CLI.

    Extra keyword arguments (beyond design §13.4), mainly for tests:

    - ``worker_path``: local file uploaded as ``vv_worker.py`` (default: the packaged worker)
    - ``sleep``: used for the back-off between allocation rounds (default ``time.sleep``)
    - ``name``: VM name (default ``<session_prefix>-<8 hex>``)
    """

    name: str
    accelerator: str

    def __init__(
        self,
        cfg: Config,
        paths: Paths,
        *,
        cli: ColabCLI | None = None,
        worker_path: Path | None = None,
        sleep: Callable[[float], None] = time.sleep,
        name: str | None = None,
    ) -> None:
        self.cfg = cfg
        self.paths = paths
        self.cli = cli or ColabCLI(cfg, paths)
        self.worker_path = Path(worker_path) if worker_path is not None else None
        self.sleep = sleep
        self.name = name or new_vm_name(cfg.colab.session_prefix)
        self.accelerator = ""
        self.opened_at: str | None = None
        self.gpu: str | None = None
        self._open = False
        self._allocated = False  # `new` may have created a VM -> close() must stop it
        self._memo: set[str] = set()
        self._remote_dirs: set[str] = set()
        self._repo: Repository | None = None

    @property
    def is_open(self) -> bool:
        return self._open

    # --- lifecycle -----------------------------------------------------------------------------
    def open(self) -> ColabSession:
        """Stop orphans -> allocate (accelerators x allocate_rounds) -> send vv_worker.py -> ping.

        Writes the VM name to ``run/colab.json``.
        """
        if self._open:
            return self
        try:
            cleanup_orphans(self.cfg, self.paths, cli=self.cli)
        except ColabUnavailable:
            raise
        except ColabError as e:
            log.warning("could not clean up old Colab VMs: %s", e)
        try:
            self._allocate()
            self._open = True
            self._ensure_remote_dirs([IO_DIR])
            worker = self.worker_path or default_worker_path()
            self._upload(worker, WORKER_REMOTE, session_id=None, kind="worker")
            info = self.call("ping", {}, timeout=self.cfg.colab.command_timeout_seconds)
        except BaseException:
            self.close()
            raise
        self.gpu = info.get("gpu") if isinstance(info, dict) else None
        usage_log.note_vm_gpu(self.paths, name=self.name, gpu=self.gpu, repo=self._usage_repo())
        log.info("Colab VM %s ready (accelerator=%s, gpu=%s)", self.name, self.accelerator or "CPU", self.gpu)
        return self

    def _write_colab_json(self, accelerator: str) -> None:
        atomic_write_json(
            colab_json_path(self.paths),
            {"name": self.name, "accelerator": accelerator, "opened_at": self.opened_at, "pid": os.getpid()},
        )

    def _allocate(self) -> None:
        c = self.cfg.colab
        accelerators = list(c.accelerators) or [""]
        rounds = max(1, int(c.allocate_rounds))
        last: ColabUnavailable | None = None
        tried = 0
        self.opened_at = now_iso()
        for rnd in range(rounds):
            if rnd > 0 and c.allocate_backoff_seconds > 0:
                log.info("no Colab GPU available; retrying in %.0fs", c.allocate_backoff_seconds)
                self.sleep(c.allocate_backoff_seconds)
            for acc in accelerators:
                gpu = None if acc.strip().upper() in ("", "CPU", "NONE") else acc.strip()
                tried += 1
                self._write_colab_json(gpu or "CPU")
                self._allocated = True
                attempt_at = now_iso()
                try:
                    self.cli.new(self.name, gpu)
                except ColabAuthRequired:
                    raise
                except ColabUnavailable as e:
                    log.info("Colab allocation failed (%s, round %d/%d): %s", gpu or "CPU", rnd + 1, rounds, e)
                    last = e
                    continue
                self.accelerator = gpu or "CPU"
                # billing may start during `new`: the row starts when the successful attempt started
                usage_log.note_vm_open(
                    self.cfg,
                    self.paths,
                    name=self.name,
                    accelerator=self.accelerator,
                    opened_at=attempt_at,
                    cli=self.cli,
                    repo=self._usage_repo(),
                    timeout=min(usage_log.OPEN_USAGE_TIMEOUT, self.cfg.colab.command_timeout_seconds or 30),
                )
                return
        names = "・".join(a for a in accelerators if a) or "CPU"
        reason = f"（最後のエラー: {last}）" if last else ""
        raise ColabUnavailable(
            f"Colab の VM（{names}）を借りられませんでした（{tried} 回試しました）。"
            f"しばらくしてから自動で再試行します{reason}"
        )

    def close(self) -> None:
        """stop (errors ignored) -> purge CLI history -> remove ``run/colab.json`` -> usage record. Idempotent.

        The usage record (closed_at/status, then a short ``colab usage`` for balance_close after a
        successful stop) comes last and never raises, so it cannot keep the VM from being released.
        """
        was_allocated = self._allocated
        self._open = False
        self._allocated = False
        self._memo.clear()
        self._remote_dirs.clear()
        stopped_ok = True
        try:
            if was_allocated:
                try:
                    self.cli.stop(self.name)
                    log.info("Colab VM %s stopped", self.name)
                except Exception as e:  # noqa: BLE001 - closing must go on
                    stopped_ok = False
                    log.warning("could not stop Colab VM %s: %s", self.name, e)
                if self.cfg.colab.purge_cli_history:
                    try:
                        self.cli.purge_history(self.name)
                    except OSError as e:
                        log.warning("could not delete Colab CLI history for %s: %s", self.name, e)
                if stopped_ok:
                    _remove_colab_json(self.paths, self.name)
                usage_log.note_vm_close(
                    self.cfg,
                    self.paths,
                    name=self.name,
                    stopped=stopped_ok,
                    cli=self.cli,
                    repo=self._usage_repo(),
                    timeout=usage_log.CLOSE_USAGE_TIMEOUT,
                )
        finally:
            if self._repo is not None:
                try:
                    self._repo.close()
                except Exception:  # noqa: BLE001
                    log.debug("closing the repository failed", exc_info=True)
                finally:
                    self._repo = None

    def __enter__(self) -> ColabSession:
        return self.open()

    def __exit__(self, *exc: object) -> None:
        self.close()

    def memo(self) -> set[str]:
        """Preparations already done on this VM (``"asr_ready"``, ``f"parts:{sid}"``, ``f"llm:{model}"``, ...).

        The returned set is live: callers add to it. It is cleared when the VM is closed.
        """
        return self._memo

    # --- files ---------------------------------------------------------------------------------
    def _require_open(self) -> None:
        if not self._open:
            raise ColabError("Colab の VM を借りていません（内部エラー）")

    def _repository(self) -> Repository:
        if self._repo is None:
            self._repo = open_repo(self.paths)
        return self._repo

    def _usage_repo(self) -> Repository | None:
        """The session's repository for usage records, or None (then a short-lived one is tried)."""
        try:
            return self._repository()
        except Exception as e:  # noqa: BLE001 - recording usage must not fail processing
            log.warning("could not open the database for the Colab usage record: %s", e)
            return None

    def _ensure_remote_dirs(self, rels: list[str]) -> None:
        missing = sorted({r for r in rels if r and r not in self._remote_dirs})
        if not missing:
            return
        for r in missing:
            remote_path(r)  # validate
        code = _MKDIR_CODE.format(rels=json.dumps(missing))
        res = self.cli.exec_code(self.name, code, timeout=self.cfg.colab.command_timeout_seconds)
        if "VVMKDIR ok" not in res.stdout:
            raise ColabError("Colab の VM にフォルダーを作れませんでした")
        for r in missing:
            parts = PurePosixPath(r).parts
            for i in range(1, len(parts) + 1):
                self._remote_dirs.add("/".join(parts[:i]))

    def upload(self, local: Path, remote_rel: str, *, session_id: str | None, kind: str) -> None:
        """Upload to ``REMOTE_ROOT/remote_rel`` and add one ``audit_log`` row.

        ``kind="secret"`` rows carry no sha256. A failed upload is still recorded (``detail="failed"``).
        """
        self._require_open()
        self._upload(Path(local), remote_rel, session_id=session_id, kind=kind)

    def _upload(self, local: Path, remote_rel: str, *, session_id: str | None, kind: str, detail: str | None = None):
        remote = remote_path(remote_rel)
        parent = PurePosixPath(remote_rel).parent.as_posix()
        if parent != ".":
            self._ensure_remote_dirs([parent])
        size = local.stat().st_size
        digest = None if kind == "secret" else _sha256(local)
        failed = True
        try:
            self.cli.upload(self.name, local, remote)
            failed = False
        finally:
            note = "failed" if failed else None
            self._repository().add_audit(
                kind=kind,
                destination=f"colab:{self.name}",
                session_id=session_id,
                bytes=size,
                sha256=digest,
                detail="; ".join(x for x in (detail, note) if x) or None,
            )

    def download(self, remote_rel: str, local: Path) -> None:
        """Download to a temp file, then ``os.replace`` onto ``local``."""
        self._require_open()
        local = Path(local)
        local.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=f".{local.name}.", suffix=".part", dir=local.parent)
        os.close(fd)
        try:
            self.cli.download(self.name, remote_path(remote_rel), Path(tmp))
            os.replace(tmp, local)
        except BaseException:
            try:
                os.unlink(tmp)
            except FileNotFoundError:
                pass
            raise

    # --- remote calls --------------------------------------------------------------------------
    def call(
        self,
        func: str,
        args: dict,
        *,
        progress: Callable[[float], None] | None = None,
        timeout: float | None = None,
        session_id: str | None = None,
    ) -> dict:
        """Run ``vv_worker.<func>(args)`` on the VM and return its result (raises RemoteError on failure).

        ``session_id`` (extra keyword) is recorded on the audit row of the uploaded arguments.
        """
        self._require_open()
        started_at = now_iso()
        t0 = time.monotonic()
        ok = False
        try:
            result = self._call(func, args, progress=progress, timeout=timeout, session_id=session_id)
            ok = True
            return result
        finally:
            usage_log.note_call(
                self.paths,
                vm_name=self.name,
                session_id=session_id,
                func=func,
                started_at=started_at,
                seconds=time.monotonic() - t0,
                ok=ok,
                repo=self._usage_repo(),
            )

    def _call(
        self,
        func: str,
        args: dict,
        *,
        progress: Callable[[float], None] | None,
        timeout: float | None,
        session_id: str | None,
    ) -> dict:
        callid = secrets.token_hex(6)
        with ExitStack() as stack:
            tmpdir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="vv-call-")))
            args_file = tmpdir / "args.json"
            fd = os.open(args_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump({"func": func, "args": args}, f, ensure_ascii=False)
            self._upload(
                args_file, f"{IO_DIR}/{callid}.args.json", session_id=session_id, kind="call_args", detail=func
            )

            def on_line(line: str) -> None:
                if line.startswith("VVPROGRESS "):
                    try:
                        value = min(1.0, max(0.0, float(line.split(None, 1)[1])))
                    except (ValueError, IndexError):
                        return
                    if progress is not None:
                        try:
                            progress(value)
                        except Exception:  # noqa: BLE001 - progress reporting must not break the call
                            log.debug("progress callback failed", exc_info=True)
                elif line.startswith("VVLOG "):
                    log.debug("colab %s: %s", func, line[6:][:500])

            code = _CALL_CODE.format(callid=callid)
            limit = self.cfg.colab.exec_timeout_seconds if timeout is None else timeout
            started = time.monotonic()
            res = self.cli.exec_code(self.name, code, timeout=limit, on_line=on_line)
            log.debug("colab call %s took %.1fs", func, time.monotonic() - started)

            result_file = tmpdir / "result.json"
            try:
                self.download(f"{IO_DIR}/{callid}.result.json", result_file)
            except ColabUnavailable:
                raise
            except ColabError:
                if res.stderr.strip():
                    log.debug("colab %s stderr (tail): %s", func, res.stderr.strip()[-2000:])
                raise ColabError(
                    f"Colab の VM 上の処理（{func}）が結果を返しませんでした（途中で止まった可能性があります）"
                ) from None
            try:
                data = json.loads(result_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                raise ColabError(f"Colab の VM 上の処理（{func}）の結果を読めませんでした") from None
        if not isinstance(data, dict) or "ok" not in data:
            raise ColabError(f"Colab の VM 上の処理（{func}）の結果の形式が正しくありません")
        if not data.get("ok"):
            error = str(data.get("error") or "不明なエラー")[:500]
            raise RemoteError(
                f"Colab の VM 上でエラーが起きました（{func}）: {error}",
                remote_traceback=str(data.get("traceback") or ""),
            )
        result = data.get("result")
        return result if isinstance(result, dict) else {}


class ColabPool:
    """One per runner invocation. The VM is rented on the first :meth:`get`.

    After a ``ColabUnavailable`` the same exception is raised by every later :meth:`get` of this
    pool (no new allocation attempts during this run). ``session_kwargs`` are passed to
    :class:`ColabSession` (e.g. ``worker_path``, ``sleep`` in tests).
    """

    def __init__(self, cfg: Config, paths: Paths, *, cli: ColabCLI | None = None, **session_kwargs: object) -> None:
        self.cfg = cfg
        self.paths = paths
        self.cli = cli
        self.session_kwargs = session_kwargs
        self.session: ColabSession | None = None
        self.error: ColabUnavailable | None = None
        self.used = False  # a VM was rented at some point during this run

    @property
    def active(self) -> bool:
        return self.session is not None and self.session.is_open

    def get(self) -> ColabSession:
        """May raise ColabUnavailable; after one failure, keeps raising it for the rest of the run."""
        if self.error is not None:
            raise self.error
        if self.session is not None and self.session.is_open:
            return self.session
        session = ColabSession(self.cfg, self.paths, cli=self.cli, **self.session_kwargs)  # type: ignore[arg-type]
        try:
            session.open()
        except ColabUnavailable as e:
            self.error = e
            raise
        self.session = session
        self.used = True
        return session

    def close(self) -> None:
        session, self.session = self.session, None
        if session is not None:
            session.close()


def cleanup_orphans(cfg: Config, paths: Paths, *, cli: ColabCLI | None = None) -> list[str]:
    """Stop running VMs with our prefix and any VM left in ``run/colab.json``. Returns the names stopped.

    A VM recorded in ``run/colab.json`` by another live process (e.g. a runner that is using it) is
    left alone. VMs with other names (the user's own) are never touched.
    """
    cli = cli or ColabCLI(cfg, paths)
    prefix = f"{cfg.colab.session_prefix}-"
    leftover = _read_colab_json(paths)
    leftover_name = leftover.get("name") if leftover else None
    if not isinstance(leftover_name, str) or not leftover_name:
        leftover_name = None
    in_use = leftover_name if leftover_name and _pid_alive(leftover.get("pid") if leftover else None) else None

    candidates = [n for n in cli.sessions() if n.startswith(prefix)]
    if leftover_name and leftover_name not in candidates:
        candidates.append(leftover_name)
    stopped: list[str] = []
    failed: set[str] = set()
    for name in candidates:
        if name == in_use:
            log.debug("Colab VM %s is in use by pid %s; not stopping it", name, leftover.get("pid"))
            continue
        try:
            if cli.stop(name):
                stopped.append(name)
        except ColabUnavailable:
            raise
        except (ColabError, ValueError) as e:
            log.warning("could not stop Colab VM %s: %s", name, e)
            failed.add(name)
            continue
        if cfg.colab.purge_cli_history:
            try:
                cli.purge_history(name)
            except (OSError, ValueError):
                pass
        if name == leftover_name:
            _remove_colab_json(paths, name)
    if stopped:
        log.info("stopped %d leftover Colab VM(s): %s", len(stopped), ", ".join(stopped))
    usage_log.note_orphans(paths, stopped=stopped, on_server=failed | ({in_use} if in_use else set()), in_use=in_use)
    return stopped
