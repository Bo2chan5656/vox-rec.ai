"""Thin wrapper around the official Colab CLI (``colab``), run as a subprocess (design §13.4).

Owner: G1.

Failures raise ``ColabError``; allocation failures (503, TooManyAssignments, no quota / compute
units) and a missing CLI raise ``ColabUnavailable``; a CLI waiting for login raises
``ColabAuthRequired``.

Facts about ``google-colab-cli`` 0.8 this module relies on (read from its source):

- ``--config PATH`` (global, before the subcommand) is the session state file. VoiceVault uses
  ``run/colab-cli-sessions.json`` so its VMs never mix with the user's own sessions.
- ``stdin`` is always ``/dev/null``: a CLI without a stored login prints an
  ``accounts.google.com`` URL and waits for ``Enter the authorization code:``.
- ``new`` prints ``[colab] Session READY.`` on success. A refused assignment prints
  ``Allocation refused`` (412, TooManyAssignments) or ``Backend rejected accelerator`` (400, no
  quota), both exit 1; a 503 escapes as a traceback ending in ``ColabRequestError: ... Service
  Unavailable`` (the CLI has already retried 502/503/504 internally).
- ``upload`` / ``download`` exit 1 with ``[colab] Upload failed: ...`` / ``[colab] Download
  failed: ...``; relative remote paths resolve from the VM's ``/`` (callers pass absolute paths).
- ``exec`` exits 0 even when the remote code raises (the traceback goes to stderr); every code
  block and its outputs are appended to ``~/.config/colab-cli/history/<name>.jsonl``.
- ``stop`` exits 0 and prints ``[colab] Session '<name>' not found.`` for an unknown name.
- ``sessions`` prints ``[<name>] <endpoint> | Hardware: ... | Shape: ... | Variant: ...`` per
  server assignment (``[?]`` for assignments this state file does not know) or ``[colab] No
  active sessions found on server.``.
- ``usage`` prints ``Current balance: 600.00 compute units`` / ``Usage rate: 0.00/hr`` /
  ``Active assignments: 0``.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from voicevault.colab.errors import ColabAuthRequired, ColabError, ColabUnavailable
from voicevault.config import Config
from voicevault.paths import Paths
from voicevault.system import which

log = logging.getLogger(__name__)

STATE_FILE_NAME = "colab-cli-sessions.json"
DEFAULT_HISTORY_DIR = Path("~/.config/colab-cli/history")

AUTH_MESSAGE = "Colab CLI にログインしていません。ターミナルで `colab usage` を実行してログインしてください。"

# Lower-cased substrings (matched against whitespace-normalised stdout+stderr).
_AUTH_MARKERS = (
    "accounts.google.com",
    "authorization code",
    "please supply either code or authorization_response",
    "no valid default credentials found",
    "invalid_grant",
)
_ALLOCATION_MARKERS = (
    "service unavailable",
    "bad gateway",
    "gateway timeout",
    "too many requests",
    "toomanyassignments",
    "allocation refused",
    "backend rejected accelerator",
    "quota",
    "compute units",
    "readtimeout",
)
_SESSION_LINE = re.compile(r"^\[(?P<name>[^\]]+)\]\s+\S+\s+\|\s*Hardware:")
_BALANCE = re.compile(r"Current balance:\s*(-?[\d.,]+)")
_RATE = re.compile(r"Usage rate:\s*(-?[\d.,]+)")
_ACTIVE = re.compile(r"Active assignments:\s*(\d+)")
_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


@dataclass
class CliResult:
    returncode: int
    stdout: str
    stderr: str

    @property
    def output(self) -> str:
        return f"{self.stdout}\n{self.stderr}"


def _normalised(text: str) -> str:
    """Lower-case and collapse whitespace (rich tracebacks wrap long lines)."""
    return " ".join(text.split()).lower()


def is_auth_prompt(text: str) -> bool:
    norm = _normalised(text)
    return any(m in norm for m in _AUTH_MARKERS)


def is_allocation_failure(text: str) -> bool:
    norm = _normalised(text)
    return any(m in norm for m in _ALLOCATION_MARKERS) or bool(re.search(r"\b(?:412|429|503)\b", norm))


def _tail(text: str, limit: int = 300) -> str:
    """Last meaningful line(s) of CLI output for an error message (paths and status only)."""
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if not lines:
        return ""
    tail = lines[-1]
    return tail if len(tail) <= limit else tail[: limit - 1] + "…"


def _to_float(value: str) -> float | None:
    try:
        return float(value.replace(",", ""))
    except ValueError:
        return None


class ColabCLI:
    """Runs ``colab --config <run>/colab-cli-sessions.json <command> ...``.

    ``history_dir`` (default ``~/.config/colab-cli/history``) is where the CLI keeps its per-session
    history; tests point it at the fake CLI's history directory.
    """

    def __init__(self, cfg: Config, paths: Paths, *, history_dir: Path | None = None) -> None:
        """CLI session state lives in ``paths.run / "colab-cli-sessions.json"``."""
        self.cfg = cfg
        self.paths = paths
        self.state_file = paths.run / STATE_FILE_NAME
        self.history_dir = Path(history_dir) if history_dir is not None else DEFAULT_HISTORY_DIR.expanduser()

    # --- binary --------------------------------------------------------------------------------
    def binary(self) -> str | None:
        """Path of the CLI binary, or None if not found.

        ``colab.cli`` may be a path (``~`` allowed) or a bare name, looked up on ``PATH``, Homebrew's
        bin directories and ``~/.local/bin`` (launchd's ``PATH`` lacks the latter).
        """
        configured = (self.cfg.colab.cli or "colab").strip()
        expanded = os.path.expanduser(configured)
        if os.sep in expanded:
            return expanded if os.path.isfile(expanded) and os.access(expanded, os.X_OK) else None
        found = which(expanded) or shutil.which(expanded)
        if found:
            return found
        cand = Path.home() / ".local" / "bin" / expanded
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
        return None

    def _argv(self, *args: str) -> list[str]:
        exe = self.binary()
        if exe is None:
            raise ColabUnavailable(
                f"Colab CLI（{self.cfg.colab.cli}）が見つかりません。`uv tool install google-colab-cli` で"
                "インストールするか、設定の colab.cli に colab コマンドのパスを書いてください。"
            )
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        return [exe, "--config", str(self.state_file), *args]

    @staticmethod
    def _env() -> dict[str, str]:
        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"  # stream exec output line by line
        env["COLUMNS"] = "250"  # rich tracebacks: fewer wrapped lines
        env["NO_COLOR"] = "1"
        env["TERM"] = "dumb"
        return env

    def _run(self, *args: str, timeout: float | None = None) -> CliResult:
        argv = self._argv(*args)
        timeout = self.cfg.colab.command_timeout_seconds if timeout is None else timeout
        start = time.monotonic()
        log.debug("colab %s", " ".join(_describe(args)))
        try:
            proc = subprocess.Popen(
                argv,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=self._env(),
                start_new_session=True,
            )
        except OSError as e:
            raise ColabUnavailable(f"Colab CLI を起動できませんでした（{e.strerror or e}）") from None
        try:
            out, err = proc.communicate(timeout=timeout if timeout and timeout > 0 else None)
        except subprocess.TimeoutExpired:
            _kill_group(proc)
            try:
                out, err = proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                out, err = "", ""
            if is_auth_prompt((out or "") + (err or "")):
                raise ColabAuthRequired(AUTH_MESSAGE) from None
            raise ColabError(
                f"Colab CLI の {args[0]} が {timeout:.0f} 秒以内に終わりませんでした"
                "（ネットワークか Colab の状態を確認してください）"
            ) from None
        except BaseException:
            _kill_group(proc)
            proc.wait()
            raise
        proc_stdout, proc_stderr = out, err
        res = CliResult(proc.returncode, proc_stdout or "", proc_stderr or "")
        log.debug("colab %s -> exit %d (%.1fs)", args[0], res.returncode, time.monotonic() - start)
        return res

    def _fail(self, command: str, res: CliResult, *, allocation: bool = False) -> ColabError:
        """The exception for a failed command (auth / allocation / other)."""
        text = res.output
        if is_auth_prompt(text):
            return ColabAuthRequired(AUTH_MESSAGE)
        detail = _tail(res.stderr) or _tail(res.stdout)
        if allocation and is_allocation_failure(text):
            return ColabUnavailable(
                f"Colab の VM を借りられませんでした（GPU が空いていないか、利用枠・コンピューティング ユニットが"
                f"足りません）: {detail}"
            )
        suffix = f": {detail}" if detail else ""
        return ColabError(f"Colab CLI の {command} に失敗しました（終了コード {res.returncode}）{suffix}")

    # --- account / server ----------------------------------------------------------------------
    def usage(self, *, timeout: float | None = None) -> dict:
        """``{"balance": float | None, "rate": float | None, "active": int | None}``.

        ``timeout`` defaults to ``colab.command_timeout_seconds``.
        """
        res = self._run("usage", timeout=timeout)
        if res.returncode != 0 or is_auth_prompt(res.output):
            raise self._fail("usage", res)
        out = res.stdout
        m_bal, m_rate, m_act = _BALANCE.search(out), _RATE.search(out), _ACTIVE.search(out)
        return {
            "balance": _to_float(m_bal.group(1)) if m_bal else None,
            "rate": _to_float(m_rate.group(1)) if m_rate else None,
            "active": int(m_act.group(1)) if m_act else None,
        }

    def sessions(self) -> list[str]:
        """Names of the sessions (VMs) running on the server.

        Only sessions known to VoiceVault's state file have a name; anonymous ``[?]`` assignments
        (e.g. the user's own VMs) are not returned.
        """
        res = self._run("sessions")
        if res.returncode != 0 or is_auth_prompt(res.output):
            raise self._fail("sessions", res)
        names: list[str] = []
        for line in res.stdout.splitlines():
            m = _SESSION_LINE.match(line.strip())
            if m and m.group("name") != "?" and m.group("name") not in names:
                names.append(m.group("name"))
        return names

    # --- one VM --------------------------------------------------------------------------------
    def new(self, name: str, accelerator: str | None) -> None:
        _check_name(name)
        args = ["new", "-s", name]
        if accelerator:
            args += ["--gpu", accelerator]
        res = self._run(*args)
        if res.returncode != 0 or "Session READY." not in res.stdout:
            raise self._fail("new", res, allocation=True)

    def upload(self, name: str, local: Path, remote: str) -> None:
        _check_name(name)
        res = self._run("upload", "-s", name, str(local), remote)
        if res.returncode != 0 or "Uploaded" not in res.stdout:
            raise self._fail("upload", res)

    def download(self, name: str, remote: str, local: Path) -> None:
        _check_name(name)
        res = self._run("download", "-s", name, remote, str(local))
        if res.returncode != 0 or "Download failed" in res.output:
            raise self._fail("download", res)

    def exec_code(
        self,
        name: str,
        code: str,
        *,
        timeout: float,
        on_line: Callable[[str], None] | None = None,
    ) -> CliResult:
        """Run ``code`` on the VM; each stdout line (without newline) is passed to ``on_line``.

        The code goes through a 0600 temporary ``.py`` file (``exec -f``), never the command line.
        ``timeout`` (seconds, ``<= 0`` = none) covers the whole call; on expiry the CLI is killed
        and ColabError is raised. A remote exception does not fail this call (the CLI exits 0):
        callers decide success from files the code writes.
        """
        _check_name(name)
        fd, code_path = tempfile.mkstemp(prefix="vv-exec-", suffix=".py")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(code)
            argv = self._argv("exec", "-s", name, "--timeout", "0", "-f", code_path)
            log.debug("colab exec -s %s (%d bytes of code)", name, len(code.encode("utf-8")))
            return self._exec(argv, name, timeout, on_line)
        finally:
            try:
                os.unlink(code_path)
            except FileNotFoundError:
                pass

    def _exec(self, argv: list[str], name: str, timeout: float, on_line: Callable[[str], None] | None) -> CliResult:
        start = time.monotonic()
        try:
            proc = subprocess.Popen(
                argv,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=self._env(),
                start_new_session=True,  # so a timeout can kill the whole process group
            )
        except OSError as e:
            raise ColabUnavailable(f"Colab CLI を起動できませんでした（{e.strerror or e}）") from None

        timed_out = threading.Event()

        def kill() -> None:
            timed_out.set()
            _kill_group(proc)

        timer = threading.Timer(timeout, kill) if timeout and timeout > 0 else None
        stderr_chunks: list[str] = []
        err_thread = threading.Thread(target=_drain, args=(proc.stderr, stderr_chunks), daemon=True)
        err_thread.start()
        stdout_lines: list[str] = []
        if timer:
            timer.daemon = True
            timer.start()
        try:
            assert proc.stdout is not None
            for raw in proc.stdout:
                line = raw.rstrip("\r\n")
                stdout_lines.append(line)
                if on_line is not None:
                    on_line(line)
            proc.wait()
        except BaseException:
            _kill_group(proc)
            proc.wait()
            raise
        finally:
            if timer:
                timer.cancel()
            err_thread.join(timeout=5)
        res = CliResult(proc.returncode, "\n".join(stdout_lines), "".join(stderr_chunks))
        log.debug("colab exec -s %s -> exit %d (%.1fs)", name, res.returncode, time.monotonic() - start)
        if timed_out.is_set():
            if is_auth_prompt(res.output):
                raise ColabAuthRequired(AUTH_MESSAGE)
            raise ColabError(f"Colab での処理が {timeout:.0f} 秒以内に終わりませんでした（打ち切りました）")
        if res.returncode != 0:
            raise self._fail("exec", res)
        return res

    def stop(self, name: str) -> bool:
        """Stop (unassign) the VM. Returns False if the CLI did not know the session (already gone)."""
        _check_name(name)
        res = self._run("stop", "-s", name)
        if res.returncode != 0:
            raise self._fail("stop", res)
        if "Session terminated." in res.stdout:
            return True
        if "not found" in res.stdout:
            return False
        raise self._fail("stop", res)

    def purge_history(self, name: str) -> None:
        """Delete ``<history_dir>/<name>.jsonl`` (the CLI's plain-text log of exec code and outputs)."""
        _check_name(name)
        path = self.history_dir / f"{name}.jsonl"
        try:
            path.unlink()
            log.debug("purged Colab CLI history for %s", name)
        except FileNotFoundError:
            pass


def _check_name(name: str) -> None:
    if not _SAFE_NAME.match(name or ""):
        raise ValueError(f"invalid Colab session name: {name!r}")


def _describe(args: tuple[str, ...]) -> list[str]:
    """Command + session name only (no local/remote paths or code) for DEBUG logs."""
    out = [args[0]]
    if "-s" in args:
        i = args.index("-s")
        out += args[i : i + 2]
    return out


def _drain(stream, sink: list[str]) -> None:  # type: ignore[no-untyped-def]
    try:
        for chunk in stream:
            sink.append(chunk)
    except (OSError, ValueError):
        pass


def _kill_group(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        try:
            proc.kill()
        except ProcessLookupError:
            pass
