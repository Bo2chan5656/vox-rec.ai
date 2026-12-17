"""Stopping processing (design §14): ``voicevault stop``, the web UI's 「停止」 button.

:func:`request_stop` finds the runner from ``run/runner.json`` (trusted only while somebody holds
``run/runner.lock`` and the pid is alive), sends it SIGTERM (the runner cancels the job in progress,
returns the Colab VM and releases the lock), falls back to SIGKILL after ``timeout`` seconds, and
then — holding the runner lock itself, so no runner can be executing anything — cancels what is left
and stops a Colab VM still named in ``run/colab.json``.

A runner busy with *another* session is left alone; only this session's queued jobs are cancelled
in the DB (the runner re-reads the job state before each step and ``mark_running`` refuses a
cancelled job).
"""

from __future__ import annotations

import fcntl
import logging
import os
import signal
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING

from voicevault.db import Repository, open_repo
from voicevault.jobs import queue
from voicevault.jobs.runner import read_runner_json
from voicevault.paths import Paths
from voicevault.qa.service import MSG_STOPPED as QA_STOPPED

if TYPE_CHECKING:
    from voicevault.config import Config

log = logging.getLogger("voicevault.jobs.control")

KILL_WAIT_SECONDS = 5.0
POLL_SECONDS = 0.1


@dataclass
class StopResult:
    stopped_runner: bool = False  # a runner working on the target was stopped (SIGTERM, or SIGKILL as a last resort)
    cancelled_jobs: int = 0  # jobs that became ``cancelled`` because of this request
    colab_stopped: list[str] = field(default_factory=list)  # Colab VMs stopped afterwards
    message: str = ""  # Japanese, for the CLI and the web UI
    killed: bool = False  # the runner ignored SIGTERM and had to be killed

    def to_dict(self) -> dict:
        return asdict(self)


# --- runner lock / process helpers -------------------------------------------------------------


def _try_lock(paths: Paths) -> int | None:
    """Take ``run/runner.lock`` without blocking; the fd (keep it to hold the lock) or None."""
    paths.run.mkdir(parents=True, exist_ok=True)
    fd = os.open(paths.runner_lock, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        return None
    return fd


def _unlock(fd: int | None) -> None:
    if fd is None:
        return
    try:
        fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def live_runner(paths: Paths) -> dict | None:
    """``run/runner.json`` of the runner that is running now, or None.

    Trusted only if the runner lock is held by someone and the recorded pid is alive (a file left by
    a killed runner, or a reused pid without the lock, is ignored). Our own pid is never returned.
    """
    info = read_runner_json(paths)
    if info is None:
        return None
    pid = info.get("pid")
    if not isinstance(pid, int) or pid <= 1 or pid == os.getpid() or not _pid_alive(pid):
        return None
    fd = _try_lock(paths)
    if fd is not None:  # nobody holds the lock: the file is stale
        _unlock(fd)
        return None
    return info


def _wait_for_lock(paths: Paths, timeout: float, sleep: Callable[[float], None]) -> int | None:
    deadline = time.monotonic() + max(0.0, timeout)
    while True:
        fd = _try_lock(paths)
        if fd is not None:
            return fd
        if time.monotonic() >= deadline:
            return None
        sleep(POLL_SECONDS)


def _kill_hard(pid: int) -> None:
    """SIGKILL the runner: its whole process group when it leads one of its own (the detached
    background runner does: ``start_new_session``), so whisper-cli / ffmpeg children die too.
    Never our own group (the UI or the CLI that asked)."""
    try:
        pgid = os.getpgid(pid)
    except ProcessLookupError:
        return
    try:
        if pgid == pid and pgid != os.getpgid(0):
            os.killpg(pgid, signal.SIGKILL)
        else:
            os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def _runner_on_session(repo: Repository, info: dict, session_id: str) -> bool:
    """Whether the live runner works on ``session_id`` (runner.json, or a running row: with a live
    runner holding the lock, a running row is the one it is executing — it reset stale ones)."""
    if info.get("session_id") == session_id:
        return True
    return any(j.state.value == "running" for j in repo.list_jobs(session_id))


def _cancelled_ids(repo: Repository, session_id: str | None) -> set[int]:
    sql = "SELECT id FROM jobs WHERE state = 'cancelled'"
    params: tuple = ()
    if session_id is not None:
        sql += " AND session_id = ?"
        params = (session_id,)
    return {r["id"] for r in repo.conn.execute(sql, params)}


def _cleanup_colab(cfg: Config, paths: Paths) -> tuple[list[str], str | None]:
    """Stop a VM left in ``run/colab.json`` (and other VoiceVault VMs). Returns (names, error)."""
    from voicevault.colab import session as colab_session

    if not colab_session.colab_json_path(paths).exists():
        return [], None
    try:
        return colab_session.cleanup_orphans(cfg, paths), None
    except Exception as e:  # noqa: BLE001 - report it; the next run's clean-up tries again
        log.warning("colab clean-up after stop failed: %s", e)
        return [], str(e).strip().splitlines()[0] if str(e).strip() else type(e).__name__


# --- request_stop ---------------------------------------------------------------------------------


def request_stop(
    cfg: Config,
    *,
    session_id: str | None = None,
    timeout: float = 15.0,
    sleep: Callable[[float], None] = time.sleep,
) -> StopResult:
    """Stop processing: the runner's current work (``session_id=None``) or one session's work.

    Raises ``LookupError`` if ``session_id`` does not exist. May block up to ``timeout`` (+5 s).
    """
    paths = Paths.from_config(cfg).ensure()
    result = StopResult()
    repo = open_repo(paths)
    fd: int | None = None
    try:
        if session_id is not None and repo.get_session(session_id) is None:
            raise LookupError(f"session not found: {session_id}")
        before = _cancelled_ids(repo, session_id)
        stale_info = False

        info = live_runner(paths)
        target = info is not None and (session_id is None or _runner_on_session(repo, info, session_id))
        if not target and session_id is not None:
            # The runner (if any) is elsewhere: cancel this session's queued work right away. A job the
            # runner has just picked is refused by mark_running; one it has just started shows up below.
            queue.cancel_session_jobs(repo, session_id, include_running=False)
            info = live_runner(paths)
            target = info is not None and _runner_on_session(repo, info, session_id)

        if target:
            assert info is not None
            pid = int(info["pid"])
            log.info("stop: SIGTERM to runner pid %d (session %s)", pid, info.get("session_id"))
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            fd = _wait_for_lock(paths, timeout, sleep)
            if fd is None:
                log.warning("stop: runner pid %d did not stop within %.0fs; killing it", pid, timeout)
                _kill_hard(pid)
                result.killed = True
                fd = _wait_for_lock(paths, KILL_WAIT_SECONDS, sleep)
            result.stopped_runner = fd is not None
        else:
            fd = _try_lock(paths)
            if fd is None and read_runner_json(paths) is None:
                # a runner holds the lock but did not say what it is doing (e.g. it is just starting)
                stale_info = session_id is None or _runner_on_session(repo, {}, session_id)

        colab_error: str | None = None
        if fd is not None:  # no runner can be executing anything now
            if session_id is not None:
                queue.cancel_session_jobs(repo, session_id)  # incl. a running row left by a killed runner
            else:
                queue.cancel_running_jobs(repo)
            # a question left running by a killed runner (design §17)
            repo.cancel_running_questions(session_id, error=QA_STOPPED)
            result.colab_stopped, colab_error = _cleanup_colab(cfg, paths)

        result.cancelled_jobs = len(_cancelled_ids(repo, session_id) - before)
        result.message = _message(result, session_id, fd is not None or not target, colab_error, stale_info)
        log.info(
            "stop: session=%s runner_stopped=%s cancelled=%d colab=%s",
            session_id,
            result.stopped_runner,
            result.cancelled_jobs,
            result.colab_stopped,
        )
        return result
    finally:
        _unlock(fd)
        repo.close()


def _message(
    result: StopResult, session_id: str | None, settled: bool, colab_error: str | None, stale_info: bool
) -> str:
    parts: list[str] = []
    if result.stopped_runner:
        how = "（応答がないため強制終了しました）" if result.killed else ""
        parts.append(f"処理を停止しました{how}。")
    elif not settled:
        parts.append("処理を停止できませんでした（ランナーが終了しません）。しばらくしてからもう一度お試しください。")
    if result.cancelled_jobs:
        parts.append(f"ジョブ {result.cancelled_jobs} 件を停止しました。再処理でやり直せます。")
    if result.colab_stopped:
        parts.append(f"Colab の VM を停止しました（{', '.join(result.colab_stopped)}）。")
    if colab_error:
        parts.append(f"Colab の VM を確認できませんでした：{colab_error}（voicevault colab cleanup で止められます）")
    if stale_info:
        parts.append("ランナーの状態を読み取れなかったため、実行中の処理は止めていません。")
    if not parts:
        return "停止する処理はありません。" if session_id is None else "この録音には停止する処理はありません。"
    return "".join(parts)


__all__ = ["StopResult", "live_runner", "request_stop"]
