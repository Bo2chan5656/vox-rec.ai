"""Client for the recorder service over ``run/recorder.sock`` (owner: A; design §7, §9).

All command functions return the service's response dict: ``{"ok": True, "status": {...}, ...}``
or ``{"ok": False, "error": "<Japanese message>", "status": {...} | None}``. They never raise for
"service not running"; that is ``ok: False`` with :data:`NOT_RUNNING`.

Light on imports on purpose (no numpy/soundfile): the CLI and the Web UI import this module.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

from voicevault.paths import Paths
from voicevault.recorder import ipc

if TYPE_CHECKING:
    from voicevault.config import Config

log = logging.getLogger("voicevault.recorder.client")

NOT_RUNNING = "録音サービスは停止中です"
SPAWN_WAIT_SECONDS = 5.0
REQUEST_TIMEOUT = 10.0
STOP_TIMEOUT = 600.0  # stop finalizes the recording (hashing, DB) before answering


def _paths(cfg: Config) -> Paths:
    return Paths.from_config(cfg)


def _lock_free(paths: Paths) -> bool:
    from voicevault.recorder.sessionize import lock_holder

    held, _ = lock_holder(paths.recorder_lock)
    return not held


def _cleanup_stale(paths: Paths, sock: Path) -> None:
    """Remove a socket/status file left behind by a dead service (only if nobody holds the lock)."""
    if not _lock_free(paths):
        return
    for p in (sock, paths.recorder_json):
        try:
            p.unlink()
            log.info("removed stale %s", p)
        except FileNotFoundError:
            pass
        except OSError as e:
            log.debug("could not remove %s: %s", p, e)


def _send(cfg: Config, payload: dict, *, timeout: float = REQUEST_TIMEOUT) -> dict | None:
    """Response dict, or None when no service is listening."""
    paths = _paths(cfg)
    sock = ipc.socket_path(paths)
    try:
        return ipc.request(sock, payload, timeout=timeout)
    except (FileNotFoundError, ConnectionRefusedError):
        _cleanup_stale(paths, sock)
        return None
    except OSError as e:
        if sock.exists() and not _lock_free(paths):
            return {"ok": False, "error": f"録音サービスと通信できません: {e}", "status": None}
        _cleanup_stale(paths, sock)
        return None
    except ValueError as e:
        return {"ok": False, "error": f"録音サービスの応答が不正です: {e}", "status": None}


def _not_running() -> dict:
    return {"ok": False, "error": NOT_RUNNING, "status": None}


def get_status(cfg: Config) -> dict | None:
    """Service status dict, or None if the service is not running."""
    resp = _send(cfg, {"cmd": "status"})
    if resp is None or not resp.get("ok"):
        return None
    return resp.get("status")


def _spawn_service(cfg: Config, device: str | None) -> subprocess.Popen | None:
    """Launch ``python -m voicevault rec serve --manual`` detached (own session, output to logs/)."""
    paths = _paths(cfg).ensure()
    cmd = [sys.executable, "-m", "voicevault", "rec", "serve", "--manual"]
    if device:
        cmd += ["--device", device]
    env = os.environ.copy()
    if cfg.source_path is not None:
        from voicevault.config import ENV_CONFIG

        env[ENV_CONFIG] = str(cfg.source_path)
    log_path = paths.logs / "recorder-spawn.log"
    try:
        with open(log_path, "ab") as out:
            return subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=out,
                start_new_session=True,
                close_fds=True,
                cwd="/",
                env=env,
            )
    except OSError as e:
        log.error("could not start the recorder service: %s", e)
        return None


def _wait_for_service(cfg: Config, proc: subprocess.Popen | None, timeout: float) -> bool:
    paths = _paths(cfg)
    sock = ipc.socket_path(paths)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if sock.exists():
            try:
                resp = ipc.request(sock, {"cmd": "status"}, timeout=2.0)
                if resp.get("ok"):
                    return True
            except (OSError, ValueError):
                pass
        if proc is not None and proc.poll() is not None and _lock_free(paths):
            return False  # the child exited and nobody else runs a service
        time.sleep(0.05)
    return False


def start_manual(cfg: Config, device: str | None = None) -> dict:
    """Start recording; launches the service in manual mode first if it is not running."""
    payload: dict = {"cmd": "start"}
    if device:
        payload["device"] = device
    resp = _send(cfg, payload)
    if resp is not None:
        return resp
    proc = _spawn_service(cfg, device)
    if proc is None:
        return {"ok": False, "error": "録音サービスを起動できませんでした", "status": None}
    if not _wait_for_service(cfg, proc, SPAWN_WAIT_SECONDS):
        log_hint = _paths(cfg).logs / "recorder.log"
        return {
            "ok": False,
            "error": f"録音サービスが起動しませんでした（ログ: {log_hint}）",
            "status": None,
        }
    resp = _send(cfg, payload)
    return resp if resp is not None else _not_running()


def stop(cfg: Config) -> dict:
    resp = _send(cfg, {"cmd": "stop"}, timeout=STOP_TIMEOUT)
    return resp if resp is not None else _not_running()


def pause(cfg: Config) -> dict:
    resp = _send(cfg, {"cmd": "pause"})
    return resp if resp is not None else _not_running()


def resume(cfg: Config) -> dict:
    resp = _send(cfg, {"cmd": "resume"})
    return resp if resp is not None else _not_running()


def shutdown(cfg: Config) -> dict:
    """Ask the service to finish the current recording and exit."""
    resp = _send(cfg, {"cmd": "shutdown"}, timeout=STOP_TIMEOUT)
    return resp if resp is not None else _not_running()


def set_auto(cfg: Config, enabled: bool) -> None:
    """Rewrite input.auto_record.enabled and (un)register the launchd watch agent.

    Turning auto recording off also asks a running auto-mode service to exit (it finalizes the
    current recording), in case the watcher was not started by launchd.
    """
    from voicevault import launchd
    from voicevault.config import set_config_value

    new_cfg = set_config_value("input.auto_record.enabled", bool(enabled), cfg.source_path)
    cfg.input.auto_record.enabled = bool(enabled)
    if enabled:
        launchd.install_watch_agent(new_cfg)
        return
    try:
        launchd.uninstall_watch_agent()
    finally:
        st = get_status(cfg)
        if st is not None and st.get("mode") == "auto":
            shutdown(cfg)
