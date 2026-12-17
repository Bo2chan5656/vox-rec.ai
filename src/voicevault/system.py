"""macOS integration: sleep prevention, power/idle state, microphone permission, tool lookup.

Everything degrades gracefully off macOS (or when a command fails): functions log and return
a neutral value instead of raising.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager

log = logging.getLogger("voicevault.system")

# launchd agents run with a minimal PATH (/usr/bin:/bin:/usr/sbin:/sbin), so also look here.
EXTRA_BIN_DIRS = ("/opt/homebrew/bin", "/usr/local/bin")

MicPermission = str  # "authorized" | "denied" | "restricted" | "not_determined" | "unknown"
_AV_STATUS = {0: "not_determined", 1: "restricted", 2: "denied", 3: "authorized"}


def is_macos() -> bool:
    return sys.platform == "darwin"


def which(name: str) -> str | None:
    """Like ``shutil.which`` but also searches Homebrew's bin directories."""
    found = shutil.which(name)
    if found:
        return found
    if os.sep in name:
        return None
    for d in EXTRA_BIN_DIRS:
        cand = os.path.join(d, name)
        if os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return None


def _run(cmd: list[str], timeout: float = 10) -> str | None:
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError) as e:
        log.debug("command failed: %s: %s", cmd[0], e)
        return None
    if res.returncode != 0:
        log.debug("command exited %s: %s: %s", res.returncode, cmd[0], res.stderr.strip())
        return None
    return res.stdout


@contextmanager
def prevent_sleep() -> Iterator[None]:
    """Keep the Mac from idle-sleeping while the block runs (``caffeinate -i -w <pid>``).

    ``-w`` ties caffeinate to this process, so it also ends if we crash. No-op off macOS.
    """
    proc: subprocess.Popen[bytes] | None = None
    exe = which("caffeinate") if is_macos() else None
    if exe:
        try:
            proc = subprocess.Popen(
                [exe, "-i", "-w", str(os.getpid())],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError as e:
            log.warning("caffeinate could not be started: %s", e)
    else:
        log.debug("prevent_sleep: caffeinate unavailable; not preventing sleep")
    try:
        yield
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


def on_ac_power() -> bool:
    """True if running on AC power (``pmset -g batt``).

    Unknown (non-macOS, command failure) is treated as AC so processing is not blocked forever.
    """
    if not is_macos():
        return True
    out = _run(["pmset", "-g", "batt"])
    if out is None:
        log.info("power source unknown; assuming AC power")
        return True
    if "'Battery Power'" in out:
        return False
    return True


_HID_IDLE_RE = re.compile(r'"HIDIdleTime"\s*=\s*(\d+)')


def idle_seconds() -> float | None:
    """Seconds since the last keyboard/mouse input (``ioreg -c IOHIDSystem``), or None if unknown."""
    if not is_macos():
        return None
    out = _run(["ioreg", "-c", "IOHIDSystem", "-d", "4"])
    if out is None:
        return None
    m = _HID_IDLE_RE.search(out)
    if not m:
        return None
    return int(m.group(1)) / 1_000_000_000


def mic_permission_status() -> MicPermission:
    """Microphone (TCC) permission for this process: authorized | denied | restricted | not_determined | unknown.

    Note: for a CLI, macOS attributes the permission to the responsible app (e.g. Terminal).
    """
    if not is_macos():
        return "unknown"
    try:
        import AVFoundation  # type: ignore[import-not-found]  # lazy: pyobjc is slow to import

        status = AVFoundation.AVCaptureDevice.authorizationStatusForMediaType_(AVFoundation.AVMediaTypeAudio)
        return _AV_STATUS.get(int(status), "unknown")
    except Exception as e:  # noqa: BLE001 - any pyobjc failure means "unknown"
        log.debug("mic permission check failed: %s", e)
        return "unknown"


def request_mic_permission(timeout: float = 30) -> MicPermission:
    """Ask macOS for microphone access (shows the system prompt if not determined yet).

    Waits up to ``timeout`` seconds for the user's answer and returns the resulting status.
    """
    if not is_macos():
        return "unknown"
    if mic_permission_status() != "not_determined":
        return mic_permission_status()
    try:
        import AVFoundation  # type: ignore[import-not-found]

        done = threading.Event()

        def _handler(_granted: bool) -> None:
            done.set()

        AVFoundation.AVCaptureDevice.requestAccessForMediaType_completionHandler_(
            AVFoundation.AVMediaTypeAudio, _handler
        )
        done.wait(timeout)
    except Exception as e:  # noqa: BLE001
        log.warning("mic permission request failed: %s", e)
    return mic_permission_status()
