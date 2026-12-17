"""macOS Notification Center notifications (JOB-05) via ``osascript``.

Text is passed as ``argv`` to an ``on run`` handler, so no AppleScript escaping is needed and
arbitrary quotes/backslashes/newlines are safe. Off macOS, or on any failure, this logs and
returns False instead of raising. ``VOICEVAULT_NO_NOTIFY=1`` (set by the test fixtures) turns
notifications into log lines.
"""

from __future__ import annotations

import logging
import os
import subprocess

from voicevault.system import is_macos, which

log = logging.getLogger("voicevault.notify")

ENV_NO_NOTIFY = "VOICEVAULT_NO_NOTIFY"

_SCRIPT_TITLE = [
    "on run argv",
    "display notification (item 2 of argv) with title (item 1 of argv)",
    "end run",
]
_SCRIPT_SUBTITLE = [
    "on run argv",
    "display notification (item 2 of argv) with title (item 1 of argv) subtitle (item 3 of argv)",
    "end run",
]


def build_command(title: str, message: str, subtitle: str | None = None) -> list[str]:
    """The ``osascript`` argv used by :func:`notify` (exposed for tests)."""
    lines = _SCRIPT_SUBTITLE if subtitle else _SCRIPT_TITLE
    cmd = [which("osascript") or "osascript"]
    for line in lines:
        cmd += ["-e", line]
    cmd += [title, message]
    if subtitle:
        cmd.append(subtitle)
    return cmd


def notify(title: str, message: str, subtitle: str | None = None) -> bool:
    """Show a notification. Returns True if osascript reported success."""
    if not is_macos() or os.environ.get(ENV_NO_NOTIFY):
        log.info("notification (not shown): %s: %s", title, message)
        return False
    try:
        res = subprocess.run(
            build_command(title, message, subtitle), capture_output=True, text=True, timeout=10, check=False
        )
    except (OSError, subprocess.SubprocessError) as e:
        log.warning("notification failed: %s", e)
        return False
    if res.returncode != 0:
        log.warning("notification failed: %s", res.stderr.strip())
        return False
    return True
