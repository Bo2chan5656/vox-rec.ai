"""launchd agents for run-once (StartOnMount/RunAtLoad) and the watch service (owner: E; design §9, OPS-04).

Two user agents (``~/Library/LaunchAgents``):

- ``io.github.voicevault.runonce``: ``voicevault run-once`` at load, whenever a volume mounts (IN-01:
  a DJI TX plugged in) and every 15 minutes (so work that was waiting for AC power resumes).
- ``io.github.voicevault.watch``: ``voicevault watch`` kept alive; installed only while
  ``input.auto_record.enabled`` is on (REC-06).

Test/safety switches (tests must set both):

- ``VOICEVAULT_LAUNCH_AGENTS_DIR``: directory for the plists instead of ``~/Library/LaunchAgents``
- ``VOICEVAULT_LAUNCHCTL_DRYRUN=1``: ``launchctl`` is never executed; calls are appended to
  :data:`LAUNCHCTL_CALLS` instead
"""

from __future__ import annotations

import logging
import os
import plistlib
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from voicevault.paths import Paths, atomic_write_bytes

if TYPE_CHECKING:
    from voicevault.config import Config

log = logging.getLogger("voicevault.launchd")

LABEL_PREFIX = "io.github.voicevault"
RUNONCE_LABEL = f"{LABEL_PREFIX}.runonce"
WATCH_LABEL = f"{LABEL_PREFIX}.watch"

ENV_LAUNCH_AGENTS_DIR = "VOICEVAULT_LAUNCH_AGENTS_DIR"
ENV_DRYRUN = "VOICEVAULT_LAUNCHCTL_DRYRUN"

AGENT_PATH = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
RUNONCE_INTERVAL_S = 900
# Environment variables forwarded to the agents when set (the config file cannot carry them).
FORWARDED_ENV = ("VOICEVAULT_CONFIG", "VOICEVAULT_CONFIG_DIR", "VOICEVAULT_DATA_DIR")

# Recorded ``launchctl`` argument lists when ``VOICEVAULT_LAUNCHCTL_DRYRUN=1`` (module-level, for tests).
LAUNCHCTL_CALLS: list[list[str]] = []


class LaunchctlError(RuntimeError):
    """``launchctl`` reported a failure that matters (bootstrap)."""


# --- locations and launchctl -----------------------------------------------------------------


def launch_agents_dir() -> Path:
    env = os.environ.get(ENV_LAUNCH_AGENTS_DIR)
    return Path(env).expanduser() if env else Path.home() / "Library" / "LaunchAgents"


def plist_path(label: str) -> Path:
    return launch_agents_dir() / f"{label}.plist"


def dry_run() -> bool:
    return os.environ.get(ENV_DRYRUN) == "1"


def _domain() -> str:
    return f"gui/{os.getuid()}"


def launchctl(*args: str) -> tuple[int, str, str]:
    """Single entry point for every ``launchctl`` call. Returns ``(returncode, stdout, stderr)``.

    With ``VOICEVAULT_LAUNCHCTL_DRYRUN=1`` nothing is executed: the call is recorded in
    :data:`LAUNCHCTL_CALLS` and ``(0, "", "")`` is returned.
    """
    argv = [str(a) for a in args]
    if dry_run():
        LAUNCHCTL_CALLS.append(argv)
        return 0, "", ""
    try:
        res = subprocess.run(["launchctl", *argv], capture_output=True, text=True, timeout=30, check=False)
    except (OSError, subprocess.SubprocessError) as e:
        log.warning("launchctl %s failed: %s", argv[0] if argv else "", e)
        return 127, "", str(e)
    return res.returncode, res.stdout, res.stderr


def _bootout(label: str) -> None:
    rc, _out, err = launchctl("bootout", f"{_domain()}/{label}")
    if rc != 0:
        log.debug("bootout %s: rc=%s %s", label, rc, err.strip())  # not loaded is fine


def _bootstrap(path: Path) -> None:
    last = ""
    for attempt in range(3):
        rc, _out, err = launchctl("bootstrap", _domain(), str(path))
        if rc == 0:
            return
        last = err.strip() or f"exit {rc}"
        time.sleep(0.5 * (attempt + 1))  # bootout is asynchronous; give launchd a moment
    raise LaunchctlError(f"launchctl bootstrap に失敗しました（{path.name}）：{last}")


# --- plist content ---------------------------------------------------------------------------


def program_arguments(*subcommand: str) -> list[str]:
    """argv for an agent: the ``voicevault`` console script next to this Python, else ``python -m voicevault``."""
    script = Path(sys.executable).parent / "voicevault"
    if script.is_file() and os.access(script, os.X_OK):
        return [str(script), *subcommand]
    return [sys.executable, "-m", "voicevault", *subcommand]


def _environment(cfg: Config) -> dict[str, str]:
    env = {"PATH": AGENT_PATH}
    for name in FORWARDED_ENV:
        value = os.environ.get(name)
        if value:
            env[name] = value
    if "VOICEVAULT_CONFIG" not in env:
        # A non-default config path in use (e.g. load_config(path)) must reach the agent too.
        from voicevault.config import config_dir

        src = cfg.source_path
        if src is not None and Path(src).expanduser() != config_dir() / "config.yaml":
            env["VOICEVAULT_CONFIG"] = str(Path(src).expanduser())
    return env


def _base_plist(cfg: Config, label: str, subcommand: str, log_name: str) -> dict[str, Any]:
    logs = Paths.from_config(cfg).logs
    return {
        "Label": label,
        "ProgramArguments": program_arguments(subcommand),
        "EnvironmentVariables": _environment(cfg),
        "StandardOutPath": str(logs / f"{log_name}.out.log"),
        "StandardErrorPath": str(logs / f"{log_name}.err.log"),
    }


def build_runonce_plist(cfg: Config) -> dict[str, Any]:
    d = _base_plist(cfg, RUNONCE_LABEL, "run-once", "launchd-runonce")
    d.update(
        RunAtLoad=True,
        StartOnMount=True,  # IN-01: a TX volume appearing triggers the import
        StartInterval=RUNONCE_INTERVAL_S,  # pending work resumes when AC power returns
        ProcessType="Background",
    )
    return d


def build_watch_plist(cfg: Config) -> dict[str, Any]:
    d = _base_plist(cfg, WATCH_LABEL, "watch", "launchd-watch")
    d.update(
        RunAtLoad=True,
        KeepAlive=True,
        ThrottleInterval=10,
        ProcessType="Interactive",  # low-latency audio capture
    )
    return d


def _write_plist(path: Path, data: dict[str, Any], cfg: Config) -> None:
    paths = Paths.from_config(cfg)
    paths.logs.mkdir(parents=True, exist_ok=True)  # launchd does not create the log directory
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(path, plistlib.dumps(data))


# --- install / uninstall ---------------------------------------------------------------------


def _install(cfg: Config, label: str, data: dict[str, Any]) -> Path:
    path = plist_path(label)
    _write_plist(path, data, cfg)
    _bootout(label)
    _bootstrap(path)
    log.info("installed launch agent %s", label)
    return path


def _uninstall(label: str) -> bool:
    """bootout + delete the plist. Returns True if a plist existed."""
    path = plist_path(label)
    _bootout(label)
    existed = path.exists()
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    return existed


def install_runonce_agent(cfg: Config) -> Path:
    return _install(cfg, RUNONCE_LABEL, build_runonce_plist(cfg))


def install_watch_agent(cfg: Config) -> Path:
    return _install(cfg, WATCH_LABEL, build_watch_plist(cfg))


def uninstall_watch_agent() -> None:
    _uninstall(WATCH_LABEL)


def install_agents(cfg: Config, *, watch: bool | None = None) -> list[Path]:
    """Install run-once; install the watch agent if ``watch`` (None follows input.auto_record.enabled),
    otherwise make sure it is removed. Returns the installed plist paths."""
    want_watch = cfg.input.auto_record.enabled if watch is None else watch
    installed = [install_runonce_agent(cfg)]
    if want_watch:
        installed.append(install_watch_agent(cfg))
    else:
        uninstall_watch_agent()
    return installed


def uninstall_agents() -> None:
    _uninstall(RUNONCE_LABEL)
    _uninstall(WATCH_LABEL)


# --- status ----------------------------------------------------------------------------------

_PID_RE = re.compile(r"^\s*pid = (\d+)\s*$", re.MULTILINE)
_EXIT_RE = re.compile(r"^\s*last exit code = (-?\d+)\s*$", re.MULTILINE)


def parse_print_output(text: str) -> dict[str, Any]:
    """Extract ``pid`` / ``last_exit`` from ``launchctl print`` output."""
    info: dict[str, Any] = {}
    m = _PID_RE.search(text)
    if m:
        info["pid"] = int(m.group(1))
    m = _EXIT_RE.search(text)
    if m:
        info["last_exit"] = int(m.group(1))
    return info


def agent_status() -> dict:
    """``{label: {installed, loaded, pid?, last_exit?}}`` for both agents."""
    out: dict[str, dict[str, Any]] = {}
    for label in (RUNONCE_LABEL, WATCH_LABEL):
        entry: dict[str, Any] = {"installed": plist_path(label).exists(), "loaded": False}
        rc, stdout, _err = launchctl("print", f"{_domain()}/{label}")
        if rc == 0 and not dry_run():
            entry["loaded"] = True
            entry.update(parse_print_output(stdout))
        out[label] = entry
    return out
