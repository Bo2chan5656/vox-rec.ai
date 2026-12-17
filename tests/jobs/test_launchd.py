from __future__ import annotations

import os
import plistlib
import sys
from pathlib import Path

import pytest

from voicevault import launchd

RUN = launchd.RUNONCE_LABEL
WATCH = launchd.WATCH_LABEL


def _calls() -> list[list[str]]:
    return [list(c) for c in launchd.LAUNCHCTL_CALLS]


def _load(path: Path) -> dict:
    return plistlib.loads(path.read_bytes())


def test_labels():
    assert launchd.LABEL_PREFIX == "io.github.voicevault"
    assert RUN == "io.github.voicevault.runonce" and WATCH == "io.github.voicevault.watch"


def test_runonce_plist_contents(cfg, paths):
    d = launchd.build_runonce_plist(cfg)
    assert d["Label"] == RUN
    assert d["ProgramArguments"][-1] == "run-once"
    assert os.path.isabs(d["ProgramArguments"][0])
    assert d["RunAtLoad"] is True and d["StartOnMount"] is True
    assert d["StartInterval"] == 900 and d["ProcessType"] == "Background"
    assert "KeepAlive" not in d
    assert d["StandardOutPath"].startswith(str(paths.logs)) and d["StandardErrorPath"].startswith(str(paths.logs))
    env = d["EnvironmentVariables"]
    assert env["PATH"] == "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
    assert env["VOICEVAULT_CONFIG"] == os.environ["VOICEVAULT_CONFIG"]


def test_watch_plist_contents(cfg):
    d = launchd.build_watch_plist(cfg)
    assert d["Label"] == WATCH
    assert d["ProgramArguments"][-1] == "watch"
    assert d["RunAtLoad"] is True and d["KeepAlive"] is True
    assert d["ThrottleInterval"] == 10 and d["ProcessType"] == "Interactive"
    assert "StartOnMount" not in d and "StartInterval" not in d


def test_config_env_follows_non_default_path(cfg, monkeypatch, tmp_path):
    monkeypatch.delenv("VOICEVAULT_CONFIG")
    monkeypatch.delenv("VOICEVAULT_CONFIG_DIR")
    other = tmp_path / "elsewhere" / "my.yaml"
    cfg._source_path = other
    assert launchd.build_runonce_plist(cfg)["EnvironmentVariables"]["VOICEVAULT_CONFIG"] == str(other)
    # default location: nothing to forward
    cfg._source_path = None
    assert "VOICEVAULT_CONFIG" not in launchd.build_runonce_plist(cfg)["EnvironmentVariables"]


def test_program_arguments_prefers_console_script(tmp_path, monkeypatch):
    py = tmp_path / "bin" / "python"
    py.parent.mkdir()
    py.write_text("")
    monkeypatch.setattr(sys, "executable", str(py))
    assert launchd.program_arguments("run-once") == [str(py), "-m", "voicevault", "run-once"]
    script = py.parent / "voicevault"
    script.write_text("#!/bin/sh\n")
    script.chmod(0o755)
    assert launchd.program_arguments("run-once") == [str(script), "run-once"]


def test_install_agents_without_watch(cfg, launchd_env):
    assert cfg.input.auto_record.enabled is False
    paths = launchd.install_agents(cfg)
    assert paths == [launchd_env / f"{RUN}.plist"]
    assert not (launchd_env / f"{WATCH}.plist").exists()
    assert _load(paths[0])["Label"] == RUN
    uid = os.getuid()
    assert _calls() == [
        ["bootout", f"gui/{uid}/{RUN}"],
        ["bootstrap", f"gui/{uid}", str(paths[0])],
        ["bootout", f"gui/{uid}/{WATCH}"],  # watch agent is removed when auto-record is off
    ]


def test_install_agents_follows_auto_record_setting(cfg, launchd_env):
    cfg.input.auto_record.enabled = True
    paths = launchd.install_agents(cfg)
    assert [p.name for p in paths] == [f"{RUN}.plist", f"{WATCH}.plist"]
    assert _load(paths[1])["KeepAlive"] is True
    boots = [c for c in _calls() if c[0] == "bootstrap"]
    assert len(boots) == 2


def test_install_agents_explicit_watch_overrides_config(cfg, launchd_env):
    cfg.input.auto_record.enabled = True
    assert [p.name for p in launchd.install_agents(cfg, watch=False)] == [f"{RUN}.plist"]
    launchd.LAUNCHCTL_CALLS.clear()
    assert len(launchd.install_agents(cfg, watch=True)) == 2


def test_install_replaces_plist_atomically_and_creates_logs_dir(cfg, paths, launchd_env):
    import shutil

    shutil.rmtree(paths.logs)
    launchd.install_agents(cfg)
    assert paths.logs.is_dir()
    assert not list(launchd_env.glob(".*.tmp"))


def test_install_watch_and_uninstall_watch(cfg, launchd_env):
    p = launchd.install_watch_agent(cfg)
    assert p.exists()
    launchd.uninstall_watch_agent()
    assert not p.exists()


def test_uninstall_agents_removes_plists(cfg, launchd_env):
    cfg.input.auto_record.enabled = True
    launchd.install_agents(cfg)
    launchd.LAUNCHCTL_CALLS.clear()
    launchd.uninstall_agents()
    assert list(launchd_env.glob("*.plist")) == []
    assert [c[0] for c in _calls()] == ["bootout", "bootout"]
    launchd.uninstall_agents()  # idempotent


def test_agent_status_dryrun(cfg, launchd_env):
    launchd.install_agents(cfg)
    st = launchd.agent_status()
    assert st[RUN] == {"installed": True, "loaded": False}
    assert st[WATCH] == {"installed": False, "loaded": False}


def test_agent_status_parses_launchctl_print(cfg, launchd_env, monkeypatch):
    launchd.install_agents(cfg)
    text = "io.github.voicevault.runonce = {\n\tstate = running\n\tpid = 4242\n\tlast exit code = 0\n}\n"
    monkeypatch.setattr(launchd, "dry_run", lambda: False)
    monkeypatch.setattr(launchd, "launchctl", lambda *a: (0, text, "") if RUN in a[-1] else (113, "", "not found"))
    st = launchd.agent_status()
    assert st[RUN] == {"installed": True, "loaded": True, "pid": 4242, "last_exit": 0}
    assert st[WATCH]["loaded"] is False


def test_bootstrap_failure_raises(cfg, launchd_env, monkeypatch):
    monkeypatch.setattr(launchd.time, "sleep", lambda s: None)
    monkeypatch.setattr(launchd, "launchctl", lambda *a: (5, "", "Bootstrap failed: 5: Input/output error"))
    with pytest.raises(launchd.LaunchctlError, match="Input/output"):
        launchd.install_runonce_agent(cfg)


def test_launchagents_dir_env_override(launchd_env):
    assert launchd.launch_agents_dir() == launchd_env
    assert launchd.plist_path(RUN) == launchd_env / f"{RUN}.plist"


def test_dryrun_never_executes(monkeypatch):
    # conftest replaced launchd.subprocess with a stub that fails on use
    assert launchd.launchctl("print", "gui/1/x") == (0, "", "")
    monkeypatch.setenv(launchd.ENV_DRYRUN, "0")
    with pytest.raises(AssertionError, match="launchctl must not run"):
        launchd.launchctl("print", "gui/1/x")
