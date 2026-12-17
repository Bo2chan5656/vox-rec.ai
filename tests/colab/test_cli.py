"""ColabCLI: binary lookup, command lines, output parsing and failure classification (G1).

Runs ``tests/colab/fake_colab_cli.py`` instead of the real ``colab`` (no network, no VMs).
"""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import stat
import time
from pathlib import Path

import pytest

from voicevault.colab.cli import CliResult, ColabCLI, is_allocation_failure, is_auth_prompt
from voicevault.colab.errors import ColabAuthRequired, ColabError, ColabUnavailable
from voicevault.config import Config
from voicevault.paths import Paths

FAKE_PATH = Path(__file__).with_name("fake_colab_cli.py")
_spec = importlib.util.spec_from_file_location("fake_colab_cli_for_test_cli", FAKE_PATH)
assert _spec and _spec.loader
fake_colab_cli = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fake_colab_cli)


@pytest.fixture
def fake_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "fake-colab"
    root.mkdir()
    monkeypatch.setenv("FAKE_COLAB_ROOT", str(root))
    monkeypatch.setenv("FAKE_COLAB_HISTORY", str(root / "history"))
    monkeypatch.delenv("FAKE_COLAB_SCENARIO", raising=False)
    monkeypatch.delenv("FAKE_COLAB_ASSIGN_FAILURES", raising=False)
    return root


@pytest.fixture
def cli(cfg: Config, paths: Paths, fake_root: Path, tmp_path: Path) -> ColabCLI:
    cfg.colab.cli = str(fake_colab_cli.make_wrapper(tmp_path / "bin"))
    cfg.colab.command_timeout_seconds = 30
    return ColabCLI(cfg, paths, history_dir=fake_root / "history")


def calls(root: Path) -> list[list[str]]:
    path = root / "calls.jsonl"
    if not path.exists():
        return []
    return [json.loads(line)["argv"] for line in path.read_text().splitlines()]


def scenario(monkeypatch: pytest.MonkeyPatch, *names: str) -> None:
    monkeypatch.setenv("FAKE_COLAB_SCENARIO", ",".join(names))


# --- binary ------------------------------------------------------------------------------------
def test_binary_absolute_path(cfg: Config, paths: Paths, tmp_path: Path) -> None:
    exe = fake_colab_cli.make_wrapper(tmp_path / "x")
    cfg.colab.cli = str(exe)
    assert ColabCLI(cfg, paths).binary() == str(exe)
    cfg.colab.cli = str(tmp_path / "missing" / "colab")
    assert ColabCLI(cfg, paths).binary() is None


def test_binary_not_executable(cfg: Config, paths: Paths, tmp_path: Path) -> None:
    f = tmp_path / "colab"
    f.write_text("#!/bin/sh\n")
    f.chmod(0o644)
    cfg.colab.cli = str(f)
    assert ColabCLI(cfg, paths).binary() is None


def test_binary_on_path(cfg: Config, paths: Paths, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    exe = fake_colab_cli.make_wrapper(tmp_path / "onpath")
    exe = exe.rename(exe.with_name("vv-colab-test-bin"))
    monkeypatch.setenv("PATH", str(exe.parent))
    cfg.colab.cli = "vv-colab-test-bin"
    assert ColabCLI(cfg, paths).binary() == str(exe)


def test_binary_in_local_bin(cfg: Config, paths: Paths, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "home"
    exe = fake_colab_cli.make_wrapper(home / ".local" / "bin")
    exe = exe.rename(exe.with_name("vv-colab-test-bin"))
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PATH", "/usr/bin:/bin")  # like launchd: no ~/.local/bin
    cfg.colab.cli = "vv-colab-test-bin"
    assert ColabCLI(cfg, paths).binary() == str(exe)


def test_missing_binary_is_unavailable(cfg: Config, paths: Paths, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    cfg.colab.cli = "vv-no-such-colab-binary"
    c = ColabCLI(cfg, paths)
    assert c.binary() is None
    with pytest.raises(ColabUnavailable) as ei:
        c.usage()
    assert not isinstance(ei.value, ColabAuthRequired)
    assert "見つかりません" in str(ei.value)


# --- classification ------------------------------------------------------------------------------
REAL_503 = """\
[colab] Creating session 'vv'...
╭───────────────────── Traceback (most recent call last) ─────────────────────╮
│ /colab_cli/commands/session.py:179 in new                                    │
╰──────────────────────────────────────────────────────────────────────────────╯
ColabRequestError: Failed to issue request POST
https://colab.research.google.com/tun/m/assign?authuser=0&nbh=abc&variant=GPU&acc
elerator=T4: Service
Unavailable
"""

AUTH_OUTPUT = """
To authorize colab-cli, visit this URL in any browser:

  https://accounts.google.com/o/oauth2/auth?response_type=code&client_id=x

After approving, Google will display an authorization code.
Enter the authorization code: Traceback (most recent call last):
ValueError: Please supply either code or authorization_response parameters.
"""


def test_classifiers() -> None:
    assert is_allocation_failure(REAL_503)
    assert is_allocation_failure("[colab] Allocation refused (precondition failed). This can mean too many")
    assert is_allocation_failure("[colab] Backend rejected accelerator 'L4'. You may not have quota")
    assert is_allocation_failure("TooManyAssignmentsError: 412")
    assert not is_allocation_failure("[colab] Upload failed: File or directory not found: /x")
    assert is_auth_prompt(AUTH_OUTPUT)
    assert not is_auth_prompt(REAL_503)


@pytest.mark.parametrize(
    ("command", "allocation", "stdout", "stderr", "expected"),
    [
        ("new", True, "", REAL_503, ColabUnavailable),
        ("new", True, "", "[colab] Allocation refused (precondition failed).", ColabUnavailable),
        ("new", True, "", AUTH_OUTPUT, ColabAuthRequired),
        ("upload", False, "", AUTH_OUTPUT, ColabAuthRequired),
        ("upload", False, "[colab] Upload failed: 503 Server Error: Service Unavailable", "", ColabError),
        ("new", True, "", "Traceback ...\nKeyError: 'endpoint'", ColabError),
    ],
)
def test_fail_classification(
    cli: ColabCLI, command: str, allocation: bool, stdout: str, stderr: str, expected: type
) -> None:
    exc = cli._fail(command, CliResult(1, stdout, stderr), allocation=allocation)
    assert type(exc) is expected
    assert exc.args[0]  # Japanese message


def test_auth_message_tells_what_to_do(cli: ColabCLI) -> None:
    exc = cli._fail("usage", CliResult(1, "", AUTH_OUTPUT))
    assert "colab usage" in str(exc) and "ログイン" in str(exc)


# --- commands against the fake -----------------------------------------------------------------
def test_usage_parsing(cli: ColabCLI, fake_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_COLAB_BALANCE", "123.5")
    assert cli.usage() == {"balance": 123.5, "rate": 0.0, "active": 0}
    argv = calls(fake_root)[-1]
    assert argv[:3] == ["--config", str(cli.state_file), "usage"]
    assert cli.state_file.name == "colab-cli-sessions.json"
    assert cli.state_file.parent == cli.paths.run


def test_usage_partial_output(cli: ColabCLI, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "_run", lambda *a, **k: CliResult(0, "Current balance: 1,234.00 compute units\n", ""))
    assert cli.usage() == {"balance": 1234.0, "rate": None, "active": None}


def test_usage_auth_required(cli: ColabCLI, monkeypatch: pytest.MonkeyPatch) -> None:
    scenario(monkeypatch, "auth")
    start = time.monotonic()
    with pytest.raises(ColabAuthRequired):
        cli.usage()
    assert time.monotonic() - start < 20  # stdin is /dev/null: never waits for a code


def test_usage_failure(cli: ColabCLI, monkeypatch: pytest.MonkeyPatch) -> None:
    scenario(monkeypatch, "usage_fail")
    with pytest.raises(ColabError) as ei:
        cli.usage()
    assert not isinstance(ei.value, ColabUnavailable)


def test_sessions_parsing(cli: ColabCLI, fake_root: Path, cfg: Config, paths: Paths) -> None:
    assert cli.sessions() == []
    cli.new("voicevault-0000aaaa", "T4")
    cli.new("mywork", None)
    # an assignment this state file does not know (the user's own VM) -> "[?]"
    other = ColabCLI(cfg, Paths(paths.data_dir / "other"), history_dir=fake_root / "history")
    other.new("theirs", "L4")
    assert sorted(cli.sessions()) == ["mywork", "voicevault-0000aaaa"]
    assert other.sessions() == ["theirs"]


def test_sessions_failure(cli: ColabCLI, monkeypatch: pytest.MonkeyPatch) -> None:
    scenario(monkeypatch, "sessions_fail")
    with pytest.raises(ColabError):
        cli.sessions()


def test_new_passes_gpu(cli: ColabCLI, fake_root: Path) -> None:
    cli.new("vv-a", "T4")
    cli.new("vv-b", None)
    argvs = calls(fake_root)
    assert argvs[-2][2:] == ["new", "-s", "vv-a", "--gpu", "T4"]
    assert argvs[-1][2:] == ["new", "-s", "vv-b"]


@pytest.mark.parametrize("name", ["assign_503", "assign_503_T4", "too_many", "reject_T4"])
def test_new_allocation_failures(cli: ColabCLI, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    scenario(monkeypatch, name)
    with pytest.raises(ColabUnavailable) as ei:
        cli.new("vv-a", "T4")
    assert not isinstance(ei.value, ColabAuthRequired)
    assert cli.sessions() == []


def test_new_auth(cli: ColabCLI, monkeypatch: pytest.MonkeyPatch) -> None:
    scenario(monkeypatch, "auth")
    with pytest.raises(ColabAuthRequired):
        cli.new("vv-a", "T4")


def test_command_timeout(cli: ColabCLI, cfg: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    scenario(monkeypatch, "new_hang")
    cfg.colab.command_timeout_seconds = 1
    start = time.monotonic()
    with pytest.raises(ColabError) as ei:
        cli.new("vv-a", "T4")
    assert not isinstance(ei.value, ColabUnavailable)
    assert time.monotonic() - start < 15


def test_upload_download_roundtrip(cli: ColabCLI, fake_root: Path, tmp_path: Path) -> None:
    cli.new("vv-a", "T4")
    src = tmp_path / "in.bin"
    src.write_bytes(b"\x00\x01data")
    cli.upload("vv-a", src, "/content/in.bin")
    assert (fake_root / "vms" / "vv-a" / "content" / "in.bin").read_bytes() == b"\x00\x01data"
    out = tmp_path / "out.bin"
    cli.download("vv-a", "/content/in.bin", out)
    assert out.read_bytes() == b"\x00\x01data"


def test_upload_missing_parent_fails(cli: ColabCLI, tmp_path: Path) -> None:
    cli.new("vv-a", "T4")
    src = tmp_path / "in.bin"
    src.write_bytes(b"x")
    with pytest.raises(ColabError):
        cli.upload("vv-a", src, "/content/nodir/in.bin")


def test_download_missing(cli: ColabCLI, tmp_path: Path) -> None:
    cli.new("vv-a", "T4")
    with pytest.raises(ColabError) as ei:
        cli.download("vv-a", "/content/nothing.json", tmp_path / "x")
    assert not isinstance(ei.value, ColabUnavailable)
    assert "download" in str(ei.value)


def test_unknown_session(cli: ColabCLI, tmp_path: Path) -> None:
    src = tmp_path / "in.bin"
    src.write_bytes(b"x")
    with pytest.raises(ColabError):
        cli.upload("vv-none", src, "/content/in.bin")


def test_exec_streams_lines_and_ignores_remote_errors(cli: ColabCLI, fake_root: Path) -> None:
    cli.new("vv-a", "T4")
    seen: list[str] = []
    code = "import os\nprint('one')\nprint('cwd', os.getcwd())\nraise RuntimeError('remote boom')\n"
    res = cli.exec_code("vv-a", code, timeout=60, on_line=seen.append)
    assert res.returncode == 0
    assert seen[0] == "one"
    assert seen[1].startswith("cwd ") and seen[1].endswith(os.path.join("vv-a", "content"))
    assert "RuntimeError: remote boom" in res.stderr
    argv = calls(fake_root)[-1]
    assert argv[2:7] == ["exec", "-s", "vv-a", "--timeout", "0"]
    assert argv[7] == "-f" and argv[8].endswith(".py")
    assert not Path(argv[8]).exists()  # the 0600 temp file is removed


def test_exec_timeout_kills(cli: ColabCLI, monkeypatch: pytest.MonkeyPatch) -> None:
    cli.new("vv-a", "T4")
    scenario(monkeypatch, "exec_hang")
    start = time.monotonic()
    with pytest.raises(ColabError) as ei:
        cli.exec_code("vv-a", "print(1)", timeout=1)
    assert not isinstance(ei.value, ColabUnavailable)
    assert time.monotonic() - start < 15


def test_exec_session_lost(cli: ColabCLI, monkeypatch: pytest.MonkeyPatch) -> None:
    cli.new("vv-a", "T4")
    scenario(monkeypatch, "exec_lost")
    with pytest.raises(ColabError):
        cli.exec_code("vv-a", "print(1)", timeout=30)


def test_exec_on_line_error_propagates(cli: ColabCLI) -> None:
    cli.new("vv-a", "T4")

    def bad(_line: str) -> None:
        raise KeyError("stop")

    with pytest.raises(KeyError):
        cli.exec_code("vv-a", "print(1)\nprint(2)", timeout=30, on_line=bad)


def test_debug_log_has_no_data(cli: ColabCLI, tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG, logger="voicevault.colab")
    cli.new("vv-a", "T4")
    src = tmp_path / "secret-name-xyz.bin"
    src.write_bytes(b"x")
    cli.upload("vv-a", src, "/content/secret-remote-xyz.bin")
    cli.exec_code("vv-a", "print('TOPSECRET-CODE')", timeout=30)
    text = caplog.text
    assert "colab new -s vv-a" in text
    for leaked in ("TOPSECRET", "secret-name-xyz", "secret-remote-xyz"):
        assert leaked not in text


def test_stop_and_not_found(cli: ColabCLI) -> None:
    cli.new("vv-a", "T4")
    assert cli.sessions() == ["vv-a"]
    assert cli.stop("vv-a") is True
    assert cli.sessions() == []
    assert cli.stop("vv-a") is False


def test_stop_failure(cli: ColabCLI, monkeypatch: pytest.MonkeyPatch) -> None:
    cli.new("vv-a", "T4")
    scenario(monkeypatch, "stop_fail")
    with pytest.raises(ColabError):
        cli.stop("vv-a")


def test_purge_history(cli: ColabCLI, fake_root: Path) -> None:
    cli.new("vv-a", "T4")
    cli.exec_code("vv-a", "print('hi')", timeout=30)
    hist = fake_root / "history" / "vv-a.jsonl"
    assert hist.exists()
    assert stat.S_IMODE(hist.stat().st_mode) == 0o600
    cli.purge_history("vv-a")
    assert not hist.exists()
    cli.purge_history("vv-a")  # missing is fine


def test_default_history_dir(cfg: Config, paths: Paths, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    c = ColabCLI(cfg, paths)
    assert c.history_dir == tmp_path / "home" / ".config" / "colab-cli" / "history"


def test_rejects_unsafe_names(cli: ColabCLI) -> None:
    for bad in ("", "../x", "a/b", "-s"):
        with pytest.raises(ValueError):
            cli.purge_history(bad)
