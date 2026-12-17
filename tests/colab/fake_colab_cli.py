#!/usr/bin/env python3
"""A stand-in for the official Colab CLI (``colab``, google-colab-cli 0.8) for tests (design §13.8, G1).

Standalone (standard library only). Emulates the subset VoiceVault uses, with the same output
strings and exit codes as the real CLI:

    colab [--config STATE] new -s NAME [--gpu T4]
    colab [--config STATE] upload -s NAME LOCAL REMOTE
    colab [--config STATE] download -s NAME REMOTE LOCAL
    colab [--config STATE] exec -s NAME [--timeout T] [-f FILE] [--env K=V ...]
    colab [--config STATE] stop -s NAME
    colab [--config STATE] sessions
    colab [--config STATE] usage

Environment:

- ``FAKE_COLAB_ROOT`` (required): all state. ``server.json`` = assignments on the "server"
  (``{endpoint: {"accelerator", "variant"}}``; shared by every ``--config``), ``vms/<name>/`` = the
  VM file system (remote ``/x`` -> ``vms/<name>/x``; relative remote paths resolve from ``/`` like
  the real CLI), ``calls.jsonl`` = one ``{"argv": [...]}`` line per invocation.
- ``FAKE_COLAB_HISTORY``: history directory (default ``$FAKE_COLAB_ROOT/history``); like
  ``~/.config/colab-cli/history/<name>.jsonl`` it gets the exec code and outputs in plain text.
- ``FAKE_COLAB_SCENARIO``: comma-separated failure switches:
  ``auth`` (every command prints the OAuth prompt and fails like a CLI with no login),
  ``assign_503`` / ``assign_503_<ACC>`` (``new`` fails with the real 503 traceback),
  ``too_many`` (412 "Allocation refused"), ``reject_<ACC>`` (400 "Backend rejected accelerator"),
  ``new_hang`` / ``exec_hang`` (sleep for an hour), ``exec_lost`` (exec: session lost, exit 1),
  ``upload_fail``, ``download_missing`` (every download: not found), ``sessions_fail``,
  ``usage_fail``, ``stop_fail``.
- ``FAKE_COLAB_ASSIGN_FAILURES=N``: the first N ``new`` calls fail with 503 (counter in the root).
- ``FAKE_COLAB_BALANCE``: balance shown by ``usage`` (default 600).
- ``FAKE_COLAB_RATE``: usage rate per active assignment shown by ``usage`` (default 1.76).

``exec`` runs the code file with this Python in ``vms/<name>/content`` with
``VV_COLAB_ROOT=vms/<name>/content/vv`` (so the real ``vv_worker`` works there in fake mode),
streams its stdout, sends its stderr (tracebacks) to stderr and exits 0 even if the code raises.
Like the real contents API, ``upload`` fails if the remote parent directory does not exist.

Tests: :func:`make_wrapper` writes an executable ``colab`` shell script for ``colab.cli``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

THIS = Path(__file__).resolve()


def make_wrapper(directory: Path, *, python: str | None = None) -> Path:
    """Write ``<directory>/colab`` (mode 0755) that runs this fake with ``python`` (default: current)."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "colab"
    path.write_text(f'#!/bin/sh\nexec "{python or sys.executable}" "{THIS}" "$@"\n', encoding="utf-8")
    path.chmod(0o755)
    return path


# --- state ------------------------------------------------------------------------------------
def root() -> Path:
    r = os.environ.get("FAKE_COLAB_ROOT")
    if not r:
        print("fake colab: FAKE_COLAB_ROOT is not set", file=sys.stderr)
        sys.exit(2)
    p = Path(r)
    p.mkdir(parents=True, exist_ok=True)
    return p


def scenarios() -> set[str]:
    return {s.strip() for s in os.environ.get("FAKE_COLAB_SCENARIO", "").split(",") if s.strip()}


def _load(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _save(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def server_path() -> Path:
    return root() / "server.json"


def vm_dir(name: str) -> Path:
    return root() / "vms" / name


def history_dir() -> Path:
    return Path(os.environ.get("FAKE_COLAB_HISTORY") or root() / "history")


def log_event(name: str, event_type: str, data: dict) -> None:
    d = history_dir()
    d.mkdir(parents=True, exist_ok=True)
    event = {"timestamp": datetime.now(UTC).isoformat(), "event_type": event_type, **data}
    fd = os.open(d / f"{name}.jsonl", os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")


def remote_to_local(name: str, remote: str) -> Path:
    rel = remote.strip("/")
    parts = [p for p in rel.split("/") if p]
    if any(p == ".." for p in parts):
        raise PermissionError(f"path escapes the VM: {remote}")
    return vm_dir(name).joinpath(*parts)


def get_session(state_file: Path, name: str) -> dict | None:
    s = _load(state_file).get(name)
    if s and s.get("endpoint") not in _load(server_path()):
        # pruned server-side (like the real CLI's sync)
        local = _load(state_file)
        local.pop(name, None)
        _save(state_file, local)
        return None
    return s


def require_session(state_file: Path, name: str) -> dict:
    s = get_session(state_file, name)
    if s is None:
        print(f"[colab] Session '{name}' not found.")
        sys.exit(1)
    return s


# --- failure emulation -------------------------------------------------------------------------
def auth_prompt() -> None:
    sys.stderr.write("\nTo authorize colab-cli, visit this URL in any browser:\n\n")
    sys.stderr.write(
        "  https://accounts.google.com/o/oauth2/auth?response_type=code&client_id=fake"
        "&redirect_uri=https%3A%2F%2Fsdk.cloud.google.com%2Fapplicationdefaultauthcode.html\n\n"
    )
    sys.stderr.write("After approving, Google will display an authorization code.\n")
    sys.stderr.flush()
    try:
        code = input("Enter the authorization code: ").strip()
    except EOFError:
        traceback_tail("EOFError: EOF when reading a line")
        sys.exit(1)
    if not code:
        traceback_tail("ValueError: Please supply either code or authorization_response parameters.")
    else:
        traceback_tail("oauthlib.oauth2.rfc6749.errors.InvalidGrantError: (invalid_grant) Bad Request")
    sys.exit(1)


def traceback_tail(last: str) -> None:
    sys.stderr.write("Traceback (most recent call last):\n")
    sys.stderr.write('  File "colab_cli/cli.py", line 157, in main\n')
    sys.stderr.write(last + "\n")
    sys.stderr.flush()


def fail_503(accelerator: str | None) -> None:
    variant = "GPU" if accelerator else "DEFAULT"
    acc = f"&accelerator={accelerator}" if accelerator else ""
    traceback_tail(
        "ColabRequestError: Failed to issue request POST "
        f"https://colab.research.google.com/tun/m/assign?authuser=0&nbh=fake&variant={variant}{acc}: "
        "Service Unavailable"
    )
    sys.exit(1)


# --- commands ----------------------------------------------------------------------------------
def cmd_new(state_file: Path, name: str, gpu: str | None) -> None:
    sc = scenarios()
    acc = gpu.upper() if gpu else None
    print(f"[colab] Creating session '{name}'...", flush=True)
    if "new_hang" in sc:
        time.sleep(3600)
    fail_counter = root() / "assign_failures_used"
    budget = int(os.environ.get("FAKE_COLAB_ASSIGN_FAILURES", "0") or 0)
    used = int(fail_counter.read_text()) if fail_counter.exists() else 0
    if used < budget:
        fail_counter.write_text(str(used + 1))
        fail_503(acc)
    if "assign_503" in sc or (acc and f"assign_503_{acc}" in sc):
        fail_503(acc)
    if "too_many" in sc:
        print(
            "[colab] Allocation refused (precondition failed). This can mean too many active sessions, or a "
            "temporary usage or capacity limit for the requested runtime. Run `colab stop` to free up a "
            "session, wait and retry, or try a different accelerator.",
            file=sys.stderr,
        )
        sys.exit(1)
    if acc and f"reject_{acc}" in sc:
        print(
            f"[colab] Backend rejected accelerator '{acc}'. You may not have quota or entitlement for this "
            "accelerator on your account. Try a different one (e.g. --gpu T4) or omit --gpu/--tpu for a CPU "
            "runtime.",
            file=sys.stderr,
        )
        sys.exit(1)
    endpoint = f"gpu-{(acc or 'cpu').lower()}-s-{uuid.uuid4().hex[:12]}"
    server = _load(server_path())
    server[endpoint] = {"accelerator": acc or "NONE", "variant": "GPU" if acc else "DEFAULT"}
    _save(server_path(), server)
    local = _load(state_file)
    local[name] = {"name": name, "endpoint": endpoint, "accelerator": acc or "NONE"}
    _save(state_file, local)
    (vm_dir(name) / "content").mkdir(parents=True, exist_ok=True)
    log_event(name, "session_created", {"endpoint": endpoint, "accelerator": acc or "NONE"})
    print("[colab] Session READY.")


def cmd_upload(state_file: Path, name: str, local: str, remote: str) -> None:
    require_session(state_file, name)
    if not os.path.isfile(local):
        print(f"[colab] Local file '{local}' not found.")
        sys.exit(1)
    if "upload_fail" in scenarios():
        print("[colab] Upload failed: 503 Server Error: Service Unavailable for url: https://fake/api/contents")
        sys.exit(1)
    dest = remote_to_local(name, remote)
    if not dest.parent.is_dir():
        print(
            "[colab] Upload failed: 500 Server Error: Internal Server Error for url: "
            f"https://fake/api/contents/{remote.strip('/')}"
        )
        sys.exit(1)
    dest.write_bytes(Path(local).read_bytes())
    log_event(name, "file_operation", {"op": "upload", "local": local, "remote": remote})
    print(f"[colab] Uploaded '{local}' to '{remote}'")


def cmd_download(state_file: Path, name: str, remote: str, local: str) -> None:
    require_session(state_file, name)
    src = remote_to_local(name, remote)
    if "download_missing" in scenarios() or not src.exists():
        print(f"[colab] Download failed: File or directory not found: {remote}")
        sys.exit(1)
    if src.is_dir():
        print(f"[colab] Download failed: Cannot download a directory: {remote}")
        sys.exit(1)
    Path(local).write_bytes(src.read_bytes())
    log_event(name, "file_operation", {"op": "download", "remote": remote, "local": local})
    print(f"[colab] Downloaded '{remote}' to '{local}'")


def cmd_exec(state_file: Path, name: str, file: str | None, env: list[str]) -> None:
    require_session(state_file, name)
    sc = scenarios()
    if "exec_lost" in sc:
        print(f"[colab] Session '{name}' appears to be lost (404/401). Cleaning up.")
        sys.exit(1)
    code = Path(file).read_text(encoding="utf-8") if file else sys.stdin.read()
    if not code.strip():
        sys.exit(0)
    prelude = "".join(f"import os\nos.environ[{k!r}] = {v!r}\n" for k, v in (e.split("=", 1) for e in env))
    code = prelude + code
    if "exec_hang" in sc:
        time.sleep(3600)
    content = vm_dir(name) / "content"
    content.mkdir(parents=True, exist_ok=True)
    child_env = dict(os.environ)
    child_env["VV_COLAB_ROOT"] = str(content / "vv")
    child_env["PYTHONUNBUFFERED"] = "1"
    for key in ("FAKE_COLAB_SCENARIO",):
        child_env.pop(key, None)
    proc = subprocess.Popen(
        [sys.executable, "-c", code],
        cwd=content,
        env=child_env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=None,  # tracebacks go straight to our stderr
        text=True,
    )
    outputs: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        outputs.append(line)
        sys.stdout.write(line)
        sys.stdout.flush()
    proc.wait()
    log_event(name, "execution", {"code": code, "outputs": [{"output_type": "stream", "text": "".join(outputs)}]})
    sys.exit(0)  # like the real CLI: a remote exception does not change the exit code


def cmd_stop(state_file: Path, name: str) -> None:
    s = get_session(state_file, name)
    if not s:
        print(f"[colab] Session '{name}' not found.")
        return
    print(f"[colab] Stopping session '{name}'...")
    if "stop_fail" in scenarios():
        traceback_tail("ColabRequestError: Failed to issue request GET https://fake/tun/m/unassign: Bad Request")
        sys.exit(1)
    server = _load(server_path())
    server.pop(s["endpoint"], None)
    _save(server_path(), server)
    local = _load(state_file)
    local.pop(name, None)
    _save(state_file, local)
    d = vm_dir(name)
    if d.exists():
        import shutil

        shutil.rmtree(d)
    log_event(name, "session_terminated", {"reason": "user_requested"})
    print("[colab] Session terminated.")


def cmd_sessions(state_file: Path) -> None:
    if "sessions_fail" in scenarios():
        traceback_tail("ColabRequestError: Failed to issue request GET https://fake/tun/m/assignments: Bad Gateway")
        sys.exit(1)
    server = _load(server_path())
    local = _load(state_file)
    # prune stale local entries like the real sync
    stale = [n for n, s in local.items() if s.get("endpoint") not in server]
    for n in stale:
        local.pop(n)
    if stale:
        _save(state_file, local)
        print(f"[colab] Pruned {len(stale)} stale local session(s).")
    if not server:
        print("[colab] No active sessions found on server.")
        return
    by_endpoint = {s["endpoint"]: n for n, s in local.items()}
    for endpoint, a in server.items():
        hw = "CPU" if a.get("accelerator") == "NONE" else a.get("accelerator")
        print(
            f"[{by_endpoint.get(endpoint, '?')}] {endpoint} | Hardware: {hw} | Shape: Standard | "
            f"Variant: {a.get('variant', 'GPU')}"
        )


def cmd_usage() -> None:
    if "usage_fail" in scenarios():
        print("[colab] Warning: failed to fetch compute-unit info: 500 Server Error", file=sys.stderr)
        sys.exit(1)
    balance = float(os.environ.get("FAKE_COLAB_BALANCE", "600"))
    active = len(_load(server_path()))
    rate = float(os.environ.get("FAKE_COLAB_RATE", "1.76")) * active
    print(f"Current balance: {balance:.2f} compute units\nUsage rate: {rate:.2f}/hr\nActive assignments: {active}")


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    r = root()
    with open(r / "calls.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"argv": argv}) + "\n")

    p = argparse.ArgumentParser(prog="colab")
    p.add_argument("--config", default=None)
    sub = p.add_subparsers(dest="cmd", required=True)
    s_new = sub.add_parser("new")
    s_new.add_argument("-s", "--session", required=True)
    s_new.add_argument("--gpu")
    s_up = sub.add_parser("upload")
    s_up.add_argument("-s", "--session", required=True)
    s_up.add_argument("local")
    s_up.add_argument("remote")
    s_down = sub.add_parser("download")
    s_down.add_argument("-s", "--session", required=True)
    s_down.add_argument("remote")
    s_down.add_argument("local")
    s_exec = sub.add_parser("exec")
    s_exec.add_argument("-s", "--session", required=True)
    s_exec.add_argument("-f", "--file")
    s_exec.add_argument("--timeout", type=float, default=30.0)
    s_exec.add_argument("--env", action="append", default=[])
    s_stop = sub.add_parser("stop")
    s_stop.add_argument("-s", "--session", required=True)
    sub.add_parser("sessions")
    sub.add_parser("usage")
    a = p.parse_args(argv)

    if "auth" in scenarios():
        auth_prompt()
    state_file = Path(a.config) if a.config else r / "default-sessions.json"
    if a.cmd == "new":
        cmd_new(state_file, a.session, a.gpu)
    elif a.cmd == "upload":
        cmd_upload(state_file, a.session, a.local, a.remote)
    elif a.cmd == "download":
        cmd_download(state_file, a.session, a.remote, a.local)
    elif a.cmd == "exec":
        cmd_exec(state_file, a.session, a.file, a.env)
    elif a.cmd == "stop":
        cmd_stop(state_file, a.session)
    elif a.cmd == "sessions":
        cmd_sessions(state_file)
    elif a.cmd == "usage":
        cmd_usage()


if __name__ == "__main__":
    main()
