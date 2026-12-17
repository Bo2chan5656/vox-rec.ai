"""VoiceVault worker that runs on the Colab VM (design §13.5).

Owner: G2.

Uploaded to ``/content/vv/vv_worker.py`` and driven by ``ColabSession.call``, which uploads
``io/<callid>.args.json`` (``{"func", "args"}``) and then execs only::

    import os, sys; sys.path.insert(0, os.environ.get("VV_COLAB_ROOT", "/content/vv"))
    import vv_worker; vv_worker.dispatch("<callid>")

Rules (the exec code and everything printed end up in the Colab CLI history in plain text):

- **standard library only at import time**; heavy dependencies are imported inside functions, and
  faster-whisper / pyannote run in child processes (``python vv_worker.py _asr_child JOB.json``)
- paths in ``args`` are relative to ``ROOT = os.environ.get("VV_COLAB_ROOT", "/content/vv")``
- never print transcript text, prompts, LLM replies or secrets. The only output lines are
  ``VVPROGRESS <0..1>``, ``VVLOG <short English>`` and ``VVDONE <callid>``
- ``"fake": true`` in ``args`` returns deterministic results without heavy imports, GPU or network

Functions (``FUNCS``): ``ping``, ``asr_transcribe``, ``diarize``, ``llm_setup``, ``http_proxy``.

Verified on a Colab T4 VM (2026-11-27): Python 3.13, torch 2.14 + CUDA 13, ffmpeg present, root user.

- faster-whisper (ctranslate2) needs CUDA 12's ``libcublas.so.12``: ``nvidia-cublas-cu12`` and
  ``nvidia-cudnn-cu12==9.*`` are installed and their ``lib`` dirs prefixed to ``LD_LIBRARY_PATH`` of
  a *child* process (setting it in the running kernel is too late). Colab's PyAV rejects
  faster-whisper's ``metadata_errors`` argument, so audio is decoded with ffmpeg to float32 and
  passed as a numpy array.
- pyannote.audio 4 is installed with a constraints file pinning the installed torch (retried
  without the pin if that fails). The HF token is sent as a file, read and deleted at once, and
  passed only through the child's environment.
- Ollama has no systemd on Colab: installed with the official script and started with
  ``ollama serve`` in its own session (it survives the exec call). Not yet verified on a VM.
"""

from __future__ import annotations

import base64
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_ROOT = "/content/vv"
ROOT = os.environ.get("VV_COLAB_ROOT", DEFAULT_ROOT)
WORKER_VERSION = 1
SR = 16000

CALLID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
MAX_ERROR_CHARS = 600
TAIL_LINES = 8

# faster-whisper (CUDA 12 libraries for ctranslate2 on Colab's CUDA 13 image)
ASR_PACKAGES = ["faster-whisper", "nvidia-cublas-cu12", "nvidia-cudnn-cu12==9.*"]
ASR_CHECK = "import faster_whisper, nvidia.cublas, nvidia.cudnn"
ASR_LIBDIRS_CODE = (
    "import os, nvidia.cublas, nvidia.cudnn\n"
    "for m in (nvidia.cublas, nvidia.cudnn):\n"
    "    print(os.path.join(list(m.__path__)[0], 'lib'))\n"
)
PYANNOTE_PACKAGE = "pyannote.audio>=4"
PYANNOTE_CHECK = "import pyannote.audio"
PIP_TIMEOUT = 1800

# Ollama (VV_OLLAMA_HOST overrides the address for tests)
OLLAMA_HOST = "127.0.0.1:11434"
OLLAMA_INSTALL_URL = "https://ollama.com/install.sh"
OLLAMA_START_TIMEOUT = 60
OLLAMA_INSTALL_TIMEOUT = 1200
DEFAULT_PROXY_TIMEOUT = 3600.0

# pyannote hook steps -> progress ranges (same as speakers.pyannote_backend.HOOK_STEP_RANGES)
HOOK_STEP_RANGES = {
    "segmentation": (0.0, 0.35),
    "speaker_counting": (0.35, 0.4),
    "embeddings": (0.4, 0.9),
    "discrete_diarization": (0.9, 0.97),
}

# fake mode
FAKE_TURN_MS = 3000
FAKE_MIN_MS = 300
FAKE_TITLE_TAG = "【タイトル生成】"  # = voicevault.summarize.llm.TITLE_TASK_TAG
FAKE_TITLE = "Colab テスト要約"
FAKE_SUMMARY = "### 要点\n- Colab の fake LLM による要約です\n\n### メモ\n- fake http_proxy の固定応答"

HOP_HEADERS = {
    "host",
    "content-length",
    "connection",
    "keep-alive",
    "transfer-encoding",
    "accept-encoding",
    "content-encoding",
    "proxy-connection",
    "upgrade",
    "te",
    "trailer",
}

_state = {"progress": -1.0, "callid": "", "lo": 0.0, "hi": 1.0}
_SERVERS: list[subprocess.Popen] = []


class ChildFailed(RuntimeError):
    """A child process reported an error; ``args[0]`` is already ``"<Type>: <message>"``."""

    def __init__(self, error: str, remote_traceback: str = "") -> None:
        super().__init__(error)
        self.remote_traceback = remote_traceback


class HubAccessError(RuntimeError):
    """The Hugging Face model is gated / the token is invalid (mapped to a Japanese message on the Mac)."""


class HubNetworkError(RuntimeError):
    """The Hugging Face model could not be downloaded (network)."""


# --- output ----------------------------------------------------------------------------------


def root() -> Path:
    return Path(os.environ.get("VV_COLAB_ROOT", DEFAULT_ROOT))


def ollama_host() -> str:
    return os.environ.get("VV_OLLAMA_HOST") or OLLAMA_HOST


def ollama_url() -> str:
    return "http://" + ollama_host()


def emit_progress(value: float) -> None:
    """Print ``VVPROGRESS`` (mapped into the current range; monotonic and throttled)."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return
    v = min(1.0, max(0.0, v))
    v = _state["lo"] + (_state["hi"] - _state["lo"]) * v
    last = _state["progress"]
    if v <= last or (v - last < 0.005 and v < 1.0):
        return
    _state["progress"] = v
    print(f"VVPROGRESS {v:.4f}", flush=True)


def emit_log(message: str) -> None:
    """Print one ``VVLOG`` line. Callers pass short fixed English text only (never data)."""
    text = " ".join(str(message).split())[:200]
    print(f"VVLOG {text}", flush=True)


class _Range:
    """``with _Range(lo, hi):`` maps nested ``emit_progress(0..1)`` calls into ``[lo, hi]``."""

    def __init__(self, lo: float, hi: float) -> None:
        span = _state["hi"] - _state["lo"]
        self.lo = _state["lo"] + span * lo
        self.hi = _state["lo"] + span * hi

    def __enter__(self) -> _Range:
        self.saved = (_state["lo"], _state["hi"])
        _state["lo"], _state["hi"] = self.lo, self.hi
        return self

    def __exit__(self, *exc: object) -> None:
        _state["lo"], _state["hi"] = self.saved


# --- files -----------------------------------------------------------------------------------


def rpath(rel: object) -> Path:
    """``ROOT / rel`` for a relative path that stays inside ROOT."""
    if not isinstance(rel, str) or not rel or rel.startswith(("/", "~")) or "\\" in rel:
        raise ValueError("invalid remote path")
    parts = Path(rel).parts
    if any(p in ("..", ".", "") for p in parts):
        raise ValueError("invalid remote path")
    return root() / rel


def write_json(path: Path, obj: object) -> None:
    """Atomic JSON write (temp file + os.replace)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        _unlink(Path(tmp))
        raise


def read_json(path: Path) -> object:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _unlink(path: Path) -> None:
    try:
        path.unlink()
    except (FileNotFoundError, IsADirectoryError, PermissionError):
        pass


def _tail(path: Path, lines: int = TAIL_LINES) -> str:
    """Last lines of a tool log (pip, ffmpeg, ollama, child stderr), shortened. Never holds payload text."""
    try:
        data = path.read_bytes()[-8192:].decode("utf-8", "replace")
    except OSError:
        return ""
    out = [ln.strip()[:240] for ln in data.splitlines() if ln.strip()]
    return " | ".join(out[-lines:])


def _short(exc: BaseException) -> str:
    msg = " ".join(str(exc).split())
    return msg[:MAX_ERROR_CHARS]


def safe_traceback(exc: BaseException) -> str:
    """Frames (file, line, function, code) and the exception type only: no messages, no locals."""
    lines = ["Traceback (most recent call last):"]
    for fs in traceback.extract_tb(exc.__traceback__):
        lines.append(f'  File "{fs.filename}", line {fs.lineno}, in {fs.name}')
        if fs.line:
            lines.append(f"    {fs.line.strip()[:200]}")
    lines.append(type(exc).__name__)
    return "\n".join(lines)


def _referenced(args: dict) -> set[Path]:
    out: set[Path] = set()
    for value in args.values():
        if isinstance(value, str) and value:
            try:
                out.add(rpath(value).resolve())
            except ValueError:
                pass
    return out


def cleanup_stale(callid: str, args: dict) -> None:
    """Delete files of earlier calls: io/ args and results (already read by the Mac), LLM requests
    and responses, unread token files and child job files. Files named in ``args`` are kept."""
    keep = _referenced(args)
    base = root()
    for sub in ("io", "llm", "secrets", "tmp"):
        d = base / sub
        if not d.is_dir():
            continue
        for p in d.iterdir():
            if not p.is_file():
                continue
            if sub == "io" and p.name.startswith(f"{callid}."):
                continue
            if p.resolve() in keep:
                continue
            _unlink(p)


def _part_list(args: dict) -> list[dict]:
    parts = args.get("parts")
    if not isinstance(parts, list) or not parts:
        raise ValueError("parts is empty")
    out = []
    for i, part in enumerate(parts):
        path = rpath(part.get("path"))
        if not path.is_file():
            raise FileNotFoundError(f"part {i} has not been uploaded")
        duration = part.get("duration_ms")
        out.append(
            {
                "path": str(path),
                "offset_ms": int(part.get("offset_ms") or 0),
                "duration_ms": None if duration is None else int(duration),
            }
        )
    return out


def flac_duration_ms(path: str | Path) -> int:
    """Duration from the FLAC STREAMINFO block (stdlib only)."""
    with open(path, "rb") as f:
        head = f.read(42)
    if len(head) < 42 or head[:4] != b"fLaC":
        raise ValueError("not a FLAC file")
    info = head[8:42]
    sample_rate = (info[10] << 12) | (info[11] << 4) | (info[12] >> 4)
    total = ((info[13] & 0x0F) << 32) | int.from_bytes(info[14:18], "big")
    if not sample_rate:
        raise ValueError("FLAC without a sample rate")
    return total * 1000 // sample_rate


def _durations(parts: list[dict]) -> list[int]:
    return [p["duration_ms"] if p["duration_ms"] is not None else flac_duration_ms(p["path"]) for p in parts]


# --- subprocess helpers ------------------------------------------------------------------------


def _logs_dir() -> Path:
    d = root() / "logs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def run_logged(cmd: list[str], log_name: str, *, timeout: float, env: dict | None = None) -> int:
    """Run a command with stdout/stderr appended to ``ROOT/logs/<log_name>`` (never printed)."""
    log_path = _logs_dir() / log_name
    with open(log_path, "ab") as logf:
        try:
            res = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=logf,
                stderr=subprocess.STDOUT,
                timeout=timeout,
                env=env,
                check=False,
                cwd=str(root()),
            )
        except subprocess.TimeoutExpired:
            return -1
        except OSError:
            return -2
    return res.returncode


def python_ok(code: str, timeout: float = 600) -> bool:
    try:
        res = subprocess.run(
            [sys.executable, "-c", code],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError):
        return False
    return res.returncode == 0


def python_output(code: str, timeout: float = 600) -> str:
    res = subprocess.run(
        [sys.executable, "-c", code],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"python check failed (exit {res.returncode})")
    return res.stdout


def pip_install(packages: list[str], *, constraints: Path | None = None) -> None:
    cmd = [sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", *packages]
    if constraints is not None:
        cmd += ["-c", str(constraints)]
    rc = run_logged(cmd, "pip.log", timeout=PIP_TIMEOUT)
    if rc != 0:
        raise RuntimeError(f"pip install {' '.join(packages)} failed (exit {rc}): {_tail(_logs_dir() / 'pip.log')}")


def run_child(kind: str, job: dict, *, env_extra: dict | None = None) -> dict:
    """Run ``python vv_worker.py <kind> JOB.json`` and relay its VVPROGRESS / VVLOG lines.

    The child writes ``{"ok", ...}`` to ``job["result"]``. Its stderr goes to ``ROOT/logs/<kind>.log``.
    Secrets are passed only through ``env_extra`` (the child's environment), never in the job file.
    """
    tmp = root() / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    stem = f"{kind.strip('_')}_{_state['callid'] or 'x'}"
    job_path = tmp / f"{stem}.job.json"
    res_path = tmp / f"{stem}.result.json"
    _unlink(res_path)
    job = dict(job, result=str(res_path))
    write_json(job_path, job)
    env = os.environ.copy()
    env.update(env_extra or {})
    env["PYTHONUNBUFFERED"] = "1"
    env["VV_COLAB_ROOT"] = str(root())
    err_path = _logs_dir() / f"{kind.strip('_')}.log"
    try:
        with open(err_path, "wb") as errf:
            proc = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()), kind, str(job_path)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=errf,
                env=env,
                cwd=str(root()),
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                line = line.strip()
                if line.startswith("VVPROGRESS "):
                    try:
                        emit_progress(float(line.split(None, 1)[1]))
                    except (IndexError, ValueError):
                        pass
                elif line.startswith("VVLOG "):
                    emit_log(line[len("VVLOG ") :])
                # anything else (library output) is dropped
            rc = proc.wait()
    finally:
        _unlink(job_path)
    try:
        result = read_json(res_path)
    except (OSError, ValueError):
        result = None
    finally:
        _unlink(res_path)
    if not isinstance(result, dict):
        raise RuntimeError(f"{kind.strip('_')} child exited with code {rc} without a result: {_tail(err_path)}")
    if not result.get("ok"):
        raise ChildFailed(str(result.get("error") or "child failed"), str(result.get("traceback") or ""))
    return result


def _decode_f32(path: str) -> bytes:
    """Decode an audio file to 16 kHz mono float32 little-endian samples with ffmpeg."""
    ffmpeg = shutil.which("ffmpeg") or "ffmpeg"
    res = subprocess.run(
        [ffmpeg, "-nostdin", "-v", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        check=False,
    )
    if res.returncode != 0:
        err = " ".join(res.stderr.decode("utf-8", "replace").split())[:300]
        raise RuntimeError(f"ffmpeg could not decode {Path(path).name}: {err}")
    return res.stdout


# --- ping -------------------------------------------------------------------------------------------


def gpu_name() -> str | None:
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        res = subprocess.run(
            [exe, "--query-gpu=name", "--format=csv,noheader"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    names = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    return names[0] if res.returncode == 0 and names else None


def ping(args: dict) -> dict:
    return {
        "python": platform.python_version(),
        "gpu": "fake" if args.get("fake") else gpu_name(),
        "worker": WORKER_VERSION,
    }


# --- asr_transcribe -----------------------------------------------------------------------------------


def fake_segments(parts: list[dict]) -> list[dict]:
    """One segment per part (``Colab テスト発話です（n）``) with one word per character."""
    out = []
    for i, (part, dur) in enumerate(zip(parts, _durations(parts), strict=True), 1):
        if dur < FAKE_MIN_MS:
            continue
        start = part["offset_ms"]
        end = start + dur
        text = f"Colab テスト発話です（{i}）"
        step = (end - start) / len(text)
        words = [
            {"start_ms": start + int(k * step), "end_ms": start + int((k + 1) * step), "text": ch, "p": 0.9}
            for k, ch in enumerate(text)
        ]
        out.append({"start_ms": start, "end_ms": end, "text": text, "confidence": 0.9, "words": words})
    return out


def ensure_asr_deps() -> list[str]:
    """Install faster-whisper + the CUDA 12 libraries once per VM; return their ``lib`` dirs."""
    state = root() / "state" / "asr_env.json"
    try:
        dirs = list(read_json(state)["lib_dirs"])  # type: ignore[index]
        if dirs and all(Path(d).is_dir() for d in dirs):
            return dirs
    except (OSError, ValueError, KeyError, TypeError):
        pass
    if not python_ok(ASR_CHECK):
        emit_log("installing faster-whisper and CUDA 12 libraries")
        t0 = time.monotonic()
        pip_install(ASR_PACKAGES)
        emit_log(f"pip done in {time.monotonic() - t0:.0f}s")
    dirs = [ln.strip() for ln in python_output(ASR_LIBDIRS_CODE).splitlines() if ln.strip()]
    missing = [d for d in dirs if not Path(d).is_dir()]
    if not dirs or missing:
        raise RuntimeError("CUDA 12 library directories were not found after installing nvidia-cublas/cudnn")
    write_json(state, {"lib_dirs": dirs})
    return dirs


def asr_transcribe(args: dict) -> dict:
    parts = _part_list(args)
    out = rpath(args.get("out"))
    model = str(args.get("model") or "large-v3")
    if args.get("fake"):
        segments = fake_segments(parts)
        write_json(out, segments)
        emit_progress(1.0)
        return {"segments": len(segments), "engine": "fake", "model": model}

    with _Range(0.0, 0.08):
        lib_dirs = ensure_asr_deps()
        emit_progress(1.0)
    ld = os.pathsep.join([*lib_dirs, os.environ.get("LD_LIBRARY_PATH", "")]).rstrip(os.pathsep)
    job = {
        "parts": parts,
        "out": str(out),
        "model": model,
        "device": str(args.get("device") or "cuda"),
        "compute_type": str(args.get("compute_type") or "float16"),
        "beam_size": int(args.get("beam_size") or 5),
        "vad_filter": bool(args.get("vad_filter", True)),
        "language": args.get("language") or None,
        "initial_prompt": args.get("initial_prompt") or None,
    }
    with _Range(0.08, 1.0):
        res = run_child("_asr_child", job, env_extra={"LD_LIBRARY_PATH": ld})
    return {
        "segments": int(res.get("segments") or 0),
        "engine": "faster-whisper",
        "model": model,
        "language": res.get("language"),
    }


def _ms(seconds: float | None) -> int:
    return int(round((seconds or 0.0) * 1000))


def convert_segment(seg: object, offset_ms: int, limit_ms: int) -> dict | None:
    """A faster-whisper Segment -> asr.json segment on the session timeline (like FasterWhisperEngine).

    ``confidence`` is the mean word probability (or ``exp(avg_logprob)`` without words); each word
    keeps its probability as ``p``. Times are clamped to the part and kept monotonic.
    """
    import math

    text = (getattr(seg, "text", "") or "").strip()
    if not text:
        return None
    start = min(offset_ms + _ms(getattr(seg, "start", 0.0)), limit_ms)
    end = min(max(start, offset_ms + _ms(getattr(seg, "end", 0.0))), limit_ms)
    words = []
    prev = start
    for w in getattr(seg, "words", None) or []:
        wtext = getattr(w, "word", "") or ""
        if not wtext.strip():
            continue
        ws = min(max(offset_ms + _ms(w.start), prev, start), end)
        we = min(max(offset_ms + _ms(w.end), ws), end)
        p = getattr(w, "probability", None)
        words.append({"start_ms": ws, "end_ms": we, "text": wtext, "p": None if p is None else float(p)})
        prev = ws
    ps = [w["p"] for w in words if w["p"] is not None]
    if ps:
        conf: float | None = sum(ps) / len(ps)
    elif getattr(seg, "avg_logprob", None) is not None:
        conf = math.exp(float(seg.avg_logprob))  # type: ignore[attr-defined]
    else:
        conf = None
    return {"start_ms": start, "end_ms": end, "text": text, "confidence": conf, "words": words}


def _asr_child(job: dict) -> dict:
    import numpy as np
    from faster_whisper import WhisperModel

    emit_log("loading whisper model")
    t0 = time.monotonic()
    model = WhisperModel(job["model"], device=job["device"], compute_type=job["compute_type"])
    emit_log(f"model loaded in {time.monotonic() - t0:.0f}s")
    emit_progress(0.1)
    parts = job["parts"]
    weights = [max(1, int(p["duration_ms"] or 0)) for p in parts]
    total = float(sum(weights))
    done = 0.0
    segments: list[dict] = []
    language = None
    t1 = time.monotonic()
    for part, weight in zip(parts, weights, strict=True):
        audio = np.frombuffer(_decode_f32(part["path"]), dtype=np.float32).copy()
        dur_ms = len(audio) * 1000 // SR
        offset = int(part["offset_ms"])
        segs, info = model.transcribe(
            audio,
            language=job["language"],
            beam_size=job["beam_size"],
            vad_filter=job["vad_filter"],
            initial_prompt=job["initial_prompt"],
            word_timestamps=True,
            condition_on_previous_text=False,
        )
        language = getattr(info, "language", None) or language
        for seg in segs:
            item = convert_segment(seg, offset, offset + dur_ms)
            if item is not None:
                segments.append(item)
            frac = min(1.0, _ms(getattr(seg, "end", 0.0)) / max(1, dur_ms))
            emit_progress(0.1 + 0.9 * (done + weight * frac) / total)
        done += weight
        emit_progress(0.1 + 0.9 * done / total)
    emit_log(f"transcribed {len(parts)} parts in {time.monotonic() - t1:.0f}s")
    segments.sort(key=lambda s: (s["start_ms"], s["end_ms"]))
    write_json(Path(job["out"]), segments)
    return {"ok": True, "segments": len(segments), "language": language}


# --- diarize -------------------------------------------------------------------------------------------


def _speaker_count(kwargs: dict) -> int:
    num = kwargs.get("num_speakers")
    if num:
        return max(1, int(num))
    n = max(2, int(kwargs.get("min_speakers") or 1))
    if kwargs.get("max_speakers"):
        n = min(n, int(kwargs["max_speakers"]))
    return max(1, n)


def fake_turns(parts: list[dict], kwargs: dict) -> list[dict]:
    """Exclusive turns of FAKE_TURN_MS alternating between speakers (two unless the count is fixed)."""
    n = _speaker_count(kwargs)
    total = max((p["offset_ms"] + d for p, d in zip(parts, _durations(parts), strict=True)), default=0)
    turns = []
    t = 0
    i = 0
    while total - t >= FAKE_MIN_MS:
        end = min(t + FAKE_TURN_MS, total)
        turns.append({"start_ms": t, "end_ms": end, "speaker": f"SPEAKER_{i % n:02d}"})
        i += 1
        t = end
    return turns


def ensure_pyannote() -> None:
    """Install pyannote.audio 4 once per VM, keeping the installed torch (constraints file)."""
    marker = root() / "state" / "pyannote_ready"
    if marker.is_file() or python_ok(PYANNOTE_CHECK):
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.touch()
        return
    emit_log("installing pyannote.audio")
    t0 = time.monotonic()
    constraints = None
    try:
        torch_version = python_output("import importlib.metadata as m; print(m.version('torch'))").strip()
    except (RuntimeError, OSError, subprocess.TimeoutExpired):
        torch_version = ""
    if torch_version:
        constraints = root() / "state" / "torch-constraints.txt"
        constraints.parent.mkdir(parents=True, exist_ok=True)
        constraints.write_text(f"torch=={torch_version}\n", encoding="utf-8")
    try:
        pip_install([PYANNOTE_PACKAGE], constraints=constraints)
    except RuntimeError:
        if constraints is None:
            raise
        emit_log("pyannote install with the torch pin failed; retrying without it")
        pip_install([PYANNOTE_PACKAGE])
    emit_log(f"pip done in {time.monotonic() - t0:.0f}s")
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.touch()


def diarize(args: dict) -> dict:
    token = None
    token_rel = args.get("token_path")
    if token_rel:
        tp = rpath(token_rel)
        try:
            token = tp.read_text(encoding="utf-8").strip() or None
        except FileNotFoundError:
            token = None
        finally:
            _unlink(tp)
    parts = _part_list(args)
    out = rpath(args.get("out"))
    raw = args.get("kwargs") or {}
    kwargs = {
        k: int(v) for k, v in raw.items() if k in ("num_speakers", "min_speakers", "max_speakers") and v is not None
    }
    pipeline = str(args.get("pipeline") or "")
    if args.get("fake"):
        turns = fake_turns(parts, kwargs)
        write_json(out, turns)
        emit_progress(1.0)
        return {"turns": len(turns), "speakers": len({t["speaker"] for t in turns})}

    if not pipeline:
        raise ValueError("pipeline is required")
    if not token:
        raise HubAccessError("no Hugging Face token was provided")
    with _Range(0.0, 0.1):
        ensure_pyannote()
        emit_progress(1.0)
    job = {"parts": parts, "out": str(out), "pipeline": pipeline, "kwargs": kwargs}
    env = {"HF_TOKEN": token, "PYANNOTE_METRICS_ENABLED": "0", "HF_HUB_DISABLE_TELEMETRY": "1"}
    with _Range(0.1, 1.0):
        res = run_child("_diarize_child", job, env_extra=env)
    token = None
    return {"turns": int(res.get("turns") or 0), "speakers": int(res.get("speakers") or 0)}


def _hub_error(exc: BaseException, name: str) -> BaseException | None:
    """huggingface_hub errors by class name (version independent), like pyannote_backend.map_hub_error."""
    seen: list[BaseException] = []
    cur: BaseException | None = exc
    while cur is not None and cur not in seen:
        seen.append(cur)
        names = {c.__name__ for c in type(cur).__mro__}
        status = getattr(getattr(cur, "response", None), "status_code", None)
        if names & {"GatedRepoError", "RepositoryNotFoundError"} or status in (401, 403):
            return HubAccessError(f"access to {name} was denied (terms not accepted or invalid token)")
        if names & {"LocalEntryNotFoundError", "OfflineModeIsEnabled", "ConnectionError", "ConnectTimeout"}:
            return HubNetworkError(f"{name} could not be downloaded")
        cur = cur.__cause__ or cur.__context__
    return None


class _Hook:
    """pyannote progress hook -> VVPROGRESS (0.1..1.0 of the child's range)."""

    def __call__(self, step_name, step_artifact=None, file=None, total=None, completed=None, **_) -> None:
        rng = HOOK_STEP_RANGES.get(step_name)
        if rng is None:
            return
        lo, hi = rng
        frac = 1.0
        if total and completed is not None:
            frac = min(max(completed / total, 0.0), 1.0)
        emit_progress(0.1 + 0.9 * (lo + (hi - lo) * frac))


def _diarize_child(job: dict) -> dict:
    import inspect

    os.environ["PYANNOTE_METRICS_ENABLED"] = "0"
    token = os.environ.pop("HF_TOKEN", None)
    import numpy as np
    import torch
    from pyannote.audio import Pipeline

    try:
        from pyannote.audio.telemetry import set_telemetry_metrics

        set_telemetry_metrics(False)
    except Exception:  # noqa: BLE001 - absent in some versions; the env var is set
        pass

    parts = job["parts"]
    chunks = []
    for part in parts:
        chunks.append((int(part["offset_ms"]) * SR // 1000, np.frombuffer(_decode_f32(part["path"]), dtype=np.float32)))
    n = max((off + len(x) for off, x in chunks), default=0)
    audio = np.zeros(n, dtype=np.float32)
    for off, x in chunks:
        audio[off : off + len(x)] = x
    del chunks
    emit_progress(0.05)

    name = job["pipeline"]
    kwarg = "token"
    try:
        params = inspect.signature(Pipeline.from_pretrained).parameters
        if "token" not in params and "use_auth_token" in params:
            kwarg = "use_auth_token"
    except (TypeError, ValueError):
        pass
    emit_log("loading pyannote pipeline")
    t0 = time.monotonic()
    try:
        pipeline = Pipeline.from_pretrained(name, **({kwarg: token} if token else {}))
    except Exception as e:
        mapped = _hub_error(e, name)
        if mapped is not None:
            raise mapped from None
        raise
    token = None
    if pipeline is None:
        raise HubAccessError(f"access to {name} was denied (terms not accepted or invalid token)")
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    pipeline.to(device)
    emit_log(f"pipeline loaded on {device.type} in {time.monotonic() - t0:.0f}s")
    emit_progress(0.1)

    t1 = time.monotonic()
    waveform = torch.from_numpy(audio).unsqueeze(0)
    output = pipeline({"waveform": waveform, "sample_rate": SR}, hook=_Hook(), **job["kwargs"])
    ann = output
    for attr in ("exclusive_speaker_diarization", "speaker_diarization"):
        cand = getattr(output, attr, None)
        if cand is not None:
            ann = cand
            break
    if hasattr(ann, "itertracks"):
        pairs = [(seg, label) for seg, _track, label in ann.itertracks(yield_label=True)]
    else:
        pairs = [(item[0], item[-1]) for item in ann]
    turns = []
    for seg, label in pairs:
        s, e = int(round(float(seg.start) * 1000)), int(round(float(seg.end) * 1000))
        if e > s:
            turns.append({"start_ms": s, "end_ms": e, "speaker": str(label)})
    turns.sort(key=lambda t: (t["start_ms"], t["end_ms"], t["speaker"]))
    emit_log(f"diarized in {time.monotonic() - t1:.0f}s")
    write_json(Path(job["out"]), turns)
    return {"ok": True, "turns": len(turns), "speakers": len({t["speaker"] for t in turns})}


# --- llm_setup (Ollama) ------------------------------------------------------------------------


def _opener() -> urllib.request.OpenerDirector:
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never via a proxy


def ollama_get(path: str, timeout: float = 5.0) -> dict | None:
    try:
        with _opener().open(ollama_url() + path, timeout=timeout) as resp:
            data = json.loads(resp.read() or b"{}")
            return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return None


def find_ollama() -> str | None:
    exe = shutil.which("ollama")
    if exe:
        return exe
    for cand in ("/usr/local/bin/ollama", "/usr/bin/ollama", "/bin/ollama"):
        if os.access(cand, os.X_OK):
            return cand
    return None


def ensure_ollama_installed() -> str:
    exe = find_ollama()
    if exe:
        return exe
    emit_log("installing ollama")
    t0 = time.monotonic()
    env = dict(os.environ, DEBIAN_FRONTEND="noninteractive")
    if shutil.which("zstd") is None and shutil.which("apt-get"):
        # newer install.sh downloads a .tar.zst archive
        if run_logged(["apt-get", "install", "-y", "-q", "zstd"], "apt.log", timeout=600, env=env) != 0:
            run_logged(["apt-get", "update", "-q"], "apt.log", timeout=600, env=env)
            if run_logged(["apt-get", "install", "-y", "-q", "zstd"], "apt.log", timeout=600, env=env) != 0:
                emit_log("zstd could not be installed; trying the ollama installer anyway")
    curl = shutil.which("curl")
    if curl is None:
        raise RuntimeError("curl is not available on the VM; cannot install ollama")
    script = root() / "tmp" / "ollama_install.sh"
    script.parent.mkdir(parents=True, exist_ok=True)
    rc = run_logged([curl, "-fsSL", "-o", str(script), OLLAMA_INSTALL_URL], "ollama_install.log", timeout=300)
    if rc != 0:
        raise RuntimeError(f"downloading the ollama installer failed (exit {rc})")
    rc = run_logged(["sh", str(script)], "ollama_install.log", timeout=OLLAMA_INSTALL_TIMEOUT, env=env)
    _unlink(script)
    exe = find_ollama()
    if exe is None:
        raise RuntimeError(f"ollama install failed (exit {rc}): {_tail(_logs_dir() / 'ollama_install.log')}")
    emit_log(f"ollama installed in {time.monotonic() - t0:.0f}s")
    return exe


def ensure_ollama_running(exe: str) -> str:
    """Start ``ollama serve`` (own session, survives this call) unless it already answers. Returns the version."""
    info = ollama_get("/api/version", timeout=2)
    if info is not None:
        return str(info.get("version") or "")
    emit_log("starting ollama serve")
    log_path = _logs_dir() / "ollama.log"
    env = dict(os.environ, OLLAMA_HOST=ollama_host())
    with open(log_path, "ab") as logf:
        proc = subprocess.Popen(
            [exe, "serve"],
            stdin=subprocess.DEVNULL,
            stdout=logf,
            stderr=subprocess.STDOUT,
            env=env,
            cwd=str(root()),
            start_new_session=True,
        )
    _SERVERS.append(proc)  # keep a reference in the (persistent) kernel; the server outlives this call
    state = root() / "state"
    state.mkdir(parents=True, exist_ok=True)
    (state / "ollama.pid").write_text(str(proc.pid), encoding="utf-8")
    deadline = time.monotonic() + OLLAMA_START_TIMEOUT
    while time.monotonic() < deadline:
        info = ollama_get("/api/version", timeout=2)
        if info is not None:
            return str(info.get("version") or "")
        rc = proc.poll()
        if rc is not None:
            raise RuntimeError(f"ollama serve exited with code {rc}: {_tail(log_path)}")
        time.sleep(1.0)
    raise TimeoutError(f"ollama serve did not answer within {OLLAMA_START_TIMEOUT}s: {_tail(log_path)}")


def _model_present(wanted: str, names: list[str]) -> bool:
    return wanted in names or (":" not in wanted and f"{wanted}:latest" in names)


def _ollama_models() -> list[str]:
    tags = ollama_get("/api/tags", timeout=10) or {}
    return [str(m.get("name") or m.get("model") or "") for m in tags.get("models") or [] if isinstance(m, dict)]


def ensure_ollama_model(model: str) -> None:
    if _model_present(model, _ollama_models()):
        emit_progress(1.0)
        return
    emit_log("pulling the ollama model")
    t0 = time.monotonic()
    body = json.dumps({"model": model, "name": model, "stream": True}).encode()
    req = urllib.request.Request(
        ollama_url() + "/api/pull", data=body, method="POST", headers={"Content-Type": "application/json"}
    )
    layers: dict[str, tuple[int, int]] = {}
    with _opener().open(req, timeout=600) as resp:
        for raw in resp:
            raw = raw.strip()
            if not raw:
                continue
            try:
                ev = json.loads(raw)
            except ValueError:
                continue
            if ev.get("error"):
                raise RuntimeError(f"ollama pull {model} failed: {str(ev['error'])[:300]}")
            digest, total, done = ev.get("digest"), ev.get("total"), ev.get("completed")
            if digest and total:
                layers[str(digest)] = (int(done or 0), int(total))
                all_done = sum(d for d, _ in layers.values())
                all_total = sum(t for _, t in layers.values())
                emit_progress(0.98 * all_done / max(1, all_total))
    if not _model_present(model, _ollama_models()):
        raise RuntimeError(f"ollama pull {model} finished but the model is not listed")
    emit_log(f"model pulled in {time.monotonic() - t0:.0f}s")
    emit_progress(1.0)


def llm_setup(args: dict) -> dict:
    model = str(args.get("model") or "").strip()
    if not model:
        raise ValueError("model is required")
    if args.get("fake"):
        emit_progress(1.0)
        return {"model": model, "ollama": "fake"}
    info = ollama_get("/api/version", timeout=2)
    if info is not None:  # already serving (an earlier call on this VM)
        version = str(info.get("version") or "")
    else:
        with _Range(0.0, 0.1):
            exe = ensure_ollama_installed()
        with _Range(0.1, 0.15):
            version = ensure_ollama_running(exe)
    with _Range(0.15, 1.0):
        ensure_ollama_model(model)
    return {"model": model, "ollama": version}


# --- http_proxy -------------------------------------------------------------------------------------


def _json_response(status: int, obj: object) -> tuple[int, list[list[str]], bytes]:
    return status, [["Content-Type", "application/json; charset=utf-8"]], json.dumps(obj, ensure_ascii=False).encode()


def fake_ollama(method: str, path: str, body: bytes) -> tuple[int, list[list[str]], bytes]:
    """Ollama-shaped answers for tests: /api/version, /api/tags, /api/chat (fixed Markdown), /api/generate."""
    route = path.split("?", 1)[0]
    if route == "/api/version":
        return _json_response(200, {"version": "0.0.0-fake"})
    if route == "/api/tags":
        return _json_response(200, {"models": []})
    if route == "/api/chat" and method == "POST":
        try:
            req = json.loads(body or b"{}")
        except ValueError:
            return _json_response(400, {"error": "invalid JSON"})
        messages = req.get("messages") or []
        system = next((str(m.get("content") or "") for m in messages if m.get("role") == "system"), "")
        content = FAKE_TITLE if system.startswith(FAKE_TITLE_TAG) else FAKE_SUMMARY
        return _json_response(
            200,
            {
                "model": req.get("model"),
                "created_at": "2026-01-01T00:00:00Z",
                "message": {"role": "assistant", "content": content},
                "done": True,
                "done_reason": "stop",
            },
        )
    if route == "/api/generate" and method == "POST":
        return _json_response(200, {})
    return _json_response(404, {"error": "not found"})


def http_proxy(args: dict) -> dict:
    """Forward one HTTP request file to Ollama on 127.0.0.1:11434 and write the response file.

    Returns ``{"status": n}``; on a timeout or a refused connection ``{"status": 0, "error":
    "timeout" | "connect"}`` (no response file). The request file is deleted as soon as it is read.
    """
    req_path = rpath(args.get("request"))
    resp_path = rpath(args.get("response"))
    try:
        req = read_json(req_path)
    finally:
        _unlink(req_path)
    if not isinstance(req, dict):
        raise ValueError("invalid request file")
    method = str(req.get("method") or "GET").upper()
    path = str(req.get("path") or "/")
    if not path.startswith("/"):
        raise ValueError("request path must start with /")
    headers = {}
    for item in req.get("headers") or []:
        k, v = str(item[0]), str(item[1])
        if k.lower() not in HOP_HEADERS:
            headers[k] = v
    body = base64.b64decode(req.get("body_b64") or "")
    timeout = args.get("timeout")
    timeout = DEFAULT_PROXY_TIMEOUT if timeout is None else max(1.0, float(timeout))

    if args.get("fake"):
        status, resp_headers, data = fake_ollama(method, path, body)
    else:
        request = urllib.request.Request(
            ollama_url() + path, data=body if (body or method in ("POST", "PUT", "PATCH")) else None, method=method
        )
        for k, v in headers.items():
            request.add_header(k, v)
        try:
            with _opener().open(request, timeout=timeout) as resp:
                status = int(resp.status)
                resp_headers = [[k, v] for k, v in resp.headers.items()]
                data = resp.read()
        except urllib.error.HTTPError as e:
            status = int(e.code)
            resp_headers = [[k, v] for k, v in (e.headers or {}).items()]
            data = e.read() or b""
        except TimeoutError:
            return {"status": 0, "error": "timeout"}
        except urllib.error.URLError as e:
            if isinstance(e.reason, TimeoutError):
                return {"status": 0, "error": "timeout"}
            return {"status": 0, "error": "connect"}
        except ConnectionError:
            return {"status": 0, "error": "connect"}
    resp_headers = [[k, v] for k, v in resp_headers if k.lower() not in HOP_HEADERS]
    write_json(resp_path, {"status": status, "headers": resp_headers, "body_b64": base64.b64encode(data).decode()})
    return {"status": status}


# --- dispatch ------------------------------------------------------------------------------------------

FUNCS = {
    "ping": ping,
    "asr_transcribe": asr_transcribe,
    "diarize": diarize,
    "llm_setup": llm_setup,
    "http_proxy": http_proxy,
}


def _selftest_child(job: dict) -> dict:
    """Exercises :func:`run_child` in tests: progress, a dropped noise line, env presence (never values)."""
    emit_log("selftest child running")
    print("library noise that must not be relayed", flush=True)
    emit_progress(0.5)
    if job.get("fail"):
        raise RuntimeError("selftest failure")
    emit_progress(1.0)
    return {"ok": True, "env": {name: bool(os.environ.get(name)) for name in job.get("env_names") or []}}


CHILDREN = {"_asr_child": _asr_child, "_diarize_child": _diarize_child, "_selftest_child": _selftest_child}


def _error_payload(exc: BaseException) -> dict:
    if isinstance(exc, ChildFailed):
        return {"ok": False, "error": _short(exc), "traceback": exc.remote_traceback}
    return {"ok": False, "error": f"{type(exc).__name__}: {_short(exc)}", "traceback": safe_traceback(exc)}


def dispatch(callid: str) -> None:
    """Read ``io/<callid>.args.json``, run the function and write ``io/<callid>.result.json``."""
    if not isinstance(callid, str) or not CALLID_RE.match(callid):
        emit_log("invalid call id")
        print(f"VVDONE {str(callid)[:64]}", flush=True)
        return
    _state.update(progress=-1.0, callid=callid, lo=0.0, hi=1.0)
    io_dir = root() / "io"
    io_dir.mkdir(parents=True, exist_ok=True)
    args_path = io_dir / f"{callid}.args.json"
    result_path = io_dir / f"{callid}.result.json"
    func = "?"
    t0 = time.monotonic()
    try:
        try:
            req = read_json(args_path)
        finally:
            _unlink(args_path)
        if not isinstance(req, dict):
            raise ValueError("invalid args file")
        func = str(req.get("func") or "")
        args = req.get("args") or {}
        if not isinstance(args, dict):
            raise ValueError("args must be an object")
        try:
            cleanup_stale(callid, args)
        except OSError:
            pass
        fn = FUNCS.get(func)
        if fn is None:
            raise ValueError(f"unknown function: {func[:40]}")
        emit_log(f"{func} started")
        payload = {"ok": True, "result": fn(args)}
        emit_log(f"{func} finished in {time.monotonic() - t0:.1f}s")
    except Exception as e:  # noqa: BLE001 - reported through the result file
        payload = _error_payload(e)
        emit_log(f"{func[:40]} failed with {type(e).__name__}")
    write_json(result_path, payload)
    print(f"VVDONE {callid}", flush=True)


def _child_main(argv: list[str]) -> int:
    """``python vv_worker.py <_asr_child|_diarize_child> JOB.json``: writes ``{"ok", ...}`` to job["result"]."""
    if len(argv) != 2 or argv[0] not in CHILDREN:
        print("VVLOG usage: vv_worker.py <child> JOB.json", flush=True)
        return 2
    job_path = Path(argv[1])
    job = read_json(job_path)
    assert isinstance(job, dict)
    try:
        payload = CHILDREN[argv[0]](job)
    except Exception as e:  # noqa: BLE001 - reported through the result file
        payload = {"ok": False, "error": f"{type(e).__name__}: {_short(e)}", "traceback": safe_traceback(e)}
    write_json(Path(job["result"]), payload)
    return 0 if payload.get("ok") else 1


if __name__ == "__main__":
    sys.exit(_child_main(sys.argv[1:]))
