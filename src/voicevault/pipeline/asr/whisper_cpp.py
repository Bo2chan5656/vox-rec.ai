"""whisper.cpp engine: runs ``whisper-cli`` as a subprocess (owner: C; ASR-01, ASR-03).

Verified against ggml-org/whisper.cpp ``examples/cli`` (cli.cpp / README, 2026-11):

- flags: ``-m FNAME`` model, ``-f FNAME`` input, ``-l LANG``, ``-t N`` threads, ``--prompt PROMPT``,
  ``-mc N`` max text context (0 = no conditioning on previous text, which also drops the
  prompt), ``-ojf`` (= ``-oj`` + full JSON, which also turns on token timestamps), ``-of FNAME``
  output path without extension (``.json`` is appended), ``-np`` no prints. Metal is used by
  default on Apple Silicon builds (``-ng`` disables the GPU).
- ``-ojf`` JSON: ``{"transcription": [{"timestamps": {...}, "offsets": {"from": ms, "to": ms},
  "text": str, "tokens": [{"text", "timestamps"?, "offsets"?: {"from","to"} (ms), "id", "p",
  "t_dtw_start"?, "t_dtw"}]}]}``. Token offsets are present only when the token has timestamps;
  ``t_dtw`` is in 10 ms units (-1 without ``-dtw``). Only ``"`` and ``\\`` are escaped, so raw
  control characters may appear (parsed with ``strict=False``); builds before the UTF-8 merge fix
  may split a multi-byte character across tokens (merged here).
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
import tempfile
from pathlib import Path

import soundfile as sf

from voicevault.pipeline.asr.base import AsrSegment, AsrWord

log = logging.getLogger("voicevault.asr.whisper_cpp")

SPECIAL_TOKEN_RE = re.compile(r"^\s*(\[_[^\]]*\]|<\|[^|>]*\|>)\s*$")
STDERR_TAIL_LINES = 20


def timeout_for(duration_s: float) -> float:
    """Generous timeout: model load + up to 4x real time (CPU fallback without Metal)."""
    return 300.0 + 4.0 * max(0.0, duration_s)


def build_command(
    *,
    binary: str,
    model_path: Path,
    wav_path: Path,
    out_base: Path,
    language: str,
    initial_prompt: str | None,
    threads: int | None,
    extra_args: list[str] | None = None,
) -> list[str]:
    cmd = [
        binary,
        "-m",
        str(model_path),
        "-f",
        str(wav_path),
        "-l",
        language or "auto",
        "-ojf",
        "-of",
        str(out_base),
        "-np",
    ]
    if threads:
        cmd += ["-t", str(int(threads))]
    if initial_prompt:
        # The prompt only conditions the decoder through the text context, so keep the context.
        cmd += ["--prompt", initial_prompt]
    else:
        # Like condition_on_previous_text=False: avoids repetition loops carrying across windows.
        cmd += ["-mc", "0"]
    cmd += list(extra_args or [])
    return cmd


def _fix_text(s: str) -> str:
    """Re-decode a surrogate-escaped string, replacing invalid UTF-8."""
    return s.encode("utf-8", "surrogateescape").decode("utf-8", "replace")


def _incomplete_utf8(b: bytes) -> bool:
    try:
        b.decode("utf-8")
        return False
    except UnicodeDecodeError as e:
        return e.reason == "unexpected end of data"


def _token_times(tok: dict) -> tuple[int | None, int | None]:
    off = tok.get("offsets")
    if isinstance(off, dict) and "from" in off and "to" in off:
        return int(off["from"]), int(off["to"])
    t0, t1 = tok.get("t_dtw_start"), tok.get("t_dtw")
    s = int(float(t0) * 10) if t0 is not None and float(t0) >= 0 else None
    e = int(float(t1) * 10) if t1 is not None and float(t1) >= 0 else None
    return s, e


def _merge_tokens(tokens: list[dict]) -> list[dict]:
    """Drop special tokens and merge tokens that split one UTF-8 character (older builds)."""
    out: list[dict] = []
    pending: dict | None = None
    for tok in tokens:
        text = str(tok.get("text", ""))
        if pending is None and SPECIAL_TOKEN_RE.match(text):
            continue
        s, e = _token_times(tok)
        p = tok.get("p")
        cur = {
            "bytes": text.encode("utf-8", "surrogateescape"),
            "start": s,
            "end": e,
            "ps": [] if p is None else [float(p)],
        }
        if pending is not None:
            pending["bytes"] += cur["bytes"]
            if e is not None:
                pending["end"] = e
            if pending["start"] is None:
                pending["start"] = s
            pending["ps"] += cur["ps"]
            cur = pending
            pending = None
        if _incomplete_utf8(cur["bytes"]) and len(cur["bytes"]) < 16:
            pending = cur
            continue
        out.append(cur)
    if pending is not None:
        out.append(pending)
    merged = []
    for m in out:
        text = m["bytes"].decode("utf-8", "replace")
        if not text.strip():
            continue
        p = sum(m["ps"]) / len(m["ps"]) if m["ps"] else None
        merged.append({"text": text, "start": m["start"], "end": m["end"], "p": p})
    return merged


def parse_output(data: bytes | str) -> list[AsrSegment]:
    """Parse the ``-ojf`` JSON written by whisper-cli into segments (times relative to the file)."""
    text = data.decode("utf-8", "surrogateescape") if isinstance(data, bytes) else data
    doc = json.loads(text, strict=False)
    segments: list[AsrSegment] = []
    for item in doc.get("transcription") or []:
        off = item.get("offsets") or {}
        seg_start = int(off.get("from", 0))
        seg_end = max(seg_start, int(off.get("to", seg_start)))
        seg_text = _fix_text(str(item.get("text", ""))).strip()
        toks = _merge_tokens(item.get("tokens") or [])
        words: list[AsrWord] = []
        n = len(toks)
        prev_end = seg_start
        for i, t in enumerate(toks):
            s, e = t["start"], t["end"]
            if s is None or e is None:  # no timestamps: spread evenly over the segment
                span = seg_end - seg_start
                s = seg_start + span * i // max(n, 1)
                e = seg_start + span * (i + 1) // max(n, 1)
            s = min(max(s, prev_end, seg_start), seg_end)
            e = min(max(e, s), seg_end)
            words.append(AsrWord(start_ms=s, end_ms=e, text=t["text"], p=t["p"]))
            prev_end = s
        if not seg_text and words:
            seg_text = "".join(w.text for w in words).strip()
        if not seg_text:
            continue
        ps = [w.p for w in words if w.p is not None]
        conf = sum(ps) / len(ps) if ps else None
        segments.append(AsrSegment(start_ms=seg_start, end_ms=seg_end, text=seg_text, confidence=conf, words=words))
    return segments


def _stderr_tail(stderr: str | bytes | None) -> str:
    if not stderr:
        return ""
    if isinstance(stderr, bytes):
        stderr = stderr.decode("utf-8", "replace")
    return "\n".join(stderr.strip().splitlines()[-STDERR_TAIL_LINES:])


class WhisperCppEngine:
    name = "whisper_cpp"

    def __init__(
        self,
        *,
        binary: str,
        model_path: Path,
        threads: int | None = None,
        extra_args: list[str] | None = None,
    ) -> None:
        self.binary = binary
        self.model_path = Path(model_path)
        self.model_name = self.model_path.name
        self.threads = threads
        self.extra_args = list(extra_args or [])

    def transcribe(
        self, wav_path: Path, *, language: str = "ja", initial_prompt: str | None = None
    ) -> list[AsrSegment]:
        wav_path = Path(wav_path)
        try:
            duration_s = sf.info(str(wav_path)).duration
        except RuntimeError:
            duration_s = 0.0
        with tempfile.TemporaryDirectory(prefix="vv-whisper-") as td:
            out_base = Path(td) / "out"
            cmd = build_command(
                binary=self.binary,
                model_path=self.model_path,
                wav_path=wav_path,
                out_base=out_base,
                language=language,
                initial_prompt=initial_prompt,
                threads=self.threads,
                extra_args=self.extra_args,
            )
            log.debug("running %s", cmd[0])
            try:
                res = subprocess.run(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    timeout=timeout_for(duration_s),
                    check=False,
                )
            except subprocess.TimeoutExpired as e:
                raise RuntimeError(
                    f"whisper-cli がタイムアウトしました（{timeout_for(duration_s):.0f} 秒）。\n"
                    f"{_stderr_tail(e.stderr)}"
                ) from e
            if res.returncode != 0:
                raise RuntimeError(
                    f"whisper-cli が失敗しました（終了コード {res.returncode}）。\n{_stderr_tail(res.stderr)}"
                )
            out_json = out_base.with_suffix(".json")
            if not out_json.is_file():
                raise RuntimeError(f"whisper-cli の出力（JSON）がありません。\n{_stderr_tail(res.stderr)}")
            return parse_output(out_json.read_bytes())

    def close(self) -> None:
        return None
