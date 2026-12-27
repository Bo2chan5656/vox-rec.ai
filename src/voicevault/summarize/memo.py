"""The user's memo about a recording: text given to the LLM as context (design §22).

One memo per recording (``sessions.memo``). This module only knows the text itself; the prompts that use
it are in :mod:`voicevault.summarize.summarize` and :mod:`voicevault.qa.prompt`. Memo text is never logged.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

MAX_MEMO_CHARS = 20_000
"""Longest memo that can be stored. How much of it is sent is ``summary.memo_max_chars`` / ``qa.memo_max_chars``."""

MAX_MEMO_FILE_BYTES = 1_000_000

TRUNCATED_MARK = "…（以下省略）"


def normalize_memo(text: str | None) -> str | None:
    """The memo as stored: LF line ends, no blank space around it; None when nothing is left.

    Raises ValueError (message for the user) when it is longer than :data:`MAX_MEMO_CHARS`.
    """
    value = (text or "").replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "").strip()
    if len(value) > MAX_MEMO_CHARS:
        raise ValueError(f"メモは {MAX_MEMO_CHARS:,} 文字以内にしてください（いま {len(value):,} 文字）。")
    return value or None


def memo_hash(memo: str | None) -> str | None:
    """Identifies the memo a summary was made with (``summaries.memo_hash``); None = without a memo."""
    if not memo or not memo.strip():
        return None
    return hashlib.sha256(memo.encode("utf-8")).hexdigest()


def read_memo_file(path: Path) -> str:
    """Text of a memo file (UTF-8, UTF-16 with a BOM, or Shift_JIS). ValueError (message for the user) otherwise."""
    path = Path(path).expanduser()
    try:
        if path.stat().st_size > MAX_MEMO_FILE_BYTES:
            raise ValueError(f"{path.name}: ファイルが大きすぎます。テキストのファイルを指定してください。")
        data = path.read_bytes()
    except OSError as e:
        raise ValueError(f"{path.name}: 読み込めません（{e.strerror or e}）") from e
    if data[:2] in (b"\xff\xfe", b"\xfe\xff"):
        encodings = ["utf-16"]
    elif b"\x00" in data:
        encodings = []
    else:
        encodings = ["utf-8-sig", "cp932"]
    for encoding in encodings:
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError(
        f"{path.name}: テキストとして読み込めません。txt や md などのテキストのファイルを指定してください。"
    )


def truncate_lines(text: str, max_chars: int, *, mark: str = TRUNCATED_MARK) -> str:
    """``text`` cut at a line boundary so that the result (with ``mark`` on its own line) has at most
    ``max_chars`` characters. A first line that alone is too long is cut inside the line."""
    if len(text) <= max_chars:
        return text
    room = max_chars - len(mark) - 1
    if room <= 0:
        return ""
    kept: list[str] = []
    size = 0
    for line in text.split("\n"):
        add = len(line) + (1 if kept else 0)
        if size + add > room:
            break
        kept.append(line)
        size += add
    if not kept or not "".join(kept).strip():
        return text[:room].rstrip() + "\n" + mark
    return "\n".join(kept).rstrip() + "\n" + mark
