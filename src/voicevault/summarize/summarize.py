"""Step ``summarize`` and on-demand re-summarization (owner: D2; design §9; SUM-01..04).

Flow: transcript lines ``[HH:MM:SS] name: text`` -> single pass if short, else map (partial notes per
chunk) and reduce (recursively while the notes are still too long). Every request is checked against
``llm.num_ctx`` (SUM-01): ~1 token per character is assumed, so a request is allowed to fill at most
80% of the context (the rest is reserved for the answer); anything larger is split further instead of
being silently truncated by the server.

Sizing: transcript chunks (single pass / map) are at most ``llm.chunk_chars`` and must fit the
context budget. The reduce input is limited by the context budget only (``0.8 * num_ctx -
OUTPUT_RESERVE`` minus the prompt), not by ``llm.chunk_chars``, so the notes of a long recording are
usually merged in one final reduce call.

When the notes do not fit into one reduce request, they are merged hierarchically (at most
``MAX_REDUCE_LEVELS`` levels). Intermediate reduce calls (a level with several batches) get a length
instruction appended to the rendered user prompt (templates are user-editable, so it is added outside
them) asking for about ``0.7 * limit / batches`` characters, so that their outputs fit together into
one batch at the next level. When packing cannot reduce the number of notes any more (every
neighbouring pair is too long), each note longer than its share of the limit is condensed on its own
with the same instruction; if condensing does not shorten the notes, or the levels run out, the
summary fails with an error that points at ``llm.num_ctx``. The final reduce call never carries the
instruction.

The recording's memo (design §22) is attached to every request in one place
(:meth:`Summarizer._messages`): behind the user prompt, followed by what to do with it, so all the sizing
above includes it. At most ``summary.memo_max_chars`` characters and
half of the request budget are sent; when a small ``num_ctx`` would leave map-reduce no room to work, less.
Without a memo the requests are exactly the ones described above. The title request never gets the memo.

Runaway output (design §12 D2): every reply goes through :func:`guarded_chat`. Replies are capped by
``llm.max_output_tokens``; a reply cut by the cap is cleaned with :func:`collapse_repetition` and
the call is retried once with a higher temperature and a stronger ``repeat_penalty``. When the retry
is cut too, the less repetitive cleaned reply is used (a warning is logged; the summary never fails
only because of the cap).

Privacy: transcript and summary text are never logged above DEBUG.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING

from voicevault.models import Segment, Session, Speaker, speaker_display
from voicevault.summarize import llm
from voicevault.summarize.memo import memo_hash, truncate_lines
from voicevault.summarize.names import merge_pairs, with_merged_names
from voicevault.summarize.repetition import collapse_repetition, repeated_lines
from voicevault.summarize.templates import Template, TemplateNotFoundError, load_template, render

if TYPE_CHECKING:
    from voicevault.config import Config
    from voicevault.db import Repository
    from voicevault.models import Summary
    from voicevault.pipeline.context import StepContext

log = logging.getLogger("voicevault.summarize")

EMPTY_SUMMARY = "発話が検出されませんでした。"
CTX_FILL = 0.8  # a request may use at most this share of num_ctx
OUTPUT_RESERVE = 1500  # tokens kept free for the model's answer
MESSAGE_OVERHEAD = 8  # tokens per chat message (role markers etc.)
MIN_CHUNK_CHARS = 400
MAX_REDUCE_LEVELS = 6
INTERMEDIATE_SHARE = 0.7  # an intermediate summary aims at this share of its slot in the next batch
NOTE_HEADER_CHARS = 20  # per note in a batch: separator and "【パート i/n】" header
BLOCK_MAX_MS = 60_000  # merged same-speaker blocks are at most this long, to keep timestamps useful
BLOCK_MAX_GAP_MS = 10_000
TITLE_MAX_CHARS = 30
RETRY_TEMPERATURE_STEP = 0.2  # a reply cut by the output cap is retried this much hotter (max 1.0)
RETRY_REPEAT_PENALTY = 1.15
# Map-reduce keeps at least this much room next to the memo: two partial notes of the smallest size.
MEMO_BODY_RESERVE = 2 * (MIN_CHUNK_CHARS + NOTE_HEADER_CHARS)

MEMO_HEADER = "--- 利用者のメモ（参考資料） ---"
MEMO_END = "--- メモここまで ---"
# What to do with the memo, written right behind it. Short and concrete on purpose: qwen3:8b ignored the memo when
# it stood before the transcript, or when these rules were a list or in the system prompt (measured, design §22).
MEMO_TASKS = {
    "single": "上の文字起こしを、このメモに合わせて要約してください。",
    "map": "上の文字起こしから、このメモに合わせて部分メモを作ってください。",
    "reduce": "上の部分メモを、このメモに合わせて要約してください。",
}
MEMO_RULES = (
    "メモに重視する点や書き方の希望があれば最優先で従い、固有名詞はメモの表記で書きます。"
    "メモにしかない予定や事実は書きません。話者名は文字起こしのまま使います。"
)

_HEADING_RE = re.compile(r"^(#{1,6})([ \t]+\S.*)$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")


# --- transcript formatting -------------------------------------------------------------------


@dataclass
class Block:
    """Consecutive segments of one speaker merged into a single paragraph."""

    start_ms: int
    end_ms: int
    label: str | None
    name: str | None  # display name; None when there is no diarization for this block
    text: str


def format_ts(ms: int) -> str:
    """``[HH:MM:SS]`` without brackets: ``83000`` -> ``00:01:23``."""
    s = max(0, int(ms)) // 1000
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def speaker_names(segments: list[Segment], speakers: list[Speaker]) -> dict[str, str]:
    """label -> display name. Unnamed speakers become 「話者1」「話者2」… by sorted label."""
    by_label = {sp.label: sp.display_name for sp in speakers}
    labels = sorted(set(by_label) | {s.speaker for s in segments if s.speaker})
    return {lab: speaker_display(lab, by_label.get(lab), i) for i, lab in enumerate(labels)}


def _join(a: str, b: str) -> str:
    """Join two text pieces: a space only between ASCII word characters (Japanese has no spaces)."""
    if a and b and a[-1].isascii() and b[0].isascii() and a[-1].isalnum() and b[0].isalnum():
        return f"{a} {b}"
    return a + b


def merge_segments(
    segments: list[Segment],
    speakers: list[Speaker],
    *,
    max_block_ms: int = BLOCK_MAX_MS,
    max_gap_ms: int = BLOCK_MAX_GAP_MS,
) -> list[Block]:
    """Merge consecutive segments of the same speaker (blank segments are dropped).

    A block is closed when the speaker changes, the pause is longer than ``max_gap_ms`` or the block
    would exceed ``max_block_ms`` (so one long monologue still has a timestamp every minute).
    Names are omitted when no segment has a speaker (no diarization).
    """
    names = speaker_names(segments, speakers)
    blocks: list[Block] = []
    for seg in sorted(segments, key=lambda s: (s.start_ms, s.end_ms)):
        text = seg.text.strip()
        if not text:
            continue
        cur = blocks[-1] if blocks else None
        if (
            cur is not None
            and cur.label == seg.speaker
            and seg.start_ms - cur.end_ms <= max_gap_ms
            and seg.end_ms - cur.start_ms <= max_block_ms
        ):
            cur.text = _join(cur.text, text)
            cur.end_ms = max(cur.end_ms, seg.end_ms)
        else:
            blocks.append(Block(seg.start_ms, seg.end_ms, seg.speaker, names.get(seg.speaker or ""), text))
    return blocks


def format_transcript(segments: list[Segment], speakers: list[Speaker]) -> str:
    """Lines ``[HH:MM:SS] name: text`` (``[HH:MM:SS] text`` without diarization)."""
    lines = []
    for b in merge_segments(segments, speakers):
        prefix = f"[{format_ts(b.start_ms)}]"
        lines.append(f"{prefix} {b.name}: {b.text}" if b.name else f"{prefix} {b.text}")
    return "\n".join(lines)


def demote_headings(markdown: str, *, min_level: int = 3) -> str:
    """Shift Markdown headings so the shallowest one is ``min_level`` (default ``###``). Code fences are skipped."""
    found: list[int] = []
    in_fence = False
    for line in markdown.splitlines():
        if _FENCE_RE.match(line):
            in_fence = not in_fence
        elif not in_fence and (m := _HEADING_RE.match(line)):
            found.append(len(m.group(1)))
    if not found or min(found) >= min_level:
        return markdown
    shift = min_level - min(found)
    out = []
    in_fence = False
    for line in markdown.splitlines():
        if _FENCE_RE.match(line):
            in_fence = not in_fence
        elif not in_fence and (m := _HEADING_RE.match(line)):
            line = "#" * min(6, len(m.group(1)) + shift) + m.group(2)
        out.append(line)
    tail = "\n" if markdown.endswith("\n") else ""
    return "\n".join(out) + tail


# --- chunking and map-reduce -----------------------------------------------------------------


def estimate_tokens(text: str) -> int:
    """Conservative token estimate: 1 token per character (Japanese is about 1 token/char; ASCII is lower)."""
    return len(text)


def split_lines(text: str, max_chars: int) -> list[str]:
    """Split ``text`` into pieces of at most ``max_chars`` at line boundaries (over-long lines are cut)."""
    chunks: list[str] = []
    cur: list[str] = []
    size = 0
    for line in text.split("\n"):
        pieces = [line[i : i + max_chars] for i in range(0, len(line), max_chars)] or [""]
        for piece in pieces:
            add = len(piece) + (1 if cur else 0)
            if cur and size + add > max_chars:
                chunks.append("\n".join(cur))
                cur, size, add = [], 0, len(piece)
            cur.append(piece)
            size += add
    if cur:
        chunks.append("\n".join(cur))
    return [c for c in chunks if c.strip()]


# --- guarded LLM calls ---------------------------------------------------------------------------


def _call(client: llm.LLMClient, messages: list[dict], step: str, **kw) -> tuple[str, bool]:
    """One call -> (reply, truncated). A reply cut by the cap that has no text left counts as ``""``."""
    try:
        text = client.chat(messages, **kw)
    except llm.LLMError:
        info = getattr(client, "last_result", None)
        if info is not None and info.truncated:  # e.g. the cap was hit inside <think>: nothing left
            text = ""
        else:
            raise
    info = getattr(client, "last_result", None)
    truncated = bool(info is not None and info.truncated)
    if info is not None:
        log.debug(
            "LLM %s: %s output tokens, %s prompt tokens, stop reason %s",
            step, info.output_tokens, info.prompt_tokens, info.stop_reason,
        )  # fmt: skip
    return text, truncated


def guarded_chat(client: llm.LLMClient, messages: list[dict], cfg: Config | None, step: str) -> str:
    """``client.chat`` with the runaway-output handling (see the module docstring).

    ``step`` (``single``, ``map 2/5``, ``reduce``, ``title`` ...) only appears in log messages.
    """
    text, truncated = _call(client, messages, step)
    cleaned = collapse_repetition(text)
    if not truncated:
        return cleaned
    llm_cfg = cfg.llm if cfg is not None else getattr(getattr(client, "cfg", None), "llm", None)
    base_temp = llm_cfg.temperature if llm_cfg is not None else 0.7
    base_penalty = float((llm_cfg.options if llm_cfg is not None else {}).get("repeat_penalty", 1.0))
    cap = llm_cfg.max_output_tokens if llm_cfg is not None else "?"
    temperature = min(1.0, base_temp + RETRY_TEMPERATURE_STEP)
    penalty = max(base_penalty, RETRY_REPEAT_PENALTY)
    log.warning(
        "LLM %s: reply cut at the output cap (%s tokens); retrying once with temperature %.2f, repeat_penalty %.2f",
        step, cap, temperature, penalty,
    )  # fmt: skip
    try:
        text2, truncated2 = _call(
            client, messages, f"{step} (retry)", temperature=temperature, options={"repeat_penalty": penalty}
        )
    except llm.LLMError as e:
        if not cleaned.strip():
            raise
        log.warning("LLM %s: the retry failed (%s); using the cleaned first reply", step, e)
        return cleaned
    cleaned2 = collapse_repetition(text2)
    if not truncated2:
        return cleaned2
    candidates = [(t, c) for t, c in ((text, cleaned), (text2, cleaned2)) if c.strip()]
    if not candidates:
        raise llm.LLMError(
            "LLM の応答が出力の上限（llm.max_output_tokens）に達し、本文が残りませんでした。"
            "llm.max_output_tokens を増やすか、別のモデルを試してください。"
        )
    raw, best = min(candidates, key=lambda tc: (repeated_lines(tc[0]), -len(tc[1])))
    log.warning(
        "LLM %s: the retry was cut at the output cap too; using the cleaned reply (%d repeated lines removed)",
        step, repeated_lines(raw),
    )  # fmt: skip
    return best


class Summarizer:
    """Runs one summary through a client: single pass or map-reduce with the num_ctx guard.

    Transcript chunks are capped by ``llm.chunk_chars`` and the context budget; the reduce input only
    by the context budget (:meth:`_reduce_limit`). Notes that do not fit into one reduce request are
    merged level by level: intermediate merges and the condensing of single notes (when no two notes
    fit together) carry a length instruction (:func:`_length_instruction`); the final reduce does not.
    """

    def __init__(
        self,
        client: llm.LLMClient,
        cfg: Config,
        tpl: Template,
        values: dict[str, str],
        *,
        progress: Callable[[float], None] | None = None,
        memo: str | None = None,
    ) -> None:
        self.client = client
        self.cfg = cfg
        self.tpl = tpl
        self.progress = progress or (lambda _v: None)
        values = dict(values)
        values["structure"] = render(tpl.structure, {k: v for k, v in values.items() if k != "structure"})
        self.values = values
        self.system = render(tpl.system, values)
        self.calls = 0
        self.chunks = 0
        self._done = 0.0
        self._full_memo = (memo or "").strip()
        self.memo = ""  # the part of the memo that every request carries
        self._memo_cap = min(cfg.summary.memo_max_chars, self.max_request_tokens // 2)
        self._set_memo(self._memo_cap)

    # --- memo ---
    def _set_memo(self, max_chars: int) -> None:
        """Send the head of the memo, at most ``max_chars`` characters (0 or less: none of it)."""
        self.memo = truncate_lines(self._full_memo, max_chars) if max_chars > 0 else ""

    def _warn_if_memo_cut(self) -> None:
        if self.memo != self._full_memo and self.cfg.summary.memo_max_chars > 0:
            log.warning("summary memo is too long: sending %d of %d characters", len(self.memo), len(self._full_memo))

    def _make_room_for_map_reduce(self) -> None:
        """With a small ``num_ctx`` the memo could leave map-reduce no room to work: send less of it then,
        so that a memo does not make a summary fail that would succeed without it."""
        if not self.memo:
            return
        map_user = self._prompt(self.tpl.map, transcript="", part="00/00")
        room = min(self.max_request_tokens - self.request_tokens(self._messages(map_user, "map")), self._reduce_limit())
        if room < MEMO_BODY_RESERVE:
            self._set_memo(len(self.memo) - (MEMO_BODY_RESERVE - room))

    # --- sizing ---
    @property
    def max_request_tokens(self) -> int:
        return int(self.cfg.llm.num_ctx * CTX_FILL) - OUTPUT_RESERVE

    def request_tokens(self, messages: list[dict]) -> int:
        return sum(estimate_tokens(m["content"]) + MESSAGE_OVERHEAD for m in messages)

    def fits(self, messages: list[dict]) -> bool:
        return self.request_tokens(messages) <= self.max_request_tokens

    def _messages(self, user: str, stage: str = "single", extra: str = "") -> list[dict]:
        """The request for ``user`` in ``stage`` (a key of :data:`MEMO_TASKS`); ``extra`` ends it.

        The only place where the memo is attached.
        """
        if self.memo:
            user = f"{user}\n\n{MEMO_HEADER}\n{self.memo}\n{MEMO_END}\n\n{MEMO_TASKS[stage]}{MEMO_RULES}"
        return [{"role": "system", "content": self.system}, {"role": "user", "content": user + extra}]

    def _prompt(self, template: str, **extra: str) -> str:
        return render(template, {**self.values, **extra})

    def _body_limit(self, template: str, body_key: str) -> int:
        """Largest body (chars) that keeps a map request built from ``template`` within the context budget."""
        user = self._prompt(template, **{body_key: ""}, part="00/00")
        overhead = self.request_tokens(self._messages(user, "map"))
        return min(self.cfg.llm.chunk_chars, self.max_request_tokens - overhead)

    def _reduce_limit(self) -> int:
        """Largest notes body (chars) for a reduce request: the context budget only (not ``chunk_chars``).

        Room for the length instruction of intermediate calls is kept, so one limit serves every reduce call.
        """
        user = self._prompt(self.tpl.reduce, notes="", part="00/00")
        messages = self._messages(user, "reduce", _length_instruction(10**7))
        return self.max_request_tokens - self.request_tokens(messages)

    def _chat(self, messages: list[dict], step: str) -> str:
        if not self.fits(messages):  # defensive: callers size their input beforehand
            raise llm.LLMError(
                "内部エラー: 要求が llm.num_ctx の上限を超えました。llm.num_ctx か llm.chunk_chars を調整してください。"
            )
        self.calls += 1
        log.debug("LLM call %d (%s): ~%d tokens", self.calls, step, self.request_tokens(messages))
        return guarded_chat(self.client, messages, self.cfg, step)

    # --- phases ---
    def run(self, transcript: str) -> str:
        short = len(transcript) <= self.cfg.llm.chunk_chars
        single = self._prompt(self.tpl.single, transcript=transcript)
        if short and self.fits(self._messages(single)):
            return self._single(single)

        self._make_room_for_map_reduce()
        limit = self._body_limit(self.tpl.map, "transcript")
        if short and self._full_memo and min(limit, self._reduce_limit()) < MIN_CHUNK_CHARS:
            # Only one request can work at this num_ctx: with as much of the memo as it leaves room for.
            self._set_memo(self._memo_cap)
            self._set_memo(len(self.memo) - (self.request_tokens(self._messages(single)) - self.max_request_tokens))
            if self.fits(self._messages(single)):
                return self._single(single)
        if limit < MIN_CHUNK_CHARS:
            raise llm.LLMError(
                f"llm.num_ctx（{self.cfg.llm.num_ctx}）が小さすぎて、"
                "文字起こしを分けて要約できません。num_ctx を増やしてください。"
            )
        self._warn_if_memo_cut()
        chunks = split_lines(transcript, limit)
        self.chunks = len(chunks)
        notes = []
        for i, chunk in enumerate(chunks, 1):
            notes.append(self._map(chunk, f"{i}/{len(chunks)}"))
            self.progress(0.9 * i / (len(chunks) + 1))
        return self._reduce(notes)

    def _single(self, user: str) -> str:
        self._warn_if_memo_cut()
        self.progress(0.1)
        out = self._chat(self._messages(user), "single")
        self.progress(0.95)
        return out

    def _map(self, chunk: str, part: str) -> str:
        messages = self._messages(self._prompt(self.tpl.map, transcript=chunk, part=part), "map")
        if self.fits(messages):
            return self._chat(messages, f"map {part}")
        if len(chunk) <= MIN_CHUNK_CHARS:
            raise llm.LLMError(
                "llm.num_ctx が小さすぎて、文字起こしを分けて要約できません。num_ctx を増やしてください。"
            )
        # Our estimate said the chunk would overflow the context: re-chunk smaller instead of truncating.
        halves = split_lines(chunk, len(chunk) // 2 + 1)
        return "\n".join(self._map(h, part) for h in halves)

    def _reduce(self, notes: list[str]) -> str:
        limit = self._reduce_limit()
        if limit < MIN_CHUNK_CHARS:
            raise llm.LLMError(
                f"llm.num_ctx（{self.cfg.llm.num_ctx}）が小さすぎて、"
                "部分メモをまとめられません。num_ctx を増やしてください。"
            )
        for _level in range(MAX_REDUCE_LEVELS):
            batches = _pack(notes, limit)
            if len(batches) == 1 and (len(notes) > 1 or len(notes[0]) <= limit):
                user = self._prompt(self.tpl.reduce, notes=_notes_text(batches[0]))
                out = self._chat(self._messages(user, "reduce"), "reduce")
                self.progress(0.95)
                return out
            if len(batches) < len(notes):  # intermediate level: merge each batch, shortened for the next level
                target = max(MIN_CHUNK_CHARS, int(limit / len(batches) * INTERMEDIATE_SHARE))
                log.info("LLM reduce: %d notes -> %d intermediate summaries (~%d chars each)",
                         len(notes), len(batches), target)  # fmt: skip
                notes = [
                    b[0] if len(b) == 1 else self._reduce_call(_notes_text(b), target, f"reduce {i}/{len(batches)}")
                    for i, b in enumerate(batches, 1)
                ]
                continue
            condensed = self._condense(notes, limit)  # stalled: no two neighbouring notes fit together
            if condensed is None:
                break
            notes = condensed
        raise llm.LLMError(
            "部分メモが長すぎて1つにまとめられませんでした。"
            "llm.num_ctx（Colab で要約する場合は colab.llm.num_ctx）を増やしてください。"
        )

    def _reduce_call(self, notes_text: str, target: int, step: str) -> str:
        """An intermediate reduce call: the reduce template plus the length instruction."""
        user = self._prompt(self.tpl.reduce, notes=notes_text)
        return self._chat(self._messages(user, "reduce", _length_instruction(target)), step)

    def _condense(self, notes: list[str], limit: int) -> list[str] | None:
        """Shorten each note longer than its share of ``limit`` on its own; None when that cannot help.

        A note longer than ``limit`` is condensed in pieces (each fits one request) that are joined again.
        None is returned when no note can be shortened or the condensed notes are not shorter than before.
        """
        share = limit / len(notes)
        target = max(MIN_CHUNK_CHARS, int(share * INTERMEDIATE_SHARE))
        todo = [i for i, n in enumerate(notes) if len(n) + NOTE_HEADER_CHARS > share and len(n) > target]
        if not todo:
            return None
        log.info("LLM reduce: %d notes do not fit together; condensing %d of them (~%d chars each)",
                 len(notes), len(todo), target)  # fmt: skip
        out = list(notes)
        for j, i in enumerate(todo, 1):
            pieces = split_lines(notes[i], limit) if len(notes[i]) > limit else [notes[i]]
            piece_target = max(MIN_CHUNK_CHARS, target // len(pieces))
            out[i] = "\n".join(self._reduce_call(p, piece_target, f"reduce (condense {j}/{len(todo)})") for p in pieces)
        before, after = sum(len(notes[i]) for i in todo), sum(len(out[i]) for i in todo)
        if after >= before:
            log.warning("LLM reduce: condensing did not shorten the notes (%d -> %d chars)", before, after)
            return None
        return out


def _length_instruction(target: int) -> str:
    """Appended to intermediate reduce prompts (never to the final one)."""
    return (
        "\n\n（これは途中のまとめです。あとでほかのパートのまとめと合わせて最終的な要約にします。"
        "重要な情報（数値・固有名詞・決定事項など）を落とさず、"
        f"全体で約{target}文字以内に簡潔にまとめてください。）"
    )


def _notes_text(notes: list[str]) -> str:
    if len(notes) == 1:
        return notes[0]
    return "\n\n".join(f"【パート {i}/{len(notes)}】\n{n}" for i, n in enumerate(notes, 1))


def _pack(notes: list[str], limit: int) -> list[list[str]]:
    """Greedily group consecutive notes so each group's joined text stays within ``limit`` characters."""
    batches: list[list[str]] = []
    cur: list[str] = []
    size = 0
    for n in notes:
        extra = len(n) + NOTE_HEADER_CHARS
        if cur and size + extra > limit:
            batches.append(cur)
            cur, size = [], 0
        cur.append(n)
        size += extra
    if cur:
        batches.append(cur)
    return batches


def generate_summary(
    client: llm.LLMClient,
    cfg: Config,
    tpl: Template,
    transcript: str,
    values: dict[str, str],
    *,
    progress: Callable[[float], None] | None = None,
    memo: str | None = None,
) -> tuple[str, Summarizer]:
    """Summarize ``transcript`` (map-reduce when long). Returns the Markdown and the runner (call stats).

    ``memo`` is the recording's memo, given to the LLM as context (design §22).
    """
    s = Summarizer(client, cfg, tpl, values, progress=progress, memo=memo)
    return s.run(transcript), s


# --- titles ------------------------------------------------------------------------------------

_TITLE_SYSTEM = (
    f"{llm.TITLE_TASK_TAG}あなたは要約に短いタイトルを付けるアシスタントです。"
    f"{TITLE_MAX_CHARS}文字以内の日本語のタイトルを1行だけ出力してください。"
    "記号・引用符・「タイトル:」のような前置きは付けず、要約にない内容も入れないでください。"
)


def clean_title(raw: str) -> str:
    """First non-empty line, stripped of decoration, at most 30 characters."""
    for line in raw.splitlines():
        t = line.strip()
        if not t:
            continue
        t = re.sub(r"^#+\s*", "", t)
        t = re.sub(r"^(タイトル|題名)\s*[:：]\s*", "", t)
        t = t.strip(" \t「」『』\"'`*。")
        if t:
            return t[:TITLE_MAX_CHARS]
    return ""


def make_title(client: llm.LLMClient, summary_md: str, cfg: Config | None = None) -> str:
    user = "次の要約にタイトルを付けてください。\n\n--- 要約 ---\n" + summary_md[:3000]
    messages = [{"role": "system", "content": _TITLE_SYSTEM}, {"role": "user", "content": user}]
    return clean_title(guarded_chat(client, messages, cfg, "title"))


# --- session level -----------------------------------------------------------------------------


def _format_duration(ms: int | None) -> str:
    if not ms or ms <= 0:
        return "不明"
    s = round(ms / 1000)
    h, m, sec = s // 3600, s % 3600 // 60, s % 60
    if h:
        return f"{h}時間{m:02d}分"
    if m:
        return f"{m}分{sec:02d}秒"
    return f"{sec}秒"


def _format_date(iso: str) -> str:
    try:
        return datetime.fromisoformat(iso).strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return iso


def template_values(session: Session, segments: list[Segment], speakers: list[Speaker]) -> dict[str, str]:
    names = speaker_names(segments, speakers)
    used = [names[lab] for lab in sorted({s.speaker for s in segments if s.speaker})]
    duration_ms = session.duration_ms or max((s.end_ms for s in segments), default=None)
    return {
        "date": _format_date(session.started_at),
        "duration": _format_duration(duration_ms),
        "speakers": "、".join(used) if used else "（話者分離なし）",
    }


def summarize_session(
    cfg: Config,
    repo: Repository,
    session_id: str,
    *,
    template: str | None = None,
    model: str | None = None,
    progress: Callable[[float], None] | None = None,
    client: llm.LLMClient | None = None,
    location: str = "local",
    llm_overrides: dict | None = None,
) -> Summary:
    """Summarize a session and store it as a new version (old versions are kept; SUM-04).

    ``template`` defaults to the session's template, ``model`` to ``cfg.llm.model``. An empty
    transcript stores 「発話が検出されませんでした。」 without calling the LLM. With
    ``summary.auto_title`` a title (<= 30 chars) is generated when the session has none.

    The session's memo, as read at the start, goes with every summary request and its hash is stored in
    ``summaries.memo_hash`` (also for an empty transcript), so a later change of the memo can be shown.

    Colab (design §13.5): ``client`` replaces ``llm.make_client(run_cfg)``, ``location`` is stored in
    ``summaries.location`` and ``llm_overrides`` sets fields of ``run_cfg.llm`` (e.g. ``model``,
    ``num_ctx``) before ``model`` is applied.
    """
    session = repo.get_session(session_id)
    if session is None:
        raise LookupError(f"セッションが見つかりません: {session_id}")
    if template:
        tpl = load_template(cfg, template)  # an explicit template that is missing is an error
    else:
        tpl_name = session.template or cfg.summary.default_template
        try:
            tpl = load_template(cfg, tpl_name)
        except TemplateNotFoundError:
            if tpl_name == cfg.summary.default_template:
                raise
            log.warning(
                "session %s: template %r no longer exists, using the default %r",
                session_id,
                tpl_name,
                cfg.summary.default_template,
            )
            tpl = load_template(cfg, cfg.summary.default_template)
    run_cfg = cfg.model_copy(deep=True)
    for key, value in (llm_overrides or {}).items():
        if key not in type(run_cfg.llm).model_fields:
            raise ValueError(f"unknown llm setting: {key}")
        setattr(run_cfg.llm, key, value)
    if model:
        run_cfg.llm.model = model
    model_name = run_cfg.llm.model

    memo = session.memo
    segments = repo.list_segments(session_id)
    speakers = repo.list_speakers(session_id)
    transcript = format_transcript(segments, speakers)
    # The names in the transcript sent to the LLM, so later renames can be shown in it (design §18). With the
    # merged speakers, so that a name shared by two people after an unmerge is left alone (design §21).
    used_names = with_merged_names(speaker_names(segments, speakers), merge_pairs(repo, session_id))
    if not transcript.strip():
        log.info("session %s: empty transcript, skipping the LLM", session_id)
        return repo.add_summary(
            session_id,
            template=tpl.name,
            model=model_name,
            location=location,
            markdown=EMPTY_SUMMARY,
            speaker_names=used_names,
            memo_hash=memo_hash(memo),
        )

    if client is None:
        client = llm.make_client(run_cfg)
    # One model load for all calls of this summary (map, reduce, title); unloaded at the end (JOB-04).
    with llm.keep_loaded(client):
        markdown, runner = generate_summary(
            client,
            run_cfg,
            tpl,
            transcript,
            template_values(session, segments, speakers),
            progress=progress,
            memo=memo,
        )
        markdown = demote_headings(markdown.strip())
        summary = repo.add_summary(
            session_id,
            template=tpl.name,
            model=model_name,
            location=location,
            markdown=markdown,
            speaker_names=used_names,
            memo_hash=memo_hash(memo),
        )
        log.info(
            "session %s: summary v%d (%d chars transcript, %d chars memo, %d chunks, %d LLM calls, template=%s, "
            "model=%s)",
            session_id, summary.version, len(transcript), len(memo or ""), runner.chunks, runner.calls, tpl.name,
            model_name,
        )  # fmt: skip

        if run_cfg.summary.auto_title and not (session.title or "").strip():
            try:
                title = make_title(client, markdown, run_cfg)
            except llm.LLMError as e:
                log.warning("session %s: title generation failed: %s", session_id, e)
                title = ""
            if title:
                repo.update_session(session_id, title=title)
    return summary


def run(ctx: StepContext) -> None:
    """Pipeline step ``summarize``."""
    summary = summarize_session(ctx.config, ctx.repo, ctx.session.id, progress=ctx.progress)
    ctx.progress(1.0)
    ctx.log.info("summary version %d stored (template=%s, model=%s)", summary.version, summary.template, summary.model)
