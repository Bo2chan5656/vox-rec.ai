"""The prompt for a question about one recording (design §17). Pure functions: no DB, no LLM, no logging.

The user message is: recording info -> ``--- 利用者のメモ ---`` -> ``--- 要約 ---`` -> ``--- 文字起こし ---``
-> ``--- これまでのやり取り ---`` -> ``--- 質問 ---``. Everything has to fit the same budget as a summary request
(``int(num_ctx * CTX_FILL) - OUTPUT_RESERVE`` tokens, 1 character = 1 token). Priority when it does not
fit: question > transcript (at least :data:`MIN_TRANSCRIPT_CHARS` kept) > memo > summary > earlier turns.

The memo (design §22) is the user's own text about the recording. It is reference material, not something
that was said: when it is included, :data:`MEMO_SYSTEM` is added to the system prompt. A memo longer than
``memo_max_chars`` or the room left is reduced to an excerpt in the same way as a transcript. A memo alone
is not material to answer from.

A transcript that does not fit whole is replaced by an excerpt: consecutive lines are grouped into
windows of about :data:`WINDOW_CHARS` characters, scored with BM25 against the question (and the
previous one) using character bigrams and alphanumeric words, and the best windows are taken until the
budget is used, in time order and joined with ``…``. When no window matches, windows are sampled evenly
over the whole recording.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from voicevault.summarize.memo import TRUNCATED_MARK, truncate_lines
from voicevault.summarize.summarize import (
    CTX_FILL,
    MESSAGE_OVERHEAD,
    OUTPUT_RESERVE,
    estimate_tokens,
    split_lines,
    template_values,
)

if TYPE_CHECKING:
    from voicevault.models import QaMessage, Segment, Session, Speaker

ContextMode = Literal["full", "excerpt", "summary_only"]

SYSTEM_PROMPT = (
    "あなたは録音の内容についての質問に答えるアシスタントです。"
    "与えられた録音の要約と文字起こしだけを根拠に、日本語で簡潔に答えてください。"
    "根拠にした発言の時刻を [HH:MM:SS] の形で示してください。"
    "資料から分からないことは推測せず、「この録音からは分かりません」と答えてください。"
)
MEMO_SYSTEM = (
    "このほかに「利用者のメモ」も根拠にできます。メモは録音した人が書いた参考資料で、録音で話された内容ではありません。"
    "固有名詞や用語の表記はメモを優先してください。"
    "メモを根拠にしたことには「（メモより）」と書き、録音で話されたこととして答えないでください。"
)
INFO_HEADER = "--- 録音の情報 ---"
MEMO_HEADER = "--- 利用者のメモ ---"
SUMMARY_HEADER = "--- 要約 ---"
TRANSCRIPT_HEADER = "--- 文字起こし ---"
HISTORY_HEADER = "--- これまでのやり取り ---"
QUESTION_HEADER = "--- 質問 ---"
EXCERPT_NOTE = "（文字起こしが長いため、質問に関係しそうな部分だけを時刻順に抜き出しています。… は省略した部分です）"
GAP = "…"

MIN_TRANSCRIPT_CHARS = 2000
WINDOW_CHARS = 800
HISTORY_ANSWER_CHARS = 1000
MIN_SECTION_BODY = 40  # a summary / history section with less room than this is left out
SECTION_SEP = "\n\n"
BM25_K1 = 1.2
BM25_B = 0.75

MSG_NO_MATERIAL = "まだ文字起こしがありません。処理が終わってから質問してください。"

_TS_PREFIX = re.compile(r"^\[\d{2}:\d{2}:\d{2}\]\s*", re.M)
_ALNUM_RUN = re.compile(r"[^\W_]+")
_SCRIPT_SPLIT = re.compile(r"[a-z0-9]+|[^\x00-\x7f]+")


class PromptTooLarge(ValueError):  # noqa: N818 - a user-facing condition, not a programming error
    """The question alone does not fit the context (Japanese message)."""


@dataclass
class QaPrompt:
    messages: list[dict]
    context_mode: ContextMode
    budget: int  # tokens a request may use
    tokens: int  # estimated tokens of ``messages``
    transcript_chars: int  # characters of transcript text in the prompt (0 for summary_only)
    summary_chars: int  # characters of summary text in the prompt
    history_turns: int  # earlier question/answer pairs in the prompt
    memo_chars: int = 0  # characters of memo text in the prompt


# --- sizing ----------------------------------------------------------------------------------------


def budget_for(num_ctx: int) -> int:
    """Tokens a request may use: the summarizer's rule (``int(num_ctx * 0.8) - OUTPUT_RESERVE``)."""
    return int(num_ctx * CTX_FILL) - OUTPUT_RESERVE


def request_tokens(messages: Sequence[dict]) -> int:
    return sum(estimate_tokens(m["content"]) + MESSAGE_OVERHEAD for m in messages)


def _section_cost(header: str, body: str) -> int:
    return len(header) + 1 + len(body) + len(SECTION_SEP)


# --- inputs ----------------------------------------------------------------------------------------


def session_info(session: Session, segments: list[Segment], speakers: list[Speaker]) -> str:
    """The 「録音の情報」 lines: title, date, length and speakers."""
    values = template_values(session, segments, speakers)
    title = (session.title or "").strip() or "（なし）"
    return "\n".join(
        [
            INFO_HEADER,
            f"タイトル: {title}",
            f"日時: {values['date']}",
            f"長さ: {values['duration']}",
            f"話者: {values['speakers']}",
        ]
    )


def history_pairs(messages: Iterable[QaMessage], *, before_id: int | None, turns: int) -> list[tuple[str, str]]:
    """The last ``turns`` answered (``done``) question/answer pairs before ``before_id``, oldest first."""
    if turns <= 0:
        return []
    done = [
        (m.question, m.answer)
        for m in sorted(messages, key=lambda m: m.id)
        if (before_id is None or m.id < before_id) and str(m.state) == "done" and (m.answer or "").strip()
    ]
    return [(q, a or "") for q, a in done[-turns:]]


def _history_item(question: str, answer: str) -> str:
    answer = answer.strip()
    if len(answer) > HISTORY_ANSWER_CHARS:
        answer = answer[: HISTORY_ANSWER_CHARS - 1] + "…"
    return f"質問: {question.strip()}\n回答: {answer}"


# --- excerpt ----------------------------------------------------------------------------------------


def _is_kana_only(text: str) -> bool:
    return all("ぁ" <= c <= "ゟ" or c == "ー" for c in text)


def terms(text: str) -> list[str]:
    """Search terms: alphanumeric words (2+ characters, or numbers) and character bigrams of other scripts.

    Text is NFKC-normalized and lower-cased; bigrams made only of hiragana (particles, endings) are dropped.
    """
    norm = unicodedata.normalize("NFKC", text).lower()
    out: list[str] = []
    for run in _ALNUM_RUN.findall(norm):
        for part in _SCRIPT_SPLIT.findall(run):
            if part.isascii():
                if len(part) >= 2 or part.isdigit():
                    out.append(part)
                continue
            if len(part) == 1:
                if not _is_kana_only(part):
                    out.append(part)
                continue
            out.extend(bg for bg in (part[i : i + 2] for i in range(len(part) - 1)) if not _is_kana_only(bg))
    return out


def bm25_scores(query: Iterable[str], docs: Sequence[Sequence[str]]) -> list[float]:
    """BM25 score of each document (a list of terms) for the distinct query terms."""
    n = len(docs)
    if n == 0:
        return []
    q = set(query)
    counts = [Counter(d) for d in docs]
    avgdl = sum(len(d) for d in docs) / n or 1.0
    df = {t: sum(1 for c in counts if t in c) for t in q}
    scores: list[float] = []
    for c, d in zip(counts, docs, strict=True):
        norm = BM25_K1 * (1 - BM25_B + BM25_B * len(d) / avgdl)
        score = 0.0
        for t in q:
            tf = c.get(t, 0)
            if tf:
                idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                score += idf * tf * (BM25_K1 + 1) / (tf + norm)
        scores.append(score)
    return scores


def _even(indices: Sequence[int], costs: Sequence[int], budget: int) -> list[int]:
    """As many of ``indices`` as fit in ``budget``, spread evenly over them (centred samples)."""
    n = len(indices)
    for k in range(n, 0, -1):
        picked = sorted({indices[min(n - 1, int((j + 0.5) * n / k))] for j in range(k)})
        if sum(costs[i] for i in picked) <= budget:
            return picked
    return []


def select_excerpt(transcript: str, query: str, budget: int) -> str:
    """The most relevant windows of ``transcript`` for ``query`` within ``budget`` characters, in time
    order; non-adjacent windows are separated by a ``…`` line. Evenly sampled when nothing matches."""
    if budget <= 0:
        return ""
    windows = split_lines(transcript, WINDOW_CHARS)
    if not windows:
        return ""
    cost = [len(w) + len(GAP) + 2 for w in windows]  # window + separator ("\n…\n" at most)
    scores = bm25_scores(terms(query), [terms(_TS_PREFIX.sub("", w)) for w in windows])
    ranked = sorted((i for i, s in enumerate(scores) if s > 0), key=lambda i: (-scores[i], i))
    chosen: dict[int, str] = {}  # window index -> text in the excerpt (a window may be cut short)
    used = 0
    for i in ranked:
        if used + cost[i] <= budget:
            chosen[i] = windows[i]
            used += cost[i]
    rest = [i for i in range(len(windows)) if i not in chosen]
    if rest and used < budget:
        for i in _even(rest, cost, budget - used):
            chosen[i] = windows[i]
            used += cost[i]
    room = budget - used - len(GAP) - 2
    if room >= MIN_SECTION_BODY:  # fill what is left with the head of the best window not taken
        for i in [*ranked, *range(len(windows))]:
            if i in chosen:
                continue
            head = _head_lines(windows[i], room)
            if head:
                chosen[i] = head
                break
    if not chosen:  # even the best window is larger than the budget: cut it
        best = ranked[0] if ranked else 0
        return windows[best][:budget].rstrip()
    out: list[str] = []
    prev: int | None = None
    for i in sorted(chosen):
        if prev is not None:
            whole_prev = chosen[prev] is windows[prev]
            out.append("\n" if i == prev + 1 and whole_prev else f"\n{GAP}\n")
        out.append(chosen[i])
        prev = i
    return "".join(out)


def _head_lines(text: str, max_chars: int) -> str:
    """The first whole lines of ``text`` that fit in ``max_chars`` ("" if not even one does)."""
    kept: list[str] = []
    size = 0
    for line in text.split("\n"):
        add = len(line) + (1 if kept else 0)
        if size + add > max_chars:
            break
        kept.append(line)
        size += add
    return "\n".join(kept)


# --- the prompt --------------------------------------------------------------------------------------


def _user_message(
    info: str, memo: str, summary: str, transcript: str, excerpt: bool, history: list[str], question: str
) -> str:
    parts = [info]
    if memo:
        parts.append(f"{MEMO_HEADER}\n{memo}")
    if summary:
        parts.append(f"{SUMMARY_HEADER}\n{summary}")
    if transcript:
        body = f"{EXCERPT_NOTE}\n{transcript}" if excerpt else transcript
        parts.append(f"{TRANSCRIPT_HEADER}\n{body}")
    if history:
        parts.append(f"{HISTORY_HEADER}\n" + SECTION_SEP.join(history))
    parts.append(f"{QUESTION_HEADER}\n{question}")
    return SECTION_SEP.join(parts)


def build_prompt(
    question: str,
    *,
    transcript: str,
    summary: str | None,
    info: str,
    num_ctx: int,
    history: Sequence[tuple[str, str]] = (),
    summary_max_chars: int = 4000,
    previous_question: str | None = None,
    memo: str | None = None,
    memo_max_chars: int = 3000,
) -> QaPrompt:
    """Messages for one question (see the module docstring).

    ``transcript`` is :func:`~voicevault.summarize.summarize.format_transcript` output, ``summary`` the
    latest summary's Markdown, ``info`` :func:`session_info`, ``history`` :func:`history_pairs`, ``memo``
    the recording's memo (at most ``memo_max_chars`` characters of it are used; 0 = none).
    Raises ``ValueError`` (:data:`MSG_NO_MATERIAL`) without transcript and summary and
    :class:`PromptTooLarge` when ``num_ctx`` leaves no room for the material.
    """
    question = question.strip()
    transcript = transcript.strip()
    summary_text = (summary or "").strip()
    memo_text = (memo or "").strip()
    query = question if not previous_question else f"{question}\n{previous_question}"
    if not transcript and not summary_text:
        raise ValueError(MSG_NO_MATERIAL)
    if summary_text and summary_max_chars >= 0:
        summary_text = truncate_lines(summary_text, summary_max_chars)

    budget = budget_for(num_ctx)
    base = request_tokens(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _user_message(info, "", "", "", False, [], question)},
        ]
    )
    avail = budget - base
    if transcript:
        avail -= _section_cost(TRANSCRIPT_HEADER, EXCERPT_NOTE + "\n")
    if avail <= 0 or (not transcript and avail < MIN_SECTION_BODY):
        raise PromptTooLarge(
            f"llm.num_ctx（{num_ctx}）が小さすぎて、質問と録音の内容を送れません。"
            "num_ctx を増やすか、質問を短くしてください。"
        )

    reserve = min(len(transcript), MIN_TRANSCRIPT_CHARS, avail) if transcript else 0
    rest = avail - reserve

    memo_part = ""
    if memo_text and memo_max_chars > 0:
        room = min(rest - _section_cost(MEMO_HEADER, "") - len(MEMO_SYSTEM), memo_max_chars)
        if len(memo_text) <= room:
            memo_part = memo_text
        elif room >= MIN_SECTION_BODY:
            memo_part = select_excerpt(memo_text, query, room)
        if memo_part:
            rest -= _section_cost(MEMO_HEADER, memo_part) + len(MEMO_SYSTEM)

    summary_part = ""
    if summary_text:
        room = rest - _section_cost(SUMMARY_HEADER, "")
        if room >= MIN_SECTION_BODY:
            summary_part = summary_text if len(summary_text) <= room else truncate_lines(summary_text, room)
            if summary_part:
                rest -= _section_cost(SUMMARY_HEADER, summary_part)

    history_items: list[str] = []
    room = rest - _section_cost(HISTORY_HEADER, "")
    for q, a in reversed(list(history)):  # newest first: the most recent turns matter most
        item = _history_item(q, a)
        add = len(item) + (len(SECTION_SEP) if history_items else 0)
        if room - add < 0:
            break
        history_items.append(item)
        room -= add
    history_items.reverse()
    if history_items:
        rest -= _section_cost(HISTORY_HEADER, SECTION_SEP.join(history_items))

    excerpt = False
    transcript_part = ""
    if transcript:
        t_budget = reserve + rest
        if len(transcript) <= t_budget:
            transcript_part = transcript
        else:
            excerpt = True
            transcript_part = select_excerpt(transcript, query, t_budget)

    user = _user_message(info, memo_part, summary_part, transcript_part, excerpt, history_items, question)
    system = SYSTEM_PROMPT + MEMO_SYSTEM if memo_part else SYSTEM_PROMPT
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    mode: ContextMode = "summary_only" if not transcript else ("excerpt" if excerpt else "full")
    return QaPrompt(
        messages=messages,
        context_mode=mode,
        budget=budget,
        tokens=request_tokens(messages),
        transcript_chars=len(transcript_part),
        summary_chars=len(summary_part),
        history_turns=len(history_items),
        memo_chars=len(memo_part),
    )


__all__ = [
    "MEMO_HEADER",
    "MEMO_SYSTEM",
    "MIN_TRANSCRIPT_CHARS",
    "MSG_NO_MATERIAL",
    "SYSTEM_PROMPT",
    "TRUNCATED_MARK",
    "WINDOW_CHARS",
    "PromptTooLarge",
    "QaPrompt",
    "bm25_scores",
    "budget_for",
    "build_prompt",
    "history_pairs",
    "select_excerpt",
    "session_info",
    "terms",
    "truncate_lines",
]
