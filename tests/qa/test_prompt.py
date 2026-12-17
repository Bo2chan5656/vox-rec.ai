"""The prompt for questions about a recording (design §17): pure functions, no LLM."""

from __future__ import annotations

import re

import pytest

from voicevault.models import QaMessage, QaState
from voicevault.qa import prompt as P
from voicevault.summarize.summarize import estimate_tokens

INFO = "--- 録音の情報 ---\nタイトル: 定例\n日時: 2026-12-05 10:00\n長さ: 1時間00分\n話者: 田中、佐藤"


def ts(sec: int) -> str:
    return f"[{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}]"


FILLER = ["天気の話をしています", "昼食の店を決めました", "週末の予定を話しました", "電車が遅れた件です"]


def long_transcript(n: int = 400, special: dict[int, str] | None = None) -> str:
    """``n`` lines, one every 10 s; ``special`` puts given text on some lines."""
    special = special or {}
    lines = []
    for i in range(n):
        text = special.get(i, f"{FILLER[i % len(FILLER)]}。番号{i}の雑談が続きます。")
        lines.append(f"{ts(i * 10)} 田中: {text}")
    return "\n".join(lines)


def user_of(p: P.QaPrompt) -> str:
    return p.messages[1]["content"]


def total_tokens(p: P.QaPrompt) -> int:
    return sum(estimate_tokens(m["content"]) for m in p.messages)


def test_full_transcript_and_section_order():
    transcript = "[00:00:01] 田中: おはようございます\n[00:00:05] 佐藤: 予算の話をしましょう"
    p = P.build_prompt(
        "予算はいくら？",
        transcript=transcript,
        summary="### 要点\n- 予算の話",
        info=INFO,
        num_ctx=16384,
        history=[("前の質問", "前の答え")],
    )
    assert p.context_mode == "full"
    assert p.messages[0] == {"role": "system", "content": P.SYSTEM_PROMPT}
    user = user_of(p)
    assert transcript in user and P.EXCERPT_NOTE not in user
    order = [user.index(x) for x in (INFO, P.SUMMARY_HEADER, P.TRANSCRIPT_HEADER, P.HISTORY_HEADER, P.QUESTION_HEADER)]
    assert order == sorted(order)
    assert user.endswith(f"{P.QUESTION_HEADER}\n予算はいくら？")
    assert "質問: 前の質問\n回答: 前の答え" in user
    assert p.transcript_chars == len(transcript) and p.history_turns == 1
    assert p.tokens <= p.budget == int(16384 * 0.8) - 1500
    # the system prompt asks for timestamps and for "unknown" instead of guesses
    assert "[HH:MM:SS]" in P.SYSTEM_PROMPT and "この録音からは分かりません" in P.SYSTEM_PROMPT


def test_summary_only_without_transcript():
    p = P.build_prompt("要点は？", transcript="  ", summary="### 要点\n- A", info=INFO, num_ctx=16384)
    assert p.context_mode == "summary_only"
    assert P.TRANSCRIPT_HEADER not in user_of(p) and "- A" in user_of(p)
    assert p.transcript_chars == 0


def test_no_material_is_an_error():
    with pytest.raises(ValueError, match="まだ文字起こしがありません"):
        P.build_prompt("？", transcript="", summary=None, info=INFO, num_ctx=16384)


def test_too_small_context_is_an_error():
    with pytest.raises(P.PromptTooLarge, match="num_ctx"):
        P.build_prompt("質問" * 100, transcript="[00:00:01] a", summary=None, info=INFO, num_ctx=2000)


def test_excerpt_picks_matching_windows_in_time_order():
    special = {
        50: "来年度の予算案は三千万円で合意しました",
        300: "予算案の承認は来月の理事会です",
        180: "ここではまったく別の話題です",
    }
    transcript = long_transcript(400, special)
    assert len(transcript) > 15_000
    p = P.build_prompt("予算案はどうなりましたか？", transcript=transcript, summary=None, info=INFO, num_ctx=6000)
    assert p.context_mode == "excerpt"
    user = user_of(p)
    assert P.EXCERPT_NOTE in user
    assert special[50] in user and special[300] in user
    assert "\n…\n" in user
    stamps = re.findall(r"^\[(\d{2}:\d{2}:\d{2})\]", user, re.M)
    assert stamps == sorted(stamps) and len(stamps) == len(set(stamps))  # time order, no duplicates
    assert total_tokens(p) <= p.tokens <= p.budget


def test_excerpt_uses_the_previous_question_too():
    special = {120: "新しい倉庫の場所は川崎に決まりました"}
    transcript = long_transcript(400, special)
    p = P.build_prompt(
        "それはいつからですか？",
        transcript=transcript,
        summary=None,
        info=INFO,
        num_ctx=4000,
        previous_question="倉庫の場所はどこ？",
    )
    assert p.context_mode == "excerpt" and special[120] in user_of(p)


def test_zero_score_samples_evenly():
    transcript = long_transcript(400)
    text = P.select_excerpt(transcript, "zzzz qqqq", 3000)
    assert 0 < len(text) <= 3000
    secs = []
    for h, m, s in re.findall(r"^\[(\d{2}):(\d{2}):(\d{2})\]", text, re.M):
        secs.append(int(h) * 3600 + int(m) * 60 + int(s))
    last = 399 * 10
    assert min(secs) < last * 0.25 and max(secs) > last * 0.75  # spread over the whole recording
    assert text.count("\n…\n") >= 2


@pytest.mark.parametrize("num_ctx", [3000, 4000, 5000, 8000, 16384])
def test_budget_is_respected(num_ctx):
    transcript = long_transcript(600)
    summary = "\n".join(f"- 要点{i}：" + "あ" * 60 for i in range(100))
    history = [(f"質問{i}" * 10, "答え" * 800) for i in range(5)]
    p = P.build_prompt(
        "番号123の雑談は？", transcript=transcript, summary=summary, info=INFO, num_ctx=num_ctx, history=history
    )
    budget = int(num_ctx * 0.8) - 1500
    assert total_tokens(p) <= budget and p.tokens <= budget
    # the transcript keeps about MIN_TRANSCRIPT_CHARS at least (whole lines: a little less is possible)
    assert p.transcript_chars >= min(P.MIN_TRANSCRIPT_CHARS, budget - 600) * 0.9


def test_priority_history_dropped_before_summary_before_transcript():
    transcript = long_transcript(600)
    summary = "\n".join(f"- 要点{i}" for i in range(300))
    history = [("前の質問", "前の答え" * 50)]
    small = P.build_prompt("質問", transcript=transcript, summary=summary, info=INFO, num_ctx=5500, history=history)
    assert small.transcript_chars >= P.MIN_TRANSCRIPT_CHARS * 0.9
    assert small.history_turns == 0  # no room left after the transcript minimum and the summary
    assert small.summary_chars > 0
    big = P.build_prompt("質問", transcript=transcript, summary=summary, info=INFO, num_ctx=16384, history=history)
    assert big.history_turns == 1 and big.summary_chars == len(summary)


def test_summary_is_cut_at_a_line_boundary():
    lines = [f"- 要点その{i}です" + "い" * 30 for i in range(200)]
    summary = "\n".join(lines)
    p = P.build_prompt(
        "？", transcript="[00:00:01] a", summary=summary, info=INFO, num_ctx=32768, summary_max_chars=4000
    )
    user = user_of(p)
    part = user.split(f"{P.SUMMARY_HEADER}\n", 1)[1].split(f"\n\n{P.TRANSCRIPT_HEADER}", 1)[0]
    assert len(part) <= 4000 and p.summary_chars == len(part)
    assert part.endswith(P.TRUNCATED_MARK)
    kept = part.split("\n")[:-1]
    assert kept == lines[: len(kept)] and len(kept) > 10


def test_truncate_lines_cuts_a_single_long_line():
    out = P.truncate_lines("あ" * 100, 50)
    assert len(out) <= 50 and out.endswith(P.TRUNCATED_MARK)
    assert P.truncate_lines("short", 50) == "short"


def _qa(i: int, state: QaState, answer: str | None = "答え") -> QaMessage:
    return QaMessage(
        id=i,
        session_id="s",
        question=f"質問{i}",
        answer=answer,
        state=state,
        location="local",
        model="m",
        error=None,
        context_mode="full",
        created_at="",
        answered_at=None,
    )


def test_history_limited_to_done_pairs_before_the_question():
    msgs = [_qa(i, QaState.done) for i in range(1, 6)]
    msgs += [_qa(6, QaState.failed, None), _qa(7, QaState.pending, None), _qa(9, QaState.done)]
    pairs = P.history_pairs(msgs, before_id=8, turns=3)
    assert pairs == [("質問3", "答え"), ("質問4", "答え"), ("質問5", "答え")]
    assert P.history_pairs(msgs, before_id=8, turns=0) == []


def test_history_answers_are_capped():
    p = P.build_prompt(
        "？", transcript="[00:00:01] a", summary=None, info=INFO, num_ctx=16384, history=[("q", "あ" * 3000)]
    )
    item = user_of(p).split(f"{P.HISTORY_HEADER}\n", 1)[1].split("\n\n")[0]
    answer = item.split("回答: ", 1)[1]
    assert len(answer) == P.HISTORY_ANSWER_CHARS and answer.endswith("…")


def test_terms_and_bm25():
    t = P.terms("新しいGPUサーバーの予算は？ ＡＢＣ 3台")
    assert "gpu" in t and "abc" in t and "予算" in t and "3" in t
    assert not any(all("ぁ" <= c <= "ゟ" for c in x) for x in t)  # no hiragana-only terms
    scores = P.bm25_scores(["予算"], [["予算", "会議"], ["天気"], ["予算", "予算"]])
    assert scores[1] == 0 and scores[0] > 0 and scores[2] > scores[0]
