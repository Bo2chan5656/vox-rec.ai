"""The recording's memo in questions (design §22): the prompt, the priority and the service."""

from __future__ import annotations

import logging

import pytest

from voicevault.qa import prompt as P
from voicevault.qa import service as qa
from voicevault.summarize.llm import FakeClient
from voicevault.summarize.summarize import estimate_tokens

INFO = "--- 録音の情報 ---\nタイトル: 定例\n日時: 2026-12-05 10:00\n長さ: 1時間00分\n話者: 田中、佐藤"
TRANSCRIPT = "[00:00:01] 田中: おはようございます\n[00:00:05] 佐藤: 予算の話をしましょう"
MEMO = "参加者：高橋・渡辺\n用語：VoiceVault"


def build(question="予算は？", **kw):
    args = {"transcript": TRANSCRIPT, "summary": "### 要点\n- 予算の話", "info": INFO, "num_ctx": 16384}
    args.update(kw)
    return P.build_prompt(question, **args)


def filler_memo(special: dict[int, str]) -> str:
    return "\n".join(special.get(i, f"配布資料の{i}行目。社内の一般的な注意事項です。") for i in range(700))


def long_transcript(n=300) -> str:
    return "\n".join(f"[{i // 360:02d}:{i // 6 % 60:02d}:{i % 6 * 10:02d}] 田中: 雑談{i}が続きます。" for i in range(n))


@pytest.mark.parametrize("kw", [{}, {"memo": None}, {"memo": " \n "}, {"memo": MEMO, "memo_max_chars": 0}])
def test_without_a_memo_the_messages_are_unchanged(kw):
    p = build(history=[("前の質問", "前の答え")], **kw)
    assert p.messages == [
        {"role": "system", "content": P.SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"{INFO}\n\n--- 要約 ---\n### 要点\n- 予算の話\n\n--- 文字起こし ---\n{TRANSCRIPT}\n\n"
            "--- これまでのやり取り ---\n質問: 前の質問\n回答: 前の答え\n\n--- 質問 ---\n予算は？",
        },
    ]
    assert p.memo_chars == 0


def test_memo_follows_the_recording_info():
    p = build(memo=f"\n{MEMO}\n")
    system, user = (m["content"] for m in p.messages)
    assert system == P.SYSTEM_PROMPT + P.MEMO_SYSTEM and "（メモより）" in P.MEMO_SYSTEM
    assert user.startswith(f"{INFO}\n\n{P.MEMO_HEADER}\n{MEMO}\n\n{P.SUMMARY_HEADER}\n")
    assert p.memo_chars == len(MEMO) and p.context_mode == "full"
    assert p.tokens <= p.budget


def test_a_memo_is_not_material():
    with pytest.raises(ValueError, match="まだ文字起こしがありません"):
        build(transcript="", summary=None, memo=MEMO)


@pytest.mark.parametrize(
    ("question", "previous"), [("倉庫の場所はどこですか？", None), ("それはいつからですか？", "倉庫の場所はどこ？")]
)
def test_long_memo_is_reduced_to_the_relevant_part(question, previous):
    special = {600: "新しい倉庫の場所は川崎市です"}
    memo = filler_memo(special)
    assert len(memo) > 18_000
    p = build(question, memo=memo, previous_question=previous, memo_max_chars=3000)
    assert special[600] in p.messages[1]["content"]
    assert 0 < p.memo_chars <= 3000
    assert p.tokens <= p.budget
    assert P.TRANSCRIPT_HEADER + "\n" + TRANSCRIPT in p.messages[1]["content"]  # the transcript is whole


def test_the_transcript_keeps_its_minimum_before_the_memo():
    memo = filler_memo({})
    for num_ctx in range(4600, 9000, 200):
        p = build(transcript=long_transcript(), memo=memo, num_ctx=num_ctx, memo_max_chars=20_000)
        assert p.tokens <= p.budget, num_ctx
        assert sum(estimate_tokens(m["content"]) for m in p.messages) <= p.budget
        if p.memo_chars:
            assert p.transcript_chars >= P.MIN_TRANSCRIPT_CHARS - P.WINDOW_CHARS, num_ctx


def test_no_room_beyond_the_transcript_minimum_drops_the_memo():
    # budget = 1700: less than the transcript's minimum, so nothing else gets in
    p = build(transcript=long_transcript(), memo=MEMO, num_ctx=4000)
    assert p.memo_chars == 0 and p.transcript_chars > 0
    assert p.messages[0]["content"] == P.SYSTEM_PROMPT and P.MEMO_HEADER not in p.messages[1]["content"]


def test_memo_comes_before_the_summary_and_earlier_turns():
    memo = "\n".join("あ" * 49 for _ in range(30))  # ~1500 characters
    transcript = long_transcript()
    kw = {"transcript": transcript, "summary": "要" * 3000, "history": [("前の質問", "答" * 900)]}
    # room for the transcript minimum, the memo and a little more
    p = build(memo=memo, num_ctx=7000, **kw)
    assert p.memo_chars == len(memo)
    assert p.summary_chars < 500 and p.history_turns == 0
    assert p.transcript_chars > 1000 and p.tokens <= p.budget
    # without the memo the same room goes to the summary
    assert build(num_ctx=7000, **kw).summary_chars > p.summary_chars + 1000


# --- service -----------------------------------------------------------------------------------------


def answer(cfg, repo, sid, question="予算は？"):
    m = qa.ask(cfg, repo, sid, question, "local")
    client = FakeClient(cfg)
    done = qa.answer_pending(cfg, repo, m.id, client, location="local", model="m")
    assert done.state == "done"
    return client.calls[0]


def test_answer_pending_sends_the_memo_without_logging_it(cfg, repo, recording, caplog):
    s = recording()
    repo.update_session(s.id, memo=MEMO)
    with caplog.at_level(logging.DEBUG):
        system, user = answer(cfg, repo, s.id)
    assert f"{P.MEMO_HEADER}\n{MEMO}\n\n" in user["content"] and system["content"].endswith(P.MEMO_SYSTEM)
    assert f"memo {len(MEMO)} chars" in caplog.text and "高橋" not in caplog.text


def test_answer_pending_uses_the_configured_memo_size(cfg, repo, recording):
    s = recording()
    repo.update_session(s.id, memo=MEMO)
    cfg.qa.memo_max_chars = 0
    system, user = answer(cfg, repo, s.id)
    assert system["content"] == P.SYSTEM_PROMPT and "高橋" not in user["content"]


def test_a_memo_alone_cannot_be_asked_about(cfg, repo, recording):
    s = recording(transcript=False, summary=False)
    repo.update_session(s.id, memo=MEMO)
    assert not qa.has_material(repo, s.id)
    with pytest.raises(ValueError, match="まだ文字起こしがありません"):
        qa.ask(cfg, repo, s.id, "？", "local")
