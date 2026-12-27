"""The recording's memo in summary requests (design §22): every call, the budget, the stored hash."""

from __future__ import annotations

import logging

import pytest

from voicevault.summarize import llm
from voicevault.summarize import summarize as S
from voicevault.summarize.memo import TRUNCATED_MARK, memo_hash
from voicevault.summarize.templates import load_template, render

MEMO = "参加者：高橋・渡辺\n用語：VoiceVault\n決定事項を重視してください。"
LONG_MEMO = "\n".join(f"資料{i:04d} の項目です。秘密の語句を含みます。" for i in range(900))[:20_000]
VALUES = {"date": "2026-01-01 10:00", "duration": "10分", "speakers": "田中"}
BLOCK_HEAD = f"\n\n{S.MEMO_HEADER}\n"
BLOCK_TAIL = f"\n{S.MEMO_END}\n\n"


def transcript(n_lines=60, width=100) -> str:
    return "\n".join(f"[{S.format_ts(i * 5000)}] 田中: " + "あ" * width for i in range(n_lines))


def summarizer(cfg, client, memo, template="general", **llm_kw):
    for key, value in llm_kw.items():
        setattr(cfg.llm, key, value)
    return S.Summarizer(client, cfg, load_template(cfg, template), VALUES, memo=memo)


def memo_of(call: list[dict]) -> str:
    """The memo text a request carries (fails when it carries none)."""
    system, user = call[0]["content"], call[1]["content"]
    assert "メモ" not in system and user.count(S.MEMO_HEADER) == 1 and user.count(S.MEMO_END) == 1
    memo, _, rest = user.partition(BLOCK_HEAD)[2].partition(BLOCK_TAIL)
    task = next(t for t in S.MEMO_TASKS.values() if rest.startswith(t))
    assert rest == task + S.MEMO_RULES or rest.startswith(f"{task}{S.MEMO_RULES}\n\n（これは途中のまとめです。")
    return memo


def stage_of(call: list[dict]) -> str:
    return next(k for k, t in S.MEMO_TASKS.items() if f"{BLOCK_TAIL}{t}" in call[1]["content"])


def assert_within_budget(s, client):
    for call in client.calls:
        assert s.request_tokens(call) <= int(s.cfg.llm.num_ctx * S.CTX_FILL) - S.OUTPUT_RESERVE


def test_single_pass_carries_the_memo_and_the_rules(cfg, scripted):
    client = scripted(lambda m, n: "- x")
    s = summarizer(cfg, client, MEMO)
    s.run("[00:00:01] 田中: 短い")
    (call,) = client.calls
    assert memo_of(call) == MEMO and stage_of(call) == "single"
    plain_user = render(s.tpl.single, {**s.values, "transcript": "[00:00:01] 田中: 短い"})
    assert call[1]["content"] == f"{plain_user}{BLOCK_HEAD}{MEMO}{BLOCK_TAIL}{S.MEMO_TASKS['single']}{S.MEMO_RULES}"
    assert call[0]["content"] == render(s.tpl.system, s.values)


@pytest.mark.parametrize("memo", [None, "", "  \n "])
def test_without_a_memo_the_request_is_unchanged(cfg, scripted, memo):
    client = scripted(lambda m, n: "- x")
    tpl = load_template(cfg, "general")
    s = summarizer(cfg, client, memo)
    s.run("[00:00:01] 田中: 短い")
    values = {**VALUES, "structure": render(tpl.structure, VALUES)}
    assert client.calls == [
        [
            {"role": "system", "content": render(tpl.system, values)},
            {"role": "user", "content": render(tpl.single, {**values, "transcript": "[00:00:01] 田中: 短い"})},
        ]
    ]


def test_memo_in_map_and_reduce_calls(cfg, scripted):
    client = scripted()
    s = summarizer(cfg, client, MEMO, chunk_chars=2000, num_ctx=16384)
    text = transcript()
    s.run(text)
    assert s.chunks >= 3 and len(client.calls) == s.chunks + 1
    assert all(memo_of(c) == MEMO for c in client.calls)
    # the transcript itself is complete and unchanged
    users = [c[1]["content"].partition(BLOCK_HEAD)[0] for c in client.calls[: s.chunks]]
    assert "\n".join(u.split("--- 文字起こし（パート", 1)[1].split("） ---\n", 1)[1] for u in users) == text
    assert [stage_of(c) for c in client.calls] == ["map"] * s.chunks + ["reduce"]
    assert_within_budget(s, client)


def test_memo_in_intermediate_reduce_calls(cfg, scripted):
    def reply(messages, n):
        return "う" * 300 if "--- 部分メモ ---" in messages[-1]["content"] else "い" * 400

    client = scripted(reply)
    s = summarizer(cfg, client, "用語：VoiceVault", chunk_chars=6000, num_ctx=5000)
    s.run(transcript(80))
    reduces = [c for c in client.calls if "--- 部分メモ ---" in c[1]["content"]]
    assert len(reduces) >= 3 and any("これは途中のまとめです" in c[1]["content"] for c in reduces)
    assert all(stage_of(c) == "reduce" for c in reduces)
    assert all(memo_of(c) == "用語：VoiceVault" for c in client.calls)
    assert_within_budget(s, client)


def test_memo_in_condense_calls(cfg, scripted, caplog):
    def reply(messages, n):
        user = messages[-1]["content"]
        if "--- 部分メモ ---" not in user:
            # distinct lines (repeated ones are collapsed): notes too long to be merged two at a time
            return "\n".join(f"- 項目{n}-{i} " + "い" * 90 for i in range(12))
        return "短いまとめ"

    client = scripted(reply)
    s = summarizer(cfg, client, MEMO, chunk_chars=2000, num_ctx=5000)
    with caplog.at_level(logging.INFO, logger="voicevault.summarize"):
        s.run(transcript(40))
    assert "condensing" in caplog.text
    assert all(memo_of(c) == MEMO for c in client.calls)
    assert_within_budget(s, client)


def test_long_memo_is_cut_at_a_line_and_the_warning_has_no_text(cfg, scripted, caplog):
    client = scripted()
    with caplog.at_level(logging.DEBUG):
        s = summarizer(cfg, client, LONG_MEMO, chunk_chars=6000, num_ctx=16384)
        s.run(transcript(200))
    sent = memo_of(client.calls[0])
    assert len(sent) <= cfg.summary.memo_max_chars == 4000
    body = sent.removesuffix("\n" + TRUNCATED_MARK)
    assert body != sent and LONG_MEMO.startswith(body + "\n")  # whole lines from the head
    assert all(memo_of(c) == sent for c in client.calls)
    assert any(r.levelno == logging.WARNING and "memo" in r.getMessage() for r in caplog.records)
    assert "秘密の語句" not in caplog.text
    assert_within_budget(s, client)


def test_memo_takes_at_most_half_of_the_request_budget(cfg, scripted):
    client = scripted()
    s = summarizer(cfg, client, LONG_MEMO, num_ctx=8192)
    half = (int(8192 * S.CTX_FILL) - S.OUTPUT_RESERVE) // 2
    assert half < cfg.summary.memo_max_chars
    s.run(transcript())
    assert half - 100 < len(memo_of(client.calls[0])) <= half
    assert_within_budget(s, client)


@pytest.mark.parametrize("template", ["general", "meeting"])
@pytest.mark.parametrize("n_lines", [1, 10, 60])
def test_memo_never_makes_a_summary_fail_at_a_small_num_ctx(cfg, scripted, template, n_lines):
    succeeded = 0
    for num_ctx in range(3000, 9001, 250):
        client = scripted(lambda m, n: "- 決定" + "い" * 200)
        try:
            summarizer(cfg, client, None, template, num_ctx=num_ctx).run(transcript(n_lines))
        except llm.LLMError:
            continue  # this context is too small even without a memo
        client = scripted(lambda m, n: "- 決定" + "い" * 200)
        s = summarizer(cfg, client, LONG_MEMO, template, num_ctx=num_ctx)
        s.run(transcript(n_lines))
        assert_within_budget(s, client)
        assert len({memo_of(c) for c in client.calls if s.memo}) <= 1
        succeeded += 1
    assert succeeded > 10


@pytest.mark.parametrize("kw", [{"num_ctx": 1800}, {"num_ctx": 16384, "memo_max_chars": 0}])
def test_no_room_or_switched_off_means_no_memo(cfg, caplog, kw):
    cfg.summary.memo_max_chars = kw.pop("memo_max_chars", cfg.summary.memo_max_chars)
    s = summarizer(cfg, None, MEMO, **kw)
    plain = summarizer(cfg, None, None, **kw)
    assert s.memo == "" and s._messages("u") == plain._messages("u")
    if cfg.summary.memo_max_chars == 0:
        assert "memo" not in caplog.text


# --- summarize_session -----------------------------------------------------------------------------


def test_summarize_session_sends_the_memo_and_stores_its_hash(repo, cfg, session, add_transcript, scripted, caplog):
    add_transcript(repo, session.id, [(0, 2000, "予算の話です", None)])
    repo.update_session(session.id, memo=MEMO)
    client = scripted(lambda m, n: "タイトル" if m[0]["content"].startswith(llm.TITLE_TASK_TAG) else "- x")
    with caplog.at_level(logging.DEBUG):
        summary = S.summarize_session(cfg, repo, session.id)
    assert summary.memo_hash == memo_hash(MEMO) == repo.latest_summary(session.id).memo_hash
    first, title = client.calls
    assert memo_of(first) == MEMO
    assert "高橋" not in title[0]["content"] + title[1]["content"]  # titles are made from the summary only
    assert "高橋" not in caplog.text


def test_summarize_session_without_a_memo_stores_no_hash(repo, cfg, session, add_transcript, scripted):
    add_transcript(repo, session.id, [(0, 2000, "あ", None)])
    client = scripted()
    assert S.summarize_session(cfg, repo, session.id).memo_hash is None
    assert S.MEMO_HEADER not in client.users[0] and S.MEMO_RULES not in client.users[0]


def test_the_hash_is_of_the_memo_that_was_read(repo, cfg, session, add_transcript, scripted):
    add_transcript(repo, session.id, [(0, 2000, "あ", None)])
    repo.update_session(session.id, memo="古いメモ")

    def reply(messages, n):
        repo.update_session(session.id, memo="新しいメモ")  # edited while the summary is being made
        return "- x"

    scripted(reply)
    assert S.summarize_session(cfg, repo, session.id).memo_hash == memo_hash("古いメモ")


def test_the_hash_is_of_the_whole_memo_even_when_it_is_cut(repo, cfg, session, add_transcript):
    add_transcript(repo, session.id, [(0, 2000, "あ", None)])
    repo.update_session(session.id, memo=LONG_MEMO)
    assert S.summarize_session(cfg, repo, session.id).memo_hash == memo_hash(LONG_MEMO)


def test_empty_transcript_still_stores_the_hash(repo, cfg, session, scripted):
    client = scripted()
    repo.update_session(session.id, memo=MEMO)
    summary = S.summarize_session(cfg, repo, session.id)
    assert summary.markdown == S.EMPTY_SUMMARY and summary.memo_hash == memo_hash(MEMO)
    assert client.calls == []


def test_generate_summary_takes_the_memo(cfg, scripted):
    client = scripted()
    tpl = load_template(cfg, "general")
    S.generate_summary(client, cfg, tpl, "[00:00:01] a", VALUES, memo=MEMO)
    assert memo_of(client.calls[0]) == MEMO
