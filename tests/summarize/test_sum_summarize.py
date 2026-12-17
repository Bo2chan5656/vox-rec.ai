"""format_transcript, chunking/map-reduce, num_ctx guard, versioning, title, empty transcript."""

from __future__ import annotations

import pytest

from voicevault.models import Segment, Speaker
from voicevault.summarize import llm
from voicevault.summarize import summarize as S
from voicevault.summarize.templates import load_template

# --- format_transcript / merging ---------------------------------------------------------------------


def seg(a, b, text, sp=None):
    return Segment(start_ms=a, end_ms=b, text=text, speaker=sp)


def test_format_ts():
    assert S.format_ts(0) == "00:00:00"
    assert S.format_ts(83_999) == "00:01:23"
    assert S.format_ts(3_725_000) == "01:02:05"


def test_format_transcript_merges_same_speaker_and_uses_names():
    segs = [
        seg(0, 2000, "こんにちは。", "SPEAKER_00"),
        seg(2100, 4000, "今日は予算の話です。", "SPEAKER_00"),
        seg(4500, 6000, "はい。", "SPEAKER_01"),
        seg(6500, 8000, "続けます。", "SPEAKER_00"),
    ]
    spk = [Speaker("SPEAKER_00", "田中"), Speaker("SPEAKER_01", None)]
    assert S.format_transcript(segs, spk).split("\n") == [
        "[00:00:00] 田中: こんにちは。今日は予算の話です。",
        "[00:00:04] 話者2: はい。",
        "[00:00:06] 田中: 続けます。",
    ]


def test_format_transcript_without_diarization_has_no_names():
    segs = [seg(0, 1000, "あ"), seg(1100, 2000, "い"), seg(70_000, 71_000, "う")]
    lines = S.format_transcript(segs, []).split("\n")
    assert lines == ["[00:00:00] あい", "[00:01:10] う"]


def test_merge_is_limited_by_block_length_gap_and_blank_text():
    segs = [seg(i * 10_000, i * 10_000 + 9_000, f"文{i}。", "A") for i in range(8)]
    blocks = S.merge_segments(segs, [])
    assert len(blocks) > 1 and all(b.end_ms - b.start_ms <= S.BLOCK_MAX_MS for b in blocks)
    gap = S.merge_segments([seg(0, 1000, "a", "A"), seg(60_000, 61_000, "b", "A"), seg(61_000, 62_000, "  ", "A")], [])
    assert [b.text for b in gap] == ["a", "b"]


def test_ascii_words_are_joined_with_space():
    blocks = S.merge_segments([seg(0, 1000, "hello", "A"), seg(1000, 2000, "world", "A")], [])
    assert blocks[0].text == "hello world"


def test_unnamed_speaker_numbering_follows_sorted_labels():
    segs = [seg(0, 1, "x", "SPEAKER_01"), seg(2, 3, "y", "SPEAKER_00")]
    names = S.speaker_names(segs, [])
    assert names == {"SPEAKER_00": "話者1", "SPEAKER_01": "話者2"}


# --- heading demotion -----------------------------------------------------------------------------


def test_demote_headings():
    md = "# A\n## B\ntext\n```\n# not a heading\n```\n### C"
    out = S.demote_headings(md)
    assert out.split("\n") == ["### A", "#### B", "text", "```", "# not a heading", "```", "#####" + " C"]
    assert S.demote_headings("### X\n#### Y") == "### X\n#### Y"
    assert S.demote_headings("no headings") == "no headings"


# --- chunking -----------------------------------------------------------------------------------


def test_split_lines_respects_limit_and_lines():
    text = "\n".join(f"line{i:03d}" for i in range(100))
    chunks = S.split_lines(text, 50)
    assert all(len(c) <= 50 for c in chunks)
    assert "\n".join(chunks) == text
    assert S.split_lines("x" * 120, 50) == ["x" * 50, "x" * 50, "x" * 20]


# --- map-reduce with a scripted client ------------------------------------------------------------


def long_transcript(n_lines=60, width=100):
    return "\n".join(f"[{S.format_ts(i * 5000)}] 田中: " + ("あ" * width) for i in range(n_lines))


def make_summarizer(cfg, client, **llm_kw):
    for k, v in llm_kw.items():
        setattr(cfg.llm, k, v)
    tpl = load_template(cfg, "general")
    values = {"date": "2026-01-01 10:00", "duration": "10分", "speakers": "田中"}
    return S.Summarizer(client, cfg, tpl, values)


def test_short_transcript_single_pass(cfg, scripted):
    client = scripted(lambda m, n: "### 要点\n- x")
    s = make_summarizer(cfg, client, chunk_chars=6000)
    out = s.run("[00:00:01] 田中: 短い")
    assert out == "### 要点\n- x"
    assert len(client.calls) == 1
    sys_msg, user = client.calls[0]
    assert sys_msg["role"] == "system" and "日本語" in sys_msg["content"]
    assert "[00:00:01] 田中: 短い" in user["content"] and "2026-01-01 10:00" in user["content"]
    assert "{transcript}" not in user["content"] and "{structure}" not in user["content"]


def test_long_transcript_map_then_reduce_call_counts(cfg, scripted):
    client = scripted()
    transcript = long_transcript(60, 100)  # ~ 6900 chars
    s = make_summarizer(cfg, client, chunk_chars=2000, num_ctx=16384)
    s.run(transcript)
    chunks = S.split_lines(transcript, s._body_limit(s.tpl.map, "transcript"))
    n = len(chunks)
    assert n >= 3
    assert s.chunks == n
    assert len(client.calls) == n + 1  # n map calls + 1 reduce (notes are short)
    # map prompts carry the chunk, reduce prompt carries all the notes
    assert all("パート" in u for u in client.users[:n])
    assert "メモ1" in client.users[-1] and f"メモ{n}" in client.users[-1]
    # every chunk of transcript appears exactly once in the map calls
    assert (
        "\n".join(u.split("--- 文字起こし（パート", 1)[1].split("） ---\n", 1)[1] for u in client.users[:n])
        == transcript
    )


NOTES_MARK = "--- 部分メモ ---"
INTERMEDIATE_MARK = "これは途中のまとめです"


def is_reduce(user: str) -> bool:
    return NOTES_MARK in user


def is_intermediate(user: str) -> bool:
    return INTERMEDIATE_MARK in user


def asked_chars(user: str) -> int:
    """The target of the length instruction (約N文字以内)."""
    return int(user.rsplit("約", 1)[1].split("文字", 1)[0])


def assert_all_fit(s, client):
    for call in client.calls:
        assert s.fits(call), s.request_tokens(call)
        assert s.request_tokens(call) + S.OUTPUT_RESERVE <= int(s.cfg.llm.num_ctx * S.CTX_FILL)


def test_reduce_is_recursive_when_notes_are_still_too_long(cfg, scripted):
    def reply(messages, n):
        return ("う" * 300) if is_reduce(messages[-1]["content"]) else ("い" * 400)

    client = scripted(reply)
    s = make_summarizer(cfg, client, chunk_chars=6000, num_ctx=5000)  # the context budget forces recursion
    s.run(long_transcript(80, 100))
    n_chunks = s.chunks
    reduce_calls = [u for u in client.users if is_reduce(u)]
    assert n_chunks >= 3
    assert len(reduce_calls) >= 3  # intermediate reductions plus the final one
    assert len(client.calls) == n_chunks + len(reduce_calls)
    assert is_reduce(client.users[-1]) and not is_intermediate(client.users[-1])
    assert all(is_intermediate(u) for u in reduce_calls[:-1])
    limit = s._reduce_limit()
    assert limit < 2000
    for u in reduce_calls:  # no reduce body is larger than the reduce limit
        assert len(u.split(NOTES_MARK + "\n", 1)[1].split("\n\n（これは途中", 1)[0]) <= limit
    assert_all_fit(s, client)


def test_reduce_is_not_capped_by_chunk_chars(cfg, scripted):
    """Notes longer than llm.chunk_chars in total but within the context budget: one reduce call."""

    def reply(messages, n):
        return "う" * 500 if is_reduce(messages[-1]["content"]) else "い" * 700

    client = scripted(reply)
    s = make_summarizer(cfg, client, chunk_chars=1500, num_ctx=16384)
    s.run(long_transcript(60, 100))
    assert s.chunks >= 4 and s.chunks * 700 > 1500  # the notes alone exceed chunk_chars
    reduce_calls = [u for u in client.users if is_reduce(u)]
    assert len(reduce_calls) == 1 and not is_intermediate(reduce_calls[0])
    assert all(len(c[1]["content"].split("） ---\n", 1)[1]) <= 1500 for c in client.calls[: s.chunks])  # map
    assert_all_fit(s, client)


def test_reduce_limit_is_the_context_budget(cfg):
    s = make_summarizer(cfg, None, chunk_chars=6000, num_ctx=16384)
    assert s._reduce_limit() > 6000  # not capped by chunk_chars
    user = s._prompt(s.tpl.reduce, notes="あ" * s._reduce_limit()) + S._length_instruction(10**7)
    assert s.fits(s._messages(user)) and not s.fits(s._messages(user + "あ"))


def test_stalled_reduce_condenses_long_notes_and_completes(cfg, scripted):
    """The runner.log failure: an intermediate summary as long as its input did not fit with the next
    note (previously LLMError). Now the long note is condensed on its own and the final reduce runs."""

    def reply(messages, n):
        user = messages[-1]["content"]
        if not is_intermediate(user):
            return "### 要点\n- 最終"
        if "【パート" in user:  # an intermediate merge that ignores the length instruction
            return "う" * (s._reduce_limit() - 400)
        return "え" * asked_chars(user)  # condensing one note follows the instruction

    client = scripted(reply)
    s = make_summarizer(cfg, client, chunk_chars=6000, num_ctx=8192)
    limit = s._reduce_limit()
    notes = ["あ" * 950] * 5  # 4 notes fit into one batch, the 5th does not
    assert s._reduce(notes) == "### 要点\n- 最終"
    users = client.users
    assert len(users) == 3  # merge [1-4], condense that merge, final [condensed, 5]
    assert "【パート 1/4】" in users[0] and is_intermediate(users[0])
    assert asked_chars(users[0]) == int(limit / 2 * S.INTERMEDIATE_SHARE)
    assert is_intermediate(users[1]) and "【パート" not in users[1]
    assert asked_chars(users[1]) == int(limit / 2 * S.INTERMEDIATE_SHARE)
    final = users[-1]
    assert not is_intermediate(final) and "【パート 1/2】" in final and "あ" * 950 in final
    assert final == s._prompt(s.tpl.reduce, notes=S._notes_text(["え" * asked_chars(users[1]), "あ" * 950]))
    assert_all_fit(s, client)


def test_oversized_note_is_condensed_in_pieces(cfg, scripted):
    def reply(messages, n):
        user = messages[-1]["content"]
        return "え" * asked_chars(user) if is_intermediate(user) else "### 要点\n- 最終"

    client = scripted(reply)
    s = make_summarizer(cfg, client, chunk_chars=6000, num_ctx=8192)
    big = "\n".join(["あ" * 99] * 90)  # ~9000 chars, more than one request can hold
    assert len(big) > s._reduce_limit()
    assert s._reduce([big]) == "### 要点\n- 最終"
    assert len(client.calls) >= 4 and all(is_intermediate(u) for u in client.users[:-1])
    assert not is_intermediate(client.users[-1])
    assert_all_fit(s, client)


def test_reduce_gives_up_when_the_model_ignores_the_length(cfg, scripted):
    """A model that always answers at length: no endless loop, a clear error after a few calls."""
    client = scripted(lambda m, n: "う" * 5000)
    s = make_summarizer(cfg, client, chunk_chars=6000, num_ctx=8192)
    with pytest.raises(llm.LLMError, match=r"colab\.llm\.num_ctx"):
        s._reduce(["あ" * 3000] * 3)
    assert len(client.calls) == 3  # one condense round; the notes did not get shorter
    assert all(is_intermediate(u) for u in client.users)
    assert_all_fit(s, client)


def test_reduce_stops_after_max_levels_when_it_never_converges(cfg, scripted):
    """Every condensed note is only slightly shorter: bounded by MAX_REDUCE_LEVELS, then the error."""

    def reply(messages, n):
        body = messages[-1]["content"].split(NOTES_MARK + "\n", 1)[1].split("\n\n（これは途中", 1)[0]
        return "う" * int(len(body) * 0.97)

    client = scripted(reply)
    s = make_summarizer(cfg, client, chunk_chars=6000, num_ctx=8192)
    with pytest.raises(llm.LLMError, match="部分メモが長すぎて1つにまとめられませんでした。"):
        s._reduce(["あ" * 3000] * 3)
    assert len(client.calls) == 3 * S.MAX_REDUCE_LEVELS
    assert_all_fit(s, client)


def test_num_ctx_guard_rechunks_smaller_than_chunk_chars(cfg, scripted):
    client = scripted()
    transcript = long_transcript(60, 100)
    s = make_summarizer(cfg, client, chunk_chars=100_000, num_ctx=4096)  # chunk_chars alone would not chunk
    s.run(transcript)
    assert len(client.calls) > 2
    limit = int(4096 * 0.8)
    for call in client.calls:
        assert s.request_tokens(call) + S.OUTPUT_RESERVE <= limit, s.request_tokens(call)


def test_single_pass_is_skipped_when_it_would_not_fit_num_ctx(cfg, scripted):
    client = scripted()
    s = make_summarizer(cfg, client, chunk_chars=100_000, num_ctx=4096)
    s.run(long_transcript(10, 100))  # prompt + 1.1k chars + reserve exceed 80% of 4096
    assert len(client.calls) >= 2


def test_num_ctx_too_small_is_an_error(cfg, scripted):
    client = scripted()
    s = make_summarizer(cfg, client, chunk_chars=6000, num_ctx=2048)
    with pytest.raises(llm.LLMError, match="num_ctx"):
        s.run(long_transcript(60, 100))
    assert client.calls == []


def test_map_rechunks_when_estimate_overflows(cfg, scripted):
    """The safety net: a chunk that does not fit is halved instead of being sent."""
    client = scripted()
    s = make_summarizer(cfg, client, chunk_chars=6000, num_ctx=4096)
    big = long_transcript(30, 100)  # ~3.4k chars, over the budget
    out = s._map(big, "1/1")
    assert len(client.calls) >= 2
    assert all(s.fits(c) for c in client.calls)
    assert out.count("\n") >= 1


# --- summarize_session -----------------------------------------------------------------------------


def test_summarize_session_stores_versions_and_keeps_old(repo, cfg, session, add_transcript):
    add_transcript(repo, session.id, [(0, 2000, "予算を見直しましょう", "SPEAKER_00")], {"SPEAKER_00": "田中"})
    first = S.summarize_session(cfg, repo, session.id)
    second = S.summarize_session(cfg, repo, session.id, template="meeting", model="other-model")
    assert (first.version, second.version) == (1, 2)
    assert first.template == "general" and first.model == cfg.llm.model and first.location == "local"
    assert second.template == "meeting" and second.model == "other-model"
    assert [s.version for s in repo.list_summaries(session.id)] == [1, 2]
    assert repo.latest_summary(session.id).markdown == second.markdown
    assert "予算を見直しましょう" in first.markdown and "[00:00:00] 田中" in first.markdown
    assert cfg.llm.model != "other-model"  # the caller's config is not mutated


def test_summarize_session_passes_model_to_client(repo, cfg, session, add_transcript, monkeypatch):
    add_transcript(repo, session.id, [(0, 2000, "あ", None)])
    seen = []
    monkeypatch.setattr(llm, "make_client", lambda c, **kw: seen.append(c.llm.model) or llm.FakeClient(c))
    S.summarize_session(cfg, repo, session.id, model="m-x")
    assert seen == ["m-x"]


def test_template_defaults_to_session_template(repo, cfg, session, add_transcript):
    add_transcript(repo, session.id, [(0, 2000, "あ", None)])
    repo.update_session(session.id, template="lecture")
    assert S.summarize_session(cfg, repo, session.id).template == "lecture"


def test_unknown_template_and_session(repo, cfg, session, add_transcript):
    from voicevault.summarize.templates import TemplateNotFoundError

    add_transcript(repo, session.id, [(0, 2000, "あ", None)])
    with pytest.raises(TemplateNotFoundError):
        S.summarize_session(cfg, repo, session.id, template="zzz")
    with pytest.raises(LookupError):
        S.summarize_session(cfg, repo, "20990101-000000-abcd")


def test_auto_title_generated_once_and_not_overwritten(repo, cfg, session, add_transcript):
    add_transcript(repo, session.id, [(0, 2000, "予算の見直しについて", "SPEAKER_00")])
    assert repo.get_session(session.id).title is None
    S.summarize_session(cfg, repo, session.id)
    title = repo.get_session(session.id).title
    assert title and len(title) <= 30
    repo.update_session(session.id, title="手動のタイトル")
    S.summarize_session(cfg, repo, session.id)
    assert repo.get_session(session.id).title == "手動のタイトル"


def test_auto_title_disabled(repo, cfg, session, add_transcript):
    cfg.summary.auto_title = False
    add_transcript(repo, session.id, [(0, 2000, "予算の見直しについて", None)])
    S.summarize_session(cfg, repo, session.id)
    assert repo.get_session(session.id).title is None


def test_title_is_cleaned_and_truncated(repo, cfg, session, add_transcript, scripted):
    add_transcript(repo, session.id, [(0, 2000, "あ", None)])

    def reply(messages, n):
        if messages[0]["content"].startswith(llm.TITLE_TASK_TAG):
            return "タイトル：「" + "長い" * 30 + "」\n余計な行"
        return "### 要点\n- あ"

    scripted(reply)
    S.summarize_session(cfg, repo, session.id)
    title = repo.get_session(session.id).title
    assert len(title) == 30 and "「" not in title and "タイトル" not in title


def test_title_failure_does_not_fail_the_summary(repo, cfg, session, add_transcript, scripted):
    add_transcript(repo, session.id, [(0, 2000, "あ", None)])

    def reply(messages, n):
        if messages[0]["content"].startswith(llm.TITLE_TASK_TAG):
            raise llm.LLMError("x")
        return "### 要点\n- あ"

    scripted(reply)
    assert S.summarize_session(cfg, repo, session.id).version == 1
    assert repo.get_session(session.id).title is None


def test_empty_transcript_does_not_call_llm(repo, cfg, session, scripted, add_transcript):
    client = scripted()
    s = S.summarize_session(cfg, repo, session.id)
    assert s.markdown == "発話が検出されませんでした。"
    assert client.calls == []
    assert repo.get_session(session.id).title is None
    add_transcript(repo, session.id, [(0, 1000, "   ", None)])  # blank text counts as empty
    assert S.summarize_session(cfg, repo, session.id).version == 2
    assert client.calls == []


def test_summary_headings_are_normalized(repo, cfg, session, add_transcript, scripted):
    add_transcript(repo, session.id, [(0, 2000, "あ", None)])
    scripted(lambda m, n: "# 概要\n本文\n## 詳細\n- x")
    s = S.summarize_session(cfg, repo, session.id)
    assert s.markdown.startswith("### 概要") and "#### 詳細" in s.markdown


def test_long_session_uses_map_reduce_end_to_end(repo, cfg, session, add_transcript, scripted):
    rows = [(i * 5000, i * 5000 + 4000, "あ" * 100, "SPEAKER_00" if i % 2 else "SPEAKER_01") for i in range(80)]
    add_transcript(repo, session.id, rows)
    cfg.llm.chunk_chars = 2000
    client = scripted(lambda m, n: "### 要点\n- x（[00:00:01] 話者1）")
    S.summarize_session(cfg, repo, session.id)
    assert len(client.calls) > 3
    assert client.calls[-1][0]["content"].startswith(llm.TITLE_TASK_TAG)  # title is the last call


def test_run_step(repo, paths, cfg, session, add_transcript):
    import logging

    from voicevault.pipeline.context import StepContext

    add_transcript(repo, session.id, [(0, 2000, "あ", None)])
    progress = []
    ctx = StepContext(
        session=repo.get_session(session.id), repo=repo, paths=paths, config=cfg,
        log=logging.getLogger("t"), progress=progress.append,
    )  # fmt: skip
    S.run(ctx)
    assert repo.latest_summary(session.id) is not None
    assert progress and progress[-1] == 1.0
