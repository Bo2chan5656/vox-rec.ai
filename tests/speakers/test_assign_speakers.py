"""assign_speakers(): the pure assignment algorithm (SPK-03)."""

from __future__ import annotations

from voicevault.models import Segment, Word
from voicevault.speakers.assign import assign_speakers, segments_from_asr
from voicevault.speakers.turns import Turn

A, B, C = "SPEAKER_00", "SPEAKER_01", "SPEAKER_02"


def seg(words: list[tuple[int, int, str]], text: str | None = None, *, conf: float | None = 0.5, ps=None) -> Segment:
    ws = [Word(s, e, t, None if ps is None else ps[i]) for i, (s, e, t) in enumerate(words)]
    return Segment(
        start_ms=words[0][0],
        end_ms=words[-1][1],
        text="".join(t for _, _, t in words).strip() if text is None else text,
        confidence=conf,
        words=ws,
    )


def labels(out: list[Segment]) -> list[str | None]:
    return [s.speaker for s in out]


# --- clean split ------------------------------------------------------------------------------
def test_clean_split_mid_segment():
    s = seg(
        [(0, 400, "今日は"), (400, 900, "晴れ"), (900, 1500, "ですね"), (1600, 2000, "そう"), (2000, 2600, "ですね")],
        ps=[0.9, 0.7, 0.8, 0.5, 0.3],
    )
    turns = [Turn(0, 1550, A), Turn(1550, 3000, B)]
    out = assign_speakers([s], turns)
    assert labels(out) == [A, B]
    assert [o.text for o in out] == ["今日は晴れですね", "そうですね"]
    assert (out[0].start_ms, out[0].end_ms) == (0, 1500)
    assert (out[1].start_ms, out[1].end_ms) == (1600, 2600)
    assert abs(out[0].confidence - 0.8) < 1e-9 and abs(out[1].confidence - 0.4) < 1e-9
    assert [len(o.words) for o in out] == [3, 2]
    assert all(o.id is None and o.seq is None for o in out)
    # input untouched
    assert s.speaker is None and len(s.words) == 5


def test_split_keeps_original_spacing():
    s = seg([(0, 500, "Hello"), (500, 1000, "world."), (1200, 1700, "Hi"), (1700, 2300, "there")],
            text="Hello world. Hi there")  # fmt: skip
    out = assign_speakers([s], [Turn(0, 1100, A), Turn(1100, 2400, B)])
    assert [o.text for o in out] == ["Hello world.", "Hi there"]


def test_three_way_split_and_back():
    s = seg([(0, 700, "あ"), (700, 1400, "い"), (1500, 2200, "う"), (2200, 2900, "え"), (3000, 3700, "お"),
             (3700, 4400, "か")])  # fmt: skip
    turns = [Turn(0, 1450, A), Turn(1450, 2950, B), Turn(2950, 5000, A)]
    out = assign_speakers([s], turns)
    assert labels(out) == [A, B, A]
    assert [o.text for o in out] == ["あい", "うえ", "おか"]


def test_single_speaker_segment_is_kept_as_is():
    s = seg([(100, 500, "は"), (500, 900, "い")], text="はい", conf=0.42, ps=[0.1, 0.2])
    out = assign_speakers([s], [Turn(0, 2000, B)])
    assert len(out) == 1
    assert (out[0].speaker, out[0].text, out[0].start_ms, out[0].end_ms, out[0].confidence) == (
        B,
        "はい",
        100,
        900,
        0.42,
    )


# --- overlaps / ties -------------------------------------------------------------------------
def test_max_overlap_wins_with_overlapping_turns():
    s = seg([(0, 1000, "ことば"), (1000, 2000, "です")])
    # B overlaps the 1st word for 300 ms, A for 700 ms
    out = assign_speakers([s], [Turn(0, 700, A), Turn(700, 1000, B), Turn(900, 2000, A)])
    assert labels(out) == [A]


def test_overlap_tie_prefers_previous_word_speaker():
    s = seg([(0, 1000, "一"), (1000, 2000, "二"), (2000, 3000, "三"), (3000, 4000, "四")])
    # word "三" overlaps A and B equally (both whole). Previous word is B -> B.
    turns = [Turn(0, 1000, A), Turn(1000, 3000, B), Turn(2000, 3000, A), Turn(3000, 4000, B)]
    out = assign_speakers([s], turns)
    assert labels(out) == [A, B]
    assert [o.text for o in out] == ["一", "二三四"]


def test_overlap_tie_without_previous_uses_smallest_label():
    s = seg([(0, 1000, "同時")])
    out = assign_speakers([s], [Turn(0, 1000, B), Turn(0, 1000, A)])
    assert labels(out) == [A]


def test_sum_of_turns_per_speaker():
    # A has two short turns (2 x 300 ms) inside the word, B one 500 ms turn -> A wins (600 > 500)
    s = seg([(0, 1500, "長い単語")])
    out = assign_speakers([s], [Turn(0, 300, A), Turn(300, 800, B), Turn(1000, 1300, A)])
    assert labels(out) == [A]


# --- words outside turns ----------------------------------------------------------------------
def test_nearest_turn_within_one_second():
    # word at 2000-2400 lies in a gap: A ends at 1200 (800 ms away), B starts at 3300 (900 ms away)
    s1 = seg([(2000, 2400, "えっと")])
    out = assign_speakers([s1], [Turn(0, 1200, A), Turn(3300, 5000, B)])
    assert labels(out) == [A]
    s2 = seg([(2000, 2400, "えっと")])
    out = assign_speakers([s2], [Turn(0, 900, A), Turn(3000, 5000, B)])  # 1100 vs 600 ms
    assert labels(out) == [B]


def test_word_far_from_turns_takes_segment_majority():
    # last word is > 1 s after any turn -> segment majority (B covers most word time)
    s = seg([(0, 500, "あ"), (500, 1500, "いいい"), (1500, 2500, "ううう"), (5000, 5300, "え")])
    out = assign_speakers([s], [Turn(0, 500, A), Turn(500, 2500, B)])
    # "あ" is a 1-word < 600 ms run -> smoothed into B as well
    assert labels(out) == [B]
    assert len(out) == 1 and out[0].text == "あいいいうううえ"


def test_segment_far_from_all_turns_gets_none():
    s = seg([(10_000, 10_500, "遠い")])
    out = assign_speakers([s], [Turn(0, 1000, A)])
    assert labels(out) == [None]


# --- smoothing --------------------------------------------------------------------------------
def test_smoothing_absorbs_short_single_word_run():
    s = seg([(0, 600, "これは"), (600, 1000, "えー"), (1000, 1700, "ですね")])
    # the middle word overlaps B mostly but is a single 400 ms word between A runs
    out = assign_speakers([s], [Turn(0, 650, A), Turn(650, 1000, B), Turn(1000, 2000, A)])
    assert labels(out) == [A]
    assert out[0].text == "これはえーですね"


def test_smoothing_keeps_long_single_word_run():
    s = seg([(0, 600, "これは"), (600, 1300, "ながーい"), (1300, 1900, "ですね")])
    out = assign_speakers([s], [Turn(0, 600, A), Turn(600, 1300, B), Turn(1300, 2000, A)])
    assert labels(out) == [A, B, A]


def test_smoothing_keeps_two_word_run():
    s = seg([(0, 600, "これは"), (600, 800, "は"), (800, 1000, "い"), (1000, 1600, "ですね")])
    out = assign_speakers([s], [Turn(0, 600, A), Turn(600, 1000, B), Turn(1000, 2000, A)])
    assert labels(out) == [A, B, A]
    assert [o.text for o in out] == ["これは", "はい", "ですね"]


def test_smoothing_between_different_neighbours_picks_closer_speaker():
    s = seg([(300, 1000, "前半"), (1000, 1300, "x"), (1300, 2300, "後半")])
    turns = [Turn(300, 1000, A), Turn(1000, 1300, C), Turn(1300, 3300, B)]
    out = assign_speakers([s], turns)
    assert labels(out) == [A, B]  # B overlaps the ±1 s window around "x" more than A
    assert [o.text for o in out] == ["前半", "x後半"]
    # a symmetric situation goes to the previous run
    s2 = seg([(0, 1000, "前半"), (1000, 1300, "x"), (1300, 2300, "後半")])
    out = assign_speakers([s2], [Turn(0, 1000, A), Turn(1000, 1300, C), Turn(1300, 2300, B)])
    assert [o.text for o in out] == ["前半x", "後半"]


def test_smoothing_edge_run():
    s = seg([(0, 300, "あ"), (300, 1300, "いいい"), (1300, 2300, "ううう")])
    out = assign_speakers([s], [Turn(0, 300, A), Turn(300, 3000, B)])
    assert labels(out) == [B]


# --- text mismatch / no words / no turns --------------------------------------------------------
def test_text_mismatch_falls_back_to_majority_without_split():
    s = seg([(0, 1000, "今日は"), (1000, 1500, "晴れ"), (1600, 2000, "です")], text="本日は晴天です")
    out = assign_speakers([s], [Turn(0, 1000, A), Turn(1000, 2000, B)])
    assert len(out) == 1
    assert out[0].speaker == A  # A 1000 ms vs B 900 ms
    assert out[0].text == "本日は晴天です" and len(out[0].words) == 3


def test_whitespace_only_difference_is_not_a_mismatch():
    s = seg([(0, 1000, "今日は"), (1000, 2000, "晴れ"), (2000, 3000, "です")], text=" 今日は 晴れ  です ")
    out = assign_speakers([s], [Turn(0, 1000, A), Turn(1000, 3000, B)])
    assert [o.text for o in out] == ["今日は", "晴れ  です"]


def test_blank_words_follow_previous_word():
    s = seg([(0, 900, "前"), (900, 1000, " "), (1000, 1900, "後")], text="前 後")
    out = assign_speakers([s], [Turn(0, 950, A), Turn(950, 2000, B)])
    assert [o.text for o in out] == ["前", "後"]
    assert [len(o.words) for o in out] == [2, 1]


def test_segment_without_words_uses_max_overlap():
    s = Segment(start_ms=1000, end_ms=3000, text="単語なし", confidence=0.3)
    out = assign_speakers([s], [Turn(0, 1500, A), Turn(1500, 4000, B)])
    assert labels(out) == [B] and out[0].text == "単語なし" and out[0].confidence == 0.3


def test_segment_without_words_near_turn():
    s = Segment(start_ms=1000, end_ms=2000, text="近い")
    assert labels(assign_speakers([s], [Turn(2500, 4000, B)])) == [B]
    assert labels(assign_speakers([s], [Turn(3500, 4000, B)])) == [None]


def test_no_turns_gives_none():
    segs = [seg([(0, 500, "あ")]), Segment(start_ms=600, end_ms=900, text="い")]
    for turns in (None, [], [Turn(5, 5, A)]):  # zero-length turns are dropped
        out = assign_speakers(segs, turns)
        assert labels(out) == [None, None]
        assert [o.text for o in out] == ["あ", "い"]


def test_turns_accept_dicts_and_tuples_in_any_order():
    s = seg([(0, 500, "あ"), (500, 1000, "い"), (1100, 1600, "う"), (1600, 2100, "え")])
    as_dicts = [{"start_ms": 1050, "end_ms": 2200, "speaker": B}, {"start_ms": 0, "end_ms": 1050, "speaker": A}]
    as_tuples = [(1050, 2200, B), (0, 1050, A)]
    assert labels(assign_speakers([s], as_dicts)) == [A, B]
    assert labels(assign_speakers([s], as_tuples)) == [A, B]


def test_many_segments_keep_order():
    segs = [seg([(i * 1000, i * 1000 + 800, f"w{i}")]) for i in range(20)]
    turns = [Turn(i * 1000, i * 1000 + 1000, A if i % 2 == 0 else B) for i in range(20)]
    out = assign_speakers(segs, turns)
    assert labels(out) == [A if i % 2 == 0 else B for i in range(20)]
    assert [o.text for o in out] == [f"w{i}" for i in range(20)]


def test_segments_from_asr_parses_and_sorts():
    doc = {
        "segments": [
            {"start_ms": 2000, "end_ms": 3000, "text": "後", "confidence": None, "words": []},
            {
                "start_ms": 0.4,
                "end_ms": 999.6,
                "text": "前",
                "confidence": 0.5,
                "words": [{"start_ms": 0, "end_ms": 1000, "text": "前", "p": None}],
            },
        ]
    }
    out = segments_from_asr(doc)
    assert [s.text for s in out] == ["前", "後"]
    assert (out[0].start_ms, out[0].end_ms) == (0, 1000)
    assert out[0].words[0].p is None and out[1].confidence is None
