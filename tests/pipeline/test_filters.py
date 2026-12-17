from __future__ import annotations

from voicevault.pipeline.asr.base import AsrSegment, AsrWord
from voicevault.pipeline.asr.filters import collapse_loops, filter_segments, is_hallucination_phrase


def seg(text, start=0, end=1000, conf=0.8, words=None):
    return AsrSegment(start_ms=start, end_ms=end, text=text, confidence=conf, words=words or [])


def char_words(text, start=0, step=100):
    return [AsrWord(start + i * step, start + (i + 1) * step, ch, 0.9) for i, ch in enumerate(text)]


def test_hallucination_phrases():
    assert is_hallucination_phrase("ご視聴ありがとうございました")
    assert is_hallucination_phrase("ご視聴ありがとうございました。")
    assert is_hallucination_phrase(" チャンネル登録よろしくお願いします！")
    assert is_hallucination_phrase("ご視聴ありがとうございました。チャンネル登録お願いします")
    assert is_hallucination_phrase("字幕作成：山田")
    assert is_hallucination_phrase("Thanks for watching!")
    # real speech is kept
    assert not is_hallucination_phrase("ご清聴ありがとうございました")
    assert not is_hallucination_phrase("それでは会議を終わります。ご視聴ありがとうございました")
    assert not is_hallucination_phrase("字幕をつける作業は来週です")
    assert not is_hallucination_phrase("高評価")
    assert not is_hallucination_phrase("")


def test_drop_isolated_hallucination_segment():
    segs = [seg("本日の議題は予算です", 0, 2000), seg("ご視聴ありがとうございました", 5000, 7000)]
    assert [s.text for s in filter_segments(segs)] == ["本日の議題は予算です"]


def test_collapse_loop_text_only():
    s = collapse_loops(seg("そうですね、" * 8 + "わかりました"))
    assert s.text == "そうですね、わかりました"
    s = collapse_loops(seg("あ" * 15))
    assert s.text == "あ"


def test_collapse_loop_with_words_trims_words_and_end():
    text = "はいそうです" * 5
    words = char_words(text)
    s = collapse_loops(seg(text, 0, len(text) * 100, words=words))
    assert s.text == "はいそうです"
    assert [w.text for w in s.words] == list("はいそうです")
    assert s.end_ms == 600


def test_no_collapse_for_natural_repetition():
    for text in ["はい、はい、はい", "うんうんうん", "ありがとうございます、ありがとうございます", "ははは"]:
        assert collapse_loops(seg(text)).text == text


def test_consecutive_duplicates():
    a = seg("それでは次の議題に移ります", 0, 2000)
    b = seg("それでは次の議題に移ります。", 2500, 4500)  # same text, 0.5 s later -> dropped
    c = seg("それでは次の議題に移ります", 30000, 32000)  # far apart -> kept
    assert [s.start_ms for s in filter_segments([a, b, c])] == [0, 30000]
    # short backchannels are never treated as duplicates
    h1, h2 = seg("はい", 0, 300), seg("はい", 400, 700)
    assert len(filter_segments([h1, h2])) == 2


def test_low_confidence_tiny_segments():
    assert filter_segments([seg("えっ", 0, 400, conf=0.1)]) == []
    kept = [
        seg("えっ", 0, 400, conf=0.5),  # confident enough
        seg("今日は天気がいいですね", 1000, 3000, conf=0.1),  # long text
        seg("うん", 4000, 4300, conf=None),  # unknown confidence
    ]
    assert filter_segments(kept) == kept


def test_empty_after_cleaning_dropped():
    assert filter_segments([seg("、。", 0, 100)]) == []
