"""diarize.run / assign.run with the fake pipeline on real sessions (SPK-01〜05)."""

from __future__ import annotations

import json
import os

import pytest

from voicevault.models import Session, Step
from voicevault.pipeline.registry import get_step
from voicevault.speakers import assign, diarize
from voicevault.speakers.diarize import SpeakerCounts, resolve_speaker_counts
from voicevault.speakers.fake import detect_bursts

A, B = "SPEAKER_00", "SPEAKER_01"


def _turns(paths, sid):
    return json.loads((paths.work_dir(sid) / "diarization.json").read_text())


def test_registry_resolves_steps():
    assert get_step(Step.diarize) is diarize.run
    assert get_step(Step.assign) is assign.run


def test_fake_bursts_match_speechlike_layout(paths, make_wav, speechlike_regions, tmp_path):
    wav = make_wav(tmp_path / "a.wav", 10.0, sr=16000, kind="speechlike", subtype="PCM_16")
    bursts = detect_bursts(wav)
    expected = speechlike_regions(10.0)
    assert len(bursts) == len(expected)
    for (s, e), (es, ee) in zip(bursts, expected, strict=True):
        assert abs(s - es) <= 120 and abs(e - ee) <= 120


def test_fake_silence_has_no_turns(make_wav, tmp_path):
    assert detect_bursts(make_wav(tmp_path / "s.wav", 3.0, sr=16000, kind="silence")) == []


def test_diarize_run_writes_json_and_speakers(transcribed, make_ctx, repo, paths):
    s = transcribed()
    progress: list[float] = []
    diarize.run(make_ctx(s.id, progress=progress))
    doc = _turns(paths, s.id)
    assert doc["pipeline"] == "fake" and doc["num_speakers"] == 2
    assert [t["speaker"] for t in doc["turns"]] == [A, B, A, B]
    assert all(isinstance(t["start_ms"], int) and t["end_ms"] > t["start_ms"] for t in doc["turns"])
    sp = repo.list_speakers(s.id)
    assert [x.label for x in sp] == [A, B]
    exp = {lab: sum(t["end_ms"] - t["start_ms"] for t in doc["turns"] if t["speaker"] == lab) for lab in (A, B)}
    assert {x.label: x.total_ms for x in sp} == exp
    assert progress[0] == 0.0 and progress[-1] == 1.0
    # no temp files left behind
    assert not [p for p in paths.work_dir(s.id).iterdir() if p.name.endswith(".tmp")]


def test_assign_run_splits_and_labels(transcribed, make_ctx, repo, paths):
    s = transcribed()
    diarize.run(make_ctx(s.id))
    assign.run(make_ctx(s.id))
    segs = repo.list_segments(s.id)
    assert [(x.seq, x.speaker, x.text) for x in segs] == [
        (0, A, "こんにちは今日は"),
        (1, B, "はいそうですね"),
        (2, A, "では次の議題です"),
        (3, B, "了解です"),
    ]
    assert (segs[1].start_ms, segs[1].end_ms) == (3100, 4400)
    assert (segs[2].start_ms, segs[2].end_ms) == (5600, 6900)
    assert segs[1].confidence == pytest.approx(0.7) and segs[2].confidence == pytest.approx(1.0)
    assert [w.text for w in segs[2].words] == [" では", "次の", "議題です"]
    assert segs[3].words == [] and segs[3].confidence == 0.7


def test_rerun_is_idempotent_keeps_asr_and_names(transcribed, make_ctx, repo, paths):
    s = transcribed()
    asr_path = paths.work_dir(s.id) / "asr.json"
    before = asr_path.read_bytes()
    os.utime(asr_path, (1_000_000, 1_000_000))
    diarize.run(make_ctx(s.id))
    assign.run(make_ctx(s.id))
    first = [(x.seq, x.start_ms, x.end_ms, x.text, x.speaker) for x in repo.list_segments(s.id)]
    repo.rename_speaker(s.id, A, "田中")
    totals = {x.label: x.total_ms for x in repo.list_speakers(s.id)}

    diarize.run(make_ctx(s.id))
    assign.run(make_ctx(s.id))
    assign.run(make_ctx(s.id))
    assert [(x.seq, x.start_ms, x.end_ms, x.text, x.speaker) for x in repo.list_segments(s.id)] == first
    sp = {x.label: x for x in repo.list_speakers(s.id)}
    assert sp[A].display_name == "田中" and sp[B].display_name is None
    assert {k: v.total_ms for k, v in sp.items()} == totals
    assert asr_path.read_bytes() == before
    assert asr_path.stat().st_mtime == 1_000_000


def test_assign_without_diarization(transcribed, make_ctx, repo, paths):
    s = transcribed(diarization_enabled=False)
    # a stale diarization.json must be ignored when diarization is OFF
    (paths.work_dir(s.id) / "diarization.json").write_text(
        json.dumps({"pipeline": "fake", "num_speakers": 1, "turns": [{"start_ms": 0, "end_ms": 10000, "speaker": A}]})
    )
    repo.upsert_speakers(s.id, [])
    assign.run(make_ctx(s.id))
    segs = repo.list_segments(s.id)
    assert [x.text for x in segs] == ["こんにちは今日は", "はいそうですね では次の議題です", "了解です"]
    assert all(x.speaker is None for x in segs)
    assert [x.seq for x in segs] == [0, 1, 2]
    assert repo.list_speakers(s.id) == []


def test_assign_with_diarization_on_but_no_json(transcribed, make_ctx, repo):
    s = transcribed()
    assign.run(make_ctx(s.id))
    assert all(x.speaker is None for x in repo.list_segments(s.id))


def test_turning_diarization_off_clears_speakers(transcribed, make_ctx, repo):
    s = transcribed()
    diarize.run(make_ctx(s.id))
    assign.run(make_ctx(s.id))
    assert repo.list_speakers(s.id)
    repo.update_session(s.id, diarization_enabled=False)
    assign.run(make_ctx(s.id))
    assert repo.list_speakers(s.id) == []
    assert all(x.speaker is None for x in repo.list_segments(s.id))


def test_assign_missing_asr(transcribed, make_ctx, paths):
    s = transcribed()
    (paths.work_dir(s.id) / "asr.json").unlink()
    with pytest.raises(FileNotFoundError, match="asr.json"):
        assign.run(make_ctx(s.id))


def test_diarize_missing_audio(transcribed, make_ctx, paths):
    s = transcribed()
    (paths.work_dir(s.id) / "audio16k.wav").unlink()
    with pytest.raises(FileNotFoundError, match="audio16k.wav"):
        diarize.run(make_ctx(s.id))
    assert not (paths.work_dir(s.id) / "diarization.json").exists()


def test_session_speaker_count_overrides_config(transcribed, make_ctx, repo, paths):
    s = transcribed()
    repo.update_session(s.id, num_speakers=1)
    diarize.run(make_ctx(s.id))
    doc = _turns(paths, s.id)
    assert doc["num_speakers"] == 1 and {t["speaker"] for t in doc["turns"]} == {A}
    assign.run(make_ctx(s.id))
    assert {x.speaker for x in repo.list_segments(s.id)} == {A}
    assert [x.label for x in repo.list_speakers(s.id)] == [A]  # SPEAKER_01 from before is gone


def _session(**kw) -> Session:
    base = dict(
        id="20261127-100000-abcd", title=None, started_at="", ended_at=None, duration_ms=None,
        input_type="import", input_device=None, template="general", status="imported",
        diarization_enabled=True, num_speakers=None, min_speakers=None, max_speakers=None,
    )  # fmt: skip
    base.update(kw)
    return Session(**base)


@pytest.mark.parametrize(
    ("session_kw", "cfg_kw", "expected"),
    [
        ({}, {}, SpeakerCounts(None, 1, 6)),
        ({}, {"num_speakers": 3}, SpeakerCounts(3)),
        ({"num_speakers": 2}, {"num_speakers": 3}, SpeakerCounts(2)),
        ({"min_speakers": 2, "max_speakers": 4}, {}, SpeakerCounts(None, 2, 4)),
        ({"max_speakers": 2}, {"min_speakers": 3}, SpeakerCounts(None, 2, 2)),
        ({"min_speakers": 8}, {}, SpeakerCounts(None, 8, 8)),
    ],
)
def test_resolve_speaker_counts(cfg, session_kw, cfg_kw, expected):
    dcfg = cfg.diarization.model_copy(update=cfg_kw)
    assert resolve_speaker_counts(_session(**session_kw), dcfg) == expected


def test_speaker_counts_kwargs():
    assert SpeakerCounts(2, 1, 6).kwargs() == {"num_speakers": 2}
    assert SpeakerCounts(None, 1, 6).kwargs() == {"min_speakers": 1, "max_speakers": 6}
    assert SpeakerCounts().kwargs() == {}


def test_ensure_pipeline_fake_is_noop(cfg):
    diarize.ensure_pipeline(cfg)
