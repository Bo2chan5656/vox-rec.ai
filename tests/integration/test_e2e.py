"""End-to-end: import / live recording / cut -> runner -> DB, work files, summary, export (fake engines)."""

from __future__ import annotations

import json
import re

import numpy as np
import pytest
import soundfile as sf

from voicevault.export.markdown import render_session
from voicevault.ingest.cut import cut_session
from voicevault.ingest.upload import import_files
from voicevault.jobs import queue, runner
from voicevault.models import InputType, JobState, SessionStatus, Step
from voicevault.recorder.sessionize import finalize_recording
from voicevault.recorder.writer import RecordingWriter
from voicevault.timemap import TimeMap

WORK_FILES = ("audio16k.wav", "speech16k.wav", "timemap.json", "asr.json", "diarization.json")
TS = re.compile(r"\[(\d{2}):(\d{2}):(\d{2})\]")


def _states(repo, sid) -> dict[str, str]:
    return {j.step.value: j.state.value for j in repo.list_jobs(sid)}


def _assert_processed(repo, paths, sid, *, diarized: bool = True) -> None:
    session = repo.get_session(sid)
    assert session.status is SessionStatus.done, _states(repo, sid)
    states = _states(repo, sid)
    assert set(states.values()) <= {"done", "skipped"}
    assert states["diarize"] == ("done" if diarized else "skipped")
    work = paths.work_dir(sid)
    for name in WORK_FILES if diarized else WORK_FILES[:-1]:
        assert (work / name).is_file(), name
    assert sorted((work / "asr").glob("chunk_*.json"))
    info = sf.info(str(work / "audio16k.wav"))
    assert info.samplerate == 16000 and info.channels == 1
    assert abs(info.frames / 16 - session.duration_ms) <= 50  # the session's own time line
    segments = repo.list_segments(sid)
    assert segments and all(s.text for s in segments)
    assert all(s.end_ms <= session.duration_ms + 50 for s in segments)
    summary = repo.latest_summary(sid)
    assert summary is not None and summary.version >= 1 and summary.markdown.strip()


# --------------------------------------------------------------------------- (a) import -> done


def test_import_wav_and_m4a_process_to_done(cfg, repo, paths, speech_wav, speech_m4a, process_all):
    ids = import_files(cfg, repo, paths, [speech_wav, speech_m4a])
    assert len(ids) == 2
    for sid in ids:
        assert repo.get_session(sid).input_type is InputType.upload
        assert _states(repo, sid)["preprocess"] == "pending"

    report = process_all()
    assert sorted(report.processed) == sorted(ids) and report.failed == []

    for sid in ids:
        _assert_processed(repo, paths, sid)
        segments = repo.list_segments(sid)
        assert all(s.speaker is not None for s in segments)
        speakers = repo.list_speakers(sid)
        assert {s.label for s in speakers} == {s.speaker for s in segments}
        assert all(s.total_ms > 0 for s in speakers)
        assert [s.version for s in repo.list_summaries(sid)] == [1]
        assert repo.get_session(sid).title  # auto_title

        asr = json.loads((paths.work_dir(sid) / "asr.json").read_text())
        assert asr["engine"] == "fake" and asr["segments"]
        diar = json.loads((paths.work_dir(sid) / "diarization.json").read_text())
        assert diar["turns"] and {t["speaker"] for t in diar["turns"]} >= {s.speaker for s in segments}

        export = (paths.session_dir(sid) / "export.md").read_text(encoding="utf-8")
        assert export == render_session(repo, sid)
        assert "話者1" in export and "話者2" in export
        assert TS.search(export)
        assert "## 要約" in export and "## 文字起こし" in export

    # Running again finds nothing to do.
    again = process_all()
    assert again.processed == [] and again.failed == []


# --------------------------------------------------------------------------- (b) rename + re-diarize


def test_rediarize_keeps_asr_and_names_and_adds_summary_version(cfg, repo, paths, processed, process_all):
    sid = processed
    work = paths.work_dir(sid)
    chunks = sorted((work / "asr").glob("chunk_*.json"))
    before = {p: p.stat().st_mtime_ns for p in [*chunks, work / "asr.json", work / "speech16k.wav"]}

    repo.rename_speaker(sid, "SPEAKER_00", "田中")
    queue.enqueue_session(repo, sid, from_step=Step.diarize)
    states = _states(repo, sid)
    assert states["transcribe"] == "done" and states["diarize"] == "pending"

    report = process_all()
    assert report.processed == [sid]
    _assert_processed(repo, paths, sid)
    assert {p: p.stat().st_mtime_ns for p in before} == before  # transcription was not redone

    speakers = {s.label: s.display_name for s in repo.list_speakers(sid)}
    assert speakers["SPEAKER_00"] == "田中"
    assert [s.version for s in repo.list_summaries(sid)] == [1, 2]
    export = (paths.session_dir(sid) / "export.md").read_text(encoding="utf-8")
    assert "田中" in export and "summary_version: 2" in export


# --------------------------------------------------------------------------- (c) diarization disabled


def test_diarization_disabled_skips_diarize_and_leaves_speaker_null(cfg, repo, paths, speech_wav, process_all):
    cfg.diarization.enabled = False
    (sid,) = import_files(cfg, repo, paths, [speech_wav])
    assert repo.get_session(sid).diarization_enabled is False
    process_all()
    _assert_processed(repo, paths, sid, diarized=False)
    assert not (paths.work_dir(sid) / "diarization.json").exists()
    assert all(s.speaker is None for s in repo.list_segments(sid))
    assert repo.list_speakers(sid) == []
    export = (paths.session_dir(sid) / "export.md").read_text(encoding="utf-8")
    assert "話者1" not in export and TS.search(export)


# --------------------------------------------------------------------------- (d) live recording with a gap


def test_live_recording_with_gap_keeps_original_time_line(cfg, repo, paths, tmp_path, make_wav, process_all):
    sr = 48000
    first_s, gap_s, second_s = 8.0, 6.0, 8.0
    speech, _ = sf.read(str(make_wav(tmp_path / "speech.wav", first_s, sr=sr, kind="speechlike")), dtype="float32")
    stereo = np.repeat(speech[:, None], 2, axis=1)  # one TX on the receiver: identical channels

    rid = "20261127-100000-abcd"
    rec_dir = paths.recording_dir(rid)
    w = RecordingWriter(
        rec_dir,
        recording_id=rid,
        mode="manual",
        device="Wireless Mic Rx",
        trigger="digital_zero",
        started_at="2026-11-27T10:00:00+09:00",
        sample_rate=sr,
        device_channels=2,
        chunk_seconds=60,
    )
    w.write(stereo)
    w.suspend()
    w.resume(gap_s)
    w.write(stereo[: int(second_s * sr)])
    w.close("stopped", "stop")

    sid = finalize_recording(cfg, repo, paths, rec_dir)
    assert sid is not None and not rec_dir.exists()
    session = repo.get_session(sid)
    assert session.input_type is InputType.live_manual
    sources = repo.list_source_files(sid)
    assert [s.offset_ms for s in sources] == [0, round((first_s + gap_s) * 1000)]
    assert session.gaps == [{"start_ms": 8000, "end_ms": 14000}]
    assert session.duration_ms == round((first_s + gap_s + second_s) * 1000)

    process_all()
    _assert_processed(repo, paths, sid)

    # The gap is silence on the session time line and no transcript falls into it.
    audio, rate = sf.read(str(paths.work_dir(sid) / "audio16k.wav"), dtype="float32")
    gap = audio[int(8.2 * rate) : int(13.8 * rate)]
    assert np.max(np.abs(gap)) < 1e-3
    segments = repo.list_segments(sid)
    assert any(s.start_ms >= 14000 for s in segments), "speech after the gap must be placed after it"
    for s in segments:
        assert not (8000 + 300 < s.start_ms < 14000 - 300), s
    # TimeMap maps the condensed speech back onto that time line.
    tm = TimeMap.load(paths.work_dir(sid) / "timemap.json")
    assert any(sp.orig_start_ms >= 14000 for sp in tm.spans)
    assert all(not (8000 < sp.orig_start_ms < 14000) for sp in tm.spans)
    turns = json.loads((paths.work_dir(sid) / "diarization.json").read_text())["turns"]
    assert any(t["start_ms"] >= 14000 for t in turns)


def test_run_once_recovers_orphan_without_spawning_a_second_runner(cfg, repo, paths, tmp_path, make_wav, monkeypatch):
    """run-once: recover_orphans enqueues the crashed recording and this same run processes it."""
    spawned = []
    monkeypatch.setattr("voicevault.jobs.spawn.spawn_background_runner", lambda *a, **k: spawned.append(a))
    monkeypatch.setattr("voicevault.ingest.scan.import_from_mounted_devices", lambda c, r, p: None)
    sr = 48000
    speech, _ = sf.read(str(make_wav(tmp_path / "s.wav", 6.0, sr=sr, kind="speechlike")), dtype="float32")
    rid = "20261127-110000-beef"
    w = RecordingWriter(
        paths.recording_dir(rid),
        recording_id=rid,
        mode="auto",
        device="Wireless Mic Rx",
        trigger="digital_zero",
        started_at="2026-11-27T11:00:00+09:00",
        sample_rate=sr,
        device_channels=1,
        chunk_seconds=60,
        pid=999_999,  # a recorder process that is gone
    )
    cfg.input.auto_record.min_session_seconds = 1
    w.write(speech[:, None])
    w.close("recording", None)  # as left behind by a crash: never reached "stopped"

    report = runner.run_once(cfg, ignore_conditions=True)
    assert spawned == []
    (sid,) = report.processed
    assert repo.get_session(sid).input_type is InputType.live_auto
    assert repo.get_session(sid).meta["recovered"] is True
    _assert_processed(repo, paths, sid)


# --------------------------------------------------------------------------- (e) cut


def test_cut_of_processed_session_processes_to_done(cfg, repo, paths, processed, process_all):
    new_sid = cut_session(cfg, repo, paths, processed, 5_000, 15_000, title="切り出し")
    child = repo.get_session(new_sid)
    assert child.input_type is InputType.cut and child.parent_session_id == processed
    assert (child.cut_from_ms, child.cut_to_ms) == (5_000, 15_000)
    assert abs(child.duration_ms - 10_000) <= 20
    assert _states(repo, new_sid)["preprocess"] == "pending"

    report = process_all()
    assert report.processed == [new_sid]
    _assert_processed(repo, paths, new_sid)
    assert repo.get_session(new_sid).title == "切り出し"  # an explicit title is not replaced
    assert repo.get_session(processed).status is SessionStatus.done  # parent untouched


# --------------------------------------------------------------------------- (f) failure / retry


def test_failing_step_is_retried_on_later_runs_until_exhausted(cfg, repo, paths, speech_wav, monkeypatch):
    from voicevault.pipeline import registry

    real = registry.get_step

    def get_step(step):
        if step is Step.transcribe:

            def boom(ctx):
                raise RuntimeError("ASR がクラッシュしました")

            return boom
        return real(step)

    monkeypatch.setattr(registry, "get_step", get_step)
    (sid,) = import_files(cfg, repo, paths, [speech_wav])

    for attempt in (1, 2, 3):
        report = runner.run_pending(cfg, ignore_conditions=True)
        assert report.failed == [sid] and report.processed == []
        job = next(j for j in repo.list_jobs(sid) if j.step is Step.transcribe)
        assert job.state is JobState.failed and job.attempts == attempt
        assert "ASR がクラッシュしました" in job.error and job.error.startswith("RuntimeError")
        assert repo.get_session(sid).status is SessionStatus.failed
        assert _states(repo, sid)["preprocess"] == "done"  # earlier steps are not redone
        assert _states(repo, sid)["diarize"] == "pending"

    # Exhausted: the next run does not touch it any more.
    report = runner.run_pending(cfg, ignore_conditions=True)
    assert report.failed == [] and report.processed == []
    assert next(j for j in repo.list_jobs(sid) if j.step is Step.transcribe).attempts == queue.MAX_ATTEMPTS
    assert "ASR がクラッシュしました" in (paths.logs / "runner.log").read_text(encoding="utf-8")

    # A manual re-run (process ID) resets the attempts and, with the step fixed, finishes.
    monkeypatch.setattr(registry, "get_step", real)
    queue.enqueue_session(repo, sid, from_step=Step.transcribe)
    report = runner.run_pending(cfg, ignore_conditions=True)
    assert report.processed == [sid]
    _assert_processed(repo, paths, sid)


def test_one_failing_session_does_not_block_others(cfg, repo, paths, tmp_path, make_wav, monkeypatch):
    from voicevault.pipeline import registry

    a = make_wav(tmp_path / "a.wav", 6.0, kind="speechlike")
    b = make_wav(tmp_path / "b.wav", 7.0, kind="speechlike")
    sid_a, sid_b = import_files(cfg, repo, paths, [a, b])
    real = registry.get_step

    def get_step(step):
        fn = real(step)
        if step is Step.summarize:

            def maybe_fail(ctx):
                if ctx.session.id == sid_a:
                    raise ValueError("LLM が落ちました")
                fn(ctx)

            return maybe_fail
        return fn

    monkeypatch.setattr(registry, "get_step", get_step)
    report = runner.run_pending(cfg, ignore_conditions=True)
    assert report.failed == [sid_a] and report.processed == [sid_b]
    assert repo.get_session(sid_a).status is SessionStatus.failed
    assert repo.get_session(sid_b).status is SessionStatus.done


@pytest.mark.parametrize("cond", ["on_power", "on_idle"])
def test_run_condition_blocks_without_force(cfg, repo, paths, speech_wav, monkeypatch, cond):
    from voicevault import system

    monkeypatch.setattr(system, "on_ac_power", lambda: False)
    monkeypatch.setattr(system, "idle_seconds", lambda: 0.0)
    monkeypatch.setattr("voicevault.jobs.runner._safe_notify", lambda msg: None)
    cfg.run_condition = cond
    (sid,) = import_files(cfg, repo, paths, [speech_wav])
    report = runner.run_pending(cfg)
    assert report.skipped_reason and report.processed == []
    # design 13.6: the light step (preprocess) does not wait for the run condition; the heavy local
    # step (transcribe) does, and nothing after it is started
    states = _states(repo, sid)
    assert states["preprocess"] == "done"
    assert states["transcribe"] == "pending"
    assert states["summarize"] == "pending"
    assert repo.get_session(sid).status is not SessionStatus.done
    report = runner.run_pending(cfg, ignore_conditions=True)
    assert report.processed == [sid]
    _assert_processed(repo, paths, sid)
