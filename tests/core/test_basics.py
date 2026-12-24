"""ids, paths, models, audio, notify, secrets, registry, context, spawn."""

import os
import stat
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
import soundfile as sf

from voicevault import audio, ids, notify, secrets, system
from voicevault.jobs import spawn
from voicevault.log import setup_logging
from voicevault.models import InputType, Step, speaker_display
from voicevault.paths import Paths, atomic_write_json, atomic_write_text
from voicevault.pipeline import registry
from voicevault.pipeline.context import StepContext


def test_ids():
    sid = ids.new_session_id(datetime(2026, 11, 27, 9, 5, 7))
    assert sid.startswith("20261127-090507-") and ids.is_valid_id(sid)
    assert ids.id_datetime(sid) == datetime(2026, 11, 27, 9, 5, 7)
    assert ids.is_valid_id(ids.new_recording_id())
    assert not ids.is_valid_id("2026-11-27")
    with pytest.raises(ValueError):
        ids.id_datetime("bad")
    # aware datetimes are converted to local wall-clock time
    utc = datetime(2026, 11, 27, 0, 0, tzinfo=UTC)
    assert ids.id_datetime(ids.new_session_id(utc)) == utc.astimezone().replace(tzinfo=None)


def test_now_iso_has_offset():
    ts = ids.now_iso()
    dt = datetime.fromisoformat(ts)
    assert dt.tzinfo is not None and dt.microsecond == 0
    assert ids.parse_iso("2026-11-27T10:00:00").tzinfo is not None


def test_paths_layout(tmp_path):
    p = Paths(tmp_path / "vv")
    sid = "20261127-100000-abcd"
    assert p.session_dir(sid) == tmp_path / "vv/sessions/2026/11" / sid
    assert p.work_dir(sid).name == "work" and p.source_dir(sid).name == "source"
    assert p.db.name == "voicevault.db" and p.runner_lock == tmp_path / "vv/run/runner.lock"
    p.ensure()
    assert stat.S_IMODE(os.stat(p.data_dir).st_mode) == 0o700
    for d in (p.sessions, p.recordings, p.models, p.run, p.logs):
        assert d.is_dir()
    f = p.session_dir(sid) / "x.txt"
    assert p.rel(f) == f"sessions/2026/11/{sid}/x.txt"
    assert p.abs(p.rel(f)) == f


def test_paths_from_config(cfg, paths):
    assert paths.data_dir == cfg.data_dir


def test_atomic_writes(tmp_path):
    atomic_write_text(tmp_path / "a" / "t.txt", "こんにちは")
    assert (tmp_path / "a" / "t.txt").read_text() == "こんにちは"
    atomic_write_json(tmp_path / "j.json", {"k": "値"})
    assert '"値"' in (tmp_path / "j.json").read_text()
    assert [x.name for x in tmp_path.iterdir() if x.name.startswith(".")] == []


def test_speaker_display():
    assert speaker_display("SPEAKER_00", None, 0) == "話者1"
    assert speaker_display("SPEAKER_01", "", 1) == "話者2"
    assert speaker_display("SPEAKER_01", "田中", 1) == "田中"


def test_enums_are_str():
    assert InputType.import_ == "import" and InputType("import") is InputType.import_
    assert Step("diarize") is Step.diarize and str(Step.diarize) == "diarize"


def test_make_wav_kinds(tmp_path, make_wav, speechlike_regions):
    p = make_wav(tmp_path / "s.wav", 6.0, channels=2, kind="speechlike")
    data, sr = sf.read(str(p))
    assert sr == 48000 and data.shape == (6 * 48000, 2)
    assert np.array_equal(data[:, 0], data[:, 1])
    assert sf.info(str(p)).subtype == "PCM_24"
    mono = data[:, 0]
    for a, b in speechlike_regions(6.0):
        seg = mono[a * 48 : b * 48]
        assert np.sqrt(np.mean(seg**2)) > 0.01
    assert np.sqrt(np.mean(mono[: 400 * 48] ** 2)) < 0.001  # lead silence
    z = make_wav(tmp_path / "z.wav", 1.0, kind="silence", sr=16000)
    assert not sf.read(str(z))[0].any()


@pytest.mark.skipif(system.which("ffprobe") is None, reason="ffprobe not installed")
def test_probe_and_sha(tmp_path, make_wav):
    p = make_wav(tmp_path / "t.wav", 2.5, channels=2)
    info = audio.probe(p)
    assert info.duration_ms == 2500 and info.sample_rate == 48000 and info.channels == 2
    assert info.codec == "pcm_s24le" and info.sample_format == "s24le" and not info.is_float
    assert len(audio.sha256_file(p)) == 64
    with pytest.raises(audio.AudioProbeError):
        bad = tmp_path / "bad.wav"
        bad.write_bytes(b"not audio")
        audio.probe(bad)


def test_tool_not_found(monkeypatch):
    monkeypatch.setattr(audio, "which", lambda name: None)
    with pytest.raises(audio.ToolNotFoundError, match="brew install ffmpeg"):
        audio.ffmpeg_bin()


def test_notify_command_is_injection_safe():
    cmd = notify.build_command('a "b" \\', 'line1\nline2 "x"', subtitle="サブ")
    assert cmd[-3:] == ['a "b" \\', 'line1\nline2 "x"', "サブ"]
    assert all('"b"' not in part for part in cmd if part.startswith("display"))


def test_notify_failure_is_not_raised(monkeypatch):
    monkeypatch.setattr(notify, "is_macos", lambda: True)
    monkeypatch.setattr(notify, "build_command", lambda *a, **k: ["/nonexistent/osascript"])
    assert notify.notify("t", "m") is False


def test_secrets_env_first(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_x")
    assert secrets.get_secret("hf_token") == "hf_x"
    monkeypatch.setenv("SOME_KEY", "v")
    assert secrets.get_secret("some_key") == "v"


def test_system_functions_do_not_raise():
    assert isinstance(system.on_ac_power(), bool)
    idle = system.idle_seconds()
    assert idle is None or idle >= 0
    assert system.mic_permission_status() in {"authorized", "denied", "restricted", "not_determined", "unknown"}
    with system.prevent_sleep():
        pass


def test_registry():
    assert set(registry.STEP_IMPLS) == set(Step)
    fn = registry.get_step("preprocess")
    assert callable(fn) and fn.__module__ == "voicevault.pipeline.preprocess"
    with pytest.raises(ValueError):
        registry.resolve("nocolon")
    with pytest.raises(ImportError):
        registry.resolve("voicevault.models:nothing_here")


def test_step_context(repo, paths, cfg, make_session):
    s = make_session(repo, paths, seconds=1.0)
    seen = []
    ctx = StepContext(s, repo, paths, cfg, setup_logging(paths, "test"), seen.append)
    assert ctx.work_dir().is_dir() and ctx.work_dir() == ctx.session_dir() / "work"
    assert len(ctx.source_files()) == 1
    assert ctx.abs_path(ctx.source_files()[0].path).exists()
    ctx.progress(0.5)
    assert seen == [0.5]
    ctx.log.info("hello")
    assert (paths.logs / "test.log").read_text().count("hello") == 1


def test_spawn_disabled_by_cfg_fixture(cfg, monkeypatch):
    called = []
    monkeypatch.setattr(spawn.subprocess, "Popen", lambda *a, **k: called.append(a))
    spawn.spawn_background_runner()
    assert called == []


def test_spawn_command(monkeypatch, tmp_path):
    monkeypatch.delenv("VOICEVAULT_NO_SPAWN", raising=False)
    calls = []
    monkeypatch.setattr(spawn.subprocess, "Popen", lambda cmd, **kw: calls.append((cmd, kw)))
    spawn.spawn_background_runner(tmp_path / "c.yaml")
    ((cmd, kw),) = calls
    assert cmd[1:] == ["-m", "voicevault", "run-once", "--no-ingest"]
    assert kw["start_new_session"] is True and kw["env"]["VOICEVAULT_CONFIG"] == str(tmp_path / "c.yaml")
    monkeypatch.setenv("VOICEVAULT_NO_SPAWN", "1")
    spawn.spawn_background_runner()
    assert len(calls) == 1


def test_spawn_force(monkeypatch):
    monkeypatch.delenv("VOICEVAULT_NO_SPAWN", raising=False)
    calls = []
    monkeypatch.setattr(spawn.subprocess, "Popen", lambda cmd, **kw: calls.append(cmd))
    spawn.spawn_background_runner(force=True)
    spawn.spawn_background_runner(None, force=False)
    assert calls == [spawn.runner_command(True), spawn.runner_command()]
    assert calls[0][1:] == ["-m", "voicevault", "run-once", "--no-ingest", "--force"]
    assert "--force" not in calls[1]


def test_timestamps_monotonic_enough():
    a = ids.parse_iso(ids.now_iso())
    assert abs(a - datetime.now().astimezone()) < timedelta(seconds=2)
