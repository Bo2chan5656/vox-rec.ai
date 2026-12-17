from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from voicevault.pipeline.asr import whisper_cpp
from voicevault.pipeline.asr.whisper_cpp import WhisperCppEngine, build_command, parse_output

FIXTURE = Path(__file__).parent / "data" / "whisper_cli_ojf.json"


def test_parse_fixture():
    segs = parse_output(FIXTURE.read_bytes())
    assert [s.text for s in segs] == ["今日は会議です。", "はい"]
    s0 = segs[0]
    assert (s0.start_ms, s0.end_ms) == (0, 2500)
    assert [w.text for w in s0.words] == ["今日は", "会議", "です。"]  # [_BEG_] / [_TT_125] dropped
    assert [(w.start_ms, w.end_ms) for w in s0.words] == [(120, 800), (800, 1600), (1600, 2400)]
    assert s0.confidence == pytest.approx((0.9 + 0.8 + 0.7) / 3)
    s1 = segs[1]
    # no token offsets -> DTW times (10 ms units); <|ja|> and [_EOT_] dropped
    assert [(w.text, w.start_ms, w.end_ms, w.p) for w in s1.words] == [("はい", 3100, 3600, pytest.approx(0.6))]
    assert s1.confidence == pytest.approx(0.6)


def test_parse_split_utf8_control_chars_and_missing_times():
    # Older builds: one character split over two tokens (invalid UTF-8 per token), raw newline in text.
    ka = "会".encode()
    data = (
        b'{"transcription": [{"offsets": {"from": 1000, "to": 2000}, "text": "\xe4\xbc\x9a\xe8\xad\xb0\n", "tokens": ['
        b'{"text": "' + ka[:2] + b'", "id": 1, "p": 0.8},'
        b'{"text": "' + ka[2:] + b'", "id": 2, "p": 0.6},'
        b'{"text": "\xe8\xad\xb0", "id": 3, "p": 0.4}'
        b']}, {"offsets": {"from": 2000, "to": 2100}, "text": " ", "tokens": []}]}'
    )
    segs = parse_output(data)
    assert len(segs) == 1  # whitespace-only segment dropped
    s = segs[0]
    assert s.text == "会議"
    assert [w.text for w in s.words] == ["会", "議"]
    assert s.words[0].p == pytest.approx(0.7)
    # evenly spread inside the segment when tokens carry no times
    assert [(w.start_ms, w.end_ms) for w in s.words] == [(1000, 1500), (1500, 2000)]


def test_build_command():
    cmd = build_command(
        binary="/opt/homebrew/bin/whisper-cli",
        model_path=Path("/m/ggml.bin"),
        wav_path=Path("/w/a.wav"),
        out_base=Path("/t/out"),
        language="ja",
        initial_prompt=None,
        threads=None,
        extra_args=["-bs", "5"],
    )
    assert cmd == [
        "/opt/homebrew/bin/whisper-cli",
        "-m",
        "/m/ggml.bin",
        "-f",
        "/w/a.wav",
        "-l",
        "ja",
        "-ojf",
        "-of",
        "/t/out",
        "-np",
        "-mc",
        "0",
        "-bs",
        "5",
    ]
    cmd = build_command(
        binary="whisper-cli",
        model_path=Path("m.bin"),
        wav_path=Path("a.wav"),
        out_base=Path("o"),
        language="ja",
        initial_prompt="議事録、VoiceVault",
        threads=6,
    )
    assert cmd[cmd.index("-t") + 1] == "6"
    assert cmd[cmd.index("--prompt") + 1] == "議事録、VoiceVault"
    assert "-mc" not in cmd


def _fake_run(returncode=0, stderr=b"", write=True, seen=None):
    def run(cmd, **kwargs):
        if seen is not None:
            seen.append((cmd, kwargs))
        out_base = Path(cmd[cmd.index("-of") + 1])
        if write:
            out_base.with_suffix(".json").write_bytes(FIXTURE.read_bytes())
        return subprocess.CompletedProcess(cmd, returncode, stdout=None, stderr=stderr)

    return run


def test_engine_runs_subprocess(tmp_path, make_wav, monkeypatch):
    wav = make_wav(tmp_path / "a.wav", 2.0, sr=16000, subtype="PCM_16")
    seen: list = []
    monkeypatch.setattr(whisper_cpp.subprocess, "run", _fake_run(seen=seen))
    eng = WhisperCppEngine(binary="whisper-cli", model_path=tmp_path / "ggml-kotoba-whisper-v2.0-q5_0.bin", threads=4)
    assert eng.name == "whisper_cpp" and eng.model_name == "ggml-kotoba-whisper-v2.0-q5_0.bin"
    segs = eng.transcribe(wav, language="ja", initial_prompt=None)
    assert [s.text for s in segs] == ["今日は会議です。", "はい"]
    cmd, kwargs = seen[0]
    assert cmd[cmd.index("-f") + 1] == str(wav)
    assert kwargs["timeout"] == pytest.approx(whisper_cpp.timeout_for(2.0))
    assert kwargs["check"] is False


def test_engine_failure_reports_stderr_tail(tmp_path, make_wav, monkeypatch):
    wav = make_wav(tmp_path / "a.wav", 1.0, sr=16000, subtype="PCM_16")
    err = b"\n".join(f"line {i}".encode() for i in range(50)) + b"\nerror: failed to load model"
    monkeypatch.setattr(whisper_cpp.subprocess, "run", _fake_run(returncode=3, stderr=err, write=False))
    eng = WhisperCppEngine(binary="whisper-cli", model_path=tmp_path / "m.bin")
    with pytest.raises(RuntimeError) as ei:
        eng.transcribe(wav, language="ja", initial_prompt=None)
    msg = str(ei.value)
    assert "終了コード 3" in msg and "failed to load model" in msg and "line 5\n" not in msg


def test_engine_timeout(tmp_path, make_wav, monkeypatch):
    wav = make_wav(tmp_path / "a.wav", 1.0, sr=16000, subtype="PCM_16")

    def run(cmd, **kwargs):
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"], stderr=b"stuck")

    monkeypatch.setattr(whisper_cpp.subprocess, "run", run)
    with pytest.raises(RuntimeError, match="タイムアウト"):
        WhisperCppEngine(binary="w", model_path=tmp_path / "m.bin").transcribe(wav, language="ja", initial_prompt=None)


def test_timeout_scales_with_duration():
    assert whisper_cpp.timeout_for(3600) > whisper_cpp.timeout_for(60) > whisper_cpp.timeout_for(0)
