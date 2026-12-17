from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

from voicevault import doctor, launchd, probe, system
from voicevault.doctor import Check, run_checks


@pytest.fixture
def env(monkeypatch, cfg, paths):
    """A fully fake machine: tools present, mic allowed, Ollama up with the configured model."""
    cfg.asr.engine = "whisper_cpp"
    cfg.diarization.pipeline = "pyannote/speaker-diarization-community-1"
    cfg.llm.provider = "ollama"
    cfg.llm.model = "qwen3:8b"
    state = SimpleNamespace(tools={"ffmpeg", "ffprobe", "whisper-cli"}, modules={"pyannote.audio"}, ollama=["qwen3:8b"])
    monkeypatch.setattr(system, "which", lambda n: f"/fake/bin/{n}" if n in state.tools else None)
    monkeypatch.setattr(doctor, "_has_module", lambda n: n in state.modules)
    monkeypatch.setattr(system, "mic_permission_status", lambda: "authorized")
    outputs = {"fdesetup": "FileVault is On.\n", "sysctl": str(16 * 1024**3) + "\n"}
    monkeypatch.setattr(doctor, "_run", lambda cmd, timeout=10: outputs.get(cmd[0]))
    monkeypatch.setattr(probe, "audio_inputs", lambda: [{"name": "Wireless Mic Rx"}, {"name": "MacBook Air Mic"}])
    monkeypatch.setattr(probe, "bluetooth_devices", lambda: [])
    monkeypatch.setattr(
        launchd,
        "agent_status",
        lambda: {
            launchd.RUNONCE_LABEL: {"installed": True, "loaded": True, "pid": 1},
            launchd.WATCH_LABEL: {"installed": False, "loaded": False},
        },
    )
    import voicevault.pipeline.asr.models as asr_models

    monkeypatch.setattr(asr_models, "resolve_whisper_cpp_model", lambda c: paths.models / "ggml.bin")

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"models": [{"name": m} for m in state.ollama]}

    import httpx

    monkeypatch.setattr(httpx, "get", lambda url, timeout=None: Resp())
    monkeypatch.setenv("HF_TOKEN", "hf_abcdefghijklmnop1234")
    state.outputs = outputs
    return state


def by_name(checks: list[Check]) -> dict[str, Check]:
    return {c.name: c for c in checks}


def test_healthy_environment_has_no_failures(cfg, env):
    checks = run_checks(cfg)
    assert not doctor.has_failures(checks)
    assert not [c for c in checks if c.status == "warn"], [c for c in checks if c.status == "warn"]
    assert all(isinstance(c, Check) and c.status in {"ok", "warn", "fail", "info"} for c in checks)
    names = by_name(checks)
    assert names["入力デバイス: DJI レシーバー"].status == "ok"
    assert names["LLM: モデル"].status == "ok"


def test_hf_token_is_masked(cfg, env):
    checks = run_checks(cfg)
    token = by_name(checks)["話者分離: Hugging Face トークン"]
    assert token.status == "ok" and "1234" in token.detail
    assert "hf_abcdefghijklmnop1234" not in " ".join(c.detail + (c.hint or "") for c in checks)


def test_mask_secret():
    assert doctor.mask_secret("hf_abcdefghijklmnop1234") == "hf_…1234"
    assert doctor.mask_secret("abc") == "***"
    assert "abcdefgh" not in doctor.mask_secret("abcdefghijklmnopq")


def test_missing_tools_fail(cfg, env):
    env.tools = set()
    names = by_name(run_checks(cfg))
    assert names["ffmpeg"].status == "fail" and "brew install ffmpeg" in names["ffmpeg"].hint
    assert names["ASR: whisper-cli"].status == "fail"  # engine explicitly whisper_cpp
    assert names["ASR: 使えるエンジン"].status == "fail"


def test_asr_auto_with_faster_whisper_is_usable(cfg, env):
    cfg.asr.engine = "auto"
    env.tools = {"ffmpeg", "ffprobe"}
    env.modules = {"faster_whisper"}
    names = by_name(run_checks(cfg))
    assert names["ASR: whisper-cli"].status == "warn"
    assert names["ASR: 使えるエンジン"].status == "ok"


def test_asr_model_stub_not_implemented_is_guarded(cfg, env, monkeypatch):
    import voicevault.pipeline.asr.models as asr_models

    def nope(c):
        raise NotImplementedError

    monkeypatch.setattr(asr_models, "resolve_whisper_cpp_model", nope)
    cfg.asr.engine = "auto"
    names = by_name(run_checks(cfg))
    assert names["ASR: モデルファイル"].status == "warn" and "実装" in names["ASR: モデルファイル"].detail


def test_one_broken_check_becomes_warn_not_crash(cfg, env, monkeypatch):
    def broken(c):
        raise RuntimeError("fdesetup exploded")

    monkeypatch.setattr(doctor, "check_filevault", broken)
    checks = run_checks(cfg)
    fv = by_name(checks)["FileVault"]
    assert fv.status == "warn" and "RuntimeError" in fv.detail
    assert len(checks) > 10  # the others still ran


def test_filevault_off_warns(cfg, env):
    env.outputs["fdesetup"] = "FileVault is Off.\n"
    assert by_name(run_checks(cfg))["FileVault"].status == "warn"


def test_mic_permission_denied_fails_and_mentions_launchd(cfg, env, monkeypatch):
    monkeypatch.setattr(system, "mic_permission_status", lambda: "denied")
    mic = by_name(run_checks(cfg))["マイクの使用許可"]
    assert mic.status == "fail"
    monkeypatch.setattr(system, "mic_permission_status", lambda: "authorized")
    assert "launchd" in by_name(run_checks(cfg))["マイクの使用許可"].detail


def test_data_dir_mode_and_space(cfg, env, paths):
    os.chmod(paths.data_dir, 0o755)
    names = by_name(run_checks(cfg))
    assert names["データフォルダ"].status == "warn" and "chmod 700" in names["データフォルダ"].hint
    os.chmod(paths.data_dir, 0o700)
    assert by_name(run_checks(cfg))["データフォルダ"].status == "ok"


def test_missing_data_dir_is_info_and_not_created(cfg, env, tmp_path):
    cfg.data_dir = tmp_path / "nonexistent"
    assert by_name(run_checks(cfg))["データフォルダ"].status == "info"
    assert not cfg.data_dir.exists()


def test_low_disk_space(cfg, env, monkeypatch):
    monkeypatch.setattr(
        doctor.shutil, "disk_usage", lambda p: SimpleNamespace(total=100 * 1024**3, free=1 * 1024**3, used=0)
    )
    assert by_name(run_checks(cfg))["空き容量"].status == "fail"
    monkeypatch.setattr(
        doctor.shutil, "disk_usage", lambda p: SimpleNamespace(total=100 * 1024**3, free=10 * 1024**3, used=0)
    )
    assert by_name(run_checks(cfg))["空き容量"].status == "warn"


def test_ram_recommendation(cfg, env):
    ram = by_name(run_checks(cfg))["メモリ"]
    assert "16 GB" in ram.detail and "7〜9B" in ram.detail and "q5_0" in ram.detail
    assert "14B" in doctor.ram_recommendation(32 * 1024**3)


def test_ollama_down_and_model_missing(cfg, env, monkeypatch):
    import httpx

    env.ollama = ["llama3:8b"]
    names = by_name(run_checks(cfg))
    assert names["LLM: モデル"].status == "warn" and "ollama pull qwen3:8b" in names["LLM: モデル"].hint

    def refuse(url, timeout=None):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "get", refuse)
    assert by_name(run_checks(cfg))["LLM: Ollama"].status == "warn"


def test_remote_llm_is_warned_and_not_contacted(cfg, env, monkeypatch):
    import httpx

    cfg.llm.base_url = "https://api.example.com/v1"
    monkeypatch.setattr(httpx, "get", lambda *a, **k: pytest.fail("must not contact a remote LLM"))
    names = by_name(run_checks(cfg))
    assert names["LLM"].status == "warn"
    assert "api.example.com" in names["通信先"].detail


def test_network_destinations_listed(cfg, env):
    net = by_name(run_checks(cfg))["通信先"]
    assert "huggingface.co" in net.detail and "127.0.0.1:11434" in net.detail and "テレメトリー" in net.detail


def test_launchd_checks(cfg, env, monkeypatch):
    names = by_name(run_checks(cfg))
    assert names["launchd: run-once"].status == "ok"
    assert names["launchd: watch"].status == "info"
    cfg.input.auto_record.enabled = True
    assert by_name(run_checks(cfg))["launchd: watch"].status == "warn"
    monkeypatch.setattr(launchd, "agent_status", lambda: {launchd.RUNONCE_LABEL: {"installed": False, "loaded": False}})
    assert by_name(run_checks(cfg))["launchd: run-once"].status == "warn"


def test_immediate_run_condition_warns(cfg, env):
    cfg.run_condition = "immediate"
    assert by_name(run_checks(cfg))["実行条件"].status == "warn"


def test_loop_recording_reminder(cfg, env):
    names = by_name(run_checks(cfg))
    assert names["TX のループ録音"].status == "info"
    assert not [n for n in names if n.startswith("Colab")]


def test_diarization_without_pyannote_or_token(cfg, env, monkeypatch):
    env.modules = set()
    monkeypatch.delenv("HF_TOKEN")
    monkeypatch.setattr("voicevault.secrets.get_secret", lambda name: None)
    names = by_name(run_checks(cfg))
    assert names["話者分離: pyannote.audio"].status == "warn"
    assert names["話者分離: Hugging Face トークン"].status == "warn"
    assert names["話者分離: モデルの利用条件"].status == "info"  # not checked offline


def test_gated_access_only_online(cfg, env, monkeypatch):
    import huggingface_hub

    calls: list[str] = []
    monkeypatch.setattr(huggingface_hub, "auth_check", lambda repo, token=None: calls.append(repo))
    run_checks(cfg)
    assert calls == []
    names = by_name(run_checks(cfg, online=True))
    assert calls == [cfg.diarization.pipeline]
    assert names["話者分離: モデルの利用条件"].status == "ok"

    def offline(repo, token=None):
        raise ConnectionError("no network")

    monkeypatch.setattr(huggingface_hub, "auth_check", offline)
    assert by_name(run_checks(cfg, online=True))["話者分離: モデルの利用条件"].status == "warn"


def test_fake_engines_are_info(cfg, env):
    cfg.asr.engine = "fake"
    cfg.diarization.pipeline = "fake"
    cfg.llm.provider = "fake"
    names = by_name(run_checks(cfg))
    assert names["ASR"].status == "info" and names["話者分離"].status == "info" and names["LLM"].status == "info"


def test_vad_backend_check(cfg, env, monkeypatch):
    from voicevault.pipeline import vad

    monkeypatch.setattr(vad, "_onnxruntime_available", lambda: False)
    assert by_name(run_checks(cfg))["VAD"].status == "info"
    cfg.preprocess.vad.backend = "energy"
    assert by_name(run_checks(cfg))["VAD"].status == "ok"
    cfg.preprocess.vad.backend = "silero"
    check = by_name(run_checks(cfg))["VAD"]
    assert check.status == "fail" and "onnxruntime" in check.detail


# --- Colab ---------------------------------------------------------------------------------------


class FakeCli:
    def __init__(self, *, binary="/fake/colab", usage=None, error=None):
        self._binary, self._usage, self._error = binary, usage or {"balance": 50.0, "rate": 1.2, "active": 0}, error

    def binary(self):
        return self._binary

    def usage(self):
        if self._error:
            raise self._error
        return self._usage


@pytest.fixture
def fake_cli(monkeypatch):
    state = SimpleNamespace(cli=FakeCli())
    monkeypatch.setattr(doctor, "ColabCLI", lambda cfg, paths: state.cli)
    return state


def colab_checks(cfg):
    return {n: c for n, c in by_name(run_checks(cfg)).items() if n.startswith("Colab")}


def test_colab_skipped_when_disabled_and_local(cfg, env, fake_cli):
    assert colab_checks(cfg) == {}


def test_colab_healthy(cfg, env, fake_cli):
    cfg.colab.enabled = True
    cfg.processing.preset = "colab"
    checks = colab_checks(cfg)
    assert [c.status for c in checks.values()] == ["ok", "ok", "ok", "ok"]  # CLI, login, balance, HF token
    cfg.diarization.pipeline = "fake"
    assert "Colab: Hugging Face トークン" not in colab_checks(cfg)


def test_colab_cli_missing_fails_with_hint(cfg, env, fake_cli):
    cfg.colab.enabled = True
    fake_cli.cli = FakeCli(binary=None)
    c = colab_checks(cfg)["Colab: CLI"]
    assert c.status == "fail" and "google-colab-cli" in c.hint


def test_colab_login_required(cfg, env, fake_cli):
    from voicevault.colab.errors import ColabAuthRequired

    cfg.colab.enabled = True
    fake_cli.cli = FakeCli(error=ColabAuthRequired())
    c = colab_checks(cfg)["Colab: ログイン"]
    assert c.status == "fail" and "colab usage" in c.hint


def test_colab_low_balance_warns(cfg, env, fake_cli):
    cfg.colab.enabled = True
    fake_cli.cli = FakeCli(usage={"balance": 3.0, "rate": None, "active": 0})
    assert colab_checks(cfg)["Colab: 残高"].status == "warn"


def test_colab_hf_token_needed_for_colab_diarize(cfg, env, fake_cli, monkeypatch):
    cfg.colab.enabled = True
    cfg.processing.preset = "colab"
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr("voicevault.secrets.get_secret", lambda name: None)
    assert colab_checks(cfg)["Colab: Hugging Face トークン"].status == "fail"
    monkeypatch.setenv("HF_TOKEN", "hf_abcdefghijkl")
    monkeypatch.setattr("voicevault.secrets.get_secret", lambda name: "hf_abcdefghijkl")
    assert colab_checks(cfg)["Colab: Hugging Face トークン"].status == "ok"
    cfg.processing.preset = "colab-text"  # diarize stays local: no token needed for Colab
    assert "Colab: Hugging Face トークン" not in colab_checks(cfg)
