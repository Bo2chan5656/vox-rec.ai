from __future__ import annotations

import json

import pytest
from typer.testing import CliRunner

from voicevault import doctor as doctor_mod
from voicevault import launchd
from voicevault import probe as probe_mod
from voicevault.cli import app
from voicevault.jobs import queue, runner, spawn
from voicevault.models import JobState, SessionStatus, Step

runner_cli = CliRunner()


def invoke(*args: str):
    return runner_cli.invoke(app, list(args))


def test_jobs_empty_and_table(cfg, repo, add_session):
    res = invoke("jobs")
    assert res.exit_code == 0 and "処理待ちのジョブはありません" in res.output

    s = add_session(title="t")
    res = invoke("jobs")
    assert res.exit_code == 0
    assert s.id in res.output and "preprocess" in res.output and "待機" in res.output

    res = invoke("jobs", s.id)
    assert res.exit_code == 0 and "export" in res.output and "セッション" in res.output

    assert invoke("jobs", "20990101-000000-abcd").exit_code == 1


def test_jobs_shows_error_and_progress(cfg, repo, add_session):
    s = add_session()
    first = queue.next_pending(repo)[1]
    queue.mark_running(repo, first.id)
    queue.set_progress(repo, first.id, 0.42)
    res = invoke("jobs", s.id)
    assert "実行中" in res.output and " 42%" in res.output
    queue.mark_failed(repo, first.id, "RuntimeError: ひどい失敗")
    res = invoke("jobs", s.id)
    assert "失敗" in res.output and "ひどい失敗" in res.output


def test_process_wait_runs_in_foreground(cfg, repo, steps, add_session, sysstate):
    s = add_session()
    sysstate["ac"] = False  # --wait ignores run conditions
    res = invoke("process", s.id, "--wait")
    assert res.exit_code == 0, res.output
    assert "完了" in res.output
    assert repo.get_session(s.id).status is SessionStatus.done
    assert steps.steps_of(s.id)[0] == "preprocess"


def test_process_from_step_resets_only_later_steps(cfg, repo, steps, add_session, sysstate):
    s = add_session()
    assert invoke("process", s.id, "--wait").exit_code == 0
    steps.calls.clear()
    res = invoke("process", s.id, "--from-step", "assign", "--wait")
    assert res.exit_code == 0, res.output
    assert steps.steps_of(s.id) == ["assign", "summarize", "export"]


def test_process_wait_failure_exit_code(cfg, repo, steps, add_session, sysstate):
    s = add_session()
    steps.raises["transcribe"] = RuntimeError("asr broke")
    res = invoke("process", s.id, "--wait")
    assert res.exit_code == 1 and "asr broke" in res.output


def test_process_without_wait_spawns_background_runner(cfg, repo, add_session, monkeypatch):
    s = add_session(enqueue=False)
    calls = []
    monkeypatch.setattr(spawn, "spawn_background_runner", lambda p=None: calls.append(p))
    res = invoke("process", s.id)
    assert res.exit_code == 0 and len(calls) == 1
    assert {j.step for j in repo.list_jobs(s.id)} == set(queue.STEP_ORDER)
    assert all(j.state in (JobState.pending, JobState.skipped) for j in repo.list_jobs(s.id))


def test_process_unknown_session(cfg):
    res = invoke("process", "20990101-000000-abcd", "--wait")
    assert res.exit_code == 1 and "見つかりません" in res.output


def test_run_once_cli(cfg, monkeypatch):
    seen = {}

    def fake(c, *, ingest=True, ignore_conditions=False):
        seen.update(ingest=ingest, force=ignore_conditions)
        return runner.RunReport(processed=["a"], failed=[], skipped_reason=None)

    monkeypatch.setattr(runner, "run_once", fake)
    res = invoke("run-once", "--no-ingest", "--force")
    assert res.exit_code == 0 and seen == {"ingest": False, "force": True}
    assert "1 件" in res.output
    invoke("run-once")
    assert seen == {"ingest": True, "force": False}


def test_run_once_cli_reports_skip_and_failure(cfg, monkeypatch):
    monkeypatch.setattr(runner, "run_once", lambda c, **k: runner.RunReport([], [], "already_running"))
    assert "別のランナー" in invoke("run-once").output
    monkeypatch.setattr(runner, "run_once", lambda c, **k: runner.RunReport([], ["sid1"], "電源に接続されていません"))
    res = invoke("run-once")
    assert res.exit_code == 1 and "sid1" in res.output and "--force" in res.output


def test_doctor_cli_pretty_and_exit_code(cfg, monkeypatch):
    checks = [
        doctor_mod.Check("ffmpeg", "ok", "/bin/ffmpeg"),
        doctor_mod.Check("FileVault", "warn", "無効です", "有効にしてください"),
        doctor_mod.Check("whisper", "fail", "なし", "入れてください"),
        doctor_mod.Check("メモリ", "info", "16 GB"),
    ]
    monkeypatch.setattr(doctor_mod, "run_checks", lambda c, online=False: checks)
    res = invoke("doctor")
    assert res.exit_code == 1
    assert "✓ ffmpeg" in res.output and "! FileVault" in res.output and "✗ whisper" in res.output
    assert "→ 有効にしてください" in res.output and "→ 入れてください" in res.output

    monkeypatch.setattr(doctor_mod, "run_checks", lambda c, online=False: checks[:1] + checks[3:])
    assert invoke("doctor").exit_code == 0


def test_doctor_cli_json_and_online_flag(cfg, monkeypatch):
    seen = {}

    def fake(c, online=False):
        seen["online"] = online
        return [doctor_mod.Check("a", "ok", "d"), doctor_mod.Check("b", "fail", "x", "h")]

    monkeypatch.setattr(doctor_mod, "run_checks", fake)
    res = invoke("doctor", "--json", "--online")
    assert res.exit_code == 1 and seen["online"] is True
    data = json.loads(res.output)
    assert data["ok"] is False
    assert data["checks"][1] == {"name": "b", "status": "fail", "detail": "x", "hint": "h"}


def test_device_probe_cli(cfg, monkeypatch, tmp_path):
    fake = {
        "volumes": [
            {
                "name": "TX",
                "fs": "msdos",
                "total_bytes": 10**9,
                "free_bytes": 5 * 10**8,
                "audio_file_count": 1,
                "tree": [{"path": "a.wav", "size": 10}],
                "audio_files": [
                    {
                        "path": "a.wav",
                        "ffprobe": {
                            "codec": "pcm_s24le",
                            "sample_rate": 48000,
                            "channels": 2,
                            "sample_format": "s24le",
                            "duration_ms": 1500,
                        },
                        "bext": None,
                    }
                ],
            }
        ],
        "audio_inputs": [
            {"index": 0, "name": "Wireless Mic Rx", "max_input_channels": 2, "default_samplerate": 48000.0}
        ],
        "usb_devices": [{"name": "Wireless Mic Rx", "usb_id": "2ca3:4011", "is_dji": True}],
        "bluetooth": [],
        "errors": [],
    }
    monkeypatch.setattr(probe_mod, "probe_devices", lambda c: fake)
    res = invoke("device", "probe")
    assert res.exit_code == 0 and "TX" in res.output and "Wireless Mic Rx" in res.output and "2ca3:4011" in res.output
    assert json.loads(invoke("device", "probe", "--json").output)["volumes"][0]["name"] == "TX"
    prof = invoke("device", "probe", "--profile")
    assert prof.exit_code == 0 and "id: dji-mic-mini-2s-tx" in prof.output and "^TX$" in prof.output


def test_install_and_uninstall_agent_cli(cfg, launchd_env):
    res = invoke("install-agent")
    assert res.exit_code == 0, res.output
    assert (launchd_env / f"{launchd.RUNONCE_LABEL}.plist").exists()
    assert "登録しました" in res.output and "OFF" in res.output and "voicevault doctor" in res.output
    assert any(c[0] == "bootstrap" for c in launchd.LAUNCHCTL_CALLS)

    res = invoke("uninstall-agent")
    assert res.exit_code == 0 and list(launchd_env.glob("*.plist")) == []


def test_install_agent_cli_with_auto_record(cfg, launchd_env):
    from voicevault.config import save_config

    cfg.input.auto_record.enabled = True
    save_config(cfg)
    res = invoke("install-agent")
    assert res.exit_code == 0 and (launchd_env / f"{launchd.WATCH_LABEL}.plist").exists()
    assert "マイク" in res.output


def test_install_agent_cli_reports_launchctl_error(cfg, launchd_env, monkeypatch):
    def fail(cfg, *, watch=None):
        raise launchd.LaunchctlError("bootstrap に失敗")

    monkeypatch.setattr(launchd, "install_agents", fail)
    res = invoke("install-agent")
    assert res.exit_code == 1 and "bootstrap に失敗" in res.output


@pytest.fixture
def model_fakes(monkeypatch):
    calls: list[str] = []
    import voicevault.pipeline.asr.models as asr_models
    import voicevault.speakers.diarize as diarize
    import voicevault.summarize.llm as llm

    monkeypatch.setattr(
        asr_models, "ensure_asr_model", lambda c, download=True: (calls.append(f"asr:{download}"), "/m/ggml.bin")[1]
    )
    monkeypatch.setattr(diarize, "ensure_pipeline", lambda c: calls.append("diarization"))
    monkeypatch.setattr(llm, "ensure_model", lambda c: calls.append("llm"))
    return calls


def test_models_pull_single_and_all(cfg, model_fakes):
    res = invoke("models", "pull", "asr")
    assert res.exit_code == 0 and model_fakes == ["asr:True"] and "/m/ggml.bin" in res.output
    model_fakes.clear()
    assert invoke("models", "pull", "diarization").exit_code == 0 and model_fakes == ["diarization"]
    model_fakes.clear()
    assert invoke("models", "pull").exit_code == 0
    assert model_fakes == ["asr:True", "diarization", "llm"]


def test_models_pull_failures_continue_and_exit_1(cfg, model_fakes, monkeypatch):
    import voicevault.speakers.diarize as diarize

    def nope(c):
        raise NotImplementedError

    monkeypatch.setattr(diarize, "ensure_pipeline", nope)
    res = invoke("models", "pull", "all")
    assert res.exit_code == 1 and "まだ実装されていません" in res.output
    assert "llm" in model_fakes  # kept going after the failure

    import voicevault.summarize.llm as llm

    monkeypatch.setattr(llm, "ensure_model", lambda c: (_ for _ in ()).throw(RuntimeError("ollama down")))
    res = invoke("models", "pull", "llm")
    assert res.exit_code == 1 and "ollama down" in res.output


def test_step_enum_options_are_accepted(cfg):
    assert Step("assign") is Step.assign  # sanity for --from-step values
