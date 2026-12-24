"""colab.steps: transcribe / diarize / summarize on a (local stand-in) Colab VM with the fake worker."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pytest

import voicevault.secrets as vv_secrets
from voicevault.colab import steps
from voicevault.colab.errors import ColabError, ColabUnavailable, RemoteError
from voicevault.export import markdown as export_md
from voicevault.speakers import assign
from voicevault.speakers.pyannote_backend import MSG_NO_TOKEN
from voicevault.summarize.summarize import EMPTY_SUMMARY
from voicevault.system import which

pytestmark = pytest.mark.skipif(which("ffmpeg") is None, reason="ffmpeg not installed")

REAL_PIPELINE = "pyannote/speaker-diarization-community-1"
TOKEN = "hf_TESTTOKEN_do_not_log_123"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def assert_progress(values: list[float]) -> None:
    assert values and values[-1] == 1.0
    assert all(0.0 <= v <= 1.0 for v in values)
    assert values == sorted(values)


# --- transcribe -----------------------------------------------------------------------------------


def test_transcribe_writes_asr_json_on_the_session_timeline(preprocessed_session, colab_ctx, colab_vm, repo, cfg):
    cfg.colab.part_minutes = 0.1  # 6 s parts -> several parts with offsets
    s = preprocessed_session(20.0)
    ctx = colab_ctx(s, colab_vm)
    steps.transcribe(ctx)

    asr = read_json(ctx.work_dir() / "asr.json")
    assert (asr["engine"], asr["model"], asr["language"]) == ("faster-whisper@colab", "large-v3", "ja")
    ((func, args),) = colab_vm.calls
    assert func == "asr_transcribe" and args["fake"] is True and args["out"] == f"{s.id}/asr.json"
    assert {k: args[k] for k in ("model", "compute_type", "beam_size", "vad_filter", "language")} == {
        "model": "large-v3",
        "compute_type": "float16",
        "beam_size": 5,
        "vad_filter": True,
        "language": "ja",
    }
    offsets = [p["offset_ms"] for p in args["parts"]]
    assert len(offsets) >= 3
    segs = asr["segments"]
    assert [x["start_ms"] for x in segs] == offsets  # one fake segment per part, at the part's offset
    assert segs[-1]["end_ms"] == 20_000
    for seg in segs:
        assert seg["words"] and all(
            seg["start_ms"] <= w["start_ms"] <= w["end_ms"] <= seg["end_ms"] for w in seg["words"]
        )
        assert set(seg["words"][0]) == {"start_ms", "end_ms", "text", "p"}
    assert_progress(ctx.progress_values)
    audit = repo.list_audit(session_id=s.id)
    assert {r["kind"] for r in audit} == {"audio"} and len(audit) == len(offsets)
    # nothing of the transcript in the exec output (= the Colab CLI history)
    assert "テスト発話" not in colab_vm.stdout_text() and colab_vm.non_protocol_lines() == []


@pytest.mark.parametrize("enabled", [True, False])
def test_transcribe_applies_the_hallucination_filter(preprocessed_session, colab_ctx, colab_vm, cfg, enabled):
    cfg.asr.hallucination_filter = enabled
    s = preprocessed_session(10.0)

    def inject(vm, args, result):
        out = vm.remote(args["out"])
        segs = read_json(out)
        segs.append(
            {"start_ms": 9000, "end_ms": 9900, "text": "ご視聴ありがとうございました", "confidence": 0.9, "words": []}
        )
        out.write_text(json.dumps(segs, ensure_ascii=False), encoding="utf-8")

    colab_vm.after_call["asr_transcribe"] = inject
    ctx = colab_ctx(s, colab_vm)
    steps.transcribe(ctx)
    texts = [x["text"] for x in read_json(ctx.work_dir() / "asr.json")["segments"]]
    assert ("ご視聴ありがとうございました" in texts) is (not enabled)
    assert any(t.startswith("Colab テスト発話です") for t in texts)


def test_transcribe_without_speech_does_not_touch_the_vm(preprocessed_session, colab_ctx):
    s = preprocessed_session(8.0, kind="silence")
    ctx = colab_ctx(s, None)  # ctx.colab() would raise ColabUnavailable
    steps.transcribe(ctx)
    asr = read_json(ctx.work_dir() / "asr.json")
    assert asr["segments"] == [] and asr["engine"] == "faster-whisper@colab"
    assert ctx.colab_opened == [] and ctx.progress_values[-1] == 1.0


def test_unavailable_colab_propagates(preprocessed_session, colab_ctx):
    s = preprocessed_session(8.0)
    with pytest.raises(ColabUnavailable):
        steps.transcribe(colab_ctx(s, None))


def test_transcribe_needs_preprocess(colab_ctx, colab_vm, repo, paths, make_session):
    s = make_session(repo, paths, seconds=5.0)
    with pytest.raises(RuntimeError, match="preprocess"):
        steps.transcribe(colab_ctx(s, colab_vm))
    assert colab_vm.calls == []


def test_remote_failure_is_a_remote_error(preprocessed_session, colab_ctx, colab_vm):
    s = preprocessed_session(8.0)
    colab_vm.after_call["asr_transcribe"] = lambda vm, args, result: vm.remote(args["out"]).unlink()
    with pytest.raises(ColabError):
        steps.transcribe(colab_ctx(s, colab_vm))
    colab_vm.after_call.clear()
    colab_vm.fail_calls["asr_transcribe"] = RemoteError("Colab の VM 上でエラーが起きました（asr_transcribe）: x")
    with pytest.raises(RemoteError):
        steps.transcribe(colab_ctx(s, colab_vm))


# --- diarize --------------------------------------------------------------------------------------


def test_diarize_fake_reuses_the_uploaded_parts(preprocessed_session, colab_ctx, colab_vm, repo):
    s = preprocessed_session(12.0)
    ctx = colab_ctx(s, colab_vm)
    steps.transcribe(ctx)
    n_audio = len(colab_vm.uploads)
    ctx2 = colab_ctx(s, colab_vm)
    steps.diarize(ctx2)
    assert len(colab_vm.uploads) == n_audio  # same VM: parts are not sent again, no token for "fake"
    d = read_json(ctx2.work_dir() / "diarization.json")
    assert d["pipeline"] == "fake" and d["num_speakers"] == 2
    assert [t["speaker"] for t in d["turns"]][:3] == ["SPEAKER_00", "SPEAKER_01", "SPEAKER_00"]
    assert [sp.label for sp in repo.list_speakers(s.id)] == ["SPEAKER_00", "SPEAKER_01"]
    assert all(sp.total_ms > 0 for sp in repo.list_speakers(s.id))
    func, args = colab_vm.calls[-1]
    assert func == "diarize" and args["fake"] is True and args["token_path"] is None
    assert args["kwargs"] == {"min_speakers": 1, "max_speakers": 6}
    assert_progress(ctx2.progress_values)


def test_diarize_clears_merged_speakers(preprocessed_session, colab_ctx, colab_vm, repo, monkeypatch):
    s = preprocessed_session(12.0)
    steps.diarize(colab_ctx(s, colab_vm))
    repo.merge_speakers(s.id, "SPEAKER_00", "SPEAKER_01")
    with monkeypatch.context() as m:  # same transaction: a failure keeps both
        m.setattr(repo, "upsert_speakers", lambda *a: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            steps.diarize(colab_ctx(s, colab_vm))
    assert len(repo.list_speaker_merges(s.id)) == 1
    steps.diarize(colab_ctx(s, colab_vm))
    assert repo.list_speaker_merges(s.id) == []
    assert [sp.label for sp in repo.list_speakers(s.id)] == ["SPEAKER_00", "SPEAKER_01"]


def test_diarize_uses_session_speaker_count(preprocessed_session, colab_ctx, colab_vm, repo):
    s = preprocessed_session(12.0)
    repo.update_session(s.id, num_speakers=3)
    steps.diarize(colab_ctx(s, colab_vm))
    assert colab_vm.calls[-1][1]["kwargs"] == {"num_speakers": 3}
    assert len(repo.list_speakers(s.id)) == 3


def test_diarize_sends_the_token_as_a_file(
    preprocessed_session, colab_ctx, make_colab_vm, repo, paths, cfg, monkeypatch, caplog
):
    caplog.set_level(logging.DEBUG)
    cfg.diarization.pipeline = REAL_PIPELINE
    monkeypatch.setattr(vv_secrets, "get_secret", lambda name: TOKEN if name == "hf_token" else None)
    vm = make_colab_vm(force_fake=True)  # real pipeline name, fake worker
    seen = {}

    def check_remote_token(vm_, args):
        seen["remote"] = vm_.remote(args["token_path"]).read_text(encoding="utf-8")
        seen["local_left"] = [p.name for p in paths.run.iterdir() if p.name.startswith(".vv-secret-")]

    vm.before_call["diarize"] = check_remote_token
    s = preprocessed_session(10.0)
    ctx = colab_ctx(s, vm)
    steps.diarize(ctx)

    assert seen == {"remote": TOKEN, "local_left": []}  # sent, and the local temp file already removed
    assert not list((vm.root / "secrets").iterdir())  # read and deleted on the VM
    secret_rows = [r for r in repo.list_audit(session_id=s.id) if r["kind"] == "secret"]
    assert len(secret_rows) == 1
    assert secret_rows[0]["sha256"] is None and secret_rows[0]["bytes"] == len(TOKEN)
    assert secret_rows[0]["destination"] == f"colab:{vm.name}"
    # never in the exec output, the call args, the logs or any file left on the VM
    assert TOKEN not in vm.stdout_text()
    assert TOKEN not in json.dumps([a for _f, a in vm.calls])
    assert TOKEN not in caplog.text
    for rel in vm.remote_files():
        assert TOKEN.encode() not in (vm.root / rel).read_bytes()
    assert read_json(ctx.work_dir() / "diarization.json")["pipeline"] == REAL_PIPELINE


def test_diarize_without_token_explains_like_the_local_backend(
    preprocessed_session, colab_ctx, colab_vm, cfg, monkeypatch
):
    cfg.diarization.pipeline = REAL_PIPELINE
    monkeypatch.setattr(vv_secrets, "get_secret", lambda name: None)
    s = preprocessed_session(6.0)
    ctx = colab_ctx(s, colab_vm)
    with pytest.raises(ColabError) as ei:
        steps.diarize(ctx)
    assert str(ei.value) == MSG_NO_TOKEN
    assert ctx.colab_opened == [] and colab_vm.calls == []


def test_diarize_gated_model_message(preprocessed_session, colab_ctx, colab_vm, cfg, monkeypatch):
    cfg.diarization.pipeline = REAL_PIPELINE
    monkeypatch.setattr(vv_secrets, "get_secret", lambda name: TOKEN)
    colab_vm.fail_calls["diarize"] = RemoteError(
        "Colab の VM 上でエラーが起きました（diarize）: HubAccessError: access to x was denied"
    )
    s = preprocessed_session(6.0)
    with pytest.raises(ColabError, match="利用条件に同意") as ei:
        steps.diarize(colab_ctx(s, colab_vm))
    assert not isinstance(ei.value, RemoteError)


def test_diarize_rejects_a_local_pipeline_path(preprocessed_session, colab_ctx, colab_vm, cfg, tmp_path):
    cfg.diarization.pipeline = str(tmp_path)
    s = preprocessed_session(6.0)
    ctx = colab_ctx(s, colab_vm)
    with pytest.raises(ColabError, match="Colab では使えません"):
        steps.diarize(ctx)
    assert ctx.colab_opened == []


# --- summarize ------------------------------------------------------------------------------------


def run_to_assign(s, colab_ctx, vm):
    steps.transcribe(colab_ctx(s, vm))
    steps.diarize(colab_ctx(s, vm))
    assign.run(colab_ctx(s, vm))


def test_summarize_on_colab(preprocessed_session, colab_ctx, colab_vm, repo, cfg):
    s = preprocessed_session(12.0)
    run_to_assign(s, colab_ctx, colab_vm)
    ctx = colab_ctx(s, colab_vm)
    steps.summarize(ctx)

    summary = repo.latest_summary(s.id)
    assert summary is not None and summary.location == "colab"
    assert summary.model == "qwen3:14b" == cfg.colab.llm.models_by_accelerator["T4"]  # fake VM is a T4
    assert "Colab の fake LLM による要約です" in summary.markdown
    assert repo.get_session(s.id).title == "Colab テスト要約"
    funcs = colab_vm.funcs()
    assert funcs.count("llm_setup") == 1
    i = funcs.index("llm_setup")
    assert funcs[i + 1 :] == ["http_proxy"] * 3  # summary, title, release
    assert colab_vm.calls[i][1] == {"model": "qwen3:14b", "fake": True}
    assert "llm:qwen3:14b" in colab_vm.memo()
    kinds = [r["kind"] for r in repo.list_audit(session_id=s.id)]
    assert kinds.count("llm_request") == 3
    assert_progress(ctx.progress_values)

    # a second summary on the same VM does not set Ollama up again
    steps.summarize(colab_ctx(s, colab_vm))
    assert colab_vm.funcs().count("llm_setup") == 1
    assert len(repo.list_summaries(s.id)) == 2


def test_summarize_on_colab_sends_the_output_cap_and_sampling_options(
    preprocessed_session, colab_ctx, colab_vm, cfg, monkeypatch
):
    import base64

    cfg.llm.max_output_tokens = 3000
    cfg.llm.options = {"top_p": 0.8, "top_k": 20, "min_p": 0.0, "repeat_penalty": 1.05}
    s = preprocessed_session(8.0)
    run_to_assign(s, colab_ctx, colab_vm)
    chat_bodies = []
    real_upload = colab_vm.upload

    def spy(local, remote_rel, *, session_id, kind):
        if kind == "llm_request":
            payload = json.loads(Path(local).read_text(encoding="utf-8"))
            if payload["path"] == "/api/chat":
                chat_bodies.append(json.loads(base64.b64decode(payload["body_b64"])))
        real_upload(local, remote_rel, session_id=session_id, kind=kind)

    monkeypatch.setattr(colab_vm, "upload", spy)
    steps.summarize(colab_ctx(s, colab_vm))
    assert len(chat_bodies) == 2  # summary + title (fake replies stop normally: no retry)
    for body in chat_bodies:
        assert body["options"] == {
            "num_ctx": cfg.colab.llm.num_ctx,
            "num_predict": 3000,
            "temperature": cfg.llm.temperature,
            "top_p": 0.8,
            "top_k": 20,
            "min_p": 0.0,
            "repeat_penalty": 1.05,
        }


def test_summarize_empty_transcript_does_not_use_colab(preprocessed_session, colab_ctx, repo):
    s = preprocessed_session(6.0)
    ctx = colab_ctx(s, None)
    steps.summarize(ctx)
    summary = repo.latest_summary(s.id)
    assert summary.markdown == EMPTY_SUMMARY and summary.location == "local"
    assert ctx.colab_opened == []


def test_summarize_colab_error_forgets_the_setup(preprocessed_session, colab_ctx, colab_vm, repo):
    s = preprocessed_session(8.0)
    run_to_assign(s, colab_ctx, colab_vm)
    colab_vm.fail_calls["http_proxy"] = ColabError("VM lost")
    with pytest.raises(ColabError, match="VM lost"):
        steps.summarize(colab_ctx(s, colab_vm))
    assert "llm:qwen3:14b" not in colab_vm.memo()
    assert repo.latest_summary(s.id) is None


def test_failing_unload_does_not_fail_the_step(preprocessed_session, colab_ctx, colab_vm, repo):
    s = preprocessed_session(8.0)
    run_to_assign(s, colab_ctx, colab_vm)

    def fail_generate(vm, args):
        if json.loads(vm.remote(args["request"]).read_text(encoding="utf-8"))["path"] == "/api/generate":
            raise ColabError("VM lost while unloading")

    colab_vm.before_call["http_proxy"] = fail_generate
    steps.summarize(colab_ctx(s, colab_vm))
    assert repo.latest_summary(s.id).location == "colab"


# --- the whole colab path ------------------------------------------------------------------------


def test_full_colab_path_keeps_payloads_out_of_the_output(preprocessed_session, colab_ctx, colab_vm, repo, cfg):
    cfg.colab.part_minutes = 0.1
    s = preprocessed_session(15.0)
    run_to_assign(s, colab_ctx, colab_vm)
    steps.summarize(colab_ctx(s, colab_vm))
    export_md.run(colab_ctx(s, colab_vm))

    segments = repo.list_segments(s.id)
    assert segments and all(seg.speaker in ("SPEAKER_00", "SPEAKER_01") for seg in segments)
    export = (colab_ctx(s, colab_vm).session_dir() / "export.md").read_text(encoding="utf-8")
    assert "".join(seg.text for seg in segments).startswith("Colab テスト発話です（1）")
    assert "Colab の fake LLM による要約です" in export and "話者1" in export

    out = colab_vm.stdout_text()
    assert colab_vm.non_protocol_lines() == []
    for text in ("テスト", "発話", "要約", "SPEAKER_", *(seg.text for seg in segments)):
        assert text not in out
    kinds = {r["kind"] for r in repo.list_audit(session_id=s.id)}
    assert kinds == {"audio", "llm_request"}


# --- model selection by accelerator ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("accelerator", "expected"),
    [
        ("L4", "qwen3:30b-a3b-instruct-2507-q4_K_M"),
        ("T4", "qwen3:14b"),
        ("t4", "qwen3:14b"),
        ("A100", "qwen3:30b-a3b-instruct-2507-q4_K_M"),
        ("", "qwen3:30b-a3b-instruct-2507-q4_K_M"),
    ],
)
def test_summarize_model_by_accelerator(
    accelerator, expected, preprocessed_session, colab_ctx, make_colab_vm, colab_vm, repo
):
    s = preprocessed_session(8.0)
    run_to_assign(s, colab_ctx, colab_vm)
    vm = make_colab_vm(accelerator=accelerator, name="voicevault-0000acc1")
    steps.summarize(colab_ctx(s, vm))
    assert repo.latest_summary(s.id).model == expected
    call = next(a for f, a in vm.calls if f == "llm_setup")
    assert call["model"] == expected
    assert f"llm:{expected}" in vm.memo()
