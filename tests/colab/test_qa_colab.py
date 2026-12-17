"""Questions answered on the (fake) Colab VM: the shared llm_setup helper, the transport, the audit log."""

from __future__ import annotations

import base64
import json
from pathlib import Path

from voicevault.colab import steps
from voicevault.models import QaState, Segment
from voicevault.qa import service as qa


def test_answer_on_the_vm_through_the_transport(cfg, repo, paths, make_session, colab_vm, monkeypatch):
    cfg.qa.keep_alive = "5m"
    s = make_session(repo, paths, seconds=4.0)
    repo.replace_segments(s.id, [Segment(start_ms=1000, end_ms=2000, text="予算は三千万円です")])
    bodies: list[dict] = []
    real_upload = colab_vm.upload

    def spy(local, remote_rel, *, session_id, kind):  # noqa: ANN001, ANN202
        if kind == "llm_request":
            payload = json.loads(Path(local).read_text(encoding="utf-8"))
            if payload["path"] == "/api/chat":
                bodies.append(json.loads(base64.b64decode(payload["body_b64"])))
        real_upload(local, remote_rel, session_id=session_id, kind=kind)

    monkeypatch.setattr(colab_vm, "upload", spy)
    for text in ("予算は？", "いつ？"):
        m = qa.ask(cfg, repo, s.id, text, "colab")
        vm_llm = steps.prepare_llm(
            cfg, colab_vm, session_id=s.id, tmp_dir=paths.run, llm_settings={"keep_alive": cfg.qa.keep_alive}
        )
        done = qa.answer_pending(
            cfg, repo, m.id, vm_llm.client, location="colab", model=vm_llm.model, num_ctx=cfg.colab.llm.num_ctx
        )
        assert done.state is QaState.done and done.model == "qwen3:14b" and "fake LLM" in done.answer
    assert colab_vm.funcs().count("llm_setup") == 1  # once per VM
    assert [b["keep_alive"] for b in bodies] == ["5m", "5m"]
    assert all(b["options"]["num_ctx"] == cfg.colab.llm.num_ctx for b in bodies)
    audit = [r for r in repo.list_audit(session_id=s.id) if r["kind"] == "llm_request"]
    assert len(audit) == 2 and all(r["destination"] == f"colab:{colab_vm.name}" for r in audit)
    assert colab_vm.non_protocol_lines() == []  # no prompt text in the exec output
