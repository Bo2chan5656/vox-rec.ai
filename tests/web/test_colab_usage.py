"""The 「Colab の使用量」 page, its API and the usage line on the session page (design §15)."""

from __future__ import annotations

import importlib.util
import re
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from voicevault.config import Config
from voicevault.db import Repository
from voicevault.ids import to_iso
from voicevault.paths import Paths
from voicevault.web.colab_usage import chart_model

FAKE_PATH = Path(__file__).parents[1] / "colab" / "fake_colab_cli.py"
_spec = importlib.util.spec_from_file_location("fake_colab_cli_for_web_usage", FAKE_PATH)
assert _spec and _spec.loader
fake_colab_cli = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fake_colab_cli)


def ago(**kw: float) -> str:
    return to_iso(datetime.now().astimezone() - timedelta(**kw))


@pytest.fixture
def fake_cli(cfg: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "fake-colab"
    root.mkdir()
    monkeypatch.setenv("FAKE_COLAB_ROOT", str(root))
    monkeypatch.setenv("FAKE_COLAB_BALANCE", "432.5")
    monkeypatch.delenv("FAKE_COLAB_SCENARIO", raising=False)
    cfg.colab.cli = str(fake_colab_cli.make_wrapper(tmp_path / "bin"))
    return root


@pytest.fixture
def history(repo: Repository, paths: Paths, make_session):
    s = make_session(repo, paths, seconds=1.0, title="定例<b>会議</b>")
    repo.add_colab_vm("voicevault-aaaa0001", "L4", ago(hours=3))
    repo.update_colab_vm(
        "voicevault-aaaa0001", closed_at=ago(hours=1), status="closed", rate=1.8, balance_open=500, balance_close=496.5
    )
    for sid, func, secs in ((None, "ping", 1), (s.id, "asr_transcribe", 300), ("20261001-000000-dead", "x", 100)):
        repo.add_colab_call(
            vm_name="voicevault-aaaa0001", session_id=sid, func=func, started_at=ago(hours=2), seconds=secs, ok=True
        )
    repo.add_colab_vm("voicevault-bbbb0002", "T4", ago(days=3, hours=1))
    repo.update_colab_vm("voicevault-bbbb0002", closed_at=ago(days=3), status="orphan_stopped")
    return s


def test_page_empty_state(client) -> None:
    res = client.get("/colab")
    assert res.status_code == 200
    html = res.text
    assert "<title>Colab の使用量 - VoiceVault</title>" in html
    assert '<a href="/colab" aria-current="page">Colab</a>' in html
    assert (
        re.search(r'<link rel="stylesheet" href="/static/colab\.css\?v=[0-9a-f]+">', html)
        and "/static/colab.js?v=" in html
    )
    assert "まだ記録がありません" in html
    assert 'id="cu-chart"' not in html


def test_page_with_history(client, history) -> None:
    html = client.get("/colab").text
    assert "まだ記録がありません" not in html
    assert 'id="cu-chart"' in html and "表で見る" in html
    assert f'href="/sessions/{history.id}"' in html
    assert "定例&lt;b&gt;会議&lt;/b&gt;" in html and "<b>会議</b>" not in html  # escaped
    assert "削除された録音" in html
    assert "後片付けで停止" in html and "実測" in html and "目安" in html
    assert "3.60" in html  # 2 h x 1.8 CU/h
    assert html.count('class="cu-day"') == 30
    # the legend lists both GPUs in the fixed order
    legend = re.search(r'<ul class="cu-legend".*?</ul>', html, re.S)
    assert legend and legend.group(0).index("L4") < legend.group(0).index("T4")


def test_api_usage(client, history) -> None:
    res = client.get("/api/colab/usage?days=7")
    assert res.status_code == 200
    data = res.json()
    assert data["days"] == 7 and len(data["daily"]) == 7
    assert data["period"]["cu"] == pytest.approx(3.6 + 1.19)
    assert {s["session_id"] for s in data["sessions"]} == {history.id, "20261001-000000-dead"}
    assert client.get("/api/colab/usage?days=0").status_code == 422


def test_refresh_requires_header(raw_client) -> None:
    assert raw_client.post("/api/colab/usage/refresh").status_code == 403


def test_refresh_ok_records_balance(client, fake_cli, repo: Repository) -> None:
    data = client.post("/api/colab/usage/refresh").json()
    assert data["ok"] is True and data["error"] is None
    assert data["usage"]["balance"] == 432.5 and data["usage"]["at"]
    assert data["summary"]["balance"]["balance"] == 432.5
    assert [r["source"] for r in repo.list_colab_balance()] == ["ui"]
    html = client.get("/colab").text
    assert "432.50" in html and "残りの目安" in html


def test_refresh_cli_missing(client, cfg: Config, tmp_path: Path) -> None:
    cfg.colab.cli = str(tmp_path / "nope" / "colab")
    data = client.post("/api/colab/usage/refresh").json()
    assert data["ok"] is False and data["error"]["kind"] == "missing"
    assert "google-colab-cli" in data["error"]["message"]
    assert "daily" in data["summary"]


def test_refresh_login_required(client, fake_cli, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_COLAB_SCENARIO", "auth")
    data = client.post("/api/colab/usage/refresh").json()
    assert data["ok"] is False and data["error"]["kind"] == "auth"
    assert "colab usage" in data["error"]["message"]


def test_refresh_other_error(client, fake_cli, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_COLAB_SCENARIO", "usage_fail")
    data = client.post("/api/colab/usage/refresh").json()
    assert data["ok"] is False and data["error"]["kind"] == "error"


def test_session_page_usage_line(client, history, repo: Repository, paths: Paths, make_session) -> None:
    html = client.get(f"/sessions/{history.id}").text
    assert 'id="colab-usage"' in html and "Colab の使用量" in html and "GPU L4" in html
    assert "処理時間 5分" in html and 'href="/colab"' in html
    other = make_session(repo, paths, seconds=1.0)
    assert 'id="colab-usage"' not in client.get(f"/sessions/{other.id}").text


def test_session_page_survives_usage_errors(client, history, monkeypatch: pytest.MonkeyPatch) -> None:
    from voicevault.web import pages

    def broken(*a, **k):
        raise RuntimeError("boom")

    monkeypatch.setattr(pages, "session_usage", broken)
    res = client.get(f"/sessions/{history.id}")
    assert res.status_code == 200 and 'id="colab-usage"' not in res.text


def test_static_assets(client) -> None:
    assert client.get("/static/colab.js").status_code == 200
    css = client.get("/static/colab.css")
    assert css.status_code == 200 and "prefers-color-scheme: dark" in css.text


def test_chart_model_geometry() -> None:
    daily = [{"date": f"d{i}", "label": f"11/{i + 1}", "total": 0.0, "by_gpu": {}} for i in range(30)]
    daily[-1].update(total=3.0, by_gpu={"L4": 2.0, "T4": 1.0})
    m = chart_model({"daily": daily, "series": ["L4", "T4"]})
    assert len(m["days"]) == 30 and [x["name"] for x in m["legend"]] == ["L4", "T4"]
    last = m["days"][-1]
    assert [s["cls"] for s in last["segs"]] == ["s1", "s2"] and last["show_x"]
    assert "使用なし" in m["days"][0]["label"] and "L4 2.00" in last["label"]
    assert m["ticks"][0]["label"] == "0" and len(m["ticks"]) >= 3
    empty = chart_model({"daily": [dict(d, total=0.0, by_gpu={}) for d in daily], "series": []})
    assert all(not d["segs"] for d in empty["days"])
