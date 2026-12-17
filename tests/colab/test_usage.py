"""Colab usage: DB migration v2, repository methods and the estimates in colab/usage.py (design §15)."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta

import pytest

from voicevault.colab import usage as usage_mod
from voicevault.colab.errors import ColabAuthRequired
from voicevault.colab.usage import (
    fmt_seconds,
    note_orphans,
    record_usage,
    session_usage,
    usage_summary,
    vm_rate,
    vm_rows,
)
from voicevault.config import Config
from voicevault.db import _SCHEMA_V1, SCHEMA_VERSION, Repository, open_repo
from voicevault.ids import to_iso
from voicevault.paths import Paths

NOW = datetime(2026, 11, 28, 15, 0, 0).astimezone()


def at(hours_ago: float) -> str:
    return to_iso(NOW - timedelta(hours=hours_ago))


def add_vm(
    repo: Repository,
    name: str,
    acc: str,
    *,
    start: float,
    end: float | None,
    rate: float | None = None,
    status: str | None = None,
    **fields: object,
) -> None:
    repo.add_colab_vm(name, acc, at(start))
    upd: dict = dict(fields)
    if end is not None:
        upd["closed_at"] = at(end)
        upd["status"] = status or "closed"
    elif status:
        upd["status"] = status
    if rate is not None:
        upd["rate"] = rate
    if upd:
        repo.update_colab_vm(name, **upd)


def add_call(repo: Repository, vm: str, sid: str | None, seconds: float, *, func: str = "asr_transcribe") -> None:
    repo.add_colab_call(vm_name=vm, session_id=sid, func=func, started_at=to_iso(NOW), seconds=seconds, ok=True)


# --- DB ----------------------------------------------------------------------------------------------
def test_migration_v2_from_v1(tmp_path) -> None:
    db = tmp_path / "old.db"
    conn = sqlite3.connect(db, isolation_level=None)
    conn.executescript(f"BEGIN;\n{_SCHEMA_V1}\nPRAGMA user_version = 1;\nCOMMIT;")
    conn.execute(
        "INSERT INTO audit_log (at, kind, destination) VALUES ('2026-11-01T00:00:00+09:00', 'worker', 'colab:x')"
    )
    conn.close()
    with Repository(db) as repo:
        assert repo.conn.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION >= 2
        tables = {r[0] for r in repo.conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert {"colab_vm", "colab_call", "colab_balance"} <= tables
        assert len(repo.list_audit()) == 1  # existing data kept


def test_repository_methods(repo: Repository) -> None:
    repo.add_colab_vm("voicevault-a", "L4", at(30))
    assert repo.get_colab_vm("voicevault-a")["status"] == "open"
    assert repo.update_colab_vm("voicevault-a", rate=1.8, balance_open=500.0, closed_at=at(29), status="closed")
    assert not repo.update_colab_vm("missing", status="closed")
    with pytest.raises(ValueError):
        repo.update_colab_vm("voicevault-a", id=5)
    repo.add_colab_vm("voicevault-b", "T4", at(2))
    repo.add_colab_vm("voicevault-c", "T4", at(100))  # still open
    names = [v["name"] for v in repo.list_colab_vms()]
    assert names == ["voicevault-b", "voicevault-a", "voicevault-c"]  # newest first
    since = [v["name"] for v in repo.list_colab_vms(since=at(10))]
    assert since == ["voicevault-b", "voicevault-c"]  # a ended before; c is still open
    assert [v["name"] for v in repo.list_colab_vms(status="open")] == ["voicevault-b", "voicevault-c"]
    assert len(repo.list_colab_vms(limit=1)) == 1

    add_call(repo, "voicevault-a", "s1", 10)
    add_call(repo, "voicevault-b", "s1", 5)
    add_call(repo, "voicevault-b", None, 1, func="ping")
    assert [c["seconds"] for c in repo.list_colab_calls(session_id="s1")] == [10, 5]
    assert len(repo.list_colab_calls(vm_names=["voicevault-b"])) == 2
    assert repo.list_colab_calls(vm_names=[]) == []
    assert repo.list_colab_calls()[0]["ok"] is True

    repo.add_colab_balance(balance=600.0, rate=0.0, active=0, source="ui", at=at(5))
    repo.add_colab_balance(balance=590.0, rate=1.7, active=1, source="vm_open", at=at(1))
    rows = repo.list_colab_balance()
    assert [r["balance"] for r in rows] == [590.0, 600.0]
    assert [r["balance"] for r in repo.list_colab_balance(since=at(2))] == [590.0]


def test_add_colab_vm_twice_starts_over(repo: Repository) -> None:
    repo.add_colab_vm("voicevault-a", "L4", at(3))
    repo.update_colab_vm("voicevault-a", closed_at=at(2), status="closed", rate=2.0)
    repo.add_colab_vm("voicevault-a", "T4", at(1))
    vm = repo.get_colab_vm("voicevault-a")
    assert vm["accelerator"] == "T4" and vm["status"] == "open" and vm["closed_at"] is None and vm["rate"] is None


# --- config --------------------------------------------------------------------------------------------
def test_cu_rates_defaults_and_case_insensitive(cfg: Config) -> None:
    assert cfg.colab.cu_rates == {"T4": 1.19, "L4": 1.71, "A100": 5.40}
    assert cfg.colab.yen_per_cu is None
    assert cfg.colab.cu_rate_for("l4") == 1.71
    assert cfg.colab.cu_rate_for(" a100 ") == 5.40
    assert cfg.colab.cu_rate_for("CPU") is None
    assert cfg.colab.cu_rate_for(None) is None


# --- estimates ---------------------------------------------------------------------------------------
def test_vm_rate_measured_then_estimate(cfg: Config) -> None:
    assert vm_rate(cfg, {"rate": 1.76, "accelerator": "L4"}) == (1.76, "measured")
    assert vm_rate(cfg, {"rate": 0.0, "accelerator": "l4"}) == (1.71, "estimate")
    assert vm_rate(cfg, {"rate": None, "accelerator": "T4"}) == (1.19, "estimate")
    assert vm_rate(cfg, {"rate": None, "accelerator": "CPU"}) == (None, None)


def test_vm_rows_estimates_and_shares(repo: Repository, cfg: Config, make_session, paths: Paths) -> None:
    s = make_session(repo, paths, seconds=1.0, title="会議")
    # 2 hours on L4, measured rate 2.0 -> 4 CU; s gets 30 of 40 call seconds, a deleted session 10
    add_vm(repo, "voicevault-a", "L4", start=5, end=3, rate=2.0, balance_open=600.0, balance_close=596.5)
    add_call(repo, "voicevault-a", None, 0, func="ping")
    add_call(repo, "voicevault-a", s.id, 30)
    add_call(repo, "voicevault-a", "20261101-000000-dead", 10)
    # open T4 for 30 minutes so far, no measured rate -> 0.5 h x 1.19
    add_vm(repo, "voicevault-b", "T4", start=0.5, end=None)
    # CPU: unknown rate
    add_vm(repo, "voicevault-c", "CPU", start=10, end=9)

    rows = {r["name"]: r for r in vm_rows(repo, cfg, now=NOW)}
    a = rows["voicevault-a"]
    assert a["seconds"] == pytest.approx(7200) and a["cu"] == pytest.approx(4.0)
    assert a["rate_source"] == "measured" and a["rate_kind"] == "実測"
    assert a["measured_cu"] == pytest.approx(3.5)
    shares = {x["session_id"]: x for x in a["sessions"]}
    assert shares[s.id]["cu"] == pytest.approx(3.0) and shares[s.id]["title"] == "会議" and shares[s.id]["exists"]
    dead = shares["20261101-000000-dead"]
    assert dead["cu"] == pytest.approx(1.0) and dead["exists"] is False and dead["title"] == "削除された録音"

    b = rows["voicevault-b"]
    assert b["open"] and b["status_label"] == "使用中"
    assert b["cu"] == pytest.approx(0.5 * 1.19) and b["rate_kind"] == "目安"
    assert b["measured_cu"] is None
    c = rows["voicevault-c"]
    assert c["cu"] is None and c["rate_kind"] == "不明" and c["cu_label"] == "—"


def test_usage_summary_daily_split_month_and_remaining(repo: Repository, cfg: Config) -> None:
    cfg.colab.yen_per_cu = 10.0
    midnight = datetime(2026, 11, 28).astimezone()
    # 23:00 -> 01:00 across midnight on L4 at 2 CU/h: 2 CU on 11/27, 2 CU on 11/28
    repo.add_colab_vm("voicevault-x", "L4", to_iso(midnight - timedelta(hours=1)))
    repo.update_colab_vm("voicevault-x", closed_at=to_iso(midnight + timedelta(hours=1)), status="closed", rate=2.0)
    # an older T4 VM (40 days ago): outside the window and the month
    repo.add_colab_vm("voicevault-old", "T4", to_iso(midnight - timedelta(days=40)))
    repo.update_colab_vm("voicevault-old", closed_at=to_iso(midnight - timedelta(days=40, hours=-1)), status="closed")
    repo.add_colab_balance(balance=171.0, rate=0.0, active=0, source="ui")

    s = usage_summary(repo, cfg, days=30, now=NOW)
    assert len(s["daily"]) == 30 and s["daily"][-1]["date"] == "2026-11-28"
    by_date = {d["date"]: d for d in s["daily"]}
    assert by_date["2026-11-27"]["by_gpu"] == {"L4": pytest.approx(2.0)}
    assert by_date["2026-11-28"]["total"] == pytest.approx(2.0)
    assert by_date["2026-11-20"]["total"] == 0  # days without use are still there
    assert s["series"] == ["L4"]
    assert s["period"]["cu"] == pytest.approx(4.0) and s["period"]["vms"] == 1
    assert s["month"]["cu"] == pytest.approx(4.0)
    assert s["period"]["yen"] == pytest.approx(40.0) and s["period"]["yen_label"] == "約 40 円"
    assert [v["name"] for v in s["vms"]] == ["voicevault-x"]
    remaining = {r["gpu"]: r for r in s["remaining"]}
    assert remaining["L4"]["hours"] == pytest.approx(171.0 / 2.0) and remaining["L4"]["rate_kind"] == "実測"
    assert remaining["T4"]["hours"] == pytest.approx(171.0 / 1.19) and remaining["T4"]["rate_kind"] == "目安"
    assert s["balance"]["balance"] == 171.0
    assert not s["empty"] and s["has_history"]


def test_usage_summary_month_boundary(repo: Repository, cfg: Config) -> None:
    now = datetime(2026, 12, 2, 12, 0).astimezone()
    repo.add_colab_vm("voicevault-nov", "L4", to_iso(datetime(2026, 11, 30, 10, 0).astimezone()))
    repo.update_colab_vm(
        "voicevault-nov", closed_at=to_iso(datetime(2026, 11, 30, 11, 0).astimezone()), status="closed", rate=1.5
    )
    repo.add_colab_vm("voicevault-dec", "A100", to_iso(datetime(2026, 12, 1, 10, 0).astimezone()))
    dec_end = to_iso(datetime(2026, 12, 1, 10, 30).astimezone())
    repo.update_colab_vm("voicevault-dec", closed_at=dec_end, status="closed")
    s = usage_summary(repo, cfg, days=7, now=now)
    assert s["month"]["cu"] == pytest.approx(5.40 / 2)
    assert s["period"]["cu"] == pytest.approx(1.5 + 5.40 / 2)
    assert s["series"] == ["L4", "A100"]  # fixed order, not by size


def test_usage_summary_empty(repo: Repository, cfg: Config) -> None:
    s = usage_summary(repo, cfg, now=NOW)
    assert s["empty"] and not s["has_history"]
    assert s["balance"] is None and s["remaining"] == [] and s["vms"] == [] and s["sessions"] == []
    assert all(d["total"] == 0 for d in s["daily"]) and s["max_daily"] == 0


def test_usage_summary_sessions_sorted_by_cu(repo: Repository, cfg: Config) -> None:
    add_vm(repo, "voicevault-a", "L4", start=4, end=2, rate=1.0)
    add_call(repo, "voicevault-a", "20261128-100000-aaaa", 10)
    add_call(repo, "voicevault-a", "20261128-110000-bbbb", 30)
    s = usage_summary(repo, cfg, now=NOW)
    assert [x["session_id"] for x in s["sessions"]] == ["20261128-110000-bbbb", "20261128-100000-aaaa"]
    assert s["sessions"][0]["cu"] == pytest.approx(1.5) and s["sessions"][0]["gpu_label"] == "L4"


def test_session_usage(repo: Repository, cfg: Config) -> None:
    sid = "20261128-100000-aaaa"
    assert session_usage(repo, cfg, sid) is None
    add_vm(repo, "voicevault-a", "L4", start=3, end=2, rate=None)
    add_call(repo, "voicevault-a", sid, 600)
    add_call(repo, "voicevault-a", sid, 0, func="http_proxy")
    u = session_usage(repo, cfg, sid, now=NOW)
    assert u["cu"] == pytest.approx(1.71) and u["gpu_label"] == "L4" and u["duration_label"] == "10分"
    assert u["rate_kind"] == "目安のレート" and not u["open"] and u["calls"] == 2


def test_fmt_seconds() -> None:
    assert fmt_seconds(None) == "—"
    assert fmt_seconds(42) == "42秒"
    assert fmt_seconds(125) == "2分"
    assert fmt_seconds(3600) == "1時間"
    assert fmt_seconds(3900) == "1時間5分"


# --- recording -----------------------------------------------------------------------------------------
class StubCli:
    def __init__(self, result=None, error: Exception | None = None) -> None:
        self.result = result or {"balance": 321.0, "rate": 1.7, "active": 1}
        self.error = error
        self.timeouts: list[float] = []

    def usage(self, *, timeout=None):
        self.timeouts.append(timeout)
        if self.error:
            raise self.error
        return dict(self.result)


def test_record_usage_ok_and_failures(cfg: Config, paths: Paths, repo: Repository) -> None:
    cli = StubCli()
    got = record_usage(cfg, paths, source="cli", cli=cli, timeout=7)  # type: ignore[arg-type]
    assert got["balance"] == 321.0 and got["at"] and cli.timeouts == [7]
    assert repo.list_colab_balance()[0]["source"] == "cli"
    assert record_usage(cfg, paths, source="ui", cli=StubCli(error=ColabAuthRequired("x"))) is None  # type: ignore[arg-type]


def test_record_usage_survives_db_errors(cfg: Config, paths: Paths, monkeypatch) -> None:
    def locked(*a, **k):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(Repository, "add_colab_balance", locked)
    got = record_usage(cfg, paths, source="ui", cli=StubCli())  # type: ignore[arg-type]
    assert got is not None and got["balance"] == 321.0
    monkeypatch.setattr(usage_mod, "open_repo", locked)
    usage_mod.note_call(paths, vm_name="v", session_id=None, func="ping", started_at=at(0), seconds=1, ok=True)
    usage_mod.note_vm_close(cfg, paths, name="v", stopped=True, cli=StubCli())  # type: ignore[arg-type]
    usage_mod.note_vm_open(cfg, paths, name="v", accelerator="L4", opened_at=at(0), cli=StubCli())  # type: ignore[arg-type]


def test_note_vm_open_and_close(cfg: Config, paths: Paths, repo: Repository) -> None:
    usage_mod.note_vm_open(cfg, paths, name="voicevault-a", accelerator="L4", opened_at=at(1), cli=StubCli())  # type: ignore[arg-type]
    vm = repo.get_colab_vm("voicevault-a")
    assert vm["rate"] == 1.7 and vm["balance_open"] == 321.0 and vm["status"] == "open"
    cli = StubCli({"balance": 319.0, "rate": 0.0, "active": 0})
    usage_mod.note_vm_close(cfg, paths, name="voicevault-a", stopped=True, cli=cli)  # type: ignore[arg-type]
    vm = repo.get_colab_vm("voicevault-a")
    assert vm["status"] == "closed" and vm["closed_at"] and vm["balance_close"] == 319.0
    assert cli.timeouts == [usage_mod.CLOSE_USAGE_TIMEOUT] and usage_mod.CLOSE_USAGE_TIMEOUT <= 10
    # zero rate right after `new` is not stored as measured
    usage_mod.note_vm_open(
        cfg, paths, name="voicevault-b", accelerator="T4", opened_at=at(1), cli=StubCli({"balance": 5, "rate": 0.0})
    )  # type: ignore[arg-type]
    assert repo.get_colab_vm("voicevault-b")["rate"] is None
    # stop failed: no usage call, status stop_failed
    cli = StubCli()
    usage_mod.note_vm_close(cfg, paths, name="voicevault-b", stopped=False, cli=cli)  # type: ignore[arg-type]
    assert repo.get_colab_vm("voicevault-b")["status"] == "stop_failed" and cli.timeouts == []
    # never rented: nothing to close, no usage call
    usage_mod.note_vm_close(cfg, paths, name="voicevault-none", stopped=True, cli=cli)  # type: ignore[arg-type]
    assert cli.timeouts == []


def test_note_orphans(paths: Paths, repo: Repository) -> None:
    add_vm(repo, "voicevault-stopped", "L4", start=5, end=None)
    add_vm(repo, "voicevault-gone", "T4", start=5, end=None)
    add_call(repo, "voicevault-gone", None, 0)
    repo.conn.execute("UPDATE colab_call SET started_at = ?, seconds = 60 WHERE vm_name = 'voicevault-gone'", (at(4),))
    add_vm(repo, "voicevault-inuse", "L4", start=1, end=None)
    add_vm(repo, "voicevault-done", "L4", start=8, end=7)
    note_orphans(paths, stopped=["voicevault-stopped"], on_server={"voicevault-inuse"}, in_use="voicevault-inuse")
    assert repo.get_colab_vm("voicevault-stopped")["status"] == "orphan_stopped"
    gone = repo.get_colab_vm("voicevault-gone")
    assert gone["status"] == "lost"
    assert datetime.fromisoformat(gone["closed_at"]) == (NOW - timedelta(hours=4) + timedelta(seconds=60))
    assert repo.get_colab_vm("voicevault-inuse")["status"] == "open"
    assert repo.get_colab_vm("voicevault-done")["status"] == "closed"


def test_open_repo_migrates_fresh_db(paths: Paths) -> None:
    with open_repo(paths) as r:
        assert r.list_colab_vms() == [] and r.list_colab_balance() == []
