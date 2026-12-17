"""Colab usage: record ``colab usage`` snapshots and VM/call rows, and estimate compute units (design §15).

Owner: U.

Recording (``note_*``) never raises: a failure to write the usage history (locked database, CLI error,
...) must not fail processing or keep a VM from being released. Only ``BaseException`` that is not an
``Exception`` (e.g. the runner's ``RunnerStopped``) passes through.

Estimates:

- VM time = (closed_at or now) - opened_at
- rate = ``colab_vm.rate`` (measured by ``colab usage`` right after the VM was rented, when > 0), else
  ``colab.cu_rates[accelerator]`` (a rough estimate), else unknown
- estimated CU = hours x rate. The balance difference (balance_open - balance_close) is only a
  reference: Colab may update the balance late.
- a recording's share of a VM = VM estimated CU x (its call seconds / all call seconds on that VM);
  start-up and setup time is spread with the same ratio
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date, datetime, timedelta

from voicevault.colab.cli import ColabCLI
from voicevault.config import Config
from voicevault.db import Repository, open_repo
from voicevault.ids import now_iso, parse_iso, to_iso
from voicevault.paths import Paths

log = logging.getLogger(__name__)

OPEN_USAGE_TIMEOUT = 30.0
CLOSE_USAGE_TIMEOUT = 10.0  # close() may run while the runner is being stopped (design §14)

VM_STATUS_LABELS: dict[str, str] = {
    "open": "使用中",
    "closed": "終了",
    "stop_failed": "停止に失敗",
    "orphan_stopped": "後片付けで停止",
    "lost": "終了（時刻は推定）",
}
SERIES: tuple[str, ...] = ("L4", "T4", "A100")
"""GPUs with their own color in the daily chart (fixed order); anything else is :data:`OTHER`."""
OTHER = "その他"
REMAINING_GPUS: tuple[str, ...] = ("L4", "T4")
SOURCES = ("vm_open", "vm_close", "ui", "cli")


# --- formatting (shared by the web UI and the CLI) --------------------------------------------------
def fmt_seconds(seconds: float | None) -> str:
    """``40秒`` / ``12分`` / ``1時間5分``."""
    if seconds is None:
        return "—"
    s = max(0, int(round(seconds)))
    if s < 60:
        return f"{s}秒"
    minutes = s // 60
    if minutes < 60:
        return f"{minutes}分"
    h, m = divmod(minutes, 60)
    return f"{h}時間{m}分" if m else f"{h}時間"


def fmt_cu(value: float | None) -> str:
    if value is None:
        return "—"
    if 0 < value < 0.01:
        return "0.01 未満"
    return f"{value:,.2f}"


def fmt_yen(value: float | None) -> str:
    if value is None:
        return ""
    return f"約 {round(value):,} 円"


def fmt_rate(rate: float | None) -> str:
    return "—" if rate is None else f"{rate:.2f} CU/時"


def series_key(accelerator: str | None) -> str:
    key = (accelerator or "").strip().upper()
    return key if key in SERIES else OTHER


# --- time helpers -------------------------------------------------------------------------------
def _now(now: datetime | None) -> datetime:
    """Aware local time (naive values are taken as local time)."""
    return (now or datetime.now()).astimezone()


def _parse(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return parse_iso(value)
    except (TypeError, ValueError):
        return None


def _midnight(d: date) -> datetime:
    """Local midnight starting ``d`` (aware)."""
    return datetime(d.year, d.month, d.day).astimezone()


def _overlap(a0: datetime, a1: datetime, b0: datetime, b1: datetime) -> float:
    return max(0.0, (min(a1, b1) - max(a0, b0)).total_seconds())


# --- recording ----------------------------------------------------------------------------------
@contextmanager
def _db(paths: Paths, repo: Repository | None) -> Iterator[Repository]:
    if repo is not None:
        yield repo
        return
    own = open_repo(paths)
    try:
        yield own
    finally:
        own.close()


def fetch_usage(
    cfg: Config,
    paths: Paths,
    *,
    source: str,
    cli: ColabCLI | None = None,
    repo: Repository | None = None,
    timeout: float = OPEN_USAGE_TIMEOUT,
) -> dict:
    """Run ``colab usage`` and store a ``colab_balance`` row. Returns ``{"balance","rate","active","at"}``.

    Raises the CLI's ``ColabError`` (``ColabUnavailable`` when the CLI is missing, ``ColabAuthRequired``
    when it needs a login). A failure to store the row is only logged.
    """
    cli = cli or ColabCLI(cfg, paths)
    raw = cli.usage(timeout=timeout)
    usage = {
        "balance": raw.get("balance"),
        "rate": raw.get("rate"),
        "active": raw.get("active"),
        "at": now_iso(),
    }
    try:
        with _db(paths, repo) as db:
            db.add_colab_balance(
                balance=usage["balance"], rate=usage["rate"], active=usage["active"], source=source, at=usage["at"]
            )
    except Exception as e:  # noqa: BLE001 - recording must not fail the caller
        log.warning("could not record the Colab balance: %s", e)
    return usage


def record_usage(
    cfg: Config,
    paths: Paths,
    *,
    source: str,
    cli: ColabCLI | None = None,
    repo: Repository | None = None,
    timeout: float = OPEN_USAGE_TIMEOUT,
) -> dict | None:
    """:func:`fetch_usage`, but any failure is a warning and returns None."""
    try:
        return fetch_usage(cfg, paths, source=source, cli=cli, repo=repo, timeout=timeout)
    except Exception as e:  # noqa: BLE001
        log.warning("could not read Colab usage (%s): %s", source, e)
        return None


def note_vm_open(
    cfg: Config,
    paths: Paths,
    *,
    name: str,
    accelerator: str,
    opened_at: str,
    cli: ColabCLI | None = None,
    repo: Repository | None = None,
    timeout: float = OPEN_USAGE_TIMEOUT,
) -> None:
    """A VM was rented: add its ``colab_vm`` row, then snapshot ``colab usage`` (rate, balance_open)."""
    try:
        with _db(paths, repo) as db:
            db.add_colab_vm(name, accelerator, opened_at)
    except Exception as e:  # noqa: BLE001
        log.warning("could not record Colab VM %s: %s", name, e)
        return
    usage = record_usage(cfg, paths, source="vm_open", cli=cli, repo=repo, timeout=timeout)
    if not usage:
        return
    fields: dict = {}
    if usage.get("balance") is not None:
        fields["balance_open"] = usage["balance"]
    rate = usage.get("rate")
    if rate is not None and rate > 0:
        fields["rate"] = rate
    if fields:
        _update_vm(paths, repo, name, **fields)


def note_vm_gpu(paths: Paths, *, name: str, gpu: str | None, repo: Repository | None = None) -> None:
    if gpu:
        _update_vm(paths, repo, name, gpu=str(gpu)[:100])


def note_vm_close(
    cfg: Config,
    paths: Paths,
    *,
    name: str,
    stopped: bool,
    cli: ColabCLI | None = None,
    repo: Repository | None = None,
    timeout: float = CLOSE_USAGE_TIMEOUT,
) -> None:
    """The VM was stopped (or stopping failed): closed_at + status, then balance_close (only if stopped)."""
    status = "closed" if stopped else "stop_failed"
    if not _update_vm(paths, repo, name, closed_at=now_iso(), status=status):
        return  # never recorded as rented (allocation failed): nothing to close
    if not stopped:
        return
    usage = record_usage(cfg, paths, source="vm_close", cli=cli, repo=repo, timeout=timeout)
    if usage and usage.get("balance") is not None:
        _update_vm(paths, repo, name, balance_close=usage["balance"])


def note_call(
    paths: Paths,
    *,
    vm_name: str,
    session_id: str | None,
    func: str,
    started_at: str,
    seconds: float,
    ok: bool,
    repo: Repository | None = None,
) -> None:
    try:
        with _db(paths, repo) as db:
            db.add_colab_call(
                vm_name=vm_name, session_id=session_id, func=func, started_at=started_at, seconds=seconds, ok=ok
            )
    except Exception as e:  # noqa: BLE001
        log.warning("could not record a Colab call (%s): %s", func, e)


def note_orphans(
    paths: Paths,
    *,
    stopped: list[str],
    on_server: set[str],
    in_use: str | None,
    repo: Repository | None = None,
) -> None:
    """After :func:`~voicevault.colab.session.cleanup_orphans`.

    - VMs it stopped: ``closed_at`` = now, ``status`` = ``orphan_stopped``
    - rows still ``open`` whose VM is neither on the server nor in use by a live process (the VM ended
      without being recorded, e.g. Colab reclaimed it after the runner was killed): ``status`` =
      ``lost`` and ``closed_at`` = the end of its last call (or opened_at), so the estimate stops growing
    """
    try:
        with _db(paths, repo) as db:
            now = now_iso()
            for name in stopped:
                row = db.get_colab_vm(name)
                if row and row["status"] in ("open", "stop_failed"):
                    db.update_colab_vm(name, closed_at=now, status="orphan_stopped")
            for row in db.list_colab_vms(status="open", limit=10_000):
                name = row["name"]
                if name in on_server or name == in_use or name in stopped:
                    continue
                db.update_colab_vm(name, closed_at=_last_activity(db, row), status="lost")
    except Exception as e:  # noqa: BLE001
        log.warning("could not record stopped Colab VMs: %s", e)


def _last_activity(db: Repository, row: dict) -> str:
    end = _parse(row["opened_at"]) or _now(None)
    for c in db.list_colab_calls(vm_names=[row["name"]]):
        start = _parse(c["started_at"])
        if start is not None:
            end = max(end, start + timedelta(seconds=float(c["seconds"] or 0)))
    return to_iso(end)


def _update_vm(paths: Paths, repo: Repository | None, name: str, **fields: object) -> bool:
    try:
        with _db(paths, repo) as db:
            return db.update_colab_vm(name, **fields)
    except Exception as e:  # noqa: BLE001
        log.warning("could not update Colab VM %s: %s", name, e)
        return False


# --- estimates ----------------------------------------------------------------------------------
def vm_rate(cfg: Config, vm: dict) -> tuple[float | None, str | None]:
    """(CU per hour, ``"measured"`` | ``"estimate"``), or (None, None) when unknown."""
    rate = vm.get("rate")
    if rate is not None and rate > 0:
        return float(rate), "measured"
    est = cfg.colab.cu_rate_for(vm.get("accelerator"))
    if est is not None and est > 0:
        return est, "estimate"
    return None, None


class _Titles:
    def __init__(self, repo: Repository) -> None:
        self.repo = repo
        self.cache: dict[str, tuple[str, bool]] = {}

    def get(self, sid: str) -> tuple[str, bool]:
        if sid not in self.cache:
            s = self.repo.get_session(sid)
            if s is None:
                self.cache[sid] = ("削除された録音", False)
            else:
                title = s.title.strip() if s.title and s.title.strip() else "（無題）"
                self.cache[sid] = (title, True)
        return self.cache[sid]


def _yen(cfg: Config, cu: float | None) -> float | None:
    per = cfg.colab.yen_per_cu
    return None if per is None or cu is None else cu * per


def _build_rows(repo: Repository, cfg: Config, vms: list[dict], now: datetime) -> list[dict]:
    """Rows for :func:`vm_rows`. Each row also carries private ``_start``/``_end`` datetimes."""
    calls = repo.list_colab_calls(vm_names=[v["name"] for v in vms])
    by_vm: dict[str, list[dict]] = {}
    for c in calls:
        by_vm.setdefault(c["vm_name"], []).append(c)
    titles = _Titles(repo)
    rows: list[dict] = []
    for vm in vms:
        start = _parse(vm["opened_at"]) or now
        end = _parse(vm["closed_at"]) or now
        end = max(end, start)
        seconds = (end - start).total_seconds()
        rate, source = vm_rate(cfg, vm)
        est = seconds / 3600 * rate if rate is not None else None
        bo, bc = vm.get("balance_open"), vm.get("balance_close")
        measured = bo - bc if bo is not None and bc is not None and bo - bc >= 0 else None
        vm_calls = by_vm.get(vm["name"], [])
        call_total = sum(float(c["seconds"] or 0) for c in vm_calls)
        per_session: dict[str, float] = {}
        for c in vm_calls:
            if c["session_id"]:
                per_session[c["session_id"]] = per_session.get(c["session_id"], 0.0) + float(c["seconds"] or 0)
        sessions = []
        for sid, secs in per_session.items():
            share = secs / call_total if call_total > 0 else 0.0
            title, exists = titles.get(sid)
            cu = est * share if est is not None else None
            sessions.append(
                {
                    "session_id": sid,
                    "title": title,
                    "exists": exists,
                    "seconds": secs,
                    "share": share,
                    "cu": cu,
                    "cu_label": fmt_cu(cu),
                }
            )
        status = vm.get("status") or "open"
        accelerator = vm.get("accelerator") or ""
        rows.append(
            {
                "name": vm["name"],
                "accelerator": accelerator,
                "gpu": vm.get("gpu"),
                "gpu_label": accelerator or vm.get("gpu") or "不明",
                "series": series_key(accelerator),
                "opened_at": vm["opened_at"],
                "closed_at": vm.get("closed_at"),
                "status": status,
                "status_label": VM_STATUS_LABELS.get(status, status),
                "open": status == "open",
                "seconds": seconds,
                "duration_label": fmt_seconds(seconds),
                "rate": rate,
                "rate_source": source,
                "rate_label": fmt_rate(rate),
                "rate_kind": {"measured": "実測", "estimate": "目安"}.get(source or "", "不明"),
                "cu": est,
                "cu_label": fmt_cu(est),
                "yen": _yen(cfg, est),
                "yen_label": fmt_yen(_yen(cfg, est)),
                "balance_open": bo,
                "balance_close": bc,
                "measured_cu": measured,
                "measured_cu_label": fmt_cu(measured),
                "call_seconds": call_total,
                "calls": len(vm_calls),
                "sessions": sessions,
                "_start": start,
                "_end": end,
            }
        )
    return rows


def _public(row: dict) -> dict:
    return {k: v for k, v in row.items() if not k.startswith("_")}


def vm_rows(repo: Repository, cfg: Config, *, since: str | None = None, now: datetime | None = None) -> list[dict]:
    """VMs in use at or after ``since`` (all when None), newest first, with time, rate and estimated CU."""
    now = _now(now)
    return [_public(r) for r in _build_rows(repo, cfg, repo.list_colab_vms(since=since, limit=100_000), now)]


def _cu_in(row: dict, a: datetime, b: datetime) -> tuple[float, float]:
    """(estimated CU, seconds) of the VM's time inside [a, b)."""
    secs = _overlap(row["_start"], row["_end"], a, b)
    if row["cu"] is None or row["seconds"] <= 0:
        return 0.0, secs
    return row["cu"] * secs / row["seconds"], secs


def _measured_rate(repo: Repository, accelerator: str) -> float | None:
    """Latest measured rate of a VM with this accelerator."""
    for vm in repo.list_colab_vms(limit=500):
        if (vm.get("accelerator") or "").upper() == accelerator.upper() and (vm.get("rate") or 0) > 0:
            return float(vm["rate"])
    return None


def _totals(cfg: Config, rows: list[dict], a: datetime, b: datetime) -> dict:
    cu = 0.0
    secs = 0.0
    count = 0
    unknown = 0
    for r in rows:
        c, s = _cu_in(r, a, b)
        if s > 0 or (r["_start"] >= a and r["_start"] < b):
            count += 1
            if r["cu"] is None:
                unknown += 1
        cu += c
        secs += s
    return {
        "cu": cu,
        "cu_label": fmt_cu(cu),
        "yen": _yen(cfg, cu),
        "yen_label": fmt_yen(_yen(cfg, cu)),
        "seconds": secs,
        "duration_label": fmt_seconds(secs),
        "vms": count,
        "unknown_rate": unknown,
        "from": to_iso(a),
    }


def usage_summary(repo: Repository, cfg: Config, *, days: int = 30, now: datetime | None = None) -> dict:
    """Everything the usage page and ``voicevault colab usage`` show (JSON-serializable)."""
    now = _now(now)
    days = max(1, min(int(days), 366))
    today = now.date()
    first_day = today - timedelta(days=days - 1)
    window_start = _midnight(first_day)
    month_start = _midnight(today.replace(day=1))
    since = min(window_start, month_start)
    rows = _build_rows(repo, cfg, repo.list_colab_vms(since=to_iso(since), limit=100_000), now)
    window_rows = [r for r in rows if r["_end"] >= window_start or r["open"]]

    # daily estimated CU, split by GPU (a VM that spans midnight is split by time)
    daily: list[dict] = []
    index: dict[date, dict] = {}
    for i in range(days):
        d = first_day + timedelta(days=i)
        entry = {"date": d.isoformat(), "label": f"{d.month}/{d.day}", "total": 0.0, "by_gpu": {}}
        daily.append(entry)
        index[d] = entry
    present: set[str] = set()
    for r in window_rows:
        if r["cu"] is None or r["seconds"] <= 0:
            continue
        d = max(r["_start"].date(), first_day)
        while d <= r["_end"].date() and d <= today:
            c, _ = _cu_in(r, _midnight(d), _midnight(d + timedelta(days=1)))
            if c > 0 and d in index:
                e = index[d]
                e["by_gpu"][r["series"]] = e["by_gpu"].get(r["series"], 0.0) + c
                e["total"] += c
                present.add(r["series"])
            d += timedelta(days=1)
    series = [s for s in (*SERIES, OTHER) if s in present]

    # per recording (VMs in the window)
    per_session: dict[str, dict] = {}
    for r in window_rows:
        for s in r["sessions"]:
            e = per_session.setdefault(
                s["session_id"],
                {
                    "session_id": s["session_id"],
                    "title": s["title"],
                    "exists": s["exists"],
                    "seconds": 0.0,
                    "cu": 0.0,
                    "unknown_rate": False,
                    "gpus": [],
                    "last_at": r["opened_at"],
                },
            )
            e["seconds"] += s["seconds"]
            if s["cu"] is None:
                e["unknown_rate"] = True
            else:
                e["cu"] += s["cu"]
            if r["gpu_label"] not in e["gpus"]:
                e["gpus"].append(r["gpu_label"])
    sessions = sorted(per_session.values(), key=lambda e: (-e["cu"], -e["seconds"]))
    for e in sessions:
        e["duration_label"] = fmt_seconds(e["seconds"])
        e["cu_label"] = fmt_cu(e["cu"])
        e["yen"] = _yen(cfg, e["cu"])
        e["yen_label"] = fmt_yen(e["yen"])
        e["gpu_label"] = "・".join(e["gpus"])

    balances = repo.list_colab_balance(limit=1)
    balance = balances[0] if balances else None
    remaining = []
    if balance and balance.get("balance") is not None:
        for gpu in REMAINING_GPUS:
            rate = _measured_rate(repo, gpu)
            kind = "実測"
            if rate is None:
                rate, kind = cfg.colab.cu_rate_for(gpu), "目安"
            if rate:
                hours = max(0.0, float(balance["balance"])) / rate
                remaining.append(
                    {
                        "gpu": gpu,
                        "rate": rate,
                        "rate_kind": kind,
                        "rate_label": fmt_rate(rate),
                        "hours": hours,
                        "label": f"約 {hours:,.0f} 時間" if hours >= 10 else f"約 {hours:.1f} 時間",
                    }
                )

    open_rows = [r for r in rows if r["open"]]
    return {
        "generated_at": to_iso(now),
        "days": days,
        "balance": balance,
        "remaining": remaining,
        "month": _totals(cfg, rows, month_start, now + timedelta(seconds=1)),
        "period": _totals(cfg, rows, window_start, now + timedelta(seconds=1)),
        "running": {
            "count": len(open_rows),
            "vms": [_public(r) for r in open_rows],
            "rate": sum(r["rate"] or 0 for r in open_rows),
        },
        "daily": daily,
        "max_daily": max((e["total"] for e in daily), default=0.0),
        "series": series,
        "vms": [_public(r) for r in window_rows],
        "sessions": sessions,
        "cu_rates": dict(cfg.colab.cu_rates),
        "yen_per_cu": cfg.colab.yen_per_cu,
        "has_history": bool(rows) or bool(repo.list_colab_vms(limit=1)),
        "empty": not rows and balance is None and not repo.list_colab_vms(limit=1),
    }


def session_usage(repo: Repository, cfg: Config, session_id: str, *, now: datetime | None = None) -> dict | None:
    """Colab usage of one recording (for the session page), or None if it never used Colab."""
    calls = repo.list_colab_calls(session_id=session_id)
    if not calls:
        return None
    names: list[str] = []
    for c in calls:
        if c["vm_name"] not in names:
            names.append(c["vm_name"])
    vms = [vm for vm in (repo.get_colab_vm(n) for n in names) if vm is not None]
    rows = _build_rows(repo, cfg, vms, _now(now))
    seconds = sum(float(c["seconds"] or 0) for c in calls)
    cu = 0.0
    kinds: set[str] = set()
    unknown = len(vms) < len(names)
    gpus: list[str] = []
    for r in rows:
        for s in r["sessions"]:
            if s["session_id"] != session_id:
                continue
            if s["cu"] is None:
                unknown = True
            else:
                cu += s["cu"]
            kinds.add(r["rate_kind"])
        if r["gpu_label"] not in gpus:
            gpus.append(r["gpu_label"])
    if kinds == {"実測"}:
        rate_kind = "実測のレート"
    elif "実測" in kinds:
        rate_kind = "一部は目安のレート"
    else:
        rate_kind = "目安のレート"
    return {
        "seconds": seconds,
        "duration_label": fmt_seconds(seconds),
        "cu": cu,
        "cu_label": fmt_cu(cu),
        "yen": _yen(cfg, cu),
        "yen_label": fmt_yen(_yen(cfg, cu)),
        "gpus": gpus,
        "gpu_label": "・".join(gpus) or "不明",
        "vms": len(names),
        "calls": len(calls),
        "failed_calls": sum(1 for c in calls if not c["ok"]),
        "open": any(r["open"] for r in rows),
        "rate_kind": rate_kind,
        "unknown_rate": unknown,
    }
