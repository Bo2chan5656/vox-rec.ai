"""Colab usage page and API (owner: U; design §15).

- ``GET /colab``: the 「Colab の使用量」 page (server-rendered; ``static/colab.js`` fetches the live balance)
- ``GET /api/colab/usage?days=30``: :func:`voicevault.colab.usage.usage_summary`
- ``POST /api/colab/usage/refresh?days=30``: runs ``colab usage`` (in a worker thread: a sync handler),
  records a ``colab_balance`` row (source ``ui``) and returns the usage and the updated summary.
  A CLI problem is part of a 200 response (``ok: false``) so the page can show it inline.
"""

from __future__ import annotations

from fastapi import APIRouter, Query, Request
from fastapi.responses import HTMLResponse

from voicevault.colab.cli import ColabCLI
from voicevault.colab.errors import ColabAuthRequired, ColabError
from voicevault.colab.usage import OTHER, SERIES, fetch_usage, fmt_cu, usage_summary
from voicevault.web.deps import cfg_of, log, open_db, paths_of

router = APIRouter()

DEFAULT_DAYS = 30
REFRESH_TIMEOUT = 30.0

MSG_MISSING = (
    "Colab CLI（colab）が見つからないため、残高を取得できませんでした。"
    "使うには uv tool install google-colab-cli でインストールしてください。下の記録はこれまでの分です。"
)
MSG_AUTH = (
    "Colab CLI にログインしていないため、残高を取得できませんでした。"
    "ターミナルで colab usage を実行してログインしてから、「更新」を押してください。"
)

# chart geometry (SVG user units; the SVG scales to the card width)
CHART_W = 720
CHART_H = 250
PAD_L, PAD_R, PAD_T, PAD_B = 46, 8, 26, 28
BAR_MAX = 24
GAP = 2
SERIES_CLASS = {name: f"s{i + 1}" for i, name in enumerate((*SERIES, OTHER))}


def _days(days: int) -> int:
    return max(1, min(int(days), 366))


def _nice_step(raw: float) -> float:
    if raw <= 0:
        return 1.0
    exp = 10 ** _floor_log10(raw)
    for m in (1, 2, 2.5, 5, 10):
        if raw <= m * exp:
            return m * exp
    return 10 * exp


def _floor_log10(x: float) -> int:
    n = 0
    while x >= 10:
        x /= 10
        n += 1
    while x < 1:
        x *= 10
        n -= 1
    return n


def _tick_label(v: float) -> str:
    return f"{v:,.0f}" if v >= 10 or float(v).is_integer() else f"{v:g}"


def _top_rounded(x: float, y: float, w: float, h: float, r: float) -> str:
    """Path of a rect whose top corners are rounded (data end) and bottom is square (baseline side)."""
    r = max(0.0, min(r, w / 2, h))
    return (
        f"M{x:.2f},{y + h:.2f}V{y + r:.2f}A{r:.2f},{r:.2f} 0 0 1 {x + r:.2f},{y:.2f}"
        f"H{x + w - r:.2f}A{r:.2f},{r:.2f} 0 0 1 {x + w:.2f},{y + r:.2f}V{y + h:.2f}Z"
    )


def chart_model(summary: dict) -> dict:
    """Geometry of the daily stacked-column chart (estimated CU per day, split by GPU)."""
    daily = summary["daily"]
    series = summary["series"]
    n = max(1, len(daily))
    plot_w = CHART_W - PAD_L - PAD_R
    plot_h = CHART_H - PAD_T - PAD_B
    peak = max((d["total"] for d in daily), default=0.0)
    step = _nice_step(peak / 4 if peak > 0 else 0.25)
    top = step * max(1, -(-peak // step)) if peak > 0 else step * 4
    ticks = []
    v = 0.0
    while v <= top + 1e-9:
        ticks.append({"y": PAD_T + plot_h - v / top * plot_h, "label": _tick_label(round(v, 6))})
        v += step
    band = plot_w / n
    bar_w = min(BAR_MAX, band * 0.62)
    base = PAD_T + plot_h
    days = []
    last = n - 1
    for i, d in enumerate(daily):
        x0 = PAD_L + i * band
        bx = x0 + (band - bar_w) / 2
        segs = []
        y = base
        stack = [(s, d["by_gpu"].get(s, 0.0)) for s in series if d["by_gpu"].get(s, 0.0) > 0]
        for k, (s, val) in enumerate(stack):
            h = val / top * plot_h
            seg_top = y - h
            draw_h = h - (GAP if k > 0 else 0)  # 2px surface gap below every segment but the first
            if draw_h >= 0.5:
                is_top = k == len(stack) - 1
                segs.append(
                    {
                        "cls": SERIES_CLASS.get(s, "s4"),
                        "path": _top_rounded(bx, seg_top, bar_w, draw_h, 4 if is_top else 0),
                    }
                )
            y = seg_top
        parts = "、".join(f"{s} {fmt_cu(val)}" for s, val in stack)
        label = f"{d['label']}：{fmt_cu(d['total'])} CU" + (f"（{parts}）" if len(stack) > 1 else "")
        if not stack:
            label = f"{d['label']}：使用なし"
        days.append(
            {
                "i": i,
                "x0": x0,
                "band": band,
                "segs": segs,
                "label": label,
                "show_x": (last - i) % 7 == 0,
                "cx": x0 + band / 2,
            }
        )
    return {
        "w": CHART_W,
        "h": CHART_H,
        "pad_l": PAD_L,
        "pad_t": PAD_T,
        "plot_w": plot_w,
        "plot_h": plot_h,
        "base": base,
        "ticks": ticks,
        "days": days,
        "legend": [{"name": s, "cls": SERIES_CLASS.get(s, "s4")} for s in series],
    }


def _summary(request: Request, days: int) -> dict:
    with open_db(request) as repo:
        return usage_summary(repo, cfg_of(request), days=_days(days))


@router.get("/colab", response_class=HTMLResponse)
def colab_page(request: Request, days: int = Query(DEFAULT_DAYS, ge=1, le=366)):
    summary = _summary(request, days)
    context = {"nav": "colab", "summary": summary, "chart": chart_model(summary)}
    return request.app.state.templates.TemplateResponse(request, "colab_usage.html", context)


@router.get("/api/colab/usage")
def get_usage(request: Request, days: int = Query(DEFAULT_DAYS, ge=1, le=366)) -> dict:
    return _summary(request, days)


@router.post("/api/colab/usage/refresh")
def refresh_usage(request: Request, days: int = Query(DEFAULT_DAYS, ge=1, le=366)) -> dict:
    """Sync handler: FastAPI runs it in its thread pool, so the CLI call does not block the server."""
    cfg = cfg_of(request)
    paths = paths_of(request)
    cli = ColabCLI(cfg, paths)
    usage = None
    error = None
    if cli.binary() is None:
        error = {"kind": "missing", "message": MSG_MISSING}
    else:
        try:
            with open_db(request) as repo:
                usage = fetch_usage(cfg, paths, source="ui", cli=cli, repo=repo, timeout=REFRESH_TIMEOUT)
        except ColabAuthRequired:
            error = {"kind": "auth", "message": MSG_AUTH}
        except ColabError as e:
            error = {"kind": "error", "message": f"残高を取得できませんでした: {e}"}
        except Exception:  # noqa: BLE001 - the page stays useful
            log.exception("colab usage refresh failed")
            error = {"kind": "error", "message": "残高を取得できませんでした（内部エラー）。"}
    return {"ok": error is None, "usage": usage, "error": error, "summary": _summary(request, days)}
