"""Summary template editor: pages and API (owner: T; design §16)."""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ValidationError

from voicevault.config import Config, set_config_value
from voicevault.summarize import templates as T
from voicevault.web.deps import cfg_of

log = logging.getLogger("voicevault.web.template_editor")
router = APIRouter()

KIND_LABELS = {"builtin": "同梱", "user": "ユーザー", "override": "同梱を上書き"}


class TemplateBody(BaseModel):
    name: str | None = None
    title: str = ""
    description: str = ""
    system: str = ""
    structure: str = ""
    single: str = ""
    map: str = ""
    reduce: str = ""

    def to_template(self, name: str) -> T.Template:
        return T.Template(
            name=name,
            title=self.title,
            description=self.description,
            path=None,
            system=self.system,
            structure=self.structure,
            single=self.single,
            map=self.map,
            reduce=self.reduce,
        )


def _fields(tpl: T.Template) -> dict:
    return {
        "name": tpl.name,
        "title": tpl.title,
        "description": tpl.description,
        **{s: getattr(tpl, s) for s in T.SECTIONS},
    }


def _detail(cfg: Config, tpl: T.Template, *, with_builtin: bool = False) -> dict:
    kind = T.template_kind(cfg, tpl.name)
    out = {
        **_fields(tpl),
        "kind": kind,
        "kind_label": KIND_LABELS[kind],
        "is_default": tpl.name == cfg.summary.default_template,
        "path": str(tpl.path) if tpl.path else None,
        "warnings": T.template_warnings(tpl),
    }
    if with_builtin and kind == "override":
        b = T.builtin_template(tpl.name)
        out["builtin"] = _fields(b) if b else None
    return out


def _load(cfg: Config, name: str) -> T.Template:
    try:
        return T.load_template(cfg, name)
    except T.TemplateNotFoundError:
        raise HTTPException(404, f"テンプレート「{name}」が見つかりません。") from None


def _save(cfg: Config, tpl: T.Template, *, create: bool) -> T.Template:
    try:
        T.save_user_template(cfg, tpl, create=create)
    except T.TemplateConflictError as e:
        raise HTTPException(409, str(e)) from None
    except T.TemplateNotFoundError as e:
        raise HTTPException(404, str(e)) from None
    except T.TemplateError as e:
        raise HTTPException(400, str(e)) from None
    except OSError as e:
        log.exception("saving template %s failed", tpl.name)
        raise HTTPException(500, f"テンプレートを保存できませんでした: {e}") from None
    return _load(cfg, tpl.name.strip())


# --------------------------------------------------------------------------- API
@router.get("/api/templates")
def list_templates(request: Request) -> dict:
    cfg = cfg_of(request)
    items = T.list_templates(cfg)  # NotImplementedError -> 501 (app handler)
    kinds = T.template_kinds(cfg)
    default = cfg.summary.default_template
    return {
        "templates": [
            {
                "name": t.name,
                "title": t.title,
                "description": t.description,
                "kind": kinds.get(t.name, "user"),
                "is_default": t.name == default,
            }
            for t in items
        ],
        "default": default,
        "dir": str(T.user_templates_dir(cfg)),
    }


@router.get("/api/templates/{name}")
def get_template(request: Request, name: str) -> dict:
    cfg = cfg_of(request)
    return _detail(cfg, _load(cfg, name), with_builtin=True)


@router.post("/api/templates", status_code=201)
def create_template(request: Request, body: TemplateBody) -> dict:
    cfg = cfg_of(request)
    try:
        name = T.validate_name(body.name or "")
    except T.TemplateError as e:
        raise HTTPException(400, str(e)) from None
    saved = _save(cfg, body.to_template(name), create=True)
    detail = _detail(cfg, saved)
    return {"ok": True, "template": detail, "warnings": detail["warnings"]}


@router.put("/api/templates/{name}")
def update_template(request: Request, name: str, body: TemplateBody) -> dict:
    cfg = cfg_of(request)
    if body.name is not None and body.name.strip() != name:
        raise HTTPException(
            400, "テンプレート名は変更できません。名前を変えたいときは、複製してから元を削除してください。"
        )
    saved = _save(cfg, body.to_template(name), create=False)
    detail = _detail(cfg, saved)
    return {"ok": True, "template": detail, "warnings": detail["warnings"]}


@router.delete("/api/templates/{name}")
def delete_template(request: Request, name: str) -> dict:
    cfg = cfg_of(request)
    tpl = _load(cfg, name)
    kind = T.template_kind(cfg, name)
    if name == cfg.summary.default_template:
        raise HTTPException(
            409, f"「{tpl.title}」は既定のテンプレートなので削除できません。先に別のテンプレートを既定にしてください。"
        )
    if kind == "builtin":
        raise HTTPException(400, f"同梱のテンプレート「{tpl.title}」は削除できません。")
    try:
        T.delete_user_template(cfg, name)
    except T.TemplateNotFoundError as e:
        raise HTTPException(404, str(e)) from None
    except T.TemplateError as e:
        raise HTTPException(400, str(e)) from None
    except OSError as e:
        log.exception("deleting template %s failed", name)
        raise HTTPException(500, f"テンプレートを削除できませんでした: {e}") from None
    return {"ok": True, "restored_builtin": kind == "override"}


@router.post("/api/templates/{name}/default")
def set_default_template(request: Request, name: str) -> dict:
    cfg = cfg_of(request)
    _load(cfg, name)
    try:
        set_config_value("summary.default_template", name, path=cfg.source_path)
    except ValidationError:
        raise HTTPException(400, "既定のテンプレートに設定できませんでした。") from None
    except OSError as e:
        log.exception("writing config failed")
        raise HTTPException(500, f"設定ファイルを更新できませんでした: {e}") from None
    cfg.summary.default_template = name  # the running app picks it up without a restart
    return {"ok": True, "default": name}


# --------------------------------------------------------------------------- pages
@router.get("/templates", response_class=HTMLResponse)
def templates_page(request: Request):
    cfg = cfg_of(request)
    kinds = T.template_kinds(cfg)
    items = [
        {
            "name": t.name,
            "title": t.title or t.name,
            "description": t.description,
            "kind": kinds.get(t.name, "user"),
            "kind_label": KIND_LABELS[kinds.get(t.name, "user")],
            "is_default": t.name == cfg.summary.default_template,
        }
        for t in T.list_templates(cfg)
    ]
    context = {"templates": items, "templates_dir": str(T.user_templates_dir(cfg))}
    return request.app.state.templates.TemplateResponse(request, "templates_list.html", context)


@router.get("/templates/new", response_class=HTMLResponse)
def new_template_page(request: Request):
    # ``from`` is a Python keyword, so read it from the query string directly
    source_name = request.query_params.get("from")
    cfg = cfg_of(request)
    form = {
        "name": "",
        "title": "",
        "description": "",
        "system": "",
        "structure": "",
        "single": "",
        "map": "",
        "reduce": "",
    }
    copy_of = None
    if source_name:
        src = _load(cfg, source_name)
        form = _fields(src)
        form["title"] = f"{src.title}のコピー"[: T.MAX_TITLE_CHARS]
        candidate = f"{src.name}-copy"
        existing = {t.name for t in T.list_templates(cfg)}
        form["name"] = candidate if T.NAME_RE.match(candidate) and candidate not in existing else ""
        copy_of = {"name": src.name, "title": src.title}
    context = {"mode": "new", "form": form, "copy_of": copy_of, **_page_common(cfg)}
    return request.app.state.templates.TemplateResponse(request, "template_edit.html", context)


@router.get("/templates/{name}/edit", response_class=HTMLResponse)
def edit_template_page(request: Request, name: str):
    cfg = cfg_of(request)
    if not T.NAME_RE.match(name):
        raise HTTPException(404, "テンプレートが見つかりません。")
    tpl = _load(cfg, name)
    detail = _detail(cfg, tpl)
    context = {"mode": "edit", "form": _fields(tpl), "detail": detail, **_page_common(cfg)}
    return request.app.state.templates.TemplateResponse(request, "template_edit.html", context)


def _page_common(cfg: Config) -> dict:
    return {
        "templates_dir": str(T.user_templates_dir(cfg)),
        "max_section": T.MAX_SECTION_CHARS,
        "max_title": T.MAX_TITLE_CHARS,
        "max_description": T.MAX_DESCRIPTION_CHARS,
        "placeholders": [
            ("{transcript}", "文字起こし。「[HH:MM:SS] 話者: 発言」の行（single・map で使います）"),
            ("{notes}", "各パートのメモをつなげたもの（reduce で使います）"),
            ("{date}", "録音した日"),
            ("{duration}", "録音の長さ"),
            ("{speakers}", "話者の名前"),
            ("{part}", "パートの番号。たとえば 2/5（map で使います）"),
            ("{structure}", "structure に書いた出力の構成が入ります"),
        ],
    }
