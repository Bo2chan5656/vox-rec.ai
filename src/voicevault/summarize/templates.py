"""Summary templates: bundled (data/templates) + user (summary.templates_dir) (owner: D2; design §9).

File format is documented in the comment at the top of every ``data/templates/*.md``: optional HTML
comment, front matter (``name``/``title``/``description``) and sections ``=== system ===``,
``=== structure ===``, ``=== single ===``, ``=== map ===``, ``=== reduce ===``.
A user template with the same name overrides the bundled one.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from voicevault.paths import atomic_write_text

if TYPE_CHECKING:
    from voicevault.config import Config

log = logging.getLogger("voicevault.summarize.templates")

BUILTIN_DIR = Path(__file__).resolve().parents[1] / "data" / "templates"

SECTIONS = ("system", "structure", "single", "map", "reduce")
_REQUIRED = ("system", "single", "map", "reduce")

_COMMENT_RE = re.compile(r"\A\s*(?:<!--.*?-->\s*)+", re.S)
_FRONT_RE = re.compile(r"\A---[ \t]*\n(.*?)\n---[ \t]*(?:\n|\Z)", re.S)
_MARKER_RE = re.compile(r"^===[ \t]*([A-Za-z_]+)[ \t]*===[ \t]*$", re.M)
_PLACEHOLDER_RE = re.compile(r"\{(\w+)\}")

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,49}$")
MAX_SECTION_CHARS = 20000
MAX_TITLE_CHARS = 100
MAX_DESCRIPTION_CHARS = 300
KNOWN_PLACEHOLDERS = ("transcript", "notes", "date", "duration", "speakers", "part", "structure")
TemplateKind = Literal["builtin", "user", "override"]


@dataclass
class TemplateInfo:
    name: str
    title: str
    description: str
    path: Path | None


@dataclass
class Template:
    name: str
    title: str
    description: str
    path: Path | None
    system: str
    structure: str
    single: str
    map: str
    reduce: str

    def info(self) -> TemplateInfo:
        return TemplateInfo(self.name, self.title, self.description, self.path)


class TemplateError(ValueError):
    """A template file is malformed (message is Japanese)."""


class TemplateConflictError(TemplateError):
    """Saving would collide with an existing template or file (message is Japanese)."""


class TemplateNotFoundError(LookupError):
    """No template with that name (message is Japanese and lists the available names)."""


def render(text: str, values: dict[str, str]) -> str:
    """Replace ``{key}`` placeholders in a single pass; unknown placeholders stay as they are.

    A single pass means a value that itself contains ``{transcript}`` is never expanded again.
    """
    return _PLACEHOLDER_RE.sub(lambda m: values.get(m.group(1), m.group(0)), text)


def _unquote(value: str) -> str:
    """Remove one pair of matching surrounding quotes (a lone leading/trailing quote is dropped as before)."""
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        return value[1:-1]
    return value.strip("\"'")


def parse_template(text: str, *, default_name: str, path: Path | None = None) -> Template:
    """Parse template file text. Raises :class:`TemplateError` when required sections are missing."""
    text = text.replace("\r\n", "\n")
    text = _COMMENT_RE.sub("", text, count=1)
    meta: dict[str, str] = {}
    m = _FRONT_RE.match(text.lstrip("\n"))
    if m:
        for line in m.group(1).splitlines():
            line = line.strip()
            if not line or line.startswith("#") or ":" not in line:
                continue
            key, _, value = line.partition(":")
            meta[key.strip()] = _unquote(value.strip())
        text = text.lstrip("\n")[m.end() :]

    sections: dict[str, str] = {}
    marks = list(_MARKER_RE.finditer(text))
    for i, mk in enumerate(marks):
        end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
        name = mk.group(1).lower()
        if name in SECTIONS:
            sections[name] = text[mk.end() : end].strip("\n").strip()
    missing = [s for s in _REQUIRED if not sections.get(s)]
    if missing:
        where = f"（{path}）" if path else ""
        raise TemplateError(f"テンプレートに必要なセクションがありません{where}: {', '.join(missing)}")
    name = meta.get("name") or default_name
    return Template(
        name=name,
        title=meta.get("title") or name,
        description=meta.get("description", ""),
        path=path,
        system=sections["system"],
        structure=sections.get("structure", ""),
        single=sections["single"],
        map=sections["map"],
        reduce=sections["reduce"],
    )


def _scan_dir(directory: Path) -> dict[str, Template]:
    found: dict[str, Template] = {}
    if not directory.is_dir():
        return found
    for p in sorted(directory.glob("*.md")):
        try:
            tpl = parse_template(p.read_text(encoding="utf-8"), default_name=p.stem, path=p)
        except (TemplateError, OSError, UnicodeDecodeError) as e:
            log.warning("skipping template %s: %s", p, e)
            continue
        found[tpl.name] = tpl
    return found


def _all_templates(cfg: Config) -> dict[str, Template]:
    found = _scan_dir(BUILTIN_DIR)
    found.update(_scan_dir(Path(cfg.summary.templates_dir).expanduser()))  # user files override by name
    return found


def list_templates(cfg: Config) -> list[TemplateInfo]:
    """Bundled templates (general, meeting, lecture, 1on1 first) plus user templates, by name."""
    found = _all_templates(cfg)
    order = {n: i for i, n in enumerate(("general", "meeting", "lecture", "1on1"))}
    names = sorted(found, key=lambda n: (order.get(n, len(order)), n))
    return [found[n].info() for n in names]


def is_builtin(info: TemplateInfo) -> bool:
    return info.path is not None and info.path.parent == BUILTIN_DIR


def load_template(cfg: Config, name: str) -> Template:
    """Load a template by name (user directory first, then bundled)."""
    found = _all_templates(cfg)
    if name not in found:
        available = ", ".join(found) or "なし"
        raise TemplateNotFoundError(
            f"テンプレート「{name}」が見つかりません。使えるテンプレート: {available}"
            "（`voicevault templates list` で一覧できます）"
        )
    return found[name]


# --------------------------------------------------------------------------- editing (design §16)
_SECTION_LABELS = {
    "system": "system（共通の指示）",
    "structure": "structure（出力の構成）",
    "single": "single（1回で要約）",
    "map": "map（パートごとのメモ）",
    "reduce": "reduce（メモをまとめる）",
}
_HEADER = """<!--
VoiceVault summary template (edited in the web UI).
File format and placeholders: see the bundled templates in the voicevault package (data/templates/*.md).
Sections: === system ===, === structure ===, === single ===, === map ===, === reduce ===
-->
"""


def validate_name(name: str) -> str:
    """The template name (whitespace stripped) or :class:`TemplateError`."""
    name = (name or "").strip()
    if not NAME_RE.match(name):
        raise TemplateError(
            "テンプレート名は、半角の小文字英数字・ハイフン(-)・アンダースコア(_)だけで、"
            "先頭は英数字、50文字までにしてください。"
        )
    return name


def user_templates_dir(cfg: Config) -> Path:
    return Path(cfg.summary.templates_dir).expanduser()


def builtin_template(name: str) -> Template | None:
    return _scan_dir(BUILTIN_DIR).get(name)


def _user_template(cfg: Config, name: str) -> Template | None:
    return _scan_dir(user_templates_dir(cfg)).get(name)


def template_kind(cfg: Config, name: str) -> TemplateKind:
    """``builtin`` (bundled only), ``user`` (user file only) or ``override`` (user file with a bundled name)."""
    in_builtin = name in _scan_dir(BUILTIN_DIR)
    in_user = name in _scan_dir(user_templates_dir(cfg))
    if in_builtin and in_user:
        return "override"
    if in_user:
        return "user"
    if in_builtin:
        return "builtin"
    load_template(cfg, name)  # raises TemplateNotFoundError (lists the names)
    raise TemplateNotFoundError(f"テンプレート「{name}」が見つかりません。")


def template_kinds(cfg: Config) -> dict[str, TemplateKind]:
    """Kind of every available template, keyed by name."""
    builtin = set(_scan_dir(BUILTIN_DIR))
    user = set(_scan_dir(user_templates_dir(cfg)))
    kinds: dict[str, TemplateKind] = {}
    for n in builtin | user:
        kinds[n] = "override" if n in builtin and n in user else ("user" if n in user else "builtin")
    return kinds


def _one_line(value: str, label: str, limit: int) -> str:
    value = (value or "").strip()
    if "\n" in value or "\r" in value:
        raise TemplateError(f"{label}は1行で入力してください。")
    if len(value) > limit:
        raise TemplateError(f"{label}は{limit}文字以内にしてください（いま{len(value)}文字）。")
    return value


def normalize_template(tpl: Template) -> Template:
    """Trim/normalise the fields and validate them (raises :class:`TemplateError` with a Japanese message)."""
    name = validate_name(tpl.name)
    title = _one_line(tpl.title, "タイトル", MAX_TITLE_CHARS) or name
    description = _one_line(tpl.description, "説明", MAX_DESCRIPTION_CHARS)
    bodies: dict[str, str] = {}
    for sec in SECTIONS:
        body = (getattr(tpl, sec) or "").replace("\r\n", "\n").replace("\r", "\n").strip()
        label = _SECTION_LABELS[sec]
        if sec in _REQUIRED and not body:
            raise TemplateError(f"「{label}」が空です。入力してください。")
        if len(body) > MAX_SECTION_CHARS:
            raise TemplateError(f"「{label}」は{MAX_SECTION_CHARS}文字以内にしてください（いま{len(body)}文字）。")
        m = _MARKER_RE.search(body)
        if m:
            raise TemplateError(
                f"「{label}」に、セクションの区切りと同じ形の行（{m.group(0).strip()}）があります。"
                "この行は書き換えるか削除してください。"
            )
        bodies[sec] = body
    return replace(tpl, name=name, title=title, description=description, **bodies)


def _front_value(value: str) -> str:
    if value and (value[0] in "\"'" or value[-1] in "\"'"):
        return f'"{value}"'
    return value


def serialize_template(tpl: Template) -> str:
    """File text for ``tpl`` (``parse_template`` reads it back to the same content; no validation here)."""
    parts = [_HEADER, "---\n", f"name: {tpl.name}\n", f"title: {_front_value(tpl.title)}\n"]
    parts.append(f"description: {_front_value(tpl.description)}\n---\n")
    for sec in SECTIONS:
        body = (getattr(tpl, sec) or "").strip()
        if sec == "structure" and not body:
            continue
        parts.append(f"\n=== {sec} ===\n{body}\n")
    return "".join(parts)


def template_warnings(tpl: Template) -> list[str]:
    """Non-fatal hints about the prompts (never block saving)."""
    out: list[str] = []

    def uses(section: str, key: str) -> bool:
        return any(m.group(1) == key for m in _PLACEHOLDER_RE.finditer(getattr(tpl, section) or ""))

    if not uses("single", "transcript"):
        out.append("single に {transcript} がありません。文字起こしが要約に渡りません。")
    if not uses("map", "transcript"):
        out.append("map に {transcript} がありません。長い録音のパートが要約に渡りません。")
    if not uses("reduce", "notes"):
        out.append("reduce に {notes} がありません。各パートのメモがまとめに渡りません。")
    structure_used = any(uses(s, "structure") for s in SECTIONS if s != "structure")
    if structure_used and not (tpl.structure or "").strip():
        out.append("{structure} を使っていますが、structure が空です。")
    if (tpl.structure or "").strip() and not structure_used:
        out.append("structure に書いた内容は、{structure} がないとどこにも入りません。")
    unknown: list[str] = []
    for sec in SECTIONS:
        for m in _PLACEHOLDER_RE.finditer(getattr(tpl, sec) or ""):
            if m.group(1) not in KNOWN_PLACEHOLDERS and m.group(1) not in unknown:
                unknown.append(m.group(1))
    for key in unknown:
        out.append("{" + key + "} は使えないプレースホルダーです。そのまま文字として送られます。")
    return out


def _checked(tpl: Template) -> tuple[Template, str]:
    """Normalised template and its file text, verified by a parse round trip."""
    tpl = normalize_template(tpl)
    text = serialize_template(tpl)
    back = parse_template(text, default_name=tpl.name)  # TemplateError on a malformed result
    if any(getattr(back, f) != getattr(tpl, f) for f in ("name", "title", "description", *SECTIONS)):
        raise TemplateError("この内容はファイルに保存すると元に戻らないため、保存できません。")
    return tpl, text


def save_user_template(cfg: Config, tpl: Template, *, create: bool) -> Path:
    """Write ``tpl`` to the user directory atomically and return the file path.

    ``create=True`` refuses a name that already exists (bundled or user). With ``create=False`` the
    template must exist; if a user file already defines it, that file is rewritten, otherwise (an
    edited bundled template) ``<name>.md`` is created, which then overrides the bundled one.
    """
    tpl, text = _checked(tpl)
    directory = user_templates_dir(cfg)
    existing = _user_template(cfg, tpl.name)
    in_builtin = tpl.name in _scan_dir(BUILTIN_DIR)
    if create and (existing or in_builtin):
        raise TemplateConflictError(f"テンプレート「{tpl.name}」はすでにあります。別の名前にしてください。")
    if not create and not existing and not in_builtin:
        raise TemplateNotFoundError(f"テンプレート「{tpl.name}」が見つかりません。")
    if existing and existing.path is not None:
        target = existing.path
    else:
        target = directory / f"{tpl.name}.md"
        if target.exists():
            raise TemplateConflictError(
                f"{target.name} という別の内容のファイルがすでにあります。"
                "ファイルを移動するか、別の名前にしてください。"
            )
    directory.mkdir(parents=True, exist_ok=True)
    atomic_write_text(target, text)
    return target


def delete_user_template(cfg: Config, name: str) -> Path:
    """Delete the user file that defines ``name`` (for an override this restores the bundled one)."""
    existing = _user_template(cfg, name)
    if existing is None or existing.path is None:
        if name in _scan_dir(BUILTIN_DIR):
            raise TemplateError(f"同梱のテンプレート「{name}」は削除できません。")
        raise TemplateNotFoundError(f"テンプレート「{name}」が見つかりません。")
    existing.path.unlink()
    return existing.path
