"""Device profiles (IN-02): which mounted volumes are a TX and how to read their files.

Built-in profiles live in ``voicevault/data/devices/*.yaml``; the user's ``input.profiles_dir/*.yaml``
are deep-merged over them by ``id`` (so a user file can override a single key). The format is
documented in the built-in YAML (requirements §13.3 plus ``max_depth``, ``filename_regex``,
``orig_variants``). Everything except ``id`` is optional and has a permissive default.
"""

from __future__ import annotations

import copy
import logging
import re
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ruamel.yaml import YAML

if TYPE_CHECKING:
    from voicevault.config import Config

log = logging.getLogger("voicevault.ingest.profiles")

AUDIO_EXTENSIONS = (".wav", ".flac", ".m4a", ".mp3", ".aac", ".ogg", ".opus", ".webm", ".mp4")
GENERIC_ID = "generic"

_DATE_TIME_RE = r"(?P<date>\d{8})[_-]?(?P<time>\d{6})"


@dataclass
class DeviceProfile:
    id: str
    name: str = ""
    volume_name_regex: re.Pattern[str] = field(default_factory=lambda: re.compile(".*", re.IGNORECASE))
    glob: str = "**/*.wav"
    max_depth: int = 4
    filename_regex: re.Pattern[str] | None = None
    orig_variants: tuple[str, ...] = ("orig",)
    timestamp_source: str = "filename"  # filename | bext
    timestamp_regex: re.Pattern[str] | None = None
    raw: dict[str, Any] = field(default_factory=dict)  # the merged YAML mapping (audio_input, usb_control, ...)

    def matches_volume(self, name: str) -> bool:
        return self.volume_name_regex.search(name) is not None

    @property
    def glob_regex(self) -> re.Pattern[str]:
        return glob_to_regex(self.glob)


def glob_to_regex(pattern: str) -> re.Pattern[str]:
    """Translate a glob (``**``, ``*``, ``?``, ``[..]``, ``{a,b}``) over POSIX relative paths; case-insensitive."""
    out: list[str] = []
    i, n, brace = 0, len(pattern), 0
    while i < n:
        c = pattern[i]
        if c == "*":
            if pattern[i : i + 3] == "**/":
                out.append("(?:.*/)?")
                i += 3
                continue
            if pattern[i : i + 2] == "**":
                out.append(".*")
                i += 2
                continue
            out.append("[^/]*")
        elif c == "?":
            out.append("[^/]")
        elif c == "[":
            j = pattern.find("]", i + 1)
            if j == -1:
                out.append(re.escape(c))
            else:
                body = pattern[i + 1 : j]
                if body.startswith("!"):
                    body = "^" + body[1:]
                out.append("[" + body.replace("\\", "\\\\") + "]")
                i = j
        elif c == "{":
            brace += 1
            out.append("(?:")
        elif c == "}" and brace:
            brace -= 1
            out.append(")")
        elif c == "," and brace:
            out.append("|")
        else:
            out.append(re.escape(c))
        i += 1
    out.append(")" * brace)
    return re.compile("^" + "".join(out) + "$", re.IGNORECASE)


def _regex(value: Any, *, default: re.Pattern[str] | None, what: str) -> re.Pattern[str] | None:
    if value in (None, ""):
        return default
    try:
        return re.compile(str(value), re.IGNORECASE)
    except re.error as e:
        log.warning("invalid regex for %s ignored: %s", what, e)
        return default


def profile_from_dict(data: dict[str, Any]) -> DeviceProfile:
    """Build a profile from a (merged) YAML mapping. Raises ValueError without an ``id``."""
    pid = str(data.get("id") or "").strip()
    if not pid:
        raise ValueError("device profile without id")
    st = data.get("storage") or {}
    ts = st.get("timestamp") or {}
    source = str(ts.get("source") or "filename").lower()
    if source not in ("filename", "bext"):
        log.warning("profile %s: unknown timestamp.source %r, using filename", pid, source)
        source = "filename"
    variants = st.get("orig_variants")
    if variants is None:
        variants = ["orig"]
    try:
        max_depth = max(0, int(st.get("max_depth", 4)))
    except (TypeError, ValueError):
        max_depth = 4
    return DeviceProfile(
        id=pid,
        name=str(data.get("name") or pid),
        volume_name_regex=_regex(st.get("volume_name_regex"), default=re.compile(".*"), what=f"{pid}.volume_name_regex")
        or re.compile(".*"),
        glob=str(st.get("glob") or "**/*.wav"),
        max_depth=max_depth,
        filename_regex=_regex(st.get("filename_regex"), default=None, what=f"{pid}.filename_regex"),
        orig_variants=tuple(str(v).lower() for v in variants),
        timestamp_source=source,
        timestamp_regex=_regex(ts.get("regex"), default=None, what=f"{pid}.timestamp.regex"),
        raw=data,
    )


def generic_profile() -> DeviceProfile:
    """Fallback for ``ingest --path DIR``: every readable audio file, start time from bext/name/ffprobe/mtime."""
    exts = ",".join(e.lstrip(".") for e in AUDIO_EXTENSIONS)
    return DeviceProfile(
        id=GENERIC_ID,
        name="汎用",
        glob=f"**/*.{{{exts}}}",
        max_depth=6,
        filename_regex=None,
        timestamp_source="bext",
        timestamp_regex=re.compile(_DATE_TIME_RE),
    )


def _yaml() -> YAML:
    return YAML(typ="safe")


def _load_yaml_text(text: str, origin: str) -> dict[str, Any] | None:
    try:
        data = _yaml().load(text)
    except Exception as e:  # noqa: BLE001 - a broken profile must not break ingest
        log.warning("cannot parse device profile %s: %s", origin, e)
        return None
    if not isinstance(data, dict) or not data.get("id"):
        log.warning("device profile %s ignored: needs a mapping with an id", origin)
        return None
    return data


def deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def builtin_profile_dicts() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    root = resources.files("voicevault").joinpath("data/devices")
    if not root.is_dir():
        return out
    for entry in sorted(root.iterdir(), key=lambda e: e.name):
        if entry.name.endswith((".yaml", ".yml")):
            data = _load_yaml_text(entry.read_text(encoding="utf-8"), f"builtin:{entry.name}")
            if data:
                out[str(data["id"])] = data
    return out


def load_profiles(cfg: Config) -> list[DeviceProfile]:
    """Built-in profiles merged with ``cfg.input.profiles_dir/*.yaml`` by ``id`` (user wins), in stable order."""
    merged = builtin_profile_dicts()
    pdir = Path(cfg.input.profiles_dir)
    if pdir.is_dir():
        for f in sorted(pdir.glob("*.y*ml")):
            if f.suffix not in (".yaml", ".yml"):
                continue
            try:
                text = f.read_text(encoding="utf-8")
            except OSError as e:
                log.warning("cannot read device profile %s: %s", f, e)
                continue
            data = _load_yaml_text(text, str(f))
            if data:
                pid = str(data["id"])
                merged[pid] = deep_merge(merged[pid], data) if pid in merged else data
    profiles: list[DeviceProfile] = []
    for data in merged.values():
        try:
            profiles.append(profile_from_dict(data))
        except ValueError as e:
            log.warning("device profile ignored: %s", e)
    return profiles
