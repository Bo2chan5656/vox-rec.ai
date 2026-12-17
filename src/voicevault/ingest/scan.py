"""Import recordings from mounted DJI TX volumes (owner: B; design §9, IN-01..06).

``import_from_mounted_devices`` is called on every mount event (launchd ``run-once``), so the
no-device path only lists ``/Volumes`` and applies the profile regexes to volume names.

Library functions here only *enqueue* jobs; starting a runner is the caller's job
(``jobs.spawn.spawn_background_runner``).
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from voicevault.audio import AudioProbeError, ToolNotFoundError, probe, sha256_file
from voicevault.ingest.merge import Prepared, merge_groups, write_session
from voicevault.ingest.profiles import DeviceProfile, generic_profile, load_profiles
from voicevault.ingest.timestamps import resolve_start
from voicevault.ingest.transfer import hash_stream, stored_file_ok
from voicevault.models import InputType
from voicevault.notify import notify

if TYPE_CHECKING:
    from voicevault.config import Config
    from voicevault.db import Repository
    from voicevault.models import SourceFile
    from voicevault.paths import Paths

log = logging.getLogger("voicevault.ingest.scan")

VOLUMES_ROOT = Path("/Volumes")
MAX_SCANNED_ENTRIES = 50_000
NETWORK_FSTYPES = {"smbfs", "nfs", "afpfs", "webdav", "autofs", "cifs", "ftp"}
_SKIP_DIRS = {"system volume information", "$recycle.bin", "lost+found"}
_MOUNT_RE = re.compile(r"^(?P<dev>.+?) on (?P<mp>/.*?) \((?P<opts>[^()]*)\)$")


@dataclass
class ImportReport:
    sessions: list[str] = field(default_factory=list)
    files_imported: int = 0
    files_skipped: int = 0  # already imported (duplicates) or not selected; duplicates are not re-imported
    volumes: list[str] = field(default_factory=list)  # volumes where a profile matched files
    errors: list[str] = field(default_factory=list)
    free_space: dict[str, int] = field(
        default_factory=dict
    )  # volume name -> free bytes (loop-recording overwrite risk)


@dataclass
class Candidate:
    path: Path
    size: int
    key: str  # recording identity shared by its variants
    variant: str  # "orig" | "edited"


# --- volume discovery -----------------------------------------------------------------------------


def _mount_table() -> dict[str, tuple[str, set[str]]]:
    """mount point -> (fstype, options) from ``mount``. Empty if it cannot be read."""
    try:
        out = subprocess.run(["mount"], capture_output=True, text=True, timeout=5, check=False).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    table: dict[str, tuple[str, set[str]]] = {}
    for line in out.splitlines():
        m = _MOUNT_RE.match(line)
        if m:
            opts = [o.strip() for o in m.group("opts").split(",")]
            table[m.group("mp")] = (opts[0] if opts else "", set(opts[1:]))
    return table


def _is_importable(vol: Path, *, check_mounts: bool, table: dict[str, tuple[str, set[str]]]) -> bool:
    try:
        if not vol.is_dir():
            return False
        real = os.path.realpath(vol)
    except OSError:
        return False
    if real == "/":  # the boot volume ("Macintosh HD" is a symlink to /)
        return False
    if check_mounts and table:
        info = table.get(real)
        if info is None:  # not a mount point
            return False
        fstype, opts = info
        if fstype in NETWORK_FSTYPES or "nobrowse" in opts:  # network / system (Recovery, ...) volumes
            return False
    return True


def candidate_volumes(root: Path, profiles: list[DeviceProfile]) -> list[tuple[Path, list[DeviceProfile]]]:
    """Volumes under ``root`` whose name matches at least one profile, with those profiles.

    Cheap: a directory listing plus regexes. Volume contents are not touched here.
    """
    try:
        names = sorted(e.name for e in os.scandir(root))
    except OSError:
        return []
    named = [(n, [p for p in profiles if p.matches_volume(n)]) for n in names if not n.startswith(".")]
    named = [(n, ps) for n, ps in named if ps]
    if not named:
        return []
    check_mounts = Path(root) == VOLUMES_ROOT
    table = _mount_table() if check_mounts else {}
    return [
        (Path(root) / n, ps)
        for n, ps in named
        if _is_importable(Path(root) / n, check_mounts=check_mounts, table=table)
    ]


# --- file discovery -----------------------------------------------------------------------------


def classify(name: str, profile: DeviceProfile) -> tuple[str, str] | None:
    """``(recording key, variant)`` for a file name, or None if the profile's filename regex rejects it."""
    base = name
    variant = "edited"
    if profile.filename_regex is not None:
        m = profile.filename_regex.search(name)
        if m is None:
            return None
        if "variant" in profile.filename_regex.groupindex and m.group("variant"):
            if m.group("variant").lower() in profile.orig_variants:
                variant = "orig"
            before = name[: m.start("variant")].rstrip("_-")
            base = before + name[m.end("variant") :]
    return os.path.splitext(base)[0].lower(), variant


def find_candidates(volume: Path, profile: DeviceProfile) -> list[Candidate]:
    """Files under ``volume`` matching the profile's glob (bounded depth) and filename regex."""
    rx = profile.glob_regex
    out: list[Candidate] = []
    stack: list[tuple[Path, int]] = [(Path(volume), 0)]
    seen = 0
    while stack:
        d, depth = stack.pop()
        try:
            it = os.scandir(d)
        except OSError:
            continue
        with it:
            for e in it:
                seen += 1
                if seen > MAX_SCANNED_ENTRIES:
                    log.warning("scan of %s stopped after %d entries", volume, MAX_SCANNED_ENTRIES)
                    return out
                if e.name.startswith(".") or e.name.lower() in _SKIP_DIRS:
                    continue
                try:
                    if e.is_dir(follow_symlinks=False):
                        if depth < profile.max_depth:
                            stack.append((Path(e.path), depth + 1))
                        continue
                    if not e.is_file(follow_symlinks=False):
                        continue
                    rel = Path(e.path).relative_to(volume).as_posix()
                    if not rx.match(rel):
                        continue
                    cls = classify(e.name, profile)
                    if cls is None:
                        continue
                    out.append(Candidate(Path(e.path), e.stat().st_size, cls[0], cls[1]))
                except OSError:
                    continue
    out.sort(key=lambda c: str(c.path))
    return out


def select_variants(cands: list[Candidate], prefer: str) -> list[tuple[str | None, list[Candidate]]]:
    """Pick one file per recording according to ``prefer`` (orig | edited | both).

    Returns lists that are merged independently: one list for orig/edited, one per variant for ``both``
    (so the two variants of the same recording never end up in the same session).
    """
    if prefer == "both":
        lists = [(v, [c for c in cands if c.variant == v]) for v in ("orig", "edited")]
        return [(v, lst) for v, lst in lists if lst]
    wanted = "orig" if prefer == "orig" else "edited"
    other = "edited" if wanted == "orig" else "orig"
    by_key: dict[str, dict[str, Candidate]] = {}
    for c in cands:
        by_key.setdefault(c.key, {}).setdefault(c.variant, c)
    chosen = [v.get(wanted) or v[other] for v in by_key.values()]
    return [(None, chosen)] if chosen else []


# --- import ---------------------------------------------------------------------------------------


def _known_by_path(repo: Repository, paths: Paths, c: Candidate) -> SourceFile | None:
    """Cheap idempotency check without hashing: same original path and the stored copy has the same size."""
    from voicevault.db import row_to_source_file

    row = repo.conn.execute(
        "SELECT * FROM source_files WHERE original_path = ? ORDER BY id DESC LIMIT 1", (str(c.path),)
    ).fetchone()
    if row is None:
        return None
    try:
        if paths.abs(row["path"]).stat().st_size == c.size:
            return row_to_source_file(row)
    except OSError:
        pass
    return None


def _delete_verified_known(paths: Paths, c: Candidate, known: SourceFile, report: ImportReport) -> None:
    """IN-06 for a file imported earlier: delete the device copy only if both copies hash to the stored hash."""
    try:
        if stored_file_ok(paths.abs(known.path), known.sha256) and hash_stream(c.path) == known.sha256:
            c.path.unlink()
    except OSError as e:
        report.errors.append(f"{c.path.name}: TX 側のファイルを削除できません（{e}）")


def _import_volume(
    cfg: Config, repo: Repository, paths: Paths, volume: Path, name: str, profile: DeviceProfile, report: ImportReport
) -> bool:
    """Import new files of one volume. Returns False if the profile matched no files at all."""
    cands = find_candidates(volume, profile)
    if not cands:
        return False
    icfg = cfg.input.import_
    may_delete = icfg.delete_after_import and profile.id != generic_profile().id
    report.volumes.append(name)
    seen_hashes: set[str] = set()
    for variant, lst in select_variants(cands, icfg.prefer_variant):
        prepared: list[Prepared] = []
        for c in lst:
            try:
                known = _known_by_path(repo, paths, c)
                if known is None:
                    sha = sha256_file(c.path)
                    if sha in seen_hashes:
                        report.files_skipped += 1
                        continue
                    seen_hashes.add(sha)
                    known = repo.find_source_by_sha256(sha)
                if known is not None:
                    report.files_skipped += 1
                    if may_delete:
                        _delete_verified_known(paths, c, known, report)
                    continue
                info = probe(c.path)
                start, source = resolve_start(c.path, profile, info)
                prepared.append(Prepared(path=c.path, sha256=sha, start=start, info=info, start_source=source))
            except (OSError, AudioProbeError, ToolNotFoundError) as e:
                log.warning("skipping %s: %s", c.path, e)
                report.errors.append(f"{c.path.name}: {e}")
        for group in merge_groups(prepared, icfg.merge_max_gap_seconds):
            meta = {"volume": name, "profile": profile.id, "start_source": group[0].start_source}
            if variant:
                meta["variant"] = variant
            try:
                sid = write_session(
                    cfg, repo, paths, group, input_type=InputType.import_, input_device=profile.id, meta=meta
                )
            except Exception as e:  # noqa: BLE001 - one bad session must not stop the others
                log.exception("import of %s failed", group[0].path)
                report.errors.append(f"{group[0].path.name}: {e}")
                continue
            report.sessions.append(sid)
            report.files_imported += len(group)
            log.info("imported session %s (%d files) from %s", sid, len(group), name)
            if may_delete:  # every file was hash-verified by write_session
                for item in group:
                    try:
                        item.path.unlink()
                    except OSError as e:
                        report.errors.append(f"{item.path.name}: TX 側のファイルを削除できません（{e}）")
    return True


def _record_free_space(report: ImportReport, volume: Path, name: str) -> None:
    try:
        report.free_space[name] = shutil.disk_usage(volume).free
    except OSError:
        pass


def _format_bytes(n: int) -> str:
    gb = n / 1e9
    return f"{gb:.1f} GB" if gb >= 1 else f"{n / 1e6:.0f} MB"


def _notify_report(report: ImportReport) -> None:
    if report.sessions:
        free = ""
        if report.free_space:
            free = "／TX の空き " + "、".join(_format_bytes(v) for v in report.free_space.values())
        notify(
            "VoiceVault: 取り込み完了",
            f"{len(report.sessions)} 件のセッション（{report.files_imported} ファイル）を取り込みました。{free}",
            subtitle="ループ録音では容量がいっぱいになると古い録音が上書きされます" if free else None,
        )
    elif report.errors:
        notify("VoiceVault: 取り込みに失敗", f"{len(report.errors)} 件のエラーがあります。ログを確認してください。")


def import_from_mounted_devices(
    cfg: Config, repo: Repository, paths: Paths, *, volumes_root: Path | None = None
) -> ImportReport:
    """Import new recordings from every mounted volume that matches a device profile.

    ``volumes_root`` (default ``/Volumes``) exists for tests. Idempotent: files already imported
    (same SHA-256) are counted in ``files_skipped``. Only enqueues jobs; never spawns the runner.
    """
    report = ImportReport()
    root = volumes_root or VOLUMES_ROOT
    try:
        profiles = load_profiles(cfg)
    except Exception as e:  # noqa: BLE001
        report.errors.append(f"デバイスプロファイルを読み込めません: {e}")
        return report
    for volume, matching in candidate_volumes(root, profiles):
        try:
            for profile in matching:
                if _import_volume(cfg, repo, paths, volume, volume.name, profile, report):
                    _record_free_space(report, volume, volume.name)
                    break
        except Exception as e:  # noqa: BLE001
            log.exception("scan of %s failed", volume)
            report.errors.append(f"{volume.name}: {e}")
    _notify_report(report)
    return report


def import_from_directory(
    cfg: Config, repo: Repository, paths: Paths, directory: Path, *, notify_result: bool = False
) -> ImportReport:
    """Import from an arbitrary folder (``ingest --path``). Tries every profile (ignoring the volume
    name), then a generic profile (all audio files). The generic profile never deletes source files."""
    report = ImportReport()
    directory = Path(directory).expanduser()
    if not directory.is_dir():
        report.errors.append(f"フォルダが見つかりません: {directory}")
        return report
    name = directory.name or str(directory)
    try:
        candidates = [*load_profiles(cfg), generic_profile()]
        for profile in candidates:
            if _import_volume(cfg, repo, paths, directory, name, profile, report):
                _record_free_space(report, directory, name)
                break
    except Exception as e:  # noqa: BLE001
        log.exception("import from %s failed", directory)
        report.errors.append(f"{name}: {e}")
    if notify_result:
        _notify_report(report)
    return report
