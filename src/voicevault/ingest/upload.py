"""Import arbitrary audio files (CLI ``import`` / UI drag & drop) (owner: B; design §9, IN-07).

Library function: only enqueues jobs; the caller starts the runner.
"""

from __future__ import annotations

import logging
import tempfile
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING

from voicevault.audio import AudioProbeError, ToolNotFoundError, probe, sha256_file
from voicevault.ingest.merge import Prepared, join_order, write_session
from voicevault.ingest.profiles import generic_profile
from voicevault.ingest.timestamps import resolve_start
from voicevault.ingest.trim import TrimError, check_trim, trim_file, with_real_duration
from voicevault.models import InputType
from voicevault.summarize.memo import normalize_memo

if TYPE_CHECKING:
    from voicevault.config import Config
    from voicevault.db import Repository
    from voicevault.ingest.trim import Trim
    from voicevault.paths import Paths

log = logging.getLogger("voicevault.ingest.upload")

JOIN_ABORTED = "まとめて取り込むため、ほかのファイルも取り込んでいません。"
NOTICE_FILENAME_ORDER = "録音時刻がわからないファイルがあるため、ファイル名の順につなげました。"


def _prepare(f: Path, trim: Trim | None, trim_dir: Path) -> Prepared:
    """Probe and hash one file, after cutting ``trim`` out of it into ``trim_dir``.

    The start time always comes from the original file: the trimmed copy has no bext, no tags and a new mtime.
    """
    if not f.is_file():
        raise OSError("ファイルが見つかりません")
    info = probe(f)
    if trim is not None:
        info = with_real_duration(f, info)
        trim = check_trim(trim, info.duration_ms)
    start, source = resolve_start(f, generic_profile(), info)
    sha = sha256_file(f)
    if trim is None:
        return Prepared(path=f, sha256=sha, start=start, info=info, start_source=source)
    trim_dir.mkdir(parents=True)
    cut = trim_file(f, info, trim, trim_dir)
    cut_info = probe(cut)
    if cut_info.duration_ms <= 0:
        raise TrimError("選んだ範囲に音声がありません。")
    return Prepared(
        path=cut,
        sha256=sha256_file(cut),
        start=start + timedelta(milliseconds=trim.start_ms),
        info=cut_info,
        start_source=source,
        original=f,
        trim={
            "name": f.name,
            "start_ms": trim.start_ms,
            "end_ms": trim.end_ms,
            "original_ms": info.duration_ms,
            "original_sha256": sha,
        },
    )


def _prepare_all(files: list[Path], trims: dict[int, Trim], tmp: Path) -> tuple[list[Prepared], list[str]]:
    """Prepare every file; unusable files and ranges become Japanese per-file messages."""
    prepared: list[Prepared] = []
    problems: list[str] = []
    for i, f in enumerate(files):
        f = Path(f).expanduser()
        try:
            prepared.append(_prepare(f, trims.get(i), tmp / f"{i:03d}"))
        except TrimError as e:
            problems.append(f"{f.name}: {e}")
        except (OSError, AudioProbeError, ToolNotFoundError) as e:
            problems.append(f"{f.name}: 音声として読み込めません（{e}）")
    return prepared, problems


def _trims_meta(items: list[Prepared]) -> dict:
    """``{"trims": [...]}`` for the trimmed files among ``items``; empty if there are none."""
    trims = [p.trim for p in items if p.trim is not None]
    return {"trims": trims} if trims else {}


def _remove_original(path: Path, errors: list[str] | None) -> None:
    try:
        path.unlink(missing_ok=True)  # the same file may have been given twice, with two ranges
    except OSError as e:
        log.warning("could not remove %s after move: %s", path, e)
        if errors is not None:
            errors.append(f"{path.name}: 元のファイルを削除できません（{e}）")


def import_files(
    cfg: Config,
    repo: Repository,
    paths: Paths,
    files: list[Path],
    *,
    title: str | None = None,
    move: bool = False,
    errors: list[str] | None = None,
    template: str | None = None,
    locations: dict[str, str] | None = None,
    join: bool = False,
    notices: list[str] | None = None,
    trims: dict[int, Trim] | None = None,
    memo: str | None = None,
) -> list[str]:
    """Import ``files`` (anything ffprobe can read as audio: wav, flac, m4a, mp3, aac, ogg, opus, webm,
    mp4) and return the created session IDs.

    Default (``join=False``):

    - One ``upload`` session per file, copied (or moved when ``move=True``) into the session's
      ``source/`` with its extension kept. A move deletes the original only after the copy was verified.
    - Duplicates (same SHA-256 as an already imported source, or repeated in ``files``) are skipped
      and NOT returned, so ``len(result) < len(files)`` can mean "already imported".
    - Unreadable files: if ``errors`` is a list, a Japanese message per file is appended and the file is
      skipped; if ``errors`` is None, ``ValueError`` is raised before anything is imported.

    ``join=True`` (e.g. a recording the DJI Mic split into 30-minute files): all files become ONE session.

    - Any unreadable file aborts the whole import with ``ValueError`` (also when ``errors`` is a list),
      so a missing part never silently becomes a hole.
    - Files repeated in ``files`` are used once. If fewer than two different files remain, the default
      path is used instead.
    - Files that are already imported are included (the new session gets its own copy); a notice names
      the existing sessions. If the files are exactly the sources of one existing session, nothing is
      imported and ``[]`` is returned.
    - Order: by recording time when every start time is reliable (real gaps stay as silence;
      overlaps or gaps over 3 h raise :class:`~voicevault.ingest.merge.JoinError`, a ``ValueError``);
      otherwise by file name, back to back.
    - Japanese notes for the user (duplicates, already imported, file-name order) are appended to
      ``notices`` if given.

    Common: start time bext -> file name -> ffprobe ``creation_time`` -> mtime minus duration.
    ``title``, ``template`` (default: ``cfg.summary.default_template``) and ``locations`` (per-session
    処理場所; empty = use the config) and ``memo`` (design §22; ``ValueError`` if too long) apply to every
    created session.

    ``trims`` (index in ``files`` -> range, design §23) imports only that part of a file:

    - What is stored, hashed and compared with earlier imports is the trimmed audio, so the same range is a
      duplicate and another range, or the whole file, is not. A range covering the whole file is no trim.
    - The start time is the original's plus the start of the range. When joining in time order, removed
      parts between the files therefore become silence.
    - A range outside the file (or under 1 s) is handled like an unreadable file.
    - ``meta["trims"]`` records the ranges; the names stay those of ``files``. ``move`` deletes the original.
    """
    trims = trims or {}
    if any(not 0 <= i < len(files) for i in trims):
        raise ValueError("トリミングするファイルの指定が正しくありません。")
    memo = normalize_memo(memo)
    paths.run.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="trim-", dir=paths.run, ignore_cleanup_errors=True) as tmp:
        prepared, problems = _prepare_all(files, trims, Path(tmp))
        options = {"title": title, "move": move, "errors": errors, "template": template, "locations": locations}
        if join and len(files) >= 2:
            if problems:
                raise ValueError("\n".join([*problems, JOIN_ABORTED]))
            unique: list[Prepared] = []
            dup_notices: list[str] = []
            seen: set[str] = set()
            for item in prepared:
                if item.sha256 in seen:
                    dup_notices.append(
                        f"「{item.name}」は同じ内容のファイルが重ねて選ばれていたため、1つだけ使いました。"
                    )
                    continue
                seen.add(item.sha256)
                unique.append(item)
            if len(unique) >= 2:
                if notices is not None:
                    notices.extend(dup_notices)
                return _import_joined(cfg, repo, paths, unique, notices=notices, memo=memo, **options)
        return _import_each(cfg, repo, paths, prepared, problems, memo=memo, **options)


def _import_each(
    cfg: Config,
    repo: Repository,
    paths: Paths,
    items: list[Prepared],
    problems: list[str],
    *,
    title: str | None,
    move: bool,
    errors: list[str] | None,
    template: str | None,
    locations: dict[str, str] | None,
    memo: str | None,
) -> list[str]:
    """One session per file, skipping duplicates (see :func:`import_files`)."""
    seen: set[str] = set()
    prepared: list[Prepared] = []
    for item in items:
        if item.sha256 in seen or repo.find_source_by_sha256(item.sha256) is not None:
            log.info("skipping duplicate %s", item.name)
            continue
        seen.add(item.sha256)
        prepared.append(item)

    if problems and errors is None:
        raise ValueError("\n".join(problems))
    if errors is not None:
        errors.extend(problems)

    created: list[str] = []
    for item in prepared:
        try:
            sid = write_session(
                cfg,
                repo,
                paths,
                [item],
                input_type=InputType.upload,
                input_device=None,
                title=title,
                template=template,
                locations=locations,
                memo=memo,
                meta={"original_name": item.name, "start_source": item.start_source, **_trims_meta([item])},
            )
        except Exception as e:  # noqa: BLE001 - keep importing the remaining files
            log.exception("import of %s failed", item.source)
            if errors is None:
                raise
            errors.append(f"{item.name}: {e}")
            continue
        created.append(sid)
        if move:  # the copy was verified by write_session
            _remove_original(item.source, errors)
    return created


def _sessions_with_sha(repo: Repository, sha: str) -> list[str]:
    rows = repo.conn.execute(
        "SELECT session_id FROM source_files WHERE sha256 = ? GROUP BY session_id ORDER BY MIN(id)", (sha,)
    ).fetchall()
    return [r[0] for r in rows]


def _import_joined(
    cfg: Config,
    repo: Repository,
    paths: Paths,
    unique: list[Prepared],
    *,
    title: str | None,
    move: bool,
    errors: list[str] | None,
    template: str | None,
    locations: dict[str, str] | None,
    notices: list[str] | None,
    memo: str | None,
) -> list[str]:
    """All (distinct, readable) files of ``unique`` into one session (see :func:`import_files`)."""
    batch = {item.sha256 for item in unique}
    involved: dict[str, list[str]] = {}  # existing session id -> names of batch files it contains
    all_known = True
    for item in unique:
        sids = _sessions_with_sha(repo, item.sha256)
        all_known = all_known and bool(sids)
        for sid in sids:
            involved.setdefault(sid, []).append(item.name)
    if all_known and any({s.sha256 for s in repo.list_source_files(sid)} == batch for sid in involved):
        log.info("joined files are exactly an existing session; nothing to import")
        return []

    ordered, mode = join_order(unique)  # JoinError (a ValueError) propagates

    found: list[str] = []
    for sid, names in involved.items():
        existing = repo.get_session(sid)
        label = (existing.title if existing else None) or sid
        found.append(
            f"「{'、'.join(names)}」は取り込み済みの録音「{label}」にも含まれています。"
            "新しい録音にまとめたので、古い録音が不要なら削除してください。"
        )
    if mode == "filename":
        found.append(NOTICE_FILENAME_ORDER)

    try:
        sid = write_session(
            cfg,
            repo,
            paths,
            ordered,
            input_type=InputType.upload,
            input_device=None,
            title=title,
            template=template,
            locations=locations,
            memo=memo,
            meta={
                "original_name": ordered[0].name,
                "original_names": [p.name for p in ordered],
                "start_source": ordered[0].start_source,
                "joined": len(ordered),
                "join_order": mode,
                **_trims_meta(ordered),
            },
        )
    except Exception as e:
        log.exception("joined import of %s failed", ordered[0].source)
        if errors is None:
            raise
        errors.append(f"{ordered[0].name}: {e}")
        return []
    if notices is not None:
        notices.extend(found)
    if move:  # every copy was verified by write_session
        for item in ordered:
            _remove_original(item.source, errors)
    return [sid]
