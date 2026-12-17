"""Turn finished live recordings into sessions (owner: A; design §7, §9).

:func:`finalize_recording` reads ``recordings/<id>/manifest.json`` and

1. claims the directory (``flock`` on ``.finalize.lock``) so two finalizers never race;
2. collects the chunks (``.part`` files are salvaged with ffmpeg, or dropped if unreadable);
3. discards auto recordings with less than ``min_session_seconds`` of audio (and recordings whose
   manifest says ``discarded`` or that have no audio): the directory is deleted, None is returned;
4. otherwise writes the planned session ID into the manifest, moves the chunks to
   ``sessions/.../<sid>/source/`` (mode 0444) and, in **one** DB transaction, creates the session
   (``live_auto`` / ``live_manual``), its ``source_files``, ``duration_ms``/``gaps`` and the jobs;
5. removes the recording directory, starts a background runner and notifies.

Idempotent: if a crash interrupts step 4, the next run finds the planned session ID in the
manifest; already moved chunks are picked up from the source directory, and a committed
session is detected (the recording directory is then just removed).

:func:`recover_orphans` finalizes recordings whose owning service is not alive. A recording is
*live* (never touched) when ``run/recorder.lock`` is held and the holder's PID is the one in the
manifest.
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import shutil
import subprocess
import threading
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import soundfile as sf

from voicevault.audio import sha256_file
from voicevault.ids import new_session_id, now_iso, parse_iso, to_iso
from voicevault.models import InputType
from voicevault.paths import atomic_write_json
from voicevault.recorder.writer import MANIFEST, PART_SUFFIX, SAMPLE_FORMAT

if TYPE_CHECKING:
    from voicevault.config import Config
    from voicevault.db import Repository
    from voicevault.paths import Paths

log = logging.getLogger("voicevault.recorder")

NOTIFY_TITLE = "VoiceVault"
CLAIM_FILE = ".finalize.lock"


# --- helpers shared with the service / client ------------------------------------------------------


def notify_async(message: str, *, title: str = NOTIFY_TITLE) -> None:
    """Show a notification without blocking the caller (osascript can take a while)."""

    def _run() -> None:
        try:
            from voicevault import notify

            notify.notify(title, message)
        except Exception as e:  # noqa: BLE001
            log.warning("notification failed: %s", e)

    threading.Thread(target=_run, name="vv-notify", daemon=True).start()


def pid_alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def lock_holder(lock_path: Path) -> tuple[bool, int | None]:
    """``(held, pid)`` for the recorder lock. ``pid`` is read from the lock file (may be None)."""
    try:
        fd = os.open(lock_path, os.O_RDONLY)
    except FileNotFoundError:
        return False, None
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except OSError:
            held = True
        else:
            fcntl.flock(fd, fcntl.LOCK_UN)
            held = False
        pid: int | None = None
        try:
            raw = os.pread(fd, 64, 0).decode("ascii", "replace").strip()
            pid = int(raw) if raw else None
        except (OSError, ValueError):
            pid = None
        return held, pid
    finally:
        os.close(fd)


def format_duration(seconds: float) -> str:
    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h:
        return f"{h}時間{m}分{sec}秒"
    if m:
        return f"{m}分{sec}秒"
    return f"{sec}秒"


def read_manifest(rec_dir: Path) -> dict[str, Any] | None:
    try:
        return json.loads((Path(rec_dir) / MANIFEST).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as e:
        log.warning("unreadable manifest in %s: %s", rec_dir, e)
        return None


# --- chunk collection -----------------------------------------------------------------------------


def salvage_part(part: Path, dest: Path) -> bool:
    """Re-encode a partially written FLAC (``.part``) into ``dest`` with ffmpeg. False if unreadable."""
    from voicevault.audio import ToolNotFoundError, ffmpeg_bin

    try:
        exe = ffmpeg_bin()
    except ToolNotFoundError as e:
        log.warning("cannot salvage %s: %s", part.name, e)
        return False
    tmp = dest.with_name(dest.name + ".salvage")
    cmd = [exe, "-nostdin", "-y", "-v", "error", "-i", str(part), "-map", "0:a:0", "-c:a", "flac"]
    cmd += ["-sample_fmt", "s32", "-bits_per_raw_sample", "24", "-f", "flac", str(tmp)]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=600, check=False)
    except (OSError, subprocess.SubprocessError) as e:
        log.warning("ffmpeg failed for %s: %s", part.name, e)
        tmp.unlink(missing_ok=True)
        return False
    ok = res.returncode == 0 and tmp.exists()
    if ok:
        try:
            info = sf.info(str(tmp))
            ok = 0 < info.frames < 2**62
        except Exception:  # noqa: BLE001
            ok = False
    if not ok:
        log.warning("dropping unreadable partial chunk %s: %s", part.name, res.stderr.strip()[:200])
        tmp.unlink(missing_ok=True)
        return False
    os.replace(tmp, dest)
    return True


def _collect_chunks(rec_dir: Path, manifest: dict, planned_source: Path | None) -> list[dict]:
    """Chunks that exist (in rec_dir or already moved to ``planned_source``) with audio info."""
    listed = list(manifest.get("chunks") or [])
    names = {c.get("file") for c in listed}
    # chunks on disk that the manifest does not know about (crash between open and manifest write)
    for p in sorted(rec_dir.glob("chunk_*.flac*")):
        base = p.name[: -len(PART_SUFFIX)] if p.name.endswith(PART_SUFFIX) else p.name
        if base.endswith(".flac") and base not in names:
            listed.append({"file": base, "offset_ms": None})
            names.add(base)
    listed.sort(key=lambda c: c.get("file") or "")

    out: list[dict] = []
    for c in listed:
        name = c.get("file")
        if not name:
            continue
        path = rec_dir / name
        part = rec_dir / (name + PART_SUFFIX)
        moved = planned_source / name if planned_source is not None else None
        if path.exists():
            src = path
        elif moved is not None and moved.exists():
            src = moved
        elif part.exists():
            if not salvage_part(part, path):
                part.unlink(missing_ok=True)
                continue
            part.unlink(missing_ok=True)
            src = path
        else:
            log.warning("chunk listed in manifest is missing: %s/%s", rec_dir.name, name)
            continue
        try:
            info = sf.info(str(src))
        except Exception as e:  # noqa: BLE001
            log.warning("unreadable chunk %s: %s", src, e)
            continue
        if info.frames <= 0 or info.frames >= 2**62:
            continue
        out.append(
            {
                "file": name,
                "src": src,
                "offset_ms": c.get("offset_ms"),
                "duration_ms": round(info.frames * 1000 / info.samplerate),
                "sample_rate": int(info.samplerate),
                "channels": int(info.channels),
                "sample_format": c.get("sample_format") or SAMPLE_FORMAT,
            }
        )
    # fill unknown offsets: right after the previous chunk
    prev_end = 0
    for c in out:
        if c["offset_ms"] is None or c["offset_ms"] < prev_end:
            c["offset_ms"] = prev_end
        prev_end = c["offset_ms"] + c["duration_ms"]
    return out


def _remove_dir(rec_dir: Path) -> None:
    shutil.rmtree(rec_dir, ignore_errors=True)


def _find_session_by_recording(repo: Repository, recording_id: str) -> str | None:
    row = repo.conn.execute(
        "SELECT id FROM sessions WHERE json_extract(meta, '$.recording_id') = ? LIMIT 1", (recording_id,)
    ).fetchone()
    return row["id"] if row else None


def _claim(rec_dir: Path) -> int | None:
    try:
        fd = os.open(rec_dir / CLAIM_FILE, os.O_RDWR | os.O_CREAT, 0o600)
    except OSError:
        return None
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        return None
    return fd


# --- public API -----------------------------------------------------------------------------------


def finalize_recording(cfg: Config, repo: Repository, paths: Paths, rec_dir: Path, *, spawn: bool = True) -> str | None:
    """Create a session from ``rec_dir`` (move chunks, register sources, enqueue, spawn runner).

    Returns the session ID, or None if the recording was discarded (or is being finalized by
    another process). ``spawn=False`` only enqueues (the caller is a runner itself: ``run_once``).
    """
    rec_dir = Path(rec_dir)
    manifest = read_manifest(rec_dir)
    if manifest is None:
        raise FileNotFoundError(f"manifest.json がありません: {rec_dir}")
    fd = _claim(rec_dir)
    if fd is None:
        log.info("recording %s is being finalized elsewhere; skipped", rec_dir.name)
        return None
    try:
        manifest = read_manifest(rec_dir) or manifest  # may have changed before we got the claim
        return _finalize_claimed(cfg, repo, paths, rec_dir, manifest, spawn=spawn)
    finally:
        os.close(fd)


def _finalize_claimed(
    cfg: Config, repo: Repository, paths: Paths, rec_dir: Path, manifest: dict, *, spawn: bool = True
) -> str | None:
    ar = cfg.input.auto_record
    rid = str(manifest.get("recording_id") or rec_dir.name)
    mode = manifest.get("mode") or "manual"
    planned_sid = manifest.get("session_id")

    existing = _find_session_by_recording(repo, rid)
    if existing is not None:
        log.info("recording %s already sessionized as %s; cleaning up", rid, existing)
        _remove_dir(rec_dir)
        return existing

    planned_source = paths.source_dir(planned_sid) if planned_sid else None
    chunks = _collect_chunks(rec_dir, manifest, planned_source)
    audio_s = sum(c["duration_ms"] for c in chunks) / 1000
    discard = (
        manifest.get("state") == "discarded"
        or not chunks
        or (mode == "auto" and audio_s < float(ar.min_session_seconds))
    )
    if discard:
        log.info("recording %s discarded (%s, %.1fs of audio)", rid, mode, audio_s)
        _remove_dir(rec_dir)
        if planned_source is not None and planned_source.exists():
            shutil.rmtree(paths.session_dir(planned_sid), ignore_errors=True)
        if chunks and ar.notify:
            notify_async(f"短い録音（{format_duration(audio_s)}）を破棄しました")
        return None

    started_raw = manifest.get("started_at") or now_iso()
    started = parse_iso(started_raw)
    sid = planned_sid or new_session_id(started.astimezone().replace(tzinfo=None))
    if not planned_sid:
        manifest["session_id"] = sid
        atomic_write_json(rec_dir / MANIFEST, manifest)

    src_dir = paths.source_dir(sid)
    src_dir.mkdir(parents=True, exist_ok=True)
    moved: list[tuple[Path, Path]] = []
    for c in chunks:
        dest = src_dir / c["file"]
        if c["src"] != dest:
            os.replace(c["src"], dest)
            moved.append((c["src"], dest))
        dest.chmod(0o444)
        c["dest"] = dest
        c["sha256"] = sha256_file(dest)  # before the transaction: do not hold the DB lock while hashing

    duration_ms = max(c["offset_ms"] + c["duration_ms"] for c in chunks)
    gaps = [
        {"start_ms": int(g["start_ms"]), "end_ms": min(int(g["end_ms"]), duration_ms)}
        for g in manifest.get("gaps") or []
        if int(g.get("start_ms", 0)) < duration_ms and int(g.get("end_ms", 0)) > int(g.get("start_ms", 0))
    ]
    input_type = InputType.live_auto if mode == "auto" else InputType.live_manual
    meta = {
        "recording_id": rid,
        "trigger": manifest.get("trigger"),
        "end_reason": manifest.get("end_reason") or ("recovered" if manifest.get("state") != "stopped" else None),
        "recovered": manifest.get("state") != "stopped",
    }
    num_speakers = cfg.diarization.num_speakers if isinstance(cfg.diarization.num_speakers, int) else None
    try:
        from voicevault.jobs import queue

        with repo.transaction():
            repo.create_session(
                started_at=to_iso(started),
                input_type=input_type,
                input_device=manifest.get("device"),
                template=cfg.summary.default_template,
                diarization_enabled=cfg.diarization.enabled,
                gaps=gaps,
                meta=meta,
                session_id=sid,
            )
            repo.update_session(
                sid,
                duration_ms=duration_ms,
                ended_at=to_iso(started + timedelta(milliseconds=duration_ms)),
                num_speakers=num_speakers,
            )
            for seq, c in enumerate(chunks):
                repo.add_source_file(
                    sid,
                    seq=seq,
                    path=paths.rel(c["dest"]),
                    sha256=c["sha256"],
                    recorded_at=to_iso(started + timedelta(milliseconds=c["offset_ms"])),
                    offset_ms=int(c["offset_ms"]),
                    duration_ms=int(c["duration_ms"]),
                    sample_rate=c["sample_rate"],
                    channels=c["channels"],
                    sample_format=c["sample_format"],
                )
            queue.enqueue_session(repo, sid)
    except BaseException:
        for src, dest in reversed(moved):
            try:
                dest.chmod(0o644)
                os.replace(dest, src)
            except OSError as e:
                log.error("could not move %s back: %s", dest, e)
        raise

    _remove_dir(rec_dir)
    log.info(
        "recording %s -> session %s (%s, %d chunk(s), %.1fs audio, %d gap(s))",
        rid,
        sid,
        input_type.value,
        len(chunks),
        audio_s,
        len(gaps),
    )
    if spawn:
        from voicevault.jobs.spawn import spawn_background_runner

        spawn_background_runner(cfg.source_path)
    if ar.notify:
        what = "前回の録音を復旧しました" if meta["recovered"] else "録音を終了しました"
        notify_async(f"{what}（{format_duration(duration_ms / 1000)}）。処理を開始します。")
    return sid


def recover_orphans(cfg: Config, repo: Repository, paths: Paths, *, spawn: bool = True) -> list[str]:
    """Sessionize recordings whose recorder process is gone. Returns the new session IDs.

    ``spawn=False`` (``run_once``, which runs the jobs itself) does not start a background runner.
    """
    root = paths.recordings
    if not root.is_dir():
        return []
    held, holder = lock_holder(paths.recorder_lock)
    out: list[str] = []
    for rec_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        manifest = read_manifest(rec_dir)
        if manifest is None:
            has_audio = any(rec_dir.glob("chunk_*"))
            if held or has_audio:
                log.warning("recording dir without manifest left alone: %s", rec_dir)
            else:
                _remove_dir(rec_dir)
            continue
        pid = manifest.get("pid")
        if held and (pid == holder or (holder is None and pid_alive(pid))):
            continue  # owned by the running recorder service
        try:
            sid = finalize_recording(cfg, repo, paths, rec_dir, spawn=spawn)
        except Exception:  # noqa: BLE001 - one broken recording must not block the others
            log.exception("could not recover recording %s", rec_dir.name)
            continue
        if sid is not None:
            out.append(sid)
    return out


__all__ = ["finalize_recording", "recover_orphans", "salvage_part"]
