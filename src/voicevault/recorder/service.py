"""The recorder service: ``voicevault watch`` (auto) and ``voicevault rec serve --manual`` (owner: A; design §7).

One thread (the one calling :meth:`RecorderService.run`) owns the input stream, the
:class:`~voicevault.recorder.autorecord.AutoRecorder` state machine, the
:class:`~voicevault.recorder.writer.RecordingWriter` and the database connection. A second thread
accepts connections on the Unix socket and hands each request to the main thread through a
queue (``status`` is answered from the latest snapshot).

- Single instance: ``flock`` on ``run/recorder.lock`` (the PID is written into the file). In auto
  mode a second instance waits for the lock; in manual mode it exits with an error.
- Status: ``run/recorder.json`` (rewritten at most 4 times per second, and only when something
  changed or every few seconds as a heartbeat). Removed on exit.
- Startup: orphaned recordings are sessionized, then the microphone permission is checked
  (denied/restricted → state ``error`` + notification; rechecked every 30 s in auto mode).
- While recording: ``system.prevent_sleep()``. Start (and, through sessionize, end) are notified
  when ``input.auto_record.notify`` is on.
- SIGTERM/SIGINT: the current recording is finalized, the socket and status file removed.
- Manual mode: begins recording at once, exits after the recording is finished. If it cannot
  start (no device, no permission) it keeps answering for a few seconds so the client can read
  the error, then exits with status 1.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import queue
import signal
import socket
import threading
import time
from collections import deque
from collections.abc import Callable
from contextlib import AbstractContextManager, ExitStack
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

import numpy as np

from voicevault.ids import new_recording_id, now_iso, to_iso
from voicevault.paths import Paths
from voicevault.recorder import ipc
from voicevault.recorder.autorecord import (
    DIGITAL_ZERO,
    AutoParams,
    AutoRecorder,
    CommandError,
    Discard,
    Event,
    MachineState,
    Pause,
    Resume,
    Start,
    Stop,
    Suspend,
    Write,
)
from voicevault.recorder.sessionize import finalize_recording, notify_async, recover_orphans
from voicevault.recorder.source import DISCONNECTED, Backend, DeviceInfo, Stream, make_backend, resolve_trigger
from voicevault.recorder.writer import RecordingWriter

if TYPE_CHECKING:
    from voicevault.config import Config
    from voicevault.db import Repository

log = logging.getLogger("voicevault.recorder")

READ_TIMEOUT = 0.1
STATUS_MIN_INTERVAL = 0.25
STATUS_HEARTBEAT = 5.0
PERMISSION_RECHECK = 30.0
FINALIZE_RETRY = 60.0
SOCKET_CHECK = 10.0
MANUAL_ERROR_LINGER = 15.0
LEVEL_FLOOR_DBFS = -120.0
COMMAND_REPLY_TIMEOUT = 600.0

STATE_LABELS = {
    "idle": "待機中",
    "waiting": "TX の信号待ち",
    "recording": "録音中",
    "suspended": "一時的に切断中",
    "paused": "一時停止中",
    "error": "エラー",
}

PERMISSION_DENIED_MESSAGE = (
    "マイクの使用が許可されていません。システム設定 > プライバシーとセキュリティ > マイク で、"
    "VoiceVault を起動しているアプリ（ターミナルなど）を許可してください。"
)


@dataclass
class _Command:
    name: str
    args: dict
    reply: queue.Queue = field(default_factory=lambda: queue.Queue(maxsize=1))


class RecorderService:
    def __init__(
        self,
        cfg: Config,
        *,
        paths: Paths | None = None,
        mode: str = "auto",
        device: str | None = None,
        backend: Backend | None = None,
        sleep_guard: Callable[[], AbstractContextManager[Any]] | None = None,
        install_signals: bool = True,
        manual_error_linger: float = MANUAL_ERROR_LINGER,
    ):
        if mode not in ("auto", "manual"):
            raise ValueError(f"unknown mode: {mode}")
        self.cfg = cfg
        self.paths = paths or Paths.from_config(cfg)
        self.mode = mode
        self.auto_enabled = mode == "auto"
        self.backend: Backend = backend if backend is not None else make_backend()
        self.clock = self.backend.clock
        if sleep_guard is None:
            from voicevault import system

            sleep_guard = system.prevent_sleep
        self._sleep_guard = sleep_guard
        self._install_signals = install_signals
        self._manual_error_linger = manual_error_linger

        ar = cfg.input.auto_record
        self._configured_trigger = ar.trigger
        initial_trigger = DIGITAL_ZERO if ar.trigger == "auto" else ar.trigger
        self.machine = AutoRecorder(
            AutoParams.from_config(ar, initial_trigger),  # type: ignore[arg-type]
            sample_rate=48000,
            auto_enabled=self.auto_enabled,
        )
        self._manual_device = device if mode == "manual" else None
        self._recording_device: str | None = None  # device requested by `start` in auto mode
        self._stream: Stream | None = None
        self._device: DeviceInfo | None = None
        self._trigger: str | None = None
        self._next_poll = 0.0
        self.writer: RecordingWriter | None = None
        self._sleep_stack: ExitStack | None = None
        self._levels: deque[tuple[float, int]] = deque(maxlen=2)
        self._error: str | None = None
        self._last_session_id: str | None = None
        self._last_discarded = False
        self._pending_finalize: list[Any] = []

        self._cmds: queue.Queue[_Command] = queue.Queue()
        self._shutdown = threading.Event()
        self._loop_exited = threading.Event()
        self.ready = threading.Event()  # set once the socket is listening
        self._done = False
        self.exit_code = 0
        self._repo: Repository | None = None
        self._lock_fd: int | None = None
        self._server: socket.socket | None = None
        self._server_thread: threading.Thread | None = None
        self._sock_path = ipc.socket_path(self.paths)
        self._sock_ino: int | None = None
        self._snapshot: dict = {}
        self._snapshot_lock = threading.Lock()
        self._status_written = 0.0
        self._status_last: dict | None = None
        self._last_perm_check = 0.0
        self._last_finalize_retry = 0.0
        self._last_sock_check = 0.0
        self._manual_deadline: float | None = None

    # ==================================================================================== lifecycle
    def request_shutdown(self) -> None:
        self._shutdown.set()

    def run(self) -> int:
        """Run until shutdown (auto) or until the recording is finished (manual). Returns an exit code."""
        self.paths.ensure()
        if not self._acquire_lock():
            return 1
        old_handlers: dict[int, Any] = {}
        try:
            if self._install_signals and threading.current_thread() is threading.main_thread():
                for sig in (signal.SIGTERM, signal.SIGINT):
                    old_handlers[sig] = signal.signal(sig, self._on_signal)
            from voicevault.db import open_repo

            self._repo = open_repo(self.paths)
            self.paths.recorder_json.unlink(missing_ok=True)
            self._recover()
            self._start_server()
            self._check_permission()
            if self.mode == "manual":
                self._manual_initial_start()
            self._update_snapshot(force_file=True)
            self.ready.set()
            log.info("recorder service started (mode=%s, pid=%d)", self.mode, os.getpid())
            self._loop()
        except Exception:
            log.exception("recorder service crashed")
            self.exit_code = 1
        finally:
            self._cleanup()
            for sig, h in old_handlers.items():
                with contextlib.suppress(Exception):
                    signal.signal(sig, h)
        return self.exit_code

    def _on_signal(self, signum: int, _frame: Any) -> None:
        log.info("signal %d received; shutting down", signum)
        self._shutdown.set()

    def _acquire_lock(self) -> bool:
        import fcntl

        fd = os.open(self.paths.recorder_lock, os.O_RDWR | os.O_CREAT, 0o600)
        warned = False
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if self.mode == "manual":
                    os.close(fd)
                    log.error("another recorder service is running")
                    return False
                if not warned:
                    log.info("another recorder service holds the lock; waiting")
                    warned = True
                if self._shutdown.wait(2.0):
                    os.close(fd)
                    return False
        os.ftruncate(fd, 0)
        os.pwrite(fd, f"{os.getpid()}\n".encode(), 0)
        self._lock_fd = fd
        return True

    def _recover(self) -> None:
        assert self._repo is not None
        try:
            sids = recover_orphans(self.cfg, self._repo, self.paths)
            if sids:
                log.info("recovered %d orphaned recording(s): %s", len(sids), ", ".join(sids))
        except Exception:  # noqa: BLE001
            log.exception("recover_orphans failed")

    def _cleanup(self) -> None:
        self._shutdown.set()
        try:
            now = self.clock.now()
            if self.machine.recording:
                self._handle(self.machine.shutdown(now))
            elif self.writer is not None:
                self._finish_writer("stopped", "shutdown")
        except Exception:  # noqa: BLE001
            log.exception("finalizing on shutdown failed")
        self._close_stream()
        self._loop_exited.set()
        self._stop_server()
        self.paths.recorder_json.unlink(missing_ok=True)
        if self._repo is not None:
            self._repo.close()
            self._repo = None
        if self._sleep_stack is not None:
            self._sleep_stack.close()
            self._sleep_stack = None
        if self._lock_fd is not None:
            import fcntl

            with contextlib.suppress(OSError):
                os.ftruncate(self._lock_fd, 0)
                fcntl.flock(self._lock_fd, fcntl.LOCK_UN)
            os.close(self._lock_fd)
            self._lock_fd = None
        log.info("recorder service stopped")

    # ========================================================================================= loop
    def _loop(self) -> None:
        while not self._shutdown.is_set() and not self._done:
            now = self.clock.now()
            if self._stream is None and self._wants_stream() and now >= self._next_poll:
                self._try_open(now)
            if self._stream is not None:
                item = self._stream.read(READ_TIMEOUT)
                if item is DISCONNECTED:
                    self._on_disconnect()
                elif item is not None:
                    block, t = item
                    self._update_level(block)
                    self._handle(self.machine.feed(block, t))
            else:
                timeout = 0.5
                if self._wants_stream():
                    timeout = max(0.0, min(self._next_poll - self.clock.now(), timeout))
                cmd = self.clock.wait(self._cmds, timeout)
                if cmd is not None:
                    self._run_command(cmd)
            self._drain_commands()
            self._handle(self.machine.tick(self.clock.now()))
            self._periodic()

    def _drain_commands(self) -> None:
        while True:
            try:
                cmd = self._cmds.get_nowait()
            except queue.Empty:
                return
            self._run_command(cmd)

    def _periodic(self) -> None:
        real = time.monotonic()
        if self._stream is not None and not self._wants_stream():
            self._close_stream()
            self._handle(self.machine.disconnected(self.clock.now()))
        if self._error and self.mode == "auto" and real - self._last_perm_check >= PERMISSION_RECHECK:
            self._check_permission()
        if self._pending_finalize and real - self._last_finalize_retry >= FINALIZE_RETRY:
            self._retry_finalize()
        if real - self._last_sock_check >= SOCKET_CHECK:
            self._ensure_socket()
        if (
            self.mode == "manual"
            and self._manual_deadline is not None
            and not self.machine.recording
            and real >= self._manual_deadline
        ):
            log.error("manual recording could not be started: %s", self._error or "unknown")
            self.exit_code = 1
            self._done = True
        self._update_snapshot()

    # ======================================================================================= stream
    def _patterns(self) -> list[str]:
        if self._manual_device:
            return [self._manual_device]
        if self._recording_device:
            return [self._recording_device]
        return list(self.cfg.input.live.devices)

    def _wants_stream(self) -> bool:
        if self._error:
            return False
        if self.machine.recording:
            return True
        return self.auto_enabled and not self.machine.paused_waiting

    def _try_open(self, now: float) -> bool:
        poll = max(0.1, float(self.cfg.input.auto_record.poll_seconds))
        self._next_poll = now + poll
        dev = self.backend.find(self._patterns())
        if dev is None:
            return False
        block_frames = max(1, round(dev.sample_rate * self.cfg.input.live.block_ms / 1000))
        try:
            stream = self.backend.open(dev, block_frames)
        except Exception as e:  # noqa: BLE001 - PortAudio errors, device vanished in between
            log.warning("could not open input %r: %s", dev.name, e)
            return False
        if self.writer is not None and self.writer.sample_rate != dev.sample_rate:
            # a chunk cannot change its sample rate mid-recording: finish this one, start fresh
            log.warning(
                "input sample rate changed (%d -> %d Hz); finishing the recording",
                self.writer.sample_rate,
                dev.sample_rate,
            )
            with contextlib.suppress(CommandError):
                self._handle(self.machine.stop(now, reason="device_changed"))
        self._stream = stream
        self._device = dev
        self._trigger = resolve_trigger(self._configured_trigger, dev.name)
        self.machine.set_input(trigger=self._trigger, sample_rate=dev.sample_rate)  # type: ignore[arg-type]
        self._levels.clear()
        log.info("input opened: %r (%d ch, %d Hz, trigger=%s)", dev.name, dev.channels, dev.sample_rate, self._trigger)
        return True

    def _close_stream(self) -> None:
        if self._stream is not None:
            try:
                self._stream.close()
            except Exception as e:  # noqa: BLE001
                log.warning("closing input failed: %s", e)
            self._stream = None
            self._levels.clear()

    def _on_disconnect(self) -> None:
        now = self.clock.now()
        log.warning("input disconnected: %s", self._device.name if self._device else "?")
        self._close_stream()
        self._next_poll = now
        self._handle(self.machine.disconnected(now))

    def _update_level(self, block: np.ndarray) -> None:
        flat = block.reshape(-1)
        self._levels.append((float(np.dot(flat, flat)), flat.size))

    def level_dbfs(self) -> float | None:
        if self._stream is None or not self._levels:
            return None
        energy = sum(e for e, _ in self._levels)
        n = sum(k for _, k in self._levels)
        if energy <= 0 or n == 0:
            return LEVEL_FLOOR_DBFS
        return round(max(LEVEL_FLOOR_DBFS, 10 * np.log10(energy / n)), 1)

    # ======================================================================================= events
    def _wall(self, t: float) -> datetime:
        return datetime.now().astimezone() - timedelta(seconds=max(0.0, self.clock.now() - t))

    def _handle(self, events: list[Event]) -> None:
        for ev in events:
            try:
                self._handle_one(ev)
            except Exception:  # noqa: BLE001 - e.g. disk full: end the recording, keep the service alive
                log.exception("recording failed while handling %s", type(ev).__name__)
                self._abort_recording()
                return

    def _handle_one(self, ev: Event) -> None:
        if isinstance(ev, Write):
            if self.writer is not None:
                self.writer.write(ev.data)
        elif isinstance(ev, Start):
            self._open_writer(ev)
        elif isinstance(ev, Suspend):
            log.info("recording suspended (%s)", ev.reason)
            if self.writer is not None:
                self.writer.suspend("suspended")
        elif isinstance(ev, Pause):
            log.info("recording paused")
            if self.writer is not None:
                self.writer.suspend("paused")
        elif isinstance(ev, Resume):
            log.info("recording resumed after a %.1fs gap", ev.gap_s)
            if self.writer is not None:
                self.writer.resume(ev.gap_s)
        elif isinstance(ev, Stop):
            self._finish_writer("stopped", ev.reason)
        elif isinstance(ev, Discard):
            log.info("auto recording discarded (%.1fs < min_session_seconds)", ev.audio_s)
            self._finish_writer("discarded", ev.reason)

    def _open_writer(self, ev: Start) -> None:
        if self.writer is not None:  # should not happen; never lose data
            self._finish_writer("stopped", "restart")
        dev = self._device
        wall = self._wall(ev.t)
        rid = new_recording_id(wall)
        live = self.cfg.input.live
        self.writer = RecordingWriter(
            self.paths.recording_dir(rid),
            recording_id=rid,
            mode=ev.kind,
            device=dev.name if dev else None,
            trigger=self._trigger,
            started_at=to_iso(wall),
            sample_rate=dev.sample_rate if dev else self.machine.sample_rate,
            device_channels=dev.channels if dev else 1,
            chunk_seconds=float(live.chunk_minutes) * 60,
            downmix=live.downmix_identical_channels,
        )
        for block in ev.preroll:
            self.writer.write(block)
        self._sleep_stack = ExitStack()
        try:
            self._sleep_stack.enter_context(self._sleep_guard())
        except Exception as e:  # noqa: BLE001
            log.warning("could not prevent sleep: %s", e)
        self._last_session_id = None
        self._last_discarded = False
        log.info("recording %s started (%s, %s)", rid, ev.kind, dev.name if dev else "?")
        if self.cfg.input.auto_record.notify:
            notify_async("録音を開始しました（自動）" if ev.kind == "auto" else "録音を開始しました")

    def _finish_writer(self, state: str, reason: str) -> None:
        w = self.writer
        self.writer = None
        if self._sleep_stack is not None:
            self._sleep_stack.close()
            self._sleep_stack = None
        self._recording_device = None
        if w is None:
            return
        w.close(state, reason)
        log.info("recording %s %s (%s, %.1fs audio)", w.recording_id, state, reason, w.audio_seconds)
        self._last_discarded = state == "discarded"
        try:
            assert self._repo is not None
            self._last_session_id = finalize_recording(self.cfg, self._repo, self.paths, w.dir)
        except Exception:  # noqa: BLE001 - keep the files; retry later (and recover_orphans after a restart)
            log.exception("finalizing recording %s failed; will retry", w.recording_id)
            self._pending_finalize.append(w.dir)
            self._last_session_id = None
        if self.mode == "manual":
            self._done = True

    def _abort_recording(self) -> None:
        now = self.clock.now()
        with contextlib.suppress(CommandError):
            self.machine.stop(now, reason="error")  # resets the machine; events are not replayed
        if self.writer is not None:
            try:
                self._finish_writer("stopped", "error")
            except Exception:  # noqa: BLE001
                log.exception("could not close the broken recording")
                if self.writer is not None:
                    self.writer.abort()
                self.writer = None

    def _retry_finalize(self) -> None:
        self._last_finalize_retry = time.monotonic()
        pending, self._pending_finalize = self._pending_finalize, []
        for rec_dir in pending:
            if not rec_dir.exists():
                continue
            try:
                assert self._repo is not None
                finalize_recording(self.cfg, self._repo, self.paths, rec_dir)
            except Exception:  # noqa: BLE001
                log.exception("finalize retry failed for %s", rec_dir.name)
                self._pending_finalize.append(rec_dir)

    # ===================================================================================== commands
    def _manual_initial_start(self) -> None:
        try:
            self._start_recording(self._manual_device)
        except CommandError as e:
            self._error = self._error or str(e)
            self._manual_deadline = time.monotonic() + self._manual_error_linger

    def _run_command(self, cmd: _Command) -> None:
        try:
            resp = self._dispatch(cmd.name, cmd.args)
        except CommandError as e:
            resp = {"ok": False, "error": str(e)}
        except Exception as e:  # noqa: BLE001
            log.exception("command %s failed", cmd.name)
            resp = {"ok": False, "error": f"内部エラー: {e}"}
        resp["status"] = self._update_snapshot()
        with contextlib.suppress(queue.Full):
            cmd.reply.put_nowait(resp)

    def _dispatch(self, name: str, args: dict) -> dict:
        now = self.clock.now()
        if name == "status":
            return {"ok": True}
        if name == "start":
            if self.machine.recording:
                return {"ok": True, "message": "すでに録音中です"}
            self._start_recording(args.get("device") or None)
            return {"ok": True, "message": "録音を開始しました"}
        if name == "stop":
            if not self.machine.recording:
                raise CommandError("録音していません")
            self._handle(self.machine.stop(now))
            return {
                "ok": True,
                "session_id": self._last_session_id,
                "discarded": self._last_discarded,
                "message": "録音を停止しました",
            }
        if name == "pause":
            self._handle(self.machine.pause(now))
            return {"ok": True, "message": "一時停止しました"}
        if name == "resume":
            self._handle(self.machine.resume(now))
            return {"ok": True, "message": "再開しました"}
        if name == "shutdown":
            self._shutdown.set()
            return {"ok": True, "message": "録音サービスを終了します"}
        raise CommandError(f"不明なコマンドです: {name}")

    def _start_recording(self, device: str | None) -> None:
        now = self.clock.now()
        if self._error:
            self._check_permission()
            if self._error:
                raise CommandError(self._error)
        if device and self._stream is not None and self._device is not None:
            if device.casefold() not in self._device.name.casefold():
                if self.mode == "auto":
                    raise CommandError(
                        f"自動録音サービスが「{self._device.name}」を使用中です。"
                        "別のデバイスで録音するには、先に `voicevault rec auto off` で自動録音を止めてください。"
                    )
                self._close_stream()
                self.machine.disconnected(now)
        if device and self.mode == "auto":
            self._recording_device = device
        if self.machine.paused_waiting:
            self.machine.resume(now)
        if self._stream is None and not self._try_open(now):
            self._recording_device = None
            raise CommandError(f"入力デバイスが見つかりません（{', '.join(self._patterns())}）")
        self._manual_deadline = None
        self._handle(self.machine.start_manual(self.clock.now()))

    # =================================================================================== permission
    def _check_permission(self) -> None:
        self._last_perm_check = time.monotonic()
        try:
            status = self.backend.permission()
        except Exception as e:  # noqa: BLE001
            log.warning("microphone permission check failed: %s", e)
            status = "unknown"
        if status in ("denied", "restricted"):
            if self._error is None:
                log.error("microphone permission: %s", status)
                notify_async(PERMISSION_DENIED_MESSAGE)
            self._error = PERMISSION_DENIED_MESSAGE
        else:
            if status != "authorized":
                log.warning("microphone permission is %s; recording may deliver only zeros", status)
            if self._error == PERMISSION_DENIED_MESSAGE:
                log.info("microphone permission granted")
            self._error = None

    # ======================================================================================= status
    def _message(self, now: float) -> str:
        if self._error:
            return self._error
        m = self.machine
        st = m.state
        if st is MachineState.recording:
            if m.kind == "manual" and self._trigger == DIGITAL_ZERO and m.connected and not m.signal_on:
                return "録音中（TX の信号がありません。TX の電源を確認してください）"
            return "録音中"
        if st is MachineState.suspended:
            rem = m.grace_remaining(now)
            tail = f"あと{int(rem)}秒以内に戻らなければ録音を終了します" if rem is not None else ""
            return f"入力が途切れています。{tail}"
        if st is MachineState.paused:
            return "一時停止中（録音は続いています）" if m.recording else "一時停止中（自動録音を止めています）"
        if st is MachineState.waiting:
            if self._stream is None:
                return f"入力デバイスが見つかりません（{', '.join(self._patterns())}）"
            if not m.armed:
                return "TX の電源が切れるのを待っています（手動で停止したため）"
            return "TX の電源が入るのを待っています"
        return "待機中"

    def status(self) -> dict:
        now = self.clock.now()
        m = self.machine
        w = self.writer
        elapsed = None
        if w is not None and m.started_t is not None:
            elapsed = round(max(0.0, now - m.started_t), 1)
        return {
            "pid": os.getpid(),
            "mode": self.mode,
            "state": "error" if self._error else m.state.value,
            "device": self._device.name if self._device else None,
            "trigger": self._trigger,
            "level_dbfs": self.level_dbfs(),
            "recording_id": w.recording_id if w else None,
            "started_at": w.started_at if w else None,
            "elapsed_s": elapsed,
            "auto_enabled": self.auto_enabled,
            "message": self._message(now),
            "updated_at": now_iso(),
            "kind": m.kind,
            "signal": m.signal_on if self._stream is not None else None,
            "audio_s": round(w.audio_seconds, 1) if w else None,
            "last_session_id": self._last_session_id,
        }

    def _update_snapshot(self, *, force_file: bool = False) -> dict:
        st = self.status()
        with self._snapshot_lock:
            self._snapshot = st
        real = time.monotonic()
        if force_file or real - self._status_written >= STATUS_MIN_INTERVAL:
            comparable = {k: v for k, v in st.items() if k != "updated_at"}
            if force_file or comparable != self._status_last or real - self._status_written >= STATUS_HEARTBEAT:
                self._write_status_file(st)
                self._status_last = comparable
                self._status_written = real
        return st

    def _write_status_file(self, st: dict) -> None:
        path = self.paths.recorder_json
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        try:
            tmp.write_text(json.dumps(st, ensure_ascii=False) + "\n", encoding="utf-8")
            os.replace(tmp, path)
        except OSError as e:
            log.debug("status file write failed: %s", e)

    def snapshot(self) -> dict:
        with self._snapshot_lock:
            return dict(self._snapshot)

    # ======================================================================================= socket
    def _start_server(self) -> None:
        self._bind()
        self._server_thread = threading.Thread(target=self._serve, name="vv-recorder-sock", daemon=True)
        self._server_thread.start()

    def _bind(self) -> None:
        path = self._sock_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.unlink(missing_ok=True)  # we hold the lock, so any existing socket is stale
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(str(path))
        os.chmod(path, 0o600)
        srv.listen(8)
        srv.settimeout(0.5)
        self._sock_ino = os.stat(path).st_ino
        old = self._server
        self._server = srv
        if old is not None:
            with contextlib.suppress(OSError):
                old.close()
        log.info("listening on %s", path)

    def _ensure_socket(self) -> None:
        """Re-create the socket if somebody removed it (e.g. temp-dir cleanup)."""
        self._last_sock_check = time.monotonic()
        try:
            if os.stat(self._sock_path).st_ino == self._sock_ino:
                return
        except FileNotFoundError:
            pass
        log.warning("socket %s disappeared; re-creating it", self._sock_path)
        try:
            self._bind()
        except OSError as e:
            log.error("could not re-create the socket: %s", e)

    def _stop_server(self) -> None:
        srv, self._server = self._server, None
        if srv is not None:
            with contextlib.suppress(OSError):
                srv.close()
        if self._server_thread is not None:
            self._server_thread.join(timeout=2.0)
            self._server_thread = None
        with contextlib.suppress(OSError):
            if self._sock_ino is not None and os.stat(self._sock_path).st_ino == self._sock_ino:
                self._sock_path.unlink()

    def _serve(self) -> None:
        while not self._loop_exited.is_set():
            srv = self._server
            if srv is None:
                return
            try:
                conn, _ = srv.accept()
            except TimeoutError:
                continue
            except OSError:
                if self._loop_exited.is_set():
                    return
                time.sleep(0.05)
                continue
            with conn:
                try:
                    self._serve_conn(conn)
                except Exception as e:  # noqa: BLE001 - a broken client must not kill the server thread
                    log.debug("client connection failed: %s", e)

    def _serve_conn(self, conn: socket.socket) -> None:
        conn.settimeout(5.0)
        try:
            req = json.loads(ipc.recv_line(conn) or b"{}")
            if not isinstance(req, dict):
                raise ValueError("not an object")
        except ValueError as e:
            ipc.send_obj(conn, {"ok": False, "error": f"要求を解釈できません: {e}"})
            return
        name = str(req.get("cmd") or "")
        if name == "status" or self._loop_exited.is_set():
            if self._loop_exited.is_set() and name != "status":
                ipc.send_obj(conn, {"ok": False, "error": "録音サービスは終了処理中です", "status": self.snapshot()})
            else:
                ipc.send_obj(conn, {"ok": True, "status": self.snapshot()})
            return
        cmd = _Command(name=name, args={k: v for k, v in req.items() if k != "cmd"})
        self._cmds.put(cmd)
        deadline = time.monotonic() + COMMAND_REPLY_TIMEOUT
        resp: dict | None = None
        while resp is None and time.monotonic() < deadline:
            try:
                resp = cmd.reply.get(timeout=0.2)
            except queue.Empty:
                if self._loop_exited.is_set():
                    break
        if resp is None:
            resp = {"ok": False, "error": "録音サービスが応答しませんでした", "status": self.snapshot()}
        conn.settimeout(10.0)
        ipc.send_obj(conn, resp)


def run_service(cfg: Config, *, mode: str = "auto", device: str | None = None) -> int:
    """Entry point for ``voicevault watch`` / ``voicevault rec serve``: logging + service."""
    from voicevault.log import setup_logging

    paths = Paths.from_config(cfg).ensure()
    setup_logging(paths, "recorder")
    if mode == "auto" and not cfg.input.auto_record.enabled:
        log.warning("input.auto_record.enabled is false; watching anyway because the watcher was started")
    service = RecorderService(cfg, paths=paths, mode=mode, device=device)
    return service.run()
