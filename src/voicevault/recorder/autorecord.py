"""Auto-record state machine (owner: A; design §7, REC-04/05).

Pure logic without I/O: the service feeds audio blocks (``float32`` arrays of shape
``(frames, channels)``) with their start time ``t`` (seconds on a monotonic clock), reports
disconnections and commands, and gets back a list of events for the writer:

- :class:`Start`   open a new recording; ``preroll`` blocks are written first
- :class:`Write`   append a block
- :class:`Suspend` stop writing because the input went away (TX off / device gone); a gap starts
- :class:`Pause`   stop writing because the user paused; a gap starts
- :class:`Resume`  continue the same recording after a gap of ``gap_s`` seconds (new chunk)
- :class:`Stop`    the recording is finished; sessionize it
- :class:`Discard` the auto recording was shorter than ``min_session_seconds``; drop it

Rules (design §7 plus the decisions of owner A):

- ``digital_zero``: a block is "zero" when every sample is exactly 0.0. ``zero_seconds`` of
  consecutive zero blocks = signal OFF; ``on_confirm_seconds`` of consecutive non-zero blocks =
  signal ON. ``device_presence``: the signal is ON while the stream delivers blocks and OFF after a
  disconnection (stream error / callback watchdog, reported by :meth:`AutoRecorder.disconnected`).
- Auto start: in ``waiting``, when the signal is ON and the machine is *armed*. The preroll ring
  buffer (``preroll_seconds``) is written first; with ``digital_zero`` its leading zero blocks are
  dropped (they are TX-off time, not audio). The recording starts at the first preroll block.
- OFF→ON rule: when a recording is stopped while the signal is still ON (``rec stop`` with the TX
  on), the machine is disarmed and only auto-starts again after it has seen the signal go OFF.
- While an *auto* ``digital_zero`` recording runs, zero blocks are held back; if the zero run
  reaches ``zero_seconds`` they are dropped and the recording is suspended at the start of the
  run, otherwise they are written. *Manual* recordings write zeros as audio and are suspended
  only when the device disconnects.
- Suspended: when the input comes back within ``reconnect_grace_seconds`` the same recording
  continues after a gap (the confirming blocks are written, nothing is lost). When the grace
  period expires the recording ends at the gap start.
- Pause during a recording stops writing and records a gap; resume continues the same recording
  from the first block after the resume command. If the input goes away while paused and does
  not come back within the grace period, the recording is finished. Pause while waiting
  suppresses auto start (the preroll buffer is cleared and not filled) until resume.
- Auto recordings with less than ``min_session_seconds`` of audio (gaps excluded) are discarded;
  manual recordings never are.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    from voicevault.config import AutoRecordConfig

Trigger = Literal["digital_zero", "device_presence"]
Kind = Literal["auto", "manual"]

DIGITAL_ZERO: Trigger = "digital_zero"
DEVICE_PRESENCE: Trigger = "device_presence"

_EPS = 1e-9
MAX_TIME_JUMP_SECONDS = 1.0
"""A block starting this much later than the previous one ended means the input was interrupted
(e.g. the Mac slept with the lid closed) even though the stream did not report an error."""


class MachineState(StrEnum):
    idle = "idle"  # not recording, auto start disabled
    waiting = "waiting"  # not recording, waiting for the TX signal
    recording = "recording"
    suspended = "suspended"  # input lost; within the reconnect grace period
    paused = "paused"  # paused by the user (with or without a recording)


class CommandError(Exception):
    """A command that does not apply in the current state (message is Japanese, for the user)."""


# --- events ------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Start:
    t: float  # start of the recording (first preroll block)
    kind: Kind
    preroll: tuple[np.ndarray, ...] = ()


@dataclass(frozen=True, slots=True)
class Write:
    data: np.ndarray


@dataclass(frozen=True, slots=True)
class Suspend:
    t: float  # gap start
    reason: str  # tx_off | disconnected


@dataclass(frozen=True, slots=True)
class Pause:
    t: float  # gap start


@dataclass(frozen=True, slots=True)
class Resume:
    t: float  # time of the first block written after the gap
    gap_s: float


@dataclass(frozen=True, slots=True)
class Stop:
    t: float
    reason: str  # stop | grace_expired | shutdown


@dataclass(frozen=True, slots=True)
class Discard:
    t: float
    reason: str
    audio_s: float


Event = Start | Write | Suspend | Pause | Resume | Stop | Discard


@dataclass(frozen=True)
class AutoParams:
    trigger: Trigger = DIGITAL_ZERO
    zero_seconds: float = 1.0
    on_confirm_seconds: float = 0.2
    preroll_seconds: float = 3.0
    min_session_seconds: float = 30.0
    reconnect_grace_seconds: float = 120.0

    @classmethod
    def from_config(cls, ar: AutoRecordConfig, trigger: Trigger) -> AutoParams:
        return cls(
            trigger=trigger,
            zero_seconds=float(ar.zero_seconds),
            on_confirm_seconds=float(ar.on_confirm_seconds),
            preroll_seconds=float(ar.preroll_seconds),
            min_session_seconds=float(ar.min_session_seconds),
            reconnect_grace_seconds=float(ar.reconnect_grace_seconds),
        )


class AutoRecorder:
    """The recorder's decision logic. Not thread-safe: drive it from one thread."""

    def __init__(self, params: AutoParams, *, sample_rate: int, auto_enabled: bool):
        self.params = params
        self.trigger: Trigger = params.trigger
        self.auto_enabled = auto_enabled
        self.sample_rate = int(sample_rate)
        self._set_thresholds()

        self._state = MachineState.waiting if auto_enabled else MachineState.idle
        self.kind: Kind | None = None  # kind of the current recording
        self.connected = False
        self.signal_on = False
        self.armed = True
        self.audio_s = 0.0  # audio written in the current recording (preroll included, gaps excluded)
        self.started_t: float | None = None

        self._zero_frames = 0
        self._zero_start: float | None = None
        self._on_frames = 0
        self._on_start: float | None = None

        self._ring: deque[tuple[np.ndarray, float, bool]] = deque()
        self._ring_frames = 0
        self._held: list[np.ndarray] = []  # zero blocks held while an auto digital_zero recording runs
        self._held_start: float | None = None
        self._pending: list[tuple[np.ndarray, float]] = []  # non-zero run while suspended (digital_zero)

        self._paused_waiting = False
        self._gap_start: float | None = None
        self._off_since: float | None = None  # input lost at (grace timer)
        self._write_from: float | None = None  # drop blocks ending at or before this time
        self._resume_pending = False
        self._last_end: float | None = None  # end time of the last written block
        self._last_fed_end: float | None = None  # end time of the last block fed (time-jump detection)

    # --- configuration -------------------------------------------------------------------
    def _set_thresholds(self) -> None:
        p = self.params
        self._zero_need = round(p.zero_seconds * self.sample_rate)
        self._on_need = round(p.on_confirm_seconds * self.sample_rate)
        self._preroll_frames = round(p.preroll_seconds * self.sample_rate)

    def set_input(self, *, trigger: Trigger, sample_rate: int) -> None:
        """Called when a (new) stream is opened: trigger and sample rate of that input."""
        self.trigger = trigger
        self.connected = True
        self._last_fed_end = None
        if int(sample_rate) != self.sample_rate:
            self.sample_rate = int(sample_rate)
            self._set_thresholds()
            self._ring.clear()
            self._ring_frames = 0

    # --- introspection ---------------------------------------------------------------------
    @property
    def state(self) -> MachineState:
        return self._state

    @property
    def recording(self) -> bool:
        """True while a recording exists (recording, suspended or paused with a recording)."""
        return self.kind is not None

    @property
    def paused_waiting(self) -> bool:
        return self._paused_waiting

    def grace_remaining(self, t: float) -> float | None:
        if self._off_since is None or not self.recording:
            return None
        return max(0.0, self.params.reconnect_grace_seconds - (t - self._off_since))

    # --- feeding -------------------------------------------------------------------------------
    def feed(self, block: np.ndarray, t: float) -> list[Event]:
        """Process one block that starts at ``t``."""
        events: list[Event] = []
        n = len(block)
        end = t + n / self.sample_rate
        if self.connected and self._last_fed_end is not None and t - self._last_fed_end > MAX_TIME_JUMP_SECONDS:
            # time jumped (sleep/stall): treat it as a disconnection at the end of the previous block
            events += self.disconnected(self._last_fed_end)
        self._last_fed_end = end
        self.connected = True
        events += self._check_timers(t)

        went_off = False
        off_t = t
        if self.trigger == DIGITAL_ZERO:
            is_zero = not block.any()
            if is_zero:
                if self._zero_start is None:
                    self._zero_start = t
                self._zero_frames += n
                self._on_frames, self._on_start = 0, None
                if self.signal_on and self._zero_frames >= self._zero_need:
                    self.signal_on, went_off, off_t = False, True, self._zero_start
            else:
                if self._on_start is None:
                    self._on_start = t
                self._on_frames += n
                self._zero_frames, self._zero_start = 0, None
                if not self.signal_on and self._on_frames >= self._on_need:
                    self.signal_on = True
        else:
            is_zero = False
            self.signal_on = True

        state = self._state
        if state in (MachineState.waiting, MachineState.idle) or (state is MachineState.paused and not self.recording):
            if went_off:
                self.armed = True
            if state is MachineState.waiting:
                self._push_ring(block, t, is_zero)
                if self.auto_enabled and self.armed and self.signal_on:
                    events.append(self._start_from_ring(end))
        elif state is MachineState.recording:
            events += self._feed_recording(block, t, end, is_zero, went_off, off_t)
        elif state is MachineState.suspended:
            events += self._feed_suspended(block, t, end, is_zero)
        elif state is MachineState.paused:
            if self._input_ok():
                self._off_since = None
            elif went_off and self._off_since is None:
                self._off_since = off_t
        return events

    def _input_ok(self) -> bool:
        """Is the input usable for the current recording?"""
        if not self.connected:
            return False
        if self.kind == "manual" or self.trigger == DEVICE_PRESENCE:
            return True
        return self.signal_on

    def _push_ring(self, block: np.ndarray, t: float, is_zero: bool) -> None:
        if self._paused_waiting:
            return
        self._ring.append((block, t, is_zero))
        self._ring_frames += len(block)
        while len(self._ring) > 1 and self._ring_frames - len(self._ring[0][0]) >= self._preroll_frames:
            old = self._ring.popleft()
            self._ring_frames -= len(old[0])

    def _start_from_ring(self, end: float) -> Start:
        items = list(self._ring)
        self._ring.clear()
        self._ring_frames = 0
        if self.trigger == DIGITAL_ZERO:
            while len(items) > 1 and items[0][2]:
                items.pop(0)
        start_t = items[0][1]
        blocks = tuple(b for b, _, _ in items)
        self._begin("auto", start_t)
        self.audio_s = sum(len(b) for b in blocks) / self.sample_rate
        self._last_end = end
        return Start(t=start_t, kind="auto", preroll=blocks)

    def _begin(self, kind: Kind, t: float) -> None:
        self.kind = kind
        self.started_t = t
        self._state = MachineState.recording
        self._paused_waiting = False
        self.audio_s = 0.0
        self._held.clear()
        self._held_start = None
        self._pending.clear()
        self._gap_start = None
        self._off_since = None
        self._write_from = None
        self._resume_pending = False
        self._last_end = None

    def _write(self, block: np.ndarray, end: float) -> Write:
        self.audio_s += len(block) / self.sample_rate
        self._last_end = end
        return Write(block)

    def _flush_held(self) -> list[Event]:
        if not self._held:
            return []
        out: list[Event] = []
        for b in self._held:
            self.audio_s += len(b) / self.sample_rate
            out.append(Write(b))
        if self._last_end is not None:
            self._last_end += sum(len(b) for b in self._held) / self.sample_rate
        self._held.clear()
        self._held_start = None
        return out

    def _feed_recording(
        self, block: np.ndarray, t: float, end: float, is_zero: bool, went_off: bool, off_t: float
    ) -> list[Event]:
        events: list[Event] = []
        if self._write_from is not None:
            if end <= self._write_from + _EPS:
                return events  # captured before the start/resume command
            if self._resume_pending:
                gap = max(0.0, t - (self._gap_start if self._gap_start is not None else t))
                events.append(Resume(t=t, gap_s=gap))
                self._gap_start = None
            self._write_from = None
            self._resume_pending = False
            self._last_end = t

        if self.kind == "auto" and self.trigger == DIGITAL_ZERO:
            if is_zero:
                if went_off:
                    gap_start = off_t if self._last_end is None else max(off_t, self._last_end)
                    self._held.clear()
                    self._held_start = None
                    events.append(self._suspend(gap_start, "tx_off"))
                else:
                    if self._held_start is None:
                        self._held_start = t
                    self._held.append(block)
                return events
            events += self._flush_held()
        events.append(self._write(block, end))
        return events

    def _suspend(self, gap_start: float, reason: str) -> Suspend:
        self._state = MachineState.suspended
        self._gap_start = gap_start
        self._off_since = gap_start
        self._pending.clear()
        return Suspend(t=gap_start, reason=reason)

    def _feed_suspended(self, block: np.ndarray, t: float, end: float, is_zero: bool) -> list[Event]:
        events: list[Event] = []
        gap_start = self._gap_start if self._gap_start is not None else t
        if self.kind == "manual" or self.trigger == DEVICE_PRESENCE:
            events.append(Resume(t=t, gap_s=max(0.0, t - gap_start)))
            self._after_resume(t)
            events.append(self._write(block, end))
            return events
        if is_zero:
            self._pending.clear()
            return events
        self._pending.append((block, t))
        if self.signal_on:
            first_t = self._pending[0][1]
            events.append(Resume(t=first_t, gap_s=max(0.0, first_t - gap_start)))
            self._after_resume(first_t)
            for b, bt in self._pending:
                events.append(self._write(b, bt + len(b) / self.sample_rate))
            self._pending.clear()
        return events

    def _after_resume(self, t: float) -> None:
        self._state = MachineState.recording
        self._gap_start = None
        self._off_since = None
        self._last_end = t

    # --- connection and timers ------------------------------------------------------------------
    def disconnected(self, t: float) -> list[Event]:
        """The stream is gone (device removed, stream error, watchdog) or was closed by the service."""
        events: list[Event] = []
        self.connected = False
        self._last_fed_end = None
        self.signal_on = False
        self._zero_frames, self._zero_start = 0, None
        self._on_frames, self._on_start = 0, None
        self._pending.clear()
        self._ring.clear()
        self._ring_frames = 0
        state = self._state
        if state is MachineState.recording:
            if self._resume_pending:
                # resumed from pause but nothing written yet: the pause gap simply continues
                self._write_from = None
                self._resume_pending = False
                self._state = MachineState.suspended
                self._off_since = t
                events.append(Suspend(t=self._gap_start if self._gap_start is not None else t, reason="disconnected"))
            else:
                if self._held:
                    gap_start = self._held_start if self._held_start is not None else t
                    self._held.clear()
                    self._held_start = None
                else:
                    gap_start = self._last_end if self._last_end is not None else t
                self._write_from = None
                events.append(self._suspend(gap_start, "disconnected"))
        elif state in (MachineState.suspended, MachineState.paused) and self.recording:
            if self._off_since is None:
                self._off_since = t
        else:
            self.armed = True
        events += self._check_timers(t)
        return events

    def tick(self, t: float) -> list[Event]:
        """Check timers (reconnect grace). Call periodically, also when no blocks arrive."""
        return self._check_timers(t)

    def _check_timers(self, t: float) -> list[Event]:
        if (
            self.recording
            and self._off_since is not None
            and self._state in (MachineState.suspended, MachineState.paused)
            and t - self._off_since >= self.params.reconnect_grace_seconds - _EPS
        ):
            end_t = self._gap_start if self._gap_start is not None else self._off_since
            return [self._finish("grace_expired", end_t)]
        return []

    # --- commands --------------------------------------------------------------------------------
    def start_manual(self, t: float) -> list[Event]:
        """Start a manual recording now (the stream must be connected)."""
        if self.recording:
            raise CommandError("すでに録音中です")
        if not self.connected:
            raise CommandError("入力デバイスが接続されていません")
        self._ring.clear()
        self._ring_frames = 0
        self._begin("manual", t)
        self._write_from = t
        self._last_end = t
        return [Start(t=t, kind="manual")]

    def stop(self, t: float, *, reason: str = "stop") -> list[Event]:
        if not self.recording:
            raise CommandError("録音していません")
        events: list[Event] = []
        if self._state is MachineState.recording and not self._resume_pending:
            events += self._flush_held()
        end_t = t
        if self._state is not MachineState.recording or self._resume_pending:
            end_t = self._gap_start if self._gap_start is not None else t
        events.append(self._finish(reason, end_t))
        return events

    def shutdown(self, t: float) -> list[Event]:
        """Finish the current recording (if any) because the service is exiting."""
        if not self.recording:
            return []
        return self.stop(t, reason="shutdown")

    def pause(self, t: float) -> list[Event]:
        state = self._state
        if state is MachineState.paused:
            return []
        if state is MachineState.recording:
            if self._resume_pending:
                # paused again before anything was written: the previous gap continues
                self._write_from = None
                self._resume_pending = False
                self._state = MachineState.paused
                return []
            events = self._flush_held()
            gap_start = self._last_end if self._last_end is not None else t
            self._gap_start = gap_start
            self._write_from = None
            self._off_since = None if self._input_ok() else gap_start
            self._state = MachineState.paused
            events.append(Pause(t=gap_start))
            return events
        if state is MachineState.suspended:
            self._state = MachineState.paused
            return [Pause(t=self._gap_start if self._gap_start is not None else t)]
        if state is MachineState.waiting:
            self._paused_waiting = True
            self._ring.clear()
            self._ring_frames = 0
            self._state = MachineState.paused
            return []
        raise CommandError("録音していません")

    def resume(self, t: float) -> list[Event]:
        if self._state is not MachineState.paused:
            raise CommandError("一時停止していません")
        if not self.recording:
            self._paused_waiting = False
            self.armed = True
            self._state = MachineState.waiting if self.auto_enabled else MachineState.idle
            return []
        if self._input_ok():
            self._state = MachineState.recording
            self._write_from = t
            self._resume_pending = True
            self._off_since = None
            return []
        self._state = MachineState.suspended
        if self._off_since is None:
            self._off_since = t
        return [Suspend(t=self._gap_start if self._gap_start is not None else t, reason="tx_off")]

    # --- finishing ---------------------------------------------------------------------------------
    def _finish(self, reason: str, t: float) -> Event:
        kind = self.kind
        audio_s = self.audio_s
        ev: Event
        if kind == "auto" and audio_s < self.params.min_session_seconds - _EPS:
            ev = Discard(t=t, reason=reason, audio_s=audio_s)
        else:
            ev = Stop(t=t, reason=reason)
        self.kind = None
        self.started_t = None
        self._held.clear()
        self._held_start = None
        self._pending.clear()
        self._gap_start = None
        self._off_since = None
        self._write_from = None
        self._resume_pending = False
        self._last_end = None
        self._ring.clear()
        self._ring_frames = 0
        self._paused_waiting = False
        self._state = MachineState.waiting if self.auto_enabled else MachineState.idle
        # OFF→ON rule: if the signal is still on, wait for it to go off before auto-starting again
        self.armed = not self.signal_on
        return ev
